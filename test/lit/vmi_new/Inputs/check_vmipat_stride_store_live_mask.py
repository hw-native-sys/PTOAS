# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check native physical-mask forwarding for stride_store.

Each physical mask part is passed directly to its paired vsstb. The independent
oracle models every enabled physical lane, including padding, with unsigned
i16 block displacement and signed cross-carrier advancement. Stride-zero
collisions follow ordered last-write behavior. A clipped-mask negative control
must change the writes; all generated graphs pass the physical ODS verifier.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from vmipat_framework import AttrLiteral
from patterns import memory_basic  # noqa: E402


REQUIRED_BITS = (8, 16, 32)
REQUIRED_COUNTS = (1, 2, 4, 8, 64, 128, 256)
# Raw i16 bit patterns, not Python-signed stride values.  0x7fff is the
# largest signed-positive pattern, 0x8000 the first high-bit pattern, and
# 0xffff the maximum unsigned field value.
STRIDES = (0, 1, 0x7FFF, 0x8000, 0xFFFF)
OFFSET = 10000
BLOCK_PREFIX = "memory_stride_store_"
SCATTER_PREFIX = "memory_stride_store_scatter_"
LANE_PREFIX = "memory_stride_ls_store_"


def _text(value):
    return value.text if isinstance(value, AttrLiteral) else str(value)


def _constant(node):
    for name, value in node.attrs:
        if name == "value":
            return int(_text(value).split(":", maxsplit=1)[0])
    raise ValueError("constant has no value attribute")


def _activity(attrs):
    pattern = _text(dict(attrs)["pattern"])
    if pattern == "PAT_ALL":
        return None
    if pattern in ("PAT_ALLF", "PAT_NONE"):
        return 0
    if pattern.startswith("PAT_VL"):
        return int(pattern.removeprefix("PAT_VL"))
    raise ValueError(f"unknown prefix pattern {pattern}")


def _bits(rule):
    return g.STORAGE_BITS[rule.sources[0].element]


def _part_count(rule):
    carrier_lanes = 2048 // _bits(rule)
    return (rule.count + carrier_lanes - 1) // carrier_lanes


def _build_graph(rule, schemas):
    groups = g.physical_source_groups(rule)
    flat = tuple(typ for group in groups for typ in group)
    graph = g.Graph(schemas, flat)
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    graph.finish(outputs, ())
    g.validate_root(rule, schemas, graph)
    graph.cost()
    return graph, groups


def _expected_writes(count, bits, stride, variant):
    """Physical write set with ordered last-write for overlapping addresses."""
    raw = stride & 0xFFFF
    lanes = 2048 // bits
    lanes_per_block = 256 // bits
    writes = {}
    for part in range((count + lanes - 1) // lanes):
        live = min(lanes, count - part * lanes)
        if variant == "all":
            active = range(lanes)
        else:
            active = (1,) if part == 0 else ()
        for within in active:
            block, lane = divmod(within, lanes_per_block)
            address = (OFFSET + (raw if raw < 32768 else raw - 65536) * part * lanes
                       + raw * block * lanes_per_block
                       + lane)
            # Blocks are visited in ascending order and later lanes/blocks
            # overwrite earlier ones, matching the physical instruction order.
            writes[address] = part * lanes + within
    return writes


def _active_write_count(count, bits, variant):
    lanes = 2048 // bits
    total = 0
    for part in range((count + lanes - 1) // lanes):
        live = min(lanes, count - part * lanes)
        total += lanes if variant == "all" else (1 if part == 0 else 0)
    return total


def _first_write_mismatch(actual, expected):
    for address in sorted(set(actual) | set(expected)):
        if actual.get(address) != expected.get(address):
            return address, actual.get(address), expected.get(address)
    return None


def _inputs(rule, groups, bits, stride, variant):
    lanes = 2048 // bits
    mask_index = next(index for index, spec in enumerate(rule.sources)
                      if isinstance(spec, g.MaskSpec))
    mask_types = groups[mask_index]
    value_types = groups[0]
    data = [list(range(part * lanes, (part + 1) * lanes))
            for part in range(len(value_types))]
    masks = []
    for part in range(len(mask_types)):
        if variant == "all":
            masks.append(tuple(True for _ in range(lanes)))
        else:
            masks.append(tuple(lane == 1 and part == 0 for lane in range(lanes)))
    runtime = []
    data_index = 0
    for spec, part_types in zip(rule.sources, groups):
        if isinstance(spec, g.VRegSpec):
            for _ in part_types:
                runtime.append(data[data_index])
                data_index += 1
        elif isinstance(spec, g.MaskSpec):
            runtime.extend(masks)
        elif isinstance(spec, g.ScalarSpec):
            if spec.type in ("index", "i32", "i64"):
                runtime.append(OFFSET)
            elif spec.type == "i16":
                runtime.append(stride)
            else:
                runtime.append(0)
        else:
            raise ValueError(f"unexpected stride_store source {spec}")
    if data_index != len(data):
        raise ValueError("value part count disagrees with the runtime inputs")
    return tuple(runtime)


def _evaluate(graph, inputs, bits, apply_prefix):
    lanes_per_block = 256 // bits
    values = dict(zip(graph.inputs, inputs))
    writes = {}
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op in ("pto.constant", "arith.constant"):
            outputs = (_constant(node),)
        elif node.op in ("pto.index_cast", "pto.exti", "arith.index_cast", "arith.extsi"):
            signedness = ("#pto.signedness<signed>" if node.op.startswith("arith.")
                          else _text(attrs["signedness"]))
            value = args[0] & 0xFFFF
            if signedness == "#pto.signedness<signed>" and value & 0x8000:
                value -= 0x10000
            outputs = (value,)
        elif node.op in ("pto.muli", "arith.muli"):
            outputs = (args[0] * args[1],)
        elif node.op in ("pto.addi", "arith.addi"):
            outputs = (args[0] + args[1],)
        elif node.op == "pto.addptr":
            outputs = (args[0] + args[1],)
        elif node.op.startswith("pto.pset_b"):
            part_bits = int(node.op.removeprefix("pto.pset_b"))
            part_lanes = 2048 // part_bits
            live = _activity(node.attrs)
            outputs = (tuple(lane < (part_lanes if live is None else live)
                             for lane in range(part_lanes)),)
        elif node.op == "pto.pand":
            if apply_prefix:
                outputs = (tuple(all(row) for row in zip(*args)),)
            else:
                outputs = (args[0],)
        elif node.op == "pto.vsstb":
            data, base, block_stride, _, mask = args
            if len(data) != len(mask):
                raise ValueError("vsstb data/mask carrier width disagrees")
            # The physical control field is unsigned 16-bit even when the
            # graph's index_cast is signed; model the field independently.
            raw = block_stride & 0xFFFF
            for block in range(len(mask) // lanes_per_block):
                for lane in range(lanes_per_block):
                    within = block * lanes_per_block + lane
                    if not mask[within]:
                        continue
                    address = base + raw * block * lanes_per_block + lane
                    # Later blocks/parts overwrite earlier overlapping writes.
                    writes[address] = data[within]
            outputs = ()
        else:
            raise ValueError(f"unmodeled stride_store node {node.op}")
        if len(outputs) != len(node.results):
            raise ValueError(f"result arity mismatch for {node.op}")
        values.update(zip(node.results, outputs))
    return writes


def _check_structure(rule, graph, groups):
    bits = _bits(rule)
    lanes = 2048 // bits
    mask_index = next(index for index, spec in enumerate(rule.sources)
                      if isinstance(spec, g.MaskSpec))
    mask_offset = sum(len(group) for group in groups[:mask_index])
    mask_types = groups[mask_index]
    root_masks = [graph.inputs[mask_offset + part]
                  for part in range(len(mask_types))]
    live = [min(lanes, rule.count - part * lanes)
            for part in range(len(mask_types))]
    operations = [node for node in graph.nodes if node.op == "pto.vsstb"]
    if len(operations) != len(root_masks):
        raise ValueError(f"{rule.pattern}: physical part count disagrees")
    for part, operation in enumerate(operations):
        if operation.operands[4] != root_masks[part]:
            raise ValueError(f"{rule.pattern}: part {part} must forward its root mask")
    if any(node.op == "pto.pand" for node in graph.nodes):
        raise ValueError(f"{rule.pattern}: unexpected consumer mask clipping")
    return sum(part_live < lanes for part_live in live)


def _check_signed_stride_cast(rule, graph, *, required=True):
    stride_inputs = [value for value in graph.inputs if value.type == "i16"]
    if len(stride_inputs) != 1:
        raise ValueError(f"{rule.pattern}: expected one i16 block_stride input")
    casts = [node for node in graph.nodes
             if node.op in ("pto.index_cast", "pto.exti", "arith.index_cast", "arith.extsi")]
    if not required:
        if casts:
            raise ValueError(f"{rule.pattern}: single part needs no stride cast")
        return
    if not casts:
        raise ValueError(f"{rule.pattern}: no signed widening of block_stride")
    for node in casts:
        if not node.op.startswith("arith.") and _text(dict(node.attrs)["signedness"]) != \
                "#pto.signedness<signed>":
            raise ValueError(f"{rule.pattern}: block_stride is not sign-extended")
    if not any(node.operands[0] == stride_inputs[0] for node in casts):
        raise ValueError(f"{rule.pattern}: stride widening does not consume block_stride")


def _physical_verify(tool, fragments):
    module = "module {\n" + "\n".join(fragments) + "\n}\n"
    result = subprocess.run(
        (tool, "-", "-verify-each", "-mlir-print-op-generic"),
        input=module, text=True, capture_output=True, timeout=300, check=False)
    if result.returncode:
        raise ValueError(
            "physical fragment verifier failed:\n" + result.stderr[:6000])
    names = re.findall(r'sym_name = "fragment_([^"]+)"', result.stdout)
    if len(names) != len(fragments):
        raise ValueError(
            f"verified fragment count {len(names)} != {len(fragments)}")
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", help="pto-test-opt used for ODS metadata and fragments")
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None and Path(args.tool).is_file():
        tool = str(Path(args.tool).resolve())
    if tool is None:
        raise ValueError(f"missing pto-test-opt: {args.tool}")
    ods = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    if not ods.is_file():
        raise ValueError(f"missing ODS metadata next to {tool}: {ods}")
    schemas = g.load_schemas(ods)
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    memory_basic.register(registry.pattern, g.VReg, g.Mask, g.Scalar, g.N, ops,
                          g.physical_type)
    # Mainline stride-store candidates use contiguous data and masks.
    # Keep an explicit absence check for the retired gather/scatter families.
    block_rules = []
    lane_rules = []
    narrow_rules = []
    scatter_rules = []
    for rule in registry.rules:
        if rule.op != "pto.vmi.stride_store":
            continue
        if rule.pattern.startswith(SCATTER_PREFIX):
            scatter_rules.append(rule)
        elif rule.pattern.startswith(BLOCK_PREFIX):
            block_rules.append(rule)
        elif rule.pattern.startswith(LANE_PREFIX):
            if _bits(rule) == 32:
                lane_rules.append(rule)
            else:
                narrow_rules.append(rule)
    if (len(block_rules), len(lane_rules), len(narrow_rules),
            len(scatter_rules)) != (525, 0, 0, 0):
        raise ValueError(
            "stride_store domain disagrees: "
            f"block={len(block_rules)} lane32={len(lane_rules)} "
            f"narrow={len(narrow_rules)} scatter={len(scatter_rules)}")
    block_rules.sort(key=lambda rule: (-_part_count(rule), rule.pattern))
    required = {(bits, count, offset_type) for bits in REQUIRED_BITS
                for count in REQUIRED_COUNTS
                for offset_type in ("index", "i32", "i64")}
    covered = set()
    block_fragments = []
    block_cases = 0
    partial_rules = 0
    negative = 0
    overlapping = 0
    for rule in block_rules:
        bits = _bits(rule)
        covered.add((bits, rule.count, rule.sources[2].type))
        graph, groups = _build_graph(rule, schemas)
        partial = _check_structure(rule, graph, groups)
        if partial:
            partial_rules += 1
        all_inputs = None
        for stride in STRIDES:
            for variant in ("all", "lane1"):
                inputs = _inputs(rule, groups, bits, stride, variant)
                if variant == "all":
                    all_inputs = inputs
                actual = _evaluate(graph, inputs, bits, apply_prefix=True)
                expected = _expected_writes(rule.count, bits, stride, variant)
                if actual != expected:
                    address, got, want = _first_write_mismatch(actual, expected)
                    raise ValueError(
                        f"{rule.pattern} raw_stride={stride:#06x} mask={variant}: "
                        f"first mismatch at {address}: got={got} want={want}; "
                        f"writes={len(actual)} expected={len(expected)}")
                if stride == 0 and len(actual) < _active_write_count(
                        rule.count, bits, variant):
                    overlapping += 1
                block_cases += 1
            if partial:
                # A clipped physical mask must differ from native forwarding.
                clipped = list(all_inputs)
                for index, value in enumerate(clipped):
                    if isinstance(value, tuple) and value and isinstance(value[0], bool):
                        live = min(2048 // bits, rule.count)
                        clipped[index] = tuple(bit and lane < live
                                               for lane, bit in enumerate(value))
                bounded = _evaluate(graph, tuple(clipped), bits, apply_prefix=True)
                expected = _expected_writes(rule.count, bits, stride, "all")
                if bounded == expected:
                    raise ValueError(f"{rule.pattern}: clipped-mask negative control had no effect")
                negative += 1
        _check_signed_stride_cast(rule, graph, required=rule.count > 2048 // bits)
        block_fragments.append(graph.mlir_function(rule.pattern))
    missing = required - covered
    if missing:
        raise ValueError(f"generated stride_store domain misses {sorted(missing)}")
    if partial_rules == 0:
        raise ValueError("no partial stride_store part was exercised")
    if overlapping == 0:
        raise ValueError("stride 0 did not exercise overlapping writes")

    fragments = block_fragments
    names = _physical_verify(tool, fragments)
    expected_names = {rule.pattern for rule in block_rules}
    if set(names) != expected_names:
        raise ValueError("physical verifier saw a different pattern set")
    print(f"STRIDE_STORE_LIVE_MASK rules={len(block_rules)} matrix={len(required)} "
          f"cases={block_cases} partial_rules={partial_rules} "
          f"negative={negative} overlapping={overlapping} "
          f"physical={len(block_fragments)} verifier=pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
