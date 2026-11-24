# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check native physical-mask forwarding and block reads for stride_load.

A vsldb reads a complete 32B block if any supplied physical mask bit in that
block is active, including padding bits. Each physical carrier therefore has
eight conservative read envelopes. The oracle independently models signed
cross-carrier advancement and unsigned i16 block displacement, exercises
live-only, padding-only and mixed masks, and rejects missing or incorrect
envelopes. Every generated graph also passes the physical ODS verifier.
"""

import argparse
import dataclasses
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
STRIDES = (0, 1, 3, 0x7FFF, 0x8000, 0xFFFF)
# Element offset.  It is 32B aligned for 1/2/4/8-byte elements used here.
OFFSET = 4096
BLOCK_BYTES = 32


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
    if pattern == "PAT_NONE":
        return 0
    if pattern.startswith("PAT_VL"):
        return int(pattern.removeprefix("PAT_VL"))
    raise ValueError(f"unknown prefix pattern {pattern}")


def _bits(rule):
    return g.STORAGE_BITS[rule.results[0].element]


def _element_bytes(rule):
    return _bits(rule) // 8


def _lanes(rule):
    return 2048 // _bits(rule)


def _block_elems(rule):
    return BLOCK_BYTES // _element_bytes(rule)


def _part_count(rule):
    return (rule.count + _lanes(rule) - 1) // _lanes(rule)


def _build_graph(rule, schemas):
    groups = g.physical_source_groups(rule)
    flat = tuple(typ for group in groups for typ in group)
    result_parts = tuple(part for spec in rule.results
                         for part in g.physical_part_types(spec, rule.count))
    graph = g.Graph(schemas, flat)
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    graph.finish(outputs, result_parts)
    g.validate_root(rule, schemas, graph)
    graph.cost()
    return graph, groups


def _live(rule, part):
    lanes = _lanes(rule)
    return min(lanes, rule.count - part * lanes)


def _mask_variants(rule):
    """Return deterministic root-mask shapes, including padding-active ones."""
    lanes = _lanes(rule)
    parts = _part_count(rule)
    block_elems = _block_elems(rule)
    variants = {}

    variants["live"] = tuple(
        tuple(lane < _live(rule, part) for lane in range(lanes))
        for part in range(parts))
    variants["all"] = tuple(tuple(True for _ in range(lanes))
                            for _ in range(parts))
    variants["sparse"] = tuple(
        tuple((part * 3 + lane) % 5 < 2 for lane in range(lanes))
        for part in range(parts))

    for part in range(parts):
        live = _live(rule, part)
        if live >= lanes:
            continue
        # First lane of the first block that lies completely past the payload.
        first_padding_block = ((live + block_elems - 1) // block_elems) * block_elems
        if first_padding_block >= lanes:
            continue
        padding = first_padding_block
        masks = [tuple(False for _ in range(lanes)) for _ in range(parts)]
        masks[part] = tuple(lane == padding for lane in range(lanes))
        variants[f"pad_only_{part}"] = tuple(masks)

        masks = [tuple(False for _ in range(lanes)) for _ in range(parts)]
        masks[part] = tuple(lane == padding or lane == live - 1
                            for lane in range(lanes))
        variants[f"pad_live_{part}"] = tuple(masks)

        # A padding lane inside the tail block, with no live lane active.  The
        # tail block is a legal payload block, but this runtime mask still must
        # not read it, so the clip has to clear the padding bit.
        if live * _element_bytes(rule) % BLOCK_BYTES:
            masks = [tuple(False for _ in range(lanes)) for _ in range(parts)]
            masks[part] = tuple(lane == live for lane in range(lanes))
            variants[f"pad_tail_{part}"] = tuple(masks)
    return variants


def _inputs(rule, groups, bits, stride, masks):
    runtime = []
    mask_index = 0
    for spec, part_types in zip(rule.sources, groups):
        if isinstance(spec, g.ScalarSpec):
            if spec.type in ("index", "i32", "i64"):
                runtime.append(OFFSET)
            elif spec.type == "i16":
                runtime.append(stride)
            elif spec.type.startswith("!pto.ptr<"):
                runtime.append(0)
            else:
                raise ValueError(f"unexpected stride_load scalar {spec.type}")
        elif isinstance(spec, g.MaskSpec):
            for part in range(len(part_types)):
                runtime.append(masks[part])
            mask_index += 1
        else:
            raise ValueError(f"unexpected stride_load source {spec}")
    if mask_index != 1:
        raise ValueError("stride_load mask group was not consumed")
    return tuple(runtime)


def _expected_footprint(rule, stride, masks, clip):
    """Independent CA-model block set.

    ``clip`` selects the legal payload blocks (True) or every block that any
    root mask bit could enable, including padding lanes (False).
    """
    raw = stride & 0xFFFF
    lanes = _lanes(rule)
    block_elems = _block_elems(rule)
    element_bytes = _element_bytes(rule)
    blocks_in_part = lanes // block_elems
    footprint = set()
    for part, mask in enumerate(masks):
        live = _live(rule, part)
        blocks = ((live + block_elems - 1) // block_elems) if clip else blocks_in_part
        for block in range(blocks):
            low = block * block_elems
            high = min((block + 1) * block_elems, live) if clip \
                else (block + 1) * block_elems
            if any(mask[low:high]):
                start = (OFFSET + (raw if raw < 32768 else raw - 65536) * part * lanes
                         + raw * block * block_elems) \
                    * element_bytes
                footprint.add((start, start + BLOCK_BYTES))
    return footprint


def _simulate(graph, inputs, rule, apply_prefix):
    """Evaluate the graph and collect the physical 32B reads."""
    block_elems = _block_elems(rule)
    element_bytes = _element_bytes(rule)
    values = dict(zip(graph.inputs, inputs))
    footprint = set()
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
                # Negative control: model the old graph that passed the root
                # mask through unchanged.
                outputs = (args[0],)
        elif node.op == "pto.vsldb":
            base, block_stride, _, mask = args
            raw = block_stride & 0xFFFF
            for block in range(len(mask) // block_elems):
                low = block * block_elems
                if any(mask[low:low + block_elems]):
                    start = (base + raw * block * block_elems) * element_bytes
                    footprint.add((start, start + BLOCK_BYTES))
            outputs = (tuple(0 for _ in mask),)
        else:
            raise ValueError(f"unmodeled stride_load node {node.op}")
        if len(outputs) != len(node.results):
            raise ValueError(f"result arity mismatch for {node.op}")
        values.update(zip(node.results, outputs))
    return footprint


def _check_structure(rule, graph, groups):
    bits = _bits(rule)
    lanes = _lanes(rule)
    mask_index = next(index for index, spec in enumerate(rule.sources)
                      if isinstance(spec, g.MaskSpec))
    mask_offset = sum(len(group) for group in groups[:mask_index])
    mask_types = groups[mask_index]
    root_masks = [graph.inputs[mask_offset + part]
                  for part in range(len(mask_types))]
    live = [_live(rule, part) for part in range(len(mask_types))]
    operations = [node for node in graph.nodes if node.op == "pto.vsldb"]
    if len(operations) != len(root_masks):
        raise ValueError(f"{rule.pattern}: physical part count disagrees")
    for part, operation in enumerate(operations):
        if operation.operands[3] != root_masks[part]:
            raise ValueError(f"{rule.pattern}: part {part} must forward its root mask")
    if any(node.op == "pto.pand" for node in graph.nodes):
        raise ValueError(f"{rule.pattern}: unexpected consumer mask clipping")
    return sum(part_live < lanes for part_live in live)


def _expected_envelopes(rule):
    lanes = _lanes(rule)
    block_elems = _block_elems(rule)
    element_bytes = _element_bytes(rule)
    expected = []
    for part in range(_part_count(rule)):
        for block in range(lanes // block_elems):
            expected.append((part * lanes, block * block_elems, BLOCK_BYTES,
                             BLOCK_BYTES, 0))
    return sorted(expected)


def _check_envelopes(rule):
    actual = []
    for key, value in rule.operand_conditions:
        if not value.startswith("read_envelope:"):
            continue
        if key != "source,offset,block_stride":
            raise ValueError(f"{rule.pattern}: envelope names {key}")
        fields = value.split(":")
        if len(fields) not in (5, 7) or (len(fields) == 7 and fields[5] != "signed"):
            raise ValueError(f"{rule.pattern}: envelope lacks signed carrier and unsigned block terms")
        read_bytes, logical, block = (int(field) for field in fields[1:4])
        multiplier = int(fields[4])
        unsigned_multiplier = int(fields[6]) if len(fields) == 7 else 0
        actual.append((multiplier, unsigned_multiplier, logical, read_bytes, block))
    expected = _expected_envelopes(rule)
    if sorted(actual) != expected:
        raise ValueError(
            f"{rule.pattern}: read envelope mismatch\n"
            f"  actual={sorted(actual)}\n  expected={expected}")
    return len(actual)


def _negative_envelope(rule):
    declarations = [index for index, (_, value) in enumerate(rule.operand_conditions)
                    if value.startswith("read_envelope:")]
    if not declarations:
        raise ValueError(f"{rule.pattern}: no envelope to mutate")
    index = declarations[0]
    # Removing one block envelope must be rejected.
    conditions = list(rule.operand_conditions)
    mutated = dataclasses.replace(
        rule, operand_conditions=tuple(conditions[:index] + conditions[index + 1:]))
    _expect_envelope_rejection(mutated, "removed")
    # A wrong element multiplier must be rejected too.
    key, value = conditions[index]
    fields = value.split(":")
    fields[4] = str(int(fields[4]) + 1)
    conditions[index] = (key, ":".join(fields))
    mutated = dataclasses.replace(rule, operand_conditions=tuple(conditions))
    _expect_envelope_rejection(mutated, "mis-multiplied")


def _expect_envelope_rejection(rule, label):
    try:
        _check_envelopes(rule)
    except ValueError:
        return
    raise ValueError(f"{rule.pattern}: {label} envelope negative control was accepted")


def _physical_verify(tool, fragments):
    module = "module {\n" + "\n".join(fragments) + "\n}\n"
    result = subprocess.run(
        (tool, "-", "-verify-each", "-mlir-print-op-generic"),
        input=module, text=True, capture_output=True, timeout=600, check=False)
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
    rules = [rule for rule in registry.rules
             if rule.op == "pto.vmi.stride_load"
             and rule.pattern.startswith("memory_stride_load_")
             and "_memref_" not in rule.pattern]
    if not rules:
        raise ValueError("no generated stride_load rules")
    rules.sort(key=lambda rule: (-_part_count(rule), rule.pattern))

    required = {(bits, count, offset) for bits in REQUIRED_BITS
                for count in REQUIRED_COUNTS
                for offset in ("index", "i32", "i64")}
    covered = set()
    fragments = []
    cases = 0
    partial_rules = 0
    negative_checks = 0
    envelope_count = 0
    tight_tail = 0
    pad_extra = 0
    for rule in rules:
        bits = _bits(rule)
        covered.add((bits, rule.count, rule.sources[1].type))
        graph, groups = _build_graph(rule, schemas)
        partial = _check_structure(rule, graph, groups)
        partial_rules += 1 if partial else 0
        envelope_count += _check_envelopes(rule)
        _negative_envelope(rule)
        negative_checks += 2
        variants = _mask_variants(rule)
        for variant, masks in variants.items():
            for stride in STRIDES:
                inputs = _inputs(rule, groups, bits, stride, masks)
                actual = _simulate(graph, inputs, rule, apply_prefix=True)
                legal = _expected_footprint(rule, stride, masks, clip=False)
                if actual != legal:
                    raise ValueError(
                        f"{rule.pattern} mask={variant} stride={stride:#06x}: "
                        f"actual={sorted(actual)} legal={sorted(legal)}")
                unclipped = _simulate(graph, inputs, rule, apply_prefix=False)
                unbounded = _expected_footprint(rule, stride, masks, clip=False)
                if unclipped != unbounded:
                    raise ValueError(
                        f"{rule.pattern} mask={variant} stride={stride:#06x}: "
                        f"unclipped model disagrees")
                if legal != _expected_footprint(rule, stride, masks, clip=True):
                    pad_extra += 1
                cases += 1
        if rule.count * _element_bytes(rule) % BLOCK_BYTES:
            tight_tail += 1
        if any(envelope[4] != 0 for envelope in _expected_envelopes(rule)):
            raise ValueError(f"{rule.pattern}: physical blocks must have full-byte envelopes")
        fragments.append(graph.mlir_function(rule.pattern))

    missing = required - covered
    if missing:
        raise ValueError(f"generated stride_load domain misses {sorted(missing)}")
    if pad_extra == 0:
        raise ValueError("no padding-active mask distinguished physical from logical coverage")
    if tight_tail == 0:
        raise ValueError("no mid-block payload found")
    names = _physical_verify(tool, fragments)
    expected_names = [rule.pattern for rule in rules]
    if set(names) != set(expected_names):
        raise ValueError("physical verifier saw a different pattern set")
    print(f"STRIDE_LOAD_FOOTPRINT rules={len(rules)} matrix={len(required)} "
          f"cases={cases} partial_rules={partial_rules} envelopes={envelope_count} "
          f"padding_extra={pad_extra} tight_tail={tight_tail} "
          f"negative={negative_checks} physical={len(fragments)} verifier=pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
