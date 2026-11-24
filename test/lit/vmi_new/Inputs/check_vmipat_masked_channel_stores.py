# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Interpret generated interleave graphs to check exact logical writes, not device timing.

The interpreter models the physical contracts used by the masked channel store
family: pointer arithmetic in addressed elements, byte-exact view/unpack
carriers, predicate pack/unpack, index generation, and element-indexed
scatter.  It also runs one independent fault sweep per rule so that an address
offset, an unbounded mask, a payload-lane shift, or a wrong unpack half is
rejected instead of silently accepted.
"""

import re
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import memory_basic


def _text(value):
    return value.text if hasattr(value, "text") else str(value)


def _vreg_shape(type_name):
    match = re.fullmatch(r"!pto\.vreg<(\d+)x(.+)>", type_name)
    if not match:
        raise ValueError(f"not a physical vreg type: {type_name}")
    element = match.group(2)
    if element in g.STORAGE_BITS:
        bits = g.STORAGE_BITS[element]
    elif "!pto." + element in g.STORAGE_BITS:
        bits = g.STORAGE_BITS["!pto." + element]
    else:
        raise ValueError(f"unknown physical element type {type_name}")
    return int(match.group(1)), bits


def _mask_lanes(type_name):
    match = re.fullmatch(r"!pto\.mask<b(\d+)>", type_name)
    if not match:
        raise ValueError(f"not a physical mask type: {type_name}")
    return 2048 // int(match.group(1))


def _ptr_bits(type_name):
    match = re.fullmatch(r"!pto\.ptr<([^,>]+),\s*[^>]+>", type_name)
    if not match:
        raise ValueError(f"not a physical pointer type: {type_name}")
    element = match.group(1)
    if element in g.STORAGE_BITS:
        return g.STORAGE_BITS[element]
    if "!pto." + element in g.STORAGE_BITS:
        return g.STORAGE_BITS["!pto." + element]
    raise ValueError(f"unknown pointer element type {type_name}")


def _wrap(value, bits):
    return int(value) & ((1 << bits) - 1)


def _bitcast(value, source_type, target_type):
    source_bits = _vreg_shape(source_type)[1]
    target_bits = _vreg_shape(target_type)[1]
    if source_bits == target_bits:
        if len(value) != _vreg_shape(target_type)[0]:
            raise ValueError("bitcast lane count changed without a width change")
        return list(value)
    if target_bits > source_bits:
        ratio = target_bits // source_bits
        narrow = (1 << source_bits) - 1
        result = []
        for index in range(len(value) // ratio):
            lanes = [int(part) for part in
                     value[index * ratio:(index + 1) * ratio]]
            if any(lane < 0 for lane in lanes):
                result.append(min(lanes))
                continue
            packed = 0
            for sub, lane in enumerate(lanes):
                packed |= (lane & narrow) << (sub * source_bits)
            result.append(packed)
        return result
    ratio = source_bits // target_bits
    narrow = (1 << target_bits) - 1
    result = []
    for lane in value:
        if int(lane) < 0:
            result.extend([int(lane)] * ratio)
            continue
        for sub in range(ratio):
            result.append((int(lane) >> (sub * target_bits)) & narrow)
    return result


def _vzunpack(value, source_type, target_type, part):
    source_lanes, source_bits = _vreg_shape(source_type)
    target_lanes, target_bits = _vreg_shape(target_type)
    if source_lanes != 2 * target_lanes or target_bits < source_bits:
        raise ValueError("vzunpack does not halve a widening carrier")
    if part not in (0, 1):
        raise ValueError(f"vzunpack part {part} is not a half selector")
    begin = part * target_lanes
    narrow = (1 << source_bits) - 1
    return [int(lane) if int(lane) < 0 else int(lane) & narrow
            for lane in value[begin:begin + target_lanes]]


def _punpack(value, source_type, target_type, part):
    source_lanes = _mask_lanes(source_type)
    target_lanes = _mask_lanes(target_type)
    if source_lanes != 2 * target_lanes:
        raise ValueError("punpack only widens by one mask step")
    if part == "LOWER":
        return list(value[:target_lanes])
    if part == "HIGHER":
        return list(value[target_lanes:])
    raise ValueError(f"unknown punpack part {part}")


def _vci(type_name, base, order):
    lanes, bits = _vreg_shape(type_name)
    if order == "DESC":
        return [_wrap(int(base) - lane, bits) for lane in range(lanes)]
    return [_wrap(int(base) + lane, bits) for lane in range(lanes)]


def check_graph(graph, inputs, expected, mutation=None):
    """Execute one physical graph and return the applied mutation counts."""
    values = dict(zip(graph.inputs, inputs))
    writes = {}
    applied = Counter()

    def mutate(name):
        if mutation == name:
            applied[name] += 1
            return True
        return False

    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = {name: _text(value) for name, value in node.attrs}
        result_type = node.results[0].type if node.results else None
        if node.op in ("pto.constant", "arith.constant"):
            outputs = [int(attrs["value"].split()[0])]
        elif node.op in ("pto.addi", "arith.addi"):
            outputs = [args[0] + args[1]]
        elif node.op == "pto.addptr":
            offset = args[1] + (1 if mutate("address_shift") else 0)
            outputs = [args[0] + offset]
        elif node.op == "pto.castptr":
            if _ptr_bits(node.operands[0].type) != _ptr_bits(result_type):
                raise ValueError("castptr changed the addressed element width")
            outputs = [args[0]]
        elif node.op == "pto.vbitcast":
            outputs = [_bitcast(args[0], node.operands[0].type, result_type)]
        elif node.op == "pto.vintlv":
            lanes = _vreg_shape(result_type)[0]
            joined = [value for pair in zip(args[0], args[1]) for value in pair]
            outputs = [joined[:lanes], joined[lanes:]]
        elif node.op.startswith("pto.pintlv_"):
            lanes = _mask_lanes(result_type)
            joined = [value for pair in zip(args[0], args[1]) for value in pair]
            outputs = [joined[:lanes], joined[lanes:]]
        elif node.op.startswith("pto.plt_b"):
            lanes = _mask_lanes(result_type)
            active = min(max(args[0], 0), lanes)
            outputs = [[i < active for i in range(lanes)], args[0] - active]
        elif node.op.startswith("pto.pset_"):
            lanes = _mask_lanes(result_type)
            token = attrs["pattern"]
            if token == "PAT_ALL":
                active = lanes
            elif token == "PAT_ALLF":
                active = 0
            else:
                active = int(token.removeprefix("PAT_VL"))
            outputs = [[lane < active for lane in range(lanes)]]
        elif node.op == "pto.pand":
            lanes = _mask_lanes(result_type)
            if any(len(arg) != lanes for arg in args):
                raise ValueError("pand mask lane count mismatch")
            if mutate("drop_mask"):
                outputs = [list(args[0])]
            else:
                outputs = [[all(lane_values)
                            for lane_values in zip(*args)]]
        elif node.op == "pto.vzunpack":
            part = int(args[1])
            if mutate("unpack_high"):
                part ^= 1
            outputs = [_vzunpack(args[0], node.operands[0].type, result_type,
                                 part)]
        elif node.op == "pto.punpack":
            outputs = [_punpack(args[0], node.operands[0].type, result_type,
                                attrs["part"])]
        elif node.op == "pto.vci":
            outputs = [_vci(result_type, args[0], attrs.get("order"))]
        elif node.op == "pto.vsts":
            if "dist" in attrs:
                raise ValueError("masked channel oracle does not model vsts dist")
            data, base, offset, mask = args
            if len(mask) > len(data):
                raise ValueError("vsts mask wider than its value carrier")
            if mutate("address_shift"):
                offset += 1
            if mutate("all_active"):
                mask = [True] * len(mask)
            for lane, active in enumerate(mask):
                if not active:
                    continue
                address = base + offset + lane
                assert address not in writes, "overlapping writes"
                writes[address] = data[lane]
            outputs = []
        elif node.op == "pto.vscatter":
            value, destination, offsets, mask = args
            value_lanes, value_bits = _vreg_shape(node.operands[0].type)
            if value_bits != _ptr_bits(node.operands[1].type):
                raise ValueError("vscatter value/destination width mismatch")
            offset_bits = _vreg_shape(node.operands[2].type)[1]
            offset_lanes = _mask_lanes(node.operands[3].type)
            if len(offsets) != offset_lanes:
                raise ValueError("vscatter offset/mask lane count mismatch")
            if mutate("all_active"):
                mask = [True] * offset_lanes
            for request, active in enumerate(mask):
                if not active:
                    continue
                offset = _wrap(offsets[request], offset_bits)
                address = destination + offset
                if mutate("address_shift"):
                    address += 1
                lane = 2 * request if value_bits == 8 else request
                if mutate("scatter_lane"):
                    lane += 2 if value_bits == 8 else 1
                if lane >= value_lanes:
                    raise ValueError("vscatter request outside value")
                assert address not in writes, "overlapping writes"
                writes[address] = value[lane]
            outputs = []
        else:
            raise AssertionError(f"unmodeled node {node.op}")
        values.update(zip(node.results, outputs))
    assert writes == expected, "payload/mask disagreement or invalid write"
    return applied


MUTATIONS = ("address_shift", "all_active", "drop_mask", "unpack_high",
             "scatter_lane")


def mutation_applies(graph, mutation, count, lanes):
    ops = {node.op for node in graph.nodes}
    if mutation == "address_shift":
        return bool(ops & {"pto.vsts", "pto.vscatter"}) and count > 0
    if mutation in ("all_active", "drop_mask"):
        if mutation == "drop_mask" and "pto.pand" not in ops:
            return False
        if "pto.vscatter" in ops:
            mask = next(node.operands[3].type for node in graph.nodes
                        if node.op == "pto.vscatter")
            capacity = _mask_lanes(mask)
        else:
            capacity = lanes
        return bool(ops & {"pto.vsts", "pto.vscatter"}) and \
            count % capacity != 0
    if mutation == "unpack_high":
        return "pto.vzunpack" in ops and count > 0
    if mutation == "scatter_lane":
        return "pto.vscatter" in ops and count > 0
    raise ValueError(f"unknown mutation {mutation}")


def main():
    tool = shutil.which(sys.argv[1])
    if not tool:
        raise RuntimeError("pto-test-opt is required to locate real ODS metadata")
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    memory_basic.register(registry.pattern, g.VReg, g.Mask, g.Scalar, g.N, ops, g.physical_type)
    rules = cases = 0
    domain = Counter()
    mutation_cases = mutations = 0
    attempted = Counter()
    mutation_counts = Counter()
    for rule in registry.rules:
        if not rule.pattern.startswith("memory_masked_d"):
            continue
        spec = rule.sources[0]
        factor = int(spec.layout.split("=")[1])
        domain[factor, rule.count] += 1
        bits = g.STORAGE_BITS[spec.element]
        lanes = 2048 // bits
        data_types = g.physical_parts_vreg(rule.count, spec.element, spec.layout, g.STORAGE_BITS)
        mask_types = g.physical_parts_mask(rule.count, f"b{bits}", spec.layout)
        groups = (data_types, (rule.sources[1].type,),
                  (rule.sources[2].type,), mask_types)
        graph = g.Graph(schemas, tuple(typ for group in groups for typ in group))
        g.validate_root(rule, schemas)
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, groups)
        finally:
            g.active_graph.reset(token)
        graph.finish(outputs, ())
        data = []
        for channel in range(min(factor, rule.count)):
            logical = list(range(channel, rule.count, factor))
            for begin in range(0, len(logical), lanes):
                chunk = logical[begin:begin + lanes]
                data.append(chunk + [-999] * (lanes - len(chunk)))
        assert len(data) == len(data_types) == len(mask_types)
        selections = [set(), set(range(rule.count)), set(range(0, rule.count, 2))]
        selections.extend({lane} for lane in range(rule.count))
        for selected in selections:
            masks = [[logical in selected or logical == -999 for logical in part] for part in data]
            offset = 32
            check_graph(graph, data + [0, offset] + masks,
                        {offset + lane: lane for lane in selected})
            cases += 1
        selected = set(range(rule.count))
        masks = [[logical in selected or logical == -999 for logical in part]
                 for part in data]
        offset = 32
        for mutation in MUTATIONS:
            if not mutation_applies(graph, mutation, rule.count, lanes):
                continue
            mutation_cases += 1
            attempted[mutation] += 1
            try:
                applied = check_graph(graph, data + [0, offset] + masks,
                                      {offset + lane: lane for lane in selected},
                                      mutation)
            except (AssertionError, ValueError):
                mutations += 1
                mutation_counts[mutation] += 1
                continue
            if not applied[mutation]:
                raise SystemExit(
                    f"MASKED_CHANNEL_STORE mutation {mutation} did not apply to "
                    f"{rule.pattern}")
            raise SystemExit(
                f"MASKED_CHANNEL_STORE mutation {mutation} accepted by "
                f"{rule.pattern}")
        rules += 1
    for mutation in MUTATIONS:
        if attempted[mutation] and not mutation_counts[mutation]:
            raise SystemExit(
                f"MASKED_CHANNEL_STORE mutation {mutation} never rejected")
    # Native conversion requires every phase to have a logical element.
    expected_domain = {(factor, count): 144 for factor in (2, 4)
                       for count in g.LEGAL_ELEMENT_COUNTS if count >= factor}
    assert domain == expected_domain, domain
    assert rules == 1584, rules
    print(f"MASKED_CHANNEL_STORE_COORDINATES rules={rules} cases={cases} writes=exact")
    print(f"MASKED_CHANNEL_STORE_MUTATIONS cases={mutation_cases} "
          f"rejected={mutations} " + " ".join(
              f"{name}={count}" for name, count in sorted(mutation_counts.items())))
    print("MASKED_CHANNEL_STORE_MUTATIONS_OK")


if __name__ == "__main__":
    main()
