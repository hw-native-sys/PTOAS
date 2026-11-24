# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent finite iota domain and rounding-aware physical graph oracle."""

import math
import re
import struct

from vmipat_lane_oracle import _logical_physical, _flat, _flat_map

COUNTS = (1, 2, 4, 8, 64, 128, 256)
ELEMENTS = ("i8", "si8", "ui8", "i16", "si16", "ui16", "i32", "si32", "ui32", "f16", "f32")


def key(rule):
    result = rule.results[0]
    attrs = dict(rule.attributes)
    return (rule.op, rule.count, result.element, rule.sources[0].type,
            result.layout, attrs.get("order"), attrs.get("group"))


def domain():
    """Derive axes from VMI verifiers plus the user-defined finite layout domain."""
    result = set()
    for count in COUNTS:
        dense = ["contiguous", "contiguous, lane_stride = 2", "contiguous, lane_stride = 4"]
        for factor in (2, 4):
            dense += [f"deinterleaved = {factor}" + (f", lane_stride = {stride}" if stride != 1 else "")
                      for stride in (1, 2, 4)]
            dense.append(f"block_deinterleaved = {factor}")
        grouped = []
        if count in (1, 2, 4, 8):
            grouped += [f"num_groups = {count}, slots = {slots}" +
                        (f", lane_stride = {stride}" if stride != 1 else "")
                        for slots in (1, 8) if count <= slots for stride in (1, 2, 4)]
        for element in ELEMENTS:
            bits = int(re.search(r"\d+", element).group())
            lanes = 2048 // bits
            bases = (element, "i" + str(bits)) if element.startswith(("si", "ui")) else (element,)
            for base in bases:
                for order in (None, "ASC", "DESC"):
                    for layout in dense + grouped:
                        factor = re.search(r"deinterleaved = (\d+)", layout)
                        if factor and len(_flat_map(count, element, layout)[0]) % int(factor.group(1)):
                            continue
                        result.add(("pto.vmi.iota", count, element, base, layout, order, None))
                    for group in range(2, count + 1):
                        if count % group:
                            continue
                        size = count // group
                        if lanes % size and size % lanes:
                            continue
                        # Mainline getGroupIotaLayoutFacts rejects non-unit stride.
                        result.add(("pto.vmi.group_iota", count, element, base, "contiguous", order, group))
    return result


def element(typ):
    return typ.split("x", 1)[1][:-1] if typ.startswith("!pto.vreg") else typ


def round_value(value, typ):
    typ = element(typ)
    if typ.startswith(("i", "si", "ui")):
        return int(value) % (1 << int(re.search(r"\d+", typ).group()))
    try:
        return struct.unpack("<" + ("e" if typ == "f16" else "f"),
                             struct.pack("<" + ("e" if typ == "f16" else "f"), float(value)))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def evaluate(graph, base):
    values = {graph.inputs[0]: base}
    for node in graph.nodes:
        args = [values[v] for v in node.operands]
        attrs = dict(node.attrs)
        name = node.op.removeprefix("pto.").removeprefix("arith.")
        typ = node.results[0].type
        if name == "builtin.unrealized_conversion_cast":
            source = node.operands[0].type
            integer = r"(?:si|ui|i)(8|16|32)"
            source_match, result_match = re.fullmatch(integer, source), re.fullmatch(integer, typ)
            if (len(args) != 1 or len(node.results) != 1 or not source_match or
                    not result_match or source_match.group(1) != result_match.group(1)):
                raise ValueError("iota only permits equal-width scalar signedness bridges")
            outputs = [round_value(args[0], typ)]
        elif name == "constant":
            outputs = [round_value(float(attrs["value"].text.split()[0]), typ)]
        elif name in ("addi", "subi", "addf", "subf"):
            outputs = [round_value(args[0] + (-args[1] if name.startswith("sub") else args[1]), typ)]
        elif name.startswith(("pset_b", "plt_b")):
            lanes = 2048 // int(name.rsplit("b", 1)[1])
            pattern = attrs.get("pattern", "")
            active = (lanes if pattern == "PAT_ALL" else 0 if pattern == "PAT_ALLF" else
                      int(pattern.removeprefix("PAT_VL")) if pattern else args[0])
            outputs = [[i < active for i in range(lanes)]]
            if name.startswith("plt_"):
                outputs.append(max(0, active - lanes))
        elif name in ("pand", "pnot"):
            outputs = [[(args[0][i] and args[1][i] and args[2][i]) if name == "pand" else
                        (not args[0][i] and args[1][i]) for i in range(len(args[0]))]]
        elif name == "vbitcast":
            outputs = [[round_value(v, typ) for v in args[0]]]
        else:
            lanes = int(re.search(r"<(\d+)x", typ).group(1))
            output = []
            for lane in range(lanes):
                if name == "vci":
                    # Physical VCI DESC is anchored at the carrier's upper end.
                    # Logical VMI DESC (base-i) must be synthesized from ASC.
                    value = args[0] + (lanes - 1 - lane
                                       if attrs.get("order") == "DESC" else lane)
                elif name == "vdup":
                    value = args[0] if args[1][lane] else 0
                elif name == "vsel":
                    value = args[0][lane] if args[2][lane] else args[1][lane]
                elif name == "vcvt":
                    value = args[0][lane]
                    source = element(node.operands[0].type)
                    if source.startswith(("i", "si")):
                        bits = int(re.search(r"\d+", source).group())
                        value = value - (1 << bits) if value >= (1 << (bits - 1)) else value
                elif name == "vneg":
                    value = -args[0][lane]
                elif name in ("vshrs", "vshls"):
                    value = args[0][lane] >> args[1] if name == "vshrs" else args[0][lane] << args[1]
                else:
                    left = args[0][lane]
                    right = args[1][lane] if isinstance(args[1], list) else args[1]
                    operation = {"vadds": lambda a, b: a + b, "vadd": lambda a, b: a + b,
                                 "vsub": lambda a, b: a - b, "vmuls": lambda a, b: a * b,
                                 "vand": lambda a, b: a & b}[name]
                    value = operation(left, right)
                output.append(round_value(value, typ))
            outputs = [output]
        values.update(zip(node.results, outputs))
    return [values[v] for v in graph.outputs]


def expected_value(rule, base, logical, part, chunk, lane):
    """Independent mainline rounding equations, not a rendering of the emitted DAG.

    VMIToVPTOPatternInternals0.cpp creates a rounded scalar chunk base for
    contiguous/deinterleaved ramps. Its floating sub-VL group fallback first
    rounds the full ramp and then subtracts/adds the group's offset. Preserve
    these observable stages rather than silently reassociating base +/- index.
    Block and strided-deinterleaved recipes remain separately under audit.
    """
    result = rule.results[0]
    attrs = dict(rule.attributes)
    sign = -1 if attrs.get("order") == "DESC" else 1
    size = rule.count // attrs.get("group", 1)
    ideal = round_value(base + sign * (logical % size), result.element)
    if result.element not in ("f16", "f32"):
        return ideal
    lanes = 128 if result.element == "f16" else 64
    if rule.op == "pto.vmi.group_iota":
        if size == 1:
            return base
        if size < lanes:
            full = round_value(base + sign * lane, result.element)
            return round_value(full - sign * ((lane // size) * size), result.element)
        offset = (chunk * lanes) % size
        local = lane
    else:
        stride_match = re.search(r"lane_stride = (\d+)", result.layout)
        stride = int(stride_match.group(1)) if stride_match else 1
        factor_match = re.fullmatch(r"deinterleaved = (\d+)", result.layout)
        if factor_match:
            factor = int(factor_match.group(1))
            if rule.count < factor:
                return ideal
            offset = part + factor * chunk * lanes
            local = factor * lane
        elif result.layout.startswith("contiguous"):
            offset = chunk * (lanes // stride)
            local = lane // stride
        elif result.layout.startswith("num_groups"):
            offset = 0
            local = lane // stride
        else:
            return ideal
    chunk_base = round_value(base + sign * offset, result.element)
    return round_value(chunk_base + sign * local, result.element)


def check_semantics(rule, graph):
    result = rule.results[0]
    floating = result.element in ("f16", "f32")
    threshold = {"f16": 2048.0, "f32": 16777216.0}.get(result.element, 0)
    bases = (0.0, 0.5, -0.5, threshold - 1, threshold, -threshold) if floating else (0, -1, 127)
    for raw_base in bases:
        base = round_value(raw_base, rule.sources[0].type)
        output = evaluate(graph, base)
        for logical in range(rule.count):
            part, chunk, lane = _logical_physical(rule.count, result.element, result.layout, logical)
            flat = _flat(rule.count, result.element, result.layout, part, chunk)
            expected = expected_value(rule, base, logical, part, chunk, lane)
            if output[flat][lane] != expected:
                raise ValueError(f"{rule.pattern}: base={base} lane={logical} "
                                 f"actual={output[flat][lane]} expected={expected}")


def check_rounding_case(rule, graph, base, logical, expected):
    """Pin independently calculated mainline results at representability boundaries."""
    result = rule.results[0]
    part, chunk, lane = _logical_physical(rule.count, result.element, result.layout, logical)
    reference = expected_value(rule, base, logical, part, chunk, lane)
    value = evaluate(graph, base)[_flat(rule.count, result.element, result.layout, part, chunk)][lane]
    if reference != expected or value != expected:
        raise ValueError(f"{rule.pattern}: rounding control at lane {logical}: "
                         f"reference={reference}, graph={value}, required={expected}")
