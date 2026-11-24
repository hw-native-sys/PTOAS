#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exact SSA dataflow checks over lowered physical IR.

``mask-lanes`` rebuilds the predicate permutation from the public layout
factorisation, interprets the emitted pset/pdintlv/pintlv/por graph, and sweeps
one active source physical lane at a time.  Every source lane, including the
padding lanes that must never become visible, is compared with the exact
logical-to-physical map.  Ancestry alone is not accepted as evidence.

``group-load-addresses`` rebuilds the affine index expression of every
``pto.vlds`` and checks the complete group x lane address bijection.  A
representative FileCheck sample is not extrapolated to the remaining loads.

Both modes slice the requested function before parsing.  Identical SSA names in
sibling functions therefore cannot satisfy a check across a function boundary.
"""

import argparse
import re
import sys
from pathlib import Path


SSA_RE = re.compile(r"%[A-Za-z0-9_.$]+")
DEF_RE = re.compile(
    r"^\s*(%[A-Za-z0-9_.$]+(?:\s*,\s*%[A-Za-z0-9_.$]+)*)\s*=\s*(.*)$")
NO_RESULT_RE = re.compile(r"^\s*(pto\.[A-Za-z0-9_.$]+)\s+(.*)$")
CONSTANT_RE = re.compile(r"=\s*(?:pto|arith)\.constant\s+(-?\d+)")
PATTERN_RE = re.compile(r'"(PAT_ALLF|PAT_ALL)"')
FUNC_RE = re.compile(r"^\s*func\.func\s+@([A-Za-z0-9_.$]+)\s*\(")
ARG_RE = re.compile(r"(%arg\d+):\s*(!pto\.mask<[^>]+>)")
DIST_RE = re.compile(r'dist\s*=\s*"(BRC_B\d+)"')
PHYSICAL_LANES = 64


class CheckError(Exception):
    """A semantic mismatch in the lowered IR."""


class FunctionIR:
    """Scoped parser for one ``func.func`` body."""

    def __init__(self, lines):
        self.lines = lines
        self.defs = {}
        self.ops = []
        self._parse()

    def _parse(self):
        for number, text in enumerate(self.lines, 1):
            match = DEF_RE.match(text)
            if match:
                results = [item.strip() for item in match.group(1).split(",")]
                rest = match.group(2).strip()
                op = rest.split()[0]
                operands = [item for item in SSA_RE.findall(rest)
                            if item not in results]
                record = (op, operands, results, number, text.strip())
                self.ops.append(record)
                for result in results:
                    self.defs[result] = record
                continue
            match = NO_RESULT_RE.match(text)
            if match:
                self.ops.append((match.group(1), SSA_RE.findall(match.group(2)),
                                 [], number, text.strip()))

    def by_op(self, *names):
        wanted = set(names)
        return [record for record in self.ops if record[0] in wanted]

    def constants(self):
        values = {}
        for op, _, results, _, text in self.ops:
            if op not in ("pto.constant", "arith.constant") or len(results) != 1:
                continue
            match = CONSTANT_RE.search(text)
            if match:
                values[results[0]] = int(match.group(1))
        return values

    def affine(self, name, constants, cache):
        """Return ``{symbol: coefficient, '#': constant}`` for an index."""
        if name in cache:
            return cache[name]
        if name in constants:
            result = {"#": constants[name]}
            cache[name] = result
            return result
        record = self.defs.get(name)
        if record is None:
            result = {name: 1}
            cache[name] = result
            return result
        op, operands = record[0], record[1]
        if op in ("pto.addi", "arith.addi") and len(operands) >= 2:
            result = self._add(self.affine(operands[0], constants, cache),
                               self.affine(operands[1], constants, cache))
        elif op in ("pto.muli", "arith.muli") and len(operands) >= 2:
            result = self._mul(self.affine(operands[0], constants, cache),
                               self.affine(operands[1], constants, cache))
        else:
            result = {name: 1}
        cache[name] = result
        return result

    @staticmethod
    def _add(left, right):
        result = dict(left)
        for key, value in right.items():
            result[key] = result.get(key, 0) + value
        return {key: value for key, value in result.items() if value}

    @staticmethod
    def _mul(left, right):
        def pure(expr):
            return set(expr) <= {"#"}

        if pure(left):
            factor = left.get("#", 0)
            return {key: value * factor for key, value in right.items()
                    if value * factor}
        if pure(right):
            factor = right.get("#", 0)
            return {key: value * factor for key, value in left.items()
                    if value * factor}
        raise CheckError(f"non-affine product: {left} * {right}")

    def eval_mask(self, name, inputs, cache):
        """Interpret one predicate SSA value as a list of physical bits."""
        if name in cache:
            return cache[name]
        if name in inputs:
            return inputs[name]
        record = self.defs.get(name)
        if record is None:
            raise CheckError(f"mask value {name} has no definition")
        op, operands, results = record[0], record[1], record[2]
        values = [self.eval_mask(item, inputs, cache) for item in operands]
        index = results.index(name)
        if op == "pto.pset_b32":
            match = PATTERN_RE.search(record[4])
            if match is None:
                raise CheckError(f"unsupported pset token in {record[4]}")
            value = [1] * PHYSICAL_LANES if match.group(1) == "PAT_ALL" else \
                [0] * PHYSICAL_LANES
        elif op == "pto.pdintlv_b32":
            ordered = values[0] + values[1]
            value = ordered[::2] if index == 0 else ordered[1::2]
        elif op == "pto.pintlv_b32":
            ordered = interleave(values[0], values[1])
            width = len(values[0])
            value = ordered[:width] if index == 0 else ordered[width:]
        elif op == "pto.por":
            value = [left | right for left, right in zip(values[0], values[1])]
            if len(values) > 2:
                value = [item & gate for item, gate in zip(value, values[2])]
        else:
            raise CheckError(f"unsupported predicate operation {op}")
        cache[name] = value
        return value


def interleave(left, right):
    ordered = []
    for lhs, rhs in zip(left, right):
        ordered.extend((lhs, rhs))
    return ordered


def require(condition, message):
    if not condition:
        raise CheckError(message)


def function_names(text):
    return [match.group(1) for match in map(FUNC_RE.match, text.splitlines())
            if match]


def load_function(path, name):
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()
    names = function_names(text)
    if not name:
        require(len(names) == 1, "pass --func when the file has multiple functions")
        name = names[0]
    pattern = re.compile(r"^\s*func\.func\s+@" + re.escape(name) + r"\s*\(")
    starts = [index for index, line in enumerate(lines) if pattern.match(line)]
    require(len(starts) == 1, f"function {name} must occur exactly once")
    start = starts[0]
    end = next((index for index in range(start + 1, len(lines))
                if FUNC_RE.match(lines[index])), len(lines))
    return FunctionIR(lines[start:end])


def parse_layout(text):
    compact = text.replace(" ", "")
    if compact == "contiguous":
        return "contiguous", 1
    match = re.fullmatch(r"deinterleaved=(\d+)", compact)
    require(match is not None, f"unsupported dense layout {text}")
    return "deinterleaved", int(match.group(1))


def part_offsets(count, factor, lanes):
    offsets = [0]
    for part in range(factor):
        logical = (count + factor - 1 - part) // factor
        offsets.append(offsets[-1] + (max(0, logical) + lanes - 1) // lanes)
    return offsets


def source_lane(count, factor, lanes, physical_part, physical_lane):
    offsets = part_offsets(count, factor, lanes)
    require(physical_part < offsets[-1],
            f"source part {physical_part} is outside arity {offsets[-1]}")
    part = next(index for index in range(factor)
                if offsets[index] <= physical_part < offsets[index + 1])
    local = (physical_part - offsets[part]) * lanes + physical_lane
    logical_lanes = (count + factor - 1 - part) // factor
    if local >= logical_lanes:
        return None
    return part + factor * local


def expected_expression(offset_arg, row, lane, stride_arg, stride_constant):
    expression = {f"%arg{offset_arg}": 1}
    if stride_arg is not None:
        expression[f"%arg{stride_arg}"] = row
        expression["#"] = lane
    else:
        expression["#"] = row * stride_constant + lane
    return {key: value for key, value in expression.items() if value}


def check_scatter_bindings(ir, scatters, args):
    require(len(args.value_args) == len(scatters),
            "--value-args must name one value per scatter")
    require(len(args.part_offsets) == len(scatters),
            "--part-offsets must name one offset per scatter")
    constants = ir.constants()
    masks = []
    for index, scatter in enumerate(scatters):
        require(len(scatter[1]) >= 4, f"scatter {index} has too few operands")
        value, destination, address, mask = scatter[1][:4]
        require(value == f"%arg{args.value_args[index]}",
                f"scatter {index} value {value} is not the expected half")
        destination_record = ir.defs.get(destination)
        require(destination_record is not None and
                destination_record[0] == "pto.addptr",
                f"scatter {index} destination is not an addptr")
        require(destination_record[1][0] == f"%arg{args.ptr_arg}",
                f"scatter {index} base {destination_record[1][0]} is not "
                f"%arg{args.ptr_arg}")
        actual = ir.affine(destination_record[1][1], constants, {})
        expected = {f"%arg{args.offset_arg}": 1,
                    "#": args.part_offsets[index]}
        expected = {key: value for key, value in expected.items() if value}
        require(actual == expected,
                f"scatter {index} offset {actual} != {expected}")
        address_record = ir.defs.get(address)
        require(address_record is not None and
                address_record[0] == "pto.vci",
                f"scatter {index} index is not a vci carrier")
        start = ir.affine(address_record[1][0], constants, {})
        require(start == {"#": 0},
                f"scatter {index} vci starts at {start}, expected 0")
        masks.append(mask)
    require(len(set(masks)) == len(masks),
            f"scatters reuse one mask: {masks}")
    return masks


def check_mask_lanes(ir, args):
    count = args.count
    require(args.granularity == "b32",
            "mask-lanes currently supports only b32 predicate carriers")
    bits = int(args.granularity.removeprefix("b"))
    lanes = 2048 // bits
    source_kind, factor = parse_layout(args.source_layout)
    require(source_kind == "deinterleaved", "source layout must be deinterleaved")
    result_kind, _ = parse_layout(args.result_layout)
    require(result_kind == "contiguous", "result layout must be contiguous")
    source_arity = part_offsets(count, factor, lanes)[-1]
    result_arity = (count + lanes - 1) // lanes
    mask_args = [name for name, _ in ARG_RE.findall("\n".join(ir.lines))]
    require(len(mask_args) == source_arity,
            f"function has {len(mask_args)} mask arguments, expected {source_arity}")
    scatters = ir.by_op("pto.vscatter")
    require(len(scatters) == result_arity,
            f"expected {result_arity} scatters, got {len(scatters)}")
    masks = check_scatter_bindings(ir, scatters, args)

    sweeps = 0
    for part in range(source_arity):
        for lane in range(lanes):
            inputs = {name: [0] * lanes for name in mask_args}
            inputs[mask_args[part]][lane] = 1
            actual = set()
            for result_part, mask in enumerate(masks):
                value = ir.eval_mask(mask, inputs, {})
                for position, bit in enumerate(value):
                    if bit:
                        actual.add((result_part, position))
            logical = source_lane(count, factor, lanes, part, lane)
            expected = set() if logical is None else \
                {(logical // lanes, logical % lanes)}
            require(actual == expected,
                    f"source part {part} lane {lane} maps to {actual}, "
                    f"expected {expected}")
            sweeps += 1
    print(f"PASS mask-lanes func={args.func} count={count} "
          f"source={args.source_layout} result={args.result_layout} "
          f"scatters={len(scatters)} sweeps={sweeps} mapping=exact")


def check_group_load_addresses(ir, args):
    loads = ir.by_op("pto.vlds")
    expected_count = args.groups * args.lanes
    require(len(loads) == expected_count,
            f"expected {expected_count} group loads, got {len(loads)}")
    constants = ir.constants()
    cache = {}
    seen = set()
    for index, load in enumerate(loads):
        require(load[1][0] == f"%arg{args.base_arg}",
                f"load {index} base {load[1][0]} is not %arg{args.base_arg}")
        match = DIST_RE.search(load[4])
        require(match is not None, f"load {index} has no dist attribute")
        require(match.group(1) == args.dist,
                f"load {index} dist {match.group(1)} != {args.dist}")
        actual = ir.affine(load[1][-1], constants, cache)
        matches = []
        for row in range(args.groups):
            for lane in range(args.lanes):
                expected = expected_expression(
                    args.offset_arg, row, lane, args.stride_arg,
                    args.stride_constant)
                if actual == expected:
                    matches.append((row, lane))
        require(len(matches) == 1,
                f"load {index} address {actual} matches {len(matches)} "
                "group/lane positions")
        require(matches[0] not in seen,
                f"load {index} duplicates group/lane position {matches[0]}")
        seen.add(matches[0])
    require(len(seen) == expected_count,
            f"address map covers {len(seen)} of {expected_count} positions")
    print(f"PASS group-load-addresses func={args.func} loads={len(loads)} "
          f"groups={args.groups} lanes={args.lanes} dist={args.dist} "
          "mapping=bijection")


def add_common(parser):
    parser.add_argument("path")
    parser.add_argument("--func", default="",
                        help="function to inspect; required for split modules")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    mask = subparsers.add_parser("mask-lanes",
                                 help="exact ensure_mask_layout lane mapping")
    add_common(mask)
    mask.add_argument("--count", type=int, required=True)
    mask.add_argument("--granularity", default="b32")
    mask.add_argument("--source-layout", default="deinterleaved=4")
    mask.add_argument("--result-layout", default="contiguous")
    mask.add_argument("--value-args", type=int, nargs="+", default=[0, 1])
    mask.add_argument("--offset-arg", type=int, default=7)
    mask.add_argument("--ptr-arg", type=int, default=6)
    mask.add_argument("--part-offsets", type=int, nargs="+", default=[0, 64])
    mask.set_defaults(handler=check_mask_lanes)

    load = subparsers.add_parser("group-load-addresses",
                                 help="complete group-load address bijection")
    add_common(load)
    load.add_argument("--groups", type=int, default=8)
    load.add_argument("--lanes", type=int, default=8)
    load.add_argument("--offset-arg", type=int, required=True)
    load.add_argument("--base-arg", type=int, default=0)
    load.add_argument("--stride-arg", type=int)
    load.add_argument("--stride-constant", type=int)
    load.add_argument("--dist", default="BRC_B32")
    load.set_defaults(handler=check_group_load_addresses)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "group-load-addresses":
        require((args.stride_arg is None) != (args.stride_constant is None),
                "pass exactly one of --stride-arg and --stride-constant")
    try:
        ir = load_function(args.path, args.func)
        args.handler(ir, args)
    except CheckError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
