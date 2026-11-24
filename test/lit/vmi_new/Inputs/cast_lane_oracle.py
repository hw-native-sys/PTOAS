#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Symbolic lane-mapping oracle for direct f16 -> f32 ``pto.vcvt`` widening.

The tool reads an *assigned* module and the *lowered* module produced from it,
then checks each supported function independently.  It does not generate a
graph, import the VMIPAT catalog, or treat a generated pattern as evidence.

Supported scope, deliberately narrow:

* the assigned function has one logical ``f16`` source port and one logical
  ``f32`` result port with the same logical lane count;
* both boundary layouts are ``contiguous`` or ``deinterleaved`` with
  ``lane_stride = 1`` and no ``slots``;
* the lowered graph contains only ``pto.pset_*`` mask producers and direct
  ``pto.vcvt(data, mask)`` nodes, where ``data`` is a function argument and the
  vcvt result is returned unchanged;
* every vcvt mask operand is a ``pto.pset_b16`` with
  ``pattern = "PAT_ALL"``; no other mask form is interpreted;
* every vcvt carries ``part = "EVEN"`` or ``part = "ODD"``.

For that scope the physical selector contract is the one used by
``validate_sitofp_lane_placement``: EVEN/ODD select the even/odd physical lanes
of the source and compact them in increasing physical order.  ``data_windows``
maps logical lanes to physical parts on both boundaries, so a supported
function passes only when every returned physical part carries exactly the
logical lanes of the assigned result window.

Anything outside the scope is reported ``UNSUPPORTED`` and is never counted as
accepted.  A supported graph that has an invalid selector, a wrong return order,
or a non-partitioning selector set fails.  This is a lane-order oracle for the
named scope, not a general requirement that a cast graph contain ``vcvt`` and
not a numeric or bit-exact oracle.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from cast_lane_support import (
    STORAGE_BITS, data_windows, parse_layout, parse_module,
    physical_types, vmi_spec,
)


class Unsupported(Exception):
    """The function is outside the stated scope and cannot be accepted."""


class LaneMismatch(Exception):
    """A supported function violates the lane contract."""


@dataclass(frozen=True)
class Verdict:
    name: str
    status: str
    detail: str


def _scope(function):
    if len(function.arguments) != 1 or len(function.results) != 1:
        raise Unsupported("expected one logical source and one logical result port")
    try:
        source = vmi_spec(function.arguments[0].type)
        result = vmi_spec(function.results[0].type)
    except ValueError as error:
        raise Unsupported(str(error)) from error
    if (source.element, result.element) != ("f16", "f32"):
        raise Unsupported(
            f"element pair {source.element}->{result.element} is not f16->f32")
    if source.count != result.count:
        raise Unsupported("f16->f32 widening requires equal logical lane counts")
    for spec in (source, result):
        try:
            kind, _, stride, slots = parse_layout(spec.layout)
        except ValueError as error:
            raise Unsupported(str(error)) from error
        if kind not in ("contiguous", "deinterleaved") or stride != 1 or slots:
            raise Unsupported(f"layout {spec.layout!r} is outside the direct-part scope")
    return source, result


def _check_signature(function, source, result):
    expected_arguments = physical_types(source.count, source.element, source.layout)
    expected_results = physical_types(result.count, result.element, result.layout)
    actual_arguments = tuple(value.type for value in function.arguments)
    actual_results = tuple(value.type for value in function.results)
    if actual_arguments != expected_arguments:
        raise LaneMismatch(
            f"lowered source parts {actual_arguments} != {expected_arguments}")
    if actual_results != expected_results:
        raise LaneMismatch(
            f"lowered result parts {actual_results} != {expected_results}")
    if len(function.returns) != len(expected_results):
        raise LaneMismatch(
            f"lowered returns {len(function.returns)} parts, "
            f"expected {len(expected_results)}")


def _direct_vcvts(function):
    vcvts = []
    for node in function.nodes:
        if node.op.startswith("pto.pset_"):
            continue
        if node.op != "pto.vcvt":
            raise Unsupported(f"op {node.op} is outside the direct-vcvt scope")
        vcvts.append(node)
    if not vcvts:
        raise Unsupported("no direct pto.vcvt node")
    if len(set(function.returns)) != len(function.returns):
        raise LaneMismatch("a lowered result part is returned twice")
    produced = {node.result for node in vcvts}
    for returned in function.returns:
        if returned not in produced:
            raise Unsupported(f"returned value {returned} is not a direct vcvt result")
    for node in vcvts:
        if node.result not in function.returns:
            raise LaneMismatch(f"vcvt result {node.result} is not returned")
    argument_names = {value.name for value in function.arguments}
    used = {node.operands[0] for node in vcvts if node.operands}
    unused = argument_names - used
    if unused:
        raise LaneMismatch(f"unused lowered arguments {sorted(unused)}")
    return vcvts


def _check_masks(function, vcvts):
    """Accept only the checked all-active b16 mask form, without interpreting masks."""
    producers = {}
    for node in function.nodes:
        if not node.op.startswith("pto.pset_"):
            continue
        if node.op != "pto.pset_b16" or dict(node.attrs).get("pattern") != "PAT_ALL":
            raise Unsupported(
                f"mask {node.result} is outside the checked PAT_ALL b16 scope")
        producers[node.result] = node
    for node in vcvts:
        if len(node.operands) < 2:
            raise Unsupported(f"vcvt {node.result} lacks a checked mask operand")
        if node.operands[1] not in producers:
            raise Unsupported(f"vcvt {node.result} mask is not a pset producer")


def _symbolic_lanes(function, windows, vcvts):
    argument_index = {value.name: index
                      for index, value in enumerate(function.arguments)}
    produced = {}
    for node in vcvts:
        if not node.operands:
            raise LaneMismatch(f"vcvt {node.result} has no data operand")
        source = node.operands[0]
        if source not in argument_index:
            raise Unsupported(f"vcvt input {source} is not a function argument")
        selector = dict(node.attrs).get("part")
        if selector not in ("EVEN", "ODD"):
            raise LaneMismatch(f"vcvt {node.result} has selector {selector!r}")
        parity = 0 if selector == "EVEN" else 1
        entries = sorted(windows[argument_index[source]],
                         key=lambda item: item[1])
        selected = tuple(logical for logical, position in entries
                         if position % 2 == parity)
        if node.result in produced:
            raise LaneMismatch(f"vcvt result {node.result} is defined twice")
        produced[node.result] = selected
    return produced


def _window_sequence(window):
    if not window:
        return ()
    sequence = [None] * (max(position for _, position in window) + 1)
    for logical, position in window:
        sequence[position] = logical
    return tuple(sequence)


def _check_results(function, windows, produced):
    for part, (returned, window) in enumerate(zip(function.returns, windows)):
        if returned not in produced:
            raise LaneMismatch(f"result part {part} is not a vcvt result")
        actual = produced[returned]
        expected = _window_sequence(window)
        if len(actual) != len(expected):
            raise LaneMismatch(
                f"result part {part} has {len(actual)} lanes, expected {len(expected)}")
        for position, (lane, wanted) in enumerate(zip(actual, expected)):
            if lane != wanted:
                raise LaneMismatch(
                    f"result part {part} physical lane {position} carries "
                    f"logical {lane}, expected {wanted}")


def _check_coverage(windows, produced):
    selected = Counter(lane for lanes in produced.values() for lane in lanes)
    expected = Counter(logical for window in windows for logical, _ in window)
    missing = sorted(expected - selected)
    extra = sorted(selected - expected)
    duplicated = sorted(lane for lane, count in selected.items() if count > 1)
    if missing or extra or duplicated:
        raise LaneMismatch(
            f"selector coverage missing={missing[:4]} extra={extra[:4]} "
            f"duplicated={duplicated[:4]}")


def analyse_function(name, assigned, lowered):
    """Return one verdict for one assigned/lowered function pair."""
    try:
        source, result = _scope(assigned)
        source_windows = data_windows(
            source.count, STORAGE_BITS[source.element], source.layout)
        result_windows = data_windows(
            result.count, STORAGE_BITS[result.element], result.layout)
        _check_signature(lowered, source, result)
        vcvts = _direct_vcvts(lowered)
        _check_masks(lowered, vcvts)
        produced = _symbolic_lanes(lowered, source_windows, vcvts)
        _check_results(lowered, result_windows, produced)
        _check_coverage(source_windows, produced)
    except Unsupported as error:
        return Verdict(name, "UNSUPPORTED", str(error))
    except LaneMismatch as error:
        return Verdict(name, "FAIL", str(error))
    return Verdict(
        name, "PASS",
        f"{len(source_windows)} source parts -> {len(result_windows)} result parts")


def analyse_pair(assigned_text, lowered_text):
    """Compare every function in an assigned/lowered module pair."""
    assigned = parse_module(assigned_text)
    lowered = parse_module(lowered_text)
    verdicts = []
    for name, function in assigned.items():
        target = lowered.get(name)
        if target is None:
            verdicts.append(Verdict(name, "FAIL", "lowering dropped the function"))
            continue
        verdicts.append(analyse_function(name, function, target))
    for name in lowered:
        if name not in assigned:
            verdicts.append(Verdict(name, "UNSUPPORTED", "no assigned contract"))
    return tuple(verdicts)


def _read(path):
    return Path(path).read_text(encoding="utf-8")


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Check direct f16->f32 vcvt lane placement on assigned/lowered IR")
    parser.add_argument("--assigned", required=True, type=Path)
    parser.add_argument("--lowered", required=True, type=Path)
    parser.add_argument("--only", action="append", default=[],
                        help="check only this function (repeatable)")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    return parser.parse_args(argv)


def _report(verdicts, as_json):
    supported = [item for item in verdicts if item.status == "PASS"]
    failures = [item for item in verdicts if item.status == "FAIL"]
    unsupported = [item for item in verdicts if item.status == "UNSUPPORTED"]
    if as_json:
        print(json.dumps({"verdicts": [asdict(item) for item in verdicts],
                          "supported": len(supported),
                          "failed": len(failures),
                          "unsupported": len(unsupported)}, indent=2))
    else:
        for item in verdicts:
            print(f"{item.status} {item.name}: {item.detail}")
    print(f"SUMMARY supported={len(supported)} failed={len(failures)} "
          f"unsupported={len(unsupported)}", file=sys.stderr)
    return supported, failures


def main(argv=None):
    args = _parse_args(argv)
    try:
        verdicts = analyse_pair(_read(args.assigned), _read(args.lowered))
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    if args.only:
        wanted = set(args.only)
        verdicts = tuple(item for item in verdicts if item.name in wanted)
        missing = wanted - {item.name for item in verdicts}
        if missing:
            print(f"ERROR: unknown function(s) {sorted(missing)}", file=sys.stderr)
            return 2
    supported, failures = _report(verdicts, args.json)
    if failures:
        return 1
    if not supported:
        print("NO SUPPORTED CASES: unknown graphs are not accepted", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
