# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify the complete contiguous vselr domain at byte, graph and lowering level.

The frozen 483-cell status matrix only crosses equal source/result counts.  The
operation contract is wider: the source count is independent and every legal
VMI count is allowed.  This checker enumerates all 23 executable element types
times three index signednesses times 7 source counts times 7 result counts
(3381 rules), checks an independent logical-lane oracle, verifies every
physical fragment, and finally runs the real layout-assignment and lowering
pipeline for each batch.
"""

import argparse
from contextvars import ContextVar
import json
from pathlib import Path
import re
import shutil
import sys

import check_vmipat_zip_unzip as common

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from arity_contract import physical_parts_vreg  # noqa: E402
from patterns import vselr  # noqa: E402
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS  # noqa: E402
from vmipat_framework import N, ODSOps, Registry, VReg, load_schemas  # noqa: E402
from vmipat_gen import validate_root, validate_unique_signatures  # noqa: E402


VECTOR_RE = re.compile(r"!pto\.vreg<(\d+)x(.+)>")
MASK_RE = re.compile(r"!pto\.mask<b(\d+)>")


def _vector_shape(type_name):
    match = VECTOR_RE.fullmatch(type_name)
    if not match:
        raise ValueError(f"not a physical vector type: {type_name}")
    lanes = int(match[1])
    width = 2048 // lanes
    if width % 8:
        raise ValueError(f"non-byte lane width: {type_name}")
    return lanes, width // 8


def _mask_lanes(type_name):
    match = MASK_RE.fullmatch(type_name)
    if not match:
        raise ValueError(f"not a physical mask type: {type_name}")
    return 2048 // int(match[1])


def _scalar(node):
    return int(dict(node.attrs)["value"].text.split(":", 1)[0])


def _lane_int(data, lane, width):
    begin = lane * width
    return int.from_bytes(data[begin:begin + width], "little")


def _put_lane(data, lane, width, value):
    begin = lane * width
    data[begin:begin + width] = (value % (1 << (width * 8))).to_bytes(
        width, "little")


def evaluate(graph, inputs):
    values = dict(zip(graph.inputs, inputs))
    for node in graph.nodes:
        operands = [values[value] for value in node.operands]
        result_type = node.results[0].type if node.results else None
        if node.op == "pto.constant":
            result = _scalar(node)
        elif node.op.startswith("pto.pset_b"):
            result = [True] * _mask_lanes(result_type)
        elif node.op == "pto.vbitcast":
            result = operands[0]
        elif node.op == "pto.vdup":
            lanes, width = _vector_shape(result_type)
            payload = bytearray(256)
            for lane in range(lanes):
                _put_lane(payload, lane, width, operands[0])
            result = payload
        elif node.op == "pto.vshrs":
            lanes, width = _vector_shape(result_type)
            payload = bytearray(256)
            for lane in range(lanes):
                _put_lane(payload, lane, width,
                          _lane_int(operands[0], lane, width) >> operands[1])
            result = payload
        elif node.op == "pto.vand":
            result = bytes(left & right for left, right in zip(operands[0], operands[1]))
        elif node.op == "pto.vcmps":
            lanes, width = _vector_shape(node.operands[0].type)
            result = [_lane_int(operands[0], lane, width) == operands[1]
                      for lane in range(lanes)]
        elif node.op == "pto.vselr":
            lanes, width = _vector_shape(result_type)
            payload = bytearray(256)
            for lane in range(lanes):
                # Out-of-range indices are unspecified.  Modulo only keeps the
                # interpreter inside the physical source part; the checked
                # logical lanes are asserted to be in range by construction.
                index = _lane_int(operands[1], lane, width) % lanes
                begin = index * width
                payload[lane * width:(lane + 1) * width] = operands[0][begin:begin + width]
            result = payload
        elif node.op == "pto.vsel":
            _, width = _vector_shape(result_type)
            result = bytes(
                operands[0][i] if operands[2][i // width] else operands[1][i]
                for i in range(256))
        else:
            raise ValueError(f"oracle has no model for {node.op}")
        if node.results:
            values[node.results[0]] = result
    return [values[value] for value in graph.outputs]


def _logical_lane(parts, logical, lanes, width):
    part, lane = divmod(logical, lanes)
    begin = lane * width
    return parts[part][begin:begin + width]


def _physical_parts(rule, spec):
    count = rule.count if spec.count is N else spec.count
    return physical_parts_vreg(count, spec.element, spec.layout, STORAGE_BITS)


def _payload(logical, width):
    value = (logical * 0x9E3779B1 + 0x5A17) & ((1 << (width * 8)) - 1)
    return value.to_bytes(width, "little")


def _source_parts(rule, width, lanes):
    spec = rule.sources[0]
    count = rule.count if spec.count is N else spec.count
    parts = []
    for part_index, _ in enumerate(_physical_parts(rule, spec)):
        payload = bytearray(256)
        for lane in range(lanes):
            logical = part_index * lanes + lane
            if logical < count:
                begin = lane * width
                payload[begin:begin + width] = _payload(logical, width)
        parts.append(payload)
    return parts


def _index_parts(rule, width, lanes, values):
    spec = rule.sources[1]
    count = rule.count if spec.count is N else spec.count
    sentinel = (1 << (width * 8)) - 1
    parts = []
    for part_index, _ in enumerate(_physical_parts(rule, spec)):
        payload = bytearray(256)
        for lane in range(lanes):
            logical = part_index * lanes + lane
            _put_lane(payload, lane, width,
                      values[logical] if logical < count else sentinel)
        parts.append(payload)
    return parts


def _index_sequences(count, source_count):
    sequences = [
        [i % source_count for i in range(count)],
        [source_count - 1 - (i % source_count) for i in range(count)],
        [0] * count,
        [source_count - 1] * count,
        [(i * 37 + 11) % source_count for i in range(count)],
        [0 if i % 2 == 0 else source_count - 1 for i in range(count)],
    ]
    unique = []
    for sequence in sequences:
        if sequence not in unique:
            unique.append(sequence)
    return unique


def check_rule(rule, graph):
    width = STORAGE_BITS[rule.sources[0].element] // 8
    lanes = 256 // width
    source_count = (rule.sources[0].count
                    if rule.sources[0].count is not N else rule.count)
    source_parts = _source_parts(rule, width, lanes)
    checks = 0
    for values in _index_sequences(rule.count, source_count):
        index_parts = _index_parts(rule, width, lanes, values)
        outputs = evaluate(graph, source_parts + index_parts)
        for lane in range(rule.count):
            actual = _logical_lane(outputs, lane, lanes, width)
            expected = _logical_lane(source_parts, values[lane], lanes, width)
            if actual != expected:
                raise ValueError(
                    f"{rule.pattern}: result lane {lane} selected source lane "
                    f"{values[lane]} incorrectly")
        checks += 1
    return checks


def verify_batch(tool, fragments, logical):
    """Compare default direct and assigned lowering with the physical graph."""
    expected = common.run(tool, common.module(fragments), ())
    source = common.module(logical)
    bound = common.run(tool, source, ("-vmi-layout-assignment",))
    if "pto.vmi.ensure_layout" in bound:
        raise ValueError("contiguous vselr inserted ensure_layout")
    common.compare(expected, common.run(tool, source, ("-vmi-to-vpto",)),
                   "vselr direct")
    common.compare(expected, common.run(tool, bound, ("-vmi-to-vpto",)),
                   "vselr assigned")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    current = ContextVar("vselr_graph")
    vselr.register(registry.pattern, VReg, N, ODSOps(lambda: current.get(), schemas))
    validate_unique_signatures(registry.rules)

    fragments, logical = [], []
    lane_cases = 0
    for rule in registry.rules:
        validate_root(rule, schemas)
        graph, _, _ = common.make_graph(rule, schemas, current)
        lane_cases += check_rule(rule, graph)
        fragments.append(graph.mlir_function(rule.pattern))
        logical.append(common.logical_function(
            rule, tuple(_physical_parts(rule, spec) for spec in rule.results)))
        if len(fragments) == 200:
            verify_batch(tool, fragments, logical)
            fragments.clear()
            logical.clear()
    if fragments:
        verify_batch(tool, fragments, logical)

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "vselr-domain-summary.json").write_text(
            json.dumps({"rules": len(registry.rules),
                        "lane_cases": lane_cases,
                        "default_gate": True}, indent=2) + "\n",
            encoding="utf-8")
    print(f"VSELR_GRAPH_CHECK rules={len(registry.rules)} "
          f"lane_cases={lane_cases} lanes=pass physical=pass assigned=pass "
          "gate=default")


if __name__ == "__main__":
    main()
