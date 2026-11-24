# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify explicit channel graphs and all channel lane identities."""

import argparse
from contextvars import ContextVar
from dataclasses import replace
import itertools
from pathlib import Path
import shutil

import check_vmipat_zip_unzip as common
from check_vmipat_interleave import evaluate
from patterns import channel_merge, channel_split
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import N, ODSOps, Registry, VReg, load_schemas
from vmipat_gen import validate_root, validate_unique_signatures


def check_lanes(rule, graph, groups, output_groups):
    sources = [replace(spec, count=rule.count) if spec.count is N else spec for spec in rule.sources]
    results = [replace(spec, count=rule.count) if spec.count is N else spec for spec in rule.results]
    inputs = [[(part, byte) for byte in range(256)] for part in range(len(graph.inputs))]
    outputs = evaluate(graph, inputs)
    original, offset = [], 0
    for spec, group in zip(sources, groups):
        original.append(common.lane_bytes(spec, inputs[offset:offset + len(group)]))
        offset += len(group)
    actual, offset = [], 0
    for spec, group in zip(results, output_groups):
        actual.append(common.lane_bytes(spec, outputs[offset:offset + len(group)]))
        offset += len(group)
    if rule.op == "pto.vmi.channel_split":
        expected = [original[0][channel::len(results)] for channel in range(len(results))]
    else:
        expected = [list(itertools.chain.from_iterable(zip(*original)))]
    if actual != expected:
        raise ValueError(f"channel logical lane identity mismatch: {rule.pattern}")



def check_domain(rules):
    """Match the executable mainline domain, including rejected partial groups."""
    expected = set()
    for op in ("pto.vmi.channel_split", "pto.vmi.channel_merge"):
        for element, bits in STORAGE_BITS.items():
            for channels in (2, 4):
                for count in LEGAL_ELEMENT_COUNTS:
                    if count % channels or count // channels not in LEGAL_ELEMENT_COUNTS:
                        continue
                    expected.add((op, element, channels, count, f"deinterleaved = {channels}"))
                    if count * bits % (channels * 2048) == 0:
                        expected.add((op, element, channels, count, "contiguous"))
    actual = set()
    for rule in rules:
        split = rule.op == "pto.vmi.channel_split"
        packed = rule.sources[0] if split else rule.results[0]
        channels = len(rule.results) if split else len(rule.sources)
        actual.add((rule.op, packed.element, channels, rule.count, packed.layout))
    if actual != expected:
        raise ValueError(f"channel domain mismatch: missing={expected - actual}, extra={actual - expected}")


def check_cost_roles(rule, graph):
    split = rule.op == "pto.vmi.channel_split"
    packed = rule.sources[0] if split else rule.results[0]
    expected = "deinterleave" if split else "interleave"
    if packed.layout == "contiguous":
        if not graph.nodes or any(node.role != expected for node in graph.nodes):
            raise ValueError(f"channel conversion role mismatch: {rule.pattern}")
    elif graph.nodes:
        raise ValueError(f"channel forwarding must not emit instructions: {rule.pattern}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--assigned", action="store_true")
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    current = ContextVar("channel_graph")
    pto = ODSOps(lambda: current.get(), schemas)
    channel_split.register(registry.pattern, VReg, N, pto)
    channel_merge.register(registry.pattern, VReg, N, pto)
    validate_unique_signatures(registry.rules)
    check_domain(registry.rules)
    fragments, logical = [], []
    for rule in registry.rules:
        validate_root(rule, schemas)
        graph, groups, outputs = common.make_graph(rule, schemas, current)
        check_lanes(rule, graph, groups, outputs)
        check_cost_roles(rule, graph)
        fragments.append(graph.mlir_function(rule.pattern))
        logical.append(common.logical_function(rule, outputs))
    expected = common.run(tool, common.module(fragments), ())
    if args.assigned:
        source = common.module(logical)
        direct = common.run(tool, source, ("-vmi-to-vpto",))
        common.compare(expected, direct, "channels direct graph differs")
        assigned = common.run(tool, source,
                              ("-vmi-layout-assignment",))
        lowered = common.run(tool, assigned, ("-vmi-to-vpto",))
        common.compare(expected, lowered, "channels assigned graph differs")
    print(f"CHANNEL_CHECK rules={len(registry.rules)} lanes=pass physical=pass"
          f" assigned={'pass' if args.assigned else 'skipped'}")


if __name__ == "__main__":
    main()
