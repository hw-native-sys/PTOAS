# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify all combined-memory candidates and actual assigned compositions.

The numerical oracle lives in check_vmipat_memory_combined.py. This checker
connects registered graphs to native direct and solver-selected lowering.
"""
import argparse
from pathlib import Path
import shutil

import check_vmipat_elementwise_full as shared
import check_vmipat_indexed_layouts as indexed
import producer_assignment as assignment
from check_vmipat_store_composition import compose_operand_graphs
from check_vmipat_store_conditions import bind_scalars
from patterns import (ensure_layout, ensure_masks, ensure_masks_residual,
                      memory_basic, memory_combined_layouts)

g = shared.gen
BRIDGE_OPS = ("pto.vmi.ensure_layout", "pto.vmi.ensure_mask_layout")


def aligned(rule):
    return any(condition == "aligned32" for _, condition in rule.operand_conditions)


def root_function(rule, name, selected, witnesses=None):
    types = [indexed.logical_port_type(spec, rule.count) for spec in rule.sources]
    results = [spec.type_name(rule.count) for spec in rule.results]
    arguments = [f"%arg{i}: {typ}" for i, typ in enumerate(types)]
    operands = []
    prefix = []
    for i, typ in enumerate(types):
        constant = aligned(rule) and typ == "index"
        if constant:
            prefix.append(f"%zero{i} = arith.constant 0 : index")
        operands.append(f"%zero{i}" if constant else f"%arg{i}")
    for position, witness in (witnesses or {}).items():
        prefix.append(f'%active{position} = arith.constant {rule.count} : index')
        prefix.append(f'%mask{position} = "pto.vmi.create_mask"(%active{position}) '
                      f'{{pto.vmipat.selected = "{witness.pattern}"}} : (index) -> {types[position]}')
        operands[position] = f"%mask{position}"
    values = ", ".join(f"%r{i}" for i in range(len(results)))
    returned_types = ", ".join(results)
    lhs = f"{values} = " if results else ""
    attrs = f' {{pto.vmipat.selected = "{rule.pattern}"}}' if selected else ""
    operation = (f'{lhs}"{rule.op}"({", ".join(operands)}){attrs} : '
                 f'({", ".join(types)}) -> ({returned_types})')
    end = f"return {values} : {returned_types}" if results else "return"
    return (f'func.func @{name}({", ".join(arguments)}) -> ({returned_types}) {{ '
            + " ".join(prefix + [operation, end]) + " }")


def composition(function, original, by_id, bridge_index, schemas, graph, tool=None):
    nodes = function.op_node(original.op)
    if len(nodes) != 1:
        raise ValueError("assignment changed root count")
    node = nodes[0]
    candidate = by_id[node.attrs_dict()["pto.vmipat.selected"].strip('"')]
    if candidate.op != original.op:
        raise ValueError("selected candidate root differs")
    expected_types = tuple(indexed.logical_port_type(spec, candidate.count)
                           for spec in candidate.sources)
    if tuple(value.type for value in node.operands) != expected_types:
        raise ValueError("selected operand types differ")
    original_types = tuple(indexed.logical_port_type(spec, original.count)
                           for spec in original.sources)
    if tuple(value.type for value in function.arguments) != original_types:
        raise ValueError("assignment changed root ABI")
    definitions = {value.name: item for item in function.nodes for value in item.results}
    bridges = {}
    scalars = {}
    used = {node.line}
    for position, value in enumerate(node.operands):
        if value.name == function.arguments[position].name:
            continue
        producer = definitions[value.name]
        used.add(producer.line)
        if producer.op == "arith.constant" and value.type == "index":
            if producer.attrs_dict().get("value") != "0 : index" or not aligned(original):
                raise ValueError("unexpected scalar witness")
            scalars[position] = 0
            continue
        if producer.op not in BRIDGE_OPS:
            raise ValueError(f"unexpected assigned operation {producer.op}")
        if producer.operands != (function.arguments[position],):
            raise ValueError("swapped bridge input")
        matches = bridge_index[(producer.op, producer.operands[0].type, value.type)]
        if len(matches) != 1:
            if tool is None:
                raise ValueError("ambiguous bridge requires independent assignment")
            source_type = producer.operands[0].type
            target_type = value.type
            probe = (f'func.func @bridge(%arg: {source_type}) -> {target_type} {{ '
                     f'%r = "{producer.op}"(%arg) : ({source_type}) -> {target_type} '
                     f'return %r : {target_type} }}')
            output = shared.common.run(tool, shared.common.module([probe]),
                                       ("-vmi-layout-assignment", "-mlir-print-op-generic"))
            probes = assignment.parse_module(output)
            if len(probes) != 1:
                raise ValueError("independent bridge assignment changed function count")
            selected_nodes = probes[0].op_node(producer.op)
            if len(selected_nodes) != 1:
                raise ValueError("independent bridge assignment changed root count")
            identifier = selected_nodes[0].attrs_dict()["pto.vmipat.selected"].strip('"')
            matches = [rule for rule in matches if rule.pattern == identifier]
            if len(matches) != 1:
                raise ValueError("independent bridge selection is outside signature candidates")
        bridge = matches[0]
        bridges[position] = (bridge, graph(bridge))
    if used != {item.line for item in function.nodes}:
        raise ValueError("unaccounted assigned nodes")
    if tuple(function.results) != tuple(node.results):
        raise ValueError("assignment changed return wiring")
    return compose_operand_graphs(original, candidate, graph(candidate), bridges, schemas, scalars)


def verify_batch(tool, schemas, batch, by_id, bridge_index, mask_witnesses=None):
    from check_vmipat_mask_witness import bind_masks, strip_mask_witnesses

    cache = {}
    mask_witnesses = mask_witnesses or {}

    def witnesses(rule):
        return mask_witnesses.get(rule.pattern, {})

    def graph(rule):
        if rule.pattern not in cache:
            cache[rule.pattern] = g.build_rule_graph(rule, schemas)[0]
        return cache[rule.pattern]

    direct_fragments = []
    for rule in batch:
        text = bind_masks(rule, graph(rule), witnesses(rule), schemas, graph).mlir_function(rule.pattern)
        if aligned(rule):
            positions = []
            cursor = 0
            for spec, group in zip(rule.sources, g.physical_source_groups(rule)):
                if spec.type_name(rule.count) == "index":
                    positions.append(f"%arg{cursor}")
                cursor += len(group)
            text = bind_scalars(text, positions, [0] * len(positions))
        direct_fragments.append(text)
    flags = ("-canonicalize", "-mlir-print-op-generic")
    expected = shared.common.run(tool, shared.common.module(direct_fragments), flags)
    direct_source = shared.common.module([
        root_function(rule, f"f{i}", True, witnesses(rule)) for i, rule in enumerate(batch)])
    direct = shared.common.run(tool, direct_source, ("-vmi-to-vpto", "-mlir-print-op-generic"))
    indexed.compare_with_native(indexed.parse_functions(expected), indexed.parse_functions(direct), batch)
    source = shared.common.module([
        root_function(rule, f"f{i}", False, witnesses(rule)) for i, rule in enumerate(batch)])
    assigned = shared.common.run(tool, source, ("-vmi-layout-assignment", "-mlir-print-op-generic"))
    functions = {item.name: item for item in assignment.parse_module(assigned)}
    if len(functions) != len(batch):
        raise ValueError("assignment changed function count")
    compositions = []
    for i, rule in enumerate(batch):
        function = strip_mask_witnesses(functions[f"f{i}"], rule, witnesses(rule))
        composed = composition(function, rule, by_id, bridge_index, schemas, graph, tool)
        compositions.append(bind_masks(rule, composed, witnesses(rule), schemas, graph)
                            .mlir_function(rule.pattern))
    expected = shared.common.run(tool, shared.common.module(compositions), flags)
    lowered = shared.common.run(tool, assigned, ("-vmi-to-vpto", "-mlir-print-op-generic"))
    indexed.check_lowering_residual(lowered, "combined memory")
    indexed.compare_with_native(indexed.parse_functions(expected), indexed.parse_functions(lowered), batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= 64:
        parser.error("require 0 <= shard < shards <= 64")
    tool = shutil.which(args.tool)
    if tool is None:
        parser.error("missing pto-test-opt")
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    pto = g.ODSOps(g.active_graph.get, schemas)
    memory_combined_layouts.register(registry.pattern, g.VReg, g.Mask, g.Scalar, g.N, pto, g.STORAGE_BITS)
    rules = sorted(registry.rules, key=lambda rule: rule.pattern)
    if len(rules) != 10368 or len({rule.pattern for rule in rules}) != len(rules):
        raise ValueError("combined memory domain changed")
    extra = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    memory_basic.register(extra.pattern, g.VReg, g.Mask, g.Scalar, g.N, pto, g.physical_type)
    ensure_layout.register(extra.pattern, g.VReg, g.N, pto)
    ensure_masks.register(extra.pattern, g.Mask, g.N, pto)
    ensure_masks_residual.register(extra.pattern, g.Mask, g.N, pto)
    by_id = {rule.pattern: rule for rule in rules + extra.rules}
    bridge_index = {}
    for rule in extra.rules:
        if rule.op in BRIDGE_OPS:
            key = (rule.op, rule.sources[0].type_name(rule.count), rule.results[0].type_name(rule.count))
            bridge_index.setdefault(key, []).append(rule)
    selected = rules[args.shard::args.shards]
    for offset in range(0, len(selected), 32):
        verify_batch(tool, schemas, selected[offset:offset + 32], by_id, bridge_index)
    print(f"COMBINED_E2E shard={args.shard}/{args.shards} rules={len(selected)} "
          "total=10368 direct=pass assigned_composition=pass")


if __name__ == "__main__":
    main()
