# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exhaustive ensure-mask SSA, sparse-coordinate and default-root checks.

root_mode retains manifest phase labels; all native calls use default lowering.
"""

import argparse
from contextvars import ContextVar
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from arity_contract import parse_layout  # noqa: E402
from patterns import ensure_masks, ensure_masks_residual  # noqa: E402
from type_expansion import LEGAL_ELEMENT_COUNTS  # noqa: E402
from vmipat_framework import Graph, Mask, N, ODSOps, Registry, load_schemas  # noqa: E402
from vmipat_gen import physical_part_types, physical_source_groups, validate_root  # noqa: E402
import vmipat_lane_oracle as reference  # noqa: E402
from check_vmipat_ensure_masks import _logical_function, _module, _run, compare  # noqa: E402
import matrix_shard  # noqa: E402
import residual_mask_shard  # noqa: E402


def oracle(count, bits, layout, raw=False):
    # Independently invert the DATA layout, then compare byte positions.
    fields = reference._layout_fields(layout)
    # No-slots group DATA is compact, but its MASK carrier retains the
    # declared granularity times stride. Use a strided dense byte map here
    # to compute predicate positions, not to change the data placement.
    if fields[0] == "num_groups" and fields[3] == 0:
        layout = f"contiguous, lane_stride = {fields[2]}"
    data_parts, _ = reference._flat_map(count, f"i{bits}", layout)
    width = bits if raw else min(bits * fields[2], 32)
    points = []
    for logical in range(count):
        part, chunk, lane = reference._logical_physical(
            count, f"i{bits}", layout, logical
        )
        flat = reference._flat(count, f"i{bits}", layout, part, chunk)
        assert lane * bits % width == 0
        points.append((flat, lane * bits // width))
    return width, len(data_parts), points


def evaluate(graph, inputs):
    values = dict(zip(graph.inputs, inputs))
    for node in graph.nodes:
        op = node.op
        args = [values[v] for v in node.operands]
        attrs = dict(node.attrs)
        if op.startswith("pto.pset_b"):
            size = 2048 // int(node.results[0].type.split("b")[1].rstrip(">"))
            token = attrs["pattern"]
            n = (
                size
                if token == "PAT_ALL"
                else 0
                if token == "PAT_ALLF"
                else int(token[6:])
            )
            result = [[int(i < n) for i in range(size)]]
        elif op.startswith("pto.pdintlv_b"):
            combined = args[0] + args[1]
            result = [combined[::2], combined[1::2]]
        elif op.startswith("pto.pintlv_b"):
            combined = [x for pair in zip(args[0], args[1]) for x in pair]
            size = len(args[0])
            result = [combined[:size], combined[size:]]
        elif op == "pto.punpack":
            half = len(args[0]) // 2
            result = [args[0][:half] if attrs["part"] == "LOWER" else args[0][half:]]
        elif op == "pto.ppack":
            zeros = [0] * len(args[0])
            result = [args[0] + zeros if attrs["part"] == "LOWER" else zeros + args[0]]
        elif op == "pto.por":
            result = [
                [
                    1 if a == 1 or b == 1 else None if a is None or b is None else 0
                    for a, b in zip(args[0], args[1])
                ]
            ]
        elif op == "pto.constant":
            result = [int(attrs["value"].text.split(":")[0])]
        elif op == "pto.maxi":
            result = [max(args)]
        elif op == "pto.mini":
            result = [min(args)]
        elif op == "pto.index_cast":
            result = args
        elif op.startswith("pto.plt_b"):
            width = int(op.removeprefix("pto.plt_b"))
            size = 2048 // width
            live = max(0, min(size, args[0]))
            result = [[int(i < live) for i in range(size)], max(0, args[0] - size)]
        else:
            raise ValueError(op)
        assert len(result) == len(node.results)
        values.update(zip(node.results, result))
    return [values[v] for v in graph.outputs]


def poison_input(spec, payload):
    width, parts, points = spec
    result = [[None] * (2048 // width) for _ in range(parts)]
    for (part, lane), value in zip(points, payload):
        result[part][lane] = value
    return result


def check_output(result, spec, payload, holes=True):
    width, parts, points = spec
    assert len(result) == parts
    expected = [[0] * (2048 // width) for _ in range(parts)]
    for (part, lane), value in zip(points, payload):
        expected[part][lane] = value
    if holes:
        assert result == expected
    else:
        for (part, lane), value in zip(points, payload):
            assert result[part][lane] == value


def expected_signatures():
    """Independent finite public domain; no generator layout enumeration."""
    result = set()
    for count in (1, 2, 4, 8, 64, 128, 256):
        layouts = [
            base + (f", lane_stride = {stride}" if stride != 1 else "")
            for base in ("contiguous", "deinterleaved = 2", "deinterleaved = 4")
            for stride in (1, 2, 4)
        ]
        layouts += ["block_deinterleaved = 2", "block_deinterleaved = 4"]
        if count in (1, 2, 4, 8):
            layouts += [
                f"num_groups = {count}" +
                (f", lane_stride = {stride}" if stride != 1 else "")
                for stride in (1, 2, 4)
            ]
            layouts += [
                f"num_groups = {count}, slots = {slots}, lane_stride = {stride}"
                for slots in (1, 8)
                for stride in (1, 2, 4)
            ]
        specs = [
            (f"b{bits}", parse_layout(layout))
            for bits in (8, 16, 32)
            for layout in layouts
        ]
        for source in specs:
            for target in specs:
                result.add(("pto.vmi.ensure_mask_granularity", count, source, target))
                if source[0] == target[0]:
                    result.add(("pto.vmi.ensure_mask_layout", count, source, target))
    return result


def build_domain(tool):
    """Build and fully validate the complete 23556/47112 residual domain.

    The independent expected set is derived from the finite public layout
    domain, not from generator enumeration.  Both set equality and the
    candidate count are checked, so an omitted, extra, or duplicate signature
    is rejected before any shard is selected.
    """
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    active_graph = ContextVar("residual_mask_graph")
    pto = ODSOps(lambda: active_graph.get(), schemas)
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    ensure_masks.register(registry.pattern, Mask, N, pto)
    old_ids = {rule.pattern for rule in registry.rules}
    if len(old_ids) != 665:
        raise ValueError("the legal inexpensive ensure-mask baseline changed")
    ensure_masks_residual.register(registry.pattern, Mask, N, pto)
    found = set()
    for rule in registry.rules:
        source, result = rule.sources[0], rule.results[0]
        found.add(
            (
                rule.op,
                rule.count,
                (source.granularity, parse_layout(source.layout)),
                (result.granularity, parse_layout(result.layout)),
            )
        )
    expected = expected_signatures()
    if found != expected or len(registry.rules) != len(expected):
        raise ValueError(
            f"ensure-mask domain mismatch: missing={len(expected - found)} "
            f"extra={len(found - expected)} candidates={len(registry.rules)}"
        )
    return schemas, active_graph, registry, old_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--root-mode", choices=("strict", "default"))
    parser.add_argument("--semantics-only", action="store_true")
    matrix_shard.add_shard_arguments(parser)
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    if args.root_mode and args.semantics_only:
        raise ValueError("strict root checking requires native verification")
    sharded = args.shard_index is not None or args.shard_count is not None
    if sharded and args.semantics_only:
        raise ValueError("sharded phases require the native lowering checks")
    schemas, active_graph, registry, old_ids = build_domain(tool)
    plan, selected = matrix_shard.resolve_shard(
        residual_mask_shard.MATRIX,
        registry.rules,
        args,
        expected_count=residual_mask_shard.EXPECTED_CANDIDATES,
    )
    if plan is None and args.shard_record is not None:
        raise ValueError("--shard-record requires --shard-index and --shard-count")
    run_id = None
    if plan is not None:
        run_id = os.environ.get("PTOAS_LIT_RUN_ID")
        if not run_id:
            raise ValueError("a sharded phase record requires PTOAS_LIT_RUN_ID")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    physical_batch, root_batch = [], []
    batches = semantics = 0
    positions = {rule.pattern: index for index, rule in enumerate(registry.rules)}

    def flush():
        nonlocal batches
        if not physical_batch:
            return
        physical = _module(physical_batch)
        (args.output_dir / f"physical-{batches}.mlir").write_text(physical)
        canonical = _run(tool, physical, ())
        if args.root_mode:
            logical = _module(root_batch)
            (args.output_dir / f"root-{batches}.mlir").write_text(logical)
            lowered = _run(tool, logical, ("-vmi-to-vpto",))
            (args.output_dir / f"lowered-{batches}.mlir").write_text(lowered)
            compare(canonical, lowered, f"{args.root_mode} ensure-mask batch {batches}")
            assigned = _run(tool, logical, ("-vmi-layout-assignment",))
            (args.output_dir / f"assigned-{batches}.mlir").write_text(assigned)
            assigned_lowered = _run(tool, assigned, ("-vmi-to-vpto",))
            (args.output_dir / f"assigned-lowered-{batches}.mlir").write_text(
                assigned_lowered
            )
            compare(
                canonical, assigned_lowered, f"assigned ensure-mask batch {batches}"
            )
        physical_batch.clear()
        root_batch.clear()
        batches += 1

    for rule in selected:
        index = positions[rule.pattern]
        groups = physical_source_groups(rule)
        inputs = tuple(typ for group in groups for typ in group)
        outputs = tuple(
            typ
            for spec in rule.results
            for typ in physical_part_types(spec, rule.count)
        )
        graph = Graph(schemas, inputs)
        token = active_graph.set(graph)
        try:
            graph.finish(rule.emit(graph.inputs, groups), outputs)
        finally:
            active_graph.reset(token)
        validate_root(rule, schemas, graph)
        source, result = rule.sources[0], rule.results[0]
        source_spec = oracle(rule.count, int(source.granularity[1:]), source.layout)
        result_spec = oracle(rule.count, int(result.granularity[1:]), result.layout)
        for mode in (0, 1):
            payload = [
                int(
                    ((lane * 31 + index) % 11 < 5)
                    if mode == 0
                    else lane == rule.count - 1
                )
                for lane in range(rule.count)
            ]
            actual = evaluate(graph, poison_input(source_spec, payload))
            check_output(
                actual,
                result_spec,
                payload,
                holes=bool(graph.nodes) and rule.pattern not in old_ids,
            )
            semantics += 1
        if not args.semantics_only:
            physical_batch.append(graph.mlir_function(rule.pattern))
            root_batch.append(_logical_function(rule))
            if len(physical_batch) >= 96:
                flush()
    flush()
    if plan is not None:
        matrix_shard.write_record(
            args.shard_record,
            plan,
            phases=residual_mask_shard.phase_subchecks(args.root_mode),
            run_id=run_id,
        )
    shard_info = (
        f" shard={plan.shard_index}/{plan.shard_count}" if plan is not None else ""
    )
    print(
        f"ENSURE_MASK_RESIDUAL candidates={len(registry.rules)} semantics={semantics} "
        f"batches={batches} mode={args.root_mode or 'graph'}{shard_info}"
    )


if __name__ == "__main__":
    main()
