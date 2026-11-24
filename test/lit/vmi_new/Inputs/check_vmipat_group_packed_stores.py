# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the complete packed domain, exact byte writes, and physical graphs.

The expected domain is derived from the public axes, not from the generator:
for each legal N the operation attribute is every positive divisor of N, while
the finite 1/2/4/8 ``num_groups`` spelling belongs only to layout labels.  The
packed family narrows a 32-bit source to an 8-bit destination for all three
signedness spellings, both pointer and contiguous-memref ports, and every
reachable layout.  This covers the new g16/32/64/128/256 rows explicitly.
"""

import argparse
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import group_store_packed
from patterns.lane_mapping import _logical_to_physical, _part_arity
from vmipat_framework import ContiguousMemRefSpec, IdentityMemRefSpec
from matrix_shard import (  # noqa: E402
    add_shard_arguments, resolve_shard, write_record,
)

EXPECTED_SIGNATURES = 8352
EXPECTED_CASES = 33408
EXPECTED_POINTERS = 4176
EXPECTED_MEMREF = 4176
EXPECTED_LARGE_GROUP_RULES = 2376

LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
GROUP_LABEL_COUNTS = (1, 2, 4, 8)
PACKED_SOURCES = ("i32", "si32", "ui32")
PACKED_DESTINATIONS = ("i8", "si8", "ui8")


def operation_groups(count):
    return tuple(group for group in range(1, count + 1) if count % group == 0)


def layout_domain(count):
    layouts = ["contiguous", "contiguous, lane_stride = 2",
               "contiguous, lane_stride = 4"]
    for factor in (2, 4):
        for stride in (1, 2, 4):
            suffix = f", lane_stride = {stride}" if stride != 1 else ""
            layouts.append(f"deinterleaved = {factor}{suffix}")
        layouts.append(f"block_deinterleaved = {factor}")
    if count in GROUP_LABEL_COUNTS:
        for stride in (1, 2, 4):
            suffix = f", lane_stride = {stride}" if stride != 1 else ""
            layouts.append(f"num_groups = {count}{suffix}")
        for slots in (1, 8):
            for stride in (1, 2, 4):
                suffix = f", lane_stride = {stride}" if stride != 1 else ""
                layouts.append(f"num_groups = {count}, slots = {slots}{suffix}")
    return tuple(layouts)


def expected_domain():
    return {(count, source, destination, layout, groups, memref)
            for count in LEGAL_COUNTS
            for layout in layout_domain(count)
            for groups in operation_groups(count)
            for source in PACKED_SOURCES
            for destination in PACKED_DESTINATIONS
            for memref in (False, True)}


def _destination_element(spec):
    return spec.type.split("<", 1)[1].split(",", 1)[0]


def registered_domain(rules):
    def is_memref(spec):
        return isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec))

    return {(rule.count, rule.sources[0].element,
             _destination_element(rule.sources[1]), rule.sources[0].layout,
             dict(rule.attributes)["num_groups"], is_memref(rule.sources[1]))
            for rule in rules}


def require_domain(rules):
    expected = expected_domain()
    actual = registered_domain(rules)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            "packed grouped-store domain mismatch: "
            f"missing={len(missing)} extra={len(extra)} "
            f"first_missing={missing[:2]} first_extra={extra[:2]}")
    group_counts = Counter(signature[4] for signature in actual)
    large = sum(number for group, number in group_counts.items() if group > 8)
    if large != EXPECTED_LARGE_GROUP_RULES:
        raise ValueError(f"packed large-group rules={large}, expected={EXPECTED_LARGE_GROUP_RULES}")
    pointers = sum(not signature[5] for signature in actual)
    memrefs = len(actual) - pointers
    if (pointers, memrefs) != (EXPECTED_POINTERS, EXPECTED_MEMREF):
        raise ValueError(f"packed ports changed: pointers={pointers} memrefs={memrefs}")
    return dict(group_counts={str(group): group_counts[group]
                              for group in sorted(group_counts)},
                large_group_rules=large,
                layout_counts=[len(layout_domain(count)) for count in LEGAL_COUNTS],
                pointers=pointers, memrefs=memrefs, domain_oracle="PASS")


def evaluate(graph, payload, offset, stride):
    values = dict(zip(graph.inputs, (*payload, 0, offset, stride)))
    writes = []
    for node in graph.nodes:
        args = [values[v] for v in node.operands]
        attrs = dict(node.attrs)
        if node.op == "pto.constant":
            out = [int(attrs["value"].text.split()[0])]
        elif node.op == "pto.addi":
            out = [sum(args)]
        elif node.op == "pto.muli":
            out = [args[0] * args[1]]
        elif node.op == "pto.vpack":
            assert attrs["part"] == "LOWER"
            bits = 16 if "ui16" in node.results[0].type else 8
            # VPACK LOWER keeps the low half of each lane in order. The
            # remaining half-register is deliberately poisoned, not zeroed.
            data = [None if value is None else value & ((1 << bits) - 1)
                    for value in args[0]]
            out = [data + [None] * len(data)]
        elif node.op == "pto.pset_b8":
            out = [attrs["pattern"]]
        elif node.op == "pto.vdup":
            assert args[1] == "PAT_ALL"
            out = [args[0]]  # A broadcast selector needs only its scalar.
        elif node.op == "pto.vselr":
            assert 0 <= args[1] < len(args[0]), "selector out of bounds"
            assert args[0][args[1]] is not None, "selector read poison lane"
            out = [[args[0][args[1]]]]  # Only lane zero is observed by 1PT.
        elif node.op == "pto.vsts":
            assert attrs["dist"] == "1PT_B8"
            # Hardware ignores the predicate for 1PT, but the generated
            # graph deliberately uses PAT_VL1; keep that contract explicit.
            assert args[3] == "PAT_VL1"
            assert args[0][0] is not None, "store read poison lane"
            assert 0 <= args[0][0] <= 255, "store value is not a byte"
            writes.append((args[2], args[0][0]))
            out = []
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, out))
    return writes



def check_roots(registry, tool, output_dir, mode, schemas, ops, rules=None):
    """Compare every forced and naturally selected graph with actual lowering."""
    from patterns import ensure_layout, group_store
    from check_vmipat_group_store_exact import build, physical_verify, root_verify

    complete = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    group_store.register(complete.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
    candidates = {rule.pattern: rule for rule in complete.rules}
    if len(registry.rules) != EXPECTED_SIGNATURES:
        raise ValueError(f"packed grouped-store domain must contain {EXPECTED_SIGNATURES} signatures")
    ensure_registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ensure_layout.register(ensure_registry.pattern, g.VReg, g.N, ops)
    ensure_candidates = {rule.pattern: rule for rule in ensure_registry.rules}
    bridge_cache = {}
    numeric_stats = {"bridges": 0, "numeric": 0, "numeric_skipped": 0}
    selected = list(registry.rules if rules is None else rules)
    batches = 0
    for start in range(0, len(selected), 32):
        batch = selected[start:start + 32]
        fragments = [build(rule, schemas, exact=False).mlir_function(rule.pattern)
                     for rule in batch]
        expected = physical_verify(tool, fragments)
        root_verify(tool, batch, expected, schemas, candidates, ensure_candidates,
                    bridge_cache, numeric_stats)
        batches += 1
        if batches % 8 == 0:
            print(f"GROUP_PACKED_ROOTS progress={start + len(batch)}/{len(selected)}",
                  flush=True)
    summary = (f"GROUP_PACKED_ROOTS mode={mode} signatures={len(selected)} "
               f"total_signatures={EXPECTED_SIGNATURES} batches={batches} "
               "verified_lowering=pass forced_dag=pass selected_dag=pass "
               f"numeric_compositions={numeric_stats['numeric']} "
               f"composition_bridges={numeric_stats['bridges']}")
    (output_dir / "root-summary.txt").write_text(summary + "\n")
    print(summary)
    return len(selected), batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--root-mode", choices=("strict", "default"))
    parser.add_argument("--semantics-only", action="store_true")
    add_shard_arguments(parser)
    args = parser.parse_args()
    executable = shutil.which(args.tool)
    if executable is None:
        raise RuntimeError(f"missing tool {args.tool}")
    tool = Path(executable).resolve()
    schemas = g.load_schemas(tool.parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    group_store_packed.register(registry.pattern, g.VReg, g.Scalar, g.N,
                                ops, g.physical_type)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    domain = require_domain(registry.rules)
    plan, rules = resolve_shard("group_packed_store", registry.rules, args,
                                expected_count=len(registry.rules))
    print("GROUP_PACKED_DOMAIN "
          f"signatures={len(registry.rules)} pointers={domain['pointers']} "
          f"memrefs={domain['memrefs']} "
          f"large_group_rules={domain['large_group_rules']} "
          f"groups={','.join(domain['group_counts'])} "
          f"layout_counts={','.join(map(str, domain['layout_counts']))} "
          "operation_groups=positive-divisors layout_groups=1/2/4/8", flush=True)
    if args.root_mode:
        check_roots(registry, tool, args.output_dir, args.root_mode, schemas, ops,
                    rules=rules)
        if plan is not None:
            if args.shard_record:
                write_record(args.shard_record, plan,
                             phases=(f"roots-{args.root_mode}",))
            print(plan.marker(), flush=True)
        return
    signatures = set()
    batch = []
    checks = batches = 0

    def verify_batch():
        nonlocal batches
        path = args.output_dir / f"physical-{batches}.mlir"
        path.write_text("module {\n" + "\n".join(batch) + "\n}\n")
        result = subprocess.run([str(tool), str(path), "-verify-each"],
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(f"{path}: {result.stderr}")
        batches += 1
        batch.clear()

    for rule in rules:
        g.validate_root(rule, schemas)
        spec = rule.sources[0]
        groups = dict(rule.attributes)["num_groups"]
        signature = (rule.count, spec.element, spec.layout, groups,
                     str(rule.sources[1]))
        assert signature not in signatures, signature
        signatures.add(signature)
        assert not rule.operand_conditions
        ports = g.physical_source_groups(rule)
        graph = g.Graph(schemas, tuple(t for port in ports for t in port))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, ports)
        finally:
            g.active_graph.reset(token)
        graph.finish(outputs, ())
        # Independently use the generic VReg logical-to-physical mapper to
        # populate carriers, rather than the pattern's source_windows helper.
        payload = [[None] * 64 for _ in ports[0]]
        logical_values = [((i * 73 + 0x91) & 255) | (0xAB1234 << 8)
                          for i in range(rule.count)]
        if spec.element == "si32":
            logical_values = [value - (1 << 32) for value in logical_values]
        for logical, value in enumerate(logical_values):
            part, chunk, lane = _logical_to_physical(
                rule.count, spec.element, spec.layout, logical)
            flat = sum(_part_arity(rule.count, spec.element, spec.layout, p)
                       for p in range(part)) + chunk
            payload[flat][lane] = value
        row_size = rule.count // groups
        for offset, stride in ((0, row_size), (1, 3), (31, 0), (4096, -17)):
            expected = [(offset + (i // row_size) * stride + i % row_size,
                         value & 255) for i, value in enumerate(logical_values)]
            actual = evaluate(graph, payload, offset, stride)
            if actual != expected:
                raise ValueError(f"{rule.pattern}/{offset}/{stride}: ordered byte writes differ")
            # Ordered writes imply the same final bytes even for overlapping
            # rows. Guard bytes around the full footprint remain untouched.
            memory = {i: 0xCC for i in range(-128, 4608)}
            reference = memory.copy()
            for address, value in actual:
                memory[address] = value
            for address, value in expected:
                reference[address] = value
            if memory != reference:
                raise ValueError(f"{rule.pattern}: final memory or guard bytes differ")
            checks += 1
        if args.semantics_only:
            continue
        batch.append(graph.mlir(rule.pattern))
        if len(batch) == 32:
            verify_batch()
    if batch:
        verify_batch()
    if len(signatures) != len(rules) or checks != len(rules) * 4:
        raise ValueError(f"packed grouped-store shard has signatures={len(signatures)} "
                         f"cases={checks}, expected {len(rules)}/{len(rules) * 4}")
    suffix = ""
    if plan is not None:
        suffix = (f" shard={plan.shard_index}/{plan.shard_count}"
                  f" total_signatures={plan.total_rules} domain_fp={plan.domain_fingerprint}")
    print(f"GROUP_PACKED_STORES signatures={len(signatures)} cases={checks} "
          f"physical_batches={batches} byte_writes=exact" + suffix)
    if plan is not None:
        if args.shard_record:
            write_record(args.shard_record, plan, phases=("semantics", "physical"))
        print(plan.marker(), flush=True)


if __name__ == "__main__":
    main()
