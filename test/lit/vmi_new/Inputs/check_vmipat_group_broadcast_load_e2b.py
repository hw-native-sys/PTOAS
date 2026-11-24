# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify cheap E2B alternatives and their independent physical lane map."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path
import check_vmipat_group_broadcast_load_full as c
from patterns import group_broadcast_load, group_broadcast_load_e2b
from check_vmipat_group_store_optimized import bind_scalars
from group_store_exact_oracle import physical_inputs, raw_payload


def verify_lane_graph(rule, graph):
    """Execute the packet producer and compare outputs to an independent layout."""
    spec = rule.results[0]
    bits = c.oracle.g.STORAGE_BITS[spec.element]
    groups = dict(rule.attributes)["num_groups"]
    inverse = {raw_payload(i, 0, bits): i for i in range(rule.count)}
    for offset in (0, 7, -3):
        values = dict(zip(graph.inputs, (0, offset, 1)))
        reads = []
        for node in graph.nodes:
            attrs = dict(node.attrs)
            if node.op != "pto.vlds" or attrs.get("dist") != f"E2B_B{bits}":
                raise ValueError(f"unexpected E2B producer: {node.op}")
            base, start = (values[value] for value in node.operands)
            reads.extend(base + start + i for i in range(8))
            packet = [base + start + lane // (256 // bits)
                      for lane in range(2048 // bits)]
            if len(node.results) != 1:
                raise ValueError("E2B load must produce one packet")
            values[node.results[0]] = packet
        if reads != list(range(offset, offset + 8)):
            raise ValueError("E2B read footprint differs")
        windows = physical_inputs(rule.count, spec.element, spec.layout, 0)
        if len(graph.outputs) != len(windows):
            raise ValueError("E2B output arity differs")
        for output, window in zip(graph.outputs, windows):
            for lane, value in enumerate(window.lanes):
                if value is not None:
                    expected = offset + inverse[value] // (rule.count // groups)
                    if values[output][lane] != expected:
                        raise ValueError(f"{rule.pattern}: E2B output lane differs")


def verify_native(tool, rules, schemas, candidates, *, unassigned=False):
    """Check real root dispatch and the selected graph with constant stride one."""
    m = c.indexed
    g = c.oracle.g
    for rule in rules:
        source = bind_scalars(c.root(rule, "f0"), ("%arg1", "%arg2"), (0, 1))
        if unassigned:
            source = m.LAYOUT_SUFFIX.sub("", source)
        assigned = m.run(tool, c.module([source]),
                         ("-vmi-layout-assignment", "-verify-each", "-mlir-print-op-generic"))
        ids = re.findall(r'pto\.vmipat\.selected = "([^"]+)"', assigned)
        if len(ids) != 1 or ids[0] not in candidates:
            raise ValueError(f"{rule.pattern}: invalid generated selection {ids}")
        forced = bind_scalars(c.root(rule, "f0", selected=True),
                              ("%arg1", "%arg2"), (0, 1))
        for root, expected in ((c.module([forced]), rule), (assigned, candidates[ids[0]])):
            graph = m.make_graph(expected, schemas, g.active_graph)
            reference = bind_scalars(graph.mlir_function(expected.pattern),
                                     [v.name for v in graph.inputs[-2:]], (0, 1))
            flags = ("-canonicalize", "-verify-each", "-mlir-print-op-generic")
            refs = m.parse_functions(m.run(tool, c.module([reference]), flags))
            lowered = m.run(tool, root, ("-vmi-to-vpto", *flags))
            m.check_lowering_residual(lowered, "E2B root")
            m.compare_with_native(refs, m.parse_functions(lowered), [expected])
    print("E2B", len(rules), f"unassigned={unassigned}",
          "default_forced_and_selected_dag=PASS", flush=True)


def verify_stride_guard(tool, rules):
    """Nonunit stride must exclude E2B from both selection and forced lowering."""
    m = c.indexed
    for rule in rules:
        source = bind_scalars(c.root(rule, "f0"), ("%arg1", "%arg2"), (0, 2))
        assigned = m.run(tool, c.module([source]),
                         ("-vmi-layout-assignment", "-verify-each"))
        lowered = m.run(tool, assigned, ("-vmi-to-vpto", "-verify-each"))
        m.check_lowering_residual(lowered, "nonunit group stride")
        forced = bind_scalars(c.root(rule, "f0", selected=True),
                              ("%arg1", "%arg2"), (0, 2))
        rejected = subprocess.run(
            (tool, "-", "-vmi-to-vpto", "-verify-each"),
            input=c.module([forced]), text=True, capture_output=True,
            timeout=60, check=False)
        if rejected.returncode == 0 or (
                "selected VMIPAT implementation no longer matches" not in rejected.stderr):
            raise ValueError(f"{rule.pattern}: invalid forced E2B was not rejected\n"
                             f"{rejected.stderr}")
    print(f"E2B {len(rules)} nonunit_stride_selection_and_rejection=PASS")


def verify_read_boundaries(tool, rules):
    """A four-element allocation must not lose its safe scalar-read candidate."""
    rule = next(rule for rule in rules
                if rule.pattern == "group_e2b_load_f16_memref_g4_d1_64")
    for size, expected_prefix in ((4, "group_brc_load_"), (8, "group_e2b_load_")):
        for view in (False, True):
            verify_read_boundary(tool, rule, size, expected_prefix, view)
    print("E2B tight_and_padded_default_selection=PASS")


def verify_read_boundary(tool, rule, size, expected_prefix, view):
    """Read safety uses the view extent even when the aligned base is larger."""
    m = c.indexed
    source = bind_scalars(c.root(rule, "f0"), ("%arg1", "%arg2"), (0, 1))
    memory_type = m.logical_port_type(rule.sources[0], rule.count)
    if source.count(memory_type) != 2:
        raise ValueError("boundary witness must replace both memref type occurrences")
    layout = ", strided<[1], offset: 3>" if view else ""
    source = source.replace(memory_type, f"memref<{size}xf16{layout}, 6>")
    source = m.LAYOUT_SUFFIX.sub("", source)
    assigned = m.run(tool, c.module([source]),
                     ("-vmi-layout-assignment", "-verify-each", "-mlir-print-op-generic"))
    ids = re.findall(r'pto\.vmipat\.selected = "([^"]+)"', assigned)
    if len(ids) != 1 or not ids[0].startswith(expected_prefix):
        raise ValueError(f"memref<{size}xf16>: unexpected candidate {ids}")
    lowered = m.run(tool, assigned, ("-vmi-to-vpto=load-safety=error", "-verify-each"))
    m.check_lowering_residual(lowered, "E2B allocation boundary")


def main():
    m = c.indexed
    g = c.oracle.g
    parser = argparse.ArgumentParser()
    parser.add_argument("tool")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--read-boundaries", action="store_true")
    args = parser.parse_args()
    tool = shutil.which(args.tool) or args.tool
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    r = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    group_broadcast_load_e2b.register(
        r.pattern,
        g.VReg,
        g.Scalar,
        g.N,
        g.ODSOps(lambda: g.active_graph.get(), schemas),
        g.physical_type,
    )
    if len(r.rules) != 110:
        raise ValueError(f"E2B finite domain changed: {len(r.rules)}")
    for rule in r.rules:
        graph = m.make_graph(rule, schemas, g.active_graph)
        m.run(tool, c.module([graph.mlir_function(rule.pattern)]), ("-verify-each",))
        verify_lane_graph(rule, graph)
    print("E2B", len(r.rules), "physical=PASS lane_mapping=PASS footprint=8_elements")
    if args.native:
        candidates = {rule.pattern: rule for rule in r.rules}
        base = g.Registry(g.LEGAL_ELEMENT_COUNTS)
        group_broadcast_load.register(
            base.pattern, g.VReg, g.Scalar, g.N,
            g.ODSOps(lambda: g.active_graph.get(), schemas), g.physical_type)
        candidates.update((rule.pattern, rule) for rule in base.rules)
        verify_native(tool, r.rules, schemas, candidates)
        verify_native(tool, r.rules, schemas, candidates, unassigned=True)
        verify_stride_guard(tool, r.rules)
    if args.read_boundaries:
        verify_read_boundaries(tool, r.rules)



if __name__ == "__main__":
    main()
