# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay scalar group-load graphs and prove their complete registered domain.

The checker has three independent jobs:

1. Replay every generated scalar-block and scalar-row graph, comparing all
   physical reads and all valid destination lanes.  A count above one carrier
   must produce every ``source_windows`` output; ``zip`` truncation would hide
   a missing physical part.
2. Validate the affine read envelope of every group for positive, zero and
   negative strides.  Scalar rows deliberately carry no row-stride condition,
   so negative, zero and dynamic strides are admissible exactly when their
   envelope bounds are proven.
3. Derive the legal partial-group domain from the verifier contract (every
   positive divisor of the logical lane count) and prove that every signature
   is registered.  The 451 count>8 / groups<=8 signatures that the historical
   layout-label loop omitted, and the 576 signatures with groups above eight,
   are both part of this set.  Full-chunk groups stay on the existing
   full-chunk plan and must not grow a duplicate scalar fallback.
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import group_load
from patterns.reductions import source_windows
from vmipat_framework import IdentityMemRefSpec


# The paired packed storage types have no identity-memref port today.
_PACKED_MEMREF_EXCLUSIONS = ("!pto.hif8x2", "!pto.bf16x2")
_LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)


def contract_group_counts(count):
    """Every num_groups value the group_load verifier accepts for ``count``.

    ``verifyNumGroups`` admits exactly the positive divisors of the logical
    lane count.  Derive that set here from the contract instead of importing
    the generator's enumeration helper, so this checker stays independent.
    """
    assert count > 0
    return tuple(groups for groups in range(1, count + 1)
                 if count % groups == 0)


def source_kind(rule):
    return ("identity_memref" if isinstance(rule.sources[0], IdentityMemRefSpec)
            else "ptr")


def signature(rule):
    return (rule.count, rule.results[0].element,
            dict(rule.attributes)["num_groups"], source_kind(rule))


def expected_short_row_signatures():
    """All legal partial-group (group_size < one carrier) signatures."""
    signatures = set()
    for element, bits in g.STORAGE_BITS.items():
        lanes = 2048 // bits
        for count in _LEGAL_COUNTS:
            for groups in contract_group_counts(count):
                if count // groups >= lanes:
                    continue
                signatures.add((count, element, groups, "ptr"))
                if element not in _PACKED_MEMREF_EXCLUSIONS:
                    signatures.add((count, element, groups, "identity_memref"))
    return signatures


def expected_full_chunk_signatures():
    """All legal full-chunk signatures already covered by the F2 plan."""
    signatures = set()
    for element, bits in g.STORAGE_BITS.items():
        lanes = 2048 // bits
        for count in _LEGAL_COUNTS:
            for groups in contract_group_counts(count):
                group_size = count // groups
                if group_size < lanes or group_size % lanes != 0:
                    continue
                signatures.add((count, element, groups, "ptr"))
                if element not in _PACKED_MEMREF_EXCLUSIONS:
                    signatures.add((count, element, groups, "identity_memref"))
    return signatures


def expected_all_signatures():
    """Every legal contiguous group-load signature (packed memref excluded)."""
    signatures = set()
    for element in g.STORAGE_BITS:
        for count in _LEGAL_COUNTS:
            for groups in contract_group_counts(count):
                signatures.add((count, element, groups, "ptr"))
                if element not in _PACKED_MEMREF_EXCLUSIONS:
                    signatures.add((count, element, groups, "identity_memref"))
    return signatures


def registered_signatures(rules, marker):
    return {signature(rule) for rule in rules if marker in rule.pattern}


def non_envelope_conditions(rule, key):
    return tuple(value for name, value in rule.operand_conditions
                 if name == key and not value.startswith("read_envelope:"))


def parse_envelopes(rule, groups, count, bits):
    """Require one exact affine envelope per group with the group multiplier."""
    descriptors = [value for key, value in rule.operand_conditions
                   if key == "source,offset,row_stride" and
                   value.startswith("read_envelope:")]
    assert len(descriptors) == groups, (rule.pattern, descriptors)
    parsed = {}
    for descriptor in descriptors:
        fields = descriptor.split(":")
        assert len(fields) == 5, (rule.pattern, descriptor)
        read_bytes, logical_bytes, block_bytes, multiplier = map(int, fields[1:])
        assert 0 < logical_bytes <= read_bytes < 2**63
        assert block_bytes == 0, (rule.pattern, descriptor)
        assert multiplier not in parsed, (rule.pattern, descriptor)
        parsed[multiplier] = (read_bytes, logical_bytes)
    size_bytes = count // groups * bits // 8
    assert sorted(parsed) == list(range(groups)), (rule.pattern, parsed)
    for group in range(groups):
        assert parsed[group] == (size_bytes, size_bytes), (rule.pattern, parsed[group])
    return parsed


def envelope_bounds(offset, stride, groups, size):
    """Return the proven inclusive-start/end element interval of all rows."""
    starts = [offset + group * stride for group in range(groups)]
    return min(starts), max(starts) + size


def evaluate(graph, outputs, bits, count, groups, layout, offset, stride, envelopes):
    lanes = 2048 // bits
    values = dict(zip(graph.inputs, (0, offset, stride)))
    reads = []
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op == "pto.constant":
            out = [int(attrs["value"].text.split()[0])]
        elif node.op == "pto.addi":
            out = [sum(args)]
        elif node.op == "pto.muli":
            out = [args[0] * args[1]]
        elif node.op == "pto.vlds":
            assert attrs["dist"] == f"BRC_B{bits}"
            reads.append(args[1])
            out = [[args[1]] * lanes]
        elif node.op == "pto.vbitcast":
            out = args
        elif node.op.startswith("pto.pset_"):
            width = int(node.op.split("_b")[1])
            size = 2048 // width
            token = attrs["pattern"]
            active = size if token == "PAT_ALL" else 0 if token == "PAT_ALLF" else int(token[6:])
            out = [[i < active for i in range(size)]]
        elif node.op.startswith("pto.plt_"):
            out = [[i < args[0] for i in range(lanes)], max(0, args[0] - lanes)]
        elif node.op == "pto.pnot":
            out = [[not x and m for x, m in zip(*args)]]
        elif node.op == "pto.pand":
            out = [[x and y and m for x, y, m in zip(*args)]]
        elif node.op == "pto.vsel":
            out = [[x if m else y for x, y, m in zip(*args)]]
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, out))

    windows = source_windows(count, bits, layout)
    assert len(outputs) == len(windows), (
        "physical output count disagrees with source windows",
        len(outputs), len(windows))
    mapped = [logical for window in windows for logical, _ in window]
    # Dense block layouts are channel-major, so compare the covered set rather
    # than the traversal order.  No logical lane may be dropped or repeated.
    assert sorted(mapped) == list(range(count)), "source windows must cover every logical lane"
    group_size = count // groups

    # Every logical element is read exactly once, including the rows of a
    # negative or zero stride.  Group 0 starts at offset; row g starts at
    # offset + g * stride.
    assert sorted(reads) == sorted(offset + group * stride + within
                                  for group in range(groups)
                                  for within in range(group_size))
    # Row envelopes overlap when a positive stride is narrower than one row,
    # and coincide for a zero stride.  Addresses cannot be attributed back to
    # one group in those cases, so prove the equivalent set relations: every
    # envelope is fully covered by reads and every read lies in an envelope.
    bounds = [(offset + group * stride, group_size) for group in range(groups)]
    read_set = set(reads)
    for begin, size in bounds:
        assert set(range(begin, begin + size)) <= read_set, (begin, size)
    for read in read_set:
        assert any(begin <= read < begin + size for begin, size in bounds), read
    for group in range(groups):
        assert envelopes[group] == (group_size * bits // 8,) * 2

    for output, window in zip(outputs, windows):
        assert len(values[output]) == lanes
        for logical, lane in window:
            group, within = divmod(logical, group_size)
            assert values[output][lane] == offset + group * stride + within


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool")
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise RuntimeError(f"missing tool {args.tool}")
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    group_load.register(registry.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)

    short_row_rules = [rule for rule in registry.rules if "short_rows" in rule.pattern]
    full_chunk_rules = [rule for rule in registry.rules if "_full" in rule.pattern]
    for rule in short_row_rules + full_chunk_rules:
        if rule.results[0].element in _PACKED_MEMREF_EXCLUSIONS:
            assert not isinstance(rule.sources[0], IdentityMemRefSpec), rule.pattern

    # The partial/full partition is explicit: scalar-row graphs cover exactly
    # every partial group, and full-chunk graphs retain every full group.
    partial = expected_short_row_signatures()
    assert len(partial) == 1507, len(partial)
    assert registered_signatures(short_row_rules, "short_rows") == partial
    full = expected_full_chunk_signatures()
    assert len(full) == 125, len(full)
    assert registered_signatures(full_chunk_rules, "_full") == full
    assert not (registered_signatures(short_row_rules, "short_rows") & full)
    # No legal contiguous signature falls between the two plans.
    assert partial | full == expected_all_signatures()

    # The historical generator restricted the non-full domain to the layout
    # label values 1/2/4/8.  These 451 count>8 / groups<=8 signatures were the
    # former unit/stream gap and must stay registered.
    former_unit_restriction = {entry for entry in partial
                               if entry[0] > 8 and entry[2] <= 8}
    assert len(former_unit_restriction) == 451, len(former_unit_restriction)
    assert former_unit_restriction <= registered_signatures(short_row_rules,
                                                            "short_rows")
    # The operation contract adds every divisor above eight: 576 signatures.
    high_groups = {entry for entry in partial if entry[2] > 8}
    assert len(high_groups) == 576, len(high_groups)
    assert high_groups <= registered_signatures(short_row_rules, "short_rows")

    checks = 0
    selected = [rule for rule in registry.rules
                if "scalar_block" in rule.pattern or "short_rows" in rule.pattern]
    assert len(selected) == 1515, len(selected)
    for rule in selected:
        spec = rule.results[0]
        bits = g.STORAGE_BITS[spec.element]
        groups = dict(rule.attributes)["num_groups"]
        envelopes = parse_envelopes(rule, groups, rule.count, bits)
        layout = spec.layout
        graph = g.Graph(schemas, tuple(x.type for x in rule.sources))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, tuple((x.type,) for x in rule.sources))
        finally:
            g.active_graph.reset(token)

        cases = ((1, 40), (31, 16), (4097, 64))
        if "short_rows" in rule.pattern:
            # A scalar row has no row-stride predicate: negative, zero and
            # dynamic strides stay admissible.  Bound safety is decided by the
            # affine envelope, which still names the exact row interval.
            assert not non_envelope_conditions(rule, "row_stride"), rule.pattern
            group_size = rule.count // groups
            # Keep the last row at the historical 4097 base so every row stays
            # nonnegative even when the expanded domain has 256 groups.
            negative_stride = -17
            safe_offset = 4097 - (groups - 1) * negative_stride
            lower, upper = envelope_bounds(safe_offset, negative_stride,
                                           groups, group_size)
            assert lower >= 0 and upper <= 2**31
            if groups > 1:
                lower, _ = envelope_bounds(0, -1, groups, group_size)
                assert lower < 0, "an out-of-bounds negative row must not look proven"
            cases += ((safe_offset, 0), (safe_offset, negative_stride),
                      (4097, 37))
        for offset, stride in cases:
            evaluate(graph, outputs, bits, rule.count, groups, layout, offset, stride,
                     envelopes)
            checks += 1
    print(f"GROUP_EXACT_LOAD rules={len(selected)} cases={checks} "
          f"short_rows={len(short_row_rules)} partial={len(partial)} "
          f"former_missing={len(former_unit_restriction)} "
          f"high_groups={len(high_groups)} reads=exact valid_lanes=correct")


if __name__ == "__main__":
    main()
