# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Registration-derived default gate for the residual memory families.

``memory_defaults`` (native120) resolved the native117 group/lane-stride/x2 and
stride-memref families.  The older dense, bounded, masked, unaligned-stream,
deinterleaved and scatter registrations in ``memory_basic`` were still outside
both the default lowering and the independent relation gate.  This module
declares those families as predicates over the actual dry registration and
returns their concrete IDs.

The tf32/!pto.f8E8M0 masked group-memory and short x2 signatures are
covered by ``memory_defaults``; neither family is re-derived here.  The
older residual signatures do include tf32/f8E8M0, and the memory ABI transports
their storage bits, so ``ALL_STORAGE`` is the executable domain for these
physical recipes.

This module inventories per-pattern default/relation IDs. ``vmipat_gen``
declares generated ownership for memory roots; candidate constraints and
read-safety checks continue to restrict executable inputs.
"""

from dataclasses import dataclass

from memory_defaults import (_condition_tags, _element, _port_form,
                             derive_memory_default_gate)
from patterns import memory_basic
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import Mask, N, Registry, Scalar, VReg


ALL_STORAGE = frozenset(STORAGE_BITS)


@dataclass(frozen=True)
class ResidualFamily:
    """One omitted executable memory family and its registration axes."""

    name: str
    lowerings: frozenset
    ops: frozenset
    shapes: frozenset
    forms: frozenset
    required_tags: frozenset
    forbidden_tags: frozenset
    storage: frozenset
    expected: int


def _shape(rule):
    layouts = tuple(spec.layout for spec in rule.sources + rule.results
                    if getattr(spec, "layout", None) is not None)
    if any(layout.startswith("num_groups = ") for layout in layouts):
        return "group"
    if any("lane_stride = 2" in layout or "lane_stride = 4" in layout
           for layout in layouts):
        return "lane_stride"
    if "deinterleaved = 4" in layouts:
        return "deinterleaved4"
    if "deinterleaved = 2" in layouts:
        return "deinterleaved2"
    if layouts and all(layout == "contiguous" for layout in layouts):
        return "contiguous"
    return "other"


def _matches(rule, family):
    tags = _condition_tags(rule)
    return (
        rule.lowering.__name__ in family.lowerings and
        rule.op in family.ops and
        _shape(rule) in family.shapes and
        _port_form(rule) in family.forms and
        family.required_tags <= tags and
        not (family.forbidden_tags & tags) and
        _element(rule) in family.storage
    )


def _family_for(rule):
    matches = tuple(family for family in RESIDUAL_FAMILIES
                    if _matches(rule, family))
    if len(matches) > 1:
        names = ", ".join(family.name for family in matches)
        raise ValueError(f"{rule.pattern}: matches several residual memory "
                         f"families: {names}")
    return matches[0] if matches else None


def _family(name, lowerings, ops, shapes, forms, required, forbidden,
            expected, storage=ALL_STORAGE):
    return ResidualFamily(
        name, frozenset(lowerings), frozenset(ops), frozenset(shapes),
        frozenset(forms), frozenset(required), frozenset(forbidden),
        frozenset(storage), expected)


# The expected counts are audit anchors.  A registration edit cannot silently
# enter or leave a default family; the resolver fails until both sides are
# reconciled.  Counts are the older residual IDs only; native120 IDs and the
# native122 storage correction are subtracted before this gate is resolved.
RESIDUAL_FAMILIES = (
    # Reads.
    _family("scalar-load", ("scalar_load",), ("pto.vmi.load",),
            ("contiguous",), ("pointer",),
            ("read_envelope",), ("aligned32", "not_aligned32"), 25),
    _family("bounded-load", ("bounded_load",), ("pto.vmi.load",),
            ("contiguous",), ("pointer",),
            ("aligned32", "read_envelope"), (), 107),
    _family("aligned-block-load", ("aligned_load",), ("pto.vmi.load",),
            ("contiguous",), ("pointer", "identity_memref"),
            ("aligned32", "read_envelope"), (), 210),
    _family("stream-load", ("stream_load",), ("pto.vmi.load",),
            ("contiguous",), ("pointer", "identity_memref"),
            ("not_aligned32", "read_envelope"), (), 311),
    _family("lane-stride-stream-load", ("stream_load",), ("pto.vmi.load",),
            ("lane_stride",), ("pointer", "identity_memref"),
            ("not_aligned32", "read_envelope"), (), 441),
    _family("lane-stride-stream-store", ("stream_store",), ("pto.vmi.store",),
            ("lane_stride",), ("pointer", "identity_memref"),
            ("not_aligned32",), (), 441),
    _family("masked-load", ("masked_load",), ("pto.vmi.masked_load",),
            ("contiguous",), ("pointer", "identity_memref"),
            ("aligned32", "read_envelope"), (), 182),
    _family("masked-unaligned-load", ("masked_unaligned_load",),
            ("pto.vmi.masked_load",), ("contiguous",),
            ("pointer", "identity_memref"),
            ("not_aligned32", "read_envelope"), (), 182),
    _family("lane-stride-load", ("load",), ("pto.vmi.load",),
            ("lane_stride",), ("pointer", "identity_memref"),
            ("aligned32", "read_envelope"), (), 518),
    _family("x2-deinterleave-load", ("deinterleave_load",),
            ("pto.vmi.deinterleave_load",), ("contiguous",),
            ("pointer", "identity_memref"),
            ("aligned32", "read_envelope"), (), 81),
    _family("x2-deinterleave-stream-load", ("deinterleave_stream_load",),
            ("pto.vmi.deinterleave_load",), ("contiguous",),
            ("pointer", "identity_memref"),
            ("not_aligned32", "read_envelope"), (), 81),
    _family("d2-load", ("deinterleaved_load",), ("pto.vmi.load",),
            ("deinterleaved2",), ("pointer", "identity_memref"),
            ("aligned32", "read_envelope"), (), 33),
    _family("d4-load", ("deinterleaved4_load",), ("pto.vmi.load",),
            ("deinterleaved4",), ("pointer", "identity_memref"),
            ("aligned32", "read_envelope"), (), 11),
    # Native stride loads require a read envelope, not aligned32 addresses.
    _family("stride-block-load", ("stride_load",),
            ("pto.vmi.stride_load",), ("contiguous",), ("pointer",),
            ("read_envelope",), ("aligned32",), 175),
    # Writes.
    _family("dense-masked-store", ("masked_store",),
            ("pto.vmi.masked_store",), ("contiguous",),
            ("pointer", "identity_memref"), ("aligned32",), (), 336),
    _family("masked-prefix-stream-store", ("masked_store",),
            ("pto.vmi.masked_store",), ("contiguous",),
            ("pointer", "identity_memref"),
            ("not_aligned32", "static_prefix_mask"), (), 364),
    _family("lane-stride-masked-store", ("masked_store",),
            ("pto.vmi.masked_store",), ("lane_stride",),
            ("pointer", "identity_memref"), ("aligned32",), (), 441),
    _family("d-masked-store", ("masked_store",),
            ("pto.vmi.masked_store",), ("deinterleaved2", "deinterleaved4"),
            ("pointer", "identity_memref"), ("aligned32",), (), 528),
    _family("lane-stride-store", ("store",), ("pto.vmi.store",),
            ("lane_stride",), ("pointer", "identity_memref"),
            ("aligned32",), (), 518),
    _family("aligned-block-store", ("aligned_store",), ("pto.vmi.store",),
            ("contiguous",), ("pointer", "identity_memref"),
            ("aligned32",), (), 336),
    _family("stream-store", ("stream_store",), ("pto.vmi.store",),
            ("contiguous",), ("pointer", "identity_memref"),
            ("not_aligned32",), (), 336),
    _family("d2-store", ("deinterleaved_store",), ("pto.vmi.store",),
            ("deinterleaved2",), ("pointer", "identity_memref"),
            ("aligned32",), (), 33),
    _family("x2-interleave-store", ("interleave_store",),
            ("pto.vmi.interleave_store",), ("contiguous",),
            ("pointer", "identity_memref"), ("aligned32",), (), 81),
    _family("x2-interleave-stream", ("interleave_stream",),
            ("pto.vmi.interleave_store",), ("contiguous",),
            ("pointer", "identity_memref"), ("not_aligned32",), (), 81),
)


@dataclass(frozen=True)
class MemoryResidualGate:
    """Concrete residual IDs selected from the dry registration."""

    default_ids: frozenset
    relation_ids: frozenset
    families: tuple


def derive_memory_residual_default_gate():
    """Resolve the residual families against the registered memory graphs."""
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    memory_basic.register(registry.pattern, VReg, Mask, Scalar, N, None,
                          physical_type)
    base_ids = derive_memory_default_gate().default_ids
    selected = {family.name: [] for family in RESIDUAL_FAMILIES}
    for rule in registry.rules:
        if rule.pattern in base_ids:
            continue
        family = _family_for(rule)
        if family is not None:
            selected[family.name].append(rule.pattern)
    families = []
    for family in RESIDUAL_FAMILIES:
        ids = frozenset(selected[family.name])
        # Each audited shape has index, i32 and i64 element-offset variants.
        expected = 3 * family.expected
        if len(ids) != expected:
            raise ValueError(
                f"{family.name}: residual executable family changed: "
                f"{len(ids)} != {expected}; reconcile the registration "
                f"and the default gate together")
        families.append((family.name, ids))
    default_ids = frozenset(pattern for _, ids in families for pattern in ids)
    if default_ids & base_ids:
        raise ValueError("residual memory gate overlaps the native120 gate")
    registered = {rule.pattern for rule in registry.rules}
    if not default_ids <= registered:
        raise ValueError("residual memory gate names unregistered pattern IDs")
    return MemoryResidualGate(default_ids, default_ids, tuple(families))
