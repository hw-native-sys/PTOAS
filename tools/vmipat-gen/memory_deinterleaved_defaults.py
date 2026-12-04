# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Registration-derived inventory of plain D2/D4 memory recipes."""

from dataclasses import dataclass

from arity_contract import physical_arity
from patterns.memory import memory_deinterleaved
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import N, Registry, Scalar, VReg


@dataclass(frozen=True)
class DeinterleavedFamily:
    """One physical recipe family and its registration-domain axes."""

    name: str
    prefix: str
    store: bool
    factor: int
    parts: int
    expected: int
    kind: str = "deinterleaved"
    masked: bool = False
    scatter: bool = False
    element_bits: frozenset | None = None


def _layout(rule):
    for spec in rule.results + rule.sources:
        if getattr(spec, "layout", None) is not None:
            return spec.layout
    raise ValueError(f"{rule.pattern}: deinterleaved rule has no layout")


def _element(rule):
    for spec in rule.results + rule.sources:
        if getattr(spec, "element", None) is not None:
            return spec.element
    raise ValueError(f"{rule.pattern}: deinterleaved rule has no element")


def _kind_factor(rule):
    layout = _layout(rule)
    head = layout.split(",", 1)[0]
    kind, _, value = head.partition("=")
    kind = kind.strip()
    if kind not in ("deinterleaved", "block_deinterleaved"):
        raise ValueError(
            f"{rule.pattern}: expected a dense or block split layout")
    return kind, int(value)


def _kind(rule):
    return _kind_factor(rule)[0]


def _factor(rule):
    return _kind_factor(rule)[1]


def _parts(rule):
    element = _element(rule)
    return physical_arity(rule.count, 2048 // STORAGE_BITS[element],
                          _layout(rule))


def _matches(rule, family):
    kind, factor = _kind_factor(rule)
    if (kind != family.kind or factor != family.factor or
            ("_store_" in rule.pattern) != family.store):
        return False
    return (rule.pattern.startswith(family.prefix) and
            _parts(rule) == family.parts)


def _family_for(rule):
    matches = tuple(family for family in DEINTERLEAVED_FAMILIES
                    if _matches(rule, family))
    if len(matches) > 1:
        names = ", ".join(family.name for family in matches)
        raise ValueError(f"{rule.pattern}: matches several deinterleaved "
                         f"memory families: {names}")
    return matches[0] if matches else None


# Counts cover the retained plain D2/D4 physical recipes.
DEINTERLEAVED_FAMILIES = (
    # Partial reads use contiguous carriers, then register deinterleave.
    # Family x2/quad suffixes describe output arity, not memory reads.
    DeinterleavedFamily("partial-load-d2-x2", "memory_partial_d", False, 2, 2, 255),
    DeinterleavedFamily("partial-load-d4-quad", "memory_partial_d", False, 4, 4, 18),
    # Any-address reads: vldas/vldus stream state, then channel separation.
    DeinterleavedFamily("stream-load-d2-x2", "memory_channel_stream_d", False, 2, 2, 277),
    DeinterleavedFamily("stream-load-d2-quad", "memory_channel_stream_d", False, 2, 4, 11),
    DeinterleavedFamily("stream-load-d4-quad", "memory_channel_stream_d", False, 4, 4, 29),
    # Partial writes: interleave the logical channels back to contiguous order
    # and choose aligned masked writes or an exact vstus/vstas stream.
    DeinterleavedFamily("partial-store-d2-x2", "memory_partial_d", True, 2, 2, 510),
    DeinterleavedFamily("partial-store-d4-quad", "memory_partial_d", True, 4, 4, 44),
    # Full D4 aligned store: two vstsx2 INTLV banks.
    DeinterleavedFamily("full-d4-aligned-store", "memory_full_d4_store_", True, 4, 4, 11),
    # Full unaligned writes: vintlv recovery plus vstus/vstas.
    DeinterleavedFamily("full-stream-store-d2-x2", "memory_full_stream_d", True, 2, 2, 22),
    DeinterleavedFamily("full-stream-store-d2-quad", "memory_full_stream_d", True, 2, 4, 11),
    DeinterleavedFamily("full-stream-store-d4", "memory_full_stream_d", True, 4, 4, 11),

)


@dataclass(frozen=True)
class DeinterleavedDefaultGate:
    """Concrete D2/D4 IDs selected from the dry registration."""

    default_ids: frozenset
    relation_ids: frozenset
    families: tuple


def derive_deinterleaved_default_gate():
    """Resolve the declared families against the registered D2/D4 graphs."""
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    memory_deinterleaved.register(registry.pattern, VReg, Scalar, N, None,
                                  physical_type)
    selected = {family.name: [] for family in DEINTERLEAVED_FAMILIES}
    for rule in registry.rules:
        family = _family_for(rule)
        if family is None:
            raise ValueError(
                f"{rule.pattern}: registered deinterleaved graph is outside "
                f"every declared memory family")
        selected[family.name].append(rule.pattern)
    families = []
    for family in DEINTERLEAVED_FAMILIES:
        ids = frozenset(selected[family.name])
        # Each audited shape has index, i32 and i64 element-offset variants.
        expected = 3 * family.expected
        if len(ids) != expected:
            raise ValueError(
                f"{family.name}: executable deinterleaved family changed: "
                f"{len(ids)} != {expected}; reconcile the registration "
                f"and the default gate together")
        families.append((family.name, ids))
    default_ids = frozenset(pattern for _, ids in families for pattern in ids)
    registered = {rule.pattern for rule in registry.rules}
    if not default_ids <= registered:
        raise ValueError("deinterleaved gate names unregistered pattern IDs")
    if len(default_ids) != len(registry.rules):
        raise ValueError("deinterleaved gate does not select the complete "
                         "registered module")
    return DeinterleavedDefaultGate(default_ids, default_ids, tuple(families))
