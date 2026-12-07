# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Registration-derived default gates for executable memory families.

The generator must not keep a second string matrix of memory pattern IDs next
to the registrations.  That is how a family can be registered and validated
but silently stay out of the default lowering and layout-relation gates.  This
module declares each executable family as a predicate over the actual dry
registration and returns the concrete IDs that satisfy it.

A family declaration names the lowering functions, roots, layout shape, port
form, address/read contract and storage elements.  The resolver scans
``memory_basic`` registrations, rejects a rule that matches more than one
family, and checks the expected count for each family.  Unsupported storage,
unproven read contracts and unregistered scatter alternatives are explicit
exclusions from this family inventory. Other inventories account for the
remaining recipes.

This module inventories per-pattern entries. ``vmipat_gen`` now owns memory
roots through generated patterns; root ownership is declared there. Address
safety and each candidate's constraints still apply at selection time.
"""

from dataclasses import dataclass

from patterns import memory_basic
from type_expansion import (LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type)
from vmipat_framework import (IdentityMemRefSpec, Mask, N, Registry, Scalar,
                              VReg)


# tf32 and !pto.f8E8M0 keep their native pointer types, but the memory ABI
# transports their storage bits: the CANN900 emitter maps tf32 to i32 and
# f8E8M0 to i8 (VPTOCANN900LLVMEmitterTypeHelpers.cpp).  vlds/vsts, vldsx2/
# vstsx2, vsldb/vsstb, vgather2_bc and vscatter all consume that mapping, so
# these are not an unsupported-storage family.  The generated graphs still
# need their own assignment/lowering/LLVM witnesses; see the memory regression.
VDS_STORAGE = frozenset((
    "f8E4M3", "f8E4M3FN", "f8E4M3FNUZ", "f8E4M3B11FNUZ",
    "f8E5M2", "f8E5M2FNUZ", "!pto.hif8", "!pto.f4E1M2x2",
    "!pto.f4E2M1x2", "!pto.hif8x2", "!pto.bf16x2",
    "i8", "si8", "ui8", "f16", "bf16", "si16", "ui16", "i16",
    "f32", "si32", "ui32", "i32", "tf32", "!pto.f8E8M0",
))
ALL_STORAGE = frozenset(STORAGE_BITS)


@dataclass(frozen=True)
class MemoryFamily:
    """One executable memory family and its registration-domain axes."""

    name: str
    lowerings: frozenset
    ops: frozenset
    layouts: frozenset
    forms: frozenset
    contracts: frozenset
    storage: frozenset
    expected: int


# Counts include all three element-offset types: index, i32 and i64.
# Every family below has a registered physical graph and a strict
# assignment -> lowering witness.  The expected counts are part of the gate:
# a new registration cannot enter or leave a family without an explicit audit.
MEMORY_FAMILIES = (
    MemoryFamily(
        "stride-block-store",
        frozenset(("stride_store",)),
        frozenset(("pto.vmi.stride_store",)),
        frozenset(("contiguous",)), frozenset(("pointer",)),
        frozenset(("none",)), ALL_STORAGE, 525),

)


@dataclass(frozen=True)
class MemoryDefaultGate:
    """Concrete IDs selected from the dry registration."""

    default_ids: frozenset
    relation_ids: frozenset
    families: tuple


def _spec_layouts(rule):
    return tuple(spec.layout for spec in rule.sources + rule.results
                 if hasattr(spec, "layout") and spec.layout is not None)


def _layout_form(rule):
    layouts = _spec_layouts(rule)
    if any(layout.startswith("num_groups = ") for layout in layouts):
        return "group"
    if any("lane_stride = 2" in layout or "lane_stride = 4" in layout
           for layout in layouts):
        return "lane_stride"
    if layouts and all(layout == "contiguous" for layout in layouts):
        return "contiguous"
    return "other"


def _port_form(rule):
    if any(isinstance(spec, IdentityMemRefSpec) for spec in rule.sources):
        return "identity_memref"
    return "pointer"


def _element(rule):
    for spec in rule.sources + rule.results:
        element = getattr(spec, "element", None)
        if element is not None:
            return element
    return None


def _condition_tags(rule):
    tags = set()
    for _, value in rule.operand_conditions:
        text = value
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        else:
            text = str(text).strip("'\"")
        tags.add(text.split(":", 1)[0])
    return tags


def _contract(rule):
    tags = _condition_tags(rule)
    if "exact_masked_read" in tags:
        return "exact"
    if "read_envelope" in tags and "aligned32" in tags:
        return "aligned-read-envelope"
    if tags == {"aligned32"}:
        return "aligned"
    if "read_envelope" in tags:
        return "read-envelope"
    element = _element(rule)
    element_bits = STORAGE_BITS.get(element)
    if tags == {"not_aligned32"}:
        # ``not_aligned32`` alone is the complete contract only when the
        # element alignment is trivial (b8).  For a wider storage element it
        # would accept an odd or unproven base, so keep it in a separate
        # non-gate category instead of the b8 byte-unaligned contract.
        if element_bits is not None and element_bits > 8:
            return "not_aligned32-missing-element-alignment"
        return "not_aligned32"
    if (element_bits is not None and element_bits > 8 and
            tags == {f"aligned{element_bits // 8}", "not_aligned32"}):
        # A 32B-block-unaligned candidate that also proves exactly the
        # storage-width element alignment required by the scatter ABI.
        return "element-aligned-not-aligned32"
    if "not_aligned32" in tags:
        return "not_aligned32-unexpected-element-alignment"
    if not tags:
        return "none"
    return "+".join(sorted(tags))


def _matches(rule, family):
    element = _element(rule)
    return (
        rule.lowering.__name__ in family.lowerings and
        rule.op in family.ops and
        _layout_form(rule) in family.layouts and
        _port_form(rule) in family.forms and
        _contract(rule) in family.contracts and
        element in family.storage
    )


def _family_for(rule):
    matches = tuple(family for family in MEMORY_FAMILIES
                    if _matches(rule, family))
    if len(matches) > 1:
        names = ", ".join(family.name for family in matches)
        raise ValueError(f"{rule.pattern}: matches several memory families: "
                         f"{names}")
    return matches[0] if matches else None


def derive_memory_default_gate():
    """Resolve the declared families against the registered memory graphs."""
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    memory_basic.register(registry.pattern, VReg, Mask, Scalar, N, None,
                          physical_type)
    selected = {family.name: [] for family in MEMORY_FAMILIES}
    for rule in registry.rules:
        family = _family_for(rule)
        if family is not None:
            selected[family.name].append(rule.pattern)
    families = []
    for family in MEMORY_FAMILIES:
        ids = frozenset(selected[family.name])
        if len(ids) != family.expected:
            raise ValueError(
                f"{family.name}: executable memory family changed: "
                f"{len(ids)} != {family.expected}; reconcile the registration "
                f"and the default gate together")
        families.append((family.name, ids))
    default_ids = frozenset(pattern for _, ids in families for pattern in ids)
    registered = {rule.pattern for rule in registry.rules}
    if not default_ids <= registered:
        raise ValueError("memory default gate names unregistered pattern IDs")
    return MemoryDefaultGate(default_ids, default_ids, tuple(families))
