# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cheap contiguous expand loads with proven all-active masks and safe reads.

The root's logical mask must be all true. Full physical reads retain their
read envelope. For full chunks policy/warn may accept an unproven block
footprint; strict mode requires proof. Partial tails retain their aligned guard.
"""
from itertools import product

from vmipat_framework import VReg
from vmipat_framework import Mask
from vmipat_framework import Scalar
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, builtin, pto as pto_types
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

from framework.model.spec_layouts import layouts as layout_types, LayoutKind

from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS, STORAGE_BITS
from vmipat_framework import AlignedAddress
from vmipat_framework import AllActiveMask, IdentityMemRef, LoadPolicy, ReadEnvelope
from definitions.patterns.memory.memory_basic import add_element_offset


def _register(pattern, vreg, mask_type, scalar_type, pto, physical_type, element, count, memref, aligned):
    bits = STORAGE_BITS[element]
    lanes = PHYSICAL_VREG_BITS // bits
    parts = (count + lanes - 1) // lanes
    pointer = pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)
    memory = IdentityMemRef[pointer] if memref else scalar_type[pointer]
    vector = vreg[count, element, layout_types.contiguous()]
    predicate = mask_type[count, MaskGranularity(bits), layout_types.contiguous()]
    element_offset = scalar_type[(builtin.index, builtin.i32, builtin.i64)]
    slug = str(element).removeprefix("!pto.")
    suffix = "memref" if memref else "ptr"

    footprint = parts * 256
    logical = count * bits // 8
    address = ((AlignedAddress("source", "offset", bytes=32), ReadEnvelope(footprint, logical)) if aligned else
               (AlignedAddress("source", "offset", bytes=32, negate=True), ReadEnvelope(footprint, logical,
                   block_bytes=32)))
    conditions = {"mask": AllActiveMask(), ('source', 'offset'): address}
    if not aligned:
        conditions[('source', 'offset')] += (LoadPolicy("non_error"),)
        suffix += "_policy"

    @pattern("pto.vmi.expand_load", N=(count,), name=f"expand_static_{slug}_{suffix}",
             where=conditions)
    def expand(source: memory, offset: element_offset, mask: predicate, passthru: vector) -> vector:
        return tuple(pto.vlds(source[0], add_element_offset(pto, offset[0], part * lanes)
                              if part else offset[0], result=physical_type(element), role="memoryRead")
                     for part in range(parts))


def register(pattern, pto):
    for element, count, memref in product(STORAGE_BITS, sorted(LEGAL_ELEMENT_COUNTS), (False, True)):
        if memref and element in MEMREF_INCOMPATIBLE_ELEMENTS:
            continue
        _register(pattern, VReg, Mask, Scalar, pto, physical_vreg_type, element, count, memref, True)
        if count % (PHYSICAL_VREG_BITS // STORAGE_BITS[element]) == 0:
            _register(pattern, VReg, Mask, Scalar, pto, physical_vreg_type, element, count, memref, False)
