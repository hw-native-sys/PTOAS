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

from type_expansion import LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS, STORAGE_BITS
from vmipat_framework import AlignedAddress
from vmipat_framework import AllActiveMask, IdentityMemRef, LoadPolicy, ReadEnvelope
from patterns.memory_basic import add_element_offset


def _register(pattern, vreg, mask_type, scalar_type, pto, physical_type, element, count, memref, aligned):
    bits = STORAGE_BITS[element]
    lanes = 2048 // bits
    parts = (count + lanes - 1) // lanes
    pointer = f"!pto.ptr<{element}, ub>"
    memory = IdentityMemRef[pointer] if memref else scalar_type[pointer]
    vector = vreg[count, element, "contiguous"]
    predicate = mask_type[count, f"b{bits}", "contiguous"]
    element_offset = scalar_type[("index", "i32", "i64")]
    slug = element.removeprefix("!pto.")
    suffix = "memref" if memref else "ptr"

    footprint = parts * 256
    logical = count * bits // 8
    address = ((AlignedAddress("source", "offset", bytes=32), ReadEnvelope(footprint, logical)) if aligned else
               (AlignedAddress("source", "offset", bytes=32, negate=True), ReadEnvelope(footprint, logical,
                   block_bytes=32)))
    conditions = {"mask": AllActiveMask(), "source,offset": address}
    if not aligned:
        conditions["source,offset"] += (LoadPolicy("non_error"),)
        suffix += "_policy"

    @pattern("pto.vmi.expand_load", N=(count,), name=f"expand_static_{slug}_{suffix}",
             where=conditions)
    def expand(source: memory, offset: element_offset, mask: predicate, passthru: vector) -> vector:
        return tuple(pto.vlds(source[0], add_element_offset(pto, offset[0], part * lanes)
                              if part else offset[0], result=physical_type(element), role="memoryRead")
                     for part in range(parts))


def register(pattern, vreg, mask_type, scalar_type, n, pto, physical_type):
    for element, count, memref in product(STORAGE_BITS, sorted(LEGAL_ELEMENT_COUNTS), (False, True)):
        if memref and element in MEMREF_INCOMPATIBLE_ELEMENTS:
            continue
        _register(pattern, vreg, mask_type, scalar_type, pto, physical_type, element, count, memref, True)
        if count % (2048 // STORAGE_BITS[element]) == 0:
            _register(pattern, vreg, mask_type, scalar_type, pto, physical_type, element, count, memref, False)
