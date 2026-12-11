# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Element widths and pattern length domain for the current physical graphs."""
from collections.abc import Mapping
from framework.model.spec_types import builtin, pto, vector_type, definition_of


PHYSICAL_VREG_BITS = 2048
LEGAL_ELEMENT_COUNTS = frozenset((1, 2, 4, 8, 64, 128, 256))
# The operation group count is independent of the finite layout-label domain:
# the group_store verifier requires only a positive divisor of the logical lane
# count.  Enumerate that operation domain explicitly so generated families do
# not inherit the 1/2/4/8 label restriction.
OPERATION_GROUP_DOMAIN = {
    count: tuple(group for group in range(1, count + 1) if count % group == 0)
    for count in LEGAL_ELEMENT_COUNTS
}
# This is the supported pattern domain, not a second table of type properties.
STORAGE_ELEMENTS = (
    builtin.f8E4M3, builtin.f8E4M3FN, builtin.f8E4M3FNUZ,
    builtin.f8E4M3B11FNUZ, builtin.f8E5M2, builtin.f8E5M2FNUZ,
    pto.hif8, pto.f8E8M0, pto.f4E1M2x2, pto.f4E2M1x2,
    builtin.i8, builtin.si8, builtin.ui8,
    builtin.f16, builtin.bf16, pto.hif8x2,
    builtin.si16, builtin.ui16, builtin.i16,
    builtin.f32, builtin.tf32, builtin.si32, builtin.ui32, builtin.i32, pto.bf16x2,
)


class StorageWidths(Mapping):
    def __iter__(self):
        return iter(STORAGE_ELEMENTS)

    def __len__(self):
        return len(STORAGE_ELEMENTS)

    def __getitem__(self, element):
        if element not in STORAGE_ELEMENTS:
            raise KeyError(element)
        return storage_bits(element)


def storage_bits(element):
    """Query type metadata independently of the supported pattern domain."""
    if element.kind != "ods":
        return element.width
    bits = definition_of(element).storage_bits
    if bits <= 0:
        raise ValueError(f"ODS storage width missing: {element}")
    return bits


class MemrefIncompatible:
    @staticmethod
    def __contains__(element):
        return element.kind == "ods" and not definition_of(element).memref_element


STORAGE_BITS = StorageWidths()
MEMREF_INCOMPATIBLE_ELEMENTS = MemrefIncompatible()


def operation_group_counts(count):
    """Every positive group count accepted for ``count`` by the IR verifier."""
    try:
        return OPERATION_GROUP_DOMAIN[count]
    except KeyError:
        raise ValueError(f"operation group domain has no lane count {count}") from None


def physical_type(element):
    width = storage_bits(element)
    return vector_type(PHYSICAL_VREG_BITS // width, element)


def channel_result_counts(channels):
    """Concrete N values whose per-channel lane count is a legal VMI count."""
    counts = []
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        if count % channels == 0 and count // channels in LEGAL_ELEMENT_COUNTS:
            counts.append(count)
    return tuple(counts)
