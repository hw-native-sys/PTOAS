# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Element widths and pattern length domain for the current physical graphs."""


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
STORAGE_BITS = {
    "f8E4M3": 8, "f8E4M3FN": 8, "f8E4M3FNUZ": 8,
    "f8E4M3B11FNUZ": 8, "f8E5M2": 8, "f8E5M2FNUZ": 8,
    "!pto.hif8": 8, "!pto.f8E8M0": 8,
    "!pto.f4E1M2x2": 8, "!pto.f4E2M1x2": 8,
    "i8": 8, "si8": 8, "ui8": 8,
    "f16": 16, "bf16": 16, "!pto.hif8x2": 16,
    "si16": 16, "ui16": 16, "i16": 16,
    "f32": 32, "tf32": 32, "si32": 32, "ui32": 32, "i32": 32,
    "!pto.bf16x2": 32,
}

# `!pto.hif8x2` and `!pto.bf16x2` are packed 2-byte/4-byte storage types, not
# ranked-memref scalar element types.  The MLIR parser rejects
# `memref<...x!pto.hif8x2>` and `memref<...x!pto.bf16x2>` with "invalid memref
# element type", so those two types keep only their pointer-port graphs.  The
# other 8-bit packed storage views (`!pto.f4E1M2x2`, `!pto.f4E2M1x2`) are valid
# memref elements; the parser was probed for every STORAGE_BITS entry.
MEMREF_INCOMPATIBLE_ELEMENTS = ("!pto.hif8x2", "!pto.bf16x2")


def operation_group_counts(count):
    """Every positive group count accepted for ``count`` by the IR verifier."""
    try:
        return OPERATION_GROUP_DOMAIN[count]
    except KeyError:
        raise ValueError(f"operation group domain has no lane count {count}") from None


def physical_type(element):
    width = STORAGE_BITS[element]
    return f"!pto.vreg<{PHYSICAL_VREG_BITS // width}x{element}>"


def channel_result_counts(channels):
    """Concrete N values whose per-channel lane count is a legal VMI count."""
    counts = []
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        if count % channels == 0 and count // channels in LEGAL_ELEMENT_COUNTS:
            counts.append(count)
    return tuple(counts)
