# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check grouped broadcast ports independently of pattern names and loops."""

from arity_contract import parse_layout
from type_expansion import STORAGE_BITS

COUNTS = (1, 2, 4, 8, 64, 128, 256)
GROUPS = (1, 2, 4, 8)
STRIDES = (1, 2, 4)


def dense_layouts():
    """Enumerate the approved dense result layout domain."""
    for stride in STRIDES:
        yield ("contiguous", 1, stride, 0)
    for factor in (2, 4):
        for stride in STRIDES:
            yield ("deinterleaved", factor, stride, 0)
        yield ("block_deinterleaved", factor, 1, 0)


# Ordered native rows from VMILayoutSupportGroupBroadcastTables.inc at
# mainline 72e84642. A row is (block numerator, denominator, slots,
# source stride, result family, factor, result stride, integer width).
# Numerator 0 means compact; -1 means a multiple of full physical parts.
NATIVE_ROWS = (
    (0, 1, 8, 1, "contiguous", 1, 1, 0),
    (0, 1, 8, 2, "contiguous", 1, 1, 8),
    (0, 1, 8, 4, "contiguous", 1, 1, 8),
    (0, 1, 1, 1, "contiguous", 1, 1, 0),
    (1, 4, 8, 1, "contiguous", 1, 4, 0),
    (1, 2, 8, 1, "contiguous", 1, 2, 0),
    (1, 1, 8, 1, "contiguous", 1, 1, 0),
    (1, 1, 8, 1, "contiguous", 1, 2, 0),
    (1, 1, 8, 2, "contiguous", 1, 1, 0),
    (1, 1, 8, 4, "contiguous", 1, 1, 0),
    (2, 1, 8, 1, "contiguous", 1, 1, 0),
    (2, 1, 8, 1, "deinterleaved", 2, 1, 0),
    (2, 1, 8, 1, "block_deinterleaved", 2, 1, 0),
    (2, 1, 1, 1, "contiguous", 1, 1, 0),
    (4, 1, 8, 1, "contiguous", 1, 1, 0),
    (4, 1, 8, 1, "contiguous", 1, 2, 0),
    (4, 1, 8, 1, "deinterleaved", 4, 1, 0),
    (4, 1, 8, 1, "block_deinterleaved", 4, 1, 0),
    (4, 1, 1, 1, "contiguous", 1, 1, 0),
    (-1, 1, 8, 1, "contiguous", 1, 1, 0),
    (-1, 1, 1, 1, "contiguous", 1, 1, 0),
    (-1, 2, 1, 1, "deinterleaved", 2, 1, 0),
    (-1, 4, 1, 1, "deinterleaved", 4, 1, 0),
    (0, 1, 8, 2, "contiguous", 1, 1, 16),
    (1, 4, 8, 2, "contiguous", 1, 4, 16),
    (1, 2, 8, 2, "contiguous", 1, 2, 16),
    (1, 1, 8, 2, "contiguous", 1, 2, 16),
    (2, 1, 8, 2, "contiguous", 1, 1, 16),
    (2, 1, 8, 2, "deinterleaved", 2, 1, 16),
    (2, 1, 8, 2, "block_deinterleaved", 2, 1, 16),
    (4, 1, 8, 2, "contiguous", 1, 1, 16),
    (4, 1, 8, 2, "deinterleaved", 4, 1, 16),
    (4, 1, 8, 2, "block_deinterleaved", 4, 1, 16),
    (-1, 1, 8, 2, "contiguous", 1, 1, 16),
)


def expected_signatures():
    """Apply native ordered table and executable full-chunk shape gate."""
    expected = set()
    for element, bits in STORAGE_BITS.items():
        # Native validateGroupBroadcastSources requires 8/16/32-bit indices.
        if bits not in (8, 16, 32):
            continue
        lanes, block = 2048 // bits, 256 // bits
        for count in COUNTS:
            for groups in GROUPS:
                if count % groups:
                    continue
                size = count // groups
                seen = set()
                for num, den, slots, stride, family, factor, out_stride, integer_bits in NATIVE_ROWS:
                    if integer_bits and (bits != integer_bits or not element.startswith(("i", "si", "ui"))):
                        continue
                    if num == 0:
                        matches = count <= lanes
                    elif num == -1:
                        matches = size % (lanes * den) == 0
                    else:
                        matches = size * den == block * num
                    if not matches:
                        continue
                    source = (groups, element, ("num_groups", groups, stride, slots))
                    layout = (family, factor, out_stride, 0)
                    signature = (groups, source, (count, element, layout))
                    if signature in seen:
                        continue
                    # Native query returns the first matching table row even
                    # when the later executable shape check rejects that row.
                    seen.add(signature)
                    if num != 0 and out_stride == 1 and count % (lanes * factor):
                        continue
                    expected.add(signature)
    return expected


def check_group_broadcast_domain(rules):
    """Compare actual typed ports and attributes, without parsing an ID."""
    actual = set()
    for rule in rules:
        if rule.op != "pto.vmi.group_broadcast":
            continue
        if len(rule.sources) != 1 or len(rule.results) != 1:
            raise ValueError("group_broadcast requires exactly one source and result")
        source, result = rule.sources[0], rule.results[0]
        groups = int(dict(rule.attributes)["num_groups"])
        signature = (
            groups,
            (source.count, source.element, parse_layout(source.layout)),
            (result.count, result.element, parse_layout(result.layout)),
        )
        if signature in actual:
            raise ValueError(f"duplicate group_broadcast signature: {signature}")
        actual.add(signature)
    expected = expected_signatures()
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        raise ValueError(f"group_broadcast domain mismatch: missing={sorted(missing)[:4]} "
                         f"extra={sorted(extra)[:4]}")
