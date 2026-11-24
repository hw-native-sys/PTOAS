# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Two/four-channel split: forwarding or complete-group deinterleaving.

This is the inverse of channel_merge.  D2/D4 inputs already hold the channel
streams and forward their parts.  Contiguous inputs need deinterleaves and
must contain complete physical channel groups, matching mainline lowering.
These nodes materialize layout conversion and carry the deinterleave role.
"""

from type_expansion import LEGAL_ELEMENT_COUNTS, PHYSICAL_VREG_BITS, STORAGE_BITS


def _result_counts(channels):
    """Concrete N values whose per-channel lane count is a legal VMI count."""
    return tuple(sorted(count for count in LEGAL_ELEMENT_COUNTS
                        if count % channels == 0
                        and count // channels in LEGAL_ELEMENT_COUNTS))


def register(pattern, VReg, N, pto):
    for element in STORAGE_BITS:
        slug = element.removeprefix("!pto.")
        for count in _result_counts(2):
            source = VReg[N, element, "deinterleaved = 2"]
            channel = VReg[count // 2, element, "contiguous"]

            @pattern("pto.vmi.channel_split", N=(count,), name=f"split2_{slug}_d2")
            def identity2(src: source) -> (channel, channel):
                return tuple(src)

    def add_contiguous2(element, count):
        slug = element.removeprefix("!pto.")
        source = VReg[count, element, "contiguous"]
        channel = VReg[count // 2, element, "contiguous"]

        @pattern("pto.vmi.channel_split", N=(count,), name=f"split2_{slug}_c")
        def contiguous2(src: source) -> (channel, channel):
            low_parts, high_parts = [], []
            for left, right in zip(src[0::2], src[1::2]):
                low, high = pto.vdintlv(left, right, low=left.type,
                                        high=right.type, role="deinterleave")
                low_parts.append(low)
                high_parts.append(high)
            return *low_parts, *high_parts

    for element in STORAGE_BITS:
        lanes = PHYSICAL_VREG_BITS // STORAGE_BITS[element]
        for count in _result_counts(2):
            if count % (2 * lanes) == 0:
                add_contiguous2(element, count)

    for element in STORAGE_BITS:
        slug = element.removeprefix("!pto.")
        for count in _result_counts(4):
            source = VReg[N, element, "deinterleaved = 4"]
            channel = VReg[count // 4, element, "contiguous"]

            @pattern("pto.vmi.channel_split", N=(count,), name=f"split4_{slug}_d4")
            def identity4(src: source) -> (channel, channel, channel, channel):
                return tuple(src)

    def add_contiguous4(element, count):
        slug = element.removeprefix("!pto.")
        source = VReg[count, element, "contiguous"]
        channel = VReg[count // 4, element, "contiguous"]

        @pattern("pto.vmi.channel_split", N=(count,), name=f"split4_{slug}_c")
        def contiguous4(src: source) -> (channel, channel, channel, channel):
            # Recover the even (0/2) and odd (1/3) channel streams.
            even, odd = [], []
            for left, right in zip(src[0::2], src[1::2]):
                low, high = pto.vdintlv(left, right, low=left.type,
                                        high=right.type, role="deinterleave")
                even.append(low)
                odd.append(high)
            a_parts, b_parts, c_parts, d_parts = [], [], [], []
            for left, right in zip(even[0::2], even[1::2]):
                low, high = pto.vdintlv(left, right, low=left.type,
                                        high=right.type, role="deinterleave")
                a_parts.append(low)
                c_parts.append(high)
            for left, right in zip(odd[0::2], odd[1::2]):
                low, high = pto.vdintlv(left, right, low=left.type,
                                        high=right.type, role="deinterleave")
                b_parts.append(low)
                d_parts.append(high)
            return *a_parts, *b_parts, *c_parts, *d_parts

    for element in STORAGE_BITS:
        lanes = PHYSICAL_VREG_BITS // STORAGE_BITS[element]
        for count in _result_counts(4):
            if count % (4 * lanes) == 0:
                add_contiguous4(element, count)
