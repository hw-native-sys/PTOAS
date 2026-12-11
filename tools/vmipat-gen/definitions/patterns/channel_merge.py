# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Two/four-channel merge: forwarding or complete-group interleaving.

Lane ``slot * channels + channel`` comes from input ``channel`` lane ``slot``.
D2/D4 results forward the physical channel streams.  A contiguous result needs
interleaves and is supported only when every channel fills complete registers,
matching the mainline lowering contract.  These interleaves materialize a
layout conversion, so they are charged as interleave work, not free semantics.
"""

from vmipat_framework import VReg as vreg
from vmipat_framework import N as n

from framework.model.spec_layouts import layouts as layout_types
from definitions.representations.type_expansion import channel_result_counts, PHYSICAL_VREG_BITS, STORAGE_BITS


def register(pattern, pto):
    def add_identity2(element, count):
        slug = str(element).removeprefix("!pto.")
        channel = vreg[count // 2, element, layout_types.contiguous()]
        result = vreg[n, element, layout_types.deinterleaved(2)]

        @pattern("pto.vmi.channel_merge", N=(count,), name=f"merge2_{slug}_d2")
        def identity2(lhs: channel, rhs: channel) -> result:
            return *lhs, *rhs

    for element in STORAGE_BITS:
        for count in channel_result_counts(2):
            add_identity2(element, count)

    def add_contiguous2(element, count):
        slug = str(element).removeprefix("!pto.")
        channel = vreg[count // 2, element, layout_types.contiguous()]
        result = vreg[count, element, layout_types.contiguous()]

        @pattern("pto.vmi.channel_merge", N=(count,), name=f"merge2_{slug}_c")
        def contiguous2(lhs: channel, rhs: channel) -> result:
            stream = []
            for left, right in zip(lhs, rhs):
                low, high = pto.vintlv(left, right, low=left.type,
                                       high=right.type, role="interleave")
                stream.extend((low, high))
            return tuple(stream)

    for element in STORAGE_BITS:
        lanes = PHYSICAL_VREG_BITS // STORAGE_BITS[element]
        for count in channel_result_counts(2):
            if count % (2 * lanes) == 0:
                add_contiguous2(element, count)

    def add_identity4(element, count):
        slug = str(element).removeprefix("!pto.")
        channel = vreg[count // 4, element, layout_types.contiguous()]
        result = vreg[n, element, layout_types.deinterleaved(4)]

        @pattern("pto.vmi.channel_merge", N=(count,), name=f"merge4_{slug}_d4")
        def identity4(a: channel, b: channel, c: channel, d: channel) -> result:
            return *a, *b, *c, *d

    for element in STORAGE_BITS:
        for count in channel_result_counts(4):
            add_identity4(element, count)

    def add_contiguous4(element, count):
        slug = str(element).removeprefix("!pto.")
        channel = vreg[count // 4, element, layout_types.contiguous()]
        result = vreg[count, element, layout_types.contiguous()]

        @pattern("pto.vmi.channel_merge", N=(count,), name=f"merge4_{slug}_c")
        def contiguous4(a: channel, b: channel, c: channel, d: channel) -> result:
            # Form the even (0/2) and odd (1/3) channel streams first.
            even, odd = [], []
            for left, right in zip(a, c):
                low, high = pto.vintlv(left, right, low=left.type,
                                       high=right.type, role="interleave")
                even.extend((low, high))
            for left, right in zip(b, d):
                low, high = pto.vintlv(left, right, low=left.type,
                                       high=right.type, role="interleave")
                odd.extend((low, high))
            # Interleave those streams into 0,1,2,3 channel order.
            stream = []
            for left, right in zip(even, odd):
                low, high = pto.vintlv(left, right, low=left.type,
                                       high=right.type, role="interleave")
                stream.extend((low, high))
            return tuple(stream)

    for element in STORAGE_BITS:
        lanes = PHYSICAL_VREG_BITS // STORAGE_BITS[element]
        for count in channel_result_counts(4):
            if count % (4 * lanes) == 0:
                add_contiguous4(element, count)
