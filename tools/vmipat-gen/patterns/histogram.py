# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Flat physical graphs for the VMI distribution and cumulative histograms.

``pto.vmi.vdhist`` and ``pto.vmi.vchist`` accept 128 or 256 contiguous 16-bit
bins, one physically 256-lane 8-bit source part, and one contiguous ``b8``
mask part.  The legacy lowering emits one physical histogram per 128-bin half
at bin 0 (128 bins) or bins 0 and 1 (256 bins).  A source shorter than the
physical 256-lane part is bounded by an explicit ``PAT_VL<N>`` prefix and a
``pand`` with the user mask; the padding bytes must not count.  The physical
result type must equal the accumulator type, so a signless/unsigned result
crossing is an explicit ``vbitcast`` view rather than an implicit conversion.
"""

from type_expansion import physical_type
from vmipat_framework import AttrLiteral, ODSOps


BINS = (128, 256)
SOURCE_COUNTS = (1, 2, 4, 8, 64, 128, 256)
ACC_ELEMENTS = ("i16", "ui16")
SOURCE_ELEMENTS = ("i8", "ui8")
RESULT_ELEMENTS = ("i16", "ui16")
LAYOUT = "contiguous"
MASK_TYPE = "!pto.mask<b8>"


def _tail_mask(pto, source_count, predicates):
    """Bound the 256-lane source part when only ``source_count`` lanes exist."""
    if source_count == 256:
        return predicates[0]
    valid = pto.pset_b8(pattern=f"PAT_VL{source_count}", result=MASK_TYPE,
                        role="predicateSetup")
    all_lanes = pto.pset_b8(pattern="PAT_ALL", result=MASK_TYPE,
                            role="predicateSetup")
    return pto.pand(predicates[0], valid, all_lanes,
                    result=predicates[0].type, role="semantic")


def _register_hist(pattern, VReg, Mask, N, pto, root, hist_op, source_count,
                   acc_element, source_element, result_element):
    accumulators = VReg[N, acc_element, LAYOUT]
    sources = VReg[source_count, source_element, LAYOUT]
    predicates = Mask[source_count, "b8", LAYOUT]
    result = VReg[N, result_element, LAYOUT]
    physical_result = physical_type(result_element)

    @pattern(f"pto.vmi.{root}", N=BINS,
             name=f"{root}_{acc_element}_acc_{source_element}_src_"
                  f"to_{result_element}_n{source_count}")
    def lower(accumulators: accumulators, sources: sources,
              predicates: predicates) -> result:
        if len(accumulators) not in (1, 2):
            raise ValueError("histogram needs one or two accumulator parts")
        if len(sources) != 1 or len(predicates) != 1:
            raise ValueError("histogram needs one source and one mask part")
        arith = ODSOps(pto.graph, pto.schemas, "arith")
        bin_indices = [
            arith.constant(value=AttrLiteral(f"{half} : i32"),
                         result="i32", role="scalar")
            for half in range(len(accumulators))
        ]
        chunk_mask = _tail_mask(pto, source_count, predicates)
        outputs = []
        for half, accumulator in enumerate(accumulators):
            value = hist_op(accumulator, sources[0], chunk_mask, bin_indices[half],
                            result=accumulator.type, role="semantic")
            if value.type != physical_result:
                value = pto.vbitcast(value, result=physical_result, role="view")
            outputs.append(value)
        return tuple(outputs)


def register(pattern, VReg, Mask, N, pto):
    """Register both roots over the contiguous bins/source/signedness domain."""
    for root, hist_op in (("vdhist", pto.dhistv2),
                          ("vchist", pto.chistv2)):
        for source_count in SOURCE_COUNTS:
            for acc_element in ACC_ELEMENTS:
                for source_element in SOURCE_ELEMENTS:
                    for result_element in RESULT_ELEMENTS:
                        _register_hist(pattern, VReg, Mask, N, pto, root,
                                       hist_op, source_count, acc_element,
                                       source_element, result_element)
