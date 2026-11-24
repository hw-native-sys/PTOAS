# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License in the root of the software repository for the full text of the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# EITHER EXPRESS OR IMPLIED. See the License for the specific language governing permissions and
# limitations under the License.

"""Physical graphs for representation-preserving VMI bitcast.

A bitcast preserves the physical register footprint.  The finite expansion
therefore chooses a source count and derives the result count from storage
width. Equal-width bitcast also carries identical lane, split, block-split,
and group-slot layouts (including lane stride); the graph is one view operation
per physical part.
"""

from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS


BITCAST_DENSE_STRIDES = (1, 2, 4)
BITCAST_SPLIT_FACTORS = (2, 4)
BITCAST_GROUP_COUNTS = (1, 2, 4, 8)
BITCAST_GROUP_SLOTS = (1, 8)


def _slug(element):
    return element.removeprefix("!pto.").replace(".", "_")


def _register_layout(pattern, VReg, pto, physical_type, source, result,
                     source_count, result_count, layout, suffix):
    name = f"bitcast_{_slug(source)}_to_{_slug(result)}_{suffix}"
    source_spec = VReg[source_count, source, layout]
    result_spec = VReg[result_count, result, layout]

    @pattern("pto.vmi.bitcast", N=(source_count,), name=name)
    def lowering(src: source_spec) -> result_spec:
        if source == result:
            return tuple(src)
        return tuple(pto.vbitcast(part, result=physical_type(result), role="view")
                     for part in src)


def _same_width_layouts(source_count):
    """Layouts carried unchanged by an equal-width bitcast."""
    yield from ((f"contiguous, lane_stride = {stride}", f"ls{stride}")
                for stride in BITCAST_DENSE_STRIDES if stride != 1)
    yield from ((f"deinterleaved = {factor}", f"d{factor}")
                for factor in BITCAST_SPLIT_FACTORS)
    yield from ((f"deinterleaved = {factor}, lane_stride = {stride}",
                 f"d{factor}ls{stride}")
                for factor in BITCAST_SPLIT_FACTORS
                for stride in BITCAST_DENSE_STRIDES if stride != 1)
    yield from ((f"block_deinterleaved = {factor}", f"bd{factor}")
                for factor in BITCAST_SPLIT_FACTORS)
    if source_count in BITCAST_GROUP_COUNTS:
        for slots in BITCAST_GROUP_SLOTS:
            for stride in BITCAST_DENSE_STRIDES:
                layout = f"num_groups = {source_count}, slots = {slots}"
                suffix = f"g{source_count}s{slots}"
                if stride != 1:
                    layout += f", lane_stride = {stride}"
                    suffix += f"ls{stride}"
                yield layout, suffix
        # A no-slots group keeps data compact at lane i; an equal-width
        # bitcast preserves that register footprint, so the same layout is
        # legal on both sides without a lane transfer.
        for stride in BITCAST_DENSE_STRIDES:
            layout = f"num_groups = {source_count}"
            suffix = f"g{source_count}"
            if stride != 1:
                layout += f", lane_stride = {stride}"
                suffix += f"ls{stride}"
            yield layout, suffix


def _register_width_changing(pattern, VReg, pto, physical_type, source, result,
                             source_count, result_count):
    """Different element widths: only contiguous -> contiguous is legal."""
    _register_layout(pattern, VReg, pto, physical_type, source, result,
                     source_count, result_count, "contiguous", "c")


def _register_same_width(pattern, VReg, pto, physical_type, source, result,
                         source_count, result_count):
    """Equal element widths: carry every supported layout unchanged."""
    _register_layout(pattern, VReg, pto, physical_type, source, result,
                     source_count, result_count, "contiguous", "c")
    for layout, suffix in _same_width_layouts(source_count):
        _register_layout(pattern, VReg, pto, physical_type, source, result,
                         source_count, result_count, layout, suffix)


def _footprint_pairs(equal_width):
    """Yield legal logical type pairs for one of the two bitcast classes."""
    for source, source_bits in STORAGE_BITS.items():
        for result, result_bits in STORAGE_BITS.items():
            if (source_bits == result_bits) != equal_width:
                continue
            for source_count in LEGAL_ELEMENT_COUNTS:
                total_bits = source_count * source_bits
                if total_bits % result_bits:
                    continue
                result_count = total_bits // result_bits
                if result_count not in LEGAL_ELEMENT_COUNTS:
                    continue
                yield source, result, source_count, result_count


def register(pattern, VReg, N, pto, physical_type):
    del N
    # Class 1: equal storage width.  The physical layout is carried unchanged.
    for source, result, source_count, result_count in _footprint_pairs(True):
        _register_same_width(pattern, VReg, pto, physical_type, source, result,
                             source_count, result_count)

    # Class 2: different storage width.  Only contiguous -> contiguous exists.
    for source, result, source_count, result_count in _footprint_pairs(False):
        _register_width_changing(pattern, VReg, pto, physical_type, source,
                                 result, source_count, result_count)
