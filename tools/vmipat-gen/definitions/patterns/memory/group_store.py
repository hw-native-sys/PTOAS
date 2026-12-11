# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Explicit group-store dataflow for scalar packets, dense rows and channel banks.

Dense aligned candidates and unaligned streams are parallel choices.
D2 full chunks use paired stores at every address, as in native lowering.
Contiguous full chunks use ordinary stores at every address, as in native lowering.
Short rows require the explicit scalar, packet, or one-block contracts below.
Memref ports require identity layouts, matching the native write-access
contract. Non-identity subviews and reinterpret views require separate address
normalization before they can use these recipes.
"""
from itertools import product

from vmipat_framework import VReg
from vmipat_framework import Scalar
from vmipat_framework import N
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin

from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from vmipat_framework import NonConstant, Positive

from definitions.patterns.memory.memory_basic import add_element_offset, add_scaled_element_offset
from vmipat_framework import AlignedAddress
from vmipat_framework import ConstantRange, IdentityMemRef, ODSOps


ELEMENTS = ((builtin.i8, 8), (builtin.si8, 8), (builtin.ui8, 8),
            (builtin.i16, 16), (builtin.si16, 16), (builtin.ui16, 16),
            (builtin.f16, 16), (builtin.bf16, 16),
            (builtin.i32, 32), (builtin.si32, 32), (builtin.ui32, 32), (builtin.f32, 32),
            (pto_types.hif8, 8), (pto_types.f8E8M0, 8),
            (pto_types.f4E1M2x2, 8), (pto_types.f4E2M1x2, 8),
            (pto_types.hif8x2, 16), (pto_types.bf16x2, 32), (builtin.tf32, 32))

LOW_PRECISION_ELEMENTS = ((builtin.f8E4M3, 8), (builtin.f8E4M3FN, 8),
                          (builtin.f8E4M3FNUZ, 8), (builtin.f8E4M3B11FNUZ, 8),
                          (builtin.f8E5M2, 8), (builtin.f8E5M2FNUZ, 8))


def _memory_types(scalar_type, element, memref):
    """Use the same address and stride types for direct and stream stores."""
    pointer = pto_types.ptr(elementType=element, memorySpace=pto_types.attrs.address_space.vec)
    destination = IdentityMemRef[pointer] if memref else scalar_type[pointer]
    return destination, scalar_type[builtin.index], scalar_type[(builtin.index, builtin.i32, builtin.i64)]


def _store_stream_packet(pto, value, dst, off, count):
    """Store a contiguous packet through the stateful store/flush pair."""
    base = pto.addptr(dst, off, result=dst.type, role="scalar")
    align = pto.init_align(result=pto.align, role="memorySetup")
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    advance = arith.constant(value=NumericAttr(count, builtin.i32), result=builtin.i32, role="scalar")
    next_align, next_base = pto.vstus(
        align, advance, value, base,
        align_out=pto.align, base_out=base.type,
        role="memoryWrite")
    zero = arith.constant(value=NumericAttr(0, builtin.i32), result=builtin.i32, role="scalar")
    pto.vstas(next_align, next_base, zero, role="memoryWrite")


def _register_point_stores(pattern, vreg, scalar_type, n, pto):
    def register_case(element, bits, groups, memref=False):
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        value_type = vreg[n, element, layout_types.group(groups, slots=1)]
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        suffix = "_memref" if memref else ""

        # Native slots=1 lowering accepts dynamic strides but rejects known
        # zero/negative strides, including the single-group case.
        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": Positive(allow_dynamic=True)},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g{groups}s1{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off, row_stride = dst[0], off[0], row_stride[0]
            for group, part in enumerate(value):
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern='PAT_VL1', result=pto.mask(granularity=MaskGranularity(bits)),
                    role="predicateSetup")
                address = off
                if group:
                    address = add_scaled_element_offset(pto, off, row_stride, group)
                pto.vsts(part, dst, address, mask,
                         dist=f"1PT_B{bits}", role="memoryWrite")
            return ()

    for element, bits in ELEMENTS:
        for groups in (1, 2, 4, 8):
            register_case(element, bits, groups)
            register_case(element, bits, groups, memref=True)

    # A single logical group always uses the point-store distribution, even
    # when its producer carries the value in an eight-slot packet.
    def register_scalar_packet(element, bits, memref=False, lane_stride=1):
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        layout = layout_types.group(1, slots=8)
        suffix = ""
        if lane_stride != 1:
            layout = layout.with_stride(lane_stride)
            suffix = f"_ls{lane_stride}"
        value_type = vreg[n, element, layout]
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        memory_suffix = "_memref" if memref else ""

        @pattern("pto.vmi.group_store", N=(1,),
                 attrs={"num_groups": 1},
                 where={"row_stride": 1},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g1s8{suffix}_point{memory_suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            mask = getattr(pto, f"pset_b{bits}")(
                pattern='PAT_VL1', result=pto.mask(granularity=MaskGranularity(bits)),
                role="predicateSetup")
            pto.vsts(value[0], dst[0], off[0], mask,
                     dist=f"1PT_B{bits}", role="memoryWrite")
            return ()

    for element, bits in ELEMENTS:
        register_scalar_packet(element, bits)
        register_scalar_packet(element, bits, memref=True)
        for lane_stride in (2, 4):
            register_scalar_packet(element, bits, lane_stride=lane_stride)
            register_scalar_packet(element, bits, memref=True, lane_stride=lane_stride)

    # The built-in fp8 formats are 8-bit elements but are kept in their own
    # list so the general element family above is not widened implicitly.

    for element, bits in LOW_PRECISION_ELEMENTS:
        for groups in (1, 2, 4, 8):
            register_case(element, bits, groups)
            register_case(element, bits, groups, memref=True)
        register_scalar_packet(element, bits)
        register_scalar_packet(element, bits, memref=True)
        for lane_stride in (2, 4):
            register_scalar_packet(element, bits, lane_stride=lane_stride)
            register_scalar_packet(element, bits, memref=True, lane_stride=lane_stride)


# A full slots=8 packet selects direct or stateful stores by the same
# address proof used by the legacy lowering.
def _register_full_packets(pattern, vreg, scalar_type, n, pto, physical_type):
    def register_aligned_packet(element, memref=False):
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        value_type = vreg[n, element, layout_types.group(8, slots=8)]
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        suffix = "_memref" if memref else ""

        @pattern("pto.vmi.group_store", N=(8,),
                 attrs={"num_groups": 8},
                 where={"row_stride": 1, ('destination', 'offset'): AlignedAddress("destination", "offset", bytes=32)},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g8s8_aligned{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            mask = pto.pset_b32(pattern='PAT_VL8', result=pto.mask(granularity=MaskGranularity.B32),
                                role="predicateSetup")
            pto.vsts(value[0], dst, off, mask, role="memoryWrite")
            return ()

    for element in (builtin.i32, builtin.si32, builtin.ui32, builtin.f32, builtin.tf32, pto.bf16x2):
        register_aligned_packet(element)
        register_aligned_packet(element, memref=True)

    def register_stream_packet(element, memref=False):
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        value_type = vreg[n, element, layout_types.group(8, slots=8)]
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        suffix = "_memref" if memref else ""

        @pattern("pto.vmi.group_store", N=(8,),
                 attrs={"num_groups": 8},
                 where={"row_stride": 1, ('destination', 'offset'): AlignedAddress("destination", "offset", bytes=32,
                     negate=True)},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g8s8_stream{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            _store_stream_packet(pto, value[0], dst, off, 8)
            return ()

    for element in (builtin.i32, builtin.si32, builtin.ui32, builtin.f32, builtin.tf32, pto.bf16x2):
        register_stream_packet(element)
        register_stream_packet(element, memref=True)

    # Packed-byte stores keep 32-bit logical values until the memory write.
    # For an aligned full packet the physical graph narrows each carrier twice.
    def register_aligned_packed_byte(element, destination_element, memref=False):
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        value_type = vreg[n, element, layout_types.group(8, slots=8)]
        destination, index, element_offset = _memory_types(scalar_type, destination_element, memref)
        memory_suffix = "_memref" if memref else ""

        @pattern(
            "pto.vmi.group_store",
            N=(8,),
            attrs={"num_groups": 8},
            where={"row_stride": 1, ('destination', 'offset'): AlignedAddress("destination", "offset", bytes=32)},
            name=f"gstore_{str(element).removeprefix('!pto.')}_to_{destination_element}_g8s8_aligned{memory_suffix}",
        )
        def store(value: value_type, dst: destination, off: element_offset, row_stride: index) -> ():
            packed16 = pto.vpack(value[0], part='LOWER', result=physical_type(builtin.ui16), role="pack")
            packed8 = pto.vpack(packed16, part='LOWER', result=physical_type(builtin.ui8), role="pack")
            mask = pto.pset_b8(pattern='PAT_VL8',
                result=pto.mask(granularity=MaskGranularity.B8),
                role="predicateSetup")
            pto.vsts(packed8, dst[0], off[0], mask, dist="NORM_B8", role="memoryWrite")
            return ()

    for element in (builtin.i32, builtin.si32, builtin.ui32):
        for destination_element in (builtin.i8, builtin.si8, builtin.ui8):
            register_aligned_packed_byte(element, destination_element)
            register_aligned_packed_byte(element, destination_element, memref=True)


def _register_short_packets(pattern, vreg, scalar_type, n, pto, physical_type):
    def register_short_packet(element, bits, groups, aligned, memref=False):
        # Four-group payloads use the pointer-only compact-small contract,
        # including stores that pack i32 values into byte destinations.
        if memref and (groups == 4 or element in (pto.hif8x2, pto.bf16x2)):
            return
        value_type = vreg[n, element, layout_types.group(groups, slots=8)]
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        memory_suffix = "_memref" if memref else ""
        condition = AlignedAddress("destination", "offset", bytes=32, negate=not aligned)
        suffix = "aligned" if aligned else "stream"

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1, ('destination', 'offset'): condition},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g{groups}s8_{suffix}{memory_suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            if aligned:
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern=f"PAT_VL{groups}", result=pto.mask(granularity=MaskGranularity(bits)),
                    role="predicateSetup")
                if groups == 4 and bits == 32:
                    pto.vsts(value[0], dst, off, mask,
                             dist="NORM_B32", role="memoryWrite")
                else:
                    pto.vsts(value[0], dst, off, mask, role="memoryWrite")
                return ()

            _store_stream_packet(pto, value[0], dst, off, groups)
            return ()

    for element, bits in ELEMENTS + LOW_PRECISION_ELEMENTS:
        for groups in (2, 4):
            if groups == 2 or bits == 32:
                register_short_packet(element, bits, groups, True)
                register_short_packet(element, bits, groups, False)
                register_short_packet(element, bits, groups, True, memref=True)
                register_short_packet(element, bits, groups, False, memref=True)

    # A two-group lane-strided packet stores directly with the matching
    # packed distribution. The stream route first narrows its carrier to
    # contiguous lanes; signed and floating values recover their type view.
    def register_strided_short_packet(element, bits, lane_stride, aligned, memref=False):
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        value_type = vreg[n, element,
                          layout_types.group(2, slots=8, lane_stride=lane_stride)]
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        memory_suffix = "_memref" if memref else ""
        alignment = 32
        condition = AlignedAddress("destination", "offset", bytes=alignment, negate=not aligned)
        suffix = "aligned" if aligned else "stream"

        @pattern("pto.vmi.group_store", N=(2,),
                 attrs={"num_groups": 2},
                 where={"row_stride": 1, ('destination', 'offset'): condition},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g2s8_ls{lane_stride}_{suffix}{memory_suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            if aligned:
                mask_bits = 16 if bits == 8 and lane_stride == 2 else 32
                mask = getattr(pto, f"pset_b{mask_bits}")(
                    pattern='PAT_VL2', result=pto.mask(granularity=MaskGranularity(mask_bits)),
                    role="predicateSetup")
                dist = ("PK_B16" if mask_bits == 16 else
                        "PK4_B32" if lane_stride == 4 else "PK_B32")
                pto.vsts(value[0], dst, off, mask, dist=dist,
                         role="memoryWrite")
                return ()

            carrier_bits = bits * lane_stride
            compact = pto.vbitcast(
                value[0], result=physical_type(builtin.unsigned[carrier_bits]),
                role="view")
            while carrier_bits > bits:
                carrier_bits //= 2
                compact = pto.vpack(
                    compact, part='LOWER',
                    result=physical_type(builtin.unsigned[carrier_bits]), role="pack")
            if element != builtin.unsigned[bits]:
                compact = pto.vbitcast(
                    compact, result=physical_type(element), role="view")
            _store_stream_packet(pto, compact, dst, off, 2)
            return ()

    for (element, bits), lane_stride in product(ELEMENTS + LOW_PRECISION_ELEMENTS, (2, 4)):
        if bits not in (8, 16) or bits * lane_stride > 32:
            continue
        register_strided_short_packet(element, bits, lane_stride, True)
        register_strided_short_packet(element, bits, lane_stride, False)
        register_strided_short_packet(element, bits, lane_stride, True, memref=True)
        register_strided_short_packet(element, bits, lane_stride, False, memref=True)


# A 32-bit lane-stride-2 packet is a direct PK_B64 store when the address
# proof succeeds. Unknown and unaligned addresses have no valid compact
# conversion for a 32-bit carrier, so they retain the legacy rejection.
def _register_compact_packets(pattern, vreg, scalar_type, n, pto, physical_type):
    def register_lane_stride2_packet(element, groups, memref=False):
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        value_type = vreg[n, element,
                          layout_types.group(groups, slots=8, lane_stride=2)]
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        memory_suffix = "_memref" if memref else ""

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1,
                        ('destination', 'offset'): AlignedAddress("destination", "offset", bytes=32)},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g{groups}s8_ls2_aligned{memory_suffix}")
        def aligned(value: value_type, dst: destination, off: element_offset,
                    row_stride: index) -> ():
            dst, off = dst[0], off[0]
            mask = pto.pset_b32(pattern=f"PAT_VL{groups * 2}",
                                result=pto.mask(granularity=MaskGranularity.B32),
                                role="predicateSetup")
            pto.vsts(value[0], dst, off, dist="PK_B64", mask=mask,
                     role="memoryWrite")
            return ()

    for element in (builtin.i32, builtin.si32, builtin.ui32, builtin.f32, builtin.tf32, pto.bf16x2):
        for groups in (2, 8):
            register_lane_stride2_packet(element, groups)
            register_lane_stride2_packet(element, groups, memref=True)

    # Compact-small packets use one physical value for four or eight groups
    # when the logical payload is below one 256-bit carrier.  For lane-stride
    # layouts the carrier path is explicit: reinterpret to the wider unsigned
    # carrier, narrow it with LOWER packs, then reinterpret back to the VMI
    # element type.  This is the same physical graph emitted by the legacy
    # materializer, with no implicit layout conversion left to C++.
    def register_compact_small(element, bits, groups, lane_stride, aligned):
        # The native compact-small contract accepts pointer destinations only.
        # A memref twin would expand assignment's supported memory domain.
        layout = layout_types.group(groups, slots=8)
        if lane_stride != 1:
            layout = layout.with_stride(lane_stride)
        value_type = vreg[n, element, layout]
        destination = scalar_type[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)]
        index = scalar_type[builtin.index]
        element_offset = scalar_type[(builtin.index, builtin.i32, builtin.i64)]
        address_condition = AlignedAddress("destination", "offset", bytes=32, negate=not aligned)
        suffix = "aligned" if aligned else "stream"

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1,
                        ('destination', 'offset'): address_condition},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g{groups}s8_ls{lane_stride}_{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            compact = value[0]
            if lane_stride != 1:
                unsigned = builtin.unsigned[bits * lane_stride]
                compact = pto.vbitcast(
                    compact, result=physical_type(unsigned), role="view")
                current_bits = bits * lane_stride
                while current_bits > bits:
                    current_bits //= 2
                    compact = pto.vpack(
                        compact, part='LOWER', result=physical_type(
                            builtin.unsigned[current_bits]), role="pack")
                if element != builtin.unsigned[bits]:
                    compact = pto.vbitcast(
                        compact, result=physical_type(element), role="view")

            if aligned:
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern=f"PAT_VL{groups}", result=pto.mask(granularity=MaskGranularity(bits)),
                    role="predicateSetup")
                pto.vsts(compact, dst, off, dist=f"NORM_B{bits}",
                         mask=mask, role="memoryWrite")
                return ()

            _store_stream_packet(pto, compact, dst, off, groups)
            return ()

    compact_elements = ((builtin.i8, 8), (builtin.si8, 8), (builtin.ui8, 8),
                        (builtin.i16, 16), (builtin.si16, 16), (builtin.ui16, 16),
                        (builtin.f16, 16), (builtin.bf16, 16),
                        (pto.hif8, 8), (pto.f8E8M0, 8),
                        (pto.f4E1M2x2, 8), (pto.f4E2M1x2, 8),
                        (pto.hif8x2, 16))
    for (element, bits), groups in product(compact_elements + LOW_PRECISION_ELEMENTS, (4, 8)):
        register_compact_small(element, bits, groups, 1, True)
        register_compact_small(element, bits, groups, 1, False)
        if bits not in (8, 16):
            continue
        for lane_stride in (2, 4):
            if bits * lane_stride > 32:
                continue
            register_compact_small(element, bits, groups, lane_stride, True)
            register_compact_small(element, bits, groups, lane_stride, False)


# Each logical group occupies one 32-byte block. The address control is
# derived explicitly from the matched constant row stride. Native vsstb
# accepts the original destination offset without an aligned32 gate.
def _register_block_and_packed_stores(pattern, vreg, scalar_type, n, pto, physical_type):
    def register_block(element, bits, groups):
        group_size = 256 // bits
        count = groups * group_size
        value_type = vreg[n, element, layout_types.contiguous()]
        destination = scalar_type[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)]
        index = scalar_type[builtin.index]
        element_offset = scalar_type[(builtin.index, builtin.i32, builtin.i64)]

        @pattern("pto.vmi.group_store", N=(count,),
                 attrs={"num_groups": groups},
                 where={"row_stride": ConstantRange(group_size, 65535 * group_size,
                                                    multiple_of=group_size)},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_g{groups}_block")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            divisor = arith.constant(value=NumericAttr(group_size, builtin.index),
                                     result=builtin.index, role="scalar")
            blocks = arith.divsi(row_stride[0], divisor,
                                 result=builtin.index, role="scalar")
            stride = arith.index_cast(blocks, out=builtin.i16, role="scalar")
            zero = arith.constant(value=NumericAttr(0, builtin.i16),
                                  result=builtin.i16, role="scalar")
            if groups == 8:
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                    role="predicateSetup")
            else:
                active = arith.constant(value=NumericAttr(count, builtin.i32),
                                        result=builtin.i32, role="scalar")
                mask = getattr(pto, f"plt_b{bits}")(
                    active, mask=pto.mask(granularity=MaskGranularity(bits)), scalar_out=builtin.i32,
                    role="predicateSetup")[0]
            base = pto.addptr(dst[0], off[0], result=dst[0].type, role="scalar")
            pto.vsstb(value[0], base, stride, zero, mask, role="memoryWrite")
            return ()

    # One-block rows use the baseline vsstb contract. Arbitrary short-row
    # extraction plus stream writes are not another supported lowering.
    for element, bits in ELEMENTS + LOW_PRECISION_ELEMENTS:
        for groups in (1, 2, 4, 8):
            if groups * (256 // bits) in (1, 2, 4, 8, 64, 128, 256):
                register_block(element, bits, groups)

    def register_packed_direct(element, groups, destination_element, memref=False):
        # Four-group payloads use the pointer-only compact-small contract,
        # including stores that pack i32 values into byte destinations.
        if memref and (groups == 4 or element in (pto.hif8x2, pto.bf16x2)):
            return
        value_type = vreg[n, element, layout_types.group(groups, slots=8)]
        destination, index, element_offset = _memory_types(scalar_type, destination_element, memref)
        memory_suffix = "_memref" if memref else ""

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1, ('destination', 'offset'): AlignedAddress("destination", "offset", bytes=32)},
                 name=(f"gstore_{str(element).removeprefix('!pto.')}_to_{destination_element}"
                       f"_g{groups}s8_aligned{memory_suffix}"))
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            live = pto.pset_b32(pattern=f"PAT_VL{groups}",
                result=pto.mask(granularity=MaskGranularity.B32),
                                role="predicateSetup")
            pto.vsts(value[0], dst[0], off[0], live,
                     dist="PK4_B32", role="memoryWrite")
            return ()

    # Group values occupy consecutive b32 lanes. The packed distribution
    # writes their low bytes directly; no lane selection is required.
    for element in (builtin.i32, builtin.si32, builtin.ui32):
        for destination_element in (builtin.i8, builtin.si8, builtin.ui8):
            for groups in (2, 4):
                register_packed_direct(element, groups, destination_element)
                register_packed_direct(element, groups, destination_element, memref=True)

    def register_packed_stream(element, groups, destination_element, memref=False):
        # Four-group payloads use the pointer-only compact-small contract,
        # including stores that pack i32 values into byte destinations.
        if memref and (groups == 4 or element in (pto.hif8x2, pto.bf16x2)):
            return
        value_type = vreg[n, element, layout_types.group(groups, slots=8)]
        destination, index, element_offset = _memory_types(scalar_type, destination_element, memref)
        memory_suffix = "_memref" if memref else ""

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1, ('destination', 'offset'): AlignedAddress("destination", "offset", bytes=32,
                     negate=True)},
                 name=(f"gstore_{str(element).removeprefix('!pto.')}_to_{destination_element}"
                       f"_g{groups}s8_stream{memory_suffix}"))
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=NumericAttr(0, builtin.i32), result=builtin.i32, role="scalar")
            packed16 = pto.vpack(value[0], part='LOWER', result=physical_type(builtin.ui16), role="pack")
            packed8 = pto.vpack(packed16, part='LOWER', result=physical_type(builtin.ui8), role="pack")
            base = pto.addptr(dst[0], off[0], result=dst[0].type, role="scalar")
            align = pto.init_align(result=pto.align, role="memorySetup")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            advance = arith.constant(value=NumericAttr(groups, builtin.i32), result=builtin.i32, role="scalar")
            next_align, next_base = pto.vstus(
                align, advance, packed8, base, align_out=pto.align,
                base_out=base.type, role="memoryWrite")
            pto.vstas(next_align, next_base, zero, role="memoryWrite")
            return ()

    for element in (builtin.i32, builtin.si32, builtin.ui32):
        for groups in (2, 4, 8):
            for destination_element in (builtin.i8, builtin.si8, builtin.ui8):
                register_packed_stream(element, groups, destination_element)
                register_packed_stream(element, groups, destination_element, memref=True)


# slots=1 remains the per-group point-store representation.

# Native lowerContiguousGroupStore uses one ordinary store per physical
# part, without address-alignment or constant-row-stride gates.
def _register_full_chunks(pattern, vreg, scalar_type, n, pto):
    def register_contiguous_full_chunks(element, bits, count, groups, memref=False):
        value_type = vreg[n, element, layout_types.contiguous()]
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        suffix = "_memref" if memref else ""
        lanes_per_part = PHYSICAL_VREG_BITS // bits
        chunks_per_group = count // (groups * lanes_per_part)

        @pattern("pto.vmi.group_store", N=(count,),
                 attrs={"num_groups": groups},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_c{count}_g{groups}_full{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            for group in range(groups):
                for chunk in range(chunks_per_group):
                    mask = getattr(pto, f"pset_b{bits}")(
                        pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                        role="predicateSetup")
                    address = off[0]
                    if group:
                        address = add_scaled_element_offset(pto, address, row_stride[0], group)
                    if chunk:
                        address = add_element_offset(pto, address, chunk * lanes_per_part)
                    pto.vsts(value[group * chunks_per_group + chunk],
                             dst[0], address, mask, role="memoryWrite")
            return ()


    def register_deinterleaved2_full_chunks(element, bits, count, groups, memref=False):
        value_type = vreg[n, element, layout_types.deinterleaved(2)]
        if memref and element in (pto.hif8x2, pto.bf16x2):
            return
        destination, index, element_offset = _memory_types(scalar_type, element, memref)
        suffix = "_memref" if memref else ""
        lanes_per_part = PHYSICAL_VREG_BITS // bits
        chunks_per_group = count // (groups * 2 * lanes_per_part)
        chunks_per_half = groups * chunks_per_group

        @pattern("pto.vmi.group_store", N=(count,),
                 attrs={"num_groups": groups},
                 name=f"gstore_{str(element).removeprefix('!pto.')}_d2c{count}_g{groups}_full{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            if len(value) != 2 * chunks_per_half:
                raise ValueError("deinterleaved group_store physical arity mismatch")
            for group in range(groups):
                for chunk in range(chunks_per_group):
                    part_index = group * chunks_per_group + chunk
                    mask = getattr(pto, f"pset_b{bits}")(
                        pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                        role="predicateSetup")
                    address = off[0]
                    if group:
                        address = add_scaled_element_offset(pto, address, row_stride[0], group)
                    if chunk:
                        address = add_element_offset(pto, address, chunk * 2 * lanes_per_part)
                    pto.vstsx2(value[part_index],
                                value[chunks_per_half + part_index],
                                dst[0], address, mask,
                                dist=f"INTLV_B{bits}", role="memoryWrite")
            return ()


    for (element, bits), count, groups in product(
            ELEMENTS + LOW_PRECISION_ELEMENTS, (1, 2, 4, 8, 64, 128, 256), (1, 2, 4, 8)):
        if count % (groups * (PHYSICAL_VREG_BITS // bits)) == 0:
            register_contiguous_full_chunks(element, bits, count, groups)
            register_contiguous_full_chunks(element, bits, count, groups, memref=True)
    for element, bits in ELEMENTS:
        for count, groups in ((128, 1), (256, 1), (256, 2)):
            if count // groups >= 2 * (PHYSICAL_VREG_BITS // bits):
                register_deinterleaved2_full_chunks(element, bits, count, groups)
                register_deinterleaved2_full_chunks(element, bits, count, groups, memref=True)

    # Do not enroll all-layout scalar fallback graphs: they admit layouts and
    # row strides outside the baseline grouped-store contracts above.


def register(pattern, pto):
    _register_point_stores(pattern, VReg, Scalar, N, pto)
    _register_full_packets(pattern, VReg, Scalar, N, pto, physical_vreg_type)
    _register_short_packets(pattern, VReg, Scalar, N, pto, physical_vreg_type)
    _register_compact_packets(pattern, VReg, Scalar, N, pto, physical_vreg_type)
    _register_block_and_packed_stores(pattern, VReg, Scalar, N, pto, physical_vreg_type)
    _register_full_chunks(pattern, VReg, Scalar, N, pto)
