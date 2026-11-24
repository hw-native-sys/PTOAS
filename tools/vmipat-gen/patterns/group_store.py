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

from patterns.memory_basic import add_element_offset, add_scaled_element_offset
from vmipat_framework import AttrLiteral, ConstantRange, IdentityMemRef, ODSOps


def register(pattern, VReg, Scalar, N, pto, physical_type):
    elements = (("i8", 8), ("si8", 8), ("ui8", 8),
                ("i16", 16), ("si16", 16), ("ui16", 16),
                ("f16", 16), ("bf16", 16),
                ("i32", 32), ("si32", 32), ("ui32", 32), ("f32", 32),
                ("!pto.hif8", 8), ("!pto.f8E8M0", 8),
                ("!pto.f4E1M2x2", 8), ("!pto.f4E2M1x2", 8),
                ("!pto.hif8x2", 16), ("!pto.bf16x2", 32), ("tf32", 32))

    def register_case(element, bits, groups, memref=False):
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        value_type = VReg[N, element, f"num_groups = {groups}, slots = 1"]
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        # Native slots=1 lowering accepts dynamic strides but rejects known
        # zero/negative strides, including the single-group case.
        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": "positive_if_constant"},
                 name=f"gstore_{element.removeprefix('!pto.')}_g{groups}s1{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off, row_stride = dst[0], off[0], row_stride[0]
            for group, part in enumerate(value):
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern="PAT_VL1", result=f"!pto.mask<b{bits}>",
                    role="predicateSetup")
                address = off
                if group:
                    address = add_scaled_element_offset(pto, off, row_stride, group)
                pto.vsts(part, dst, address, mask,
                         dist=f"1PT_B{bits}", role="memoryWrite")
            return ()

    for element, bits in elements:
        for groups in (1, 2, 4, 8):
            register_case(element, bits, groups)
            register_case(element, bits, groups, memref=True)

    # A single logical group always uses the point-store distribution, even
    # when its producer carries the value in an eight-slot packet.
    def register_scalar_packet(element, bits, memref=False, lane_stride=1):
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        layout = "num_groups = 1, slots = 8"
        suffix = ""
        if lane_stride != 1:
            layout += f", lane_stride = {lane_stride}"
            suffix = f"_ls{lane_stride}"
        value_type = VReg[N, element, layout]
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        memory_suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        @pattern("pto.vmi.group_store", N=(1,),
                 attrs={"num_groups": 1},
                 where={"row_stride": 1},
                 name=f"gstore_{element.removeprefix('!pto.')}_g1s8{suffix}_point{memory_suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            mask = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_VL1", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            pto.vsts(value[0], dst[0], off[0], mask,
                     dist=f"1PT_B{bits}", role="memoryWrite")
            return ()

    for element, bits in elements:
        register_scalar_packet(element, bits)
        register_scalar_packet(element, bits, memref=True)
        for lane_stride in (2, 4):
            register_scalar_packet(element, bits, lane_stride=lane_stride)
            register_scalar_packet(element, bits, memref=True, lane_stride=lane_stride)

    # The built-in fp8 formats are 8-bit elements but are kept in their own
    # list so the general element family above is not widened implicitly.
    low_precision_elements = (("f8E4M3", 8), ("f8E4M3FN", 8),
                              ("f8E4M3FNUZ", 8), ("f8E4M3B11FNUZ", 8),
                              ("f8E5M2", 8), ("f8E5M2FNUZ", 8))
    for element, bits in low_precision_elements:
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

    def register_aligned_packet(element, memref=False):
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        value_type = VReg[N, element, "num_groups = 8, slots = 8"]
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        @pattern("pto.vmi.group_store", N=(8,),
                 attrs={"num_groups": 8},
                 where={"row_stride": 1, "destination,offset": "aligned32"},
                 name=f"gstore_{element.removeprefix('!pto.')}_g8s8_aligned{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            mask = pto.pset_b32(pattern="PAT_VL8", result="!pto.mask<b32>",
                                role="predicateSetup")
            pto.vsts(value[0], dst, off, mask, role="memoryWrite")
            return ()

    for element in ("i32", "si32", "ui32", "f32", "tf32", "!pto.bf16x2"):
        register_aligned_packet(element)
        register_aligned_packet(element, memref=True)

    def register_stream_packet(element, memref=False):
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        value_type = VReg[N, element, "num_groups = 8, slots = 8"]
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        @pattern("pto.vmi.group_store", N=(8,),
                 attrs={"num_groups": 8},
                 where={"row_stride": 1, "destination,offset": "not_aligned32"},
                 name=f"gstore_{element.removeprefix('!pto.')}_g8s8_stream{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            base = pto.addptr(dst, off, result=dst.type, role="scalar")
            align = pto.init_align(result="!pto.align", role="memorySetup")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            advance = arith.constant(value=AttrLiteral("8 : i32"),
                                   result="i32", role="scalar")
            next_align, next_base = pto.vstus(
                align, advance, value[0], base,
                align_out="!pto.align", base_out=base.type,
                role="memoryWrite")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=AttrLiteral("0 : i32"),
                                result="i32", role="scalar")
            pto.vstas(next_align, next_base, zero, role="memoryWrite")
            return ()

    for element in ("i32", "si32", "ui32", "f32", "tf32", "!pto.bf16x2"):
        register_stream_packet(element)
        register_stream_packet(element, memref=True)

    # Packed-byte stores keep 32-bit logical values until the memory write.
    # For an aligned full packet the physical graph narrows each carrier twice.
    def register_aligned_packed_byte(element, destination_element, memref=False):
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        value_type = VReg[N, element, "num_groups = 8, slots = 8"]
        destination = (IdentityMemRef[f"!pto.ptr<{destination_element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{destination_element}, ub>"])
        memory_suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        @pattern("pto.vmi.group_store", N=(8,),
                 attrs={"num_groups": 8},
                 where={"row_stride": 1, "destination,offset": "aligned32"},
                 name=f"gstore_{element.removeprefix('!pto.')}_to_{destination_element}_g8s8_aligned{memory_suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            packed16 = pto.vpack(
                value[0], part="LOWER", result=physical_type("ui16"),
                role="pack")
            packed8 = pto.vpack(
                packed16, part="LOWER", result=physical_type("ui8"),
                role="pack")
            mask = pto.pset_b8(pattern="PAT_VL8", result="!pto.mask<b8>",
                                role="predicateSetup")
            pto.vsts(packed8, dst[0], off[0], mask, dist="NORM_B8",
                     role="memoryWrite")
            return ()

    for element in ("i32", "si32", "ui32"):
        for destination_element in ("i8", "si8", "ui8"):
            register_aligned_packed_byte(element, destination_element)
            register_aligned_packed_byte(element, destination_element, memref=True)


    def register_short_packet(element, bits, groups, aligned, memref=False):
        # Four-group payloads use the pointer-only compact-small contract,
        # including stores that pack i32 values into byte destinations.
        if memref and (groups == 4 or element in ("!pto.hif8x2", "!pto.bf16x2")):
            return
        value_type = VReg[N, element, f"num_groups = {groups}, slots = 8"]
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        memory_suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]
        condition = "aligned32" if aligned else "not_aligned32"
        suffix = "aligned" if aligned else "stream"

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1, "destination,offset": condition},
                 name=f"gstore_{element.removeprefix('!pto.')}_g{groups}s8_{suffix}{memory_suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            if aligned:
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern=f"PAT_VL{groups}", result=f"!pto.mask<b{bits}>",
                    role="predicateSetup")
                if groups == 4 and bits == 32:
                    pto.vsts(value[0], dst, off, mask,
                             dist="NORM_B32", role="memoryWrite")
                else:
                    pto.vsts(value[0], dst, off, mask, role="memoryWrite")
                return ()

            base = pto.addptr(dst, off, result=dst.type, role="scalar")
            align = pto.init_align(result="!pto.align", role="memorySetup")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            advance = arith.constant(value=AttrLiteral(f"{groups} : i32"),
                                   result="i32", role="scalar")
            next_align, next_base = pto.vstus(
                align, advance, value[0], base,
                align_out="!pto.align", base_out=base.type,
                role="memoryWrite")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=AttrLiteral("0 : i32"),
                                result="i32", role="scalar")
            pto.vstas(next_align, next_base, zero, role="memoryWrite")
            return ()

    for element, bits in elements + low_precision_elements:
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
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        value_type = VReg[N, element,
                          f"num_groups = 2, slots = 8, lane_stride = {lane_stride}"]
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        memory_suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]
        alignment = 32
        condition = f"aligned{alignment}" if aligned else f"not_aligned{alignment}"
        suffix = "aligned" if aligned else "stream"

        @pattern("pto.vmi.group_store", N=(2,),
                 attrs={"num_groups": 2},
                 where={"row_stride": 1, "destination,offset": condition},
                 name=f"gstore_{element.removeprefix('!pto.')}_g2s8_ls{lane_stride}_{suffix}{memory_suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            if aligned:
                mask_bits = 16 if bits == 8 and lane_stride == 2 else 32
                mask = getattr(pto, f"pset_b{mask_bits}")(
                    pattern="PAT_VL2", result=f"!pto.mask<b{mask_bits}>",
                    role="predicateSetup")
                dist = ("PK_B16" if mask_bits == 16 else
                        "PK4_B32" if lane_stride == 4 else "PK_B32")
                pto.vsts(value[0], dst, off, mask, dist=dist,
                         role="memoryWrite")
                return ()

            carrier_bits = bits * lane_stride
            compact = pto.vbitcast(
                value[0], result=physical_type(f"ui{carrier_bits}"),
                role="view")
            while carrier_bits > bits:
                carrier_bits //= 2
                compact = pto.vpack(
                    compact, part="LOWER",
                    result=physical_type(f"ui{carrier_bits}"), role="pack")
            if element != f"ui{bits}":
                compact = pto.vbitcast(
                    compact, result=physical_type(element), role="view")
            base = pto.addptr(dst, off, result=dst.type, role="scalar")
            align = pto.init_align(result="!pto.align", role="memorySetup")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            advance = arith.constant(value=AttrLiteral("2 : i32"),
                                   result="i32", role="scalar")
            next_align, next_base = pto.vstus(
                align, advance, compact, base,
                align_out="!pto.align", base_out=base.type,
                role="memoryWrite")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=AttrLiteral("0 : i32"),
                                result="i32", role="scalar")
            pto.vstas(next_align, next_base, zero, role="memoryWrite")
            return ()

    for element, bits in elements + low_precision_elements:
        if bits in (8, 16):
            for lane_stride in (2, 4):
                if bits * lane_stride <= 32:
                    register_strided_short_packet(element, bits, lane_stride,
                                                  True)
                    register_strided_short_packet(element, bits, lane_stride,
                                                  False)
                    register_strided_short_packet(element, bits, lane_stride,
                                                  True, memref=True)
                    register_strided_short_packet(element, bits, lane_stride,
                                                  False, memref=True)

    # A 32-bit lane-stride-2 packet is a direct PK_B64 store when the address
    # proof succeeds. Unknown and unaligned addresses have no valid compact
    # conversion for a 32-bit carrier, so they retain the legacy rejection.
    def register_lane_stride2_packet(element, groups, memref=False):
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        value_type = VReg[N, element,
                          f"num_groups = {groups}, slots = 8, lane_stride = 2"]
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        memory_suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1,
                        "destination,offset": "aligned32"},
                 name=f"gstore_{element.removeprefix('!pto.')}_g{groups}s8_ls2_aligned{memory_suffix}")
        def aligned(value: value_type, dst: destination, off: element_offset,
                    row_stride: index) -> ():
            dst, off = dst[0], off[0]
            mask = pto.pset_b32(pattern=f"PAT_VL{groups * 2}",
                                result="!pto.mask<b32>",
                                role="predicateSetup")
            pto.vsts(value[0], dst, off, dist="PK_B64", mask=mask,
                     role="memoryWrite")
            return ()

    for element in ("i32", "si32", "ui32", "f32", "tf32", "!pto.bf16x2"):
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
        layout = f"num_groups = {groups}, slots = 8"
        if lane_stride != 1:
            layout += f", lane_stride = {lane_stride}"
        value_type = VReg[N, element, layout]
        destination = Scalar[f"!pto.ptr<{element}, ub>"]
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]
        address_condition = "aligned32" if aligned else "not_aligned32"
        suffix = "aligned" if aligned else "stream"

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1,
                        "destination,offset": address_condition},
                 name=f"gstore_{element.removeprefix('!pto.')}_g{groups}s8_ls{lane_stride}_{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            dst, off = dst[0], off[0]
            compact = value[0]
            if lane_stride != 1:
                unsigned = f"ui{bits * lane_stride}"
                compact = pto.vbitcast(
                    compact, result=physical_type(unsigned), role="view")
                current_bits = bits * lane_stride
                while current_bits > bits:
                    current_bits //= 2
                    compact = pto.vpack(
                        compact, part="LOWER", result=physical_type(
                            f"ui{current_bits}"), role="pack")
                if element != f"ui{bits}":
                    compact = pto.vbitcast(
                        compact, result=physical_type(element), role="view")

            if aligned:
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern=f"PAT_VL{groups}", result=f"!pto.mask<b{bits}>",
                    role="predicateSetup")
                pto.vsts(compact, dst, off, dist=f"NORM_B{bits}",
                         mask=mask, role="memoryWrite")
                return ()

            base = pto.addptr(dst, off, result=dst.type, role="scalar")
            align = pto.init_align(result="!pto.align", role="memorySetup")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            advance = arith.constant(value=AttrLiteral(f"{groups} : i32"),
                                   result="i32", role="scalar")
            next_align, next_base = pto.vstus(
                align, advance, compact, base,
                align_out="!pto.align", base_out=base.type,
                role="memoryWrite")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=AttrLiteral("0 : i32"),
                                result="i32", role="scalar")
            pto.vstas(next_align, next_base, zero, role="memoryWrite")
            return ()

    compact_elements = (("i8", 8), ("si8", 8), ("ui8", 8),
                        ("i16", 16), ("si16", 16), ("ui16", 16),
                        ("f16", 16), ("bf16", 16),
                        ("!pto.hif8", 8), ("!pto.f8E8M0", 8),
                        ("!pto.f4E1M2x2", 8), ("!pto.f4E2M1x2", 8),
                        ("!pto.hif8x2", 16))
    for element, bits in compact_elements + low_precision_elements:
        for groups in (4, 8):
            register_compact_small(element, bits, groups, 1, True)
            register_compact_small(element, bits, groups, 1, False)
            if bits in (8, 16):
                for lane_stride in (2, 4):
                    if bits * lane_stride <= 32:
                        register_compact_small(element, bits, groups,
                                               lane_stride, True)
                        register_compact_small(element, bits, groups,
                                               lane_stride, False)

    # Each logical group occupies one 32-byte block. The address control is
    # derived explicitly from the matched constant row stride. Native vsstb
    # accepts the original destination offset without an aligned32 gate.
    def register_block(element, bits, groups):
        group_size = 256 // bits
        count = groups * group_size
        value_type = VReg[N, element, "contiguous"]
        destination = Scalar[f"!pto.ptr<{element}, ub>"]
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        @pattern("pto.vmi.group_store", N=(count,),
                 attrs={"num_groups": groups},
                 where={"row_stride": ConstantRange(group_size, 65535 * group_size,
                                                    multiple_of=group_size)},
                 name=f"gstore_{element.removeprefix('!pto.')}_g{groups}_block")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            divisor = arith.constant(value=AttrLiteral(f"{group_size} : index"),
                                     result="index", role="scalar")
            blocks = arith.divsi(row_stride[0], divisor,
                                 result="index", role="scalar")
            stride = arith.index_cast(blocks, out="i16", role="scalar")
            zero = arith.constant(value=AttrLiteral("0 : i16"),
                                  result="i16", role="scalar")
            if groups == 8:
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                    role="predicateSetup")
            else:
                active = arith.constant(value=AttrLiteral(f"{count} : i32"),
                                        result="i32", role="scalar")
                mask = getattr(pto, f"plt_b{bits}")(
                    active, mask=f"!pto.mask<b{bits}>", scalar_out="i32",
                    role="predicateSetup")[0]
            base = pto.addptr(dst[0], off[0], result=dst[0].type, role="scalar")
            pto.vsstb(value[0], base, stride, zero, mask, role="memoryWrite")
            return ()

    # One-block rows use the baseline vsstb contract. Arbitrary short-row
    # extraction plus stream writes are not another supported lowering.
    for element, bits in elements + low_precision_elements:
        for groups in (1, 2, 4, 8):
            if groups * (256 // bits) in (1, 2, 4, 8, 64, 128, 256):
                register_block(element, bits, groups)

    def register_packed_direct(element, groups, destination_element, memref=False):
        # Four-group payloads use the pointer-only compact-small contract,
        # including stores that pack i32 values into byte destinations.
        if memref and (groups == 4 or element in ("!pto.hif8x2", "!pto.bf16x2")):
            return
        value_type = VReg[N, element, f"num_groups = {groups}, slots = 8"]
        destination = (IdentityMemRef[f"!pto.ptr<{destination_element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{destination_element}, ub>"])
        memory_suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1, "destination,offset": "aligned32"},
                 name=(f"gstore_{element.removeprefix('!pto.')}_to_{destination_element}"
                       f"_g{groups}s8_aligned{memory_suffix}"))
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            live = pto.pset_b32(pattern=f"PAT_VL{groups}", result="!pto.mask<b32>",
                                role="predicateSetup")
            pto.vsts(value[0], dst[0], off[0], live,
                     dist="PK4_B32", role="memoryWrite")
            return ()

    # Group values occupy consecutive b32 lanes. The packed distribution
    # writes their low bytes directly; no lane selection is required.
    for element in ("i32", "si32", "ui32"):
        for destination_element in ("i8", "si8", "ui8"):
            for groups in (2, 4):
                register_packed_direct(element, groups, destination_element)
                register_packed_direct(element, groups, destination_element, memref=True)

    def register_packed_stream(element, groups, destination_element, memref=False):
        # Four-group payloads use the pointer-only compact-small contract,
        # including stores that pack i32 values into byte destinations.
        if memref and (groups == 4 or element in ("!pto.hif8x2", "!pto.bf16x2")):
            return
        value_type = VReg[N, element, f"num_groups = {groups}, slots = 8"]
        destination = (IdentityMemRef[f"!pto.ptr<{destination_element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{destination_element}, ub>"])
        memory_suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]

        @pattern("pto.vmi.group_store", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"row_stride": 1, "destination,offset": "not_aligned32"},
                 name=(f"gstore_{element.removeprefix('!pto.')}_to_{destination_element}"
                       f"_g{groups}s8_stream{memory_suffix}"))
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=AttrLiteral("0 : i32"), result="i32", role="scalar")
            packed16 = pto.vpack(value[0], part="LOWER", result=physical_type("ui16"), role="pack")
            packed8 = pto.vpack(packed16, part="LOWER", result=physical_type("ui8"), role="pack")
            base = pto.addptr(dst[0], off[0], result=dst[0].type, role="scalar")
            align = pto.init_align(result="!pto.align", role="memorySetup")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            advance = arith.constant(value=AttrLiteral(f"{groups} : i32"), result="i32", role="scalar")
            next_align, next_base = pto.vstus(
                align, advance, packed8, base, align_out="!pto.align",
                base_out=base.type, role="memoryWrite")
            pto.vstas(next_align, next_base, zero, role="memoryWrite")
            return ()

    for element in ("i32", "si32", "ui32"):
        for groups in (2, 4, 8):
            for destination_element in ("i8", "si8", "ui8"):
                register_packed_stream(element, groups, destination_element)
                register_packed_stream(element, groups, destination_element, memref=True)

    # slots=1 remains the per-group point-store representation.

    # Native lowerContiguousGroupStore uses one ordinary store per physical
    # part, without address-alignment or constant-row-stride gates.
    def register_contiguous_full_chunks(element, bits, count, groups, memref=False):
        value_type = VReg[N, element, "contiguous"]
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]
        lanes_per_part = 2048 // bits
        chunks_per_group = count // (groups * lanes_per_part)

        @pattern("pto.vmi.group_store", N=(count,),
                 attrs={"num_groups": groups},
                 name=f"gstore_{element.removeprefix('!pto.')}_c{count}_g{groups}_full{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            for group in range(groups):
                for chunk in range(chunks_per_group):
                    mask = getattr(pto, f"pset_b{bits}")(
                        pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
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
        value_type = VReg[N, element, "deinterleaved = 2"]
        if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
            return
        destination = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                       Scalar[f"!pto.ptr<{element}, ub>"])
        suffix = "_memref" if memref else ""
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]
        lanes_per_part = 2048 // bits
        chunks_per_group = count // (groups * 2 * lanes_per_part)
        chunks_per_half = groups * chunks_per_group

        @pattern("pto.vmi.group_store", N=(count,),
                 attrs={"num_groups": groups},
                 name=f"gstore_{element.removeprefix('!pto.')}_d2c{count}_g{groups}_full{suffix}")
        def store(value: value_type, dst: destination, off: element_offset,
                  row_stride: index) -> ():
            if len(value) != 2 * chunks_per_half:
                raise ValueError("deinterleaved group_store physical arity mismatch")
            for group in range(groups):
                for chunk in range(chunks_per_group):
                    part_index = group * chunks_per_group + chunk
                    mask = getattr(pto, f"pset_b{bits}")(
                        pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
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


    for element, bits in elements + low_precision_elements:
        for count in (1, 2, 4, 8, 64, 128, 256):
            for groups in (1, 2, 4, 8):
                if count % (groups * (2048 // bits)) == 0:
                    register_contiguous_full_chunks(element, bits, count, groups)
                    register_contiguous_full_chunks(element, bits, count, groups, memref=True)
    for element, bits in elements:
        for count, groups in ((128, 1), (256, 1), (256, 2)):
            if count // groups >= 2 * (2048 // bits):
                register_deinterleaved2_full_chunks(element, bits, count, groups)
                register_deinterleaved2_full_chunks(element, bits, count, groups, memref=True)

    # Do not enroll all-layout scalar fallback graphs: they admit layouts and
    # row strides outside the baseline grouped-store contracts above.
