# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Channel loads and bounded D2/D4 stores."""
from itertools import product

from vmipat_framework import VReg
from vmipat_framework import Scalar as ScalarSpec
from vmipat_framework import N
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin

from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types, LayoutKind

from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from definitions.patterns.memory.memory_basic import add_element_offset
from vmipat_framework import AlignedAddress
from vmipat_framework import (ODSOps, IdentityMemRef, ReadEnvelope)


def _channel_shapes():
    for (element, bits), factor, count in product(
            STORAGE_BITS.items(), (2, 4), sorted(LEGAL_ELEMENT_COUNTS)):
        yield element, bits, count, factor


def _memory_forms(element):
    if element in (pto_types.hif8x2, pto_types.bf16x2):
        return (False,)
    return False, True


def _merge_partial_channels(pto, channels, carrier, count, lanes):
    if len(channels) == 1:
        contiguous = channels
    elif len(channels) == 2:
        contiguous = pto.vintlv(channels[0], channels[1],
                                 low=carrier, high=carrier, role="interleave")
    else:
        even0, even1 = pto.vintlv(channels[0], channels[2],
                                  low=carrier, high=carrier, role="interleave")
        odd0, odd1 = pto.vintlv(channels[1], channels[3],
                                low=carrier, high=carrier, role="interleave")
        first = pto.vintlv(even0, odd0, low=carrier, high=carrier,
                            role="interleave")
        contiguous = first
        if count > 2 * lanes:
            second = pto.vintlv(even1, odd1, low=carrier, high=carrier,
                                 role="interleave")
            contiguous += second
    return contiguous


def _split_contiguous(pto, physical_type, packets, element, bits, factor):
    """Separate loaded carriers; register padding never reads memory."""
    carrier = physical_type(element)
    packets = list(packets)
    if factor == 2:
        low, high = pto.vdintlv(packets[0], packets[-1],
                                low=carrier, high=carrier,
                                role="deinterleave")
        values = (low, high)
    else:
        if len(packets) == 2:
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            literal = 0.0 if element in (builtin.f16, builtin.bf16, builtin.f32) else 0
            scalar_type = element.with_signedness("signless") if element.kind == "integer" else element
            zero = arith.constant(value=NumericAttr(literal, scalar_type),
                                  result=scalar_type, role="scalar")
            if scalar_type != element:
                builtin_ops = ODSOps(pto.graph, pto.schemas, "builtin")
                zero = builtin_ops.unrealized_conversion_cast(
                    (zero,), outputs=(element,), role="scalar")
            mask = getattr(pto, f"pset_b{bits}")(
                pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                role="predicateSetup")
            padding = pto.vdup(zero, mask, result=carrier, role="semantic")
            packets.extend((padding, padding))
        even0, odd0 = pto.vdintlv(packets[0], packets[1],
                                  low=carrier, high=carrier,
                                  role="deinterleave")
        even1, odd1 = pto.vdintlv(packets[2], packets[3],
                                  low=carrier, high=carrier,
                                  role="deinterleave")
        c0, c2 = pto.vdintlv(even0, even1, low=carrier, high=carrier,
                             role="deinterleave")
        c1, c3 = pto.vdintlv(odd0, odd1, low=carrier, high=carrier,
                             role="deinterleave")
        values = (c0, c1, c2, c3)
    return tuple(values)


def _has_partial_conversion(element, bits, count, factor):
    # Mainline C-to-D2 duplicates one carrier. C-to-D4 only pads a pair
    # of carriers and requires an element with scalar-zero support.
    if factor == 2:
        return count >= 2
    return (count == 2 * (PHYSICAL_VREG_BITS // bits) and
            element in (builtin.f16, builtin.bf16, builtin.si16, builtin.ui16, builtin.i16,
                        builtin.f32, builtin.si32, builtin.ui32, builtin.i32))


def _register_partial_loads(pattern, vreg, scalar_spec, n, pto, physical_type):
    element_offset = scalar_spec[(builtin.index, builtin.i32, builtin.i64)]

    def register_case(element, bits, count, factor, memref):
        lanes = PHYSICAL_VREG_BITS // bits
        parts = (count + lanes - 1) // lanes
        carrier = physical_type(element)
        memory = (IdentityMemRef[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)] if memref else
                  scalar_spec[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)])
        vector = vreg[n, element, layout_types.deinterleaved(factor)]
        tag = str(element).removeprefix("!pto.") + ("_memref" if memref else "_ptr")

        @pattern("pto.vmi.load", N=(count,), name=f"memory_partial_d{factor}_{tag}",
                 where={('source', 'offset'): (AlignedAddress("source", "offset", bytes=32), ReadEnvelope(
                     parts * 256, count * bits // 8))})
        def load(source: memory, offset: element_offset) -> vector:
            packets = []
            for part in range(parts):
                address = offset[0]
                if part:
                    address = add_element_offset(pto, offset[0], part * lanes)
                packets.append(pto.vlds(source[0], address, result=carrier,
                                       role="memoryRead"))
            return _split_contiguous(pto, physical_type, packets, element, bits, factor)

    for element, bits, count, factor in _channel_shapes():
        if (count >= factor * (PHYSICAL_VREG_BITS // bits) or
                not _has_partial_conversion(element, bits, count, factor)):
            continue
        for memref in _memory_forms(element):
            register_case(element, bits, count, factor, memref)


def _register_full_d4_stores(pattern, vreg, scalar_spec, n, pto, physical_type):
    element_offset = scalar_spec[(builtin.index, builtin.i32, builtin.i64)]

    # Four full channels are merged in two levels; the final paired store
    # interleaves even and odd logical positions directly in memory.
    def register_full_d4_store(element, memref):
        carrier = physical_type(element)
        memory = (IdentityMemRef[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)] if memref else
                  scalar_spec[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)])
        vector = vreg[n, element, layout_types.deinterleaved(4)]
        tag = str(element).removeprefix("!pto.") + ("_memref" if memref else "_ptr")

        @pattern("pto.vmi.store", N=(256,), name=f"memory_full_d4_store_{tag}",
                 where=AlignedAddress("destination", "offset", bytes=32))
        def store(value: vector, destination: memory, offset: element_offset) -> ():
            c0, c1, c2, c3 = value
            even0, even1 = pto.vintlv(c0, c2, low=carrier, high=carrier,
                                      role="interleave")
            odd0, odd1 = pto.vintlv(c1, c3, low=carrier, high=carrier,
                                    role="interleave")
            first = pto.vintlv(even0, odd0, low=carrier, high=carrier,
                               role="interleave")
            second = pto.vintlv(even1, odd1, low=carrier, high=carrier,
                                role="interleave")
            for part, data in enumerate((*first, *second)):
                mask = pto.pset_b32(pattern='PAT_ALL',
                    result=pto.mask(granularity=MaskGranularity.B32),
                                     role="predicateSetup")
                address = add_element_offset(pto, offset[0], part * 64)
                pto.vsts(data, destination[0], address, mask, role="memoryWrite")
            return ()

    for element, bits in STORAGE_BITS.items():
        if bits == 32:
            register_full_d4_store(element, False)
            if element != pto.bf16x2:
                register_full_d4_store(element, True)


def _register_partial_stores(pattern, vreg, scalar_spec, n, pto, physical_type):
    element_offset = scalar_spec[(builtin.index, builtin.i32, builtin.i64)]

    def register_partial_store(element, bits, count, factor, memref, aligned):
        lanes = PHYSICAL_VREG_BITS // bits
        carrier = physical_type(element)
        memory = (IdentityMemRef[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)] if memref else
                  scalar_spec[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)])
        vector = vreg[n, element, layout_types.deinterleaved(factor)]
        tag = str(element).removeprefix("!pto.") + ("_memref" if memref else "_ptr")

        mode = "aligned" if aligned else "stream"
        condition = AlignedAddress("destination", "offset", bytes=32, negate=not aligned)

        @pattern("pto.vmi.store", N=(count,),
                 name=f"memory_partial_d{factor}_{mode}_store_{tag}",
                 where={('destination', 'offset'): condition})
        def store(value: vector, destination: memory, offset: element_offset) -> ():
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            contiguous = _merge_partial_channels(pto, value, carrier, count, lanes)
            # Mainline converts partial channels to dense carriers before
            # choosing aligned masked writes or an exact-length stream.
            if aligned:
                for part in range((count + lanes - 1) // lanes):
                    data = contiguous[part]
                    active = min(count - part * lanes, lanes)
                    if active == lanes:
                        mask = getattr(pto, f"pset_b{bits}")(
                            pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                            role="predicateSetup")
                    else:
                        remaining = arith.constant(
                            value=NumericAttr(active, builtin.i32),
                            result=builtin.i32, role="scalar")
                        mask, _ = getattr(pto, f"plt_b{bits}")(
                            remaining, mask=pto.mask(granularity=MaskGranularity(bits)),
                            scalar_out=builtin.i32, role="predicateSetup")
                    address = offset[0]
                    if part:
                        address = add_element_offset(pto, offset[0], part * lanes)
                    pto.vsts(data, destination[0], address, mask, role="memoryWrite")
                return ()
            base = pto.addptr(destination[0], offset[0], result=destination[0].type,
                              role="scalar")
            state = pto.init_align(result=pto.align, role="memorySetup")
            for part in range((count + lanes - 1) // lanes):
                data = contiguous[part]
                active = arith.constant(value=NumericAttr(min(count - part * lanes, lanes), builtin.i32),
                                      result=builtin.i32, role="scalar")
                state, base = pto.vstus(state, active, data, base,
                                        align_out=pto.align, base_out=base.type,
                                        role="memoryWrite")
            zero = arith.constant(value=NumericAttr(0, builtin.i32), result=builtin.i32, role="scalar")
            pto.vstas(state, base, zero, role="memoryWrite")
            return ()

    for element, bits, count, factor in _channel_shapes():
        lanes = PHYSICAL_VREG_BITS // bits
        if count >= factor * lanes:
            continue
        # Native D2 requires two nonempty channels. Native D4 can
        # compact four carriers to two, but has no four-to-one path.
        if count < 2 or (factor == 4 and count <= lanes):
            continue
        for aligned, memref in product((True, False), _memory_forms(element)):
            register_partial_store(element, bits, count, factor, memref, aligned)


def _register_channel_streams(pattern, vreg, scalar_spec, n, pto, physical_type):
    element_offset = scalar_spec[(builtin.index, builtin.i32, builtin.i64)]

    # Any-address channel load: read consecutive carriers with explicit
    # alignment state, then split the lane stream into two/four channels.
    def register_channel_stream(element, bits, count, factor, memref):
        lanes = PHYSICAL_VREG_BITS // bits
        carrier = physical_type(element)
        memory = (IdentityMemRef[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)] if memref else
                  scalar_spec[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)])
        vector = vreg[n, element, layout_types.deinterleaved(factor)]
        tag = str(element).removeprefix("!pto.") + ("_memref" if memref else "_ptr")
        parts = (count + lanes - 1) // lanes

        @pattern("pto.vmi.load", N=(count,), name=f"memory_channel_stream_d{factor}_{tag}",
                 where={('source', 'offset'): (AlignedAddress("source", "offset", bytes=32, negate=True), ReadEnvelope(
                     parts * 256, count * bits // 8, 32))})
        def load(source: memory, offset: element_offset) -> vector:
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            base = pto.addptr(source[0], offset[0], result=source[0].type, role="scalar")
            state = pto.vldas(base, result=pto.align, role="memorySetup")
            advance = arith.constant(value=NumericAttr(lanes, builtin.index),
                                   result=builtin.index, role="scalar")
            packets = []
            for _ in range(parts):
                data, state, base = pto.vldus(
                    base, state, advance, result=carrier, updated_align=pto.align,
                    updated_base=base.type, role="memoryRead")
                # The shared split preserves the loaded payload type, as
                # required by vdintlv's same-type operand/result contract.
                packets.append(data)
            if factor == 2 and parts == 4:
                even0, odd0 = pto.vdintlv(packets[0], packets[1],
                                          low=carrier, high=carrier,
                                          role="deinterleave")
                even1, odd1 = pto.vdintlv(packets[2], packets[3],
                                          low=carrier, high=carrier,
                                          role="deinterleave")
                return even0, even1, odd0, odd1
            return _split_contiguous(pto, physical_type, packets, element, bits, factor)

    for element, bits, count, factor in _channel_shapes():
        if (count < factor * (PHYSICAL_VREG_BITS // bits) and
                not _has_partial_conversion(element, bits, count, factor)):
            continue
        for memref in _memory_forms(element):
            register_channel_stream(element, bits, count, factor, memref)


def _register_full_stream_stores(pattern, vreg, scalar_spec, n, pto, physical_type):
    element_offset = scalar_spec[(builtin.index, builtin.i32, builtin.i64)]

    # Full channel stores use a stream when the paired aligned instruction
    # cannot accept the address. D2 part banks are paired by channel, not
    # by adjacent physical part number.
    def register_full_stream_store(element, bits, count, factor, memref):
        lanes = PHYSICAL_VREG_BITS // bits
        carrier = physical_type(element)
        memory = (IdentityMemRef[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)] if memref else
                  scalar_spec[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)])
        vector = vreg[n, element, layout_types.deinterleaved(factor)]
        tag = str(element).removeprefix("!pto.") + ("_memref" if memref else "_ptr")

        @pattern("pto.vmi.store", N=(count,), name=f"memory_full_stream_d{factor}_store_{tag}",
                 where=AlignedAddress("destination", "offset", bytes=32, negate=True))
        def store(value: vector, destination: memory, offset: element_offset) -> ():
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            channels = value
            contiguous = []
            if factor == 2:
                half = len(channels) // 2
                for low, high in zip(channels[:half], channels[half:]):
                    contiguous.extend(pto.vintlv(low, high, low=carrier, high=carrier,
                                                  role="interleave"))
            else:
                even0, even1 = pto.vintlv(channels[0], channels[2], low=carrier,
                                          high=carrier, role="interleave")
                odd0, odd1 = pto.vintlv(channels[1], channels[3], low=carrier,
                                        high=carrier, role="interleave")
                contiguous.extend(pto.vintlv(even0, odd0, low=carrier, high=carrier,
                                              role="interleave"))
                contiguous.extend(pto.vintlv(even1, odd1, low=carrier, high=carrier,
                                              role="interleave"))
            base = pto.addptr(destination[0], offset[0], result=destination[0].type, role="scalar")
            state = pto.init_align(result=pto.align, role="memorySetup")
            advance = arith.constant(value=NumericAttr(lanes, builtin.i32), result=builtin.i32, role="scalar")
            for part in contiguous:
                data = part
                state, base = pto.vstus(state, advance, data, base,
                                        align_out=pto.align, base_out=base.type, role="memoryWrite")
            zero = arith.constant(value=NumericAttr(0, builtin.i32), result=builtin.i32, role="scalar")
            pto.vstas(state, base, zero, role="memoryWrite")
            return ()

    for element, bits, count, factor in _channel_shapes():
        if count < factor * (PHYSICAL_VREG_BITS // bits):
            continue
        for memref in _memory_forms(element):
            register_full_stream_store(element, bits, count, factor, memref)


def register(pattern, pto):
    _register_partial_loads(pattern, VReg, ScalarSpec, N, pto, physical_vreg_type)
    _register_full_d4_stores(pattern, VReg, ScalarSpec, N, pto, physical_vreg_type)
    _register_partial_stores(pattern, VReg, ScalarSpec, N, pto, physical_vreg_type)
    _register_channel_streams(pattern, VReg, ScalarSpec, N, pto, physical_vreg_type)
    _register_full_stream_stores(pattern, VReg, ScalarSpec, N, pto, physical_vreg_type)
