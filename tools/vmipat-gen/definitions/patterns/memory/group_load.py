# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Group loads with one explicit physical graph per legacy address plan.

The retired C++ lowering split a group load into five plans: contiguous unit
stride, contiguous full chunks, and the three f32 block-stride plans (whole
block, deinterleaved=2, deinterleaved=4).  Those
plans are mutually exclusive by ``(element count, num_groups, result layout,
constant row stride)``.  This module keeps that partition explicit:

* F1 registers only partial-chunk groups (``group_size < lanes_per_part``) and
  requires the constant row stride to equal the group size. All addresses use
  vlds, matching the native unit-stride plan; the read envelope remains explicit.
* F2 registers every full-chunk group (``group_size >= lanes_per_part``).
  Each row uses vlds at explicit chunk offsets and an affine read envelope; negative,
  zero and dynamic strides retain their logical meaning under load-safety.
* F3 registers the whole-block contiguous f32 plan: one 32-byte fragment per
  group and a constant row stride greater than eight.  Its shapes are derived
  from the operation contract (``count == 8 * num_groups`` with ``num_groups``
  a multiple of eight), so the finite ``(64, 8)``, ``(128, 16)`` and
  ``(256, 32)`` rows stay explicit with one block load per eight group rows.
  F4 registers the two- and four-fragment block-deinterleaved plans with the
  proven constant block-stride ranges.  Both plans are pointer-only because the
  physical block load requires a ``!pto.ptr`` source. Aligned addresses use
  block loads; other addresses use explicit scalar reads and destination lane
  selection.
The operation contract allows every positive divisor of the logical lane
count, not only the 1/2/4/8 layout-label values.  Every registered family below
therefore iterates ``operation_group_counts(count)``; no recipe pins a single
non-layout group count.

F1 and F2 each have a pointer graph and an identity-memref graph.  The
block plans and their scalar alternatives require pointer sources, matching
the mainline block-load source contract.  Packed hif8x2/bf16x2 identity memrefs remain excluded because the
paired packed storage type has no identity-memref port.

Logical elements are storage units: packed f4x2, hif8x2 and bf16x2 count
pairs, not their individual values. Contiguous loads preserve the element type
and use the same storage-width address recurrence for every scalar family.

Result layouts follow the mainline group-load table: contiguous and the
conditional block-deinterleaved plans above. Arbitrary dense layouts,
group-slot results, and arbitrary-stride scalar short rows are not standalone
group-load candidates.
"""
from vmipat_framework import VReg as vreg
from vmipat_framework import Scalar as scalar_type
from vmipat_framework import N as n
from definitions.representations.type_expansion import physical_type

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin

from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from vmipat_framework import AlignedAddress
from vmipat_framework import ConstantRange, IdentityMemRef, ODSOps, ReadEnvelope
from definitions.representations.type_expansion import STORAGE_BITS, operation_group_counts
from definitions.patterns.memory.memory_basic import add_element_offset, add_scaled_element_offset
from definitions.patterns.reductions import _range_mask, source_windows


# 2048-bit physical carrier, hence 256/128/64 lanes for 8/16/32-bit elements.
_PHYSICAL_BITS = PHYSICAL_VREG_BITS

# The supported storage units share the same contiguous load recurrence.
_ELEMENTS = STORAGE_BITS.items()

# The vreg logical lane-count domain.  Keep the historical order so generated
# identifiers and cost tie-breaks stay reproducible.
_ELEMENT_COUNTS = (1, 2, 4, 8, 64, 128, 256)

# An i16 block stride is the physical limit of the vsldb control operand.  The
# legacy emitter truncates row_stride/8 to i16 without checking it, so the
# constant range stops at 65535 blocks instead of silently wrapping.
_MAX_BLOCK_STRIDE = 65535
_MAX_ROW_STRIDE = _MAX_BLOCK_STRIDE * 8


def _lanes_per_part(bits):
    return _PHYSICAL_BITS // bits


def _partial_group_size_supported(group_size, lanes):
    """Match the non-full rows of the retired dense group-load table.

    The group-load table admits groups of one quarter, one half, one, two and
    four 32-byte VCG blocks.  A full-part-multiple group (``group_size >=
    lanes``) belongs to the full-chunk plan instead, so F1 never claims it.
    """
    vcg_block_elems = lanes // 8
    return group_size in (vcg_block_elems // 4, vcg_block_elems // 2,
                          vcg_block_elems, 2 * vcg_block_elems,
                          4 * vcg_block_elems)


def register(pattern, pto):
    index = scalar_type[builtin.index]
    element_offset = scalar_type[(builtin.index, builtin.i32, builtin.i64)]

    def add_index(base, delta):
        """Spell one element-unit address displacement as explicit SSA."""
        return add_element_offset(pto, base, delta)

    def group_base(off, row_stride, group):
        """off + group * row_stride in the offset type."""
        if group == 0:
            return off
        return add_scaled_element_offset(pto, off, row_stride, group)

    def block_stride(row_stride):
        """Lower the guarded constant ``row_stride`` to the i16 block control.

        The caller's ConstantRange proves that ``row_stride`` is a positive
        multiple of eight that fits 65535 blocks, so the division is exact and
        the cast cannot wrap.  The graph still spells the arithmetic because a
        pattern cannot read a matched constant's value.
        """
        arith = ODSOps(pto.graph, pto.schemas, "arith")
        divisor = arith.constant(value=NumericAttr(8, builtin.index),
                               result=builtin.index, role="scalar")
        blocks = arith.divsi(row_stride, divisor,
                          result=builtin.index, role="scalar")
        return arith.index_cast(blocks, out=builtin.i16, role="scalar")

    # F1: partial-chunk contiguous unit stride (legacy
    # ``lowerContiguousUnitStride``).  The legacy plan emits one
    # vlds per physical part at ``off + part * lanes_per_part`` and requires a
    # constant row stride exactly equal to the derived group size.
    def register_unit(element, bits, count, groups, memref):
        lanes = _lanes_per_part(bits)
        group_size = count // groups
        part_count = (count + lanes - 1) // lanes
        source = (IdentityMemRef[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)] if memref else
                  scalar_type[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)])
        suffix = "_memref" if memref else ""
        element_name = str(element).removeprefix("!pto.")

        @pattern("pto.vmi.group_load", N=(count,),
                 attrs={"num_groups": groups},
                 where={"row_stride": group_size,
                        ('source', 'offset'): ReadEnvelope(
                            part_count * 256, count * bits // 8)},
                 name=f"gload_{element_name}_c{count}_g{groups}_unit{suffix}")
        def load(src: source, off: element_offset, row_stride: index) \
                -> vreg[n, element, layout_types.contiguous()]:
            src, off = src[0], off[0]
            parts = []
            for part in range(part_count):
                address = off if part == 0 else add_index(off, part * lanes)
                parts.append(pto.vlds(
                    src, address, result=physical_type(element),
                    role="memoryRead"))
            return tuple(parts)

    # F2: full-chunk contiguous layout (legacy ``lowerContiguousChunks``).
    # Every group spans a whole number of physical parts.
    # Chunk offsets restart per row. The affine descriptors check every row
    # under selected load-safety, including negative and zero strides.
    def register_full_chunks(element, bits, count, groups, memref):
        lanes = _lanes_per_part(bits)
        group_size = count // groups
        chunks_per_group = group_size // lanes
        source = (IdentityMemRef[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)] if memref else
                  scalar_type[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)])
        suffix = "_memref" if memref else ""
        element_name = str(element).removeprefix("!pto.")

        @pattern("pto.vmi.group_load", N=(count,),
                 attrs={"num_groups": groups},
                 where={('source', 'offset', 'row_stride'): tuple(
                     ReadEnvelope(group_size * bits // 8, group_size * bits // 8,
                                  stride_multiplier=group)
                     for group in range(groups))},
                 name=f"gload_{element_name}_c{count}_g{groups}_full{suffix}")
        def load(src: source, off: element_offset, row_stride: index) \
                -> vreg[n, element, layout_types.contiguous()]:
            src, off, row_stride = src[0], off[0], row_stride[0]
            parts = []
            for group in range(groups):
                address = group_base(off, row_stride, group)
                for chunk in range(chunks_per_group):
                    chunk_offset = address if chunk == 0 else add_index(address, chunk * lanes)
                    parts.append(pto.vlds(
                        src, chunk_offset, result=physical_type(element),
                        role="memoryRead"))
            return tuple(parts)

    # F3: whole-block contiguous f32 plan (legacy ``lowerBlockF32``
    # whole-block branch).  One group is exactly one 32-byte fragment (8 f32),
    # so the result is a dense sequence of eight-element rows.  A single
    # vsldb consumes eight consecutive rows: a larger finite result emits one
    # block load per eight-row chunk, advancing by ``8 * row_stride``.
    #
    # The executable contract is ``N = 8 * num_groups`` with num_groups a
    # multiple of eight.  Over the finite N domain the legal-divisor loop at
    # the bottom yields exactly (64, 8), (128, 16) and (256, 32), so all three
    # are registered here instead of being left to the scalar short-row
    # fallback.
    #
    # The block stride stays dynamic in the graph.  The ConstantRange proves
    # ``row_stride`` is a positive multiple of eight that fits the i16 block
    # control, so the index division and cast cannot truncate or wrap; the
    # range also keeps the plan disjoint from F1's unit-stride row at 8.  The
    # graph source and first row must be 32-byte aligned.  Every group row has
    # its own exact 32-byte read envelope, so a bare pointer is provable
    # without widening any row.
    def register_block_f32(count, groups):
        lanes = _lanes_per_part(32)
        fragment_elems = lanes // 8
        if groups % 8 or count != groups * fragment_elems:
            raise ValueError("whole-block f32 shape is not one fragment per group")
        chunks = count // lanes
        source = scalar_type[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)]

        @pattern("pto.vmi.group_load", N=(count,),
                 attrs={"num_groups": groups},
                 where={"row_stride": ConstantRange(
                     2 * fragment_elems, _MAX_ROW_STRIDE, multiple_of=8),
                        ('source', 'offset'): AlignedAddress("source", "offset", bytes=32),
                        ('source', 'offset', 'row_stride'): tuple(
                            ReadEnvelope(32, 32, stride_multiplier=group)
                            for group in range(groups))},
                 name=f"gload_f32_c{count}_g{groups}_block")
        def load(src: source, off: element_offset, row_stride: index) \
                -> vreg[n, builtin.f32, layout_types.contiguous()]:
            src, off, row_stride = src[0], off[0], row_stride[0]
            stride = block_stride(row_stride)
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=NumericAttr(0, builtin.i16),
                                result=builtin.i16, role="scalar")
            parts = []
            for chunk in range(chunks):
                address = off
                if chunk:
                    address = add_scaled_element_offset(pto, off, row_stride, chunk * 8)
                base = pto.addptr(src, address, result=src.type, role="scalar")
                mask = pto.pset_b32(pattern='PAT_ALL',
                    result=pto.mask(granularity=MaskGranularity.B32),
                                    role="predicateSetup")
                parts.append(pto.vsldb(base, stride, zero, mask,
                                       result=physical_type(builtin.f32),
                                       role="memoryRead"))
            return tuple(parts)

    # F4: two/four fragments per group split over block_deinterleaved parts
    # (legacy ``lowerBlockDeinterleaved``).
    # Each part starts at ``off + part * block_elems`` and shares the same
    # row-stride-derived block control.  The legacy plan accepts a positive
    # multiple of eight even when it is smaller than the group, so the range
    # starts at eight; zero and negative strides stay rejected. This direct
    # graph requires proven address alignment; the scalar variant follows.
    #
    # One vsldb call covers eight group rows (one carrier).  A shape with more
    # than eight groups therefore needs one call per eight-row chunk, advanced
    # by ``8 * row_stride`` rather than by the group size: the block control is
    # dynamic and the rows may overlap or be further apart.  The legal
    # (factor, count, num_groups) triples are the table rows ``gb(2) -> bd(2)``
    # and ``gb(4) -> bd(4)`` over the legal count domain: (2, 128, 8),
    # (2, 256, 16) and (4, 256, 8).  The middle triple was not enumerated by the
    # original factor-only loop even though the retired C++ table accepted it.
    def register_block_f32_deinterleaved(factor, count, groups):
        lanes = _lanes_per_part(32)
        block_elems = lanes // 8
        chunks_per_part = count // (factor * lanes)
        if count != factor * lanes * chunks_per_part:
            raise ValueError("block_deinterleaved shape is not full chunks")
        group_size = count // groups
        if group_size != factor * block_elems:
            raise ValueError("block_deinterleaved row does not match its block")
        source = scalar_type[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)]
        row_bytes = group_size * 4
        vector = vreg[n, builtin.f32, layout_types.block_deinterleaved(factor)]

        @pattern("pto.vmi.group_load", N=(count,),
                 attrs={"num_groups": groups},
                 where={"row_stride": ConstantRange(
                     8, _MAX_ROW_STRIDE, multiple_of=8),
                        ('source', 'offset'): AlignedAddress("source", "offset", bytes=32),
                        ('source', 'offset', 'row_stride'): tuple(
                            ReadEnvelope(row_bytes, row_bytes,
                                         stride_multiplier=group)
                            for group in range(groups))},
                 name=f"gload_f32_c{count}_g{groups}_bd{factor}")
        def load(src: source, off: element_offset, row_stride: index) -> vector:
            src, off, row_stride = src[0], off[0], row_stride[0]
            stride = block_stride(row_stride)
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=NumericAttr(0, builtin.i16),
                                result=builtin.i16, role="scalar")
            parts = []
            for part in range(factor):
                part_base = (off if part == 0 else
                             add_index(off, part * block_elems))
                for chunk in range(chunks_per_part):
                    address = part_base
                    if chunk:
                        address = add_scaled_element_offset(pto, part_base, row_stride, chunk * 8)
                    base = pto.addptr(src, address, result=src.type,
                                      role="scalar")
                    mask = pto.pset_b32(pattern='PAT_ALL',
                        result=pto.mask(granularity=MaskGranularity.B32),
                                        role="predicateSetup")
                    parts.append(pto.vsldb(
                        base, stride, zero, mask,
                        result=physical_type(builtin.f32), role="memoryRead"))
            return tuple(parts)

    # Unaligned block rows read only the semantic elements. Scalar BRC and
    # visible lane selection avoid a block read outside the logical source.
    def register_scalar_block(count, groups, factor):
        layout = layout_types.contiguous() if factor == 1 else layout_types.block_deinterleaved(factor)
        source = scalar_type[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)]
        vector = vreg[n, builtin.f32, layout]
        windows = source_windows(count, 32, layout)
        minimum_stride = 16 if factor == 1 else 8
        group_size = count // groups

        @pattern("pto.vmi.group_load", N=(count,), attrs={"num_groups": groups},
                 where={"row_stride": ConstantRange(
                     minimum_stride, _MAX_ROW_STRIDE, multiple_of=8),
                        ('source', 'offset'): AlignedAddress("source", "offset", bytes=32, negate=True),
                        ('source', 'offset', 'row_stride'): tuple(
                            ReadEnvelope(group_size * 4, group_size * 4,
                                         stride_multiplier=group)
                            for group in range(groups))},
                 name=f"gload_f32_c{count}_g{groups}_scalar_block{factor}")
        def load(src: source, off: element_offset, row_stride: index) -> vector:
            outputs = []
            for window in windows:
                packet = None
                for logical, lane in window:
                    group, within = divmod(logical, group_size)
                    base = group_base(off[0], row_stride[0], group)
                    address = add_index(base, within)
                    value = pto.vlds(src[0], address, dist="BRC_B32",
                                      result=physical_type(builtin.f32), role="memoryRead")
                    if packet is None:
                        packet = value
                    else:
                        active = _range_mask(pto, 32, lane, lane + 1)
                        packet = pto.vsel(value, packet, active,
                                           result=physical_type(builtin.f32), role="merge")
                outputs.append(packet)
            return tuple(outputs)

    for count, groups in ((64, 8),):
        register_scalar_block(count, groups, 1)
    for count, groups in ((128, 8), (256, 16)):
        register_scalar_block(count, groups, 2)
    for count, groups in ((256, 8),):
        register_scalar_block(count, groups, 4)

    def register_element_group(element, bits, count, groups, lanes):
        group_size = count // groups
        if group_size >= lanes:
            if group_size % lanes == 0:
                register_full_chunks(element, bits, count, groups, memref=False)
                if element not in (pto.hif8x2, pto.bf16x2):
                    register_full_chunks(element, bits, count, groups, memref=True)
            return
        if not _partial_group_size_supported(group_size, lanes):
            return
        register_unit(element, bits, count, groups, memref=False)
        if element not in (pto.hif8x2, pto.bf16x2):
            register_unit(element, bits, count, groups, memref=True)

    for element, bits in _ELEMENTS:
        lanes = _lanes_per_part(bits)
        for count in _ELEMENT_COUNTS:
            for groups in operation_group_counts(count):
                register_element_group(element, bits, count, groups, lanes)

    block_elems = _lanes_per_part(32) // 8
    for count in _ELEMENT_COUNTS:
        for groups in operation_group_counts(count):
            # Whole-block f32: one 32-byte fragment per group and the retired
            # emitter's num_groups multiple-of-eight gate.
            if groups % 8 == 0 and count == groups * block_elems:
                register_block_f32(count, groups)

    # Two/four-fragment groups need a full number of physical parts per
    # fragment, so a shape's count must fit the factor's carrier count.
    for factor in (2, 4):
        group_size = factor * block_elems
        for count in _ELEMENT_COUNTS:
            if count % group_size or count % (factor * _lanes_per_part(32)):
                continue
            register_block_f32_deinterleaved(factor, count,
                                             count // group_size)
