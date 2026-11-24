# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Memory graphs with explicit address recurrences and read/write costs.

Adjacent templates cover pointer-only block-strided accesses, scalar BRC,
aligned bounded/full reads, aligned predicate writes, unaligned store streams,
and paired interleaved streams. Dense/X2 forms and the block-stride
store also use shared identity-memref materialization. The memref twin reuses
the pointer graph body unchanged and only changes the matcher port annotation.
Unsafe/unproven reads, residual layout conversions and lane-stride distribution
contracts remain explicit migration gaps.

Element-granular gather/scatter branches prove the element alignment of the
root pointer+offset (aligned2 for b16, aligned4 for b32) instead of assuming
it.  Every index and offset in those graphs is an element count; byte-address
views only preserve the physical width and do not relax the proof.  b8 is
byte-addressed and needs no element-alignment conjunct.

The block-stride operand is the raw unsigned 16-bit field of the physical
vsldb/vsstb control word. Hardware block offsets interpret that field unsigned.
The compiler's cross-part base advance follows mainline signed i16 arithmetic;
read envelopes describe those two displacement terms separately.

Physical ``vsldb`` is block-predicated: any active predicate in a 32B block
loads the entire block, including its inactive lanes.  The VMI mask
is per-lane, so the fast block-stride graph is equivalent only when every
logical lane is active.  It therefore declares ``AllActiveMask``. Contiguous
stride_load has no exact-gather alternative: mainline lowers this family with
vsldb, and migration must not add competing algorithms. Unsupported safety
conditions remain rejected. Stride roots expose only contiguous data/mask
ports, as in the mainline relation builder; other layouts use separate
ensure_layout/ensure_mask_layout edges.
"""

from arity_contract import physical_parts_vreg
from patterns.reductions import _range_mask
from patterns.ensure_layout import pack_dense_parts
from type_expansion import (LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS,
                            STORAGE_BITS, physical_type)
from vmipat_framework import (AllActiveMask, AttrLiteral, ExactMaskedRead,
                              IdentityMemRef, LAYOUT_REARRANGEMENT_ROLE, LoadPolicy, MERGE_ROLE,
                              ODSOps, ReadEnvelope, StaticReadExtent, current_rule_count)


# Group-layout completion helpers.  ``num_groups`` describes one logical lane
# per group; a layout without ``slots`` is the historical compact alias, while
# ``slots = 1`` gives one physical part per logical group and ``slots = 8``
# packs up to eight groups into lane ``(i % slots) * lane_stride``.  These are
# the layouts accepted by ``VMIVRegType::verify`` (num_groups == count) and
# mapped by the shared arity contract, so the physical graphs below implement
# exactly the same coordinate contract as ``ensure_layout``/group_slot_load.
GROUP_LAYOUT_COUNTS = (1, 2, 4, 8)
GROUP_LAYOUT_SLOTS = (0, 1, 8)
GROUP_LAYOUT_STRIDES = (1, 2, 4)


def group_layout_text(count, slots, stride):
    text = f"num_groups = {count}"
    if slots:
        text += f", slots = {slots}"
    if stride != 1:
        text += f", lane_stride = {stride}"
    return text


def group_layout_slug(slots, stride):
    return f"s{slots}ls{stride}"


def group_placements(count, slots, stride):
    """Logical lane -> (physical part, physical lane) for a group layout."""
    if slots == 0:
        return tuple((0, i) for i in range(count))
    if slots == 1:
        return tuple((i, 0) for i in range(count))
    return tuple((0, i * stride) for i in range(count))


def index_element_type(bits):
    return {8: "i8", 16: "i16", 32: "i32"}[bits]


def index_vector_type(bits):
    return f"!pto.vreg<{2048 // bits}x{index_element_type(bits)}>"


def group_unsigned_view(pto, value, bits):
    """Same-width integer view for predicate/permutation-only physical ops."""
    target = physical_type(f"ui{bits}")
    if value.type == target:
        return value
    return pto.vbitcast(value, result=target, role="view")


def group_element_view(pto, value, element):
    target = physical_type(element)
    if value.type == target:
        return value
    return pto.vbitcast(value, result=target, role="view")


def group_constant(pto, text, type_name):
    return pto.constant(value=AttrLiteral(text), result=type_name,
                        role="scalar")


def group_all_mask(pto, bits):
    return getattr(pto, f"pset_b{bits}")(pattern="PAT_ALL",
                                         result=f"!pto.mask<b{bits}>",
                                         role="predicateSetup")


def group_prefix(pto, bits, live):
    mask_type = f"!pto.mask<b{bits}>"
    lanes = 2048 // bits
    if live >= lanes:
        return getattr(pto, f"pset_b{bits}")(pattern="PAT_ALL",
                                             result=mask_type,
                                             role="predicateSetup")
    if live in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256):
        token = "PAT_ALLF" if live == 0 else f"PAT_VL{live}"
        return getattr(pto, f"pset_b{bits}")(pattern=token, result=mask_type,
                                             role="predicateSetup")
    return getattr(pto, f"plt_b{bits}")(
        group_constant(pto, f"{live} : i32", "i32"), mask=mask_type,
        scalar_out="i32", role="predicateSetup")[0]


def group_iota(pto, bits, role="semantic"):
    """Emit the unsigned lane ramp with an explicit physical cost role.

    The same ramp serves semantic memory index construction (the default) and
    layout coordinate generation, where callers pass ``layoutRearrangement``.
    """
    zero = group_constant(pto, f"0 : {index_element_type(bits)}",
                          index_element_type(bits))
    return pto.vci(zero, result=index_vector_type(bits), role=role)


def group_index_shift(pto, value, bits, amount, left=False, role="semantic"):
    """Shift an index vector through its unsigned view for i8/i16 carriers.

    ``role`` stays ``semantic`` when the shifted index addresses memory and is
    ``layoutRearrangement`` when it only builds a layout coordinate.
    """
    if amount == 0:
        return value
    mask = group_all_mask(pto, bits)
    shift = group_constant(pto, f"{amount} : i16", "i16")
    unsigned = f"!pto.vreg<{2048 // bits}xui{bits}>"
    if value.type == unsigned:
        return (pto.vshls(value, shift, mask, result=unsigned, role=role)
                if left else
                pto.vshrs(value, shift, mask, result=unsigned, role=role))
    viewed = pto.vbitcast(value, result=unsigned, role="view")
    shifted = (pto.vshls(viewed, shift, mask, result=unsigned, role=role)
               if left else
               pto.vshrs(viewed, shift, mask, result=unsigned, role=role))
    return pto.vbitcast(shifted, result=value.type, role="view")


def group_index_bounded(pto, value, bits, live, role="semantic"):
    if live >= 2048 // bits:
        return value
    zero = pto.vdup(group_constant(pto, f"0 : {index_element_type(bits)}",
                                   index_element_type(bits)),
                    group_all_mask(pto, bits),
                    result=index_vector_type(bits), role=role)
    return pto.vsel(value, zero, group_prefix(pto, bits, live),
                    result=index_vector_type(bits), role=role)


def group_compact_index(pto, bits, stride, live, role="semantic"):
    """Index vector i -> i * stride, bounded to the live logical lanes.

    ``role`` stays ``semantic`` for a memory-address recurrence and is passed
    as ``layoutRearrangement`` when the ramp is only a layout selector.
    """
    index = group_iota(pto, bits, role=role)
    if stride != 1:
        index = group_index_shift(pto, index, bits, stride.bit_length() - 1,
                                  left=True, role=role)
    return group_index_bounded(pto, index, bits, live, role=role)


def group_broadcast_lane(pto, value, bits, lane):
    """Route a stored payload lane; the index exists only for this rearrangement."""
    index = pto.vdup(group_constant(pto, f"{lane} : {index_element_type(bits)}",
                                    index_element_type(bits)),
                     group_all_mask(pto, bits),
                     result=index_vector_type(bits), role="layoutRearrangement")
    return pto.vselr(value, index, result=value.type, role="layoutRearrangement")


def group_element_mask(pto, bits, mask_part, live=None):
    """Turn a coarse physical carrier mask into element-granularity b<bits>."""
    all_mask = group_all_mask(pto, bits)
    unsigned = f"!pto.vreg<{2048 // bits}xui{bits}>"
    one = pto.vdup(group_constant(pto, f"1 : i{bits}", f"i{bits}"),
                   all_mask, result=unsigned, role="semantic")
    zero = pto.vdup(group_constant(pto, f"0 : i{bits}", f"i{bits}"),
                    all_mask, result=unsigned, role="semantic")
    values = pto.vsel(one, zero, mask_part, result=unsigned, role="semantic")
    element_mask = pto.vcmps(values,
                             group_constant(pto, f"0 : i{bits}", f"i{bits}"),
                             all_mask, cmp_mode="ne",
                             result=f"!pto.mask<b{bits}>", role="semantic")
    if live is not None:
        element_mask = pto.pand(element_mask, group_prefix(pto, bits, live),
                                all_mask, result=f"!pto.mask<b{bits}>",
                                role="predicateSetup")
    return element_mask


def group_sparse_element_mask(pto, bits, stride, mask_part, live,
                              role=LAYOUT_REARRANGEMENT_ROLE):
    """Realign a slots-absent group predicate onto the compact data lanes.

    A ``num_groups`` layout without ``slots`` keeps the value compact (logical
    lane ``i`` at data lane ``i``), but the predicate carrier still spells the
    layout lane stride: its logical bit ``i`` sits at carrier lane
    ``i * residual_stride``.  ``vsel`` indexes a wider carrier by the carrier
    ratio, so the carrier cannot be applied to compact data directly.  This
    reads each logical bit out of its carrier lane, contracts it to lane ``i``
    and expands it back to one predicate bit per compact element.  The data
    placement and the predicate placement therefore agree exactly: a masked
    store writes only the active logical lanes and a masked load selects only
    logical lanes instead of relying on a carrier lane that names a different
    element.

    Every value-producing step here is layout coordinate work, not a memory
    address recurrence, so the default role is ``layoutRearrangement``.  The
    final ``vcmps`` only materializes the predicate and keeps
    ``predicateSetup``.
    """
    carrier_bits = int(mask_part.type.removeprefix("!pto.mask<b").removesuffix(">"))
    carrier_lanes = 2048 // carrier_bits
    carrier_unsigned = f"!pto.vreg<{carrier_lanes}xui{carrier_bits}>"
    all_carrier = group_all_mask(pto, carrier_bits)
    one = pto.vdup(group_constant(pto, f"1 : i{carrier_bits}",
                                  f"i{carrier_bits}"),
                   all_carrier, result=carrier_unsigned, role=role)
    zero = pto.vdup(group_constant(pto, f"0 : i{carrier_bits}",
                                   f"i{carrier_bits}"),
                    all_carrier, result=carrier_unsigned, role=role)
    values = pto.vsel(one, zero, mask_part, result=carrier_unsigned, role=role)
    element_unsigned = f"!pto.vreg<{2048 // bits}xui{bits}>"
    packed = values
    if carrier_bits != bits:
        # Each carrier lane expands to carrier_bits / bits element lanes, with
        # the 0/1 payload in the low element.  A stride-spaced vselr then
        # selects logical bit i at element lane i * stride.
        packed = pto.vbitcast(values, result=element_unsigned, role="view")
    selected = pto.vselr(
        packed, group_compact_index(pto, bits, stride, live, role=role),
        result=element_unsigned, role=role)
    all_mask = group_all_mask(pto, bits)
    element_mask = pto.vcmps(
        selected, group_constant(pto, f"0 : i{bits}", f"i{bits}"),
        all_mask, cmp_mode="ne",
        result=f"!pto.mask<b{bits}>", role="predicateSetup")
    return pto.pand(element_mask, group_prefix(pto, bits, live), all_mask,
                    result=f"!pto.mask<b{bits}>", role="predicateSetup")


def group_lane_stride_capacity(bits, stride):
    """Logical elements per physical part in a ``contiguous`` lane-stride layout."""
    return 2048 // (bits * stride)


def group_lane_stride_blocks(bits, stride):
    """32-byte memory blocks covered by one physical lane-stride part."""
    return group_lane_stride_capacity(bits, stride) // (256 // bits)


def group_mask_carrier_bits(mask_part):
    return int(mask_part.type.removeprefix("!pto.mask<b").removesuffix(">"))


def group_lane_stride_sparse_mask(pto, bits, stride, mask_part, live):
    """Element-granularity predicate at the layout's sparse logical positions.

    The shared ``mask_carrier`` contract keeps a logical bit ``i`` at carrier
    lane ``i * residual``.  Reinterpreting the carrier's 0/1 lanes at element
    width expands every carrier lane into ``carrier_bits / bits`` element
    lanes with the payload in the lowest one, so logical bit ``i`` lands at
    element lane ``i * residual * (carrier_bits / bits) = i * stride``.  Holes
    stay zero because the value view zero-fills the unused element lanes.  The
    prefix bounds the result to the live logical lanes, so caller padding bits
    can never turn into a logical element.
    """
    carrier_bits = group_mask_carrier_bits(mask_part)
    carrier_lanes = 2048 // carrier_bits
    carrier_type = f"!pto.vreg<{carrier_lanes}xi{carrier_bits}>"
    all_carrier = group_all_mask(pto, carrier_bits)
    one = pto.vdup(group_constant(pto, f"1 : i{carrier_bits}",
                                  f"i{carrier_bits}"),
                   all_carrier, result=carrier_type, role="predicateSetup")
    zero = pto.vdup(group_constant(pto, f"0 : i{carrier_bits}",
                                   f"i{carrier_bits}"),
                    all_carrier, result=carrier_type, role="predicateSetup")
    values = pto.vsel(one, zero, mask_part, result=carrier_type,
                      role="predicateSetup")
    packed = pto.vbitcast(values, result=index_vector_type(bits), role="view")
    all_bits = group_all_mask(pto, bits)
    sparse = pto.vcmps(
        packed, group_constant(pto, f"0 : i{bits}", f"i{bits}"),
        all_bits, cmp_mode="ne",
        result=f"!pto.mask<b{bits}>", role="predicateSetup")
    return pto.pand(sparse, group_prefix(pto, bits, live * stride), all_bits,
                    result=f"!pto.mask<b{bits}>", role="predicateSetup")


def group_lane_stride_request_mask(pto, bits, stride, mask_part, live):
    """One dense ``b16`` gather request lane per logical element.

    ``ppack`` reinterprets a wider carrier at ``b16`` while preserving carrier
    lane positions, and one ``pdintlv`` removes a residual even-lane stride.
    The result is exactly ``count`` request lanes in logical order, which is
    what a 16-bit-offset ``vgather2`` consumes.  A leading ``plt`` bounds the
    final partial part so physical padding never becomes a request.
    """
    carrier_bits = group_mask_carrier_bits(mask_part)
    if carrier_bits == 16:
        request = mask_part
    elif carrier_bits == 32:
        request = pto.ppack(mask_part, part="LOWER", result="!pto.mask<b16>",
                            role="pack")
    else:
        raise ValueError(f"unsupported lane-stride mask carrier b{carrier_bits}")
    residual = bits * stride // carrier_bits
    all16 = group_all_mask(pto, 16)
    if residual == 2:
        none16 = getattr(pto, "pset_b16")(
            pattern="PAT_ALLF", result="!pto.mask<b16>",
            role="predicateSetup")
        request, _ = pto.pdintlv_b16(
            request, none16, low="!pto.mask<b16>", high="!pto.mask<b16>",
            role="deinterleave")
    elif residual != 1:
        raise ValueError(f"unsupported lane-stride mask residual {residual}")
    return pto.pand(request, group_prefix(pto, 16, live), all16,
                    result="!pto.mask<b16>", role="predicateSetup")


def group_lane_stride_dense_data(pto, bits, stride, value_part):
    """Contract a lane-stride value part to logical order ``lane == logical``.

    ``vdintlv`` with an all-zero partner keeps the even lanes; repeating it
    ``log2(stride)`` times maps logical lane ``i * stride`` back to lane ``i``.
    The graph stays in a same-width integer carrier so low-precision element
    names never reach the rearrangement op.
    """
    carrier_type = index_vector_type(bits)
    carrier = value_part
    if carrier.type != carrier_type:
        carrier = pto.vbitcast(carrier, result=carrier_type, role="view")
    all_bits = group_all_mask(pto, bits)
    zero = pto.vdup(group_constant(pto, f"0 : i{bits}", f"i{bits}"),
                    all_bits, result=carrier_type, role="deinterleave")
    for _ in range(stride.bit_length() - 1):
        carrier, _ = pto.vdintlv(
            carrier, zero, low=carrier_type, high=carrier_type,
            role="deinterleave")
    return carrier


def group_lane_stride_dense_mask(pto, bits, stride, mask_part, live):
    """Contract the sparse logical predicate to one bit per logical lane."""
    mask_type = f"!pto.mask<b{bits}>"
    dense = group_lane_stride_sparse_mask(pto, bits, stride, mask_part, live)
    none = getattr(pto, f"pset_b{bits}")(
        pattern="PAT_ALLF", result=mask_type, role="predicateSetup")
    for _ in range(stride.bit_length() - 1):
        dense, _ = getattr(pto, f"pdintlv_b{bits}")(
            dense, none, low=mask_type, high=mask_type,
            role="deinterleave")
    return dense


def group_lane_stride_block_index(pto, bits, block_start):
    """Block-local lane selector: ``j -> block_start + j`` below the block."""
    index_type = index_vector_type(bits)
    start = group_constant(pto, f"{block_start} : i{bits}", f"i{bits}")
    raw = pto.vci(start, result=index_type, role="layoutRearrangement")
    zero = pto.vdup(group_constant(pto, f"0 : i{bits}", f"i{bits}"),
                    group_all_mask(pto, bits), result=index_type,
                    role="layoutRearrangement")
    return pto.vsel(raw, zero, group_prefix(pto, bits, 256 // bits),
                    result=index_type, role="layoutRearrangement")


def _lane_stride_store_blocks(pto, bits, stride, capacity, block_elems,
                              blocks_per_part, value, mask, offset,
                              stride_index, count, all_bits, one, zero,
                              mask_type, emit_block, selected_role="layoutRearrangement"):
    """Walk the lane-stride store blocks and hand each one to ``emit_block``.

    ``emit_block(address, packet, active)`` receives the scalar element
    address of the 32-byte block, a dense logical-order carrier and the
    element-granularity root predicate contracted to the same order and
    bounded to the block's live lanes.  The callback is invoked inside the
    block loop so the physical node order of the existing aligned block-store
    graph is not changed by sharing this walk.
    """
    for part, block_data in enumerate(value):
        live = min(capacity, count - part * capacity)
        dense = group_lane_stride_dense_data(pto, bits, stride, block_data)
        dense_mask = group_lane_stride_dense_mask(
            pto, bits, stride, mask[part], live)
        dense_bits = pto.vsel(one, zero, dense_mask,
                              result=index_vector_type(bits),
                              role="predicateSetup")
        for block in range((live + block_elems - 1) // block_elems):
            block_index = part * blocks_per_part + block
            advance = pto.muli(
                stride_index,
                group_constant(pto, f"{block_index * block_elems} : index",
                               "index"),
                result="index", role="scalar")
            address = pto.addi(offset, advance, result="index", role="scalar")
            selector = group_lane_stride_block_index(
                pto, bits, block * block_elems)
            packet = pto.vselr(dense, selector,
                               result=index_vector_type(bits),
                               role="layoutRearrangement")
            selected = pto.vselr(dense_bits, selector,
                                 result=index_vector_type(bits),
                                 role=selected_role)
            active = pto.vcmps(
                selected, group_constant(pto, f"0 : i{bits}", f"i{bits}"),
                all_bits, cmp_mode="ne", result=mask_type,
                role="predicateSetup")
            block_live = min(block_elems, live - block * block_elems)
            active = pto.pand(
                active, group_prefix(pto, bits, block_live),
                all_bits, result=mask_type, role="predicateSetup")
            emit_block(address, packet, active)


def add_element_offset(pto, offset, delta):
    """Keep emitted address arithmetic in PTO, matching native lowering."""
    if delta == 0:
        return offset
    constant = pto.constant(value=AttrLiteral(f"{delta} : {offset.type}"),
                            result=offset.type, role="scalar")
    return pto.addi(offset, constant, result=offset.type, role="scalar")


def cast_element_offset(pto, value, offset_type):
    """Match native signed stride conversion without widening the offset."""
    if value.type == offset_type:
        return value
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    if "index" in (value.type, offset_type):
        return arith.index_cast(value, out=offset_type, role="scalar")
    if int(value.type[1:]) < int(offset_type[1:]):
        return arith.extsi(value, out=offset_type, role="scalar")
    return arith.trunci(value, out=offset_type, role="scalar")


def add_scaled_element_offset(pto, offset, stride, factor):
    """Evaluate offset + factor * stride in the native offset width."""
    if factor == 0:
        return offset
    converted = cast_element_offset(pto, stride, offset.type)
    constant = pto.constant(value=AttrLiteral(f"{factor} : {offset.type}"),
                            result=offset.type, role="scalar")
    advance = pto.muli(converted, constant, result=offset.type, role="scalar")
    return pto.addi(offset, advance, result=offset.type, role="scalar")


def register(pattern, VReg, Mask, Scalar, N, pto, physical_type):
    element_offset = Scalar[("index", "i32", "i64")]
    i16 = Scalar["i16"]

    def register_element(element, bits):
        tag = element.removeprefix("!pto.")
        pointer = Scalar[f"!pto.ptr<{element}, ub>"]
        vector = VReg[N, element, "contiguous"]
        predicate = Mask[N, f"b{bits}", "contiguous"]
        carrier_lanes = 2048 // bits
        mask_type = f"!pto.mask<b{bits}>"

        block_elems = 256 // bits
        block_bytes = block_elems * bits // 8

        def stride_load_read_envelopes(count):
            """Cover every block the supplied physical mask can enable.

            Native lowering forwards padding bits too. Each carrier therefore
            needs eight 32B envelopes, even when its logical payload is short.
            Cross-carrier advancement is signed; the hardware block term uses
            the unsigned i16 control field.
            """
            envelopes = []
            parts = (count + carrier_lanes - 1) // carrier_lanes
            for part in range(parts):
                for block in range(carrier_lanes // block_elems):
                    envelopes.append(ReadEnvelope(
                        block_bytes, block_bytes,
                        stride_multiplier=part * carrier_lanes,
                        unsigned_stride_multiplier=block * block_elems))
            return tuple(envelopes)

        def register_stride_load(count):
            # Native stride-load support requires a typed pointer source.
            source_type = pointer

            @pattern("pto.vmi.stride_load", N=(count,),
                     name=f"memory_stride_load_{tag}",
                     where={"source,offset,block_stride":
                                stride_load_read_envelopes(count)})
            def stride_load(source: source_type, offset: element_offset,
                            block_stride: i16, mask: predicate) -> vector:
                source, offset, block_stride = source[0], offset[0], block_stride[0]
                arith = ODSOps(pto.graph, pto.schemas, "arith")
                repeat = arith.constant(value=AttrLiteral("0 : i16"),
                                      result="i16", role="scalar")
                parts = []
                for part, active in enumerate(mask):
                    address = add_scaled_element_offset(
                        pto, offset, block_stride, part * carrier_lanes)
                    base = pto.addptr(source, address, result=source.type,
                                      role="scalar")
                    parts.append(pto.vsldb(base, block_stride, repeat, active,
                                           result=physical_type(element),
                                           role="memoryRead"))
                return tuple(parts)

        # Mainline emits vsstb at the original offset without a 32B address
        # predicate. Its mask enables individual elements within each block.
        def register_stride_store(count):
            # Native stride-store lowering accepts only typed pointers.
            destination_type = pointer

            @pattern("pto.vmi.stride_store", N=(count,),
                     name=f"memory_stride_store_{tag}")
            def stride_store(value: vector, destination: destination_type,
                             offset: element_offset, block_stride: i16,
                             mask: predicate) -> ():
                destination, offset = destination[0], offset[0]
                block_stride = block_stride[0]
                arith = ODSOps(pto.graph, pto.schemas, "arith")
                repeat = arith.constant(value=AttrLiteral("0 : i16"),
                                      result="i16", role="scalar")
                for part, (data, active) in enumerate(zip(value, mask)):
                    address = add_scaled_element_offset(
                        pto, offset, block_stride, part * carrier_lanes)
                    base = pto.addptr(destination, address,
                                      result=destination.type, role="scalar")
                    pto.vsstb(data, base, block_stride, repeat, active,
                              role="memoryWrite")
                return ()

        for count in sorted(LEGAL_ELEMENT_COUNTS):
            register_stride_load(count)
            register_stride_store(count)

    for element, bits in STORAGE_BITS.items():
        register_element(element, bits)

    # Mainline stride_load/stride_store relations require ordinary contiguous
    # ports. Layout conversions are separate edges, not gather/scatter recipes
    # embedded in additional lane-stride memory candidates.

    # Address variants are adjacent: scalar BRC, bounded aligned blocks,
    # full aligned carriers, and a stateful stream for arbitrary destinations.
    # A memory-reference annotation uses the shared pointer materializer.
    def register_dense(element, bits, count, memref):
        tag = element.removeprefix("!pto.") + ("_memref" if memref else "_ptr")
        lanes = 2048 // bits
        part_count = (count + lanes - 1) // lanes
        memory = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                  Scalar[f"!pto.ptr<{element}, ub>"])
        vector = VReg[N, element, "contiguous"]
        predicate = Mask[N, f"b{bits}", "contiguous"]
        carrier = physical_type(element)
        mask_type = f"!pto.mask<b{bits}>"

        def chunk_offset(offset, part):
            if part == 0:
                return offset
            return add_element_offset(pto, offset, part * lanes)

        def prefix(active):
            token = "PAT_ALL" if active == lanes else f"PAT_VL{active}"
            return getattr(pto, f"pset_b{bits}")(
                pattern=token, result=mask_type, role="predicateSetup")

        def store_prefix(active):
            # Native contiguous stores use plt for every partial carrier.
            if active == lanes:
                return prefix(active)
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            remaining = arith.constant(value=AttrLiteral(f"{active} : i32"),
                                       result="i32", role="scalar")
            return getattr(pto, f"plt_b{bits}")(
                remaining, mask=mask_type, scalar_out="i32",
                role="predicateSetup")[0]

        # Mainline only applies scalar/bounded fast paths to pointer operands.
        # Identity memrefs use full-carrier reads even for short logical values.
        if count == 1 and not memref:
            @pattern("pto.vmi.load", N=(count,),
                     name=f"memory_scalar_load_{tag}",
                     where={"source,offset": ReadEnvelope(bits // 8, bits // 8)})
            def scalar_load(source: memory, offset: element_offset) -> vector:
                return (pto.vlds(source[0], offset[0], dist=f"BRC_B{bits}",
                                  result=carrier, role="memoryRead"),)

        # Mainline lowerBoundedBlock permits a full carrier read for aligned
        # multi-block 16/32-bit payloads outside Error mode. Single-block and
        # byte payloads retain the exact-footprint block recipe.
        dense_overread = bits >= 16 and 256 < count * bits < 2048
        if 1 < count < lanes and not memref:
            bounded_conditions = ("aligned32", ReadEnvelope(
                ((count * bits + 255) // 256) * 32, count * bits // 8))
            # Match mainline lowerBoundedBlock: aligned multi-block 16/32-bit
            # reads use the dense carrier outside Error mode. Keeping both
            # recipes would add a same-cost candidate absent from mainline.
            if dense_overread:
                bounded_conditions += (LoadPolicy("error"),)
            @pattern("pto.vmi.load", N=(count,),
                     name=f"memory_bounded_load_{tag}",
                     where={"source,offset": bounded_conditions})
            def bounded_load(source: memory, offset: element_offset) -> vector:
                blocks = (count * bits + 255) // 256
                active = prefix(1 if blocks == 1 else count)
                base = pto.addptr(source[0], offset[0], result=source[0].type,
                                  role="scalar")
                arith = ODSOps(pto.graph, pto.schemas, "arith")
                zero = arith.constant(value=AttrLiteral("0 : i16"),
                                      result="i16", role="scalar")
                stride = zero if blocks == 1 else arith.constant(
                    value=AttrLiteral("1 : i16"), result="i16", role="scalar")
                return (pto.vsldb(base, stride, zero, active,
                                   result=carrier, role="memoryRead"),)

        if memref or count >= lanes or dense_overread:
            aligned_conditions = ("aligned32", ReadEnvelope(
                part_count * 256, count * bits // 8))
            if dense_overread and not memref:
                aligned_conditions += (LoadPolicy("non_error"),)
            @pattern("pto.vmi.load", N=(count,),
                     name=f"memory_aligned_load_{tag}",
                     where={"source,offset": aligned_conditions})
            def aligned_load(source: memory, offset: element_offset) -> vector:
                return tuple(pto.vlds(source[0], chunk_offset(offset[0], part),
                                      result=carrier, role="memoryRead")
                             for part in range(part_count))

        if memref or count > 1:
            @pattern("pto.vmi.load", N=(count,),
                     name=f"memory_stream_load_{tag}",
                     where={"source,offset": ("not_aligned32", ReadEnvelope(
                         part_count * 256, count * bits // 8, 32))})
            def stream_load(source: memory, offset: element_offset) -> vector:
                arith = ODSOps(pto.graph, pto.schemas, "arith")
                base = pto.addptr(source[0], offset[0], result=source[0].type,
                                  role="scalar")
                state = pto.vldas(base, result="!pto.align", role="memorySetup")
                increment = arith.constant(value=AttrLiteral(f"{lanes} : index"),
                                         result="index", role="scalar")
                output = []
                for _ in range(part_count):
                    data, state, base = pto.vldus(
                        base, state, increment, result=carrier,
                        updated_align="!pto.align", updated_base=base.type,
                        role="memoryRead")
                    output.append(data)
                return tuple(output)

        # Native masked_load selects in the original physical element type.
        # Low-precision storage types cannot be operands of physical vsel.
        if element in ("i8", "si8", "ui8", "i16", "si16", "ui16",
                       "i32", "si32", "ui32", "f16", "bf16", "f32", "tf32"):
            # Mainline admits padding lanes only with a statically bounded
            # full physical read, even when the load-safety policy is permissive.
            static_read = (() if count * bits == part_count * 2048 else
                           (StaticReadExtent(part_count * 2048 // bits),))
            @pattern("pto.vmi.masked_load", N=(count,),
                     name=f"memory_masked_load_{tag}",
                     where={"source,offset": ("aligned32", ReadEnvelope(
                         part_count * 256, count * bits // 8)) + static_read})
            def masked_load(source: memory, offset: element_offset, mask: predicate,
                            passthru: vector) -> vector:
                output = []
                for part, (active, previous) in enumerate(zip(mask, passthru)):
                    loaded = pto.vlds(source[0], chunk_offset(offset[0], part),
                                       result=carrier, role="memoryRead")
                    selected = pto.vsel(loaded, previous, active,
                                        result=carrier, role="semantic")
                    output.append(selected)
                return tuple(output)

            @pattern("pto.vmi.masked_load", N=(count,),
                     name=f"memory_masked_unaligned_load_{tag}",
                     where={"source,offset": ("not_aligned32", ReadEnvelope(
                         part_count * 256, count * bits // 8, 32)) + static_read})
            def masked_unaligned_load(source: memory, offset: element_offset, mask: predicate,
                                   passthru: vector) -> vector:
                # Mainline checks a stateful read envelope for this address,
                # but masked-load emission still uses Vlds followed by Vsel.
                output = []
                for part, (active, previous) in enumerate(zip(mask, passthru)):
                    loaded = pto.vlds(source[0], chunk_offset(offset[0], part),
                                       result=carrier, role="memoryRead")
                    output.append(pto.vsel(loaded, previous, active,
                                            result=carrier, role="semantic"))
                return tuple(output)

        @pattern("pto.vmi.store", N=(count,),
                 name=f"memory_aligned_store_{tag}",
                 where={"destination,offset": "aligned32"})
        def aligned_store(value: vector, destination: memory,
                          offset: element_offset) -> ():
            for part, data in enumerate(value):
                active = store_prefix(min(count - part * lanes, lanes))
                pto.vsts(data, destination[0], chunk_offset(offset[0], part),
                         active, role="memoryWrite")
            return ()

        @pattern("pto.vmi.store", N=(count,),
                 name=f"memory_stream_store_{tag}",
                 where={"destination,offset": "not_aligned32"})
        def stream_store(value: vector, destination: memory,
                         offset: element_offset) -> ():
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            base = pto.addptr(destination[0], offset[0],
                              result=destination[0].type, role="scalar")
            state = pto.init_align(result="!pto.align", role="memorySetup")
            for part, data in enumerate(value):
                count_value = arith.constant(
                    value=AttrLiteral(f"{min(count - part * lanes, lanes)} : i32"),
                    result="i32", role="scalar")
                state, base = pto.vstus(state, count_value, data, base,
                                        align_out="!pto.align",
                                        base_out=base.type, role="memoryWrite")
            zero = arith.constant(value=AttrLiteral("0 : i32"),
                                result="i32", role="scalar")
            pto.vstas(state, base, zero, role="memoryWrite")
            return ()

        @pattern("pto.vmi.masked_store", N=(count,),
                 name=f"memory_masked_store_{tag}",
                 where={"destination,offset": "aligned32"})
        def masked_store(value: vector, destination: memory, offset: element_offset,
                         mask: predicate) -> ():
            for part, (data, active) in enumerate(zip(value, mask)):
                bounded = active
                if count - part * lanes < lanes:
                    live = store_prefix(count - part * lanes)
                    all_lanes = prefix(lanes)
                    bounded = pto.pand(active, live, all_lanes,
                                       result=mask_type, role="predicateSetup")
                pto.vsts(data, destination[0], chunk_offset(offset[0], part),
                         bounded, role="memoryWrite")
            return ()

    for element, bits in STORAGE_BITS.items():
        for count in sorted(LEGAL_ELEMENT_COUNTS):
            for memref in (False, True):
                if memref and element in MEMREF_INCOMPATIBLE_ELEMENTS:
                    continue
                register_dense(element, bits, count, memref)

    # X2 memory roots have two logical streams; physical parts remain ordered
    # stream-major. The aligned graph spells the hardware interleave directly.
    def register_x2(element, bits, count, memref):
        tag = element.removeprefix("!pto.") + ("_memref" if memref else "_ptr")
        lanes = 2048 // bits
        memory = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                  Scalar[f"!pto.ptr<{element}, ub>"])
        vector = VReg[N, element, "contiguous"]
        carrier = physical_type(element)

        @pattern("pto.vmi.deinterleave_load", N=(count,),
                 name=f"memory_deinterleave_load_{tag}",
                 where={"source,offset": ("aligned32", ReadEnvelope(
                     count * bits // 4, count * bits // 4))})
        def deinterleave_load(source: memory, offset: element_offset) -> (vector, vector):
            lows, highs = [], []
            for part in range(count // lanes):
                address = add_element_offset(pto, offset[0], part * 2 * lanes)
                low, high = pto.vldsx2(source[0], address, dist=f"DINTLV_B{bits}",
                                       low=carrier, high=carrier, role="memoryRead")
                lows.append(low)
                highs.append(high)
            return *lows, *highs

        @pattern("pto.vmi.deinterleave_load", N=(count,),
                 name=f"memory_deinterleave_stream_load_{tag}",
                 where={"source,offset": ("not_aligned32", ReadEnvelope(
                     count * bits // 4, count * bits // 4, 32))})
        def deinterleave_stream_load(source: memory, offset: element_offset) -> (vector, vector):
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            base = pto.addptr(source[0], offset[0], result=source[0].type,
                              role="scalar")
            state = pto.vldas(base, result="!pto.align", role="memorySetup")
            increment = arith.constant(value=AttrLiteral(f"{lanes} : index"),
                                     result="index", role="scalar")
            lows, highs = [], []
            for _ in range(count // lanes):
                first, state, base = pto.vldus(
                    base, state, increment, result=carrier,
                    updated_align="!pto.align", updated_base=base.type,
                    role="memoryRead")
                second, state, base = pto.vldus(
                    base, state, increment, result=carrier,
                    updated_align="!pto.align", updated_base=base.type,
                    role="memoryRead")
                low, high = pto.vdintlv(first, second, low=carrier, high=carrier,
                                       role="deinterleave")
                lows.append(low)
                highs.append(high)
            return *lows, *highs

        @pattern("pto.vmi.interleave_store", N=(count,),
                 name=f"memory_interleave_store_{tag}",
                 where={"destination,offset": "aligned32"})
        def interleave_store(low: vector, high: vector, destination: memory,
                             offset: element_offset) -> ():
            for part, (left, right) in enumerate(zip(low, high)):
                address = add_element_offset(pto, offset[0], part * 2 * lanes)
                active = getattr(pto, f"pset_b{bits}")(
                    pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                    role="predicateSetup")
                pto.vstsx2(left, right, destination[0], address, active,
                           dist=f"INTLV_B{bits}", role="memoryWrite")
            return ()

        @pattern("pto.vmi.interleave_store", N=(count,),
                 name=f"memory_interleave_stream_{tag}",
                 where={"destination,offset": "not_aligned32"})
        def interleave_stream(low: vector, high: vector, destination: memory,
                              offset: element_offset) -> ():
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            base = pto.addptr(destination[0], offset[0],
                              result=destination[0].type, role="scalar")
            packets = []
            for left, right in zip(low, high):
                first, second = pto.vintlv(left, right, low=carrier,
                                           high=carrier, role="interleave")
                packets.extend((first, second))
            align = pto.init_align(result="!pto.align", role="memorySetup")
            advance = arith.constant(value=AttrLiteral(f"{lanes} : i32"),
                                   result="i32", role="scalar")
            for data in packets:
                align, base = pto.vstus(
                    align, advance, data, base, align_out="!pto.align",
                    base_out=base.type, role="memoryWrite")
            zero = arith.constant(value=AttrLiteral("0 : i32"),
                                result="i32", role="scalar")
            pto.vstas(align, base, zero, role="memoryWrite")
            return ()

    # Native X2 load and store contracts require complete physical chunks;
    # scalarized short packets are not additional lowering candidates.
    for element, bits in STORAGE_BITS.items():
        for count in sorted(LEGAL_ELEMENT_COUNTS):
            if count >= 2048 // bits:
                for memref in (False, True):
                    if memref and element in MEMREF_INCOMPATIBLE_ELEMENTS:
                        continue
                    register_x2(element, bits, count, memref)

    # A D2 load/store describes one logical stream held in even/odd carriers.
    # The graph uses paired memory operations; no hidden layout conversion.
    def register_deinterleaved2(element, bits, count, memref):
        tag = element.removeprefix("!pto.") + ("_memref" if memref else "_ptr")
        lanes = 2048 // bits
        memory = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                  Scalar[f"!pto.ptr<{element}, ub>"])
        vector = VReg[N, element, "deinterleaved = 2"]
        carrier = physical_type(element)
        groups = count // (2 * lanes)

        @pattern("pto.vmi.load", N=(count,),
                 name=f"memory_deinterleaved_load_{tag}",
                 where={"source,offset": ("aligned32", ReadEnvelope(
                     count * bits // 8, count * bits // 8))})
        def deinterleaved_load(source: memory, offset: element_offset) -> vector:
            lows, highs = [], []
            for group in range(groups):
                address = add_element_offset(pto, offset[0], group * 2 * lanes)
                low, high = pto.vldsx2(source[0], address, dist=f"DINTLV_B{bits}",
                                       low=carrier, high=carrier, role="memoryRead")
                lows.append(low)
                highs.append(high)
            return *lows, *highs

        @pattern("pto.vmi.store", N=(count,),
                 name=f"memory_deinterleaved_store_{tag}",
                 where={"destination,offset": "aligned32"})
        def deinterleaved_store(value: vector, destination: memory,
                               offset: element_offset) -> ():
            for group in range(groups):
                active = getattr(pto, f"pset_b{bits}")(
                    pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                    role="predicateSetup")
                address = add_element_offset(pto, offset[0], group * 2 * lanes)
                pto.vstsx2(value[group], value[groups + group], destination[0],
                           address, active, dist=f"INTLV_B{bits}", role="memoryWrite")
            return ()

    for element, bits in STORAGE_BITS.items():
        for count in sorted(LEGAL_ELEMENT_COUNTS):
            if count >= 2 * (2048 // bits):
                for memref in (False, True):
                    if memref and element in MEMREF_INCOMPATIBLE_ELEMENTS:
                        continue
                    register_deinterleaved2(element, bits, count, memref)

    # Four channels require two X2 reads and a second deinterleave level.
    def register_deinterleaved4(element, bits, count, memref):
        tag = element.removeprefix("!pto.") + ("_memref" if memref else "_ptr")
        lanes = 2048 // bits
        memory = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                  Scalar[f"!pto.ptr<{element}, ub>"])
        vector = VReg[N, element, "deinterleaved = 4"]
        carrier = physical_type(element)
        groups = count // (4 * lanes)

        @pattern("pto.vmi.load", N=(count,), name=f"memory_deinterleaved4_load_{tag}",
                 where={"source,offset": ("aligned32", ReadEnvelope(
                     count * bits // 8, count * bits // 8))})
        def deinterleaved4_load(source: memory, offset: element_offset) -> vector:
            channels = [[], [], [], []]
            for group in range(groups):
                address0 = add_element_offset(pto, offset[0], group * 4 * lanes)
                address1 = add_element_offset(pto, offset[0], (group * 4 + 2) * lanes)
                even0, odd0 = pto.vldsx2(source[0], address0, dist=f"DINTLV_B{bits}",
                                         low=carrier, high=carrier, role="memoryRead")
                even1, odd1 = pto.vldsx2(source[0], address1, dist=f"DINTLV_B{bits}",
                                         low=carrier, high=carrier, role="memoryRead")
                # Native D4 loads keep the declared carrier through both
                # deinterleave nodes; no unsigned reinterpretation is needed.
                c0, c2 = pto.vdintlv(even0, even1, low=carrier, high=carrier,
                                     role="deinterleave")
                c1, c3 = pto.vdintlv(odd0, odd1, low=carrier, high=carrier,
                                     role="deinterleave")
                for channel, value in zip(channels, (c0, c1, c2, c3)):
                    channel.append(value)
            return tuple(value for channel in channels for value in channel)

    for element, bits in STORAGE_BITS.items():
        if bits == 32:
            for memref in (False, True):
                if memref and element == "!pto.bf16x2":
                    continue
                register_deinterleaved4(element, bits, 256, memref)

    # Full logical packets: UNPK reads exactly the live payload. The physical
    # distribution defines its alignment and the address advances by live lanes.
    def register_lane_stride(element, bits, count, stride, memref):
        capacity = 2048 // bits // stride
        carrier = physical_type(element)
        memory = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                  Scalar[f"!pto.ptr<{element}, ub>"])
        vector = VReg[N, element, f"contiguous, lane_stride = {stride}"]
        tag = (element.removeprefix("!pto.") +
               ("_memref" if memref else "_ptr") + f"_ls{stride}")
        alignment = "aligned32"
        load_dist = f"UNPK_B{bits}" if stride == 2 else "UNPK4"
        store_dist = f"PK_B{bits * stride}" if stride == 2 else "PK4_B32"
        granularity = min(bits * stride, 32)

        @pattern("pto.vmi.load", N=(count,),
                 name=f"memory_lane_stride_load_{tag}",
                 where={"source,offset": (alignment, ReadEnvelope(
                     ((count + capacity - 1) // capacity) * (256 // stride),
                     count * bits // 8))})
        def load(source: memory, offset: element_offset) -> vector:
            parts = []
            for part in range((count + capacity - 1) // capacity):
                address = offset[0]
                if part:
                    address = add_element_offset(pto, offset[0], part * capacity)
                parts.append(pto.vlds(source[0], address, dist=load_dist,
                                       result=carrier, role="memoryRead"))
            return tuple(parts)

        # The unaligned fallback reads dense carriers first, then expands
        # their live lanes. Its read envelope is dense, not the padded result
        # footprint; the shared safety policy still rejects disproven reads.
        if bits * stride <= 32:
            lanes = 2048 // bits
            dense_parts = (count + lanes - 1) // lanes

            @pattern("pto.vmi.load", N=(count,),
                     name=f"memory_lane_stride_stream_load_{tag}",
                     where={"source,offset": ("not_aligned32", ReadEnvelope(
                         dense_parts * 256, count * bits // 8, 32))})
            def stream_load(source: memory, offset: element_offset) -> vector:
                arith = ODSOps(pto.graph, pto.schemas, "arith")
                base = pto.addptr(source[0], offset[0], result=source[0].type,
                                  role="scalar")
                state = pto.vldas(base, result="!pto.align", role="memorySetup")
                increment = arith.constant(value=AttrLiteral(f"{lanes} : index"),
                                         result="index", role="scalar")
                level = []
                for _ in range(dense_parts):
                    data, state, base = pto.vldus(
                        base, state, increment, result=carrier,
                        updated_align="!pto.align", updated_base=base.type,
                        role="memoryRead")
                    level.append(pto.vbitcast(
                        data, result=physical_type(f"ui{bits}"), role="view"))
                width = bits
                while width < bits * stride:
                    width *= 2
                    needed = (count * width + 2047) // 2048
                    expanded = []
                    for data in level:
                        for half in (0, 1):
                            if len(expanded) == needed:
                                break
                            selector = pto.constant(
                                value=AttrLiteral(f"{half} : index"),
                                result="index", role="scalar")
                            expanded.append(pto.vzunpack(
                                data, selector, result=physical_type(f"ui{width}"),
                                role="unpack"))
                    level = expanded
                return tuple(pto.vbitcast(data, result=carrier, role="view")
                             for data in level)

        @pattern("pto.vmi.store", N=(count,),
                 name=f"memory_lane_stride_store_{tag}",
                 where={"destination,offset": alignment})
        def store(value: vector, destination: memory, offset: element_offset) -> ():
            for part, data in enumerate(value):
                live = min(capacity, count - part * capacity)
                predicate_lanes = live * bits * stride // granularity
                active = getattr(pto, f"pset_b{granularity}")(
                    pattern=("PAT_ALL" if predicate_lanes == 2048 // granularity
                             else f"PAT_VL{predicate_lanes}"),
                    result=f"!pto.mask<b{granularity}>", role="predicateSetup")
                address = offset[0]
                if part:
                    address = add_element_offset(pto, offset[0], part * capacity)
                pto.vsts(data, destination[0], address, active,
                         dist=store_dist, role="memoryWrite")
            return ()

        if bits * stride <= 32:
            @pattern("pto.vmi.store", N=(count,),
                     name=f"memory_lane_stride_stream_store_{tag}",
                     where={"destination,offset": "not_aligned32"})
            def stream_store(value: vector, destination: memory,
                             offset: element_offset) -> ():
                lanes = 2048 // bits
                result_types = (carrier,) * ((count + lanes - 1) // lanes)
                level = pack_dense_parts(pto, value, bits, stride, result_types)
                arith = ODSOps(pto.graph, pto.schemas, "arith")
                base = pto.addptr(destination[0], offset[0],
                                  result=destination[0].type, role="scalar")
                state = pto.init_align(result="!pto.align", role="memorySetup")
                lanes = 2048 // bits
                for part, data in enumerate(level):
                    live = arith.constant(
                        value=AttrLiteral(f"{min(count - part * lanes, lanes)} : i32"),
                        result="i32", role="scalar")
                    state, base = pto.vstus(
                        state, live, data, base, align_out="!pto.align",
                        base_out=base.type, role="memoryWrite")
                zero = arith.constant(value=AttrLiteral("0 : i32"),
                                    result="i32", role="scalar")
                pto.vstas(state, base, zero, role="memoryWrite")
                return ()

        if bits * stride <= 32:
            predicate = Mask[N, f"b{bits}", f"contiguous, lane_stride = {stride}"]
            mask_type = f"!pto.mask<b{granularity}>"

            @pattern("pto.vmi.masked_store", N=(count,),
                     name=f"memory_lane_stride_masked_store_{tag}",
                     where={"destination,offset": alignment})
            def masked_store(value: vector, destination: memory, offset: element_offset,
                             mask: predicate) -> ():
                for part, (data, selected) in enumerate(zip(value, mask)):
                    live = min(capacity, count - part * capacity)
                    active = selected
                    if live < capacity:
                        bound = getattr(pto, f"pset_b{granularity}")(
                            pattern=f"PAT_VL{live}",
                            result=mask_type, role="predicateSetup")
                        all_lanes = getattr(pto, f"pset_b{granularity}")(
                            pattern="PAT_ALL", result=mask_type, role="predicateSetup")
                        active = pto.pand(selected, bound, all_lanes,
                                           result=mask_type, role="predicateSetup")
                    address = offset[0]
                    if part:
                        address = add_element_offset(pto, offset[0], part * capacity)
                    pto.vsts(data, destination[0], address, active,
                             dist=store_dist, role="memoryWrite")
                return ()

    for element, bits in STORAGE_BITS.items():
        for stride in (2, 4):
            if stride == 4 and bits != 8:
                continue
            for count in sorted(LEGAL_ELEMENT_COUNTS):
                for memref in (False, True):
                    if memref and element in ("!pto.hif8x2", "!pto.bf16x2"):
                        continue
                    register_lane_stride(element, bits, count, stride, memref)

    def register_masked_channels(element, bits, count, factor, memref):
        lanes = 2048 // bits
        carrier = physical_type(element)
        mask_type = f"!pto.mask<b{bits}>"
        layout = f"deinterleaved = {factor}"
        vector = VReg[N, element, layout]
        predicate = Mask[N, f"b{bits}", layout]
        memory = (IdentityMemRef[f"!pto.ptr<{element}, ub>"] if memref else
                  Scalar[f"!pto.ptr<{element}, ub>"])
        tag = element.removeprefix("!pto.") + ("_memref" if memref else "_ptr")
        chunks = (count + factor * lanes - 1) // (factor * lanes)

        def contiguous_parts(parts, interleave, result_type):
            # Match native conversion order: all data first, then all masks.
            result = []
            for chunk in range(chunks):
                if factor == 2:
                    result.extend(interleave(
                        parts[chunk], parts[chunks + chunk],
                        low=result_type, high=result_type, role="interleave"))
                else:
                    even = interleave(
                        parts[chunk], parts[2 * chunks + chunk],
                        low=result_type, high=result_type, role="interleave")
                    odd = interleave(
                        parts[chunks + chunk], parts[3 * chunks + chunk],
                        low=result_type, high=result_type, role="interleave")
                    # Omit the unused high tree, as native greedy cleanup does.
                    for half in range(min(2, (count + 2 * lanes - 1) // (2 * lanes))):
                        result.extend(interleave(
                            even[half], odd[half], low=result_type,
                            high=result_type, role="interleave"))
            return result

        @pattern("pto.vmi.masked_store", N=(count,),
                 name=f"memory_masked_d{factor}_store_{tag}",
                 where={"destination,offset": "aligned32"})
        def masked_store(value: vector, destination: memory, offset: element_offset,
                         mask: predicate) -> ():
            # Identical explicit interleave levels move payload and predicates.
            # This never uses paired INTLV stores, whose predicate is ignored.
            contiguous_data = contiguous_parts(value, pto.vintlv, carrier)
            contiguous_masks = contiguous_parts(
                mask, getattr(pto, f"pintlv_b{bits}"), mask_type)
            for part in range((count + lanes - 1) // lanes):
                live = min(lanes, count - part * lanes)
                selected = contiguous_masks[part]
                if live < lanes:
                    arith = ODSOps(pto.graph, pto.schemas, "arith")
                    remaining = arith.constant(
                        value=AttrLiteral(f"{live} : i32"), result="i32", role="scalar")
                    bound = getattr(pto, f"plt_b{bits}")(
                        remaining, mask=mask_type, scalar_out="i32",
                        role="predicateSetup")[0]
                    all_lanes = getattr(pto, f"pset_b{bits}")(
                        pattern="PAT_ALL", result=mask_type, role="predicateSetup")
                    selected = pto.pand(contiguous_masks[part], bound, all_lanes,
                                         result=mask_type, role="predicateSetup")
                data = contiguous_data[part]
                address = add_element_offset(pto, offset[0], part * lanes)
                pto.vsts(data, destination[0], address, selected, role="memoryWrite")
            return ()

    for element, bits in STORAGE_BITS.items():
        for factor in (2, 4):
            for count in sorted(LEGAL_ELEMENT_COUNTS):
                # Native channel-to-contiguous stores require all phase carriers.
                if count < factor:
                    continue
                register_masked_channels(element, bits, count, factor, False)
                if element not in ("!pto.hif8x2", "!pto.bf16x2"):
                    register_masked_channels(element, bits, count, factor, True)
