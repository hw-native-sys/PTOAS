# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Explicit row reductions and masked logical-group reductions.

The source layout determines physical lane windows in Python, before graph
construction. Every window is intersected with its incoming predicate by an
explicit pand, reduced with vcadd/vcmax/vcmin, and combined at lane zero.
Group results use either one row per carrier (slots=1), or explicit LOWEST
vdup/vsel nodes to place each result in its requested slots=8 lane. There is
no implicit layout conversion. A one-lane integer group is a masked select of
the source lane against the reduction identity (vdup + vsel), the same
singleton form the legacy emitter used; larger groups keep the reduce path.
Group add reductions use native vcgadd when every
group's slice in each physical source part occupies one hardware 32-byte
VLane, densely or at the mainline LS2/LS4 stride. Floating-point and 32-bit integer sums use consecutive
result lanes; 16-bit integer sums use the native low-halfword lanes 0, 2, ...,
14 and combine their partials in the 32-bit view. Candidates are restricted
to the mainline source/result layout pairs.
Integer 16-bit add sums combine 32-bit partials and expose the low halfword
only after the last addition.

Group max/min reductions use native vcgmax/vcgmin under the
same VLane boundaries, including mainline LS2/LS4 half/quarter blocks.
The predicate excludes the unused lanes. Extrema preserve the declared element width, so the
eight results are consecutive lanes 0..7 for f16/f32 and for both integer
widths; they never inherit the add low-halfword rule. Only the explicit slots=8 stride-1 result spelling is
registered. For an identical signature the native graph replaces the generic
row graph, matching mainline emission. Other row signatures remain available. The finite
semantic model covers finite values, empty masks, and multi-part partial
combines. NaN payloads and signed-zero ties are target instruction contracts:
the ISA documents max(+0,-0)=+0 and min(-0,+0)=-0, while NaN propagation is
not documented for vcgmax/vcgmin. Separate A5 CA raw-bit comparisons cover
NaNs, signed zeros, empty masks and all eight multi-part groups; the finite
Python oracle does not establish those target contracts.

The floating add roots require the printed unit attribute `reassoc=unit`.
Eight-bit and bf16 reductions are excluded. Ordinary integer add accepts
32-bit elements; grouped integer add retains its 16-bit widening contract.
Ordinary reductions consume full contiguous carriers with the supplied mask.
Only direct lowering accepts the lane-zero LS2/LS4 result aliases.

"""
from vmipat_framework import VReg
from vmipat_framework import Mask

from framework.model.spec_types import (
    MaskGranularity,
    UnitAttr,
    NumericAttr,
    builtin,
)
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from definitions.representations.arity_contract import data_windows, layout_fields
from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.patterns.predicate_alignment import align
from vmipat_framework import ODSOps


COUNTS = (1, 2, 4, 8, 64, 128, 256)
FLOATS = ((builtin.f16, 16), (builtin.f32, 32))
INTEGERS = tuple((types_by_width[bits], bits)
                 for bits in (16, 32) for types_by_width in (builtin.signless, builtin.signed, builtin.unsigned))
FAMILIES = (
    ("addf", "vcadd", "vadd", FLOATS),
    ("addi", "vcadd", "vadd", INTEGERS),
    ("maxf", "vcmax", "vmax", FLOATS),
    ("maxi", "vcmax", "vmax", INTEGERS),
    ("minf", "vcmin", "vmin", FLOATS),
    ("mini", "vcmin", "vmin", INTEGERS),
)
NATIVE_EXTREMA_KINDS = ("maxf", "maxi", "minf", "mini")
NATIVE_EXTREMA_ELEMENTS = frozenset(element for element, _ in FLOATS + INTEGERS)


def source_windows(count, bits, layout):
    """Data-side windows; kept as the shared name used by sibling patterns."""
    return data_windows(count, bits, layout)


def _paired_layouts(count, bits):
    """Compatibility iterator for callers that consumed the old pairing API.

    Masked graphs no longer require equal data and predicate physical arity:
    the predicate-alignment contract materializes the data-aligned view from
    any legal carrier.  Every legal layout is therefore paired.
    """
    del bits
    yield from layouts_with_compact_groups(count)


def _prefix(pto, bits, active):
    """Use native prefix tokens or an explicit scalar-count plt."""
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    if active in (0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
        token = 'PAT_ALLF' if active == 0 else f"PAT_VL{active}"
        if active == PHYSICAL_VREG_BITS // bits:
            token = 'PAT_ALL'
        return getattr(pto, f"pset_b{bits}")(
            pattern=token, result=mask_type, role="predicateSetup")
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    constant = arith.constant(value=NumericAttr(active, builtin.i32),
                            result=builtin.i32, role="scalar")
    return getattr(pto, f"plt_b{bits}")(
        constant, mask=mask_type, scalar_out=builtin.i32,
        role="predicateSetup")[0]


def _range_mask(pto, bits, begin, end, *, role="semantic", all_mask=None):
    """Materialize the half-open lane interval ``[begin, end)``.

    ``role`` lets a caller that builds a runtime predicate charge the
    ``pnot``/``pand`` construction as ``predicateSetup`` instead of leaving it
    in the generic semantic bucket.  The default preserves existing callers.
    """
    if begin == 0:
        return _prefix(pto, bits, end)
    # Match materializeConstantMaskChunk: establish the shared predicate
    # before materializing the endpoints of a non-prefix interval.
    if all_mask is None:
        all_mask = _prefix(pto, bits, PHYSICAL_VREG_BITS // bits)
    end_mask = _prefix(pto, bits, end)
    begin_mask = _prefix(pto, bits, begin)
    inverse = pto.pnot(begin_mask, all_mask, result=end_mask.type, role=role)
    return pto.pand(end_mask, inverse, all_mask, result=end_mask.type, role=role)


def _lane_mask(pto, bits, selected):
    """Intersect the exact lane interval with its periodic sparse carrier."""
    if len(selected) < 2 or selected[1] - selected[0] == 1:
        return _range_mask(pto, bits, selected[0], selected[-1] + 1)
    stride = selected[1] - selected[0]
    if bits * stride > 32:
        # Predicate carrier width cannot absorb this spacing. Form the exact
        # selected set so padding and residual holes never enter a reduction.
        sparse = _range_mask(pto, bits, selected[0], selected[0] + 1)
        all_mask = _prefix(pto, bits, PHYSICAL_VREG_BITS // bits)
        for lane in selected[1:]:
            point = _range_mask(pto, bits, lane, lane + 1)
            sparse = pto.por(sparse, point, all_mask,
                result=pto.mask(granularity=MaskGranularity(bits)),
                role="semantic")
        return sparse
    window = _range_mask(pto, bits, selected[0], selected[-1] + 1)
    sparse = _prefix(pto, bits * stride, PHYSICAL_VREG_BITS // (bits * stride))
    sparse = pto.pbitcast(sparse, result=window.type, role="view")
    all_mask = _prefix(pto, bits, PHYSICAL_VREG_BITS // bits)
    return pto.pand(window, sparse, all_mask, result=window.type, role="semantic")


def _register_row(pattern, vreg, mask_spec, pto, family, element_bits, count, layout, suffix,
                  result_case=(layout_types.contiguous(), "c")):
    element, bits = element_bits
    result_layout, result_suffix = result_case
    kind, row_name, combine_name, _ = family
    source_type = vreg[count, element, layout]
    mask_type = mask_spec[count, MaskGranularity(bits), layout]
    result_type = vreg[1, element, result_layout]
    attributes = {"reassoc": UnitAttr()} if kind == "addf" else {}
    physical = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=element)

    @pattern(f"pto.vmi.reduce_{kind}", N=(count,), attrs=attributes,
             assignment=result_layout == layout_types.contiguous(),
             name=f"reduce_{kind}_{element}_{suffix}_to_{result_suffix}")
    def lower(source: source_type, mask: mask_type) -> result_type:
        accumulator = None
        for part, predicate in zip(source, mask):
            reduced = getattr(pto, row_name)(part, predicate, result=physical, role="semantic")
            if accumulator is None:
                accumulator = reduced
            else:
                first_lane = _prefix(pto, bits, 1)
                accumulator = getattr(pto, combine_name)(
                    reduced, accumulator, first_lane, result=physical, role="semantic")
        return (accumulator,)


def _integer_singleton_identity(kind, element, bits):
    """Neutral element for a one-lane integer group.

    A one-lane group is a masked select, not an arithmetic reduction: every
    active lane is itself and every inactive lane takes the reduction identity.
    Signedness follows the legacy integer identity rule (signless is treated as
    unsigned, exactly like MLIR ``IntegerType::isSigned()``).
    """
    signed = element.signedness == "signed"
    if kind == "mini":
        return (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
    if kind == "maxi":
        return -(1 << (bits - 1)) if signed else 0
    return 0


def _native_group_windows(count, bits, layout, groups, *, strided_lanes=False):
    """Return source windows when one native VCG per physical part is exact.

    ``pto.vcgadd``/``pto.vcgmax``/``pto.vcgmin`` reduce each hardware 32-byte
    VLane independently.  A generated peer candidate is semantically identical
    to the logical group reduction only when the operator asks for at most
    eight groups and, in every physical source part, each group's lanes fill
    one whole hardware VLane.  A group may span several parts (for example
    deinterleaved=4); each part then contributes one full-VLane partial.
    This is the shared physical contract; it is not inferred from the root
    name or a C++ query. Strided inputs may occupy every second/fourth
    lane within each VLane; their predicate excludes the unused lanes.
    Callers separately restrict the supported result layout spellings.
    """
    if groups not in (1, 2, 4, 8) or bits not in (16, 32):
        return None
    lane_group = 256 // bits
    windows = data_windows(count, bits, layout)
    group_size = count // groups
    kind, _, stride, _ = layout_fields(layout)
    physical_stride = (stride if strided_lanes and kind == LayoutKind.CONTIGUOUS
                       and stride in (2, 4) else 1)
    for window in windows:
        if not window:
            return None
        for group in range(groups):
            lanes = [lane
                     for logical, lane in window
                     if group * group_size <= logical < (group + 1) * group_size]
            if lanes != list(range(group * lane_group, (group + 1) * lane_group,
                                   physical_stride)):
                return None
    return windows


def _native_vcgadd_result_layout(kind, element, bits, slots, stride, groups=8):
    """Return the native result layout spelling, or None when not expressible.

    f16, f32, and 32-bit integer sums occupy consecutive declared lanes, so
    both the explicit ``slots = 8`` and the compact no-slots spelling address
    them.
    16-bit integer ``vcgadd`` writes eight 32-bit sums into the declared
    16-bit carrier; only the low halfwords at lanes 0, 2, ..., 14 are logical
    groups.  That is ``gs(8, 2)`` and must be spelled explicitly because the
    compact no-slots spelling ignores ``lane_stride``. A b32 predicate on
    a 16-bit LS2 source enables the even halfwords only; the native
    instruction consumes the same physical predicate bits as its b16 view.
    """
    if kind == "addf":
        # f32 sums are 32-bit values just like i32/si32/ui32 sums, so the same
        # consecutive-lane native result layouts are expressible.  Keep the f32
        # peer candidate: dropping it silently forces the dense slots=1 fallback
        # (one vcadd per carrier) even when the D4 source makes every logical
        # group one 32-byte VLane.
        legal_float = element in (builtin.f16, builtin.f32) and bits in (16, 32)
        if not legal_float or stride != 1 or slots not in (0, 8):
            return None
        return (layout_types.group(groups).with_slots(slots) if slots else layout_types.group(groups))
    if kind != "addi":
        return None
    if bits == 32:
        if element not in (builtin.i32, builtin.si32, builtin.ui32) or stride != 1 or slots not in (0, 8):
            return None
        return (layout_types.group(groups).with_slots(slots) if slots else layout_types.group(groups))
    if bits == 16:
        if element not in (builtin.i16, builtin.si16, builtin.ui16) or stride != 2 or slots != 8:
            return None
        return layout_types.group(groups, slots=8, lane_stride=2)
    return None


def _native_extrema_result_layout(kind, element, bits, slots, stride, groups=8):
    """Return the native vcgmax/vcgmin result spelling, or None.

    Extrema preserve the declared element width.  The eight hardware results
    are consecutive lane 0..7 values for f16/f32 and for 16- and 32-bit
    integers, unlike the 16-bit add low-halfword packet.  Only the compact
    no-slots alias and the explicit ``slots = 8`` stride-1 spelling address
    that packet; ``slots = 1`` would require one carrier per group and the
    strided spellings are not the native result layout.
    """
    if kind not in NATIVE_EXTREMA_KINDS:
        return None
    if element not in NATIVE_EXTREMA_ELEMENTS or bits not in (16, 32):
        return None
    if stride != 1 or slots not in (0, 8):
        return None
    return (layout_types.group(groups).with_slots(slots) if slots else layout_types.group(groups))


def _combine_native_partials(pto, partials, combine_name, lane_mask,
                             result_type):
    """Combine native packets in adjacent pairs, matching mainline lowering."""
    if len(partials) == 1:
        return partials[0]
    while len(partials) > 1:
        partials = [
            getattr(pto, combine_name)(partials[index], partials[index + 1],
                                       lane_mask, result=result_type,
                                       role="compute")
            if index + 1 < len(partials) else partials[index]
            for index in range(0, len(partials), 2)
        ]
    return partials[0]


def _register_native_vcgadd(pattern, vreg, mask_spec, pto, family, element_bits,
                            count, source_case, result_case):
    """Register the native eight-group VCG peer candidate for f16/16/32-bit add.

    The caller registers the row fallback only if this native graph is absent.
    Cost comes from the same role-tagged graph accounting as other patterns.
    Multi-part candidates combine their per-VLane partial
    sums before returning the one result packet.  16-bit integer partials are
    combined in the 32-bit sum view with a b32 predicate, then exposed as the
    native low-halfword lanes without moving bits.
    """
    element, bits = element_bits
    layout, suffix = source_case
    groups, slots, stride = result_case
    kind, _, combine_name, _ = family
    result_layout = _native_vcgadd_result_layout(kind, element, bits, slots, stride, groups)
    if result_layout is None:
        return False
    source_kind, _, source_stride, _ = layout_fields(layout)
    # Mainline sparse native results require explicit slots=8. In particular,
    # the compact f16 result spelling is not a supported half-block pair.
    if source_kind == LayoutKind.CONTIGUOUS and source_stride != 1 and slots != 8:
        return False
    windows = _native_group_windows(count, bits, layout, groups,
                                    strided_lanes=True)
    if windows is None:
        return False
    source_type = vreg[count, element, layout]
    mask_type = mask_spec[count, MaskGranularity(bits), layout]
    result_type = vreg[groups, element, result_layout]
    physical = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=element)
    wide = kind == "addi" and bits == 16
    wide_type = pto.vreg(elementCount=PHYSICAL_VREG_BITS // 32, elementType=element.with_width(32))

    attributes = {"num_groups": groups}
    if kind == "addf":
        attributes["reassoc"] = UnitAttr()

    @pattern(f"pto.vmi.group_reduce_{kind}", N=(count,),
             attrs=attributes,
             name=(f"group_reduce_{kind}_{element}_{suffix}"
                   f"_g{groups}s{slots}ls{stride}_native_vcgadd"))
    def lower(source: source_type, mask: mask_type) -> result_type:
        aligned = align(mask, count, bits, layout, pto)
        wide_combine = wide and sum(bool(window) for window in windows) > 1
        combine_mask = (_prefix(pto, 32 if wide_combine else bits, groups)
                        if sum(bool(window) for window in windows) > 1 else None)
        partials = [pto.vcgadd(part, predicate, result=physical, role="compute")
                    for part, predicate, window in zip(source, aligned, windows)
                    if window]
        if wide_combine:
            partials = [pto.vbitcast(partial, result=wide_type, role="view")
                        for partial in partials]
        partials = [_combine_native_partials(
            pto, partials, combine_name, combine_mask,
            wide_type if wide_combine else physical)]
        if wide_combine:
            return (pto.vbitcast(partials[0], result=physical, role="view"),)
        return (partials[0],)
    return True


def _register_native_vcg_extrema(pattern, vreg, mask_spec, pto, family, element_bits,
                                 count, source_case, result_case):
    """Register the native eight-group vcgmax/vcgmin peer candidate.

    The caller omits the row implementation for this same signature.  Unlike 16-bit integer add, extrema keep the
    declared width, so every element type returns consecutive lanes 0..7 and
    no bitcast or 32-bit combine view is introduced.  Multi-part sources
    reduce each part independently and combine those partials with the
    matching row max/min over the first eight lanes.
    """
    element, bits = element_bits
    layout, suffix = source_case
    groups, slots, stride = result_case
    kind, row_name, combine_name, _ = family
    result_layout = _native_extrema_result_layout(kind, element, bits, slots,
                                                  stride, groups)
    if result_layout is None:
        return False
    windows = _native_group_windows(count, bits, layout, groups,
                                    strided_lanes=True)
    if windows is None:
        return False
    source_type = vreg[count, element, layout]
    mask_type = mask_spec[count, MaskGranularity(bits), layout]
    result_type = vreg[groups, element, result_layout]
    physical = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=element)
    attributes = {"num_groups": groups}
    native_op = f"vcg{row_name[2:]}"

    @pattern(f"pto.vmi.group_reduce_{kind}", N=(count,), attrs=attributes,
             name=(f"group_reduce_{kind}_{element}_{suffix}"
                   f"_g{groups}s{slots}ls{stride}_native_{native_op}"))
    def lower(source: source_type, mask: mask_type) -> result_type:
        aligned = align(mask, count, bits, layout, pto)
        combine_mask = (_prefix(pto, bits, groups)
                        if sum(bool(window) for window in windows) > 1 else None)
        partials = [getattr(pto, native_op)(part, predicate, result=physical,
                                            role="compute")
                    for part, predicate, window in zip(source, aligned, windows)
                    if window]
        return (_combine_native_partials(
            pto, partials, combine_name, combine_mask, physical),)
    return True


def _singleton_group(kind, count, groups, layout, slots, stride):
    """Identify one-lane groups whose source and result lanes coincide."""
    if kind not in ("addi", "maxi", "mini") or count != groups:
        return False
    if count == 1:
        return True
    source_kind, _, source_stride, source_slots = layout_fields(layout)
    sequential = ((source_kind == LayoutKind.CONTIGUOUS and source_stride == 1) or
                  (source_kind == LayoutKind.GROUP and source_slots == 8 and source_stride == 1))
    return sequential and slots == 8 and stride == 1


def _emit_singleton_group(pto, source, aligned, kind, element, bits, physical):
    identity = _integer_singleton_identity(kind, element, bits)
    scalar_type = builtin.signless[bits]
    scalar = pto.constant(value=NumericAttr(identity, scalar_type),
                          result=scalar_type, role="scalar")
    all_mask = _prefix(pto, bits, PHYSICAL_VREG_BITS // bits)
    neutral = pto.vdup(scalar, all_mask, result=physical, role="compute")
    return (pto.vsel(source[0], neutral, aligned[0],
                     result=physical, role="compute"),)


def _emit_full_channel_groups(pto, source, aligned, shape, steps, types):
    """Combine completed channels immediately, preserving native reduction order."""
    groups, channels, chunks_per_channel, chunks_per_group = shape
    row_name, combine_name = steps
    row_type, row_bits, wide, physical = types
    first_lane = _prefix(pto, row_bits, 1)
    results = []
    for group in range(groups):
        accumulator = None
        for channel in range(channels):
            partial = None
            for chunk in range(chunks_per_group):
                index = channel * chunks_per_channel + group * chunks_per_group + chunk
                reduced = getattr(pto, row_name)(
                    source[index], aligned[index], result=row_type, role="compute")
                partial = reduced if partial is None else getattr(pto, combine_name)(
                    reduced, partial, first_lane, result=row_type, role="compute")
            accumulator = partial if accumulator is None else getattr(pto, combine_name)(
                accumulator, partial, first_lane, result=row_type, role="compute")
        results.append(accumulator)
    if wide:
        results = [pto.vbitcast(value, result=physical, role="view") for value in results]
    return tuple(results)


def _row_group_results(pto, source, aligned, windows, shape, steps, types):
    """Reduce each logical group's windows, then combine its channels."""
    count, groups, bits, channels, chunks_per_channel = shape
    row_name, combine_name = steps
    row_type, row_bits, wide, physical = types
    results = []
    for group in range(groups):
        channel_results = [None] * channels
        for index, (part, predicate, window) in enumerate(zip(source, aligned, windows)):
            selected = [
                lane
                for logical, lane in window
                if group * (count // groups) <= logical < (group + 1) * (count // groups)
            ]
            if not selected:
                continue
            active = predicate
            if selected != list(range(PHYSICAL_VREG_BITS // bits)):
                physical_mask = pto.mask(granularity=MaskGranularity(bits))
                window_mask = _lane_mask(pto, bits, selected)
                all_mask = _prefix(pto, bits, PHYSICAL_VREG_BITS // bits)
                active = pto.pand(predicate, window_mask, all_mask,
                                  result=physical_mask, role="semantic")
            reduced = getattr(pto, row_name)(part, active, result=row_type, role="compute")
            channel = index // chunks_per_channel
            previous = channel_results[channel]
            if previous is None:
                channel_results[channel] = reduced
            else:
                first_lane = _prefix(pto, row_bits, 1)
                channel_results[channel] = getattr(pto, combine_name)(
                    reduced, previous, first_lane, result=row_type, role="compute")
        accumulator = None
        for partial in channel_results:
            if partial is None:
                continue
            if accumulator is None:
                accumulator = partial
            else:
                first_lane = _prefix(pto, row_bits, 1)
                accumulator = getattr(pto, combine_name)(
                    accumulator, partial, first_lane, result=row_type, role="compute")
        if wide:
            accumulator = pto.vbitcast(accumulator, result=physical, role="view")
        results.append(accumulator)
    return results


def _register_group(pattern, vreg, mask_spec, pto, family, element_bits, count,
                    source_case, result_case, assignment=True):
    element, bits = element_bits
    layout, suffix = source_case
    groups, slots, stride = result_case
    kind, row_name, combine_name, _ = family
    source_type = vreg[count, element, layout]
    mask_type = mask_spec[count, MaskGranularity(bits), layout]
    result_layout = layout_types.group(groups)
    if slots:
        result_layout = result_layout.with_slots(slots)
    if stride != 1:
        result_layout = result_layout.with_stride(stride)
    result_type = vreg[groups, element, result_layout]
    physical = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=element)
    wide = kind == "addi" and bits == 16
    row_type = pto.vreg(elementCount=64, elementType=element.with_width(32)) if wide else physical
    row_bits = 32 if wide else bits
    windows = data_windows(count, bits, layout)
    attributes = {"num_groups": groups}
    if kind == "addf":
        attributes["reassoc"] = UnitAttr()

    @pattern(f"pto.vmi.group_reduce_{kind}", N=(count,), attrs=attributes,
             name=f"group_reduce_{kind}_{element}_{suffix}_g{groups}s{slots}ls{stride}",
             assignment=assignment)
    def lower(source: source_type, mask: mask_type) -> result_type:
        aligned = align(mask, count, bits, layout, pto)
        # A one-lane integer group is a masked identity select, not a physical
        # row reduction.  The legacy lowering selected the source lane under the
        # mask and filled inactive lanes with the reduction identity
        # (vdup + vsel); reproduce that generated graph so a one-lane carrier
        # stays a single logical value instead of entering the reduce path.
        # vsel keeps each lane in place, so the graph is used only where the
        # source and result lanes are sequential in one physical part: a single
        # logical lane (count == 1), contiguous input, or the in-part slots=8
        # group form.  Every other layout keeps the generic reduce graph, which
        # is correct for a one-lane group as well.
        if _singleton_group(kind, count, groups, layout, slots, stride):
            return _emit_singleton_group(pto, source, aligned, kind, element, bits, physical)
        # Native full-deinterleaved rows reduce chunks inside each channel,
        # then merge channels in ascending order. Contiguous rows have one
        # channel. Keep both levels explicit: flattening reverses operands and
        # changes the reduction tree when a channel spans multiple chunks.
        source_kind, factor, _, _ = layout_fields(layout)
        channels = factor if source_kind == LayoutKind.DEINTERLEAVED else 1
        chunks_per_channel = len(source) // channels
        group_size = count // groups
        lanes = PHYSICAL_VREG_BITS // bits
        # Native full-channel rows combine each completed channel immediately,
        # sharing one lane-zero predicate across every group and channel.
        if source_kind == LayoutKind.DEINTERLEAVED and slots == 1 and group_size % (channels * lanes) == 0:
            chunks_per_group = group_size // (channels * lanes)
            return _emit_full_channel_groups(
                pto, source, aligned, (groups, channels, chunks_per_channel, chunks_per_group),
                (row_name, combine_name), (row_type, row_bits, wide, physical))
        results = _row_group_results(
            pto, source, aligned, windows, (count, groups, bits, channels, chunks_per_channel),
            (row_name, combine_name), (row_type, row_bits, wide, physical))
        if slots == 1:
            return tuple(results)
        packet = results[0]
        for group, reduced in enumerate(results[1:], start=1):
            # slots=0 is the compact alias: logical group g stays at lane g and
            # the lane_stride spelling does not move the data.
            position = group if slots == 0 else group * stride
            slot_mask = _range_mask(pto, bits, position, position + 1)
            splat = pto.vdup(reduced, slot_mask, position="LOWEST",
                             result=physical, role="compute")
            packet = pto.vsel(splat, packet, slot_mask, result=physical, role="compute")
        return (packet,)


def _native_group_pairs(kind, bits, count, size, block, lanes):
    """Rows for native block and full-channel group reductions."""
    result_stride = 2 if kind == "addi" and bits == 16 else 1
    pairs = []
    for factor, stride in ((1, 4), (1, 2), (1, 1), (2, 1), (4, 1)):
        if size * stride != block * factor or bits * stride > 32:
            continue
        if factor == 1:
            layout = (layout_types.contiguous().with_stride(stride) if stride != 1 else layout_types.contiguous())
            suffix = f"ls{stride}" if stride != 1 else "c"
            pairs.append((layout, suffix, 8, result_stride))
            continue
        whole = count >= lanes * factor
        bridge = (count in (128, 256) if factor == 2 or bits == 32 else count == 256)
        if whole or bridge:
            pairs.append((layout_types.deinterleaved(factor), f"d{factor}", 8, result_stride))
        if whole:
            pairs.append((layout_types.block_deinterleaved(factor), f"bd{factor}", 8, result_stride))
    for factor in (2, 4):
        if size % (lanes * factor) == 0:
            pairs.append((layout_types.deinterleaved(factor), f"d{factor}", 1, 1))
    return pairs


def _group_layout_pairs(kind, bits, count, groups):
    """Supported source/result pairs from the mainline grouped-reduce contract."""
    size = count // groups
    block = 256 // bits
    lanes = PHYSICAL_VREG_BITS // bits
    compact = bits in (8, 16, 32) and count <= lanes
    if not (compact or size in (block // 4, block // 2, block, 2 * block, 4 * block)
            or size % lanes == 0):
        return
    pairs = [(layout_types.contiguous(), "c", 8 if size == 1 else 1, 1)]
    pairs.extend(_native_group_pairs(kind, bits, count, size, block, lanes))
    yield from dict.fromkeys(pairs)


def register(pattern, pto):
    """Register the twelve roots over legal finite element/layout signatures."""
    for family in FAMILIES:
        kind, _, _, elements = family
        for element, bits in elements:
            for count in COUNTS:
                _register_count(pattern, VReg, Mask, pto, family,
                                element, bits, count)


def _register_count(pattern, vreg, mask_type, pto, family, element, bits, count):
    kind = family[0]
    # Native ordinary reductions consume full contiguous carriers.
    # A one-element result may use a contiguous stride alias in
    # direct lowering; assignment offers only stride one.
    if count % (PHYSICAL_VREG_BITS // bits) == 0 and not (kind == "addi" and bits == 16):
        for stride in (1, 2, 4):
            result_layout = (layout_types.contiguous() if stride == 1 else
                             layout_types.contiguous(lane_stride=stride))
            result_suffix = "c" if stride == 1 else f"ls{stride}"
            _register_row(pattern, vreg, mask_type, pto, family, (element, bits),
                          count, layout_types.contiguous(), "c",
                          (result_layout, result_suffix))
    for groups in (1, 2, 4, 8):
        _register_group_count(pattern, vreg, mask_type, pto, family,
                              element, bits, count, groups)


def _register_group_count(pattern, vreg, mask_type, pto, family, element, bits, count, groups):
    if count % groups:
        return
    pairs = tuple(_group_layout_pairs(family[0], bits, count, groups))
    # Mainline source-port queries suppress dense fallback when a table row
    # already describes the same source layout.
    dense_assignment = not any(row[0] == pairs[0][0]
                               for row in pairs[1:]) if pairs else True
    for pair_index, (layout, suffix, slots, stride) in enumerate(pairs):
        native_add = _register_native_vcgadd(pattern, vreg, mask_type, pto, family,
                                             (element, bits), count, (layout, suffix),
                                             (groups, slots, stride))
        native_extrema = _register_native_vcg_extrema(
            pattern, vreg, mask_type, pto, family, (element, bits),
            count, (layout, suffix), (groups, slots, stride))
        if not (native_add or native_extrema):
            _register_group(pattern, vreg, mask_type, pto, family, (element, bits),
                            count, (layout, suffix), (groups, slots, stride),
                            assignment=pair_index != 0 or dense_assignment)
