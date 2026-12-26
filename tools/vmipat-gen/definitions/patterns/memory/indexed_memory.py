# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Indexed gather/scatter, expand-load, and compress graphs.

Every root here is an explicitly connected physical SSA graph.  Element
offsets (gather/scatter/expand_load/compress_store) stay element offsets.
`pto.vmi.vgatherb` is explicitly unsupported (user contract decision).
It has no VMIPAT relation or lowering pattern.  This does not remove or
restrict the separate physical `pto.vgatherb` instruction.

Legal layouts:

* gather / scatter / expand_load require an assigned contiguous layout in the
  preflight (`checkSupportedGatherShape`, `checkSupportedScatterShape`,
  `checkSupportedExpandLoadCommonShape`), so only unit-stride `contiguous`
  graphs are emitted.
* compress / compress_store require contiguous source/value, mask, result and
  a single store base.  Every logical count in the finite 1/2/4/8/64/128/256
  domain is expressible, including counts larger than one physical chunk
  (2048 bits).  The padding lanes of a partial contiguous chunk are excluded
  by intersecting the user mask with a `plt_b*` prefix; `pto.vsqz` zero-fills
  the lanes past the packed prefix, so the logical result is exact.
* A register `compress` spanning more than one physical chunk keeps the
  cumulative active count of all earlier parts as an SSA broadcast vector
  (`vusqz` + `vdup HIGHEST` + `vadd`, the same carry proven by multi-chunk
  `expand_load`).  Every source part is squeezed locally, then placed into
  every destination chunk it can touch with an explicit runtime `vselr` index
  (`destination_lane + destination_base - cumulative_active_count`).
  `vcmps`/`pand`/`vsel` bound the placement to `[0, chunk_lanes)`, clamp the
  selector to a safe lane, and zero every other lane, so holes,
  all-active/all-inactive masks, and active physical padding all stay exact.
  No index is truncated and no destination chunk is assumed to be filled by
  exactly one source part.
* A multi-chunk `compress_store` is the store-coupled chain
  `vsqz -> vstur POST_UPDATE` per source part, after one explicit `SPR AR`
  reset and one `init_align`, with one final `vstar` flush.  The emitter derives
  `SQZN` from each directly-coupled `vsqz`, `vstur` writes exactly those bytes,
  and `POST_UPDATE` advances `AR` by them, so the parts land in source order
  with no gaps or overlaps.  No scalar popcount is required.
* Low-precision compress bytes are moved through an explicit same-width
  integer `vbitcast` carrier before `vsqz`.  A register `compress` result is
  viewed back to the original element type.  `compress_store` deliberately
  keeps the carrier result as the direct `vstur` value: the VPTO LLVM emitter
  derives the store-coupled VSQZ `#st=1` hint (which establishes `SPR SQZN`)
  only when `vsqz` feeds `vstur` as its direct SSA user, and a view between
  them makes the byte count stale.  The base keeps the original `!pto.ptr<T>`
  and the carrier width equals the element width, so element-offset addressing
  and the stored bytes are unchanged.

`compress_store` also carries an explicit `pto.sprclr "AR"` state setup.  ISA
`docs/isa/micro-isa/03-vector-load-store.md:703-728` defines the `vstur`
effective address as `base + SPR AR` and `POST_UPDATE` as an implicit `AR`
advance driven by `SPR SQZN`; `pto.init_align` only seeds the SSA alignment
carrier and does not promise `AR = 0`.  Every independent store sequence
therefore clears `AR` before its first dependent `vstur` instead of inheriting
an ambient value from an earlier sequence.  A multi-part store keeps one reset
for the whole independent sequence and one `vstur` per part because each
store-coupled `vsqz` establishes the next `SQZN` byte count.

Mask padding safety:

* A VMI mask is expanded into full physical mask chunks, so a partial logical
  count leaves padding lanes in the last chunk.  Those lanes have no VMI
  meaning and a caller may leave them active.  Expand-load, scatter and compress use a mask
  bounded to the part's live logical lanes: `plt_b*` produces the prefix and
  `pand` intersects it with the user mask.  Pure compute (`vsel`) may observe
  the padding lanes, but the logical result lanes are unchanged.

Indexed read contract:

* Gather declares `RootMaskedRead`: it forwards each physical root mask
  directly, matching native lowering, including padding bits supplied by the
  caller. Expand-load keeps `ExactMaskedRead` and explicitly bounds padding.
  Both contracts validate ODS purity and reject hidden physical reads; only
  the latter promises no padding-lane reads.

Gather-path domains:

* The 32-bit form uses `vgather2_bc` for result elements
  `i32/si32/ui32/f32/tf32` and every legal count. TF32 bit-preserving memory
  operations use the integer storage ABI in the scoped VPTO emitter; this does
  not enable numeric TF32 operations. `!pto.bf16x2` is a packed low-precision
  type, so it is gathered through the exact same-size `i32` pointer view
  described below; its element offsets and byte addresses are unchanged.
* The 16-bit form uses `vgather2` for same-width
  `i16/si16/ui16/f16/bf16` sources.  `i16` (signless) and `ui16` index
  spellings are both physical aliases of the unsigned offset register.
* The 8 -> 16 form uses `vgather2` for the five verifier-admitted integer
  promotion pairs and both 16-bit index spellings.

Scatter-path domains:

* 32-bit values use `vscatter` with 32-bit offsets.  VMI also accepts a legal
  16-bit offset vector for the same value; those graphs widen one 128-lane
  16-bit index part with `vzunpack` (zero-extension, so no index is truncated)
  into the two 64-lane `i32` offset parts the value parts require.  The
  LLVM-nameable `i32/si32/ui32/f32` values scatter directly; `!pto.bf16x2`
  uses the same-size `i32` destination/value view for both full-width and
  narrowing indices. TF32 full-width and widened-index scatter use the scoped
  integer storage ABI. Direct pointer-to-pointer `pto.castptr` involving TF32
  remains unsupported; the native TF32 storage graph needs no such view.
* 16-bit values use 16-bit offsets and 8-bit values use the `vzunpack`/
  `punpack` request-lane path documented below; the other cross-width
  combinations would require a lossy narrowing and stay unclaimed.

Gather follows native passthru rules: all-active logical masks need no merge;
32-bit gathers also need no merge for a proven positive-zero/integer-zero
passthru. Negative zero and unknown passthru retain their masked merge.

Expand-load emits the runtime form for every native 32-bit and 16-bit logical
count (plus the packed views below), including the multi-physical-chunk counts.  A per-part `vusqz` yields the local
active-lane prefix.  Across parts that prefix must be rebased by the number of
active lanes in all previous parts, which is data-dependent and therefore not a
compile-time constant.  The physical vocabulary has no scalar mask-popcount
operation, so the graph keeps a *vector* cumulative active count in SSA:
`vdup %prefix {position = "HIGHEST"}` broadcasts the last local prefix, `vsel`
materialises the last mask lane as 0/1, `vdup` broadcasts it, and `vadd`
produces the broadcast part total.  Adding the total to the next part's local
prefix yields the global dense-stream index, so the next `vgather2*` reads at
`source + global_index` without any scalar `addptr` advance.  This is exact for
any mask content and preserves the bounded per-part read mask and the passthru
`vsel`.  The same SSA carry drives multi-chunk register `compress` placement,
which is why the missing scalar popcount is not a domain limitation:
cross-part compaction is implemented with the vector carry plus runtime
`vselr` lane placement, not with a scalar count.

`!pto.hif8x2` is a 2-byte packed low-precision element that `pto.vgather2`
rejects; its expand-load form is gathered through a same-size `i16` pointer
view and `i16` carrier, then viewed back to `!pto.hif8x2`.

`!pto.bf16x2` is a 4-byte packed low-precision element that the physical
gather/select cannot name directly: `pto.vsel` rejects packed low-precision
vectors and the VPTO LLVM emitter has no `bf16x2` gather callee.  It is
therefore gathered through a same-size `i32` pointer view (`pto.castptr`) and
an `i32` carrier; the element offset is unchanged because the storage width is
identical, and the final `vbitcast` restores the logical element bits. TF32
uses native typed storage graphs with integer ABI lowering rather than this
pointer-view route. The permanent indexed checker exercises 56 typed TF32
signatures through LLVM emission (14 gather, 14 scatter, 14 expand, and 7 each
for compress and compress_store), alongside default assignment/lowering
coverage.  Direct TF32 pointer views remain a separate verifier limitation.

Every 8-bit storage element has one runtime expand-load graph for a pointer
port and one for an identity-memref port.  The physical gather promotes the
byte to a 16-bit lane, so one b8 mask part is split by contiguous-half
`punpack` into two b16 halves; each half gathers at its bounded prefix and
`vpack` truncates the high byte back into the matching byte half.  The split
carry uses `vusqz(HIGHEST)` plus the broadcast last mask lane.  `vor` merges
the two byte halves and the original root mask selects the passthru lanes.
The same graph is registered for pointer and memref ports because the
IdentityMemRef adapter materializes the memref to the specified pointer before
the fragment is inlined.

The pointer and identity-memref forms are also generated for every non-packed
16/32-bit expand-load element.  MLIR ranked memrefs require a valid scalar
element type, so the packed `!pto.bf16x2` and `!pto.hif8x2` signatures have no
memref variant; their pointer view is the only representable form.


The static all-active `vlds` alternatives are registered in
`expand_load_static.py` using AllActiveMask and explicit read-envelope facts.
"""
from vmipat_framework import VReg as vreg
from vmipat_framework import Mask
from vmipat_framework import Scalar as scalar_type
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from definitions.representations.type_expansion import (LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS,
                            STORAGE_BITS)
from vmipat_framework import AlignedAddress
from vmipat_framework import (ExactMaskedRead, RootMaskedRead, IdentityMemRef, ODSOps,
                              StaticPrefixMask,
                              AllActiveMask, LoadPolicy, NotProvenAllActiveMask,
                              ZeroSplat, NotProvenZeroSplat)


B32_ELEMENTS = (builtin.i32, builtin.si32, builtin.ui32, builtin.f32, builtin.tf32, pto_types.bf16x2)
# TF32 uses its native 32-bit storage graph. The scoped VPTO storage emitter
# preserves its bits through the integer ABI without enabling numeric TF32 ops.
GATHER32_ELEMENTS = (builtin.i32, builtin.si32, builtin.ui32, builtin.f32, builtin.tf32)
# 32-bit storage elements whose physical gather/select cannot name the element
# type directly.  `!pto.bf16x2` is rejected by `pto.vsel` and has no LLVM gather
# callee.  It is a 4-byte element, so an `i32` pointer view keeps the element
# offsets and byte addresses identical and an `i32` carrier makes the whole
# graph physically nameable.  `tf32` is deliberately absent: `pto.castptr`
# rejects a `!pto.ptr<tf32>` input; native TF32 storage graphs need no view.
VIEW32_CARRIER = builtin.i32
VIEW32_GATHER_COUNTS = {
    pto_types.bf16x2: tuple(sorted(LEGAL_ELEMENT_COUNTS)),
}
VIEW32_EXPAND_COUNTS = {
    pto_types.bf16x2: tuple(sorted(LEGAL_ELEMENT_COUNTS)),
}
# 32-bit storage elements whose `pto.vscatter` payload has an LLVM callee.
# `tf32` has no VPTO LLVM `vscatter` callee and `pto.castptr` rejects its
# pointer, so its existing full-width signatures are preserved but remain a
# reported executable-domain gap.  `!pto.bf16x2` has no `vscatter` callee
# either; both its full-width and narrowing-index graphs use the exact same-size
# `i32` destination/value view, which keeps the addresses and written bytes
# unchanged while making the scatter nameable.
SCATTER32_VIEW_ELEMENTS = (pto_types.bf16x2,)
# 16-bit low-precision expand_load: `pto.vgather2` rejects `!pto.hif8x2`, but
# the element is 2 bytes, so an `i16` pointer view keeps the stream offsets and
# byte addresses identical and an `i16` carrier makes the gather/vsel nameable.
VIEW16_EXPAND_ELEMENTS = (pto_types.hif8x2,)
VIEW16_CARRIER = builtin.i16
B16_ELEMENTS = (builtin.i16, builtin.si16, builtin.ui16, builtin.f16, builtin.bf16)
SCATTER_B16_ELEMENTS = B16_ELEMENTS + (pto_types.hif8x2,)


def scatter_b8_elements():
    return tuple(element for element, bits in STORAGE_BITS.items() if bits == 8)
# Native 16-bit gather requires explicitly unsigned offset elements.
GATHER16_INDEX_ELEMENTS = (builtin.ui16,)
GATHER16_PAIRS = tuple((element, element) for element in B16_ELEMENTS)
GATHER8_INDEX_ELEMENTS = (builtin.ui16,)
B8_GATHER_PAIRS = ((builtin.i8, builtin.i16), (builtin.i8, builtin.si16), (builtin.si8, builtin.i16),
                   (builtin.si8, builtin.si16), (builtin.ui8, builtin.ui16))
# Runtime expand_load needs a prefix-index carrier whose element width matches
# the physical `vgather2` offset width.  16-bit results use `i16` indices.
EXPAND32_ELEMENTS = GATHER32_ELEMENTS
EXPAND16_ELEMENTS = B16_ELEMENTS
# The physical `pto.vsqz` verifier rejects low-precision and packed vreg
# element types.  Their bytes are still physically expressible by a same-width
# integer view: `vbitcast` to the carrier, `vsqz`, then (for a register result)
# the matching view back.  A `compress_store` keeps the carrier as the direct
# `vstur` value so the emitter sets the VSQZ `#st=1`/SQZN coupling; the memory
# pointer keeps the original element type, so `addptr` offsets stay element
# offsets and the stored byte count is unchanged.  Multi-chunk register
# `compress` also runs in the integer storage carrier so the cross-part
# placement and merge are bitwise exact for every element type.
COMPRESS_LOW_PRECISION_CARRIERS = {
    builtin.f8E4M3: builtin.i8, builtin.f8E4M3FN: builtin.i8, builtin.f8E4M3FNUZ: builtin.i8,
    builtin.f8E4M3B11FNUZ: builtin.i8, builtin.f8E5M2: builtin.i8, builtin.f8E5M2FNUZ: builtin.i8,
    pto_types.hif8: builtin.i8, pto_types.f8E8M0: builtin.i8,
    pto_types.f4E1M2x2: builtin.i8, pto_types.f4E2M1x2: builtin.i8,
    pto_types.hif8x2: builtin.i16, pto_types.bf16x2: builtin.i32,
}
COMPRESS_NATIVE_ELEMENTS = (builtin.i8, builtin.si8, builtin.ui8, builtin.i16, builtin.si16, builtin.ui16,
                            builtin.f16, builtin.bf16, builtin.i32, builtin.si32, builtin.ui32, builtin.f32,
                            builtin.tf32)
COMPRESS_ELEMENTS = COMPRESS_NATIVE_ELEMENTS + tuple(
    COMPRESS_LOW_PRECISION_CARRIERS)


def _tag(element):
    return str(element).removeprefix("!pto.").replace(".", "_")


def _prefix_mask(pto, bits, active):
    """One physical b<bits> predicate for the first `active` lanes."""
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    if active == PHYSICAL_VREG_BITS // bits:
        return getattr(pto, f"pset_b{bits}")(
            pattern='PAT_ALL', result=mask_type, role="predicateSetup")
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    count = arith.constant(value=NumericAttr(active, builtin.i32),
                         result=builtin.i32, role="scalar")
    return getattr(pto, f"plt_b{bits}")(
        count, mask=mask_type, scalar_out=builtin.i32, role="predicateSetup")[0]


def _bounded_mask(pto, active, user):
    """Intersect `user` with the prefix of `active` physical lanes."""
    bits = user.type.bits
    if active == PHYSICAL_VREG_BITS // bits:
        return user
    tail = _prefix_mask(pto, bits, active)
    all_true = getattr(pto, f"pset_b{bits}")(
        pattern='PAT_ALL', result=user.type, role="predicateSetup")
    return pto.pand(user, tail, all_true, result=user.type,
                    role="predicateSetup")


def _squeeze(pto, value, mask, count, physical, element, physical_type,
             store_coupled=False):
    """Squeeze one full carrier, preserving custom register storage views."""
    carrier_element = COMPRESS_LOW_PRECISION_CARRIERS.get(element, element)
    carrier = physical_type(carrier_element)
    if carrier != physical:
        value = pto.vbitcast(value, result=carrier, role="view")
    squeezed = pto.vsqz(value, mask, result=carrier, role="semantic")
    if carrier != physical and not store_coupled:
        squeezed = pto.vbitcast(squeezed, result=physical, role="view")
    return squeezed


def _reset_ar(pto):
    """Clear the implicit SPR AR carry before an independent store stream.

    ISA `03-vector-load-store.md:720-727`: `vstur` addresses at `base + AR` and
    `POST_UPDATE` advances `AR`; `init_align` is only the SSA residual state.
    Graph liveness preserves this result-free memorySetup effect; its cost
    remains separate from memory writes.
    """
    pto.sprclr(spr="AR", role="memorySetup")


def register(pattern, pto):
    pointer_types = {}


    def pointer(element):
        if element not in pointer_types:
            pointer_types[element] = scalar_type[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)]
        return pointer_types[element]


    def memory_port(element, memref):
        """Source port for one shared physical expand-load graph.

        The IdentityMemRef adapter materializes the memref to the pointer named
        by this specification before the fragment is inlined, so the pattern
        body always sees `source[0]` as a pointer.  Only the matcher port
        changes; the pointer and memref forms share one graph.
        """
        if memref:
            return IdentityMemRef[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)]
        return pointer(element)


    def gather_b32(element, index, count, variant, conditions, merge):
        vector = vreg[count, element, layout_types.contiguous()]
        offsets = vreg[count, index, layout_types.contiguous()]
        predicate = Mask[count, MaskGranularity.B32, layout_types.contiguous()]
        pointer_type = pointer(element)
        carrier = physical_vreg_type(element)

        @pattern("pto.vmi.gather", N=(count,),
                 name=f"indexed_gather_{_tag(element)}_{_tag(index)}_{variant}",
                 where={('source', 'indices', 'mask'): RootMaskedRead(), **conditions})
        def gather(source: pointer_type, indices: offsets, mask: predicate,
                   passthru: vector) -> vector:
            results = []
            for index_part, active, previous in zip(indices, mask, passthru):
                gathered = pto.vgather2_bc(
                    source[0], index_part, active, result=carrier,
                    role="memoryRead")
                results.append(pto.vsel(
                    gathered, previous, active, result=carrier,
                    role="semantic") if merge else gathered)
            return tuple(results)

    def gather_b32_view(element, index, count):
        """Gather packed storage only when native can omit unsupported vsel.

        All logical lanes must be active. The i32 view preserves bytes while
        retaining the native executable domain; unknown masks have no row.
        """
        vector = vreg[count, element, layout_types.contiguous()]
        offsets = vreg[count, index, layout_types.contiguous()]
        predicate = Mask[count, MaskGranularity.B32, layout_types.contiguous()]
        pointer_type = pointer(element)
        viewed_type = pto.ptr(elementType=VIEW32_CARRIER, memorySpace=pto.attrs.address_space.vec)
        carrier = physical_vreg_type(VIEW32_CARRIER)
        result_type = physical_vreg_type(element)

        @pattern("pto.vmi.gather", N=(count,),
                 name=f"indexed_gather_{_tag(element)}_{_tag(index)}",
                 where={('source', 'indices', 'mask'): RootMaskedRead(),
                        "mask": AllActiveMask()})
        def gather(source: pointer_type, indices: offsets, mask: predicate,
                   passthru: vector) -> vector:
            viewed = pto.castptr(source[0], result=viewed_type, role="scalar")
            results = []
            for index_part, active, _ in zip(indices, mask, passthru):
                gathered = pto.vgather2_bc(
                    viewed, index_part, active, result=carrier,
                    role="memoryRead")
                # Native packed results are executable only without vsel.
                results.append(pto.vbitcast(
                    gathered, result=result_type, role="view"))
            return tuple(results)

    def gather_b16(element, index, count, source_element=None, *,
                   all_active=False):
        source_element = element if source_element is None else source_element
        vector = vreg[count, element, layout_types.contiguous()]
        offsets = vreg[count, index, layout_types.contiguous()]
        predicate = Mask[count, MaskGranularity.B16, layout_types.contiguous()]
        pointer_type = pointer(source_element)
        carrier = physical_vreg_type(element)
        suffix = "" if index == builtin.ui16 else f"_{_tag(index)}"

        @pattern("pto.vmi.gather", N=(count,),
                 name=f"indexed_gather_{_tag(source_element)}_to_{_tag(element)}"
                      f"{suffix}_{'all_active' if all_active else 'merge'}",
                 where={('source', 'indices', 'mask'): RootMaskedRead(),
                        "mask": AllActiveMask() if all_active else NotProvenAllActiveMask()})
        def gather(source: pointer_type, indices: offsets, mask: predicate,
                   passthru: vector) -> vector:
            results = []
            for index_part, active, previous in zip(indices, mask, passthru):
                gathered = pto.vgather2(
                    source[0], index_part, active, result=carrier,
                    role="memoryRead")
                results.append(pto.vsel(
                    gathered, previous, active, result=carrier,
                    role="semantic") if not all_active else gathered)
            return tuple(results)

    def register_gathers():
        for element in GATHER32_ELEMENTS:
            for index in (builtin.i32, builtin.ui32):
                for count in sorted(LEGAL_ELEMENT_COUNTS):
                    gather_b32(element, index, count, "all_active",
                               {"mask": AllActiveMask()}, False)
                    gather_b32(element, index, count, "zero",
                               {"mask": NotProvenAllActiveMask(),
                                "passthru": ZeroSplat()}, False)
                    gather_b32(element, index, count, "merge",
                               {"mask": NotProvenAllActiveMask(),
                                "passthru": NotProvenZeroSplat()}, True)
        for element, counts in VIEW32_GATHER_COUNTS.items():
            for index in (builtin.i32, builtin.ui32):
                for count in counts:
                    gather_b32_view(element, index, count)

        for source_element, result_element in GATHER16_PAIRS:
            for index in GATHER16_INDEX_ELEMENTS:
                for count in sorted(LEGAL_ELEMENT_COUNTS):
                    gather_b16(result_element, index, count, source_element)
                    gather_b16(result_element, index, count, source_element,
                               all_active=True)

        for source_element, result_element in B8_GATHER_PAIRS:
            for index in GATHER8_INDEX_ELEMENTS:
                for count in sorted(LEGAL_ELEMENT_COUNTS):
                    gather_b16(result_element, index, count, source_element)
                    gather_b16(result_element, index, count, source_element,
                               all_active=True)


    register_gathers()

    def scatter_direct(element, index, count, granularity):
        vector = vreg[count, element, layout_types.contiguous()]
        offsets = vreg[count, index, layout_types.contiguous()]
        predicate = Mask[count, granularity, layout_types.contiguous()]
        destination = pointer(element)
        lanes = PHYSICAL_VREG_BITS // STORAGE_BITS[element]

        @pattern("pto.vmi.scatter", N=(count,),
                 name=f"indexed_scatter_{_tag(element)}_{_tag(index)}")
        def scatter(value: vector, dst: destination, indices: offsets,
                     mask: predicate) -> ():
            for index, (data, offset, active) in enumerate(
                    zip(value, indices, mask)):
                live = min(lanes, count - index * lanes)
                active = _bounded_mask(pto, live, active)
                pto.vscatter(data, dst[0], offset, active,
                             role="memoryWrite")
            return ()

    def scatter_b32_view(element, index, count):
        """Scatter a packed 4-byte element through an exact same-size `i32` view.

        `!pto.bf16x2` has no VPTO LLVM `vscatter` callee, so the destination
        pointer and the value are viewed as `i32`.  The storage width is the
        same 4 bytes, so element offsets and byte addresses are unchanged and
        the written bytes are bit-identical.  The index is already the physical
        32-bit offset carrier, so no widening is needed here.
        """
        vector = vreg[count, element, layout_types.contiguous()]
        offsets = vreg[count, index, layout_types.contiguous()]
        predicate = Mask[count, MaskGranularity.B32, layout_types.contiguous()]
        destination = pointer(element)
        lanes = PHYSICAL_VREG_BITS // STORAGE_BITS[element]
        carrier = physical_vreg_type(VIEW32_CARRIER)
        viewed_type = pto.ptr(elementType=VIEW32_CARRIER, memorySpace=pto.attrs.address_space.vec)

        @pattern("pto.vmi.scatter", N=(count,),
                 name=f"indexed_scatter_{_tag(element)}_{_tag(index)}")
        def scatter(value: vector, dst: destination, indices: offsets,
                     mask: predicate) -> ():
            viewed = pto.castptr(dst[0], result=viewed_type, role="scalar")
            for part, (data, offset, active) in enumerate(
                    zip(value, indices, mask)):
                live = min(lanes, count - part * lanes)
                active = _bounded_mask(pto, live, active)
                raw = pto.vbitcast(data, result=carrier, role="view")
                pto.vscatter(raw, viewed, offset, active, role="memoryWrite")
            return ()

    def scatter_b8(element, index, count):
        vector = vreg[count, element, layout_types.contiguous()]
        offsets = vreg[count, index, layout_types.contiguous()]
        predicate = Mask[count, MaskGranularity.B8, layout_types.contiguous()]
        destination = pointer(element)
        carrier = physical_vreg_type(element)
        byte_carrier = physical_vreg_type(builtin.ui8)
        half_carrier = physical_vreg_type(builtin.ui16)
        request_mask = pto.mask(granularity=MaskGranularity.B16)

        @pattern("pto.vmi.scatter", N=(count,),
                 name=f"indexed_scatter_{_tag(element)}_{_tag(index)}")
        def scatter(value: vector, dst: destination, indices: offsets,
                     mask: predicate) -> ():
            requests = []
            for request in range(len(indices)):
                source_index, part = divmod(request, 2)
                data = value[source_index]
                if data.type != byte_carrier:
                    data = pto.vbitcast(data, result=byte_carrier, role="view")
                arith = ODSOps(pto.graph, pto.schemas, "arith")
                unpack = pto.vzunpack(
                    data,
                    arith.constant(value=NumericAttr(part, builtin.index),
                                 result=builtin.index, role="scalar"),
                    result=half_carrier, role="unpack")
                if unpack.type != carrier:
                    unpack = pto.vbitcast(unpack, result=carrier, role="view")
                requests.append(unpack)
            request_masks = [
                pto.punpack(mask[request // 2],
                            part='LOWER' if request % 2 == 0 else 'HIGHER',
                            result=request_mask, role="unpack")
                for request in range(len(indices))
            ]
            for request, (data, offset, active) in enumerate(
                    zip(requests, indices, request_masks)):
                live = min(128, count - request * 128)
                active = _bounded_mask(pto, live, active)
                pto.vscatter(data, dst[0], offset, active,
                             role="memoryWrite")
            return ()

    def register_scatters():
        for element in B32_ELEMENTS:
            for index in (builtin.i32, builtin.ui32):
                for count in sorted(LEGAL_ELEMENT_COUNTS):
                    register_b32_scatter(element, index, count)
        for element in SCATTER_B16_ELEMENTS:
            for index in (builtin.i16, builtin.ui16):
                for count in sorted(LEGAL_ELEMENT_COUNTS):
                    scatter_direct(element, index, count, MaskGranularity.B16)

        for element in scatter_b8_elements():
            for index in (builtin.i16, builtin.ui16):
                for count in sorted(LEGAL_ELEMENT_COUNTS):
                    scatter_b8(element, index, count)

    def register_b32_scatter(element, index, count):
        if element in SCATTER32_VIEW_ELEMENTS:
            scatter_b32_view(element, index, count)
        else:
            scatter_direct(element, index, count, MaskGranularity.B32)


    register_scatters()

    def expand_load_runtime(element, name, conditions):
        # Native runtime-mask contract: one full 32-bit pointer chunk.
        vector = vreg[64, element, layout_types.contiguous()]
        predicate = Mask[64, MaskGranularity.B32, layout_types.contiguous()]
        pointer = pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)
        source_type = scalar_type[pointer]
        carrier = physical_vreg_type(element)
        indices_type = pto.vreg(elementCount=64, elementType=builtin.i32)

        @pattern("pto.vmi.expand_load", N=(64,),
                 name=f"indexed_expand_load_{_tag(element)}{name}",
                 where={('source', 'offset', 'mask'): ExactMaskedRead(), **conditions})
        def expand_load(source: source_type, offset: scalar_type[(builtin.index, builtin.i32, builtin.i64)],
                        mask: predicate, passthru: vector) -> vector:
            base = pto.addptr(source[0], offset[0], result=pointer, role="scalar")
            seed = pto.pset_b32(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B32),
                               role="predicateSetup")
            zero = pto.constant(value=NumericAttr(0, builtin.i32), result=builtin.i32, role="scalar")
            zero_vector = pto.vdup(zero, seed, result=indices_type, role="predicateSetup")
            indices = pto.vusqz(zero_vector, mask[0], result=indices_type, role="semantic")
            gathered = pto.vgather2_bc(base, indices, mask[0], result=carrier, role="memoryRead")
            return (pto.vsel(gathered, passthru[0], mask[0], result=carrier, role="semantic"),)

    for element in EXPAND32_ELEMENTS:
        expand_load_runtime(element, "", {"mask": NotProvenAllActiveMask()})
        expand_load_runtime(element, "_strict", {"mask": AllActiveMask(),
                                                 ('source', 'offset'): (AlignedAddress("source", "offset", bytes=32,
                                                     negate=True), LoadPolicy("error"))})

    def compress(element, count):
        vector = vreg[count, element, layout_types.contiguous()]
        predicate = Mask[count, MaskGranularity(STORAGE_BITS[element]), layout_types.contiguous()]
        physical = physical_vreg_type(element)

        @pattern("pto.vmi.compress", N=(count,),
                 name=f"indexed_compress_{_tag(element)}")
        def compress(source: vector, mask: predicate) -> vector:
            return (_squeeze(pto, source[0], mask[0], count, physical,
                             element, physical_vreg_type),)

    def compress_store(element, count):
        vector = vreg[count, element, layout_types.contiguous()]
        predicate = Mask[count, MaskGranularity(STORAGE_BITS[element]), layout_types.contiguous()]
        destination = pointer(element)
        physical = physical_vreg_type(element)

        @pattern("pto.vmi.compress_store", N=(count,),
                 name=f"indexed_compress_store_{_tag(element)}")
        def compress_store(value: vector, dst: destination,
                           offset: scalar_type[(builtin.index, builtin.i32, builtin.i64)],
                           mask: predicate) -> pointer(element):
            base = pto.addptr(dst[0], offset[0], result=dst[0].type, role="scalar")
            _reset_ar(pto)
            squeezed = _squeeze(pto, value[0], mask[0], count, physical,
                                element, physical_vreg_type, store_coupled=True)
            align = pto.init_align(result=pto.align, role="memorySetup")
            align = pto.vstur(align, squeezed, base, mode="POST_UPDATE",
                              align_out=pto.align, role="memoryWrite")
            # The position after the store is only known at runtime (SQZN). Keep
            # it as a pto.align_next pseudo op: the stateful stream fusion pass
            # resolves it into a chain link, a materialized addptr, or a flush.
            return (pto.align_next(align, base, next=dst[0].type, role="scalar"),)

    def masked_prefix_store(element, count):
        vector = vreg[count, element, layout_types.contiguous()]
        predicate = Mask[count, MaskGranularity(STORAGE_BITS[element]), layout_types.contiguous()]
        destination = pointer(element)
        lanes_per_part = PHYSICAL_VREG_BITS // STORAGE_BITS[element]

        @pattern("pto.vmi.masked_store", N=(count,),
                 name=f"indexed_masked_prefix_store_{_tag(element)}",
                 where={("destination", "offset"): AlignedAddress("destination", "offset",
                                                                 bytes=32, negate=True),
                        "mask": StaticPrefixMask()})
        def masked_store(value: vector, dst: destination,
                         offset: scalar_type[(builtin.index, builtin.i32, builtin.i64)], mask: predicate) -> ():
            # A create_mask prefix activates lanes [0, k), so the low k lanes are
            # already the contiguous prefix: nothing needs compaction. The length
            # comes from the mask producer, so one registration serves every
            # constant k; a part the prefix does not reach gets a zero advance,
            # which the model treats as a no-op.
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            lanes = arith.constant(value=NumericAttr(lanes_per_part, builtin.i32),
                                   result=builtin.i32, role="scalar")
            zero = arith.constant(value=NumericAttr(0, builtin.i32), result=builtin.i32, role="scalar")
            remaining = pto.mask_count(mask[0])
            base = pto.addptr(dst[0], offset[0], result=dst[0].type, role="scalar")
            align = pto.init_align(result=pto.align, role="memorySetup")
            advanced = base
            for index, data in enumerate(value):
                capped = arith.minsi(remaining, lanes, result=builtin.i32, role="scalar")
                advance = arith.maxsi(capped, zero, result=builtin.i32, role="scalar")
                align, advanced = pto.vstus(align, advance, data, advanced,
                                            align_out=pto.align, base_out=base.type,
                                            role="memoryWrite")
                if index + 1 < len(value):
                    remaining = arith.subi(remaining, lanes, result=builtin.i32, role="scalar")
            pto.vstas(align, advanced, zero, role="memoryWrite")
            return ()

    # The native contract is one full contiguous carrier. Custom storage
    # views are supported for register compression, not for pointer stores.
    for element in COMPRESS_ELEMENTS:
        compress(element, PHYSICAL_VREG_BITS // STORAGE_BITS[element])
    for element in COMPRESS_NATIVE_ELEMENTS:
        compress_store(element, PHYSICAL_VREG_BITS // STORAGE_BITS[element])
        for count in sorted(LEGAL_ELEMENT_COUNTS):
            masked_prefix_store(element, count)
