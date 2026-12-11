# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mainline vector splats and dense mask constants.

Vector constants use a typed scalar and one vdup per physical part.  Non-splat
vectors and FP8 scalar duplication have no executable mainline lowering.
Mask constants use predicate runs for both splats and non-splats. Their native
domain requires granularity * lane_stride <= 32.
"""
from vmipat_framework import VReg
from vmipat_framework import Mask

from framework.model.spec_types import pto as pto_types, MaskGranularity, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

from definitions.representations.arity_contract import physical_parts_mask, layout_fields
from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.patterns.create_group_mask import mask_windows
from definitions.patterns.reductions import COUNTS, _prefix, _range_mask, source_windows
from definitions.representations.type_expansion import STORAGE_BITS
from vmipat_framework import (AttrElement, DenseBoolSplat, DensePrefix, DenseCombine,
                              DenseNonSplat, DenseSplat, Graph, Mask, ODSOps, VReg)

# The executable scalar-vdup domain is narrower than raw-bit storage support.
EXECUTABLE_ELEMENTS = frozenset((
    builtin.f16, builtin.bf16, builtin.f32, builtin.i8, builtin.si8, builtin.ui8,
    builtin.i16, builtin.si16, builtin.ui16, builtin.i32, builtin.si32, builtin.ui32,
))

BLOCKED_ELEMENT_REASONS = {
    **{element: "mainline vdup rejects FP8 result element mask granularity"
       for element in STORAGE_BITS if element.kind == "float" and element.width == 8},
    builtin.tf32: ("APFloat semFloatTF32 bitcastToAPInt() is 19 bits while the "
             "physical tf32 storage carrier is 32 bits; no contract-approved "
             "19-to-32-bit storage encoding exists"),
    **{
        element: ("nonbuiltin element parses as DenseStringElementsAttr "
                  "(string splat), so there is no per-lane raw-byte contract")
        for element in STORAGE_BITS if element.kind == "ods"
    },
}

if set(BLOCKED_ELEMENT_REASONS) | EXECUTABLE_ELEMENTS != set(STORAGE_BITS):
    raise ValueError("constant element classification does not partition STORAGE_BITS")


def _register_splat_vector(pattern, vreg, pto, count, element, bits, layout, suffix):
    result = vreg[count, element, layout]
    physical = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=element)
    scalar_type = element if element in (builtin.f16, builtin.bf16, builtin.f32) else builtin.signless[bits]
    windows = source_windows(count, bits, layout)
    slug = str(element).removeprefix("!pto.")

    @pattern("pto.vmi.constant", N=(count,),
             name=f"constant_{slug}_{suffix}_splat",
             attribute_conditions={"value": DenseSplat()})
    def lower() -> result:
        # Signed/unsigned vregs accept a signless scalar of the same width.
        # Floats retain their exact typed attribute, including negative zero.
        arith = ODSOps(pto.graph, pto.schemas, "arith")
        value = arith.constant(value=AttrElement("value", 0, scalar_type),
                               result=scalar_type, role="scalar")
        parts = []
        for _ in windows:
            active = getattr(pto, f"pset_b{bits}")(
                pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                role="predicateSetup")
            parts.append(pto.vdup(value, active, result=physical, role="semantic"))
        return tuple(parts)


def _register_mask(pattern, mask_type, pto, count, bits, layout, suffix):
    result = mask_type[count, MaskGranularity(bits), layout]
    width, windows = mask_windows(count, bits, layout)

    @pattern("pto.vmi.constant_mask", N=(count,), name=f"constant_mask_b{bits}_{suffix}",
             attribute_conditions={"value": DenseNonSplat()})
    def lower() -> result:
        values = pto.graph().resolved_attribute("value")
        if values is not None:
            return constant_mask_values(pto, values, count, bits, layout)
        templates = _mask_run_templates(pto, width)
        outputs = []
        for window in windows:
            lanes = [-1] * (PHYSICAL_VREG_BITS // width)
            for logical, lane in window:
                lanes[lane] = logical
            output = _prefix(pto, width, 0)
            pto.graph().bind_dense_runs(output, "value", lanes, templates)
            outputs.append(output)
        return tuple(outputs)


def _mask_run_templates(pto, width):
    # Cache by schema identity: a process uses one schema catalog.
    key = (id(pto.schemas), width)
    if key not in _MASK_RUN_TEMPLATES:
        _MASK_RUN_TEMPLATES[key] = (pto.schemas, _build_mask_run_templates(pto.schemas, width))
    return _MASK_RUN_TEMPLATES[key][1]


_MASK_RUN_TEMPLATES = {}


def _build_mask_run_templates(schemas, width):
    mask_type = pto_types.mask(granularity=MaskGranularity(width))
    functions = []
    for count in range(PHYSICAL_VREG_BITS // width + 1):
        graph = Graph(schemas, ())
        output = _prefix(ODSOps(graph, schemas), width, count)
        graph.finish((output,), (mask_type,))
        functions.append((DensePrefix(count), graph))
    graph = Graph(schemas, (mask_type,) * 3)
    ops = ODSOps(graph, schemas)
    end, begin, active = graph.inputs
    inverse = ops.pnot(begin, active, result=mask_type, role="predicateSetup")
    output = ops.pand(end, inverse, active, result=mask_type, role="predicateSetup")
    graph.finish((output,), (mask_type,))
    functions.append((DenseCombine.INTERVAL, graph))
    graph = Graph(schemas, (mask_type,) * 3)
    ops = ODSOps(graph, schemas)
    output = ops.por(*graph.inputs, result=mask_type, role="predicateSetup")
    graph.finish((output,), (mask_type,))
    functions.append((DenseCombine.UNION, graph))
    return tuple(functions)


def _true_runs(lanes):
    """Return ordered, disjoint half-open intervals of active physical lanes."""
    runs = []
    for lane in lanes:
        if runs and runs[-1][1] == lane:
            runs[-1] = (runs[-1][0], lane + 1)
        else:
            runs.append((lane, lane + 1))
    return runs


def constant_mask_values(pto, values, count, bits, layout):
    """Build the native predicate graph for a resolved logical i1 payload.

    The native dense-run binding clones the same prefix/interval/union graphs
    when the payload is available only during compilation.
    """
    if len(values) != count or any(not isinstance(value, bool) for value in values):
        raise ValueError("constant mask needs exactly count boolean values")
    width, windows = mask_windows(count, bits, layout)
    outputs = []
    for window in windows:
        runs = _true_runs(sorted(lane for logical, lane in window if values[logical]))
        if not runs or len(runs) == 1 and runs[0][0] == 0:
            outputs.append(_prefix(pto, width, runs[0][1] if runs else 0))
            continue
        active = _prefix(pto, width, PHYSICAL_VREG_BITS // width)
        packet = None
        for begin, end in runs:
            part = _range_mask(pto, width, begin, end,
                               role="predicateSetup", all_mask=active)
            packet = part if packet is None else pto.por(
                packet, part, active, result=part.type, role="predicateSetup")
        outputs.append(packet)
    return tuple(outputs)


def _register_splat_mask(pattern, mask_type, pto, count, bits, layout, suffix, value):
    result = mask_type[count, MaskGranularity(bits), layout]

    @pattern("pto.vmi.constant_mask", N=(count,),
             name=f"constant_mask_b{bits}_{suffix}_splat_{str(value).lower()}",
             attribute_conditions={"value": DenseBoolSplat(value)})
    def lower() -> result:
        return constant_mask_values(pto, (value,) * count, count, bits, layout)


def register(pattern, pto):
    elements = tuple((element, bits) for element, bits in STORAGE_BITS.items()
                     if element in EXECUTABLE_ELEMENTS)
    for count in COUNTS:
        # Splat values are identical in every occupied lane, including sparse
        # layouts and no-slots group aliases.
        for layout, suffix in layouts_with_compact_groups(count):
            for element, bits in elements:
                _register_splat_vector(pattern, VReg, pto, count, element,
                                       bits, layout, suffix)
        # constant_mask is a pure mask carrier, so the same compact no-slots
        # alias is legal here: mask_windows already places each logical bit at
        # the declared carrier position, including the residual stride.
        _register_constant_masks(pattern, Mask, pto, count)


def _register_constant_masks(pattern, mask_type, pto, count):
    for layout, suffix in layouts_with_compact_groups(count):
        for bits in (8, 16, 32):
            # Native constant-mask materialization cannot represent b64/b128.
            # This gate applies equally to splat and non-splat payloads.
            if bits * layout_fields(layout)[2] > 32:
                continue
            try:
                physical_parts_mask(count, MaskGranularity(bits), layout)
            except ValueError:
                continue
            if count > 1:
                _register_mask(pattern, mask_type, pto, count, bits, layout, suffix)
            for value in (False, True):
                _register_splat_mask(pattern, mask_type, pto, count, bits, layout, suffix, value)
