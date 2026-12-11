# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared physical helpers for the f32 division graphs.

The helpers only create explicit SSA nodes through the generator's ``pto``
surface.  They never choose a software algorithm from a root attribute and
they never create a software pseudo-node.
"""
from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin


def vector_type(value, element):
    """Return the same physical vector shape with a different element type."""
    return pto_types.vreg(elementCount=value.type.count, elementType=element)


def scalar_constant(pto, text, scalar_type):
    """Emit a typed scalar literal node with the scalar cost role."""
    return pto.constant(value=NumericAttr(text, scalar_type),
                        result=scalar_type, role="scalar")


def integer_constant(pto, value, scalar_type):
    """Emit an integer scalar literal."""
    if type(value) is not int:
        raise ValueError(f"integer literal required, got {value!r}")
    return scalar_constant(pto, value, scalar_type)


def broadcast(pto, reference, scalar_type, scalar):
    """Broadcast a scalar SSA value to the physical lanes of ``reference``.

    ``pto.vbr`` is a real vector instruction.  It is marked ``semantic`` and is
    counted by ``Graph.cost``; only the scalar literal producer is ``scalar``.
    """
    return pto.vbr(scalar, result=vector_type(reference, scalar_type),
                   role="semantic")


def broadcast_integer(pto, reference, value, scalar_type):
    """Emit an integer literal and broadcast it across ``reference`` lanes.

    ``pto.constant`` only accepts MLIR's signless integer carriers, so a
    ``ui32``/``si32`` vector element is fed by a signless ``i32`` scalar.  The
    ``vbr`` result keeps the vector element type; the VPTO scalar
    compatibility rule accepts the signless carrier for both signednesses.
    """
    scalar = integer_constant(pto, value, builtin.i32)
    return broadcast(pto, reference, scalar_type, scalar)


def bitcast(pto, value, element):
    """Emit the physical view node for a bit-preserving element change."""
    return pto.vbitcast(value, result=vector_type(value, element), role="view")


def all_active_mask(pto, bits=32):
    """Emit one predicate setup node for all physical lanes."""
    setup = getattr(pto, f"pset_b{bits}")
    return setup(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                 role="predicateSetup")
