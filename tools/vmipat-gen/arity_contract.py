#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""One arity expression evaluated in Python and emitted into PTOIR C++."""

import re
from dataclasses import dataclass
from functools import lru_cache

from type_expansion import LEGAL_ELEMENT_COUNTS, PHYSICAL_VREG_BITS


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple

    def evaluate(self, values):
        if self.op == "var":
            return values[self.args[0]]
        if self.op == "lit":
            return self.args[0]
        args = tuple(arg.evaluate(values) for arg in self.args)
        binary = {
            "add": lambda a, b: a + b,
            "sub": lambda a, b: a - b,
            "mul": lambda a, b: a * b,
            "div": lambda a, b: a // b,
            "mod": lambda a, b: a % b,
            "min": min,
            "max": max,
            "ceil": lambda a, b: (a + b - 1) // b,
        }
        operation = binary.get(self.op)
        if operation is None:
            raise ValueError(f"unknown arity expression: {self.op}")
        return operation(*args)

    def cpp(self):
        if self.op == "var":
            return self.args[0]
        if self.op == "lit":
            return f"int64_t{{{self.args[0]}}}"
        args = [arg.cpp() for arg in self.args]
        infix = {"add": "+", "sub": "-", "mul": "*", "div": "/", "mod": "%"}
        if self.op in infix:
            return f"({args[0]} {infix[self.op]} {args[1]})"
        if self.op in ("min", "max"):
            return f"std::{self.op}({args[0]}, {args[1]})"
        if self.op == "ceil":
            return f"divideCeilNonNegative({args[0]}, {args[1]})"
        raise ValueError(f"unknown arity expression: {self.op}")


def var(name):
    return Expr("var", (name,))


def lit(value):
    return Expr("lit", (value,))


def expr(op, *args):
    return Expr(op, args)


COUNT, FACTOR, BLOCK, PART = (var(name) for name in ("count", "factor", "block", "part"))
LANES, STRIDE = var("lanes"), var("stride")
WHOLE_BLOCK = expr("mul", FACTOR, BLOCK)
VCG_BLOCKS_PER_PART = 8
LEGAL_STRIDES = (1, 2, 4)
LEGAL_GROUPS = (1, 2, 4, 8)
LEGAL_SLOTS = (0, 1, 8)
LEGAL_SPLITS = (2, 4)
BLOCK_ELEMS = expr("div", LANES, lit(VCG_BLOCKS_PER_PART))
PART_LANES = expr(
    "add",
    expr("mul", expr("div", COUNT, WHOLE_BLOCK), BLOCK),
    expr("max", lit(0), expr("min", BLOCK, expr("sub", expr("mod", COUNT, WHOLE_BLOCK), expr("mul", PART, BLOCK)))),
)
OCCUPIED = expr("max", lit(0), expr("add", expr("mul", expr("sub", var("logicalLanes"), lit(1)), STRIDE), lit(1)))
PART_ARITY = expr("ceil", var("occupiedLanes"), LANES)
SLOT_ARITY = expr("ceil", var("numGroups"), var("slots"))


# Results are immutable; bounded caches reuse the finite layout/type domain.
@lru_cache(maxsize=4096)
def parse_layout(layout):
    """Read assigned VMI layout fields used by both data and masks."""
    fields = [field.strip() for field in layout.split(",")]
    head = fields.pop(0)
    values = {}
    if head == "contiguous":
        kind, factor = "contiguous", 1
    else:
        match = re.fullmatch(r"(deinterleaved|block_deinterleaved|num_groups)\s*=\s*(\d+)", head)
        if not match:
            raise ValueError(f"unsupported VMI layout: {layout}")
        kind, factor = match.group(1), int(match.group(2))
    for field in fields:
        match = re.fullmatch(r"(slots|lane_stride)\s*=\s*(\d+)", field)
        if not match or match.group(1) in values:
            raise ValueError(f"unsupported VMI layout field: {field}")
        values[match.group(1)] = int(match.group(2))
    stride, slots = values.get("lane_stride", 1), values.get("slots", 0)
    allowed_fields = {"slots", "lane_stride"} if kind == "num_groups" else {"lane_stride"}
    if kind == "block_deinterleaved":
        allowed_fields = set()
    if not values.keys() <= allowed_fields:
        raise ValueError(f"invalid VMI layout fields: {layout}")
    if stride <= 0 or (kind in ("deinterleaved", "block_deinterleaved") and factor not in LEGAL_SPLITS):
        raise ValueError(f"invalid VMI layout: {layout}")
    if kind == "num_groups" and factor <= 0:
        raise ValueError(f"invalid group VMI layout: {layout}")
    return kind, factor, stride, slots


@lru_cache(maxsize=4096)
def validate_layout_domain(count, layout):
    """Validate type layout axes, independently of operation attributes."""
    if count not in LEGAL_ELEMENT_COUNTS:
        raise ValueError("VMI layout count is outside the legal element-count domain")
    kind, factor, stride, slots = parse_layout(layout)
    if stride not in LEGAL_STRIDES:
        raise ValueError("VMI layout lane stride must be 1, 2 or 4")
    if kind == "num_groups":
        if factor not in LEGAL_GROUPS or factor != count:
            raise ValueError("VMI layout num_groups must equal count and be 1, 2, 4 or 8")
        explicit_slots = any(field.strip().startswith("slots") for field in layout.split(",")[1:])
        if slots not in LEGAL_SLOTS or (explicit_slots and slots == 0):
            raise ValueError("VMI group layout slots must be absent, 1 or 8")
    elif kind in ("deinterleaved", "block_deinterleaved") and factor not in LEGAL_SPLITS:
        raise ValueError("VMI dense split factor must be 2 or 4")
    return kind, factor, stride, slots


def block_elems(lanes, kind):
    """Physical lanes in one block of a block-deinterleaved layout."""
    if kind != "block_deinterleaved":
        return 1
    if lanes <= 0 or lanes % VCG_BLOCKS_PER_PART != 0:
        raise ValueError("block layout needs a positive lane capacity divisible by eight")
    return BLOCK_ELEMS.evaluate({"lanes": lanes})


@lru_cache(maxsize=4096)
def physical_arity(count, lanes, layout, *, mask=False):
    if count <= 0 or lanes <= 0:
        raise ValueError("VMI arity requires positive count and physical lane capacity")
    kind, factor, stride, slots = validate_layout_domain(count, layout)
    if kind == "num_groups" and slots:
        return SLOT_ARITY.evaluate({"numGroups": factor, "slots": slots})
    factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    block = block_elems(lanes, kind)
    stride = 1 if mask or kind in ("block_deinterleaved", "num_groups") else stride
    total = 0
    for part in range(factor):
        env = {"count": count, "factor": factor, "block": block, "part": part, "lanes": lanes, "stride": stride}
        env["logicalLanes"] = PART_LANES.evaluate(env)
        env["occupiedLanes"] = OCCUPIED.evaluate(env)
        total += PART_ARITY.evaluate(env)
    return total


def physical_parts_vreg(count, element, layout, storage_bits):
    width = storage_bits[element]
    lanes = PHYSICAL_VREG_BITS // width
    arity = physical_arity(count, lanes, layout)
    return tuple(f"!pto.vreg<{lanes}x{element}>" for _ in range(arity))


MASK_VIRTUAL_BITS = expr("mul", var("bits"), var("stride"))
MASK_CARRIER_BITS = expr("min", MASK_VIRTUAL_BITS, lit(32))
MASK_RESIDUAL_STRIDE = expr("div", MASK_VIRTUAL_BITS, MASK_CARRIER_BITS)


@dataclass(frozen=True)
class MaskCarrier:
    bits: int
    residual_stride: int
    logical_capacity: int


@lru_cache(maxsize=4096)
def mask_carrier(granularity, layout):
    bits = {"b8": 8, "b16": 16, "b32": 32}[granularity]
    kind, _, stride, slots = parse_layout(layout)
    if stride not in LEGAL_STRIDES:
        raise ValueError("mask lane stride must be 1, 2 or 4")
    values = {"bits": bits, "stride": stride}
    physical = MASK_CARRIER_BITS.evaluate(values)
    residual = MASK_RESIDUAL_STRIDE.evaluate(values)
    return MaskCarrier(physical, residual, PHYSICAL_VREG_BITS // (physical * residual))


@lru_cache(maxsize=4096)
def physical_parts_mask(count, granularity, layout):
    carrier = mask_carrier(granularity, layout)
    arity = physical_arity(count, carrier.logical_capacity, layout, mask=True)
    return tuple(f"!pto.mask<b{carrier.bits}>" for _ in range(arity))


@lru_cache(maxsize=4096)
def mask_windows(count, granularity, layout):
    """Logical lane and physical predicate lane pairs in each carrier."""
    carrier = mask_carrier(granularity, layout)
    parts = physical_parts_mask(count, granularity, layout)
    kind, factor, _, slots = parse_layout(layout)
    windows = [[] for _ in parts]
    if kind == "num_groups" and slots:
        for logical in range(count):
            windows[logical // slots].append((logical, logical % slots * carrier.residual_stride))
        return tuple(tuple(window) for window in windows)
    factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    block = block_elems(carrier.logical_capacity, kind)
    offset = 0
    for part in range(factor):
        env = {"count": count, "factor": factor, "block": block, "part": part}
        logical_lanes = PART_LANES.evaluate(env)
        for local in range(logical_lanes):
            logical = (local // block * factor + part) * block + local % block
            chunk, lane = divmod(local, carrier.logical_capacity)
            windows[offset + chunk].append((logical, lane * carrier.residual_stride))
        offset += (logical_lanes + carrier.logical_capacity - 1) // carrier.logical_capacity
    if offset != len(parts):
        raise ValueError("mask windows disagree with physical arity")
    return tuple(tuple(window) for window in windows)


@lru_cache(maxsize=4096)
def data_windows(count, bits, layout):
    """Logical lane and physical *data* lane pairs in each data part.

    This is the data-side counterpart of :func:`mask_windows`: it mirrors the
    assigned-layout placement used by ``mapLogicalLaneToPhysical`` for a
    ``VMIVRegType``.  In particular, a ``num_groups`` value without explicit
    slots keeps logical lane ``i`` at compact physical lane ``i`` and ignores
    the ``lane_stride`` spelling, while its predicate carrier can still use a
    wider granularity or a residual stride.  A masked graph must map the
    predicate onto these data positions, not onto the carrier positions.
    """
    kind, factor, stride, slots = parse_layout(layout)
    lanes = PHYSICAL_VREG_BITS // bits
    arity = physical_arity(count, lanes, layout)
    windows = [[] for _ in range(arity)]
    if kind == "num_groups" and slots:
        for logical in range(count):
            windows[logical // slots].append((logical, logical % slots * stride))
        return tuple(tuple(window) for window in windows)
    factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    block = block_elems(lanes, kind)
    physical_stride = stride if kind in ("contiguous", "deinterleaved") else 1
    offset = 0
    for part in range(factor):
        full, remainder = divmod(count, block * factor)
        logical_lanes = full * block + min(block, max(0, remainder - part * block))
        for local in range(logical_lanes):
            logical = (local // block * factor + part) * block + local % block
            chunk, lane = divmod(local * physical_stride, lanes)
            windows[offset + chunk].append((logical, lane))
        offset += (logical_lanes * physical_stride + lanes - 1) // lanes
    if offset != arity:
        raise ValueError("data windows disagree with physical arity")
    return tuple(tuple(window) for window in windows)


LICENSE = """// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
"""


def _render_block_elems_cpp():
    return f"""mlir::FailureOr<int64_t> mlir::pto::getVMILayoutBlockElems(mlir::Type type) {{
  FailureOr<VMILayoutAttr> layout = getAssignedVMILayout(type);
  if (failed(layout)) {{
    return failure();
  }}
  if (!(*layout).isBlockDeinterleaved()) {{
    return {lit(1).cpp()};
  }}
  FailureOr<int64_t> laneCapacity = getPhysicalLanesPerPart(type);
  if (failed(laneCapacity) || *laneCapacity <= 0 ||
      *laneCapacity % {lit(VCG_BLOCKS_PER_PART).cpp()} != 0) {{
    return failure();
  }}
  int64_t lanes = *laneCapacity;
  return {BLOCK_ELEMS.cpp()};
}}
"""


def _cpp_outside(name, values):
    return " && ".join(f"{name} != {value}" for value in sorted(values))


def _render_domain_guard_cpp():
    """Reject unsupported axes before any arity arithmetic or early return."""
    return f"""  int64_t layoutStride = (*layout).getLaneStride();
  int64_t layoutFactor = (*layout).getFactor();
  int64_t layoutSlots = (*layout).getSlots();
  if (({_cpp_outside("count", LEGAL_ELEMENT_COUNTS)}) ||
      ({_cpp_outside("layoutStride", LEGAL_STRIDES)}) || lanes <= 0) {{
    return failure();
  }}
  if ((*layout).isGroupSlots() &&
      (({_cpp_outside("layoutFactor", LEGAL_GROUPS)}) ||
       layoutFactor != count ||
       ({_cpp_outside("layoutSlots", LEGAL_SLOTS)}))) {{
    return failure();
  }}
  if (((*layout).isDenseSplit() || (*layout).isBlockDeinterleaved()) &&
      ({_cpp_outside("layoutFactor", LEGAL_SPLITS)})) {{
    return failure();
  }}
"""


def _render_mask_cpp():
    """Compile the same expression nodes that Python evaluates above."""
    return (
        LICENSE
        + f"""
// Generated by tools/vmipat-gen/arity_contract.py. Do not edit.
mlir::FailureOr<int64_t> mlir::pto::getVMIMaskPhysicalBitWidth(mlir::pto::VMIMaskType type) {{
  int64_t bits = getMaskGranularityBitWidth(type.getGranularity());
  VMILayoutAttr layout = type.getLayoutAttr();
  int64_t stride = layout && layout.hasLaneStride() ? layout.getLaneStride() : 1;
  if (bits == 0 || (stride != 1 && stride != 2 && stride != 4)) {{
    return failure();
  }}
  return {MASK_CARRIER_BITS.cpp()};
}}

mlir::FailureOr<int64_t> mlir::pto::getVMIMaskResidualLaneStride(mlir::pto::VMIMaskType type) {{
  int64_t bits = getMaskGranularityBitWidth(type.getGranularity());
  VMILayoutAttr layout = type.getLayoutAttr();
  int64_t stride = layout && layout.hasLaneStride() ? layout.getLaneStride() : 1;
  if (bits == 0 || (stride != 1 && stride != 2 && stride != 4)) {{
    return failure();
  }}
  return {MASK_RESIDUAL_STRIDE.cpp()};
}}

"""
    )


def _render_arity_cpp():
    return f"""{_render_block_elems_cpp()}
mlir::FailureOr<int64_t> mlir::pto::getVMIPhysicalArity(mlir::Type type) {{
  FailureOr<int64_t> elementCount = getVMIElementCount(type);
  FailureOr<int64_t> lanesPerPart = getPhysicalLanesPerPart(type);
  FailureOr<VMILayoutAttr> layout = getAssignedVMILayout(type);
  if (failed(elementCount) || failed(lanesPerPart) || failed(layout)) {{
    return failure();
  }}
  int64_t count = *elementCount;
  int64_t lanes = *lanesPerPart;
{_render_domain_guard_cpp()}  if (auto mask = dyn_cast<VMIMaskType>(type)) {{
    FailureOr<int64_t> residual = getVMIMaskResidualLaneStride(mask);
    if (failed(residual)) {{
      return failure();
    }}
    lanes /= *residual;
  }}
  if ((*layout).isGroupSlots() && (*layout).getSlots() > 0) {{
    int64_t numGroups = (*layout).getNumGroups();
    int64_t slots = (*layout).getSlots();
    return {SLOT_ARITY.cpp()};
  }}
  int64_t factor = (*layout).isDenseSplit() ? (*layout).getFactor() : 1;
  FailureOr<int64_t> blockElems = getVMILayoutBlockElems(type);
  if (failed(blockElems)) {{
    return failure();
  }}
  int64_t block = *blockElems;
  int64_t stride = isa<VMIMaskType>(type) ? 1 :
      ((*layout).isDense() ? (*layout).getLaneStride() : 1);
  int64_t arity = 0;
  for (int64_t part = 0; part < factor; ++part) {{
    int64_t logicalLanes = {PART_LANES.cpp()};
    int64_t occupiedLanes = {OCCUPIED.cpp()};
    arity += {PART_ARITY.cpp()};
  }}
  return arity;
}}
"""


def render_cpp():
    """Compile the same expression nodes that Python evaluates above."""
    return _render_mask_cpp() + _render_arity_cpp()
