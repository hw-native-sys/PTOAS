# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent byte-write oracle for selected grouped-store composition graphs.

The input side is the original ABI physical layout, including poisoned padding
lanes.  The graph that is executed is the real composition

    root ABI physical parts -> selected ensure-layout bridge ->
    selected group-store candidate -> ordered byte writes

rebuilt from the same selected IDs that lowering used.  It is never a manual
re-encoding of logical values into the candidate layout: every bridge node and
every candidate node is interpreted.  A node outside the modelled ODS/ISA
contract raises instead of being skipped, so an unsupported candidate cannot be
counted as a numeric pass.

A vector lane carries a value plus a defined-bit mask.  A padding byte can be
poisoned while the other byte of the same wider lane is live (for example a
``vbitcast`` widening followed by a packed store), so a lane-wide None would be
too coarse.  Stores fail only when the bits they actually write are undefined.

The write model is byte exact and order exact.  Unaligned streams commit their
declared advance before the next stream step; row flushes are consistency
checks, not a place to hide a dropped store.  Overlapping rows and negative
strides are therefore observed as an ordered byte-write sequence plus a final
memory image.

Address conditions follow the compiler's own proof, not an element-offset
shortcut.  ``PTOAddressAnalysis`` computes the first-element byte remainder as

    pointer-base remainder
      + descriptor-offset * storageBytes
      + element-offset * storageBytes

and a function-argument pointer/memref base has remainder zero.  ``alignedN``
means that remainder is proven zero; ``not_alignedN`` means only "not proven
aligned", so an unknown dynamic offset is accepted even when a concrete witness
address happens to be aligned.  ``AddressScenario`` preserves that distinction.

The vsstb block control is the raw unsigned 16-bit field (the generator emits
1..65535 through an unsigned index cast; the live-mask checker zero-extends it).
Its predicate is per element, as the ISA manual states, not block-uniform.
``vstsx2`` ignores its predicate for every INTLV distribution.  ``PK_B64``
spends two b32 predicate bits per 64-bit output under the documented
pattern-authoring contract; that pair rule is a generated-pattern assumption,
not a hardware-proof claim.
"""

import re
from dataclasses import dataclass

import vmipat_lane_oracle as layout_oracle
from check_vmipat_store_composition import composition_graph
from group_store_exact_oracle import (
    Pointer, Vector, memory_image, physical_inputs, raw_payload,
)
from type_expansion import STORAGE_BITS
from vmipat_gen import physical_part_types


class NumericContractError(ValueError):
    """A physical graph or input violates the declared numeric contract."""


@dataclass(frozen=True)
class AlignState:
    """Committed stream position carried between ``vstus`` and ``vstas``."""

    end_bytes: object


@dataclass(frozen=True)
class NumericVector:
    """A physical carrier with one defined-bit mask per lane."""

    bits: int
    lanes: tuple
    defined: tuple

    @classmethod
    def from_vector(cls, vector):
        full = (1 << vector.bits) - 1
        lanes = tuple(0 if value is None else value & full
                      for value in vector.lanes)
        defined = tuple(0 if value is None else full
                        for value in vector.lanes)
        return cls(vector.bits, lanes, defined)

    def full_mask(self):
        return (1 << self.bits) - 1


SUPPORTED_OPS = frozenset((
    "arith.constant",
    "pto.constant", "pto.addi", "pto.muli", "pto.subi", "pto.divi",
    "pto.remi", "pto.index_cast", "pto.trunci",
    "pto.addptr", "pto.castptr", "pto.pbitcast", "pto.vbitcast",
    "pto.vpack", "pto.vzunpack", "pto.vintlv", "pto.vdintlv",
    "pto.vci", "pto.vdup", "pto.vsel", "pto.vselr", "pto.vcmps",
    "pto.vand", "pto.vor", "pto.vshrs", "pto.vshls",
    "pto.pset_b8", "pto.pset_b16", "pto.pset_b32",
    "pto.init_align", "pto.vstus", "pto.vstas",
    "pto.vsts", "pto.vstsx2", "pto.vsstb",
))
# The function-argument ABI assumption used by
# ``PTOAddressAnalysis::getMemRefBaseRemainder`` / ``getKnownPointerRemainder``:
# a ``func.func`` block-argument pointer or memref names an allocation whose
# base is aligned to every requested power of two; its base remainder is zero.
# 128 is the largest boundary used by the generated store conditions.  A
# concrete model base must satisfy that assumption, otherwise a scenario is not
# an ABI witness and is rejected instead of silently changing the condition.
ABI_MAX_ALIGNMENT = 128
ABI_BASE_BYTES = 4096

# Offset/stride pairs deliberately include zero, positive and negative offsets,
# overlapping rows (stride 0/1/2), and negative strides.  A candidate whose
# declared condition genuinely excludes a pair rejects that pair; the matrix is
# not narrowed to hide it.
COMPOSITION_SCENARIOS = (
    (0, 0), (0, 1), (0, -1), (1, 0), (1, 1), (1, -5), (-1, 3),
    (3, 1), (5, -3), (-4, 0), (-7, 2), (2, 5), (-3, -2),
    (0, 16), (32, 64), (-32, -64), (0, 8), (-8, -16), (64, 128),
    (2, -2), (-2, 2), (4, -4), (8, -8), (0, 2), (2, 0), (-2, 0),
    # Exact row_stride=1 candidates still need positive and negative element
    # offsets that preserve a 32-byte boundary (e.g. a 4-byte element at +-8).
    (8, 1), (-8, 1), (32, 1), (-32, 1), (8, 0), (-8, 0),
)


@dataclass(frozen=True)
class AddressScenario:
    """One ABI-faithful offset/stride witness, including its real base.

    ``first_element_bytes`` is the value that reaches the selected candidate's
    destination operand.  It is

        base + descriptor_offset * storage_bytes

    for a ranked memref, or simply ``base`` for a pointer.  The candidate's
    ``offset`` is then relative to that first element, exactly as
    ``PTOAddressAnalysis::getMemRefFirstElementRemainder`` composes it.
    """

    base_bytes: int
    descriptor_offset: int
    element_bytes: int
    offset: int
    stride: int
    offset_is_constant: bool = True
    descriptor_is_constant: bool = True

    def first_element_bytes(self):
        return self.base_bytes + self.descriptor_offset * self.element_bytes

    def offset_bytes(self):
        return self.first_element_bytes() + self.offset * self.element_bytes

    def record(self):
        return {
            "base_bytes": self.base_bytes,
            "descriptor_offset": self.descriptor_offset,
            "element_bytes": self.element_bytes,
            "offset": self.offset,
            "stride": self.stride,
            "offset_is_constant": self.offset_is_constant,
            "descriptor_is_constant": self.descriptor_is_constant,
            "first_element_bytes": self.first_element_bytes(),
            "offset_bytes": self.offset_bytes(),
        }


def _attribute(node, name, default=None):
    for key, value in node.attrs:
        if key == name:
            return value
    return default


def _text(value):
    return value.text if hasattr(value, "text") else str(value)


def _vector_shape(type_name):
    match = re.fullmatch(r"!pto\.vreg<(\d+)x(.+)>", type_name)
    if not match:
        raise NumericContractError(f"not a physical vreg type: {type_name}")
    return int(match.group(1)), _element_bits(match.group(2))


def _element_bits(element):
    if element in STORAGE_BITS:
        return STORAGE_BITS[element]
    match = re.fullmatch(r"[su]?i(\d+)", element)
    if match:
        return int(match.group(1))
    raise NumericContractError(f"unknown element width for {element}")


def _mask_lanes(type_name):
    match = re.fullmatch(r"!pto\.mask<b(8|16|32)>", type_name)
    if not match:
        raise NumericContractError(f"not a physical mask type: {type_name}")
    return 2048 // int(match.group(1))


def _scalar_bits(type_name):
    if type_name == "index":
        return 64
    match = re.fullmatch(r"[su]?i(\d+)", type_name)
    if match:
        return int(match.group(1))
    raise NumericContractError(f"not an integer scalar type: {type_name}")


def _full(bits):
    return (1 << bits) - 1


def _signed(value, bits):
    value &= _full(bits)
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def _wrap(value, bits):
    return value & _full(bits)


def _unsigned16_control(value, label):
    """Validate a raw 16-bit hardware control field.

    ODS spells ``vsstb``'s block/repeat stride as ``I16``.  The generated
    graphs zero-extend an unsigned block count through
    ``pto.index_cast ... : index -> i16`` with a ``ConstantRange`` of
    1..65535; the live-mask checker and the CA model read the operand as the
    raw unsigned 16-bit field.  A Python value may therefore be either the
    unsigned field (0..0xffff) or the signed spelling of the same bit pattern
    (-0x8000..-1).  Values outside that 16-bit domain are rejected: accepting
    them would silently invent a wider control field with no contract.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise NumericContractError(f"{label} {value!r} is not an integer")
    if not -0x8000 <= value <= 0xffff:
        raise NumericContractError(
            f"{label} {value} is outside the raw unsigned 16-bit domain")
    return value & 0xFFFF


def _trunc_div(lhs, rhs):
    if rhs == 0:
        raise NumericContractError("division by zero in scalar address graph")
    quotient = abs(lhs) // abs(rhs)
    return -quotient if (lhs < 0) != (rhs < 0) else quotient


def _constant(node):
    literal = _text(_attribute(node, "value"))
    number, type_name = literal.split(":", 1)
    number = int(number.strip())
    if type_name.strip() == "index":
        return number
    return _wrap(number, _scalar_bits(type_name.strip()))


def _prefix_mask(type_name, pattern):
    lanes = _mask_lanes(type_name)
    if pattern == "PAT_ALL":
        return tuple(True for _ in range(lanes))
    if pattern == "PAT_ALLF":
        return tuple(False for _ in range(lanes))
    if pattern.startswith("PAT_VL"):
        count = int(pattern.removeprefix("PAT_VL"))
        if not 0 <= count <= lanes:
            raise NumericContractError(f"invalid predicate prefix {pattern}")
        return tuple(lane < count for lane in range(lanes))
    raise NumericContractError(f"unmodelled predicate pattern {pattern}")


def _bitcast(vector, source_type, target_type):
    source_lanes, source_bits = _vector_shape(source_type)
    target_lanes, target_bits = _vector_shape(target_type)
    if len(vector.lanes) != source_lanes:
        raise NumericContractError("vbitcast source lane count disagrees")
    if source_bits == target_bits:
        if target_lanes != source_lanes:
            raise NumericContractError("vbitcast changed lanes at equal width")
        return NumericVector(target_bits, vector.lanes, vector.defined)
    source_mask = _full(source_bits)
    target_mask = _full(target_bits)
    if target_bits < source_bits:
        ratio = source_bits // target_bits
        if target_lanes != source_lanes * ratio:
            raise NumericContractError("vbitcast narrow lane count disagrees")
        lanes = []
        defined = []
        for value, mask in zip(vector.lanes, vector.defined):
            for part in range(ratio):
                shift = part * target_bits
                lanes.append((value >> shift) & target_mask)
                defined.append((mask >> shift) & target_mask)
        return NumericVector(target_bits, tuple(lanes), tuple(defined))
    ratio = target_bits // source_bits
    if target_lanes * ratio != source_lanes:
        raise NumericContractError("vbitcast wide lane count disagrees")
    lanes = []
    defined = []
    for index in range(0, source_lanes, ratio):
        value = 0
        mask = 0
        for part in range(ratio):
            source = index + part
            value |= (vector.lanes[source] & source_mask) << (part * source_bits)
            mask |= (vector.defined[source] & source_mask) << (part * source_bits)
        lanes.append(value & target_mask)
        defined.append(mask & target_mask)
    return NumericVector(target_bits, tuple(lanes), tuple(defined))


def _merge_mask(mask, lanes):
    if not isinstance(mask, tuple):
        raise NumericContractError("expected a materialized predicate tuple")
    if len(mask) < lanes:
        raise NumericContractError("mask carrier is shorter than the vector")
    return mask


def _port_bits(spec):
    if hasattr(spec, "element"):
        return STORAGE_BITS[spec.element]
    if not hasattr(spec, "type") or not spec.type.startswith("!pto.ptr<"):
        raise NumericContractError(f"unsupported destination port {spec}")
    element = spec.type.split("<", 1)[1].split(",", 1)[0]
    return _element_bits(element)


def logical_events(count, groups, source_bits, destination_bits, seed,
                   base_bytes, offset, stride):
    """The public grouped-row contract in destination element units."""
    if destination_bits % 8:
        raise NumericContractError("destination element is not byte sized")
    width = destination_bits // 8
    row = count // groups
    mask = _full(destination_bits)
    events = []
    for group in range(groups):
        for column in range(row):
            logical = group * row + column
            payload = raw_payload(logical, seed, source_bits) & mask
            events.append((base_bytes + (offset + group * stride + column) * width,
                           payload.to_bytes(width, "little")))
    return tuple(events)


class CompositionInterpreter:
    """Execute one composition graph as ordered byte-write events."""

    def __init__(self, graph, inputs):
        if len(inputs) != len(graph.inputs):
            raise NumericContractError("composition input arity differs")
        converted = [NumericVector.from_vector(value)
                     if isinstance(value, Vector) else value
                     for value in inputs]
        self.graph = graph
        self.values = dict(zip(graph.inputs, converted))
        self.events = []
        self.ops = []

    def run(self):
        for node in self.graph.nodes:
            args = [self.values[operand] for operand in node.operands]
            outputs = self._step(node, args)
            if len(outputs) != len(node.results):
                raise NumericContractError(
                    f"{node.op}: result arity {len(outputs)} != {len(node.results)}")
            self.values.update(zip(node.results, outputs))
            self.ops.append(node.op)
        return tuple(self.events)

    def _store(self, byte_address, value, defined, bits, label):
        mask = _full(bits)
        if defined & mask != mask:
            raise NumericContractError(
                f"{label}: physical padding poison reached memory at {byte_address}")
        if bits % 8:
            raise NumericContractError(f"{label}: non-byte store width {bits}")
        width = bits // 8
        payload = (value & mask).to_bytes(width, "little")
        self.events.append((byte_address, payload))

    def _step(self, node, args):
        op = node.op
        if op in ("pto.constant", "arith.constant"):
            return (_constant(node),)
        if op in ("pto.addi", "pto.muli", "pto.subi"):
            return (self._arithmetic(op, args, node),)
        if op in ("pto.divi", "pto.remi"):
            return (self._division(op, args, node),)
        if op in ("pto.index_cast", "pto.trunci"):
            return (self._cast(args, node),)
        if op in ("pto.castptr", "pto.pbitcast"):
            return (self._pointer_cast(args[0], node.results[0].type),)
        if op == "pto.addptr":
            pointer, offset = args
            width = pointer.bits // 8
            return (Pointer(pointer.base_bytes + offset * width, pointer.bits),)
        if op == "pto.vbitcast":
            return (_bitcast(args[0], node.operands[0].type,
                             node.results[0].type),)
        if op == "pto.vpack":
            return (self._pack(args[0], node),)
        if op == "pto.vzunpack":
            return (self._unpack(args, node),)
        if op == "pto.vintlv":
            return self._interleave(args, node)
        if op == "pto.vdintlv":
            return self._deinterleave(args, node)
        if op == "pto.vci":
            return (self._index_vector(args[0], node),)
        if op == "pto.vdup":
            return (self._duplicate(args, node),)
        if op == "pto.vsel":
            return (self._select(args, node),)
        if op == "pto.vselr":
            return (self._select_register(args, node),)
        if op == "pto.vcmps":
            return (self._compare(args, node),)
        if op in ("pto.vand", "pto.vor"):
            return (self._bitwise(op, args, node),)
        if op in ("pto.vshrs", "pto.vshls"):
            return (self._shift(op, args, node),)
        if op.startswith("pto.pset_b"):
            pattern = _text(_attribute(node, "pattern"))
            return (_prefix_mask(node.results[0].type, pattern),)
        if op == "pto.init_align":
            return (AlignState(None),)
        if op == "pto.vstus":
            return self._stream_store(args, node)
        if op == "pto.vstas":
            return self._stream_flush(args, node)
        if op == "pto.vsts":
            return self._store_node(args, node)
        if op == "pto.vstsx2":
            return self._store_x2(args, node)
        if op == "pto.vsstb":
            return self._store_block(args, node)
        raise NumericContractError(f"unmodelled physical op {op}")

    def _arithmetic(self, op, args, node):
        lhs, rhs = args
        if op == "pto.addi":
            value = lhs + rhs
        elif op == "pto.muli":
            value = lhs * rhs
        else:
            value = lhs - rhs
        bits = _scalar_bits(node.results[0].type)
        return value if node.results[0].type == "index" else _wrap(value, bits)

    def _division(self, op, args, node):
        lhs, rhs = args
        signedness = _text(_attribute(node, "signedness", ""))
        bits = _scalar_bits(node.operands[0].type)
        if "signed" in signedness:
            lhs = _signed(lhs, bits)
            rhs = _signed(rhs, bits)
        else:
            lhs = _wrap(lhs, bits)
            rhs = _wrap(rhs, bits)
        if op == "pto.divi":
            return _trunc_div(lhs, rhs)
        return lhs - _trunc_div(lhs, rhs) * rhs

    def _cast(self, args, node):
        value = args[0]
        source_bits = _scalar_bits(node.operands[0].type)
        target_bits = _scalar_bits(node.results[0].type)
        signedness = _text(_attribute(node, "signedness", ""))
        if "signed" in signedness:
            value = _signed(value, source_bits)
        else:
            value = _wrap(value, source_bits)
        if node.results[0].type == "index":
            return value
        return _wrap(value, target_bits)

    def _pointer_cast(self, pointer, type_name):
        match = re.fullmatch(r"!pto\.ptr<(.+), ub>", type_name)
        if not match:
            raise NumericContractError(f"not a UB pointer type: {type_name}")
        return Pointer(pointer.base_bytes, _element_bits(match.group(1)))

    def _pack(self, source, node):
        target_lanes, target_bits = _vector_shape(node.results[0].type)
        source_bits = source.bits
        if target_bits >= source_bits or source_bits % target_bits:
            raise NumericContractError("vpack is not a narrowing operation")
        ratio = source_bits // target_bits
        if target_lanes != len(source.lanes) * ratio:
            raise NumericContractError("vpack target lane count disagrees")
        mask = _full(target_bits)
        lanes = [value & mask for value in source.lanes]
        defined = [value & mask for value in source.defined]
        part = _text(_attribute(node, "part", "LOWER"))
        zeros = [0] * (target_lanes - len(lanes))
        full_zeros = [_full(target_bits)] * len(zeros)
        if part == "LOWER":
            return NumericVector(target_bits, tuple(lanes + zeros),
                                 tuple(defined + full_zeros))
        if part == "HIGHER":
            return NumericVector(target_bits, tuple(zeros + lanes),
                                 tuple(full_zeros + defined))
        raise NumericContractError(f"unmodelled vpack part {part}")

    def _unpack(self, args, node):
        source, selector = args
        target_lanes, target_bits = _vector_shape(node.results[0].type)
        if target_bits <= source.bits or selector not in (0, 1):
            raise NumericContractError("vzunpack selector or width is invalid")
        ratio = target_bits // source.bits
        if target_lanes * ratio != len(source.lanes):
            raise NumericContractError("vzunpack target lane count disagrees")
        start = selector * target_lanes
        low_mask = _full(source.bits)
        target_mask = _full(target_bits)
        lanes = [value & low_mask
                 for value in source.lanes[start:start + target_lanes]]
        defined = [(value & low_mask) | (target_mask ^ low_mask)
                   for value in source.defined[start:start + target_lanes]]
        return NumericVector(target_bits, tuple(lanes), tuple(defined))

    def _interleave(self, args, node):
        low, high = args
        if low.bits != high.bits or len(low.lanes) != len(high.lanes):
            raise NumericContractError("vintlv source lane counts differ")
        size = len(low.lanes)
        stream = [(value, mask) for pair in zip(zip(low.lanes, low.defined),
                                                zip(high.lanes, high.defined))
                  for value, mask in pair]
        lanes = [value for value, _ in stream]
        defined = [mask for _, mask in stream]
        first_lanes = _vector_shape(node.results[0].type)[0]
        second_lanes = _vector_shape(node.results[1].type)[0]
        if first_lanes != size or second_lanes != size:
            raise NumericContractError("vintlv result lane count disagrees")
        return (NumericVector(low.bits, tuple(lanes[:size]), tuple(defined[:size])),
                NumericVector(low.bits, tuple(lanes[size:]), tuple(defined[size:])))

    def _deinterleave(self, args, node):
        low, high = args
        if low.bits != high.bits or len(low.lanes) != len(high.lanes):
            raise NumericContractError("vdintlv source lane counts differ")
        stream = list(zip(low.lanes + high.lanes, low.defined + high.defined))
        first_lanes = _vector_shape(node.results[0].type)[0]
        second_lanes = _vector_shape(node.results[1].type)[0]
        if first_lanes != len(stream) // 2 or second_lanes != first_lanes:
            raise NumericContractError("vdintlv result lane count disagrees")
        return (NumericVector(low.bits, tuple(value for value, _ in stream[::2]),
                              tuple(mask for _, mask in stream[::2])),
                NumericVector(low.bits, tuple(value for value, _ in stream[1::2]),
                              tuple(mask for _, mask in stream[1::2])))

    def _index_vector(self, base, node):
        lanes, bits = _vector_shape(node.results[0].type)
        order = _text(_attribute(node, "order", "ASC"))
        step = -1 if order == "DESC" else 1
        if order not in ("ASC", "DESC"):
            raise NumericContractError(f"unmodelled vci order {order}")
        mask = _full(bits)
        values = tuple(_wrap(base + step * lane, bits) for lane in range(lanes))
        return NumericVector(bits, values, (mask,) * lanes)

    def _duplicate(self, args, node):
        source, mask = args
        lanes, bits = _vector_shape(node.results[0].type)
        mask = _merge_mask(mask, lanes)
        if isinstance(source, NumericVector):
            if not source.lanes:
                raise NumericContractError("vdup source vector is empty")
            position = _text(_attribute(node, "position", "LOWEST"))
            if position == "LOWEST":
                value, defined = source.lanes[0], source.defined[0]
            elif position == "HIGHEST":
                value, defined = source.lanes[-1], source.defined[-1]
            else:
                raise NumericContractError(f"unmodelled vdup position {position}")
        else:
            value, defined = source, _full(bits)
        values = tuple(value if active else 0 for active in mask[:lanes])
        masks = tuple(defined if active else _full(bits)
                      for active in mask[:lanes])
        return NumericVector(bits, values, masks)

    def _select(self, args, node):
        true_values, false_values, mask = args
        lanes, bits = _vector_shape(node.results[0].type)
        values = []
        defined = []
        for lane in range(lanes):
            source = true_values if mask[lane] else false_values
            values.append(source.lanes[lane])
            defined.append(source.defined[lane])
        return NumericVector(bits, tuple(values), tuple(defined))

    def _select_register(self, args, node):
        source, indices = args
        lanes, bits = _vector_shape(node.results[0].type)
        values = []
        defined = []
        for lane in range(lanes):
            index = indices.lanes[lane]
            if index is None or not 0 <= index < len(source.lanes):
                # The ISA leaves out-of-range index lanes unspecified.  Keep
                # them undefined, so a dead selection is harmless but a value
                # that reaches memory still fails closed.
                values.append(0)
                defined.append(0)
            else:
                values.append(source.lanes[index])
                defined.append(source.defined[index])
        return NumericVector(bits, tuple(values), tuple(defined))

    def _compare(self, args, node):
        source, scalar, seed = args
        mode = _text(_attribute(node, "cmp_mode"))
        compare = {
            "eq": lambda a, b: a == b,
            "ne": lambda a, b: a != b,
            "lt": lambda a, b: a < b,
            "le": lambda a, b: a <= b,
            "gt": lambda a, b: a > b,
            "ge": lambda a, b: a >= b,
        }.get(mode)
        if compare is None:
            raise NumericContractError(f"unmodelled compare mode {mode}")
        lanes = _mask_lanes(node.results[0].type)
        result = []
        for lane in range(lanes):
            if source.defined[lane] != _full(source.bits):
                raise NumericContractError("vcmps reads an undefined lane")
            result.append(bool(seed[lane]) and compare(source.lanes[lane], scalar))
        return tuple(result)

    def _bitwise(self, op, args, node):
        lhs, rhs, mask = args
        lanes, bits = _vector_shape(node.results[0].type)
        mask = _merge_mask(mask, lanes)
        limit = _full(bits)
        values = []
        defined = []
        for lane in range(lanes):
            if not mask[lane]:
                values.append(0)
                defined.append(limit)
                continue
            combined = lhs.lanes[lane] & rhs.lanes[lane] if op == "pto.vand" \
                else lhs.lanes[lane] | rhs.lanes[lane]
            values.append(combined & limit)
            defined.append(lhs.defined[lane] & rhs.defined[lane])
        return NumericVector(bits, tuple(values), tuple(defined))

    def _shift(self, op, args, node):
        source, amount, mask = args
        lanes, bits = _vector_shape(node.results[0].type)
        mask = _merge_mask(mask, lanes)
        limit = _full(bits)
        signed = not node.results[0].type.split("x", 1)[1].startswith("u")
        values = []
        defined = []
        for lane in range(lanes):
            if not mask[lane]:
                values.append(0)
                defined.append(limit)
                continue
            value = source.lanes[lane]
            source_mask = source.defined[lane] & limit
            if op == "pto.vshls":
                values.append(_wrap(value << amount, bits))
                # Shifted-in zeros are defined even when source bits are poison.
                zero_bits = (1 << min(amount, bits)) - 1
                defined.append(_wrap(source_mask << amount, bits) | zero_bits)
                continue
            shifted = _signed(value, bits) if signed else value & limit
            values.append((shifted >> amount) & limit)
            result_mask = source_mask >> amount
            # Logical shifts fill with known zeros. Arithmetic shifts copy
            # the sign bit, which is known only when that source bit is known.
            if not signed or source_mask & (1 << (bits - 1)):
                result_mask |= limit ^ ((1 << max(0, bits - amount)) - 1)
            defined.append(result_mask & limit)
        return NumericVector(bits, tuple(values), tuple(defined))

    def _stream_store(self, args, node):
        align, advance, data, base = args
        if not isinstance(base, Pointer) or not isinstance(align, AlignState):
            raise NumericContractError("vstus operand state is not a stream")
        if not isinstance(data, NumericVector) or data.bits != base.bits:
            raise NumericContractError("vstus value/base width differs")
        if not 0 <= advance <= len(data.lanes):
            raise NumericContractError(f"vstus advance {advance} is out of range")
        if align.end_bytes is not None and align.end_bytes != base.base_bytes:
            raise NumericContractError("vstus state/base stream position differs")
        width = data.bits // 8
        for lane in range(advance):
            self._store(base.base_bytes + lane * width, data.lanes[lane],
                        data.defined[lane], data.bits, "vstus")
        end = base.base_bytes + advance * width
        outputs = [AlignState(end)]
        if len(node.results) > 1:
            outputs.append(Pointer(end, base.bits))
        return tuple(outputs)

    def _stream_flush(self, args, node):
        align, base, offset = args
        if not isinstance(base, Pointer) or not isinstance(align, AlignState):
            raise NumericContractError("vstas operand state is not a stream")
        width = base.bits // 8
        flush = base.base_bytes + offset * width
        if align.end_bytes is None or align.end_bytes != flush:
            raise NumericContractError("vstas flush point differs from the stream")
        return ()

    def _store_node(self, args, node):
        data, base, offset, mask = args
        if not isinstance(data, NumericVector):
            raise NumericContractError("vsts value is not a physical vector")
        dist = _text(_attribute(node, "dist", ""))
        if not isinstance(base, Pointer):
            raise NumericContractError("vsts destination is not a pointer")
        if dist.startswith("1PT_B"):
            bits = int(dist.removeprefix("1PT_B"))
            self._store(base.base_bytes + offset * (bits // 8), data.lanes[0],
                        data.defined[0], bits, "vsts 1PT")
            return ()
        if dist.startswith("NORM_B"):
            bits = int(dist.removeprefix("NORM_B"))
            self._store_normal(data, base, offset, mask, bits)
            return ()
        if dist.startswith("PK"):
            self._store_packed(data, base, offset, mask, dist)
            return ()
        if not dist:
            self._store_normal(data, base, offset, mask, data.bits)
            return ()
        raise NumericContractError(f"unmodelled vsts distribution {dist}")

    def _store_normal(self, data, base, offset, mask, bits):
        if data.bits != bits:
            raise NumericContractError("NORM store width differs from its value")
        mask = _merge_mask(mask, len(data.lanes))
        width = bits // 8
        for lane, active in enumerate(mask[:len(data.lanes)]):
            if active:
                self._store(base.base_bytes + (offset + lane) * width,
                            data.lanes[lane], data.defined[lane], bits,
                            "vsts NORM")

    def _store_packed(self, data, base, offset, mask, dist):
        match = re.fullmatch(r"PK(4)?_B(8|16|32|64)", dist)
        if match is None:
            raise NumericContractError(f"unmodelled packed distribution {dist}")
        slot_bits = int(match.group(2))
        write_bits = base.bits
        if slot_bits % data.bits or write_bits > data.bits:
            raise NumericContractError("packed store slot/value width differs")
        stride = slot_bits // data.bits
        lanes = len(data.lanes) // stride
        width = write_bits // 8
        if slot_bits == 64:
            # docs/isa/micro-isa/03-vector-load-store.md says PK_B64 interprets
            # the predicate for 64-bit data.  The documented pattern-authoring
            # contract (vmipat-pattern-authoring-guide.md:437) makes each b32
            # predicate pair select one 64-bit output, i.e. PAT_VL(2*G).  That
            # is a generated-pattern contract, not a hardware-proven pair rule;
            # it is recorded as an assumption in the report.  A malformed mask
            # is rejected rather than silently truncated.
            if len(mask) % 2:
                raise NumericContractError(
                    "PK_B64 predicate carrier has an odd number of bits")
            lanes = min(lanes, len(mask) // 2)
            if lanes <= 0:
                raise NumericContractError(
                    "PK_B64 predicate does not cover any 64-bit output")
            for slot in range(lanes):
                if mask[2 * slot] and mask[2 * slot + 1]:
                    index = slot * stride
                    self._store(base.base_bytes + (offset + slot) * width,
                                data.lanes[index], data.defined[index],
                                write_bits, "vsts PK_B64")
            return
        if not mask:
            raise NumericContractError("packed store has an empty predicate")
        lanes = min(lanes, len(mask))
        for slot in range(lanes):
            if mask[slot]:
                index = slot * stride
                self._store(base.base_bytes + (offset + slot) * width,
                            data.lanes[index], data.defined[index],
                            write_bits, "vsts PK")

    def _store_x2(self, args, node):
        low, high, base, offset, mask = args
        # docs/isa/micro-isa/03-vector-load-store.md: for every INTLV_*
        # distribution the predicate register is ignored.  Keep the operand in
        # the arity check but never let it suppress or reorder an interleaved
        # write.
        del mask
        if not isinstance(low, NumericVector) or not isinstance(high, NumericVector):
            raise NumericContractError("vstsx2 value is not a physical vector")
        dist = _text(_attribute(node, "dist", ""))
        if not dist.startswith("INTLV_B"):
            raise NumericContractError(f"unmodelled vstsx2 distribution {dist}")
        bits = int(dist.removeprefix("INTLV_B"))
        if low.bits != bits or high.bits != bits or base.bits != bits:
            raise NumericContractError("vstsx2 element width differs")
        if len(low.lanes) != len(high.lanes):
            raise NumericContractError("vstsx2 bank lane counts differ")
        width = bits // 8
        for lane in range(len(low.lanes)):
            address = base.base_bytes + (offset + 2 * lane) * width
            self._store(address, low.lanes[lane], low.defined[lane], bits,
                        "vstsx2 low")
            self._store(address + width, high.lanes[lane], high.defined[lane],
                        bits, "vstsx2 high")
        return ()

    def _store_block(self, args, node):
        data, base, block_stride, repeat_stride, mask = args
        if not isinstance(data, NumericVector):
            raise NumericContractError("vsstb value is not a physical vector")
        if repeat_stride != 0:
            # The generator always emits repeat_stride = 0.  Nonzero repeat is
            # a real ISA field but no selected group-store candidate exercises
            # it, so it stays fail-closed instead of being guessed.
            raise NumericContractError(
                f"vsstb repeat_stride {repeat_stride} is not modelled")
        if data.bits != base.bits:
            raise NumericContractError("vsstb value/base width differs")
        block_elems = 256 // data.bits
        if block_elems <= 0 or 256 % data.bits:
            raise NumericContractError("vsstb element does not tile a 32B block")
        if len(data.lanes) % block_elems:
            raise NumericContractError("vsstb carrier is not block aligned")
        mask = _merge_mask(mask, len(data.lanes))
        stride = _unsigned16_control(block_stride, "vsstb block_stride")
        width = data.bits // 8
        # docs/isa/micro-isa/03-vector-load-store.md: "%mask enables individual
        # elements within each block" and an inactive element preserves
        # memory, including in a block that contains active elements.  The
        # model is therefore per-element, not block-uniform.  Generated
        # candidates happen to use block-aligned masks, but that is a generator
        # property, not the ISA contract.
        for block in range(len(data.lanes) // block_elems):
            for lane in range(block_elems):
                index = block * block_elems + lane
                if mask[index]:
                    address = base.base_bytes + (
                        block * stride * block_elems + lane) * width
                    self._store(address, data.lanes[index],
                                data.defined[index], data.bits, "vsstb")
        return ()


def supported_ops(graph):
    return frozenset(node.op for node in graph.nodes)


def unsupported_ops(graph):
    return tuple(sorted(supported_ops(graph) - SUPPORTED_OPS))


def composition_inputs(root, seed):
    """Encode the original ABI physical parts, with poisoned padding lanes."""
    element = root.sources[0].element
    parts = physical_inputs(root.count, element, root.sources[0].layout, seed)
    expected = len(physical_part_types(root.sources[0], root.count))
    if len(parts) != expected:
        raise NumericContractError(
            f"{root.pattern}: ABI input arity {len(parts)} != {expected}")
    return parts


def _stride_accepts(condition, stride):
    if isinstance(condition, int):
        return stride == condition
    fields = str(condition).split(":")
    if len(fields) != 4 or fields[0] not in ("range", "range_if_constant"):
        raise NumericContractError(f"unmodelled stride condition {condition}")
    low, high, step = (int(field) for field in fields[1:])
    if low > high or step <= 0:
        raise NumericContractError(f"empty stride condition {condition}")
    return low <= stride <= high and stride % step == 0


def _address_boundary(condition):
    match = re.fullmatch(r"(not_)?aligned(2|4|8|16|32|64|128)", str(condition))
    if match is None:
        raise NumericContractError(f"unmodelled address condition {condition}")
    return int(match.group(2)), bool(match.group(1))


def _check_abi_base(base_bytes):
    if (isinstance(base_bytes, bool) or not isinstance(base_bytes, int) or
            base_bytes % ABI_MAX_ALIGNMENT):
        raise NumericContractError(
            f"base {base_bytes} violates the function-argument ABI alignment "
            f"assumption (multiple of {ABI_MAX_ALIGNMENT})")


def _address_remainder(scenario, boundary):
    """Return the known remainder, or None when the matcher cannot prove it.

    ``PTOAddressAnalysis`` assumes a function-argument pointer/memref base has
    remainder zero.  A constant descriptor offset and a constant element offset
    then have a known remainder.  A dynamic element offset is unknown, so
    ``not_aligned`` (meaning "not known aligned") accepts it even when the
    concrete witness address happens to be aligned.  This distinction is the
    reason the model carries ``offset_is_constant``.
    """
    _check_abi_base(scenario.base_bytes)
    if not scenario.descriptor_is_constant:
        return None
    descriptor_bytes = scenario.descriptor_offset * scenario.element_bytes
    if not scenario.offset_is_constant:
        return None
    return (descriptor_bytes + scenario.offset * scenario.element_bytes) % boundary


def _address_accepts(condition, scenario):
    boundary, negate = _address_boundary(condition)
    remainder = _address_remainder(scenario, boundary)
    known_aligned = remainder is not None and remainder == 0
    return not known_aligned if negate else known_aligned


def condition_accepts(candidate, scenario):
    """Evaluate only the operand-condition vocabulary this oracle understands."""
    for name, condition in candidate.operand_conditions:
        if name == "row_stride":
            accepted = _stride_accepts(condition, scenario.stride)
        elif name in ("destination,offset", "offset", "destination"):
            accepted = _address_accepts(condition, scenario)
        else:
            raise NumericContractError(
                f"{candidate.pattern}: unmodelled condition {name}={condition}")
        if not accepted:
            return False
    return True


def _has_negated_address_condition(candidate):
    return any(
        name in ("destination,offset", "offset", "destination") and
        str(condition).startswith("not_aligned")
        for name, condition in candidate.operand_conditions)


def valid_scenarios(candidate, scenarios=COMPOSITION_SCENARIOS, *,
                    base_bytes=ABI_BASE_BYTES, descriptor_offset=0,
                    element_bytes=None):
    """Build ABI-faithful scenarios the selected candidate may legally match.

    Every returned record carries its real base, descriptor offset, element
    width, offset and stride.  Constant scenarios model a statically known
    offset.  For a ``not_aligned`` candidate, an aligned concrete address is
    also exercised with ``offset_is_constant=False``: the compiler accepts it
    because it cannot prove alignment, and the lowering must still write
    correctly.  This is deliberately not "delete the aligned scenario".
    """
    _check_abi_base(base_bytes)
    if element_bytes is None:
        element_bytes = _port_bits(candidate.sources[1]) // 8
    if element_bytes <= 0:
        raise NumericContractError("destination element is not byte sized")
    valid = []
    for offset, stride in scenarios:
        constant = AddressScenario(
            base_bytes, descriptor_offset, element_bytes, offset, stride)
        if condition_accepts(candidate, constant):
            valid.append(constant)
            continue
        if _has_negated_address_condition(candidate):
            unknown = AddressScenario(
                base_bytes, descriptor_offset, element_bytes, offset, stride,
                offset_is_constant=False)
            if condition_accepts(candidate, unknown):
                valid.append(unknown)
    if not valid:
        raise NumericContractError(
            f"{candidate.pattern}: no ABI-faithful numeric scenario satisfies "
            f"its conditions (base={base_bytes}, descriptor_offset="
            f"{descriptor_offset}, element_bytes={element_bytes})")
    return tuple(valid)


def check_composition(root, candidate, candidate_graph, bridge_rule, schemas,
                      seeds=(17, 233), scenarios=COMPOSITION_SCENARIOS,
                      base_bytes=ABI_BASE_BYTES, descriptor_offset=0,
                      scalar_values=None, scenario_log=None):
    """Execute root ABI -> bridge -> candidate and compare the logical contract.

    The candidate's destination operand is the first element of the view, so
    ``base_bytes + descriptor_offset * storage_bytes`` is the pointer value fed
    to the graph.  The candidate's own ``offset`` is applied by the graph and by
    ``logical_events``; the expected first write is therefore

        base + descriptor_offset * storageBytes + offset * storageBytes

    which is the ``PTOAddressAnalysis`` composition, not an element-only
    approximation.
    """
    graph = composition_graph(root, candidate, candidate_graph, bridge_rule,
                              schemas, scalar_values=scalar_values)
    unknown = unsupported_ops(graph)
    if unknown:
        raise NumericContractError(
            f"{root.pattern}: unmodelled op(s) {', '.join(unknown)}")
    source_bits = STORAGE_BITS[root.sources[0].element]
    destination_bits = _port_bits(root.sources[1])
    groups = dict(root.attributes)["num_groups"]
    if scalar_values is None:
        valid = valid_scenarios(candidate, scenarios, base_bytes=base_bytes,
                                descriptor_offset=descriptor_offset)
    else:
        if len(scalar_values) != 2:
            raise NumericContractError(
                "bound scalar values must be an (offset, stride) pair")
        offset, stride = (int(value) for value in scalar_values)
        valid = valid_scenarios(candidate, ((offset, stride),),
                                base_bytes=base_bytes,
                                descriptor_offset=descriptor_offset)
    checks = 0
    for seed in seeds:
        parts = composition_inputs(root, seed)
        for scenario in valid:
            pointer = Pointer(scenario.first_element_bytes(), destination_bits)
            # The scalar ports stay in the graph's input list even when
            # ``scalar_values`` replaced their uses with constants, so they are
            # always supplied; unused values are harmless.
            actual = CompositionInterpreter(
                graph, (*parts, pointer, scenario.offset, scenario.stride)).run()
            expected = logical_events(
                root.count, groups, source_bits, destination_bits, seed,
                scenario.first_element_bytes(), scenario.offset, scenario.stride)
            if actual != expected or memory_image(actual) != memory_image(expected):
                raise NumericContractError(
                    f"{root.pattern} -> {candidate.pattern}: byte writes differ "
                    f"at seed={seed} offset={scenario.offset} "
                    f"stride={scenario.stride} base={base_bytes} "
                    f"descriptor_offset={descriptor_offset}")
            if scenario_log is not None:
                record = scenario.record()
                record.update(seed=seed, root=root.pattern,
                              candidate=candidate.pattern)
                scenario_log.append(record)
            checks += 1
    if checks <= 0:
        raise NumericContractError(
            f"{root.pattern}: numeric composition produced no checks")
    return checks


def audit_abi_encoding(counts, elements, layouts):
    """Cross-check the ABI encoder against the independent layout oracle."""
    checks = 0
    for count in counts:
        for element in elements:
            bits = STORAGE_BITS[element]
            for layout in layouts(count):
                for seed in (17, 233):
                    parts = physical_inputs(count, element, layout, seed)
                    expected = []
                    for logical in range(count):
                        part, chunk, lane = layout_oracle._logical_physical(
                            count, element, layout, logical)
                        expected.append((part, chunk, lane,
                                         raw_payload(logical, seed, bits)))
                    seen = {}
                    for flat, vector in enumerate(parts):
                        if vector.bits != bits:
                            raise NumericContractError("ABI encoding width differs")
                        for lane, value in enumerate(vector.lanes):
                            if value is not None:
                                seen[(flat, lane)] = value
                    if len(seen) != count:
                        raise NumericContractError(
                            f"ABI encoding has {len(seen)} payload lanes != {count}")
                    for part, chunk, lane, value in expected:
                        flat = layout_oracle._flat(count, element, layout, part, chunk)
                        if seen.get((flat, lane)) != value:
                            raise NumericContractError(
                                f"ABI encoding differs at {count}/{element}/"
                                f"{layout}/logical={logical}")
                        checks += 1
    return checks
