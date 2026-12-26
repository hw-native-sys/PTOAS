# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Author-editable constraint library. Parameter validation belongs to each rule; invocation uses native_calls."""

from dataclasses import dataclass
from enum import Enum

from framework.model.native_calls import (
    NativeCondition, Operand, ACTUAL_ATTRIBUTE, ROOT, CppPredicate, Parameter, ATTRIBUTE, OperandIndex,
)
from framework.model.spec_types import EnumValue


@dataclass(frozen=True)
class ConstantRange(NativeCondition):
    """Require a constant integer in an inclusive range and divisible by a step."""

    minimum: int
    maximum: int
    multiple_of: int = 1
    allow_dynamic: bool = False

    def __post_init__(self):
        values = (self.minimum, self.maximum, self.multiple_of)
        if any(type(value) is not int for value in values):
            raise ValueError("constant range bounds must be integers")
        if not -(2**63) <= self.minimum <= self.maximum < 2**63 or self.multiple_of <= 0:
            raise ValueError("invalid constant range")
        if self.multiple_of >= 2**63:
            raise ValueError("constant range step exceeds int64")
        if not isinstance(self.allow_dynamic, bool):
            raise ValueError("allow_dynamic must be boolean")


    def diagnostic(self):
        dynamic = " or dynamic value" if self.allow_dynamic else ""
        return f"constant in [{self.minimum}, {self.maximum}], multiple of {self.multiple_of}{dynamic}"

    def native_call(self):
        from definitions.constraints.native_api import CONSTANT_RANGE
        return CONSTANT_RANGE(Operand(0), self.minimum, self.maximum, self.multiple_of, self.allow_dynamic)


@dataclass(frozen=True)
class NonConstant(NativeCondition):
    """Require a scalar with no known constant value."""

    def native_call(self):
        from definitions.constraints.native_api import NON_CONSTANT
        return NON_CONSTANT(Operand(0))


@dataclass(frozen=True)
class Positive(NativeCondition):
    """Require a positive scalar constant, optionally accepting dynamic values."""
    allow_dynamic: bool = False

    def __post_init__(self):
        if not isinstance(self.allow_dynamic, bool):
            raise TypeError("allow_dynamic must be boolean")


    def native_call(self):
        from definitions.constraints.native_api import POSITIVE
        return POSITIVE(Operand(0), self.allow_dynamic)


class StrideInterpretation(Enum):
    SIGNED = "Signed"
    UNSIGNED = "Unsigned"


@dataclass(frozen=True)
class AlignedAddress(NativeCondition):
    """Require a proof of byte alignment for a pointer and element offset.

    negate=True selects the complementary not-proven-aligned path; it does not
    assert that the actual address is misaligned. Operand names are resolved to
    ODS operand positions during generation.
    """

    source: str
    offset: str
    bytes: int
    negate: bool = False

    def __post_init__(self):
        if any(not isinstance(name, str) or not name.isidentifier() for name in (self.source, self.offset)):
            raise ValueError("address alignment needs source and offset operand names")
        if type(self.bytes) is not int or self.bytes not in (2, 4, 16, 32, 64, 128):
            raise ValueError("unsupported address alignment")
        if not isinstance(self.negate, bool):
            raise TypeError("address alignment negate must be boolean")

    @property
    def operands(self):
        return (self.source, self.offset)


    def diagnostic(self):
        proof = "alignment not proven" if self.negate else "alignment required"
        return f"{self.bytes}-byte address {proof}"

    def native_call(self):
        from definitions.constraints.native_api import ADDRESS_ALIGNMENT
        return ADDRESS_ALIGNMENT(ROOT, OperandIndex(0), OperandIndex(1), self.bytes, self.negate)


@dataclass(frozen=True)
class LoadPolicy:
    """Restrict a memory recipe to the shared assignment/lowering policy.

    ``error`` selects the exact bounded recipe; ``non_error`` selects a
    mainline recipe permitted under policy/warn. ReadEnvelope still describes
    and checks every byte read, independently of this selection condition.
    """

    mode: str

    def __post_init__(self):
        if self.mode not in ("error", "non_error"):
            raise ValueError("unsupported load policy condition")


@dataclass(frozen=True)
class StaticReadExtent(NativeCondition):
    """Require a constant offset and a full extent inside a static memref.

    This is an unconditional candidate constraint, independent of load-safety
    policy. The extent is in source elements; physical read envelopes remain
    separate and account for instruction-specific address rounding.
    """

    elements: int

    def __post_init__(self):
        if type(self.elements) is not int or not 0 < self.elements < 2**63:
            raise ValueError("static read extent requires positive int64 elements")


    def diagnostic(self):
        return f"static read extent of {self.elements} elements required"

    def native_call(self):
        from definitions.constraints.native_api import STATIC_READ_EXTENT
        return STATIC_READ_EXTENT(ROOT, OperandIndex(0), OperandIndex(1), self.elements)


@dataclass(frozen=True)
class ReadEnvelope(NativeCondition):
    """Physical read extent supplied by a pattern, checked at selected lowering.

    ``stride_interpretation`` is an explicit declaration for the affine row
    stride named by ``source,offset,stride``.  The default ``StrideInterpretation.SIGNED`` keeps
    the historical proof reading unchanged, so a
    signless i16 constant ``0xffff`` is still -1.  ``StrideInterpretation.UNSIGNED`` is emitted as
    a typed C++ enum argument and tells the proof to zero-extend a
    constant stride and to require a nonnegative dynamic range.  A pattern must
    declare it only when its physical graph zero-extends the raw field; this
    field never changes the operand type or the generated graph.
    ``unsigned_stride_multiplier`` adds a separate term using the same raw
    i16 stride as unsigned, for hardware block offsets relative to a carrier
    whose base is advanced with signed arithmetic.
    """

    read_bytes: int
    logical_bytes: int
    block_bytes: int = 0
    stride_multiplier: int | None = None
    stride_interpretation: StrideInterpretation = StrideInterpretation.SIGNED
    unsigned_stride_multiplier: int = 0

    def __post_init__(self):
        if (
            type(self.read_bytes) is not int
            or type(self.logical_bytes) is not int
            or not 0 < self.logical_bytes <= self.read_bytes < 2**63
        ):
            raise ValueError("read envelope requires positive int64 byte extents and block 0 or 32")
        if type(self.block_bytes) is not int or self.block_bytes not in (0, 32):
            raise ValueError("read envelope requires positive int64 byte extents and block 0 or 32")
        if self.stride_multiplier is not None and (
            type(self.stride_multiplier) is not int or not 0 <= self.stride_multiplier < 2**63
        ):
            raise ValueError("read envelope stride multiplier requires nonnegative int64")
        if (
            not isinstance(self.stride_interpretation, StrideInterpretation)
        ):
            raise ValueError("read envelope stride interpretation requires StrideInterpretation")
        if (
            type(self.unsigned_stride_multiplier) is not int
            or not 0 <= self.unsigned_stride_multiplier < 2**63
        ):
            raise ValueError("unsigned stride term requires an affine nonnegative int64 multiplier")
        if self.unsigned_stride_multiplier and self.stride_multiplier is None:
            raise ValueError("unsigned stride term requires an affine nonnegative int64 multiplier")
        if self.stride_multiplier is None and self.stride_interpretation is not StrideInterpretation.SIGNED:
            raise ValueError("read envelope stride interpretation requires a stride multiplier")

    def native_call(self):
        from definitions.constraints.native_api import READ_ENVELOPE
        affine = self.stride_multiplier is not None
        return READ_ENVELOPE(
            Operand(0), Operand(1), self.read_bytes, self.logical_bytes, self.block_bytes,
            Operand(2) if affine else None, self.stride_multiplier if affine else 0,
            self.stride_interpretation, self.unsigned_stride_multiplier,
        )


@dataclass(frozen=True)
class AttributePredicate(NativeCondition):
    """A structured predicate retained from registration to native generation."""


@dataclass(frozen=True)
class ModuleState(NativeCondition):
    """Base for typed pipeline-state predicates; not an arbitrary string protocol."""


@dataclass(frozen=True)
class FastMath(ModuleState):
    """Require the existing outermost-module fastmath state."""

    value: bool

    def __post_init__(self):
        if not isinstance(self.value, bool):
            raise ValueError("fastmath state value must be boolean")


    def native_call(self):
        from definitions.constraints.native_api import FAST_MATH
        return FAST_MATH(ROOT, self.value)


@dataclass(frozen=True)
class DenseSplat(AttributePredicate):
    """Require the named root attribute to be a true ``DenseElementsAttr`` splat.

    Only ``DenseElementsAttr`` values with ``isSplat()`` match.  An absent
    attribute, a non-dense attribute, and a dense attribute with equal-size
    per-element payloads are all rejected.  The predicate says nothing about
    the element type or whether the lowering has a raw-bit contract for it;
    the pattern's type signature and the default gate keep unsupported element
    types out.
    """


    def native_call(self):
        from definitions.constraints.native_api import DENSE_SPLAT
        return DENSE_SPLAT(ACTUAL_ATTRIBUTE, True)


@dataclass(frozen=True)
class DenseNonSplat(AttributePredicate):
    """Require a dense payload with more than one stored value."""

    def native_call(self):
        from definitions.constraints.native_api import DENSE_SPLAT
        return DENSE_SPLAT(ACTUAL_ATTRIBUTE, False)


@dataclass(frozen=True)
class DenseBoolSplat(AttributePredicate):
    """Require an i1 dense splat of the stated boolean value."""

    fixes_attribute_value = True
    value: bool

    def __post_init__(self):
        if not isinstance(self.value, bool):
            raise ValueError("dense boolean splat requires a boolean")


    def native_call(self):
        from definitions.constraints.native_api import DENSE_BOOL_SPLAT
        return DENSE_BOOL_SPLAT(ACTUAL_ATTRIBUTE, self.value)


@dataclass(frozen=True)
class EnumAttributeEquals(AttributePredicate):
    """Match ODS enum values, including an explicit absent-attribute default."""

    case: EnumValue
    default_case: EnumValue
    aliases: tuple = ()

    def __post_init__(self):
        values = (self.case, self.default_case, *self.aliases)
        if not isinstance(self.aliases, tuple) or any(not isinstance(value, EnumValue) for value in values):
            raise TypeError("enum predicates require ODS enum values")
        identity = (self.case.dialect, self.case.attribute)
        if any((value.dialect, value.attribute) != identity for value in values):
            raise ValueError("enum predicate values must belong to the same ODS attribute")
        if len(set(self.aliases)) != len(self.aliases) or self.case in self.aliases:
            raise ValueError("enum attribute aliases must be unique and exclude the case")

    @property
    def cases(self):
        return (self.case, *self.aliases)

    def validate_definition(self):
        for value in (*self.cases, self.default_case):
            _ = value.definition

    def native_call(self):
        definition = self.case.definition
        members = dict(definition.cases)
        tests = " || ".join(
            f"typed.getValue() == {definition.enum_class}::{members[value.case]}"
            for value in self.cases
        )
        default = str(self.default_case in self.cases).lower()
        function = CppPredicate(parameters=(Parameter("actual", ATTRIBUTE),), body=f"""
            if (!actual) {{ return {default}; }}
            auto typed = dyn_cast<{definition.cpp_class}>(actual);
            return typed && ({tests});
        """)
        return function(ACTUAL_ATTRIBUTE)


@dataclass(frozen=True)
class ZeroSplat(NativeCondition):
    """Require an integer zero or positive floating zero VMI constant splat."""

    def native_call(self):
        from definitions.constraints.native_api import ZERO_SPLAT
        return ZERO_SPLAT(Operand(0))


@dataclass(frozen=True)
class NotProvenZeroSplat(NativeCondition):
    """Complement ZeroSplat, retaining negative zero and unknown values."""

    def native_call(self):
        return ~ZeroSplat().native_call()


@dataclass(frozen=True)
class StaticPrefixMask(NativeCondition):
    """Require the bound mask to be `create_mask` with a compile-time count.

    A `create_mask` predicate activates lanes [0, k), so a masked store with such
    a mask writes a contiguous low-bit prefix and needs no compaction. The store
    stream still needs the length as a scalar, which the lowering reads from the
    mask producer, so one registration serves every constant k. A runtime prefix
    length keeps the aligned store requirement instead.
    """

    def native_call(self):
        from definitions.constraints.native_api import STATIC_PREFIX_MASK
        return STATIC_PREFIX_MASK(Operand(0))


@dataclass(frozen=True)
class AllActiveMask(NativeCondition):
    """Require proof that every logical lane of one root mask is active.

    This is a value fact, independent of physical padding bits. Native matching
    accepts only all-true logical constants or a constant create_mask prefix
    covering its logical count, optionally through bounded, shape-preserving
    ensure-mask conversions. Dynamic or otherwise unknown masks do not match.
    """

    def native_call(self):
        from definitions.constraints.native_api import ALL_ACTIVE, KNOWN_ALL_ACTIVE
        return ALL_ACTIVE(Operand(0), KNOWN_ALL_ACTIVE)


@dataclass(frozen=True)
class NotProvenAllActiveMask(NativeCondition):
    """Match when AllActiveMask cannot be proven, including unknown masks.

    This is the complementary fallback branch, not proof of an inactive lane.
    Both conditions use the same native value-fact query.
    """

    def native_call(self):
        return ~AllActiveMask().native_call()


@dataclass(frozen=True)
class ExactMaskedRead:
    """Declare that physical reads are bounded by the active root-mask lanes.

    Unlike :class:`ReadEnvelope`, this contract is not a byte range: the
    addresses are runtime indexed values, so no static interval can describe
    the footprint.  The condition key attached through ``where`` names the root
    operand group that describes the access; its last operand name is the root
    mask.  The generator verifies the graph property that makes the runtime
    footprint free of speculative or padding-lane reads:

    * every physical node is either ODS ``Pure`` or one of
      the ODS-declared exact masked element reads; a non-pure access cannot hide under a
      non-read role;
    * every ``memoryRead`` node is one of the ODS-declared exact masked element reads and
      every such node uses the ``memoryRead`` role;
    * its mask operand is a pure mask expression whose top-level conjunction
      (``pto.pand`` nodes with an all-active ``pto.pset_b* PAT_ALL`` execution
      predicate) contains the root mask part, optionally through a
      adjacent-granularity ``pto.punpack``/``pto.ppack`` projection, a
      refining ``pto.pbitcast`` (source image lane ``l`` maps to result lane
      ``l * result_capacity / source_capacity``; lanes outside the source
      image are treated as possibly active until a positional window excludes
      them), or a ``pto.pdintlv_b*`` lane projection whose partner is provably
      all-false;
    * every other conjunction leaf is either a literal prefix
      (``pto.plt_b*`` or ``pto.pset_b* PAT_VL``) or a positional mask made
      from those prefixes, ``pnot``, ``pand``, and a constant lane comparison
      (``pto.vcmps`` over a compile-time ``vci``/``vdup``/``vand`` expression);
    * for a partial part, one of those prefix leaves equals the projected part's
      occupied/live-lane bound, so no padding lane is read;
    * every part of the root mask participates in a read.

    The conjunction may carry additional positional masks (for example the
    per-block interval masks used by an exact block-strided gather, or a sparse
    ``lane % stride == 0`` lattice).  They are restrictions, not alternatives:
    removing the root part or the live prefix is rejected.  For a sparse
    layout the validator evaluates the positional expression to the maximal
    lane set it can activate and requires that set to stay inside the layout's
    sparse live positions; the root mask and the partial-span prefix remain
    mandatory.  This keeps the contract generic instead of teaching the
    validator a specific operation's index or block mapping.

    This is a footprint contract, not an address-equivalence proof.  The
    descriptor names (``source``/``indices``/``mask`` and their variants) do
    not prove that a read's base and offsets are the root address operands;
    the independent indexed-memory oracle is responsible for that semantic
    comparison.  The lowering consumer therefore does not need a static
    address proof for the no-padding-lane claim: the hardware read is
    mask-gated per lane.  This is still an explicit contract, not a per-root
    bypass: a pattern that does not declare it keeps the legacy read-safety
    gate.
    """


@dataclass(frozen=True)
class RootMaskedRead(ExactMaskedRead):
    """Read exactly through the supplied physical root-mask parts.

    Matches native gather lowering: inactive physical lanes are not read.
    Padding is controlled by the input mask, not clipped by the consumer.
    Generation requires a direct root-mask operand on every physical read.
    """
