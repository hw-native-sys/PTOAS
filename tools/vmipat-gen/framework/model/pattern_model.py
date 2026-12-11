# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pattern type specifications, finite registration model and expansion context. No concrete constraint semantics."""

import inspect
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import product
from framework.model.spec_layouts import Layout
from framework.model.spec_types import MaskGranularity, TypeRef, normalize_type, type_spelling
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

active_rule_count = ContextVar("vmipat_rule_count")
LAYOUT_REARRANGEMENT_ROLE = "layoutRearrangement"
MERGE_ROLE = "merge"


def current_rule_count():
    """Return the concrete N for the rule currently being expanded."""
    return active_rule_count.get()


def carrier_compute_role(part_index, element_bits):
    """Charge only carriers beyond the contiguous arithmetic baseline.

    Call once on the arithmetic node for each result part. Predicate setup,
    shared constants and auxiliary semantic nodes keep their own roles.
    """
    lanes = PHYSICAL_VREG_BITS // element_bits
    dense_parts = (current_rule_count() + lanes - 1) // lanes
    return "compute" if part_index >= dense_parts else "semantic"


class _CountSymbol:
    pass


N = _CountSymbol()
COUNT_SYMBOL = N


@dataclass(frozen=True)
class VRegSpec:
    count: object
    element: TypeRef
    layout: Layout

    def __post_init__(self):
        object.__setattr__(self, "element", normalize_type(self.element))
        if not isinstance(self.layout, Layout):
            raise TypeError("VReg requires a structured Layout")

    def type_name(self, count):
        lanes = count if self.count is N else self.count
        return (f"!pto.vmi.vreg<{lanes}x{type_spelling(self.element)}, "
                f"#pto.vmi.layout<{self.layout}>>")


class VReg:
    @classmethod
    def __class_getitem__(cls, args):
        return VRegSpec(*args)


@dataclass(frozen=True)
class MaskSpec:
    count: object
    granularity: MaskGranularity
    layout: Layout

    def __post_init__(self):
        if not isinstance(self.granularity, MaskGranularity):
            raise TypeError("Mask granularity must be a MaskGranularity, not text")
        if not isinstance(self.layout, Layout):
            raise TypeError("Mask requires a structured Layout")

    def type_name(self, count):
        lanes = count if self.count is N else self.count
        return f"!pto.vmi.mask<{lanes}x{self.granularity.ods_value}, #pto.vmi.layout<{self.layout}>>"


class Mask:
    @classmethod
    def __class_getitem__(cls, args):
        return MaskSpec(*args)


@dataclass(frozen=True)
class ScalarSpec:
    type: TypeRef

    def __post_init__(self):
        normalized = (tuple(normalize_type(item) for item in self.type)
                      if isinstance(self.type, tuple) else normalize_type(self.type))
        object.__setattr__(self, "type", normalized)

    def type_name(self, count):
        return type_spelling(self.type)


@dataclass(frozen=True)
class IdentityMemRefSpec(ScalarSpec):
    """A ranked identity memref bound to a physical pointer of the given type."""

    def type_name(self, count):
        return f"identity_memref:{type_spelling(self.type)}"


class IdentityMemRef:
    @classmethod
    def __class_getitem__(cls, pointer_type):
        if not isinstance(pointer_type, TypeRef) or pointer_type.kind != "pointer":
            raise ValueError("identity memref needs a physical PTO pointer type")
        return IdentityMemRefSpec(normalize_type(pointer_type))


@dataclass(frozen=True)
class ContiguousMemRefSpec(ScalarSpec):
    """Identity memref or rank-one unit-stride view with a static offset."""

    def type_name(self, count):
        return f"contiguous_memref:{type_spelling(self.type)}"


class ContiguousMemRef:
    @classmethod
    def __class_getitem__(cls, pointer_type):
        if not isinstance(pointer_type, TypeRef) or pointer_type.kind != "pointer":
            raise ValueError("contiguous memref needs a physical PTO pointer type")
        return ContiguousMemRefSpec(normalize_type(pointer_type))


class Scalar:
    """A concrete scalar type or finite operand type domain.

    Tuple domains expand at registration. The lowering reads each concrete
    input Value.type; unrelated fixed scalar ports retain their own types.
    The first type retains the base name; other variants add a type suffix.
    """

    @classmethod
    def __class_getitem__(cls, typ):
        values = typ if isinstance(typ, tuple) else (typ,)
        if not values or len(set(values)) != len(values):
            raise ValueError("scalar domain needs distinct types")
        for value in values:
            normalize_type(value)
        return ScalarSpec(typ)


PATTERN_TYPE_SPECS = (VRegSpec, MaskSpec, ScalarSpec)


@dataclass(frozen=True)
class Rule:
    pattern: str
    op: str
    count: int
    sources: tuple
    results: tuple
    lowering: object
    attributes: tuple = ()
    operand_conditions: tuple = ()
    attribute_conditions: tuple = ()
    # Encoded :class:`ModuleState` predicates.  The shared candidate matcher
    # checks these against the owning module before matching any port.
    state_conditions: tuple = ()
    # Direct lowering may accept more signatures than layout assignment offers.
    assignment: bool = True

    @property
    def source(self):
        """Compatibility view for the original unary pattern API."""
        if len(self.sources) != 1:
            raise AttributeError("multi-operand pattern has no singular source")
        return self.sources[0]

    def emit(self, inputs, source_parts):
        parameters = inspect.signature(self.lowering).parameters
        groups = []
        offset = 0
        for parts in source_parts:
            size = len(parts)
            groups.append(tuple(inputs[offset:offset + size]))
            offset += size
        if offset != len(inputs):
            raise ValueError(f"source group arity disagrees for {self.pattern}")
        named = {key: value for key, value in self.attributes if key in parameters}
        token = active_rule_count.set(self.count)
        try:
            return self.lowering(*groups, **named)
        finally:
            active_rule_count.reset(token)


@dataclass(frozen=True)
class FamilyLayout:
    """One layout axis value in a finite pattern family."""

    name: str
    counts: tuple = ()


@dataclass(frozen=True)
class FamilySpec:
    """A generic finite family domain.

    The framework deliberately knows only the axes.  Operation-specific
    legality and lowering choices stay in the expander callback.
    """

    roots: tuple
    elements: tuple
    layouts: tuple
    counts: tuple
    metadata: tuple = ()

    def __post_init__(self):
        roots = (self.roots,) if isinstance(self.roots, str) else tuple(self.roots)
        layouts = tuple(layout if isinstance(layout, FamilyLayout) else FamilyLayout(layout) for layout in self.layouts)
        object.__setattr__(self, "roots", roots)
        object.__setattr__(self, "layouts", layouts)
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "counts", tuple(self.counts))
        object.__setattr__(self, "metadata", tuple(self.metadata))


@dataclass(frozen=True)
class FamilyContext:
    """Concrete axes passed to a family expander."""

    root: str
    element: TypeRef
    bits: int
    layout: Layout
    counts: tuple
    metadata: tuple


@dataclass(frozen=True)
class FamilyCase:
    """One or more concrete patterns returned by a family expander."""

    lowering: object
    counts: tuple = ()
    attrs: dict = None
    attribute_conditions: dict = None
    state: tuple = None
    assignment: bool = True


class Registry:
    def __init__(self, legal_counts):
        self.legal_counts = legal_counts
        self.rules = []
        from framework.model.pattern_registration import PatternAPI

        self.pattern = PatternAPI(self)

    def family(self, specs):
        """Expand generic finite axes and register the returned cases.

        ``specs`` is a sequence of :class:`FamilySpec`.  The callback receives
        a :class:`FamilyContext` and returns a ``FamilyCase`` or an iterable of
        cases.  It may return ``None`` for an unsupported axis combination.
        No operation names, operand counts, mask rules, or naming policy are
        encoded here; those remain visible in the family declaration/callback.
        """
        specs = tuple(specs)
        if not specs:
            raise ValueError("pattern family needs at least one domain")

        def register(expander):
            for spec in specs:
                if not isinstance(spec, FamilySpec):
                    raise TypeError("pattern family domains need FamilySpec values")
                for root, (element, bits), layout in product(spec.roots, spec.elements, spec.layouts):
                    counts = layout.counts or spec.counts
                    context = FamilyContext(root, element, bits, layout.name, counts, spec.metadata)
                    self._register_family_cases(expander, context)
            return expander

        return register

    def _register_family_cases(self, expander, context):
        cases = expander(context)
        if cases is None:
            return
        if isinstance(cases, FamilyCase):
            cases = (cases,)
        else:
            cases = tuple(cases)
        for case in cases:
            if not isinstance(case, FamilyCase):
                raise TypeError("family expanders must return FamilyCase values")
            case_counts = case.counts or context.counts
            self.pattern(
                context.root,
                N=case_counts,
                attrs=case.attrs,
                attribute_conditions=case.attribute_conditions,
                state=case.state,
                assignment=case.assignment,
            )(case.lowering)
