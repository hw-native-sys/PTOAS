# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pattern decorator registration, separate from symbolic graph types."""

import inspect
import re
from itertools import product

from vmipat_framework import (
    Rule, AlignedAddress, ConstantRange, StaticReadExtent, ReadEnvelope, LoadPolicy,
    ExactMaskedRead, AllActiveMask, NotProvenAllActiveMask, ZeroSplat,
    NotProvenZeroSplat, StaticPrefixMask, AttributePredicate, ModuleState, PATTERN_TYPE_SPECS,
    ScalarSpec, COUNT_SYMBOL, IdentityMemRefSpec, ContiguousMemRefSpec,
)


class PatternAPI:
    """Register named patterns and expand finite pattern families."""

    def __init__(self, registry):
        self.registry = registry

    def __call__(
        self,
        root,
        *,
        N,
        attrs=None,
        name=None,
        where=None,
        attribute_conditions=None,
        sources=None,
        results=None,
        state=None,
        assignment=True,
    ):
        self._validate_pattern_domain(N, name, assignment)
        domains = _attribute_domains(attrs)
        raw_conditions, conditions = _operand_conditions(where)
        parsed_attribute_conditions = _attribute_predicates(attribute_conditions)
        encoded_state = _module_predicates(state)
        _validate_operand_conditions(raw_conditions)

        def register(lowering):
            prefix = lowering.__name__ if name is None else name
            signature = inspect.signature(lowering)
            parameters = list(signature.parameters.values())
            explicit_sources = _explicit_ports(sources, "sources")
            explicit_results = _explicit_ports(results, "results")
            source_specs, result_specs = _pattern_ports(
                signature, parameters, explicit_sources, explicit_results, domains
            )
            for variant_sources, attributes, suffix in _pattern_variants(source_specs, result_specs, domains):
                for count in N:
                    self.registry.rules.append(
                        Rule(
                            f"{prefix}{suffix}_{count}",
                            root,
                            count,
                            variant_sources,
                            result_specs,
                            lowering,
                            attributes,
                            conditions,
                            parsed_attribute_conditions,
                            encoded_state,
                            assignment,
                        )
                    )
            return lowering

        return register

    def family(self, specs):
        return self.registry.family(specs)

    def _validate_pattern_domain(self, counts, name, assignment):
        if not isinstance(assignment, bool):
            raise TypeError("pattern assignment eligibility must be boolean")
        if not counts or any(count not in self.registry.legal_counts for count in counts):
            raise ValueError(f"pattern element counts must be in {sorted(self.registry.legal_counts)}")
        if name is not None and (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name)):
            raise ValueError("pattern name must be a nonempty ASCII identifier")


def _attribute_domains(attrs):
    domains = tuple(
        sorted((key, value if isinstance(value, tuple) else (value,)) for key, value in (attrs or {}).items())
    )
    if any(
        not isinstance(key, str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
        or not values
        or any(value is None or value == "" for value in values)
        for key, values in domains
    ):
        raise ValueError("root attribute conditions need nonempty identifier names and values")
    return domains


ENCODED_OPERAND_CONDITIONS = (
    AlignedAddress, ConstantRange, StaticReadExtent, ReadEnvelope, LoadPolicy, ExactMaskedRead,
    AllActiveMask, NotProvenAllActiveMask, ZeroSplat, NotProvenZeroSplat, StaticPrefixMask,
)
ADDRESS_CONDITIONS = frozenset(
    f"{prefix}aligned{alignment}"
    for prefix in ("", "not_")
    for alignment in (2, 4, 16, 32, 64, 128)
)


def _operand_conditions(where):
    raw_conditions = []
    conditions = []
    if isinstance(where, AlignedAddress):
        entries = ((where.operands, where),)
    elif isinstance(where, (tuple, list)):
        if any(not isinstance(item, AlignedAddress) for item in where):
            raise ValueError("a condition sequence requires bound operand predicates")
        entries = tuple((item.operands, item) for item in where)
    else:
        entries = sorted((where or {}).items())
    for key, value in entries:
        if not isinstance(key, str):
            raise ValueError("operand condition names must be strings")
        values = value if isinstance(value, tuple) else (value,)
        for condition in values:
            if isinstance(condition, AlignedAddress) and key != condition.operands:
                raise ValueError("address condition operands disagree with its binding")
            raw_conditions.append((key, condition))
            encoded = condition.encode() if isinstance(condition, ENCODED_OPERAND_CONDITIONS) else condition
            conditions.append((key, encoded))
    return tuple(raw_conditions), tuple(conditions)


def _attribute_predicates(attribute_conditions):
    raw_attribute_conditions = tuple(
        (key, condition)
        for key, value in sorted((attribute_conditions or {}).items())
        for condition in (value if isinstance(value, tuple) else (value,))
    )
    if any(
        not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
        for key, _ in raw_attribute_conditions
    ):
        raise ValueError("attribute condition names must be identifiers")
    if any(not isinstance(condition, AttributePredicate) for _, condition in raw_attribute_conditions):
        raise ValueError("unsupported root attribute predicate")
    parsed_attribute_conditions = tuple((key, condition.encode()) for key, condition in raw_attribute_conditions)
    return parsed_attribute_conditions


def _module_predicates(state):
    raw_state = () if state is None else ((state,) if isinstance(state, ModuleState) else tuple(state))
    if any(not isinstance(condition, ModuleState) for condition in raw_state):
        raise ValueError("unsupported module state predicate")
    encoded_state = tuple(condition.encode() for condition in raw_state)
    if len(set(encoded_state)) != len(encoded_state):
        raise ValueError("duplicate module state predicate")
    return encoded_state


def _validate_operand_conditions(raw_conditions):
    names = tuple(ADDRESS_CONDITIONS) + ("positive", "positive_if_constant", "nonconstant")
    for key, value in raw_conditions:
        if isinstance(value, ENCODED_OPERAND_CONDITIONS):
            continue
        if not isinstance(key, str):
            raise ValueError("unsupported operand constant condition")
        if value not in names and not (isinstance(value, int) and value >= 0):
            raise ValueError("unsupported operand constant condition")


def _explicit_ports(value, label):
    """Normalize an explicit variadic port declaration.

    A single ``VReg``/``Mask``/``Scalar`` spec is accepted for a
    one-port side; a sequence declares every logical operand/result in
    order.  This is the generic alternative to inspecting a Python
    function signature when the arity is finite but large.
    """
    if value is None:
        return None
    specs = (value,) if isinstance(value, PATTERN_TYPE_SPECS) else tuple(value)
    if any(not isinstance(spec, PATTERN_TYPE_SPECS) for spec in specs):
        raise TypeError(f"explicit pattern {label} need VReg, Mask, or Scalar specs")
    return specs


def _annotated_operands(parameters):
    source_specs = []
    attribute_parameters = []
    for parameter in parameters:
        if not isinstance(parameter.annotation, PATTERN_TYPE_SPECS):
            attribute_parameters.append(parameter)
        elif attribute_parameters:
            raise ValueError("typed operands must precede root attributes")
        else:
            source_specs.append(parameter.annotation)
    return tuple(source_specs), attribute_parameters


def _explicit_attribute_parameters(parameters, domains):
    # The function may use ``def lowering(*parts)`` or one
    # positional parameter per source group: arity lives in the
    # explicit declaration, so positional parameters are not
    # attributes.  Only a keyword-bindable parameter named after a
    # declared root attribute is an attribute parameter.
    attribute_names = {key for key, _ in domains}
    attribute_parameters = []
    for parameter in parameters:
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if parameter.name in attribute_names:
            attribute_parameters.append(parameter)
    if any(isinstance(parameter.annotation, PATTERN_TYPE_SPECS) for parameter in parameters):
        raise TypeError("explicit pattern ports cannot be combined with annotated operands")
    return attribute_parameters


def _pattern_ports(signature, parameters, explicit_sources, explicit_results, domains):
    if explicit_sources is None:
        source_specs, attribute_parameters = _annotated_operands(parameters)
    else:
        source_specs = explicit_sources
        attribute_parameters = _explicit_attribute_parameters(parameters, domains)
    if not {p.name for p in attribute_parameters}.issubset({key for key, _ in domains}):
        raise ValueError("pattern parameters must match root attributes")
    if explicit_sources is not None:
        named = {key: object() for key, _ in domains if key in signature.parameters}
        signature.bind(*(object() for _ in source_specs), **named)
    if explicit_results is None:
        declared = signature.return_annotation
        result_specs = declared if isinstance(declared, tuple) else (declared,)
    else:
        if signature.return_annotation is not inspect.Signature.empty:
            raise TypeError("explicit pattern results cannot be combined with a return annotation")
        result_specs = explicit_results
    if any(not isinstance(result, PATTERN_TYPE_SPECS) for result in result_specs):
        raise TypeError("pattern operand and result need VReg or Mask annotations")
    for spec in source_specs + result_specs:
        if isinstance(spec, ScalarSpec):
            continue
        if spec.count is not COUNT_SYMBOL and not isinstance(spec.count, int):
            raise ValueError("pattern annotations need a count symbol or a fixed count")
    return source_specs, result_specs


def _pattern_variants(source_specs, result_specs, domains):
    """Expand scalar and attribute axes without changing registration order."""
    scalar_axes = []
    for index, spec in enumerate(source_specs):
        # Memref specs subclass ScalarSpec but are not scalar type domains.
        if isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec)):
            continue
        if isinstance(spec, ScalarSpec) and isinstance(spec.type, tuple):
            scalar_axes.append((index, spec.type))
    if any(isinstance(spec, ScalarSpec) and isinstance(spec.type, tuple) for spec in result_specs):
        raise ValueError("scalar result domains need an explicit concrete result type")
    for scalar_types in product(*(types for _, types in scalar_axes)):
        concrete_sources = list(source_specs)
        for (index, _), typ in zip(scalar_axes, scalar_types):
            concrete_sources[index] = ScalarSpec(typ)
        type_suffix = "".join(
            f"_arg{index}_{typ.encode('utf-8').hex()}"
            for (index, types), typ in zip(scalar_axes, scalar_types)
            if typ != types[0]
        )
        for values in product(*(domain for _, domain in domains)):
            attributes = tuple((key, value) for (key, _), value in zip(domains, values))
            suffix = (
                "".join(f"_{key}_{str(value).lower()}" for key, value in attributes)
                if any(len(domain) > 1 for _, domain in domains)
                else ""
            )
            yield tuple(concrete_sources), attributes, type_suffix + suffix
