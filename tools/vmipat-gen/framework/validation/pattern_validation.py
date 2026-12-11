# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Existing root, binding and candidate validation; no CLI or pattern-library dependency."""

from definitions.representations.arity_contract import validate_layout_domain
from definitions.constraints.constraint_definitions import (
    LoadPolicy, ExactMaskedRead,
)
from framework.model.native_calls import NativeCondition
from framework.model.pattern_model import N, VRegSpec, MaskSpec
from framework.model.pattern_registration import _validate_operand_conditions
from framework.model.representation import physical_source_groups
from framework.validation.read_contract import validate_read_contract


def _is_supported_attribute_condition(condition):
    return isinstance(condition, NativeCondition)


def validate_condition_definitions(rules):
    """Resolve definitions before graph workers start; the constraint owns its checks."""
    conditions = {
        condition
        for rule in rules
        for _, condition in rule.attribute_conditions
    }
    for condition in conditions:
        condition.validate_definition()


def _validate_root_operands(rule, schema):
    # ODS optional operands may be absent. Positional binding is unambiguous
    # only when omitted optional groups form a suffix of the operand list.
    required_operands = tuple(field for field in schema.operands if not field.variadic and not field.optional)
    variadic_operands = tuple(field for field in schema.operands if field.variadic)
    valid_source_count = len(rule.sources) >= len(required_operands)
    if not variadic_operands:
        valid_source_count = valid_source_count and len(rule.sources) <= len(schema.operands)
        omitted = schema.operands[len(rule.sources):]
        valid_source_count = valid_source_count and all(field.optional for field in omitted)
    elif len(variadic_operands) != 1 or not schema.operands[-1].variadic:
        raise ValueError(f"unsupported variadic operand position: {rule.op}")
    if not valid_source_count or any(field.kind != "value" for field in schema.operands):
        raise ValueError(f"root operand groups disagree with ODS: {rule.op}")


def _root_bound_attributes(rule, schema, graph):
    if graph is None:
        return set()
    from framework.model.graph_model import (AttrElement)

    bound_attrs = set()
    for node in graph.nodes:
        for _, value in node.attrs:
            if isinstance(value, AttrElement):
                bound_attrs.add(value.name)
    bound_attrs.update(graph.consumed_root_attributes)
    bound_attrs.update(binding[0] for binding in graph.dense_run_bindings.values())
    if not bound_attrs <= {field.name for field in schema.attrs}:
        raise ValueError(f"unknown root attribute binding: {rule.pattern}")
    return bound_attrs


def _validate_root_results(rule, schema):
    if any(field.variadic for field in schema.results):
        if len(schema.results) != 1 or not rule.results:
            raise ValueError(f"root result arity disagrees with ODS: {rule.op}")
    elif len(rule.results) < sum(not field.optional for field in schema.results) or len(rule.results) > len(
        schema.results
    ):
        raise ValueError(f"root result arity disagrees with ODS: {rule.op}")


def validate_root(rule, schemas, graph=None, source_groups=None):
    schema = schemas[rule.op]
    _validate_root_operands(rule, schema)
    declared_attrs = {name for name, _ in rule.attributes}
    bound_attrs = _root_bound_attributes(rule, schema, graph)
    required_attrs = {field.name for field in schema.attrs if not field.optional}
    # An exact boolean splat fixes the entire payload without a scalar binding.
    # Shape-only predicates (DenseSplat/NonSplat) do not determine its value.
    fixed_attrs = {
        name
        for name, condition in rule.attribute_conditions
        if condition.fixes_attribute_value
    }
    if not required_attrs <= declared_attrs | bound_attrs | fixed_attrs:
        raise ValueError(f"unsupported root attributes: {rule.op}")
    _validate_root_results(rule, schema)
    if not {name for name, _ in rule.attributes} <= {field.name for field in schema.attrs}:
        raise ValueError(f"unknown root attribute: {rule.pattern}")
    attribute_names = {field.name for field in schema.attrs}
    for name, condition in rule.attribute_conditions:
        if name not in attribute_names or not _is_supported_attribute_condition(condition):
            raise ValueError(f"unknown root attribute condition: {rule.pattern}")
    _validate_root_operand_conditions(rule, schema)
    if graph is not None:
        if source_groups is None:
            source_groups = physical_source_groups(rule)
        validate_read_contract(rule, schema, graph, source_groups)


def exact_root_attributes(rule, schema):
    """Generate matching constraints from ODS fields, with no attribute-name table."""
    from framework.model.spec_types import AbsentAttr, normalize_exact_attribute
    attributes = dict(rule.attributes)
    conditions = dict(rule.attribute_conditions)
    for field in schema.attrs:
        if field.name not in attributes and field.optional and field.name not in conditions:
            attributes[field.name] = AbsentAttr(field.absent_string_value)
    fields = {field.name: field for field in schema.attrs}
    return tuple(sorted((name, normalize_exact_attribute(value, fields[name].integer_value_type))
                        for name, value in attributes.items()))


def _validate_candidate_layouts(rule):
    for direction, ports in (("source", rule.sources), ("result", rule.results)):
        for index, spec in enumerate(ports):
            if not isinstance(spec, (VRegSpec, MaskSpec)):
                continue
            count = rule.count if spec.count is N else spec.count
            try:
                validate_layout_domain(count, spec.layout)
            except ValueError as error:
                raise ValueError(
                    f"{rule.pattern}: invalid {direction}[{index}] layout (count={count}, {spec.layout}): {error}"
                ) from error


def validate_pattern_candidates(rules):
    """Allow competing implementations, but require an unambiguous selected ID.

    Layout assignment records the selected implementation ID, and lowering
    checks that ID against the final ports. Matching signatures may therefore
    have different graphs and costs; neither registration order nor signature
    deduplication may discard those alternatives.
    """
    identifiers = set()
    for rule in rules:
        if rule.pattern in identifiers:
            raise ValueError(f"duplicate VMI pattern identifier: {rule.pattern}")
        identifiers.add(rule.pattern)
        _validate_candidate_layouts(rule)


def validate_unique_signatures(rules):
    """Optional family-test invariant for domains with one graph per signature.

    The complete catalog uses validate_pattern_candidates instead: distinct
    implementation IDs can intentionally share the same matching signature.
    """
    seen = {}
    for rule in rules:
        attributes = tuple(sorted(rule.attributes))
        signature = (
            rule.op,
            tuple(spec.type_name(rule.count) for spec in rule.sources),
            tuple(spec.type_name(rule.count) for spec in rule.results),
            attributes,
            rule.operand_conditions,
            rule.attribute_conditions,
            getattr(rule, "state_conditions", ()),
        )
        previous = seen.setdefault(signature, rule.pattern)
        if previous != rule.pattern:
            raise ValueError(f"duplicate concrete VMI signature: {previous} and {rule.pattern}")


def _validate_root_operand_conditions(rule, schema):
    _validate_operand_conditions(rule.operand_conditions)
    operand_names = {field.name for field in schema.operands}
    for name, value in rule.operand_conditions:
        operands = (name,) if isinstance(name, str) else name
        if isinstance(value, NativeCondition):
            try:
                value.native_call().validate_operands(operands, schema, rule.sources)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{rule.pattern}: {error}") from error
            continue
        if isinstance(value, ExactMaskedRead):
            if len(operands) < 2:
                raise ValueError(f"exact masked read condition needs a source and mask: {rule.pattern}")
            if not set(operands) <= operand_names:
                raise ValueError(f"unknown root operand condition: {rule.pattern}")
            continue
        expected_count = 2 if isinstance(value, LoadPolicy) else 1
        if not set(operands) <= operand_names or len(operands) != expected_count:
            raise ValueError(f"unknown root operand condition: {rule.pattern}")

