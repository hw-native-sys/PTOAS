# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate native predicate calls and adapt consumers without runtime text parsing."""

import json

from framework.model.native_calls import BOOL, NativeCondition, CppPredicate, ACTUAL_ATTRIBUTE, ROOT
from definitions.constraints.native_api import KNOWN_ALL_ACTIVE, READ_PROOF, is_read_proof


from framework.model.catalog_schema import FIELD_NAMES
from framework.model.spec_types import (
    AbsentAttr, NumericAttr, UnitAttr, EnumValue, render_cpp_type, render_enum, normalize_exact_attribute,
)
from definitions.constraints.constraint_definitions import (
    LoadPolicy,
    ExactMaskedRead,
    RootMaskedRead,
)

FIELDS = ("operandConditions", "attributeConstraints", "attributeConditions", "stateConditions")


def int64_literal(value):
    parsed = int(value)
    if not -(2**63) <= parsed < 2**63:
        raise ValueError(f"out of range i64: {value}")
    return "INT64_MIN" if parsed == -(2**63) else f"{parsed}LL"


def scalar_expr(index, condition):
    operand = f"op->getOperand({index})"
    if type(condition) is int:
        return f"(getScalarConstant({operand}) && *getScalarConstant({operand}) == {int64_literal(condition)})"
    raise ValueError(f"unsupported native scalar condition {condition}")


def operand_expr(indices, condition):
    if isinstance(condition, (LoadPolicy, ExactMaskedRead)):
        return "true"
    if isinstance(condition, NativeCondition):
        call = condition.native_call()
        if call.function.result == READ_PROOF:
            return "true"
        if call.function.result != BOOL:
            raise TypeError("operand condition requires bool or read proof result")
        return call.render(indices, {KNOWN_ALL_ACTIVE: "knownAllActive", ROOT: "op"})
    return scalar_expr(indices[0], condition)


def exact_attribute_expr(actual, value):
    value = normalize_exact_attribute(value)
    context = "op->getContext()"
    if isinstance(value, AbsentAttr):
        if value.default is None:
            return f"!{actual}"
        return f"(!{actual} || {exact_attribute_expr(actual, value.default)})"
    if isinstance(value, UnitAttr):
        return f"isa_and_nonnull<UnitAttr>({actual})"
    if isinstance(value, NumericAttr):
        cls = "FloatAttr" if value.type.kind == "float" else "IntegerAttr"
        literal = repr(value.value) if value.type.kind == "float" else int64_literal(value.value)
        return f"({actual} == {cls}::get({render_cpp_type(value.type, context)}, {literal}))"
    if isinstance(value, EnumValue):
        return f"({actual} == {render_enum(value, context)})"
    if isinstance(value, str):
        return f"({actual} == StringAttr::get({context}, {json.dumps(value)}))"
    raise ValueError(f"unsupported native exact attribute {value!r}")


def attribute_expr(name, condition, exact=False):
    actual = f"op->getAttr({json.dumps(name)})"
    if exact:
        return exact_attribute_expr(actual, condition)
    if not isinstance(condition, NativeCondition):
        raise TypeError("attribute predicate requires a native condition")
    call = condition.native_call()
    if call.function.result != BOOL:
        raise TypeError("attribute predicate requires a boolean result")
    return call.render((), {ACTUAL_ATTRIBUTE: actual, ROOT: "op"})


def _condition_expr(name, key, condition):
    if name != "stateConditions":
        return attribute_expr(key, condition, name == "attributeConstraints")
    call = condition.native_call()
    if call.function.result != BOOL:
        raise TypeError("state predicate requires a boolean result")
    return call.render((), {ROOT: "op"})


def _condition_function(name, values):
    match_code = []
    function = {
        "attributeConstraints": "matchesExactAttributes",
        "attributeConditions": "matchesNativeAttributes",
        "stateConditions": "matchesVMIPATStateConditions",
    }[name]
    match_code.append(f"static bool {function}(Operation* op, NativeConditionSet conditions) {{")
    match_code.append("switch (conditions.index) {")
    for text, index in values.items():
        entries = ((None, value) for value in text) if name == "stateConditions" else text
        expressions = (_condition_expr(name, key, condition) for key, condition in entries)
        expression = " && ".join(expressions) or "true"
        match_code.append(f"case {index}: return {expression};")
    match_code.append('default: llvm::report_fatal_error("invalid generated condition set"); } }')
    return match_code


def _native_conditions(rows):
    conditions_used = set()
    for row in rows:
        for name in ("operandConditions", "attributeConditions", "stateConditions"):
            values = row[FIELD_NAMES.index(name)]
            conditions = values if name == "stateConditions" else (value for _, value in values)
            conditions_used.update(condition for condition in conditions if isinstance(condition, NativeCondition))
    return conditions_used


def generate(rows, column, lines):
    assignments = {}
    functions = {condition.native_call().function for condition in _native_conditions(rows)}
    ordered_functions = sorted(functions, key=lambda item: item.symbol)
    match_code = [function.definition() for function in ordered_functions if isinstance(function, CppPredicate)]
    match_code += [function.signature_check() for function in ordered_functions]
    for name in FIELDS:
        field = FIELD_NAMES.index(name)
        values = {(): 0}
        ids = [values.setdefault(row[field], len(values)) for row in rows]
        column("field" + str(field), ids, lines)
        assignments[field] = f"{{static_cast<uint32_t>(field{field}(index))}}"
        if name == "operandConditions":
            match_code += operand_functions(values)
        else:
            match_code += _condition_function(name, values)
    return assignments, "\n".join(match_code) + "\n"


def operand_functions(values):
    code = [
        "StringRef getVMIPATRejectedOperandCondition(Operation* op, NativeConditionSet conditions, "
        "llvm::function_ref<bool(Value)> knownAllActive) {",
        "switch (conditions.index) {",
    ]
    for text, index in values.items():
        code.append(f"case {index}:")
        for key, value in text:
            expression = operand_expr(key, value)
            if expression == "true":
                continue
            maximum = max(key)
            operands = ",".join(map(str, key))
            description = value.diagnostic() if isinstance(value, NativeCondition) else f"equals {value}"
            diagnostic = json.dumps(f"operands {operands}: {description}")
            code.append(f"if (op->getNumOperands() <= {maximum} || !({expression})) {{ return {diagnostic}; }}")
        code.append("return {};")
    code += [
        'default: llvm::report_fatal_error("invalid generated operand conditions"); } }',
        "bool matchesVMIPATOperandConditions(Operation* op, NativeConditionSet conditions, "
        "llvm::function_ref<bool(Value)> knownAllActive) {",
        "return getVMIPATRejectedOperandCondition(op, conditions, knownAllActive).empty(); }",
    ]
    for function, predicate in (
        ("hasNativeReadEnvelope", is_read_proof),
        ("hasNativeMaskedRead", is_exact_masked_read),
    ):
        code += [f"bool {function}(NativeConditionSet conditions) {{ switch (conditions.index) {{"]
        selected = [i for text, i in values.items() if any(predicate(value) for _, value in text)]
        code += [f"case {i}:" for i in selected]
        code += ["return true; default: return false; } }"]
    return code + _read_safety_function(values)


def is_exact_masked_read(condition):
    return isinstance(condition, ExactMaskedRead)


def _read_safety_function(values):
    code = [
        "PTOReadEnvelopeProof getVMIPATReadSafety(Operation* op, NativeConditionSet conditions, "
        "VMILoadSafetyPolicy policy) {",
        "using Status = PTOReadEnvelopeStatus;",
        "PTOReadEnvelopeProof result{Status::Proven, {}};",
        "switch (conditions.index) {",
    ]
    for text, index in values.items():
        code += [f"case {index}: {{"]
        exact = False
        root = False
        envelope = False
        for key, condition in text:
            if isinstance(condition, LoadPolicy):
                want = str(condition.mode == "error").lower()
                code += [
                    f"if ((policy == VMILoadSafetyPolicy::Error) != {want}) {{",
                    'return {Status::Disproven, "generated recipe is unavailable under the selected '
                    'load-safety policy"}; }',
                ]
            elif isinstance(condition, RootMaskedRead):
                root = True
            elif isinstance(condition, ExactMaskedRead):
                exact = True
            elif is_read_proof(condition):
                envelope = True
                code.extend(_read_envelope(key, condition))
        code += [
            f"return finishReadSafety(result, {str(exact).lower()}, {str(root).lower()}, {str(envelope).lower()}); }}"
        ]
    code += ['default: llvm::report_fatal_error("invalid generated read conditions"); } }']
    return code


def _read_envelope(key, condition):
    call = condition.native_call()
    expression = call.render(key, {})
    return [
        f"if (op->getNumOperands() <= {max(key)}) {{",
        'return {Status::Disproven, "malformed generated read envelope operands"}; }',
        f"{{ auto proof = {expression};",
        "if (proof.status == Status::Disproven) { return proof; }",
        "if (proof.status == Status::Unknown) { result = proof; } }",
    ]
