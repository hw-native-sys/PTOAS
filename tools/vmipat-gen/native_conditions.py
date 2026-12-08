# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate native predicate calls and adapt consumers without runtime text parsing."""

import json
import re


from catalog_schema import FIELD_NAMES

STRING_ATTRIBUTES = ("rounding", "saturate", "pmode", "predicate", "order")
FIELDS = (*STRING_ATTRIBUTES, "operandConditions", "attributeConstraints", "attributeConditions", "stateConditions")


def items(text):
    return [item.split("=", 1) for item in text.split(";") if item]


def int64_literal(value):
    parsed = int(value)
    if not -(2**63) <= parsed < 2**63:
        raise ValueError(f"out of range i64: {value}")
    return "INT64_MIN" if parsed == -(2**63) else f"{parsed}LL"


def scalar_expr(index, condition):
    operand = f"op->getOperand({index})"
    if condition == "nonconstant":
        return f"!getScalarConstant({operand})"
    if condition == "positive_if_constant":
        return f"(!getScalarConstant({operand}) || *getScalarConstant({operand}) > 0)"
    if condition == "positive":
        return f"(getScalarConstant({operand}) && *getScalarConstant({operand}) > 0)"
    if condition.startswith(("range:", "range_if_constant:")):
        kind, minimum, maximum, step = condition.split(":")
        fallback = "true" if kind == "range_if_constant" else "false"
        if int(step) <= 0:
            raise ValueError(f"invalid range step: {step}")
        return (
            f"nativeConstantRange<{int64_literal(step)}>({operand}, {int64_literal(minimum)}, "
            f"{int64_literal(maximum)}, {fallback})"
        )
    if condition.isdecimal():
        return f"(getScalarConstant({operand}) && *getScalarConstant({operand}) == {int(condition)}LL)"
    raise ValueError(f"unsupported native scalar condition {condition}")


def operand_expr(indices, condition):
    indexes = [int(value) for value in indices.split(",")]
    if condition.startswith(("read_envelope:", "load_policy:", "exact_masked_read")):
        return "true"
    if condition == "root_masked_read":
        return "true"
    if condition.startswith("static_read_extent:"):
        return f"nativeStaticReadExtent(op, {indexes[0]}, {indexes[1]}, {int(condition.split(':')[1])}LL)"
    address = re.fullmatch(r"(not_)?aligned([0-9]+)", condition)
    if address:
        negate = "true" if address[1] else "false"
        return f"nativeAddressAlignment(op, {indexes[0]}, {indexes[1]}, {int(address[2])}, {negate})"
    index = indexes[0]
    if condition in ("all_active_mask", "not_proven_all_active_mask"):
        negate = "!" if condition.startswith("not_") else ""
        return f"{negate}nativeAllActive(op->getOperand({index}), knownAllActive)"
    if condition.startswith("static_prefix_mask:"):
        active = int(condition.split(":")[1])
        return f"isVMIPATStaticPrefixMask(op->getOperand({index}), {active})"
    if condition in ("zero_splat", "not_proven_zero_splat"):
        negate = "!" if condition.startswith("not_") else ""
        return f"{negate}isZeroPassthru(op->getOperand({index}))"
    return scalar_expr(index, condition)


def enum_classes(ods):
    """Read enum spelling and C++ names from ODS records, never generated C++."""
    result = {}
    for record in ods.values():
        if not isinstance(record, dict) or "EnumAttr" not in record.get("!superclasses", ()):
            continue
        enum = ods[record["enum"]["def"]]
        cases = {ods[item["def"]]["str"]: ods[item["def"]]["symbol"] for item in enum["enumerants"]}
        result[record["mnemonic"]] = (
            record["cppNamespace"] + "::" + record["cppClassName"],
            enum["cppNamespace"] + "::" + enum["className"],
            cases,
        )
    return result


def attribute_expr(name, condition, enums, exact=False):
    actual = f"op->getAttr({json.dumps(name)})"
    if exact:
        if condition == "unit":
            return f"isa_and_nonnull<UnitAttr>({actual})"
        integer = re.fullmatch(r"(-?[0-9]+) : (s?i|ui)([0-9]+)", condition)
        if integer:
            value, signed, width = integer.groups()
            sign = {"i": "Signless", "si": "Signed", "ui": "Unsigned"}[signed]
            return (
                f"({actual} == IntegerAttr::get(IntegerType::get(op->getContext(), {width}, "
                f"IntegerType::{sign}), {value}LL))"
            )
        raise ValueError(f"unsupported native exact attribute {condition}")
    if condition in ("dense_splat", "dense_non_splat"):
        flag = "true" if condition == "dense_splat" else "false"
        return f"nativeDenseSplat({actual}, {flag})"
    if condition.startswith("dense_bool_splat:"):
        return f"nativeDenseBoolSplat({actual}, {condition.split(':')[1]})"
    if condition.startswith("enum_equals:"):
        _, mnemonic, cases, default = condition.split(":")
        attr, enum, members = enums[mnemonic]
        tests = " || ".join(
            f"nativeEnumEquals<{attr}>({actual}, {enum}::{members[case]}, {str(case == default).lower()})"
            for case in cases.split("|")
        )
        return f"({tests})"
    raise ValueError(f"unsupported native attribute predicate {condition}")


def _condition_expr(name, key, condition, enums):
    if name != "stateConditions":
        return attribute_expr(key, condition, enums, name == "attributeConstraints")
    if key != "vmi_fastmath" or condition not in ("true", "false"):
        raise ValueError(f"unsupported native module condition {key}={condition}")
    return f"(getVMIFastmathState(op) == {condition})"


def _condition_function(name, values, enums):
    match_code = []
    function = {
        "attributeConstraints": "matchesPrintedAttributes",
        "attributeConditions": "matchesNativeAttributes",
        "stateConditions": "matchesVMIPATStateConditions",
    }[name]
    match_code.append(f"static bool {function}(Operation* op, NativeConditionSet conditions) {{")
    match_code.append("switch (conditions.index) {")
    for text, index in values.items():
        expressions = (_condition_expr(name, key, condition, enums) for key, condition in items(text))
        expression = " && ".join(expressions) or "true"
        match_code.append(f"case {index}: return {expression};")
    match_code.append('default: llvm::report_fatal_error("invalid generated condition set"); } }')
    return match_code


def generate(rows, ods, column, lines):
    assignments = {}
    enums = enum_classes(ods)
    match_code = []
    for name in FIELDS:
        field = FIELD_NAMES.index(name)
        values = {"": 0}
        ids = [values.setdefault(row[field], len(values)) for row in rows]
        column("field" + str(field), ids, lines)
        assignments[field] = f"{{static_cast<uint32_t>(field{field}(index))}}"
        if name in STRING_ATTRIBUTES:
            match_code += string_attribute_function(name, values)
        elif name == "operandConditions":
            match_code += operand_functions(values)
        else:
            match_code += _condition_function(name, values, enums)
    return assignments, "\n".join(match_code) + "\n"


def string_attribute_function(name, values):
    # The root ODS defines these fields as StringAttr. Generate one matcher
    # per field and keep the finite expected value on the generated branch.
    function = f"matches{name.title()}"
    code = [
        f"static bool {function}(Operation* op, NativeConditionSet conditions) {{",
        f"auto actual = op->getAttrOfType<StringAttr>({json.dumps(name)});",
        "switch (conditions.index) {",
    ]
    for value, index in values.items():
        if value:
            expression = f"actual && actual.getValue() == {json.dumps(value)}"
        elif name == "pmode":
            expression = '(!actual || actual.getValue() == "zero")'
        else:
            expression = "!actual"
        code.append(f"case {index}: return {expression};")
    code += ['default: llvm::report_fatal_error("invalid generated attribute condition"); } }']
    return code


def operand_functions(values):
    code = [
        "StringRef getVMIPATRejectedOperandCondition(Operation* op, NativeConditionSet conditions, "
        "llvm::function_ref<bool(Value)> knownAllActive) {",
        "switch (conditions.index) {",
    ]
    for text, index in values.items():
        code.append(f"case {index}:")
        for key, value in items(text):
            expression = operand_expr(key, value)
            if expression == "true":
                continue
            maximum = max(int(i) for i in key.split(","))
            diagnostic = json.dumps(f"{key}={value}")
            code.append(f"if (op->getNumOperands() <= {maximum} || !({expression})) {{ return {diagnostic}; }}")
        code.append("return {};")
    code += [
        'default: llvm::report_fatal_error("invalid generated operand conditions"); } }',
        "bool matchesVMIPATOperandConditions(Operation* op, NativeConditionSet conditions, "
        "llvm::function_ref<bool(Value)> knownAllActive) {",
        "return getVMIPATRejectedOperandCondition(op, conditions, knownAllActive).empty(); }",
    ]
    for function, prefixes in (
        ("hasNativeReadEnvelope", ("read_envelope:",)),
        ("hasNativeMaskedRead", ("exact_masked_read", "root_masked_read")),
    ):
        code += [f"bool {function}(NativeConditionSet conditions) {{ switch (conditions.index) {{"]
        selected = [i for text, i in values.items() if any(value.startswith(prefixes) for _, value in items(text))]
        code += [f"case {i}:" for i in selected]
        code += ["return true; default: return false; } }"]
    return code + _read_safety_function(values)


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
        for key, condition in items(text):
            if condition.startswith("load_policy:"):
                want = "true" if condition == "load_policy:error" else "false"
                code += [
                    f"if ((policy == VMILoadSafetyPolicy::Error) != {want}) {{",
                    'return {Status::Disproven, "generated recipe is unavailable under the selected '
                    'load-safety policy"}; }',
                ]
            elif condition == "exact_masked_read":
                exact = True
            elif condition == "root_masked_read":
                root = True
            elif condition.startswith("read_envelope:"):
                envelope = True
                code.extend(_read_envelope(key, condition))
        code += [
            f"return finishReadSafety(result, {str(exact).lower()}, {str(root).lower()}, {str(envelope).lower()}); }}"
        ]
    code += ['default: llvm::report_fatal_error("invalid generated read conditions"); } }']
    return code


def _read_envelope(key, condition):
    operands = [int(i) for i in key.split(",")]
    fields = condition.split(":")[1:]
    extent, logical, block = map(int, fields[:3])
    stride = f"op->getOperand({operands[2]})" if len(fields) > 3 else "Value{}"
    multiplier = int(fields[3]) if len(fields) > 3 else 0
    interpretation = fields[4].title() if len(fields) > 4 else "Signed"
    unsigned = int(fields[5]) if len(fields) > 5 else 0
    return [
        f"if (op->getNumOperands() <= {max(operands)}) {{",
        'return {Status::Disproven, "malformed generated read envelope operands"}; }',
        f"{{ auto proof = proveReadEnvelope(op->getOperand({operands[0]}), "
        f"op->getOperand({operands[1]}), {extent}LL, {logical}LL, {block}LL, {stride}, "
        f"{multiplier}LL, PTOReadEnvelopeStrideInterpretation::{interpretation}, {unsigned}LL);",
        "if (proof.status == Status::Disproven) { return proof; }",
        "if (proof.status == Status::Unknown) { result = proof; } }",
    ]
