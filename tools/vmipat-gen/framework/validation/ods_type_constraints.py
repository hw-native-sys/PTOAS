# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Batch signature validation using predicates compiled by MLIR TableGen.

The native checker parses real PTO/MLIR types and executes ODS predicates.
This checks individual port constraints, not cross-port custom op verifiers.
Memref specs describe a family; its element type is checked using a rank-one
representative. Shape/layout restrictions remain the spec's explicit contract.
"""

import json
import subprocess

from framework.model.spec_types import AbsentAttr, EnumValue, NumericAttr, UnitAttr, normalize_exact_attribute


def attribute_spelling(value):
    """Serialize a declared value for MLIR validation, never parse author text."""
    if isinstance(value, NumericAttr):
        return str(value)
    if isinstance(value, UnitAttr):
        return "unit"
    if isinstance(value, str):
        return json.dumps(value)

    raise TypeError(f"unsupported exact root attribute for ODS validation: {value!r}")


def attribute_requests(rule, schema):
    fields = {field.name: field for field in schema.attrs}
    for name, value in getattr(rule, "attributes", ()):
        field = fields.get(name)
        if field is None or not field.constraint:
            raise ValueError(f"{rule.pattern}: missing ODS attribute constraint for {schema.name}.{name}")
        value = normalize_exact_attribute(value, field.integer_value_type)
        if isinstance(value, AbsentAttr):
            if not field.optional:
                raise ValueError(f"{rule.pattern}: required ODS attribute {name} cannot be absent")
            if value.default is None:
                continue
            value = value.default
        prefix = "@attr:"
        if isinstance(value, EnumValue):
            if value.case not in dict(value.definition.cases):
                raise ValueError(f"unknown ODS enum case: {value}")
            prefix = "@enum:"
            text = f"{value.dialect}.{value.attribute}\t{value.case}"
        else:
            text = attribute_spelling(value)
        diagnostic = (f"{rule.pattern}: attribute {name}={text} "
                      f"does not satisfy ODS {schema.name}.{name}")
        yield (f"{prefix}{field.constraint}", text), diagnostic


def requests(rule, schema):
    from framework.model.pattern_model import (IdentityMemRefSpec, ContiguousMemRefSpec)
    yield from attribute_requests(rule, schema)
    for side, specs, fields in (("operand", rule.sources, schema.operands),
                                ("result", rule.results, schema.results)):
        for index, spec in enumerate(specs):
            if not fields or (index >= len(fields) and not fields[-1].variadic):
                continue
            field = fields[min(index, len(fields) - 1)]
            if not field.constraint:
                continue
            text = spec.type_name(rule.count)
            if isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec)):
                element = spec.type.element
                text = f"memref<?x{element}>"
            diagnostic = (f"{rule.pattern}: {side}[{index}] {text} "
                          f"does not satisfy ODS {schema.name}.{field.name}")
            yield (field.constraint, text), diagnostic


def validate_rules(rules, schemas, checker):
    pending = {}
    for rule in rules:
        for key, diagnostic in requests(rule, schemas[rule.op]):
            pending.setdefault(key, diagnostic)
    if not pending:
        return
    payload = "".join(f"{constraint}\t{text}\n" for constraint, text in pending)
    process = subprocess.run([str(checker)], input=payload, text=True,
                             capture_output=True, check=False, timeout=120)
    if process.returncode:
        raise ValueError(f"ODS native type check failed: {process.stderr}")
    results = process.stdout.splitlines()
    if len(results) != len(pending) or any(value not in ("0", "1") for value in results):
        raise ValueError("invalid ODS type checker response")
    for diagnostic, accepted in zip(pending.values(), results):
        if accepted == "0":
            raise ValueError(diagnostic)
