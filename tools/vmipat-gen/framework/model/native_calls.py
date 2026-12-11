# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Typed static C++ calls, independent of pattern semantics and ODS identities.

Declarations are trusted generator source, not parsed C++ or runtime input.
Only symbolic operands, explicit context and typed literals can be arguments.
The emitted signature checks let the C++ compiler verify the implementation.
This layer deliberately has no runtime registry or expression-string escape.
"""

from dataclasses import dataclass
from enum import Enum
import re
import hashlib
import textwrap


@dataclass(frozen=True)
class NativeType:
    cpp: str
    literal_type: type | None = None


VALUE = NativeType("Value")
ATTRIBUTE = NativeType("Attribute")
OPERATION = NativeType("Operation*")
BOOL = NativeType("bool", bool)
I64 = NativeType("int64_t", int)
U32 = NativeType("unsigned", int)


@dataclass(frozen=True)
class Parameter:
    name: str
    type: "NativeType | EnumType"
    operand_spec: type | None = None


@dataclass(frozen=True)
class Operand:
    index: int

    def __post_init__(self):
        if type(self.index) is not int or self.index < 0:
            raise ValueError("native operand position must be nonnegative")


@dataclass(frozen=True)
class OperandIndex(Operand):
    """Bind an ODS operand position, instead of its Value, to a native parameter."""


@dataclass(frozen=True)
class Context:
    name: str
    type: NativeType


ROOT = Context("root", OPERATION)
ACTUAL_ATTRIBUTE = Context("attribute", ATTRIBUTE)


@dataclass(frozen=True)
class EnumType:
    cpp: str
    python: type


@dataclass(frozen=True)
class NativeFunction:
    symbol: str
    result: NativeType
    parameters: tuple[Parameter, ...]

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*(?:::[A-Za-z_][A-Za-z_0-9]*)*", self.symbol):
            raise ValueError("native function needs a qualified C++ identifier")
        names = tuple(parameter.name for parameter in self.parameters)
        if len(set(names)) != len(names) or any(not name.isidentifier() for name in names):
            raise ValueError("native parameters need distinct identifiers")

    def __call__(self, *arguments):
        return NativeCall(self, arguments)

    def signature_check(self):
        types = ", ".join(parameter.type.cpp for parameter in self.parameters)
        return (f'static_assert(std::is_same_v<decltype(&{self.symbol}), '
                f'{self.result.cpp} (*)({types})>, "native signature mismatch: {self.symbol}");')


@dataclass(frozen=True, init=False)
class CppPredicate(NativeFunction):
    """Trusted short C++ definition, emitted once and checked by the C++ compiler.

    Symbol identity includes the full signature and body; no Python translation
    or interpretation of C++ is performed. Parameters follow NativeFunction.
    """

    body: str

    def __init__(self, *, parameters, body):
        if not isinstance(body, str) or not body.strip():
            raise ValueError("C++ predicate requires a nonempty body")
        parameters = tuple(parameters)
        body = textwrap.dedent(body).strip()
        identity = repr((parameters, body)).encode("utf-8")
        symbol = "vmipatPredicate_" + hashlib.sha256(identity).hexdigest()[:24]
        super().__init__(symbol, BOOL, parameters)
        object.__setattr__(self, "body", body)

    def definition(self):
        parameters = ", ".join(f"{p.type.cpp} {p.name}" for p in self.parameters)
        body = textwrap.indent(self.body, "    ")
        return f"static bool {self.symbol}({parameters}) {{\n{body}\n}}"


class NativeCondition:
    """A condition that lowers to one typed call; wrappers may validate semantics."""

    fixes_attribute_value = False
    operands = None

    def native_call(self):
        raise NotImplementedError

    def diagnostic(self):
        """Stable readable fallback; parameterized constraints may refine it."""
        return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", type(self).__name__).lower()

    def validate_definition(self):
        self.native_call()


@dataclass(frozen=True)
class NativeCall(NativeCondition):
    function: NativeFunction
    arguments: tuple
    negated: bool = False

    def __post_init__(self):
        if len(self.arguments) != len(self.function.parameters):
            raise ValueError(f"{self.function.symbol}: native argument count mismatch")
        for parameter, argument in zip(self.function.parameters, self.arguments):
            validate_argument(parameter, argument)
        if self.negated and self.function.result != BOOL:
            raise TypeError("only boolean native calls can be negated")

    def __invert__(self):
        return NativeCall(self.function, self.arguments, not self.negated)

    def native_call(self):
        return self

    def diagnostic(self):
        label = "custom predicate" if isinstance(self.function, CppPredicate) else self.function.symbol
        return f"not {label}" if self.negated else label

    def validate_operands(self, names, schema, sources):
        positions = {arg.index for arg in self.arguments if isinstance(arg, Operand)}
        if positions != set(range(len(names))):
            raise ValueError(f"{self.function.symbol}: native operand binding count mismatch")
        fields = {field.name: (index, field) for index, field in enumerate(schema.operands)}
        for parameter, arg in zip(self.function.parameters, self.arguments):
            if not isinstance(arg, Operand):
                continue
            name = names[arg.index]
            if name not in fields:
                raise ValueError(f"{self.function.symbol}: unknown root operand {name}")
            index, field = fields[name]
            expected = parameter.operand_spec
            available = not field.variadic and index < len(sources)
            matches = available and (expected is None or isinstance(sources[index], expected))
            if not matches:
                kind = expected.__name__.removesuffix("Spec").lower() if expected else "value"
                raise ValueError(f"{self.function.symbol}: requires one logical {kind} operand: {name}")

    def render(self, indices, contexts):
        arguments = [render_argument(param, arg, indices, contexts)
                     for param, arg in zip(self.function.parameters, self.arguments)]
        call = f'{self.function.symbol}({", ".join(arguments)})'
        return f"!{call}" if self.negated else call


def _matches_literal(argument, literal_type):
    if literal_type is None or not isinstance(argument, literal_type):
        return False
    # bool is an int subclass, but native integer parameters require integers.
    return literal_type is not int or not isinstance(argument, bool)


def validate_argument(parameter, argument):
    typ = parameter.type
    if isinstance(argument, OperandIndex):
        if typ != U32:
            raise TypeError(f"{parameter.name}: operand index requires unsigned parameter")
    elif isinstance(argument, Operand):
        if typ != VALUE:
            raise TypeError(f"{parameter.name}: operand requires Value parameter")
    elif isinstance(argument, Context):
        if argument.type != typ:
            raise TypeError(f"{parameter.name}: native context type mismatch")
    elif isinstance(typ, EnumType):
        if not isinstance(argument, typ.python) or not isinstance(argument, Enum):
            raise TypeError(f"{parameter.name}: native enum type mismatch")
        if not isinstance(argument.value, str) or not argument.value.isidentifier():
            raise ValueError("native enum value must be a C++ enumerator")
    elif typ == VALUE and argument is None:
        return
    elif not _matches_literal(argument, typ.literal_type):
        raise TypeError(f"{parameter.name}: native literal type mismatch")
    elif typ == U32 and not 0 <= argument < 2**32:
        raise ValueError(f"{parameter.name}: native integer outside unsigned32")
    elif typ == I64 and not -(2**63) <= argument < 2**63:
        raise ValueError(f"{parameter.name}: native integer outside int64")


def render_argument(parameter, argument, indices, contexts):
    if isinstance(argument, Operand):
        if argument.index >= len(indices):
            raise ValueError("native operand binding is missing")
        index = indices[argument.index]
        if type(index) is not int or index < 0:
            raise ValueError("native operand index must be nonnegative")
        return str(index) if isinstance(argument, OperandIndex) else f"op->getOperand({index})"
    if isinstance(argument, Context):
        if argument not in contexts:
            raise ValueError(f"native context unavailable: {argument.name}")
        return contexts[argument]
    typ = parameter.type
    if isinstance(typ, EnumType):
        return f"{typ.cpp}::{argument.value}"
    if typ == VALUE:
        return "Value{}"
    if typ == BOOL:
        return str(argument).lower()
    if typ == U32:
        return str(argument)
    if typ == I64:
        return "INT64_MIN" if argument == -(2**63) else f"{argument}LL"
    raise TypeError(f"no native literal renderer for {typ.cpp}")
