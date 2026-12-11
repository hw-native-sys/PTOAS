# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Structured VMIPAT types. MLIR spellings are output only; ODS owns dialect identities."""

from dataclasses import dataclass
from enum import Enum
import json
from types import MappingProxyType


@dataclass(frozen=True)
class TypeRef:
    """Immutable type identity and structured parameters; spelling is output only."""
    kind: str
    parameters: tuple
    arguments: tuple = ()

    def __call__(self, **arguments):
        if self.kind != "ods" or self.arguments:
            raise TypeError("only an ODS type constructor accepts parameters")
        return construct_ods_type(self, arguments)

    def __str__(self):
        return type_spelling(self)

    def __lt__(self, other):
        if not isinstance(other, TypeRef):
            return NotImplemented
        return str(self) < str(other)

    @property
    def width(self):
        if self.kind == "integer":
            return self.parameters[0]
        if self.kind == "float":
            return self.parameters[0].width
        raise TypeError(f"type has no builtin width: {self}")

    @property
    def signedness(self):
        return self.parameters[1] if self.kind == "integer" else None

    @property
    def element(self):
        if self.kind not in ("pointer", "vreg"):
            raise TypeError(f"type has no element: {self}")
        return self.parameters[0]

    @property
    def count(self):
        if self.kind != "vreg":
            raise TypeError("expected a physical vector")
        return self.parameters[1]

    @property
    def bits(self):
        if self.kind != "mask":
            raise TypeError("expected a physical mask")
        return self.parameters[0]

    def with_width(self, width):
        if self.kind == "integer":
            return {"signless": builtin.signless, "signed": builtin.signed,
                    "unsigned": builtin.unsigned}[self.signedness][width]
        if self.kind == "float" and self.parameters[0] in (FloatFormat.F16, FloatFormat.F32, FloatFormat.F64):
            return builtin.floats[width]
        raise TypeError(f"unsupported width substitution: {self}")

    def with_signedness(self, signedness):
        if self.kind != "integer":
            raise TypeError("signedness requires an integer")
        return {"signless": builtin.signless, "signed": builtin.signed,
                "unsigned": builtin.unsigned}[signedness][self.width]


class FloatFormat(str, Enum):
    """An MLIR floating-point format."""
    F16 = "f16"
    BF16 = "bf16"
    F32 = "f32"
    F64 = "f64"
    TF32 = "tf32"
    F8E4M3 = "f8E4M3"
    F8E4M3FN = "f8E4M3FN"
    F8E4M3FNUZ = "f8E4M3FNUZ"
    F8E4M3B11FNUZ = "f8E4M3B11FNUZ"
    F8E5M2 = "f8E5M2"
    F8E5M2FNUZ = "f8E5M2FNUZ"


    @property
    def width(self):
        return FLOAT_DEFINITIONS[self][0]

    @property
    def cpp_class(self):
        return FLOAT_DEFINITIONS[self][1]


MASK_GRANULARITIES = {"B8": ("b8", 8), "B16": ("b16", 16), "B32": ("b32", 32)}


class _GranularityMeta(type):
    def __getattr__(cls, symbol):
        if symbol not in MASK_GRANULARITIES:
            raise AttributeError(symbol)
        return cls(symbol)

    def __iter__(cls):
        return iter(cls(symbol) for symbol in MASK_GRANULARITIES)


@dataclass(frozen=True)
class MaskGranularity(metaclass=_GranularityMeta):
    """Physical mask granularities used by the VMIPAT representation contract."""

    value: str | int

    def __post_init__(self):
        self._validate()

    def __repr__(self):
        return f"MaskGranularity.{self.value}"

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        return isinstance(other, MaskGranularity) and self.value == other.value

    def __lt__(self, other):
        if not isinstance(other, MaskGranularity):
            return NotImplemented
        return self.ods_value < other.ods_value

    @property
    def bits(self):
        return MASK_GRANULARITIES[self.value][1]

    @property
    def ods_value(self):
        return MASK_GRANULARITIES[self.value][0]

    @property
    def rank(self):
        return sorted(item.bits for item in type(self)).index(self.bits)

    def _validate(self):
        if type(self.value) is int:
            matches = [name for name, (_, bits) in MASK_GRANULARITIES.items() if bits == self.value]
            if len(matches) != 1:
                raise ValueError(f"unknown mask width: {self.value}")
            object.__setattr__(self, "value", matches[0])
        elif not isinstance(self.value, str):
            raise TypeError("mask granularity requires a symbol or width")
        elif self.value not in MASK_GRANULARITIES:
            raise ValueError(f"unknown mask granularity: {self.value}")


# Builtins have no PTO TypeDef. Keep an explicit mapping, never infer C++
# identifiers or storage widths from a spelling or a fallback width.
FLOAT_DEFINITIONS = MappingProxyType({
    FloatFormat.F16: (16, "Float16Type"),
    FloatFormat.BF16: (16, "BFloat16Type"),
    FloatFormat.F32: (32, "Float32Type"),
    FloatFormat.F64: (64, "Float64Type"),
    FloatFormat.TF32: (32, "FloatTF32Type"),
    FloatFormat.F8E4M3: (8, "Float8E4M3Type"),
    FloatFormat.F8E4M3FN: (8, "Float8E4M3FNType"),
    FloatFormat.F8E4M3FNUZ: (8, "Float8E4M3FNUZType"),
    FloatFormat.F8E4M3B11FNUZ: (8, "Float8E4M3B11FNUZType"),
    FloatFormat.F8E5M2: (8, "Float8E5M2Type"),
    FloatFormat.F8E5M2FNUZ: (8, "Float8E5M2FNUZType"),
})


@dataclass(frozen=True)
class EnumValue:
    dialect: str
    attribute: str
    case: str

    @property
    def definition(self):
        definition = ODS_ATTRIBUTES[(self.dialect, self.attribute)]
        if self.case not in dict(definition.cases):
            raise ValueError(f"unknown ODS enum case: {self}")
        return definition

    @property
    def value(self):
        return self.case


class AttributeNamespace:
    def __init__(self, dialect, attribute=None):
        self.dialect = dialect
        self.attribute = attribute

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if self.attribute is None:
            return AttributeNamespace(self.dialect, name)
        return EnumValue(self.dialect, self.attribute, name)


@dataclass(frozen=True)
class AbsentAttr:
    """Match absence, optionally including a semantic default."""

    default: object = None


@dataclass(frozen=True)
class UnitAttr:
    """Presence of an MLIR unit attribute."""


@dataclass(frozen=True)
class NumericAttr:
    value: int | float
    type: TypeRef

    def __post_init__(self):
        normalize_type(self.type)
        if self.type.kind not in ("integer", "index", "float"):
            raise TypeError("numeric attribute requires a builtin numeric type")
        if type(self.value) not in (int, float):
            raise TypeError("numeric attribute requires a number, not text")
        if self.type.kind != "float" and type(self.value) is not int:
            raise TypeError("integer attribute requires an integer value")

    def __str__(self):
        return f"{self.value} : {self.type}"


def normalize_exact_attribute(value, integer_value_type=None):
    """Shared root-attribute contract for ODS validation and native matching.

    Bare integers take their type from ODS. Ambiguous constraints require an
    explicit NumericAttr; never guess i64. Boolean values retain their i1 type.
    Absence is a matching condition, not a serializable MLIR attribute.
    """
    if isinstance(value, AbsentAttr):
        default = None if value.default is None else normalize_exact_attribute(value.default, integer_value_type)
        return AbsentAttr(default)
    if isinstance(value, bool):
        return NumericAttr(int(value), builtin.i1)
    if isinstance(value, int):
        if integer_value_type is None:
            raise TypeError("integer attribute needs an ODS integer value type or explicit NumericAttr")
        return NumericAttr(value, integer_value_type)
    if isinstance(value, (NumericAttr, UnitAttr, EnumValue, str)):
        return value
    raise TypeError(f"unsupported exact root attribute: {value!r}")


@dataclass(frozen=True)
class ODSAttribute:
    cpp_class: str
    enum_class: str
    cases: tuple


ODS_ATTRIBUTES = {}


def _enum_for_parameter(records, parameter):
    for name, item in records.items():
        if not isinstance(item, dict) or "EnumAttrInfo" not in item.get("!superclasses", ()):
            continue
        if item.get("cppType") == parameter.get("cppType"):
            return {"def": name}
    return None


def load_attribute_definitions(records):
    ODS_ATTRIBUTES.clear()
    for record in records.values():
        if not isinstance(record, dict) or "AttrDef" not in record.get("!superclasses", ()):
            continue
        params = record.get("parameters", {}).get("args", ())
        enum = record.get("enum")
        if enum is None and len(params) == 1 and isinstance(params[0][0], dict):
            parameter = records[params[0][0]["def"]]
            enum = _enum_for_parameter(records, parameter)
        if not enum:
            continue
        enum = records[enum["def"]]
        if "EnumAttrInfo" not in enum.get("!superclasses", ()):
            continue
        dialect = records[record["dialect"]["def"]]["name"]
        cases = tuple((records[ref["def"]]["str"], records[ref["def"]]["symbol"])
                      for ref in enum["enumerants"])
        ODS_ATTRIBUTES[dialect, record["mnemonic"]] = ODSAttribute(
            record["cppNamespace"] + "::" + record["cppClassName"],
            enum["cppNamespace"] + "::" + enum["className"], cases)


def render_enum(value, context):
    definition = value.definition
    symbol = dict(definition.cases)[value.case]
    return f"{definition.cpp_class}::get({context}, {definition.enum_class}::{symbol})"


def integer_type(width, signedness="signless"):
    if type(width) is not int or width <= 0 or signedness not in ("signless", "signed", "unsigned"):
        raise ValueError("integer type needs a positive width and valid signedness")
    return TypeRef("integer", (width, signedness))


def float_type(float_format):
    if not isinstance(float_format, FloatFormat):
        raise TypeError("floating type needs a FloatFormat value")
    return TypeRef("float", (float_format,))


def ods_type_ref(definition):
    if not isinstance(definition, ODSType):
        raise TypeError("ODS type reference needs a type definition")
    if definition.parameters:
        raise ValueError("parameterized ODS type needs explicit arguments")
    return TypeRef("ods", (definition.dialect, definition.mnemonic))


def type_spelling(value):
    """Render a structured type reference for diagnostics and legacy artifacts."""
    if isinstance(value, ODSType):
        return value.spelling
    if not isinstance(value, TypeRef):
        raise TypeError("expected a structured type reference")
    if value.kind == "index":
        return "index"
    if value.kind == "integer":
        width, signedness = value.parameters
        prefix = {"signless": "i", "signed": "si", "unsigned": "ui"}[signedness]
        return f"{prefix}{width}"
    if value.kind == "float":
        (float_format,) = value.parameters
        return float_format.value
    if value.kind == "ods":
        definition = definition_of(value)
        if definition.parameters or value.arguments:
            raise ValueError(f"parameterized ODS type {definition.spelling} requires its assembly printer")
        return definition.spelling
    if value.kind == "pointer":
        element, address_space = value.parameters
        element_spelling = type_spelling(element)
        space = address_space.value
        return f"{ODS_PHYSICAL_TYPES[value.kind][0].spelling}<{element_spelling}, {space}>"
    if value.kind == "vreg":
        return f"{ODS_PHYSICAL_TYPES[value.kind][0].spelling}<{value.count}x{value.element}>"
    if value.kind == "mask":
        return f"{ODS_PHYSICAL_TYPES[value.kind][0].spelling}<{MaskGranularity(value.bits).ods_value}>"
    raise ValueError(f"unsupported structured type kind: {value.kind}")


@dataclass(frozen=True)
class ODSType:
    """Type identity and parameter names exported from its ODS definition."""
    dialect: str
    mnemonic: str
    spelling: str
    cpp_class: str
    parameters: tuple
    storage_bits: int = 0
    memref_element: bool = False
    packed_elements: int = 1
    packed_element_builder: str | None = None


ODS_PHYSICAL_TYPES = {}
ODS_TYPES = {}
ODS_TYPE_NAMES = {}


def _packed_element_builder(record, records):
    element = record.get("packedElementType")
    if element is None:
        return None
    if not isinstance(element, dict) or "def" not in element:
        raise ValueError("packed element must reference an ODS type")
    builder = records[element["def"]].get("builderCall")
    if not builder:
        raise ValueError("packed element ODS type must provide a builder")
    return builder


def load_type_definitions(records):
    """Refresh type interfaces from the same ODS snapshot as op signatures."""
    load_attribute_definitions(records)
    ODS_PHYSICAL_TYPES.clear()
    ODS_TYPES.clear()
    ODS_TYPE_NAMES.clear()
    for record in records.values():
        if not isinstance(record, dict) or "TypeDef" not in record.get("!superclasses", ()):
            continue
        mnemonic = record.get("mnemonic")
        if not mnemonic:
            continue
        dialect = records[record["dialect"]["def"]]
        spelling = f"!{dialect['name']}.{mnemonic}"
        namespace = dialect["cppNamespace"]
        cpp_class = f"{namespace}::{record['cppClassName']}"
        parameters = tuple(name for _, name in record["parameters"]["args"])
        traits = {ref["def"] for ref in record.get("traits", ()) if isinstance(ref, dict)}
        definition = ODSType(dialect["name"], mnemonic, spelling, cpp_class, parameters,
                             record.get("storageBits", 0), "MemRefElementTypeInterface" in traits,
                             record.get("packedElements", 1), _packed_element_builder(record, records))
        # VMIPAT physical representation adapters; ordinary dialect interfaces
        # still come directly from TypeDef identities and parameter names.
        adapter = {
            ("pto", "ptr"): ("pointer", (("elementType", "element"), ("memorySpace", "address_space"))),
            ("pto", "vreg"): ("vreg", (("elementCount", "count"), ("elementType", "element"))),
            ("pto", "mask"): ("mask", (("granularity", "granularity"),)),
        }.get((definition.dialect, definition.mnemonic))
        if adapter:
            role, bindings = adapter
            if tuple(name for name, _ in bindings) != parameters:
                raise ValueError(f"physical type adapter disagrees with ODS parameters: {definition.spelling}")
            ODS_PHYSICAL_TYPES[role] = (definition, bindings)
        identity = (definition.dialect, definition.mnemonic)
        if identity in ODS_TYPE_NAMES:
            raise ValueError(f"duplicate ODS type: {identity}")
        ODS_TYPES[spelling] = definition
        ODS_TYPE_NAMES[identity] = definition


def ods_type(name):
    """Resolve a dialect type without a handwritten name-to-class table."""
    return ODS_TYPES.get(name)


class DialectTypes:
    """References within one dialect; ODS resolves them when consumed.

    Pattern modules declare domains before load_schemas runs. References carry
    only the requested dialect and mnemonic until then, never an assumed PTO
    spelling or C++ class. Unknown and parameterized types fail at resolution.
    """
    def __init__(self, dialect):
        self._dialect = dialect

    def __getattr__(self, mnemonic):
        if mnemonic.startswith("_"):
            raise AttributeError(mnemonic)
        if mnemonic == "attrs":
            return AttributeNamespace(self._dialect)
        return TypeRef("ods", (self._dialect, mnemonic))


def construct_ods_type(reference, arguments):
    """Bind ODS parameter names, then apply VMIPAT physical representation adapters."""
    definition = definition_of(reference)
    if set(arguments) != set(definition.parameters):
        raise ValueError(f"ODS type {definition.spelling} expects parameters {definition.parameters}")
    for role, (physical, bindings) in ODS_PHYSICAL_TYPES.items():
        if physical == definition:
            values = {semantic: arguments[name] for name, semantic in bindings}
            return _physical_type_from_roles(role, values)
    return TypeRef("ods", reference.parameters, tuple(sorted(arguments.items())))


def _physical_type_from_roles(role, values):
    # These are internal representations, not a dialect/type-name dispatch.
    if role == "pointer":
        element = values["element"]
        address_space = values["address_space"]
        if not isinstance(element, TypeRef):
            raise TypeError("pointer element must be a structured type")
        if not isinstance(address_space, EnumValue):
            raise TypeError("pointer address space must be an ODS enum value")
        return TypeRef("pointer", (element, address_space))
    if role == "vreg":
        return vector_type(values["count"], values["element"])
    if role == "mask":
        granularity = values["granularity"]
        if not isinstance(granularity, MaskGranularity):
            raise TypeError("mask granularity must be a MaskGranularity object")
        return mask_type(granularity.bits)
    raise ValueError(f"unsupported physical type role: {role}")


def normalize_type(value):
    if not isinstance(value, TypeRef):
        raise TypeError("VMIPAT type must be a structured object, not a string")
    return value


def definition_of(value):
    normalize_type(value)
    definition = ODS_TYPE_NAMES.get(value.parameters) if value.kind == "ods" else None
    if definition is None:
        raise ValueError(f"unknown ODS type: {value.parameters!r}")
    return definition


def vector_type(count, element):
    normalize_type(element)
    if type(count) is not int or count <= 0:
        raise ValueError("physical vector needs a positive lane count")
    return TypeRef("vreg", (element, count))


def mask_type(bits):
    if type(bits) is not int:
        raise TypeError("physical mask width must be an integer")
    MaskGranularity(bits)
    return TypeRef("mask", (bits,))


def __getattr__(dialect):
    """Expose every ODS dialect as a top-level type namespace.

    This module hook keeps dialect names data-driven: importing ``pto`` or
    ``arith`` creates the same lightweight reference namespace without a
    handwritten dialect registry. ODS validates the requested type later.
    """
    if dialect.startswith("_"):
        raise AttributeError(dialect)
    return DialectTypes(dialect)


class BuiltinTypes:
    """Explicit builtin type names and immutable width-to-type tables."""

    f16 = float_type(FloatFormat.F16)
    bf16 = float_type(FloatFormat.BF16)
    f32 = float_type(FloatFormat.F32)
    f64 = float_type(FloatFormat.F64)
    tf32 = float_type(FloatFormat.TF32)
    f8E4M3 = float_type(FloatFormat.F8E4M3)
    f8E4M3FN = float_type(FloatFormat.F8E4M3FN)
    f8E4M3FNUZ = float_type(FloatFormat.F8E4M3FNUZ)
    f8E4M3B11FNUZ = float_type(FloatFormat.F8E4M3B11FNUZ)
    f8E5M2 = float_type(FloatFormat.F8E5M2)
    f8E5M2FNUZ = float_type(FloatFormat.F8E5M2FNUZ)
    index = TypeRef("index", ())

    i1 = integer_type(1, "signless")
    i8 = integer_type(8, "signless")
    i16 = integer_type(16, "signless")
    i32 = integer_type(32, "signless")
    i64 = integer_type(64, "signless")
    si1 = integer_type(1, "signed")
    si8 = integer_type(8, "signed")
    si16 = integer_type(16, "signed")
    si32 = integer_type(32, "signed")
    si64 = integer_type(64, "signed")
    ui1 = integer_type(1, "unsigned")
    ui8 = integer_type(8, "unsigned")
    ui16 = integer_type(16, "unsigned")
    ui32 = integer_type(32, "unsigned")
    ui64 = integer_type(64, "unsigned")

    # Explicit width tables support finite pattern expansion, without name parsing.
    signless = MappingProxyType({1: i1, 8: i8, 16: i16, 32: i32, 64: i64})
    signed = MappingProxyType({1: si1, 8: si8, 16: si16, 32: si32, 64: si64})
    unsigned = MappingProxyType({1: ui1, 8: ui8, 16: ui16, 32: ui32, 64: ui64})
    floats = MappingProxyType({16: f16, 32: f32, 64: f64})


builtin = BuiltinTypes()


def scalar_cpp_class(value):
    normalize_type(value)
    if value.kind == "index":
        return "IndexType"
    if value.kind == "float":
        return value.parameters[0].cpp_class
    if value.kind == "ods":
        return definition_of(value).cpp_class
    raise TypeError(f"expected a non-integer scalar: {value}")


def _physical_parameter(value, role):
    if role == "element":
        return value.element
    if role == "count":
        return value.count
    if role == "granularity":
        return MaskGranularity(value.bits).ods_value
    if role == "address_space" and value.kind == "pointer":
        return value.parameters[1]
    raise ValueError(f"unsupported physical type parameter role: {role}")


def render_cpp_type(value, context="b.getContext()"):
    normalize_type(value)
    if value.kind == "integer":
        sign = value.signedness.capitalize()
        return f"IntegerType::get({context}, {value.width}, IntegerType::{sign})"
    if value.kind in ODS_PHYSICAL_TYPES:
        definition, bindings = ODS_PHYSICAL_TYPES[value.kind]
        arguments = tuple((parameter, _physical_parameter(value, role)) for parameter, role in bindings)
        value = TypeRef("ods", (definition.dialect, definition.mnemonic), arguments)
    if value.kind == "ods":
        definition = definition_of(value)
        arguments = dict(value.arguments)
        if set(arguments) != set(definition.parameters):
            raise ValueError(f"ODS type {definition.spelling} expects parameters {definition.parameters}")
        args = [render_parameter(arguments[name], context) for name in definition.parameters]
        return f"{definition.cpp_class}::get({', '.join([context, *args])})"
    return f"{scalar_cpp_class(value)}::get({context})"


def render_parameter(value, context):
    if isinstance(value, TypeRef):
        return render_cpp_type(value, context)
    if isinstance(value, EnumValue):
        return render_enum(value, context)
    if isinstance(value, MaskGranularity):
        return json.dumps(value.ods_value)
    if type(value) is int:
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    raise TypeError(f"unsupported ODS parameter value: {value!r}")
