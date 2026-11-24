# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""ODS-backed symbolic SSA graph and finite VMI pattern registration."""

import inspect
import json
import keyword
import re
from dataclasses import dataclass
from itertools import product
from functools import cached_property, lru_cache
from contextvars import ContextVar


active_rule_count = ContextVar("vmipat_rule_count")

# The C++ predicate parser checks the same lowercase identifier syntax.  Keep
# the two validators identical so a predicate accepted by Python cannot be
# rejected by the generated matcher (or vice versa).
ENUM_IDENTIFIER_RE = re.compile(r"[a-z][a-z0-9_]*")
ATTRIBUTE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Cost roles are the Python-to-native contract for physical work.  A pattern
# that materializes a layout conversion marks coordinate construction and lane
# selection explicitly as ``layoutRearrangement`` and payload joins as
# ``merge``.  The native planner consumes those roles directly; it must not
# infer layout work from the pattern root or from the operation name.
LAYOUT_REARRANGEMENT_ROLE = "layoutRearrangement"
MERGE_ROLE = "merge"


def current_rule_count():
    """Return the concrete N for the rule currently being expanded."""
    return active_rule_count.get()


@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    optional: bool
    variadic: bool
    # Preserve the ODS constraint identity for consumers of operand contracts.
    constraint: str = ""
    allowed_types: tuple = ()


@dataclass(frozen=True)
class OpSchema:
    name: str
    operands: tuple
    attrs: tuple
    results: tuple
    regions: int
    # ODS ``Pure``/``NoMemoryEffect`` is the authoritative statement that the
    # operation cannot touch memory.  Role strings are a scheduling/cost hint,
    # not a memory-effect proof.
    is_pure: bool = False
    # ODS trait names, verbatim from ``llvm-tblgen --dump-json``.  The VMIPAT
    # metadata generator reads semantic markers such as
    # ``VMIRepresentationBoundary`` here; consumers never hardcode an op list.
    traits: frozenset = frozenset()

    @cached_property
    def binding_contract(self):
        """Immutable ODS facts shared by every emission of this operation."""
        return (
            frozenset(field.name for field in self.operands),
            frozenset(field.name for field in self.attrs if not field.optional),
            frozenset(field.name for field in self.attrs),
            sum(not field.variadic and not field.optional for field in self.results),
        )


def _trait_name(trait, records):
    """Resolve one ODS trait reference to its C++ trait name.

    Interface traits are spelled by their record name.  A native op trait
    record additionally carries the C++ ``trait`` field (for example
    ``VMIRepresentationBoundary``), which is the stable semantic marker the
    VMIPAT metadata consumer asks for.  Resolving here keeps every caller away
    from TableGen record naming details.
    """
    name = trait if isinstance(trait, str) else trait.get("def", "")
    record = records.get(name)
    if isinstance(record, dict) and "NativeTrait" in record.get("!superclasses", ()):
        return record.get("trait", name)
    return name


def load_schemas(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    schemas = {}
    for record in records.values():
        if not isinstance(record, dict) or "Op" not in record.get("!superclasses", ()):
            continue
        dialect = records[record["opDialect"]["def"]]["name"]
        name = f"{dialect}.{record['opName']}"
        trait_names = {_trait_name(trait, records)
                       for trait in record.get("traits", ())}

        def fields(dag):
            result = []
            for reference, field_name in record[dag]["args"]:
                bases = records[reference["def"]]["!superclasses"]
                if "TypeConstraint" in bases:
                    kind = "value"
                elif "AttrConstraint" in bases:
                    kind = "attr"
                else:
                    raise ValueError(f"unsupported ODS field {name}.{field_name}: {bases}")
                result.append(Field(field_name, kind,
                                    "Optional" in bases or "OptionalAttr" in bases or
                                    "DefaultValuedAttr" in bases,
                                    "Variadic" in bases or "VariadicOfVariadic" in bases,
                                    reference["def"],
                                    tuple(item["def"] for item in
                                          records[reference["def"]].get("allowedTypes", ()))))
            return tuple(result)

        arguments = fields("arguments")
        results = fields("results")
        if any(field.kind != "value" for field in results):
            raise ValueError(f"non-value ODS result in {name}")
        schemas[name] = OpSchema(name, tuple(f for f in arguments if f.kind == "value"),
                                 tuple(f for f in arguments if f.kind == "attr"), results,
                                 len(record["regions"]["args"]),
                                 "Pure" in trait_names or "NoMemoryEffect" in trait_names,
                                 frozenset(trait_names))
    return schemas


def load_enum_attribute_cases(path):
    """Return ``{attribute mnemonic: {canonical case spelling}}`` from ODS JSON.

    This is the generator-time authority for an :class:`EnumAttributeEquals`
    predicate.  It deliberately reads only EnumAttr records, so adding a new
    enum value does not require a second handwritten table in the matcher.
    """
    records = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for record in records.values():
        if not isinstance(record, dict) or "EnumAttr" not in record.get(
                "!superclasses", ()):
            continue
        enum_ref = record.get("enum")
        if not isinstance(enum_ref, dict):
            continue
        enum_record = records.get(enum_ref.get("def"))
        if not isinstance(enum_record, dict):
            continue
        spellings = set()
        for case_ref in enum_record.get("enumerants", ()):
            case = records.get(case_ref.get("def"))
            if isinstance(case, dict) and isinstance(case.get("str"), str):
                spellings.add(case["str"])
        mnemonic = record.get("mnemonic")
        if isinstance(mnemonic, str) and spellings:
            result[mnemonic] = frozenset(spellings)
    return result


@dataclass(frozen=True)
class ParsedEnumAttributePredicate:
    """Strictly parsed ``enum_equals`` predicate payload."""

    mnemonic: str
    cases: tuple
    default_case: str


def parse_enum_attribute_predicate(encoded):
    """Parse the strict ``enum_equals:<mnemonic>:<cases>:<default>`` form.

    ``str.split`` preserves every empty field, so malformed leading, trailing,
    doubled, or missing delimiters are rejected instead of being normalized
    away.  Each mnemonic, case, alias, and the default must be one lowercase
    identifier; a default cannot carry an alias separator.
    """
    if not isinstance(encoded, str):
        raise ValueError("enum attribute predicate must be text")
    fields = encoded.split(":")
    if len(fields) != 4 or fields[0] != "enum_equals":
        raise ValueError("malformed enum attribute predicate")
    _, mnemonic, case_spec, default_case = fields
    if not ENUM_IDENTIFIER_RE.fullmatch(mnemonic):
        raise ValueError("enum attribute predicate needs a lowercase mnemonic")
    if not case_spec or not ENUM_IDENTIFIER_RE.fullmatch(default_case):
        raise ValueError("enum attribute predicate needs a lowercase default case")
    if "|" in default_case:
        raise ValueError("enum attribute default must be one canonical case")
    cases = case_spec.split("|")
    if any(not ENUM_IDENTIFIER_RE.fullmatch(case) for case in cases):
        raise ValueError("enum attribute predicate needs nonempty lowercase cases")
    return ParsedEnumAttributePredicate(mnemonic, tuple(cases), default_case)


def encode_attribute_conditions(conditions):
    """Serialize root ``(name, predicate)`` pairs into the C++ ``;`` list.

    An empty list stays an empty string (valid: no additional attribute
    requirement).  A nonempty list must not contain an empty item, an empty
    name/value, or an unsupported predicate, which guarantees that the C++
    loader never sees a malformed delimiter sequence from this serializer.
    """
    items = []
    for name, condition in conditions:
        if not isinstance(name, str) or not ATTRIBUTE_NAME_RE.fullmatch(name):
            raise ValueError("attribute condition names must be identifiers")
        if condition not in DENSE_ATTRIBUTE_CONDITIONS:
            parse_enum_attribute_predicate(condition)
        items.append(f"{name}={condition}")
    return ";".join(items)


def python_name(op_name):
    return ".".join(part + "_" if keyword.iskeyword(part) else part
                    for part in op_name.split("."))


@lru_cache(maxsize=1024)
def ods_signature(schema):
    positional = [inspect.Parameter(python_name(field.name), inspect.Parameter.POSITIONAL_OR_KEYWORD)
                  for field in schema.operands]
    keywords = [inspect.Parameter(python_name(field.name), inspect.Parameter.KEYWORD_ONLY,
                                  default=None if field.optional else inspect.Parameter.empty)
                for field in schema.attrs + schema.results]
    if schema.regions:
        keywords.append(inspect.Parameter("regions", inspect.Parameter.KEYWORD_ONLY))
    keywords.append(inspect.Parameter("role", inspect.Parameter.KEYWORD_ONLY))
    return inspect.Signature(positional + keywords)


@dataclass(frozen=True)
class Value:
    name: str
    type: str


@dataclass(frozen=True)
class AttrLiteral:
    """An already typed MLIR attribute literal used by generic ODS nodes."""

    text: str


@dataclass(frozen=True)
class AttrElement:
    """Bind one dense root-attribute element to a typed scalar attribute.

    DenseI64ArrayAttr elements use an i64 (or wider) integer carrier.

    Integer carriers preserve bits (zero extending narrower integers or taking
    same-width floating raw bits); floating carriers require the identical type.
    Bindings resolve before graph cloning.
    """

    name: str
    index: int
    scalar_type: str

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.name):
            raise ValueError("invalid root attribute name")
        if type(self.index) is not int or not 0 <= self.index < 2**63:
            raise ValueError("attribute element index must fit nonnegative int64")
        if not re.fullmatch(r"(?:[su]?i[1-9][0-9]*|bf16|f16|f32|f64)", self.scalar_type):
            raise ValueError("unsupported scalar attribute carrier")

    def placeholder(self):
        zero = "0.0" if self.scalar_type.startswith(("f", "bf")) else "0"
        return f"{zero} : {self.scalar_type}"

    def metadata(self, target):
        return (f'{{target = "{target}", source = "{self.name}", '
                f'index = {self.index} : i64, type = {self.scalar_type}}}')


@dataclass(frozen=True)
class ConstantRange:
    """Require a constant integer in an inclusive range and divisible by a step."""

    minimum: int
    maximum: int
    multiple_of: int = 1
    allow_dynamic: bool = False

    def encode(self):
        values = (self.minimum, self.maximum, self.multiple_of)
        if any(type(value) is not int for value in values):
            raise ValueError("constant range bounds must be integers")
        if not -(2**63) <= self.minimum <= self.maximum < 2**63 or self.multiple_of <= 0:
            raise ValueError("invalid constant range")
        if self.multiple_of >= 2**63:
            raise ValueError("constant range step exceeds int64")
        if type(self.allow_dynamic) is not bool:
            raise ValueError("allow_dynamic must be boolean")
        kind = "range_if_constant" if self.allow_dynamic else "range"
        return f"{kind}:{self.minimum}:{self.maximum}:{self.multiple_of}"



def carrier_compute_role(part_index, element_bits):
    """Charge only carriers beyond the contiguous arithmetic baseline.

    Call once on the arithmetic node for each result part. Predicate setup,
    shared constants and auxiliary semantic nodes keep their own roles.
    """
    lanes = 2048 // element_bits
    dense_parts = (current_rule_count() + lanes - 1) // lanes
    return "compute" if part_index >= dense_parts else "semantic"


@dataclass(frozen=True)
class Node:
    op: str
    operands: tuple
    attrs: tuple
    results: tuple
    role: str


class Graph:
    def __init__(self, schemas, inputs, *, root_attributes=None):
        self.root_attributes = dict(root_attributes or {})
        self.consumed_root_attributes = set()
        self.dense_run_bindings = {}
        self.schemas = schemas
        self.inputs = tuple(Value(f"%arg{index}", typ) for index, typ in enumerate(inputs))
        self.nodes = []
        self.outputs = ()
        self._next_result = 0

    def resolved_attribute(self, name):
        """Read an explicitly supplied root value during graph specialization.

        None means this build has no payload, so catalog construction may use
        its ordinary symbolic graph. Consumers must not infer a payload from
        a placeholder scalar in that graph.
        """
        if name not in self.root_attributes:
            return None
        self.consumed_root_attributes.add(name)
        return self.root_attributes[name]

    def bind_dense_runs(self, value, source, lanes, templates):
        """Specialize a result using generated prefix/interval/union templates.

        ``lanes`` maps physical lanes to logical dense-i1 indices; -1 is padding.
        Native binding groups true lanes into runs, then clones these templates.
        No layout decoding or physical-op construction belongs to the consumer.
        """
        if not ATTRIBUTE_NAME_RE.fullmatch(source):
            raise ValueError("invalid dense attribute name")
        if not lanes or any(type(lane) is not int or lane < -1 for lane in lanes):
            raise ValueError("invalid physical lane map")
        self.dense_run_bindings[value.name] = (source, tuple(lanes), templates)

    def emit(self, name, *, operands, attrs, result_types, role):
        schema = self.schemas[name]
        expected_operands, required_attrs, accepted_attrs, expected_results = schema.binding_contract
        if set(operands) != expected_operands or not required_attrs <= set(attrs) <= accepted_attrs:
            raise ValueError(f"ODS bindings disagree for {name}: {operands.keys()}, {attrs.keys()}")
        ordered_operands = []
        for field in schema.operands:
            values = operands[field.name]
            if field.variadic:
                if not isinstance(values, (tuple, list)):
                    raise TypeError(f"variadic operand {name}.{field.name} needs a sequence")
                ordered_operands.extend(values)
            else:
                ordered_operands.append(values)
        if len(result_types) < expected_results or len(result_types) > len(schema.results):
            raise ValueError(f"missing result type for {name}")
        if any(not isinstance(value, Value) for value in ordered_operands):
            raise TypeError(f"non-SSA operand for {name}")
        if any(not isinstance(result_type, str) for result_type in result_types):
            raise TypeError(f"non-type result for {name}")
        serial = self._next_result
        results = tuple(Value(f"%v{serial + index}", typ)
                        for index, typ in enumerate(result_types))
        self.nodes.append(Node(name, tuple(ordered_operands), tuple(sorted(attrs.items())), results,
                               role))
        self._next_result += len(results)
        return results

    def finish(self, outputs, expected_types):
        self.outputs = tuple(outputs)
        if not self.outputs and expected_types:
            raise ValueError("physical results disagree with VMI type expansion")
        defined = set(self.inputs)
        for node in self.nodes:
            if any(value not in defined for value in node.operands):
                raise ValueError(f"undefined SSA operand in {node.op}")
            defined.update(node.results)
        if any(value not in defined for value in self.outputs):
            raise ValueError("undefined result")
        if not self.outputs and not any(node.role == "memoryWrite" for node in self.nodes):
            raise ValueError("result-free graph needs a memory write")
        if tuple(value.type for value in self.outputs) != tuple(expected_types):
            raise ValueError("physical results disagree with VMI type expansion")
        live = set(self.outputs)
        for node in reversed(self.nodes):
            if (any(value in live for value in node.results) or node.role == "memoryWrite"
                    or (not node.results and node.role == "memorySetup")):
                live.update(node.operands)
            else:
                raise ValueError(f"dead physical node: {node.op}")

    def cost(self):
        counts = {key: 0 for key in ("instructionTotal", "semantic", "compute", "rearrange", "layoutRearrangement",
                                     "predicateSetup", "memorySetup", "interleave",
                                     "deinterleave", "unpack", "pack", "merge",
                                     "memoryRead", "memoryWrite")}
        for node in self.nodes:
            if node.role in ("view", "scalar"):
                if node.role == "view" and node.op not in ("pto.vbitcast", "pto.pbitcast"):
                    raise ValueError(f"non-view operation has view cost role: {node.op}")
                continue
            if node.op in ("pto.vbitcast", "pto.pbitcast"):
                raise ValueError(f"view operation must use view cost role: {node.op}")
            if node.role not in counts or node.role == "instructionTotal":
                raise ValueError(f"invalid cost role: {node.role}")
            counts["instructionTotal"] += 1
            counts[node.role] += 1
        return counts

    def mlir_function(self, pattern, *, with_roles=False):
        arguments = ", ".join(f"{value.name}: {value.type}" for value in self.inputs)
        return_types = ", ".join(value.type for value in self.outputs)
        lines = [f"  func.func @fragment_{pattern}({arguments}) -> ({return_types}) {{"]
        for node in self.nodes:
            results = ", ".join(value.name for value in node.results)
            operands = ", ".join(value.name for value in node.operands)
            def render_attr(item):
                return item.text if isinstance(item, AttrLiteral) else f'"{item}"'
            rendered = []
            bindings = []
            if self.dense_run_bindings or with_roles:
                rendered.append(f'pto.vmipat.cost_role = "{node.role}"')
            for value in node.results:
                if value.name in self.dense_run_bindings:
                    source, lanes, templates = self.dense_run_bindings[value.name]
                    # MLIR string literals use hexadecimal byte escapes.
                    quoted = '"' + ''.join(f'\\{byte:02X}' for byte in templates.encode()) + '"'
                    lane_text = ", ".join(str(lane) for lane in lanes)
                    rendered.append('pto.vmipat.dense_runs = {source = "' + source +
                                    '", lanes = array<i64: ' + lane_text +
                                    '>, templates = ' + quoted + '}')
            for key, value in node.attrs:
                if isinstance(value, AttrElement):
                    rendered.append(f"{key} = {value.placeholder()}")
                    bindings.append(value.metadata(key))
                else:
                    rendered.append(f"{key} = {render_attr(value)}")
            if bindings:
                rendered.append("pto.vmipat.attr_elements = [" + ", ".join(bindings) + "]")
            # Preserve native memref uses without guessing from operation names.
            # Pointer/memref results need a separate result-type binding contract;
            # vector results are independent of the source buffer representation.
            schema = self.schemas[node.op]
            fixed_operands = all(not field.optional and not field.variadic
                                 for field in schema.operands)
            buffer_results = any(value.type.startswith(("!pto.ptr<", "memref<"))
                                 for value in node.results)
            if fixed_operands and not buffer_results:
                memref_operands = [str(index) for index, field in enumerate(schema.operands)
                                   if "AnyMemRef" in field.allowed_types]
                if memref_operands:
                    rendered.append("pto.vmipat.memref_operands = array<i64: " +
                                    ", ".join(memref_operands) + ">")
            attrs = " {" + ", ".join(rendered) + "}" if rendered else ""
            input_types = ", ".join(value.type for value in node.operands)
            output_types = ", ".join(value.type for value in node.results)
            prefix = f"{results} = " if results else ""
            lines.append(f'    {prefix}"{node.op}"({operands}){attrs} '
                         f": ({input_types}) -> ({output_types})")
        outputs = ", ".join(value.name for value in self.outputs)
        lines.extend((f"    return {outputs} : {return_types}" if self.outputs
                      else "    return", "  }"))
        return "\n".join(lines) + "\n"

    def mlir(self, pattern):
        return "module {\n" + self.mlir_function(pattern) + "}\n"


class ODSOps:
    """Expose ODS op names as calls that record symbolic SSA nodes."""

    def __init__(self, graph, schemas, prefix="pto"):
        self.graph = graph
        self.schemas = schemas
        self.prefix = prefix
        schema = schemas.get(prefix)
        if schema is not None:
            self.__signature__ = ods_signature(schema)

    def __getattr__(self, member):
        canonical = member[:-1] if member.endswith("_") and keyword.iskeyword(member[:-1]) else member
        name = f"{self.prefix}.{canonical}"
        if name not in self.schemas and not any(op.startswith(name + ".") for op in self.schemas):
            raise AttributeError(f"no ODS operation {name}")
        operation = ODSOps(self.graph, self.schemas, name)
        # The graph callback resolves the current graph on every call. Reusing
        # the wrapper therefore never retains values from a previous pattern.
        setattr(self, member, operation)
        return operation

    def __call__(self, *args, role, **named):
        name = self.prefix
        schema = self.schemas.get(name)
        if schema is None:
            raise TypeError(f"{name} is an ODS namespace, not an op")
        if schema.regions:
            raise NotImplementedError(f"region-bearing op needs nested graph support: {name}")
        # Public Python spellings escape ODS keywords (for example in_).
        # Graph binding keys retain the original ODS spelling.
        for field in schema.operands + schema.attrs + schema.results:
            escaped = python_name(field.name)
            if escaped != field.name and escaped in named:
                if field.name in named:
                    raise TypeError(f"duplicate ODS field {name}.{field.name}")
                named[field.name] = named.pop(escaped)
        if len(args) > len(schema.operands):
            raise TypeError(f"too many operands for {name}")
        operands = dict(zip((field.name for field in schema.operands), args))
        for field in schema.operands[len(args):]:
            if field.name not in named:
                if field.variadic:
                    operands[field.name] = ()
                    continue
                raise TypeError(f"missing operand {name}.{field.name}")
            operands[field.name] = named.pop(field.name)
        if any(field.name in named for field in schema.operands[:len(args)]):
            raise TypeError(f"duplicate operand for {name}")
        for field in schema.results:
            if field.name not in named:
                if field.optional:
                    continue
                raise TypeError(f"missing result type {name}.{field.name}")
        result_types = []
        for field in schema.results:
            if field.name not in named:
                continue
            value = named.pop(field.name)
            if field.variadic:
                if not isinstance(value, (tuple, list)):
                    raise TypeError(f"variadic result {name}.{field.name} needs a sequence")
                result_types.extend(value)
            else:
                result_types.append(value)
        attrs = {}
        for field in schema.attrs:
            if field.name in named:
                value = named.pop(field.name)
                if value is not None:
                    attrs[field.name] = value
        if named:
            raise TypeError(f"unknown ODS fields for {name}: {sorted(named)}")
        graph = self.graph() if callable(self.graph) else self.graph
        values = graph.emit(name, operands=operands, attrs=attrs,
                            result_types=result_types, role=role)
        return values[0] if len(values) == 1 else values


class _CountSymbol:
    pass


N = _CountSymbol()
COUNT_SYMBOL = N


@dataclass(frozen=True)
class VRegSpec:
    count: object
    element: str
    layout: str

    def type_name(self, count):
        lanes = count if self.count is N else self.count
        return f"!pto.vmi.vreg<{lanes}x{self.element}, #pto.vmi.layout<{self.layout}>>"


class VReg:
    def __class_getitem__(cls, args):
        return VRegSpec(*args)


@dataclass(frozen=True)
class MaskSpec:
    count: object
    granularity: str
    layout: str

    def type_name(self, count):
        lanes = count if self.count is N else self.count
        return (f"!pto.vmi.mask<{lanes}x{self.granularity}, "
                f"#pto.vmi.layout<{self.layout}>>")


class Mask:
    def __class_getitem__(cls, args):
        return MaskSpec(*args)


@dataclass(frozen=True)
class ScalarSpec:
    type: str

    def type_name(self, count):
        return self.type


@dataclass(frozen=True)
class IdentityMemRefSpec(ScalarSpec):
    """A ranked identity memref bound to a physical pointer of the given type."""

    def type_name(self, count):
        return f"identity_memref:{self.type}"


class IdentityMemRef:
    def __class_getitem__(cls, pointer_type):
        if not isinstance(pointer_type, str) or not pointer_type.startswith("!pto.ptr<"):
            raise ValueError("identity memref needs a physical PTO pointer type")
        return IdentityMemRefSpec(pointer_type)


@dataclass(frozen=True)
class ContiguousMemRefSpec(ScalarSpec):
    """Identity memref or rank-one unit-stride view with a static offset."""

    def type_name(self, count):
        return f"contiguous_memref:{self.type}"


class ContiguousMemRef:
    def __class_getitem__(cls, pointer_type):
        if not isinstance(pointer_type, str) or not pointer_type.startswith("!pto.ptr<"):
            raise ValueError("contiguous memref needs a physical PTO pointer type")
        return ContiguousMemRefSpec(pointer_type)


class Scalar:
    """A concrete scalar type or finite operand type domain.

    Tuple domains expand at registration. The lowering reads each concrete
    input Value.type; unrelated fixed scalar ports retain their own types.
    The first type retains the base name; other variants add a type suffix.
    """

    def __class_getitem__(cls, typ):
        if isinstance(typ, tuple):
            if (not typ or len(set(typ)) != len(typ) or
                    any(not isinstance(item, str) or not item for item in typ)):
                raise ValueError("scalar type domain needs distinct nonempty type names")
        elif not isinstance(typ, str) or not typ:
            raise ValueError("scalar type needs a nonempty type name")
        return ScalarSpec(typ)


PATTERN_TYPE_SPECS = (VRegSpec, MaskSpec, ScalarSpec)


READ_ENVELOPE_STRIDE_INTERPRETATIONS = ("signed", "unsigned")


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

    def encode(self):
        return f"load_policy:{self.mode}"


@dataclass(frozen=True)
class StaticReadExtent:
    """Require a constant offset and a full extent inside a static memref.

    This is an unconditional candidate constraint, independent of load-safety
    policy. The extent is in source elements; physical read envelopes remain
    separate and account for instruction-specific address rounding.
    """

    elements: int

    def __post_init__(self):
        if type(self.elements) is not int or not 0 < self.elements < 2**63:
            raise ValueError("static read extent requires positive int64 elements")

    def encode(self):
        return f"static_read_extent:{self.elements}"


@dataclass(frozen=True)
class ReadEnvelope:
    """Physical read extent supplied by a pattern, checked at selected lowering.

    ``stride_interpretation`` is an explicit declaration for the affine row
    stride named by ``source,offset,stride``.  The default ``"signed"`` keeps
    the historical proof reading and the five-field descriptor unchanged, so a
    signless i16 constant ``0xffff`` is still -1.  ``"unsigned"`` is emitted as
    an optional sixth descriptor field and tells the C++ proof to zero-extend a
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
    stride_interpretation: str = "signed"
    unsigned_stride_multiplier: int = 0

    def __post_init__(self):
        if (type(self.read_bytes) is not int or type(self.logical_bytes) is not int or
                not 0 < self.logical_bytes <= self.read_bytes < 2**63 or
                type(self.block_bytes) is not int or self.block_bytes not in (0, 32)):
            raise ValueError("read envelope requires positive int64 byte extents and block 0 or 32")
        if self.stride_multiplier is not None and (
                type(self.stride_multiplier) is not int or
                not 0 <= self.stride_multiplier < 2**63):
            raise ValueError("read envelope stride multiplier requires nonnegative int64")
        if (type(self.stride_interpretation) is not str or
                self.stride_interpretation not in READ_ENVELOPE_STRIDE_INTERPRETATIONS):
            raise ValueError(
                "read envelope stride interpretation must be 'signed' or 'unsigned'")
        if (type(self.unsigned_stride_multiplier) is not int or
                not 0 <= self.unsigned_stride_multiplier < 2**63 or
                (self.unsigned_stride_multiplier and self.stride_multiplier is None)):
            raise ValueError("unsigned stride term requires an affine nonnegative int64 multiplier")
        if self.stride_multiplier is None and self.stride_interpretation != "signed":
            raise ValueError(
                "read envelope stride interpretation requires a stride multiplier")

    def encode(self):
        descriptor = f"read_envelope:{self.read_bytes}:{self.logical_bytes}:{self.block_bytes}"
        if self.stride_multiplier is not None:
            descriptor = f"{descriptor}:{self.stride_multiplier}"
            # Keep the legacy five-field form for the default so an older
            # consumer continues to parse existing signed descriptors.
            if self.stride_interpretation != "signed" or self.unsigned_stride_multiplier:
                descriptor = f"{descriptor}:{self.stride_interpretation}"
        if self.unsigned_stride_multiplier:
            descriptor = f"{descriptor}:{self.unsigned_stride_multiplier}"
        return descriptor


@dataclass(frozen=True)
class AttributePredicate:
    """A typed, generator-side predicate over one root attribute value.

    Predicates are serialized into their own descriptor field and matched by a
    generic C++ predicate function.  They are deliberately not encoded through
    the exact textual ``attributeConstraints`` equality mechanism: an attribute
    condition asks a semantic question about the value, while a constraint
    compares its printed spelling.
    """

    def encode(self):
        raise NotImplementedError


# State names the generated catalog and the native matcher both understand.
# A new name must be added to the C++ matcher in the same change; accepting an
# arbitrary identifier here would emit a candidate that can never match.
SUPPORTED_MODULE_STATES = ("vmi_fastmath",)


@dataclass(frozen=True)
class ModuleState:
    """One compilation-wide module state value a Rule requires.

    A module state is pipeline configuration, not a root attribute: it is
    recorded once on the outermost module and read back by every consumer.  A
    Rule that carries this predicate is a peer candidate only in that state;
    the generated catalog serializes the predicate and the shared native
    matcher checks it before it compares any ports.  Unknown state names fail
    closed on both sides instead of silently widening a pattern.
    """

    name: str
    value: bool

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(
                r"[a-z][a-z0-9_]*", self.name):
            raise ValueError("module state needs a lowercase identifier name")
        if self.name not in SUPPORTED_MODULE_STATES:
            raise ValueError(f"unsupported module state name: {self.name}")
        if type(self.value) is not bool:
            raise ValueError("module state value must be boolean")

    def encode(self):
        return f"{self.name}={'true' if self.value else 'false'}"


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

    def encode(self):
        return "dense_splat"


DENSE_ATTRIBUTE_CONDITIONS = frozenset((
    "dense_splat", "dense_non_splat", "dense_bool_splat:true",
    "dense_bool_splat:false",
))


@dataclass(frozen=True)
class DenseNonSplat(AttributePredicate):
    """Require a dense payload with more than one stored value."""

    def encode(self):
        return "dense_non_splat"


@dataclass(frozen=True)
class DenseBoolSplat(AttributePredicate):
    """Require an i1 dense splat of the stated boolean value."""

    value: bool

    def __post_init__(self):
        if type(self.value) is not bool:
            raise ValueError("dense boolean splat requires a boolean")

    def encode(self):
        return "dense_bool_splat:" + ("true" if self.value else "false")


@dataclass(frozen=True)
class EnumAttributeEquals(AttributePredicate):
    """Require one PTO enum attribute to carry an exact canonical case.

    The generator encodes the attribute mnemonic and canonical enum spellings,
    never a numeric value.  The shared C++ matcher therefore compares the exact
    generated attribute text instead of keeping a per-root enum table.  An
    absent attribute is interpreted as ``default_case``; ``aliases`` are
    additional canonical spellings accepted for compatibility.  A predicate
    whose ``default_case`` is not in the accepted set rejects an absent
    attribute, which keeps a software selector from matching a native graph.
    """

    mnemonic: str
    case: str
    default_case: str
    aliases: tuple = ()

    def __post_init__(self):
        names = (self.mnemonic, self.case, self.default_case, *self.aliases)
        if any(not isinstance(name, str) or
               not ENUM_IDENTIFIER_RE.fullmatch(name)
               for name in names):
            raise ValueError("enum attribute predicate needs lowercase identifiers")
        if not isinstance(self.aliases, tuple):
            raise ValueError("enum attribute aliases must be a tuple")
        if len(set(self.aliases)) != len(self.aliases) or self.case in self.aliases:
            raise ValueError("enum attribute aliases must be unique and exclude the case")

    def encode(self):
        cases = "|".join((self.case, *self.aliases))
        return f"enum_equals:{self.mnemonic}:{cases}:{self.default_case}"


@dataclass(frozen=True)
class ZeroSplat:
    """Require an integer zero or positive floating zero VMI constant splat."""

    def encode(self):
        return "zero_splat"


@dataclass(frozen=True)
class NotProvenZeroSplat:
    """Complement ZeroSplat, retaining negative zero and unknown values."""

    def encode(self):
        return "not_proven_zero_splat"


@dataclass(frozen=True)
class AllActiveMask:
    """Require proof that every logical lane of one root mask is active.

    This is a value fact, independent of physical padding bits. Native matching
    accepts only all-true logical constants or a constant create_mask prefix
    covering its logical count, optionally through bounded, shape-preserving
    ensure-mask conversions. Dynamic or otherwise unknown masks do not match.
    """

    def encode(self):
        return "all_active_mask"


@dataclass(frozen=True)
class NotProvenAllActiveMask:
    """Match when AllActiveMask cannot be proven, including unknown masks.

    This is the complementary fallback branch, not proof of an inactive lane.
    Both conditions use the same native value-fact query.
    """

    def encode(self):
        return "not_proven_all_active_mask"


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
      :data:`EXACT_MASKED_READ_OPS`; a non-pure access cannot hide under a
      non-read role;
    * every ``memoryRead`` node is one of :data:`EXACT_MASKED_READ_OPS` and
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

    def encode(self):
        return "exact_masked_read"


@dataclass(frozen=True)
class RootMaskedRead(ExactMaskedRead):
    """Read exactly through the supplied physical root-mask parts.

    Matches native gather lowering: inactive physical lanes are not read.
    Padding is controlled by the input mask, not clipped by the consumer.
    Generation requires a direct root-mask operand on every physical read.
    """

    def encode(self):
        return "root_masked_read"


# Physical ops that read one element per active mask lane.  A full-vector load
# with a predicate is deliberately absent: its hardware footprint is a carrier
# block, so a predicate does not make its read exact.
EXACT_MASKED_READ_OPS = ("pto.vgather2", "pto.vgather2_bc")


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
        layouts = tuple(layout if isinstance(layout, FamilyLayout)
                        else FamilyLayout(layout) for layout in self.layouts)
        object.__setattr__(self, "roots", roots)
        object.__setattr__(self, "layouts", layouts)
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "counts", tuple(self.counts))
        object.__setattr__(self, "metadata", tuple(self.metadata))


@dataclass(frozen=True)
class FamilyContext:
    """Concrete axes passed to a family expander."""

    root: str
    element: str
    bits: int
    layout: str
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


class _PatternAPI:
    """Register named patterns and expand finite pattern families."""

    def __init__(self, registry):
        self.registry = registry

    def __call__(self, root, *, N, attrs=None, name=None, where=None,
                 attribute_conditions=None, sources=None, results=None,
                 state=None, assignment=True):
        return self.registry._pattern(
            root, N=N, attrs=attrs, name=name, where=where,
            attribute_conditions=attribute_conditions,
            sources=sources, results=results, state=state, assignment=assignment)

    def family(self, specs):
        return self.registry.family(specs)


class Registry:
    def __init__(self, legal_counts):
        self.legal_counts = legal_counts
        self.rules = []
        self.pattern = _PatternAPI(self)

    def _pattern(self, root, *, N, attrs=None, name=None, where=None,
                 attribute_conditions=None, sources=None, results=None,
                 state=None, assignment=True):
        if not isinstance(assignment, bool):
            raise TypeError("pattern assignment eligibility must be boolean")
        if not N or any(count not in self.legal_counts for count in N):
            raise ValueError(f"pattern element counts must be in {sorted(self.legal_counts)}")
        if name is not None and (not isinstance(name, str) or
                                 not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name)):
            raise ValueError("pattern name must be a nonempty ASCII identifier")
        domains = tuple(sorted((key, value if isinstance(value, tuple) else (value,))
                               for key, value in (attrs or {}).items()))
        if any(not isinstance(key, str) or
               not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key) or
               not values or any(value is None or value == "" for value in values)
               for key, values in domains):
            raise ValueError("root attribute conditions need nonempty identifier names and values")
        raw_conditions = tuple((key, condition)
                               for key, value in sorted((where or {}).items())
                               for condition in (value if isinstance(value, tuple) else (value,)))
        if any(not isinstance(key, str) for key, _ in raw_conditions):
            raise ValueError("operand condition names must be strings")
        conditions = tuple((
            key,
            value.encode()
            if isinstance(value, (ConstantRange, StaticReadExtent, ReadEnvelope, LoadPolicy, ExactMaskedRead, AllActiveMask, NotProvenAllActiveMask, ZeroSplat, NotProvenZeroSplat))
            else value,
        ) for key, value in raw_conditions)
        raw_attribute_conditions = tuple(
            (key, condition)
            for key, value in sorted((attribute_conditions or {}).items())
            for condition in (value if isinstance(value, tuple) else (value,)))
        if any(not isinstance(key, str) or
               not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
               for key, _ in raw_attribute_conditions):
            raise ValueError("attribute condition names must be identifiers")
        if any(not isinstance(condition, AttributePredicate)
               for _, condition in raw_attribute_conditions):
            raise ValueError("unsupported root attribute predicate")
        parsed_attribute_conditions = tuple(
            (key, condition.encode())
            for key, condition in raw_attribute_conditions)
        raw_state = () if state is None else (
            (state,) if isinstance(state, ModuleState) else tuple(state))
        if any(not isinstance(condition, ModuleState)
               for condition in raw_state):
            raise ValueError("unsupported module state predicate")
        encoded_state = tuple(condition.encode() for condition in raw_state)
        if len(set(encoded_state)) != len(encoded_state):
            raise ValueError("duplicate module state predicate")
        if any(not isinstance(key, str) or
               (value not in ("positive", "positive_if_constant",
                             "aligned2", "not_aligned2", "aligned4", "not_aligned4",
                             "aligned16", "not_aligned16", "aligned32", "not_aligned32",
                             "aligned64", "not_aligned64", "aligned128",
                             "not_aligned128", "nonconstant") and
                (not isinstance(value, int) or value < 0))
               for key, value in raw_conditions
               if not isinstance(value, (ConstantRange, StaticReadExtent, ReadEnvelope, LoadPolicy, ExactMaskedRead, AllActiveMask, NotProvenAllActiveMask, ZeroSplat, NotProvenZeroSplat))):
            raise ValueError("unsupported operand constant condition")

        def explicit_ports(value, label):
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
                raise TypeError(
                    f"explicit pattern {label} need VReg, Mask, or Scalar specs")
            return specs

        def register(lowering):
            prefix = lowering.__name__ if name is None else name
            signature = inspect.signature(lowering)
            parameters = list(signature.parameters.values())
            explicit_sources = explicit_ports(sources, "sources")
            explicit_results = explicit_ports(results, "results")
            if explicit_sources is None:
                source_parameters = []
                attribute_parameters = []
                for parameter in parameters:
                    if isinstance(parameter.annotation, PATTERN_TYPE_SPECS):
                        if attribute_parameters:
                            raise ValueError(
                                "typed operands must precede root attributes")
                        source_parameters.append(parameter)
                    else:
                        attribute_parameters.append(parameter)
                source_specs = tuple(
                    parameter.annotation for parameter in source_parameters)
            else:
                # The function may use ``def lowering(*parts)`` or one
                # positional parameter per source group: arity lives in the
                # explicit declaration, so positional parameters are not
                # attributes.  Only a keyword-bindable parameter named after a
                # declared root attribute is an attribute parameter.
                source_specs = explicit_sources
                attribute_names = {key for key, _ in domains}
                attribute_parameters = [
                    parameter for parameter in parameters
                    if parameter.kind not in (inspect.Parameter.VAR_POSITIONAL,
                                              inspect.Parameter.VAR_KEYWORD)
                    and parameter.name in attribute_names]
                if any(isinstance(parameter.annotation, PATTERN_TYPE_SPECS)
                       for parameter in parameters):
                    raise TypeError(
                        "explicit pattern ports cannot be combined with "
                        "annotated operands")
            if not {p.name for p in attribute_parameters}.issubset(
                    {key for key, _ in domains}):
                raise ValueError("pattern parameters must match root attributes")
            if explicit_sources is not None:
                named = {key: object() for key, _ in domains
                         if key in signature.parameters}
                signature.bind(*(object() for _ in source_specs), **named)
            if explicit_results is None:
                declared = signature.return_annotation
                result_specs = declared if isinstance(declared, tuple) else (declared,)
            else:
                if signature.return_annotation is not inspect.Signature.empty:
                    raise TypeError(
                        "explicit pattern results cannot be combined with "
                        "a return annotation")
                result_specs = explicit_results
            if any(
                    not isinstance(result, PATTERN_TYPE_SPECS)
                    for result in result_specs):
                raise TypeError("pattern operand and result need VReg or Mask annotations")
            if any(spec.count is not COUNT_SYMBOL and not isinstance(spec.count, int)
                   for spec in source_specs + result_specs
                   if not isinstance(spec, ScalarSpec)):
                raise ValueError("pattern annotations need a count symbol or a fixed count")
            scalar_axes = tuple(
                (index, spec.type) for index, spec in enumerate(source_specs)
                if type(spec) is ScalarSpec and isinstance(spec.type, tuple))
            if any(isinstance(spec, ScalarSpec) and isinstance(spec.type, tuple)
                   for spec in result_specs):
                raise ValueError("scalar result domains need an explicit concrete result type")
            for scalar_types in product(*(types for _, types in scalar_axes)):
                concrete_sources = list(source_specs)
                for (index, _), typ in zip(scalar_axes, scalar_types):
                    concrete_sources[index] = ScalarSpec(typ)
                concrete_sources = tuple(concrete_sources)
                type_suffix = "".join(
                    f"_arg{index}_{typ.encode('utf-8').hex()}"
                    for (index, types), typ in zip(scalar_axes, scalar_types)
                    if typ != types[0])
                for values in product(*(domain for _, domain in domains)):
                    attributes = tuple((key, value) for (key, _), value in zip(domains, values))
                    suffix = ("".join(f"_{key}_{str(value).lower()}" for key, value in attributes)
                              if any(len(domain) > 1 for _, domain in domains) else "")
                    for count in N:
                        self.rules.append(Rule(f"{prefix}{type_suffix}{suffix}_{count}", root,
                                               count, concrete_sources, result_specs, lowering,
                                               attributes, conditions,
                                               parsed_attribute_conditions,
                                               encoded_state, assignment))
            return lowering
        return register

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
                for root in spec.roots:
                    for element, bits in spec.elements:
                        for layout in spec.layouts:
                            counts = layout.counts or spec.counts
                            context = FamilyContext(root, element, bits,
                                                    layout.name, counts,
                                                    spec.metadata)
                            cases = expander(context)
                            if cases is None:
                                continue
                            if isinstance(cases, FamilyCase):
                                cases = (cases,)
                            else:
                                cases = tuple(cases)
                            for case in cases:
                                if not isinstance(case, FamilyCase):
                                    raise TypeError(
                                        "family expanders must return FamilyCase values")
                                case_counts = case.counts or context.counts
                                self._pattern(
                                    context.root, N=case_counts, attrs=case.attrs,
                                    attribute_conditions=case.attribute_conditions,
                                    state=case.state, assignment=case.assignment
                                )(case.lowering)
            return expander
        return register
