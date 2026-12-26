# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""ODS schema and callable op interfaces. Records graph nodes without owning pattern rules."""

import inspect
import json
import keyword
from dataclasses import dataclass
from functools import cached_property, lru_cache
from definitions.constraints.lane_proof import LANE_PROOFS
from framework.model.lane_proof import LaneProof
from framework.model.spec_types import ODS_TYPE_NAMES, TypeRef, load_type_definitions


@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    optional: bool
    variadic: bool
    # Preserve the ODS constraint identity for consumers of operand contracts.
    constraint: str = ""
    allowed_types: tuple = ()
    absent_string_value: str | None = None
    integer_value_type: TypeRef | None = None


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
    # Separate from purity: implicit register writes still forbid CSE.
    has_only_implicit_register_effects: bool = False
    has_exact_masked_element_reads: bool = False
    is_register_storage_view: bool = False
    lane_proof: LaneProof = LaneProof()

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


def _integer_attribute_type(records, attribute):
    """Read builtin integer storage from ODS valueType, including wrapped attrs."""
    from framework.model.spec_types import integer_type
    reference = attribute.get("valueType")
    if not reference:
        return None
    value_type = records[reference["def"]]
    bases = value_type["!superclasses"]
    for base, signedness in (("I", "signless"), ("SI", "signed"), ("UI", "unsigned")):
        if base in bases:
            return integer_type(value_type["bitwidth"], signedness)
    return None


def _schema_fields(records, record, name, dag):
    result = []
    for reference, field_name in record[dag]["args"]:
        bases = records[reference["def"]]["!superclasses"]
        if "TypeConstraint" in bases:
            kind = "value"
        elif "AttrConstraint" in bases:
            kind = "attr"
        else:
            raise ValueError(f"unsupported ODS field {name}.{field_name}: {bases}")
        result.append(
            Field(
                field_name,
                kind,
                "Optional" in bases or "OptionalAttr" in bases or "DefaultValuedAttr" in bases,
                "Variadic" in bases or "VariadicOfVariadic" in bases,
                reference["def"],
                tuple(item["def"] for item in records[reference["def"]].get("allowedTypes", ())),
                # VMI matching treats an omitted predication mode as zero.
                # This is framework semantics, not an ODS default-valued attr.
                "zero" if field_name == "pmode" and name.startswith("pto.vmi.") else None,
                _integer_attribute_type(records, records[reference["def"]]),
            )
        )
    return tuple(result)


def load_schemas(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    load_type_definitions(records)
    schemas = {}
    for record_name, record in records.items():
        if not isinstance(record, dict) or "Op" not in record.get("!superclasses", ()):
            continue
        dialect = records[record["opDialect"]["def"]]["name"]
        name = f"{dialect}.{record['opName']}"
        trait_names = {_trait_name(trait, records) for trait in record.get("traits", ())}

        arguments = _schema_fields(records, record, name, "arguments")
        results = _schema_fields(records, record, name, "results")
        if any(field.kind != "value" for field in results):
            raise ValueError(f"non-value ODS result in {name}")
        schemas[name] = OpSchema(
            name,
            tuple(f for f in arguments if f.kind == "value"),
            tuple(f for f in arguments if f.kind == "attr"),
            results,
            len(record["regions"]["args"]),
            "Pure" in trait_names or "NoMemoryEffect" in trait_names,
            frozenset(trait_names),
            record_name == "PTO_VsqzOp",
            record_name in {"PTO_Vgather2Op", "PTO_Vgather2BcOp"},
            record_name in {"PTO_PbitcastOp", "PTO_VbitcastOp"},
            LANE_PROOFS.get(record_name, LaneProof()),
        )
    return schemas


def python_name(op_name):
    return ".".join(part + "_" if keyword.iskeyword(part) else part for part in op_name.split("."))


@lru_cache(maxsize=1024)
def ods_signature(schema):
    positional = [
        inspect.Parameter(python_name(field.name), inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for field in schema.operands
    ]
    keywords = [
        inspect.Parameter(
            python_name(field.name),
            inspect.Parameter.KEYWORD_ONLY,
            default=None if field.optional else inspect.Parameter.empty,
        )
        for field in schema.attrs + schema.results
    ]
    if schema.regions:
        keywords.append(inspect.Parameter("regions", inspect.Parameter.KEYWORD_ONLY))
    keywords.append(inspect.Parameter("role", inspect.Parameter.KEYWORD_ONLY))
    return inspect.Signature(positional + keywords)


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
        if member == "attrs":
            from framework.model.spec_types import AttributeNamespace
            return AttributeNamespace(self.prefix)
        canonical = member[:-1] if member.endswith("_") and keyword.iskeyword(member[:-1]) else member
        name = f"{self.prefix}.{canonical}"
        if name not in self.schemas and not any(op.startswith(name + ".") for op in self.schemas):
            # The graph facade also provides the dialect's ODS types. This
            # keeps ``pto.<type>`` usable inside pattern functions where the
            # facade parameter shadows the imported module namespace.
            if (self.prefix, canonical) in ODS_TYPE_NAMES:
                return TypeRef("ods", (self.prefix, canonical))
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
        if any(field.name in named for field in schema.operands[: len(args)]):
            raise TypeError(f"duplicate operand for {name}")
        result_types = self._result_types(schema, named, name)
        attrs = {}
        for field in schema.attrs:
            if field.name in named:
                value = named.pop(field.name)
                if value is not None:
                    attrs[field.name] = value
        if named:
            raise TypeError(f"unknown ODS fields for {name}: {sorted(named)}")
        graph = self.graph() if callable(self.graph) else self.graph
        values = graph.emit(name, operands=operands, attrs=attrs, result_types=result_types, role=role)
        return values[0] if len(values) == 1 else values

    @staticmethod
    def _result_types(schema, named, name):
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
        return result_types

    def mask_count(self, mask, *, role="scalar"):
        """Bind the compile-time prefix length of a `create_mask` mask as i32.

        The value is not a graph input: the builder reads it from the mask
        producer, so one registration serves every constant prefix length.
        """
        from framework.model.graph_model import MASK_COUNT_OP
        from framework.model.spec_types import builtin
        graph = self.graph() if callable(self.graph) else self.graph
        return graph.append_peek(MASK_COUNT_OP, mask, builtin.i32, role)
