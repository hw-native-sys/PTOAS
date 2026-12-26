# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Symbolic SSA graph and existing graph checks. Independent of registration and concrete constraints."""

import re
from dataclasses import dataclass
from enum import Enum
from framework.model.lane_proof import LaneProof
from framework.model.spec_types import TypeRef

# Schema-less peek node: derives a scalar from a mask operand's producer.
MASK_COUNT_OP = "@mask_count"

ATTRIBUTE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Value:
    name: str
    type: TypeRef


@dataclass(frozen=True)
class AttrElement:
    """Bind one dense root-attribute element to a typed scalar attribute.

    DenseI64ArrayAttr elements use an i64 (or wider) integer carrier.

    Integer carriers preserve bits (zero extending narrower integers or taking
    same-width floating raw bits); floating carriers require the identical type.
    Bindings resolve before native graph construction.
    """

    name: str
    index: int
    scalar_type: TypeRef

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.name):
            raise ValueError("invalid root attribute name")
        if type(self.index) is not int or not 0 <= self.index < 2**63:
            raise ValueError("attribute element index must fit nonnegative int64")
        if not isinstance(self.scalar_type, TypeRef) or self.scalar_type.kind not in ("integer", "float"):
            raise ValueError("unsupported scalar attribute carrier")


@dataclass(frozen=True)
class Node:
    op: str
    operands: tuple
    attrs: tuple
    results: tuple
    role: str
    lane_proof: LaneProof = LaneProof()


@dataclass(frozen=True)
class DensePrefix:
    """A dense mask template with a fixed active prefix length."""
    count: int

    def __post_init__(self):
        if type(self.count) is not int or self.count < 0:
            raise ValueError("dense prefix length must be a nonnegative integer")


class DenseCombine(Enum):
    """Operations used to combine dense mask runs, independent of names."""
    INTERVAL = -1
    UNION = -2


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
        Native binding groups true lanes into runs, then builds these graph templates.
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
        if any(not isinstance(result_type, TypeRef) for result_type in result_types):
            raise TypeError(f"non-type result for {name}")
        serial = self._next_result
        results = tuple(Value(f"%v{serial + index}", typ) for index, typ in enumerate(result_types))
        self.nodes.append(Node(name, tuple(ordered_operands), tuple(sorted(attrs.items())),
                               results, role, schema.lane_proof))
        self._next_result += len(results)
        return results

    def append_peek(self, op, operand, result_type, role):
        """Record a schema-less node that derives a value from \p operand."""
        result = Value(f"%v{self._next_result}", result_type)
        self.nodes.append(Node(op, (operand,), (), (result,), role, None))
        self._next_result += 1
        return result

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
            required_setup = not node.results and node.role == "memorySetup"
            if any(value in live for value in node.results) or node.role == "memoryWrite" or required_setup:
                live.update(node.operands)
            else:
                raise ValueError(f"dead physical node: {node.op}")

    def cost(self):
        counts = dict.fromkeys(
            (
                "instructionTotal", "semantic", "compute", "rearrange", "layoutRearrangement",
                "predicateSetup", "memorySetup", "interleave", "deinterleave", "unpack",
                "pack", "merge", "memoryRead", "memoryWrite",
            ),
            0,
        )
        for node in self.nodes:
            if node.role in ("view", "scalar"):
                if node.role == "view" and not self.schemas[node.op].is_register_storage_view:
                    raise ValueError(f"non-view operation has view cost role: {node.op}")
                continue
            if self.schemas[node.op].is_register_storage_view:
                raise ValueError(f"view operation must use view cost role: {node.op}")
            if node.role not in counts or node.role == "instructionTotal":
                raise ValueError(f"invalid cost role: {node.role}")
            counts["instructionTotal"] += 1
            counts[node.role] += 1
        return counts

