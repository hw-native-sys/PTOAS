# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""The ODS-driven constructor and the shared plan skeletons.

The constructor is the only construction path: it reads the op's operand and
attribute schema from the ODS-derived table and orders operands by that schema.
There is no per-op and no per-family builder.  The plan skeletons below are the
shared procedure library; they read layout facts and policy derivations, never
a rule id.
"""

from __future__ import annotations

import json
from pathlib import Path

from model import Graph, Node, Rule, SpikeError, TypeDef, Value
from policy import RuntimePattern


class ConstructError(SpikeError):
    """Raised when a requested op cannot be built from its ODS schema."""


class Constructor:
    """Builds nodes generically from the ODS operand/attribute schema."""

    def __init__(self, ops, graph):
        self._ops = ops
        self._graph = graph

    @property
    def graph(self):
        return self._graph

    def build(self, op, operands, attrs, rtypes):
        meta = self._ops.get(op)
        if meta is None:
            raise ConstructError("no ODS metadata for " + op)
        declared_operands = [spec["name"] for spec in meta["operands"]]
        declared_attrs = {spec["name"] for spec in meta["attributes"]}
        unknown_operands = set(operands) - set(declared_operands)
        if unknown_operands:
            raise ConstructError(
                op + ": undeclared operand " + str(sorted(unknown_operands))
            )
        unknown_attrs = set(attrs) - declared_attrs
        if unknown_attrs:
            raise ConstructError(
                op + ": undeclared attribute " + str(sorted(unknown_attrs))
            )
        ordered = []
        for name in declared_operands:
            if name not in operands:
                raise ConstructError(op + ": unbound ODS operand " + name)
            ordered.append(operands[name])
        if len(rtypes) != len(meta["results"]):
            raise ConstructError(
                op
                + ": expected "
                + str(len(meta["results"]))
                + " results, got "
                + str(len(rtypes))
            )
        index = len(self._graph.nodes)
        self._graph.nodes.append(Node(op, ordered, list(rtypes), dict(attrs)))
        return [
            Value("node", index, position, rtypes[position])
            for position in range(len(rtypes))
        ]


def _instantiate(base, lanes):
    return TypeDef(
        name=base.name,
        kind=base.kind,
        elem=base.elem,
        elem_bits=base.elem_bits,
        lanes=lanes,
        packed=base.packed,
        of=base.of,
    )


def _mask_type(bits):
    return TypeDef(name="mask" + str(bits), kind="mask", elem_bits=bits)


def _i32_type():
    return TypeDef(name="i32", kind="scalar", elem="i32", elem_bits=32)


def _emit_prefix_mask(constructor, bits, pattern):
    """Construct the mask the policy derives: a static pset or a runtime plt.

    The runtime route needs the lane count as an i32 operand; the legacy
    materializer creates it with createI32Constant (ConversionInternals.cpp:926),
    so the spike models it as one extra typed graph input.
    """
    if isinstance(pattern, RuntimePattern):
        graph = constructor.graph
        scalar = Value("input", len(graph.inputs), 0, _i32_type())
        graph.inputs.append(scalar)
        return constructor.build(
            pattern.op_template, {"scalar": scalar}, {}, [_mask_type(bits), _i32_type()]
        )[0]
    return constructor.build(
        "pto.pset_b" + str(bits), {}, {"pattern": pattern}, [_mask_type(bits)]
    )[0]


def _mask_bits_for(rule):
    if "maskBits" in rule.facts:
        return rule.facts["maskBits"]
    return 8 if rule.facts.get("sourceBits") == 8 else rule.facts.get("sourceBits", 16)


def _group_slot_trunc_elementwise(rule, types, policy, constructor, graph):
    result = _instantiate(types[rule.result["type"]], rule.result["lanes"])
    bits = _mask_bits_for(rule)
    call = rule.derive["pattern"]
    pattern = policy.derive(call["call"], {"slots": rule.facts["slots"], "bits": bits})
    mask = _emit_prefix_mask(constructor, bits, pattern)
    part = "P0" if rule.facts["resultBits"] == 8 else "EVEN"
    attrs = dict(rule.attrs)
    attrs["part"] = part
    for index in range(rule.source["parts"]):
        graph.slots.append(
            constructor.build(
                "pto.vcvt",
                {"input": graph.inputs[index], "mask": mask},
                attrs,
                [result],
            )[0]
        )


def _narrow_with_parts(rule, types, policy, constructor, graph):
    source_base = types[rule.source["type"]]
    source_parts = [
        _instantiate(source_base, rule.source["lanes"])
        for _ in range(rule.source["parts"])
    ]
    source_is_packed = source_base.packed > 1
    view_type = (
        policy.packed_view_type(source_parts[0])
        if source_is_packed
        else source_parts[0]
    )
    source_mask = _emit_prefix_mask(constructor, view_type.storage_bits, "PAT_ALL")
    parts = rule.facts["parts"]
    stride = rule.facts["resultLaneStride"]
    source_factor = len(parts) // stride
    per_chunk = rule.source["parts"] // source_factor
    for chunk in range(rule.result["parts"]):
        result = _instantiate(types[rule.result["type"]], rule.result["lanes"])
        result_mask = _emit_prefix_mask(constructor, result.storage_bits, "PAT_ALL")
        partials = []
        for part_index in range(source_factor):
            source_index = part_index * per_chunk + chunk
            vcvt_source = graph.inputs[source_index]
            if source_is_packed:
                vcvt_source = constructor.build(
                    policy.unpack_op(), {"input": vcvt_source}, {}, [view_type]
                )[0]
            attrs = dict(rule.attrs)
            attrs["part"] = parts[part_index * stride]
            partials.append(
                constructor.build(
                    "pto.vcvt",
                    {"input": vcvt_source, "mask": source_mask},
                    attrs,
                    [result],
                )[0]
            )
        merged = partials[0]
        for partial in partials[1:]:
            merged = constructor.build(
                "pto.vor",
                {"lhs": merged, "rhs": partial, "mask": result_mask},
                {},
                [result],
            )[0]
        graph.slots.append(merged)


def _narrow_lane_stride_single(rule, types, policy, constructor, graph):
    source_base = types[rule.source["type"]]
    source = _instantiate(source_base, rule.source["lanes"])
    result = _instantiate(types[rule.result["type"]], rule.result["lanes"])
    source_is_packed = source_base.packed > 1
    view_type = policy.packed_view_type(source) if source_is_packed else source
    mask = _emit_prefix_mask(constructor, view_type.storage_bits, "PAT_ALL")
    part = "P0" if rule.facts["resultBits"] == 8 else "EVEN"
    for index in range(rule.source["parts"]):
        vcvt_source = graph.inputs[index]
        if source_is_packed:
            vcvt_source = constructor.build(
                policy.unpack_op(), {"input": vcvt_source}, {}, [view_type]
            )[0]
        attrs = dict(rule.attrs)
        attrs["part"] = part
        graph.slots.append(
            constructor.build(
                "pto.vcvt", {"input": vcvt_source, "mask": mask}, attrs, [result]
            )[0]
        )


def _route_packed_result(
    rule, policy, constructor, graph, source, source_mask, result_type, part
):
    """vcvt to the unpacked view, then reinterpret into the packed result."""
    view_type = policy.packed_view_type(result_type)
    if view_type is None:
        attrs = dict(rule.attrs)
        attrs["part"] = part
        return constructor.build(
            "pto.vcvt", {"input": source, "mask": source_mask}, attrs, [result_type]
        )[0]
    attrs = dict(rule.attrs)
    attrs["part"] = part
    converted = constructor.build(
        "pto.vcvt", {"input": source, "mask": source_mask}, attrs, [view_type]
    )[0]
    return constructor.build(policy.wrap_op(), {"input": converted}, {}, [result_type])[
        0
    ]


def _packed_widen_lane_stride_single(rule, types, policy, constructor, graph):
    source = _instantiate(types[rule.source["type"]], rule.source["lanes"])
    result = _instantiate(types[rule.result["type"]], rule.result["lanes"])
    mask = _emit_prefix_mask(constructor, source.storage_bits, "PAT_ALL")
    part = "P0" if rule.facts["sourceBits"] == 8 else "EVEN"
    for index in range(rule.source["parts"]):
        graph.slots.append(
            _route_packed_result(
                rule,
                policy,
                constructor,
                graph,
                graph.inputs[index],
                mask,
                result,
                part,
            )
        )


def _packed_widen_factor(rule, types, policy, constructor, graph):
    source = _instantiate(types[rule.source["type"]], rule.source["lanes"])
    mask = _emit_prefix_mask(constructor, source.storage_bits, "PAT_ALL")
    parts = rule.facts["parts"]
    source_count = rule.source["parts"]
    for part_index, part in enumerate(parts):
        for chunk in range(source_count):
            result = _instantiate(types[rule.result["type"]], rule.result["lanes"])
            graph.slots.append(
                _route_packed_result(
                    rule,
                    policy,
                    constructor,
                    graph,
                    graph.inputs[chunk],
                    mask,
                    result,
                    part,
                )
            )


def _group_slot_active_lanes(rule, types, policy, constructor, graph):
    """Group-slot active-lane prefix (getStaticPrefixPattern(slots*laneStride))."""
    result = _instantiate(types[rule.result["type"]], rule.result["lanes"])
    bits = _mask_bits_for(rule)
    lane_stride = rule.facts["laneStride"] if rule.facts["laneStride"] > 0 else 1
    active_lanes = rule.facts["slots"] * lane_stride
    pattern = policy.derive(
        "getStaticPrefixPattern", {"activeLanes": active_lanes, "bits": bits}
    )
    mask = _emit_prefix_mask(constructor, bits, pattern)
    part = "EVEN" if rule.facts["sourceBits"] == 2 * rule.facts["resultBits"] else "P0"
    attrs = dict(rule.attrs)
    attrs["part"] = part
    for index in range(rule.source["parts"]):
        graph.slots.append(
            constructor.build(
                "pto.vcvt",
                {"input": graph.inputs[index], "mask": mask},
                attrs,
                [result],
            )[0]
        )


PLANS = {
    "group_slot_trunc_elementwise": _group_slot_trunc_elementwise,
    "group_slot_active_lanes": _group_slot_active_lanes,
    "narrow_with_parts": _narrow_with_parts,
    "narrow_lane_stride_single": _narrow_lane_stride_single,
    "packed_widen_lane_stride_single": _packed_widen_lane_stride_single,
    "packed_widen_factor": _packed_widen_factor,
}


def load_rules(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rules = []
    for item in raw["rules"]:
        rules.append(
            Rule(
                rule_id=item["id"],
                plan=item["plan"],
                case=item["case"],
                facts=item["facts"],
                source=item["source"],
                result=item["result"],
                attrs=item.get("attrs", {}),
                derive=item.get("derive", {}),
            )
        )
    return rules


def emit_rule(rule, types, policy, ops):
    plan = PLANS.get(rule.plan)
    if plan is None:
        raise ConstructError("unknown plan: " + rule.plan)
    graph = Graph(rule.rule_id)
    source_base = types[rule.source["type"]]
    for index in range(rule.source["parts"]):
        graph.inputs.append(
            Value("input", index, 0, _instantiate(source_base, rule.source["lanes"]))
        )
    constructor = Constructor(ops, graph)
    plan(rule, types, policy, constructor, graph)
    return graph
