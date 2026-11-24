# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""The legacy oracle: hand transcriptions of the current C++ emit procedures.

Each function mirrors one eval* procedure of VMIRuleEmitter.cpp so the data
driven interpreter can be compared against the path the product runs today.
The transcription is intentionally hand-written and not data driven: a second
independent implementation is what makes the differential test meaningful.

Anchors (authority tree feature/vmi-layout-solver-cost-rework):
  evalSingleVcvtPerChunk  lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:1517
  evalLaneStrideSingleVcvt                              .../VMIRuleEmitter.cpp:1545
  evalTruncIFactorBody                                  .../VMIRuleEmitter.cpp:2517
  evalBitcast                                           .../VMIRuleEmitter.cpp:1637
"""

from __future__ import annotations

from eel.model import Graph, Node, Value
from eel.primitives import mask_for_bits


def _input(graph: Graph, index: int) -> Value:
    return Value("input", index, 0, graph.inputs[index])


def _emit(graph: Graph, op: str, operands, rtype, attrs=None) -> Value:
    graph.nodes.append(Node(op, list(operands), [rtype], dict(attrs or {})))
    return Value("node", len(graph.nodes) - 1, 0, rtype)


def _pset(graph: Graph, types: dict, bits: int) -> Value:
    mask_type = mask_for_bits(types, bits)
    return _emit(graph, f"pto.pset_b{bits}", [], mask_type, {"bits": bits})


def legacy_single_vcvt_per_chunk(binding, types: dict, part: str) -> Graph:
    """Mirror evalSingleVcvtPerChunk: one source mask then one vcvt per part."""
    graph = Graph(binding.rule_id, list(binding.source_parts))
    graph.slots = [None] * len(binding.result_types)
    source_bits = binding.source_parts[0].bits
    mask = _pset(graph, types, source_bits)
    count = len(binding.result_types)
    if len(binding.source_parts) != count:
        raise ValueError("legacy_single_vcvt_per_chunk needs matching part arity")
    for index in range(count):
        source = _input(graph, index)
        result_type = binding.result_types[index]
        graph.slots[index] = _emit(
            graph, "pto.vcvt", [source, mask], result_type, {"part": part}
        )
    return graph


def legacy_trunc_i_even_odd(binding, types: dict) -> Graph:
    """Mirror evalTruncIFactorBody for the D2 dense-split -> contiguous route."""
    graph = Graph(binding.rule_id, list(binding.source_parts))
    graph.slots = [None] * len(binding.result_types)
    result_count = len(binding.result_types)
    source_count = len(binding.source_parts)
    parts = ["EVEN", "ODD"]
    if source_count != len(parts) * result_count:
        raise ValueError("legacy_trunc_i_even_odd needs two source parts per result")
    source_mask = _pset(graph, types, binding.source_parts[0].bits)
    result_mask = _pset(graph, types, binding.result_types[0].bits)
    for chunk in range(result_count):
        partials = []
        for part_index, part in enumerate(parts):
            source = _input(graph, part_index * result_count + chunk)
            result_type = binding.result_types[chunk]
            partials.append(
                _emit(
                    graph, "pto.vcvt", [source, source_mask], result_type, {"part": part}
                )
            )
        merged = partials[0]
        for partial in partials[1:]:
            merged = _emit(
                graph, "pto.vor", [merged, partial, result_mask], binding.result_types[chunk]
            )
        graph.slots[chunk] = merged
    return graph


def legacy_bitcast(binding, types: dict) -> Graph:
    """Mirror evalBitcast: identity when the types agree, else one bitcast."""
    graph = Graph(binding.rule_id, list(binding.source_parts))
    graph.slots = [None] * len(binding.result_types)
    if len(binding.source_parts) != len(binding.result_types):
        raise ValueError("legacy_bitcast needs matching part arity")
    for index, source_type in enumerate(binding.source_parts):
        result_type = binding.result_types[index]
        source = _input(graph, index)
        if source_type == result_type:
            graph.slots[index] = source
        else:
            graph.slots[index] = _emit(
                graph, "pto.vbitcast", [source], result_type, {}
            )
    return graph
