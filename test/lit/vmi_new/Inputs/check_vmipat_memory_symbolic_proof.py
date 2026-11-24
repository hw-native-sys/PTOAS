#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Focused soundness controls for the symbolic dropped-bound prover.

The prover must only waive ``drop_bound`` for an all-input identity proof.
These synthetic graphs check the two failure modes named by parent review:
a bound that removes a possible lane, and an unmodeled mask producer.
"""

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
CHECKER = Path(__file__).with_name("check_vmipat_memory_combined.py")
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from type_expansion import STORAGE_BITS  # noqa: E402


class Value:
    def __init__(self, type_name):
        self.type = type_name


class Node:
    def __init__(self, op, operands, results, attrs=None):
        self.op = op
        self.operands = list(operands)
        self.results = list(results)
        self.attrs = {} if attrs is None else attrs


class Graph:
    def __init__(self, inputs, nodes):
        self.inputs = list(inputs)
        self.nodes = list(nodes)


def load_checker():
    spec = importlib.util.spec_from_file_location("combined_oracle", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def node(op, operands, results, **attrs):
    return Node(op, operands, [results], attrs)


def mask_type(suffix="b8"):
    return Value(f"!pto.mask<{suffix}>")


def pset_node(pattern, suffix="b8"):
    result = mask_type(suffix)
    return node(f"pto.pset_{suffix}", [], result, pattern=pattern), result


def pand_node(operands):
    result = mask_type("b8")
    return node("pto.pand", operands, result), result


def check(combined, label, graph, expected):
    evidence = combined.prove_drop_bound_redundant(None, None, graph, STORAGE_BITS)
    waived = evidence is not None
    status = "PASS" if waived == expected else "FAIL"
    detail = "proof" if evidence else "fail-closed"
    print(f"SYMBOLIC_PROOF {label} result={detail} {status}")
    return status == "PASS"


def check_all_constant(combined):
    mask = mask_type("b8")
    all_mask, all_result = pset_node("PAT_ALL")
    bound, _ = pand_node([mask, all_result])
    graph = Graph([mask], [all_mask, bound])
    return check(combined, "pand(arg,ALL)_is_identity", graph, True)


def check_arbitrary_rhs(combined):
    mask = mask_type("b8")
    all_mask, all_result = pset_node("PAT_ALL")
    bound, _ = pand_node([all_result, mask, all_result])
    graph = Graph([mask], [all_mask, bound])
    domain = combined._symbolic_env(graph, STORAGE_BITS)[mask]
    if domain[1]:
        raise ValueError("arbitrary mask has guaranteed active lanes")
    return check(combined, "pand(ALL,arg,ALL)_can_clear_lanes", graph, False)


def check_lane_removed(combined):
    mask = mask_type("b8")
    bound_mask, bound_result = pset_node("PAT_VL64")
    bound, _ = pand_node([mask, bound_result])
    graph = Graph([mask], [bound_mask, bound])
    return check(combined, "pand(arg,VL64)_drops_possible_lane", graph, False)


def check_unknown_producer(combined):
    mask = mask_type("b8")
    unknown = Value("!pto.mask<b8>")
    unknown_node = node("pto.mystery_mask", [mask], unknown)
    all_mask, all_result = pset_node("PAT_ALL")
    bound, _ = pand_node([mask, unknown])
    graph = Graph([mask], [unknown_node, all_mask, bound])
    return check(combined, "pand(arg,unknown)_fails_closed", graph, False)


def check_bitcast_support(combined):
    arg = mask_type("b32")
    all32, all32_result = pset_node("PAT_ALL", "b32")
    one = node("pto.constant", [], Value("i32"), value="1 : i32")
    zero = node("pto.constant", [], Value("i32"), value="0 : i32")
    ones = node("pto.vdup", [one.results[0], all32_result],
                Value("!pto.vreg<64xi32>"))
    zeros = node("pto.vdup", [zero.results[0], all32_result],
                 Value("!pto.vreg<64xi32>"))
    selected = node("pto.vsel", [ones.results[0], zeros.results[0], arg],
                    Value("!pto.vreg<64xi32>"))
    bytes_value = node("pto.vbitcast", [selected.results[0]],
                       Value("!pto.vreg<256xi8>"))
    all8, all8_result = pset_node("PAT_ALL")
    zero8 = node("pto.constant", [], Value("i8"), value="0 : i8")
    cmp = node("pto.vcmps", [bytes_value.results[0], zero8.results[0],
                             all8_result], Value("!pto.mask<b8>"),
               cmp_mode="ne")
    bound_mask, bound_result = pset_node("PAT_VL64")
    bound, _ = pand_node([cmp.results[0], bound_result])
    graph = Graph([arg], [all32, one, zero, ones, zeros, selected,
                          bytes_value, all8, zero8, cmp, bound_mask, bound])
    return check(combined, "bitcast_vsel_lane_bound_truncates", graph, False)


def check_predicate_contracts(combined):
    all_node, all_value = pset_node("PAT_ALL")
    zero_node, zero_value = pset_node("PAT_ALLF")
    result = mask_type("b8")
    por = node("pto.por", [zero_value, zero_value, all_value], result)
    graph = Graph([], [all_node, zero_node, por])
    domain = combined._symbolic_env(graph, STORAGE_BITS)[result]
    if domain != (frozenset(), frozenset()):
        raise ValueError("por governing mask incorrectly adds active lanes")
    scalar = Value("i32")
    constant = node("pto.constant", [], scalar, value="3 : i32")
    first_mask, carry = mask_type("b8"), Value("i32")
    first = Node("pto.plt_b8", [scalar], [first_mask, carry])
    second_mask, second_carry = mask_type("b8"), Value("i32")
    second = Node("pto.plt_b8", [carry], [second_mask, second_carry])
    graph = Graph([], [constant, first, second])
    domain = combined._symbolic_env(graph, STORAGE_BITS)[second_mask]
    if domain != (frozenset(), frozenset()):
        raise ValueError("plt scalar carry was not consumed")
    print("SYMBOLIC_PREDICATE_CONTRACTS PASS")
    return True


def main():
    combined = load_checker()
    checks = [
        check_predicate_contracts(combined),
        check_all_constant(combined),
        check_arbitrary_rhs(combined),
        check_lane_removed(combined),
        check_unknown_producer(combined),
        check_bitcast_support(combined),
    ]
    print(f"SYMBOLIC_PROOF_CONTROLS passed={all(checks)}")
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
