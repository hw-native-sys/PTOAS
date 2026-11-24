# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Test cast acceptance's SSA dependency checks with synthetic parser fixtures.

These fixtures exercise the checker, not ODS verification or numeric semantics.
Native assignment and lowering are exercised by the cast registry lit test.
"""

import check_vmipat_cast_completion as checker
import producer_assignment as assignment


def module_text(name, function_type, body, return_types, return_values):
    return f'''"builtin.module"() ({{
  "func.func"() <{{function_type = {function_type}, sym_name = "{name}"}}> ({{
  {body}
    "func.return"({", ".join(return_values)}) : ({", ".join(return_types)}) -> ()
  }}) : () -> ()
}}) : () -> ()
'''


def parse(name, function_type, body, return_types, return_values):
    text = module_text(name, function_type, body, return_types, return_values)
    return assignment.parse_module(text)[0]


def expect_pass(checker, function, required_op=None, expected=None):
    checker._validate_lowered_dataflow(
        function.name, function, required_op, expected)


def expect_fail(checker, function, pattern, required_op=None, expected=None):
    try:
        checker._validate_lowered_dataflow(
            function.name, function, required_op, expected)
    except SystemExit as error:
        if pattern not in str(error):
            raise AssertionError(f"unexpected failure text: {error}") from error
        return
    raise AssertionError(f"{function.name} was accepted despite {pattern!r}")


def main():
    good = parse(
        "good",
        "(!pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>",
        '    ^bb0(%arg0: !pto.vreg<64xsi32>):\n'
        '    %0 = "pto.vcvt"(%arg0) : (!pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>',
        ["!pto.vreg<64xsi16>"], ["%0"])
    expect_pass(checker, good, "pto.vcvt")

    dead = parse(
        "dead",
        "(!pto.vreg<64xsi32>) -> !pto.vreg<64xsi32>",
        '    ^bb0(%arg0: !pto.vreg<64xsi32>):\n'
        '    %0 = "pto.vcvt"(%arg0) : (!pto.vreg<64xsi32>) -> !pto.vreg<64xsi32>',
        ["!pto.vreg<64xsi32>"], ["%arg0"])
    expect_fail(checker, dead, "no pto.vcvt", "pto.vcvt")
    expect_fail(checker, dead, "dead lowered nodes")

    disconnected = parse(
        "disconnected",
        "(!pto.vreg<64xsi32>) -> !pto.vreg<64xsi32>",
        '    ^bb0(%arg0: !pto.vreg<64xsi32>):\n'
        '    %0 = "pto.constant"() : () -> !pto.vreg<64xsi32>',
        ["!pto.vreg<64xsi32>"], ["%0"])
    expect_fail(checker, disconnected, "does not depend on an argument")

    unused = parse(
        "unused",
        "(!pto.vreg<64xsi32>, !pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>",
        '    ^bb0(%arg0: !pto.vreg<64xsi32>, %arg1: !pto.vreg<64xsi32>):\n'
        '    %0 = "pto.vcvt"(%arg0) : (!pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>',
        ["!pto.vreg<64xsi16>"], ["%0"])
    expect_fail(checker, unused, "unused lowered arguments")

    duplicate = parse(
        "duplicate",
        "(!pto.vreg<64xsi32>) -> (!pto.vreg<64xsi16>, !pto.vreg<64xsi16>)",
        '    ^bb0(%arg0: !pto.vreg<64xsi32>):\n'
        '    %0 = "pto.vcvt"(%arg0) : (!pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>',
        ["!pto.vreg<64xsi16>", "!pto.vreg<64xsi16>"], ["%0", "%0"])
    expect_fail(checker, duplicate, "returned twice")

    body = ('    ^bb0(%arg0: !pto.vreg<64xsi32>, %arg1: !pto.vreg<64xsi32>):\n'
            '    %0 = "pto.vcvt"(%arg0) : (!pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>\n'
            '    %1 = "pto.vcvt"(%arg1) : (!pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>')
    ordered = parse(
        "ordered",
        "(!pto.vreg<64xsi32>, !pto.vreg<64xsi32>) -> "
        "(!pto.vreg<64xsi16>, !pto.vreg<64xsi16>)",
        body, ["!pto.vreg<64xsi16>", "!pto.vreg<64xsi16>"], ["%0", "%1"])
    expect_pass(checker, ordered, expected=(frozenset({0}), frozenset({1})))

    swapped = parse(
        "swapped",
        "(!pto.vreg<64xsi32>, !pto.vreg<64xsi32>) -> "
        "(!pto.vreg<64xsi16>, !pto.vreg<64xsi16>)",
        body, ["!pto.vreg<64xsi16>", "!pto.vreg<64xsi16>"], ["%1", "%0"])
    expect_fail(checker, swapped, "depends on argument parts",
                expected=(frozenset({0}), frozenset({1})))

    # Identical expected footprints cannot distinguish the two returned values;
    # the dependency abstraction cannot prove their semantic lane order.
    # Selector-only swaps need a lane-semantic oracle instead.
    same_source = parse(
        "same_source",
        "(!pto.vreg<64xsi32>) -> (!pto.vreg<64xsi16>, !pto.vreg<64xsi16>)",
        '    ^bb0(%arg0: !pto.vreg<64xsi32>):\n'
        '    %0 = "pto.vcvt"(%arg0) : (!pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>\n'
        '    %1 = "pto.vcvt"(%arg0) : (!pto.vreg<64xsi32>) -> !pto.vreg<64xsi16>',
        ["!pto.vreg<64xsi16>", "!pto.vreg<64xsi16>"], ["%1", "%0"])
    expect_pass(checker, same_source,
                expected=(frozenset({0}), frozenset({0})))

    print("lowered-dataflow probe: 3 accepted shapes, 5 rejected shapes")


if __name__ == "__main__":
    main()
