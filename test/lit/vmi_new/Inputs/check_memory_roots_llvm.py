# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify the data flow of the retired memory roots in emitted VPTO LLVM IR.

The lit test checks that the expected intrinsics exist.  This checker parses
the real ``--emit-vpto-llvm-ir`` output and proves, for every kernel, which
memory address feeds which value:

* ``slot_kernel``: eight scalar reads of ``src`` at byte offsets
  ``0, 32, ..., 224`` (``BRC_B32``) feed eight one-point stores of ``dst`` at
  byte offsets ``0, 4, ..., 28`` (``1PT_B32``), in order.
* ``broadcast_kernel``: one ``E2B_B32`` read at ``src[0]`` feeds one full
  ``NORM_B32`` store at ``dst[0]``; the store predicate is ``PAT_ALL``.
* ``expand_kernel``: the passthru vector is loaded from ``dst`` (not
  ``src``); the gather base is ``src``; ``vusqz`` derives prefix indices from
  the runtime prefix predicate; ``vsel`` takes ``(gather, passthru, mask)`` in
  that order; and the result is stored back to ``dst`` with a ``PAT_ALL``
  predicate.  The runtime predicate is ``plt(clamp(active, 0, 64))``.

``--self-test`` additionally mutates the emitted IR (wrong data, wrong base
address, wrong offset, wrong mask, wrong select arms) and requires the same
validator to reject every mutation for the intended reason.
"""

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class CheckError(ValueError):
    """Raised when the emitted LLVM violates the expected data flow."""


VALUE_RE = re.compile(r"%[-A-Za-z$._0-9]+")
DEF_RE = re.compile(r"^define void @([-\w.$]+)\((.*)\) #\d+ \{$")
ARG_RE = re.compile(r"^(.*?)\s*(%[-A-Za-z$._0-9]+)$")
CALL_RE = re.compile(r"^call\s+(.+?)\s+@([-\w.$]+)\((.*)\)$")
BITCAST_RE = re.compile(r"^bitcast\s+(.+?)\s+(%[-A-Za-z$._0-9]+)\s+to\s+(.+)$")
GEP_RE = re.compile(
    r"^getelementptr\s+.+?,\s*(ptr addrspace\(\d+\)\s+%[-A-Za-z$._0-9]+),"
    r"\s*i64\s+(-?\d+)$"
)
EXTRACT_RE = re.compile(r"^extractvalue\s+\{.*?\}\s+(%[-A-Za-z$._0-9]+),\s*(\d+)$")
SELECT_RE = re.compile(r"^select\s+i1\s+(%[-A-Za-z$._0-9]+),\s*(.+?),\s*(.+)$")
ICMP_RE = re.compile(r"^icmp\s+(\w+)\s+.+?\s+(%[-A-Za-z$._0-9]+),\s*(-?\d+)$")
TRUNC_RE = re.compile(r"^trunc\s+.+?\s+(%[-A-Za-z$._0-9]+)\s+to\s+.+$")
PHI_RE = re.compile(
    r"^phi\s+.+?\s+\[\s*(%[-A-Za-z$._0-9]+),\s*.+?\],\s*"
    r"\[\s*(-?\d+),\s*.+?\s*\]$"
)
ADD_RE = re.compile(r"^add\s+.+?\s+(%[-A-Za-z$._0-9]+),\s*(-?\d+)$")


def split_top_level(text: str, separator: str = ",") -> List[str]:
    """Split on a separator that is not nested in <>, {}, (), or []."""
    parts: List[str] = []
    current: List[str] = []
    depth = 0
    for char in text:
        if char in "<{([":
            depth += 1
        elif char in ">})]":
            depth -= 1
        if char == separator and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def value_of(text: str) -> Optional[str]:
    match = VALUE_RE.search(text)
    return match.group(0) if match else None


def immediates(text: str) -> List[int]:
    return [int(item) for item in re.findall(r"(?<![\w.])-?\d+(?![\w.])", text)]


@dataclass
class Instr:
    result: str
    op: str
    raw: str
    operands: Tuple[str, ...] = ()
    args: Tuple[str, ...] = ()
    callee: str = ""
    imm: Optional[int] = None


@dataclass
class Function:
    name: str
    args: List[Tuple[str, str]]
    instructions: List[Instr] = field(default_factory=list)

    def arg_name(self, index: int) -> str:
        return self.args[index][1]

    def lookup(self, value: str) -> Optional[Instr]:
        for instr in self.instructions:
            if instr.result == value:
                return instr
        return None

    def calls(self, callee: str) -> List[Instr]:
        return [instr for instr in self.instructions if instr.callee == callee]

    def with_op(self, op: str) -> List[Instr]:
        return [instr for instr in self.instructions if instr.op == op]


def parse_arg_list(text: str) -> List[Tuple[str, str]]:
    args: List[Tuple[str, str]] = []
    for item in split_top_level(text):
        match = ARG_RE.match(item.strip())
        if not match:
            raise CheckError(f"cannot parse LLVM function argument: {item!r}")
        args.append((match.group(1).strip(), match.group(2)))
    return args


def parse_instruction(raw: str) -> Optional[Instr]:
    line = raw.split(";", 1)[0].strip()
    if not line:
        return None
    result = ""
    rest = line
    match = re.match(r"^(%[-A-Za-z$._0-9]+)\s*=\s*(.+)$", line)
    if match:
        result, rest = match.group(1), match.group(2)
    if rest.startswith("call "):
        call = CALL_RE.match(rest)
        if not call:
            raise CheckError(f"cannot parse call: {raw.strip()}")
        args_text = call.group(3)
        return Instr(
            result,
            "call",
            raw,
            args=tuple(split_top_level(args_text)),
            callee=call.group(2),
            operands=tuple(VALUE_RE.findall(args_text)),
        )
    if rest.startswith("bitcast "):
        bitcast = BITCAST_RE.match(rest)
        if not bitcast:
            raise CheckError(f"cannot parse bitcast: {raw.strip()}")
        return Instr(result, "bitcast", raw, operands=(bitcast.group(2),))
    if rest.startswith("getelementptr "):
        gep = GEP_RE.match(rest)
        if not gep:
            raise CheckError(f"cannot parse getelementptr: {raw.strip()}")
        return Instr(
            result,
            "getelementptr",
            raw,
            operands=(value_of(gep.group(1)),),
            imm=int(gep.group(2)),
        )
    if rest.startswith("extractvalue "):
        extract = EXTRACT_RE.match(rest)
        if not extract:
            raise CheckError(f"cannot parse extractvalue: {raw.strip()}")
        return Instr(
            result,
            "extractvalue",
            raw,
            operands=(extract.group(1),),
            imm=int(extract.group(2)),
        )
    if rest.startswith("select "):
        select = SELECT_RE.match(rest)
        if not select:
            raise CheckError(f"cannot parse select: {raw.strip()}")
        return Instr(
            result,
            "select",
            raw,
            operands=(select.group(1),),
            args=(select.group(2).strip(), select.group(3).strip()),
        )
    if rest.startswith("icmp "):
        icmp = ICMP_RE.match(rest)
        if not icmp:
            raise CheckError(f"cannot parse icmp: {raw.strip()}")
        return Instr(
            result, "icmp", raw, operands=(icmp.group(2),), imm=int(icmp.group(3))
        )
    if rest.startswith("trunc "):
        trunc = TRUNC_RE.match(rest)
        if not trunc:
            raise CheckError(f"cannot parse trunc: {raw.strip()}")
        return Instr(result, "trunc", raw, operands=(trunc.group(1),))
    if rest.startswith("phi "):
        phi = PHI_RE.match(rest)
        if not phi:
            return None
        return Instr(result, "phi", raw, operands=(phi.group(1),))
    if rest.startswith("add "):
        add = ADD_RE.match(rest)
        if not add:
            return None
        return Instr(
            result, "add", raw, operands=(add.group(1),), imm=int(add.group(2))
        )
    if rest.startswith(("br ", "ret ", "unreachable", "label")):
        return None
    word = rest.split(None, 1)[0] if rest else ""
    return Instr(result, word, raw, operands=tuple(VALUE_RE.findall(rest)))


def parse_functions(text: str) -> Dict[str, Function]:
    lines = text.splitlines()
    functions: Dict[str, Function] = {}
    index = 0
    while index < len(lines):
        match = DEF_RE.match(lines[index])
        if not match:
            index += 1
            continue
        name = match.group(1)
        function = Function(name, parse_arg_list(match.group(2)))
        index += 1
        while index < len(lines) and lines[index] != "}":
            instruction = parse_instruction(lines[index])
            if instruction is not None:
                function.instructions.append(instruction)
            index += 1
        functions[name] = function
        index += 1
    return functions


def one_function(functions: Dict[str, Function], stem: str) -> Function:
    matches = [
        function
        for name, function in functions.items()
        if name == stem or name.startswith(stem + "_")
    ]
    if len(matches) != 1:
        raise CheckError(
            f"{stem}: expected one LLVM definition, found "
            f"{[function.name for function in matches]}"
        )
    return matches[0]


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise CheckError(message)


def call_value(instr: Instr, index: int) -> Optional[str]:
    return value_of(instr.args[index])


def call_imm(instr: Instr, index: int) -> int:
    match = re.search(r"(?<![\w.])-?\d+(?![\w.])", instr.args[index])
    if not match:
        raise CheckError(
            f"{instr.callee}: argument {index} is not an immediate: "
            f"{instr.args[index]!r}"
        )
    return int(match.group(0))


def expect_call_value(
    function: Function, instr: Instr, index: int, expected: str, label: str
) -> None:
    actual = call_value(instr, index)
    expect(
        actual == expected,
        f"{function.name}: {label} uses {actual}, expected {expected}",
    )


def expect_call_imm(
    function: Function, instr: Instr, index: int, expected: int, label: str
) -> None:
    actual = call_imm(instr, index)
    expect(
        actual == expected,
        f"{function.name}: {label} immediate {actual}, expected {expected}",
    )


def strip_bitcasts(function: Function, value: Optional[str]) -> Optional[str]:
    seen = set()
    while value is not None and value not in seen:
        seen.add(value)
        instr = function.lookup(value)
        if instr is None or instr.op != "bitcast":
            return value
        value = instr.operands[0]
    return value


def all_active_mask(function: Function, value: Optional[str], label: str) -> Instr:
    expect(value is not None, f"{function.name}: {label} has no mask value")
    instr = function.lookup(value)
    expect(
        instr is not None and instr.callee == "llvm.hivm.pset.b32",
        f"{function.name}: {label} mask is not a pset.b32 call",
    )
    expect_call_imm(function, instr, 0, 0, f"{label} (PAT_ALL)")
    return instr


def prefix_mask(function: Function, value: Optional[str]) -> Instr:
    expect(value is not None, f"{function.name}: select has no predicate value")
    instr = function.lookup(value)
    expect(instr is not None, f"{function.name}: select predicate {value} is undefined")
    expect(
        instr.op == "extractvalue",
        f"{function.name}: select predicate {value} is not the plt mask; "
        f"got {instr.op} {instr.raw.strip()}",
    )
    expect(
        instr.imm == 0,
        f"{function.name}: select predicate extractvalue result index "
        f"{instr.imm}, expected 0",
    )
    plt = function.lookup(instr.operands[0])
    expect(
        plt is not None and plt.callee == "llvm.hivm.plt.b32.v300",
        f"{function.name}: select predicate is not produced by llvm.hivm.plt.b32.v300",
    )
    return plt


def evaluate_scalar(function: Function, value: str, active: int) -> int:
    """Evaluate the runtime active-count expression for one input."""
    depth = [0]

    def eval_value(name: str) -> int:
        if name == function.arg_name(2):
            return active
        depth[0] += 1
        if depth[0] > 256:
            raise CheckError(f"{function.name}: active-count expression is recursive")
        try:
            return eval_defined(name)
        finally:
            depth[0] -= 1

    def eval_defined(name: str) -> int:
        instr = function.lookup(name)
        expect(
            instr is not None,
            f"{function.name}: active-count operand {name} is undefined",
        )
        if instr.op == "select":
            condition = evaluate_condition(instr.operands[0])
            branch = instr.args[0] if condition else instr.args[1]
            branch_value = value_of(branch)
            if branch_value is not None:
                return eval_value(branch_value)
            numbers = immediates(branch)
            expect(
                len(numbers) == 1,
                f"{function.name}: cannot evaluate select arm {branch!r}",
            )
            return numbers[0]
        if instr.op == "trunc":
            return eval_value(instr.operands[0]) & 0xFFFFFFFF
        if instr.op == "add":
            return eval_value(instr.operands[0]) + (instr.imm or 0)
        raise CheckError(
            f"{function.name}: unsupported active-count operation "
            f"{instr.op!r} in {instr.raw.strip()}"
        )

    def evaluate_condition(name: str) -> bool:
        instr = function.lookup(name)
        expect(
            instr is not None and instr.op == "icmp",
            f"{function.name}: condition {name} is not an icmp",
        )
        predicate_match = re.search(r"\bicmp\s+(\w+)\s", instr.raw)
        expect(
            predicate_match is not None, f"{function.name}: cannot read icmp predicate"
        )
        predicate = predicate_match.group(1)
        left = eval_value(instr.operands[0])
        right = instr.imm
        expect(right is not None, f"{function.name}: icmp has no immediate operand")
        comparisons = {
            "sgt": left > right,
            "slt": left < right,
            "sge": left >= right,
            "sle": left <= right,
            "ult": (left & 0xFFFFFFFFFFFFFFFF) < (right & 0xFFFFFFFFFFFFFFFF),
            "ugt": (left & 0xFFFFFFFFFFFFFFFF) > (right & 0xFFFFFFFFFFFFFFFF),
        }
        expect(
            predicate in comparisons,
            f"{function.name}: unsupported icmp predicate {predicate}",
        )
        return comparisons[predicate]

    return eval_value(value)


def check_slot(function: Function) -> Dict[str, object]:
    expect(
        len(function.args) == 2,
        f"{function.name}: expected 2 arguments, found {len(function.args)}",
    )
    src, dst = function.arg_name(0), function.arg_name(1)
    loads = function.calls("llvm.hivm.vldsx1.v64f32")
    stores = function.calls("llvm.hivm.vstsx1.v64i32")
    expect(
        len(loads) == 8, f"{function.name}: expected 8 slot loads, found {len(loads)}"
    )
    expect(
        len(stores) == 8,
        f"{function.name}: expected 8 one-point stores, found {len(stores)}",
    )
    for index, (load, store) in enumerate(zip(loads, stores)):
        expect_call_value(function, load, 0, src, f"slot load {index} base")
        expect_call_imm(function, load, 1, index * 32, f"slot load {index} byte offset")
        expect_call_imm(function, load, 2, 3, f"slot load {index} dist (BRC_B32)")
        expect_call_imm(function, load, 3, 0, f"slot load {index} post-update")
        data = strip_bitcasts(function, call_value(store, 0))
        expect(
            data == load.result,
            f"{function.name}: store {index} data {data} is not load "
            f"{index} result {load.result}",
        )
        expect_call_value(function, store, 1, dst, f"slot store {index} base")
        expect_call_imm(
            function, store, 2, index * 4, f"slot store {index} byte offset"
        )
        expect_call_imm(function, store, 3, 5, f"slot store {index} dist (1PT_B32)")
        expect_call_imm(function, store, 4, 0, f"slot store {index} post-update")
        expect(
            "undef" in store.args[5],
            f"{function.name}: slot store {index} must ignore its predicate, "
            f"got {store.args[5]!r}",
        )
    return {
        "loads": len(loads),
        "stores": len(stores),
        "load_offsets": [call_imm(load, 1) for load in loads],
        "store_offsets": [call_imm(store, 2) for store in stores],
    }


def check_broadcast(function: Function) -> Dict[str, object]:
    expect(
        len(function.args) == 2,
        f"{function.name}: expected 2 arguments, found {len(function.args)}",
    )
    src, dst = function.arg_name(0), function.arg_name(1)
    loads = function.calls("llvm.hivm.vldsx1.v64f32")
    stores = function.calls("llvm.hivm.vstsx1.v64f32")
    expect(
        len(loads) == 1,
        f"{function.name}: expected 1 broadcast load, found {len(loads)}",
    )
    expect(
        len(stores) == 1,
        f"{function.name}: expected 1 broadcast store, found {len(stores)}",
    )
    expect(
        not function.calls("llvm.hivm.plt.b32.v300"),
        f"{function.name}: broadcast must not use a runtime prefix mask",
    )
    load, store = loads[0], stores[0]
    expect_call_value(function, load, 0, src, "broadcast load base")
    expect_call_imm(function, load, 1, 0, "broadcast load byte offset")
    expect_call_imm(function, load, 2, 17, "broadcast load dist (E2B_B32)")
    expect_call_imm(function, load, 3, 0, "broadcast load post-update")
    data = strip_bitcasts(function, call_value(store, 0))
    expect(
        data == load.result,
        f"{function.name}: broadcast store data {data} is not load result "
        f"{load.result}",
    )
    expect_call_value(function, store, 1, dst, "broadcast store base")
    expect_call_imm(function, store, 2, 0, "broadcast store byte offset")
    expect_call_imm(function, store, 3, 2, "broadcast store dist (NORM_B32)")
    expect_call_imm(function, store, 4, 0, "broadcast store post-update")
    all_active_mask(function, call_value(store, 5), "broadcast store predicate")
    return {"load": (src, 0, 17), "store": (dst, 0, 2)}


def check_expand(function: Function) -> Dict[str, object]:
    expect(
        len(function.args) == 3,
        f"{function.name}: expected 3 arguments, found {len(function.args)}",
    )
    expect(
        function.args[2][0] == "i64",
        f"{function.name}: active-count argument must be i64, "
        f"got {function.args[2][0]}",
    )
    src, dst, active = (function.arg_name(index) for index in range(3))

    plts = function.calls("llvm.hivm.plt.b32.v300")
    expect(
        len(plts) == 1,
        f"{function.name}: expected 1 runtime prefix mask, found {len(plts)}",
    )
    plt = plts[0]
    count_value = call_value(plt, 0)
    expect(
        count_value is not None, f"{function.name}: plt has no runtime count operand"
    )
    closure: List[Instr] = []
    pending = [count_value]
    visited = set()
    while pending:
        value = pending.pop()
        if value in visited or value == active:
            continue
        visited.add(value)
        instr = function.lookup(value)
        if instr is None:
            continue
        closure.append(instr)
        pending.extend(instr.operands)
    ops = {instr.op for instr in closure}
    expect(
        {"icmp", "select", "trunc"}.issubset(ops),
        f"{function.name}: runtime active count is not clamped through "
        f"icmp/select/trunc; saw {sorted(ops)}",
    )
    for sample in (-1, 0, 1, 37, 63, 64, 65, 1000):
        expected = min(max(sample, 0), 64)
        actual = evaluate_scalar(function, count_value, sample)
        expect(
            actual == expected,
            f"{function.name}: active count for {sample} is {actual}, "
            f"expected clamp(active,0,64)={expected}",
        )

    extracts = [
        instr
        for instr in function.with_op("extractvalue")
        if instr.operands[0] == plt.result
    ]
    masks = [instr for instr in extracts if instr.imm == 0]
    counts = [instr for instr in extracts if instr.imm == 1]
    expect(
        len(masks) == 1 and len(counts) == 1,
        f"{function.name}: expected plt mask and carry results, found "
        f"{[(instr.result, instr.imm) for instr in extracts]}",
    )
    plt_mask = masks[0].result

    passthru_loads = function.calls("llvm.hivm.vldsx1.v64f32")
    expect(
        len(passthru_loads) == 1,
        f"{function.name}: expected 1 passthru load, found {len(passthru_loads)}",
    )
    passthru = passthru_loads[0]
    expect_call_value(function, passthru, 0, dst, "expand passthru base")
    expect_call_imm(function, passthru, 1, 0, "expand passthru byte offset")
    expect_call_imm(function, passthru, 2, 0, "expand passthru dist (NORM)")
    expect_call_imm(function, passthru, 3, 0, "expand passthru post-update")

    gathers = function.calls("llvm.hivm.vgather2.bc.v64f32")
    expect(
        len(gathers) == 1, f"{function.name}: expected 1 gather, found {len(gathers)}"
    )
    gather = gathers[0]
    base_value = call_value(gather, 0)
    expect(base_value is not None, f"{function.name}: gather has no base pointer")
    base = function.lookup(base_value)
    expect(
        base is not None and base.op == "getelementptr",
        f"{function.name}: gather base {base_value} is not a gep",
    )
    expect(
        base.operands[0] == src,
        f"{function.name}: gather base is {base.operands[0]}, expected source {src}",
    )
    expect(
        base.imm == 0,
        f"{function.name}: gather base element offset {base.imm}, expected 0",
    )

    vusqz = function.calls("llvm.hivm.vusqz.m.v64i32")
    expect(len(vusqz) == 1, f"{function.name}: expected 1 vusqz, found {len(vusqz)}")
    index = vusqz[0]
    expect(
        call_value(index, 1) == plt_mask,
        f"{function.name}: vusqz predicate is {call_value(index, 1)}, "
        f"expected plt mask {plt_mask}",
    )
    expect(
        call_value(gather, 1) == index.result,
        f"{function.name}: gather index is {call_value(gather, 1)}, "
        f"expected vusqz result {index.result}",
    )
    expect(
        call_value(gather, 2) == plt_mask,
        f"{function.name}: gather predicate is {call_value(gather, 2)}, "
        f"expected plt mask {plt_mask}",
    )

    vdups = function.calls("llvm.hivm.vdups.z.v64i32")
    expect(
        len(vdups) == 1,
        f"{function.name}: expected 1 zero index carrier, found {len(vdups)}",
    )
    carrier = vdups[0]
    expect_call_imm(function, carrier, 0, 0, "index carrier scalar")
    expect_call_imm(function, carrier, 2, 1, "index carrier step")
    expect(
        call_value(index, 0) == carrier.result,
        f"{function.name}: vusqz carrier is {call_value(index, 0)}, "
        f"expected {carrier.result}",
    )
    all_active_mask(function, call_value(carrier, 1), "index carrier predicate")

    selects = function.calls("llvm.hivm.vsel.v64f32")
    expect(
        len(selects) == 1, f"{function.name}: expected 1 select, found {len(selects)}"
    )
    select = selects[0]
    expect(
        call_value(select, 0) == gather.result,
        f"{function.name}: select first arm is {call_value(select, 0)}, "
        f"expected gather {gather.result}",
    )
    expect(
        call_value(select, 1) == passthru.result,
        f"{function.name}: select second arm is {call_value(select, 1)}, "
        f"expected passthru {passthru.result}",
    )
    expect(
        call_value(select, 2) == plt_mask,
        f"{function.name}: select predicate is {call_value(select, 2)}, "
        f"expected plt mask {plt_mask}",
    )

    stores = function.calls("llvm.hivm.vstsx1.v64f32")
    expect(
        len(stores) == 1,
        f"{function.name}: expected 1 expand store, found {len(stores)}",
    )
    store = stores[0]
    expect(
        call_value(store, 0) == select.result,
        f"{function.name}: store data is {call_value(store, 0)}, "
        f"expected select {select.result}",
    )
    expect_call_value(function, store, 1, dst, "expand store base")
    expect_call_imm(function, store, 2, 0, "expand store byte offset")
    expect_call_imm(function, store, 3, 2, "expand store dist (NORM_B32)")
    expect_call_imm(function, store, 4, 0, "expand store post-update")
    store_mask = call_value(store, 5)
    all_active_mask(function, store_mask, "expand store predicate")
    expect(
        store_mask != plt_mask,
        f"{function.name}: expand store uses the prefix mask as its "
        f"predicate; inactive lanes would not preserve dst",
    )

    return {
        "active_arg": active,
        "plt_mask": plt_mask,
        "passthru": (dst, 0),
        "gather_base": (src, 0),
        "select": (gather.result, passthru.result, plt_mask),
        "store": (dst, 0, 2),
    }


def validate_text(text: str) -> Tuple[Dict[str, object], ...]:
    expect("!pto." not in text, "emitted LLVM still contains a !pto. type")
    expect(
        "unrealized_conversion_cast" not in text,
        "emitted LLVM still contains unrealized_conversion_cast",
    )
    functions = parse_functions(text)
    slot = check_slot(one_function(functions, "slot_kernel"))
    broadcast = check_broadcast(one_function(functions, "broadcast_kernel"))
    expand = check_expand(one_function(functions, "expand_kernel"))
    return slot, broadcast, expand


def function_body_lines(text: str, stem: str) -> Tuple[List[str], int, int]:
    functions = parse_functions(text)
    name = one_function(functions, stem).name
    lines = text.splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if DEF_RE.match(line) and DEF_RE.match(line).group(1) == name
    )
    end = next(index for index in range(start + 1, len(lines)) if lines[index] == "}")
    return lines, start, end


def mutate_function(text: str, stem: str, mutator) -> str:
    lines, start, end = function_body_lines(text, stem)
    functions = parse_functions(text)
    function = one_function(functions, stem)
    body = lines[start + 1 : end]
    mutator(body, function)
    return "\n".join(lines[: start + 1] + body + lines[end:])


def mut_slot_store_data(body: List[str], function: Function) -> None:
    indices = [
        index
        for index, line in enumerate(body)
        if "llvm.hivm.vstsx1.v64i32" in line and "declare" not in line
    ]
    expect(len(indices) >= 2, f"{function.name}: mutation needs two stores")
    values = [
        re.search(r"<64 x i32> (%[-A-Za-z$._0-9]+),", body[index]).group(1)
        for index in indices
    ]
    body[indices[0]] = body[indices[0]].replace(values[0], values[1], 1)
    body[indices[1]] = body[indices[1]].replace(values[1], values[0], 1)


def mut_slot_load_base(body: List[str], function: Function) -> None:
    index = next(
        index
        for index, line in enumerate(body)
        if "llvm.hivm.vldsx1.v64f32" in line and "declare" not in line
    )
    old = f"ptr addrspace(6) {function.arg_name(0)}"
    new = f"ptr addrspace(6) {function.arg_name(1)}"
    expect(old in body[index], f"{function.name}: load base {old} not found")
    body[index] = body[index].replace(old, new, 1)


def mut_slot_load_offset(body: List[str], function: Function) -> None:
    indices = [
        index
        for index, line in enumerate(body)
        if "llvm.hivm.vldsx1.v64f32" in line and "declare" not in line
    ]
    match = re.search(r", i32 (\d+), i32 3, i32 0", body[indices[1]])
    expect(match is not None, f"{function.name}: cannot find load offset")
    offset = int(match.group(1))
    body[indices[1]] = body[indices[1]].replace(
        f", i32 {offset}, i32 3, i32 0", f", i32 {offset + 4}, i32 3, i32 0", 1
    )


def mut_broadcast_mask(body: List[str], function: Function) -> None:
    index = next(
        index
        for index, line in enumerate(body)
        if "llvm.hivm.vstsx1.v64f32" in line and "declare" not in line
    )
    mutated = re.sub(
        r"<256 x i1> %[-A-Za-z$._0-9]+\)\s*$", "<256 x i1> undef)", body[index]
    )
    expect(
        mutated != body[index],
        f"{function.name}: cannot find broadcast store predicate",
    )
    body[index] = mutated


def mut_expand_passthru_base(body: List[str], function: Function) -> None:
    index = next(
        index
        for index, line in enumerate(body)
        if "llvm.hivm.vldsx1.v64f32" in line and "declare" not in line
    )
    old = f"ptr addrspace(6) {function.arg_name(1)}"
    new = f"ptr addrspace(6) {function.arg_name(0)}"
    expect(old in body[index], f"{function.name}: passthru base {old} not found")
    body[index] = body[index].replace(old, new, 1)


def mut_expand_gather_base(body: List[str], function: Function) -> None:
    index = next(index for index, line in enumerate(body) if "getelementptr" in line)
    old = f"ptr addrspace(6) {function.arg_name(0)}"
    new = f"ptr addrspace(6) {function.arg_name(1)}"
    expect(old in body[index], f"{function.name}: gather base {old} not found")
    body[index] = body[index].replace(old, new, 1)


def mut_expand_gather_index(body: List[str], function: Function) -> None:
    carrier = function.calls("llvm.hivm.vdups.z.v64i32")[0]
    gather_index = next(
        index
        for index, line in enumerate(body)
        if "llvm.hivm.vgather2.bc.v64f32" in line and "declare" not in line
    )
    match = re.search(r"<64 x i32> %[-A-Za-z$._0-9]+", body[gather_index])
    expect(match is not None, f"{function.name}: cannot find gather index")
    body[gather_index] = body[gather_index].replace(
        match.group(0), f"<64 x i32> {carrier.result}", 1
    )


def mut_expand_select_arms(body: List[str], function: Function) -> None:
    index = next(
        index
        for index, line in enumerate(body)
        if "llvm.hivm.vsel.v64f32" in line and "declare" not in line
    )
    match = re.match(
        r"(.*@llvm\.hivm\.vsel\.v64f32\(<64 x float> )(%[-A-Za-z$._0-9]+)"
        r"(, <64 x float> )(%[-A-Za-z$._0-9]+)(, .*)$",
        body[index],
    )
    expect(match is not None, f"{function.name}: cannot parse vsel arms")
    body[index] = (
        match.group(1)
        + match.group(4)
        + match.group(3)
        + match.group(2)
        + match.group(5)
    )


def mut_expand_select_mask(body: List[str], function: Function) -> None:
    index = next(
        index
        for index, line in enumerate(body)
        if "llvm.hivm.vsel.v64f32" in line and "declare" not in line
    )
    masks = [
        instr
        for instr in function.calls("llvm.hivm.pset.b32")
        if call_imm(instr, 0) == 0
    ]
    expect(len(masks) == 1, f"{function.name}: expected one PAT_ALL mask")
    mutated = re.sub(
        r"<256 x i1> %[-A-Za-z$._0-9]+\)\s*$",
        f"<256 x i1> {masks[0].result})",
        body[index],
    )
    expect(mutated != body[index], f"{function.name}: cannot find select predicate")
    body[index] = mutated


MUTATIONS = (
    ("slot_store_data", "slot_kernel", mut_slot_store_data, "store 0 data"),
    ("slot_load_base", "slot_kernel", mut_slot_load_base, "slot load 0 base"),
    (
        "slot_load_offset",
        "slot_kernel",
        mut_slot_load_offset,
        "slot load 1 byte offset",
    ),
    (
        "broadcast_store_mask",
        "broadcast_kernel",
        mut_broadcast_mask,
        "broadcast store predicate",
    ),
    (
        "expand_passthru_base",
        "expand_kernel",
        mut_expand_passthru_base,
        "expand passthru base",
    ),
    ("expand_gather_base", "expand_kernel", mut_expand_gather_base, "gather base is"),
    (
        "expand_gather_index",
        "expand_kernel",
        mut_expand_gather_index,
        "gather index is",
    ),
    ("expand_select_arms", "expand_kernel", mut_expand_select_arms, "select first arm"),
    ("expand_select_mask", "expand_kernel", mut_expand_select_mask, "select predicate"),
)


def run_self_test(text: str) -> int:
    for label, stem, mutator, expected in MUTATIONS:
        mutated = mutate_function(text, stem, mutator)
        expect(mutated != text, f"mutation {label}: mutator did not change the IR")
        try:
            validate_text(mutated)
        except CheckError as error:
            expect(
                expected in str(error),
                f"mutation {label}: rejected for an unexpected reason: {error}",
            )
            print(f"mutation {label}: rejected: {error}")
        else:
            raise CheckError(f"mutation {label}: validator accepted corrupted IR")
    return len(MUTATIONS)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify memory-root data flow in emitted VPTO LLVM IR"
    )
    parser.add_argument("llvm", help="LLVM IR produced by --emit-vpto-llvm-ir")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="reject wrong data/address/mask/select mutations",
    )
    args = parser.parse_args()

    try:
        with open(args.llvm, "r", encoding="utf-8") as handle:
            text = handle.read()
        slot, broadcast, expand = validate_text(text)
        print(
            "slot_kernel: loads={loads} load_bytes={load_offsets} "
            "stores={stores} store_bytes={store_offsets} "
            "data=load[k]->store[k]".format(**slot)
        )
        print(
            "broadcast_kernel: load=({0},{1},E2B_B32) "
            "store=({2},{3},NORM_B32) mask=PAT_ALL "
            "data=load->store".format(
                broadcast["load"][0],
                broadcast["load"][1],
                broadcast["store"][0],
                broadcast["store"][1],
            )
        )
        print(
            "expand_kernel: active=clamp(arg2,0,64) "
            "plt_mask=prefix(popcount) passthru=({0},{1}) "
            "gather_base=({2},{3}) indices=vusqz(prefix,plt_mask) "
            "select=(gather,passthru,plt_mask) "
            "store=({4},{5},NORM_B32,mask=PAT_ALL)".format(
                *expand["passthru"], *expand["gather_base"], *expand["store"][:2]
            )
        )
        if args.self_test:
            rejected = run_self_test(text)
            print(f"mutations: rejected={rejected}/{rejected}")
        print("memory_roots_llvm: PASS")
    except (CheckError, OSError) as error:
        print(f"memory_roots_llvm: FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
