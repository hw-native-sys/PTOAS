# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Complete finite-domain VMULL check: selection, lowering, and a real kernel.

The legacy VMULL path and the generated VMIPAT graphs produce the same
physical SSA, so a lowering-only comparison cannot prove which implementation
ran.  This checker therefore reads ``pto.vmipat.selected`` from the real
layout-assignment output before it accepts the lowering, and it repeats that
check inside the ``ptoas`` load/vmull/store pipeline that emits LLVM.

Covered here:

* all 18 registered signatures (i32/ui32 x 64/128/256 x contiguous/D2/D4);
* both accepted predicate modes (attribute absent and ``pmode = "zero"``);
* pre-assigned layouts and layout-free roots that the solver must assign;
* per-physical-part ``a``/``b``/``mask`` sharding and the ``lows + highs``
  return order;
* the default (unflagged) gate, which is the state the migration ships;
* six real ``vload`` -> ``vmull`` -> two ``vstore`` kernels (i32/ui32 x
  64/128/256) emitted to LLVM, including per-part input chunk provenance,
  low/high product chunk provenance, store order, and store byte addresses;
* negative LLVM mutations (same-kind low/high chunk swap or duplicate, and a
  wrong input load address) that the chunk/address checks must reject.

The checker does not treat verifier acceptance as executability.  It proves
selection, physical SSA equivalence, LLVM emission, and chunk-level load/store
provenance; it does not run the kernel on an NPU or simulator.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from contextvars import ContextVar
from pathlib import Path

# ruff: noqa: E402
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))
sys.path.insert(0, str(ROOT / "test/lit/vmi_new/Inputs"))

import vmipat_gen as g  # noqa: E402
from arity_contract import physical_parts_mask, physical_parts_vreg  # noqa: E402
from patterns import multiply_wide  # noqa: E402
from type_expansion import STORAGE_BITS  # noqa: E402
from vmipat_framework import Mask, N, ODSOps, Registry, VReg, load_schemas  # noqa: E402

from check_vmipat_indexed_memory import (  # noqa: E402
    LAYOUT_SUFFIX,
    canonical_block,
    check_lowering_residual,
    function_argument_types,
    make_graph,
    parse_functions,
    require_assigned_layouts,
    run,
)

ELEMENTS = ("i32", "ui32")
COUNTS = (64, 128, 256)
LAYOUT_SUFFIXES = {
    "contiguous": "c",
    "deinterleaved = 2": "d2",
    "deinterleaved = 4": "d4",
}
EXPECTED_DOMAIN = {
    (element, count, layout)
    for element in ELEMENTS
    for count in COUNTS
    for layout in LAYOUT_SUFFIXES
}
EXPECTED_RULES = 18
EXPECTED_PMODE_FORMS = 36
KERNEL_ARCH = "a5"
PART_BYTES = 256
SELECTION = re.compile(r'pto\.vmipat\.selected = "([^"]+)"')
FUNCTION_SPLIT = re.compile(r"(?m)^  func\.func @")


def parts(element, count, layout):
    """Physical part count shared by the data ports and the b32 predicate."""
    data = physical_parts_vreg(count, element, layout, STORAGE_BITS)
    mask = physical_parts_mask(count, "b32", layout)
    if len(data) != len(mask) or not data:
        raise ValueError(f"{element}/{count}/{layout}: data and mask arity differ")
    return len(data)


def module(functions):
    return "module {\n" + "\n".join(functions) + "\n}\n"


def logical_function(rule, name, *, assigned, pmode=None):
    types = [spec.type_name(rule.count) for spec in rule.sources]
    results = [spec.type_name(rule.count) for spec in rule.results]
    if not assigned:
        types = [LAYOUT_SUFFIX.sub("", typ) for typ in types]
        results = [LAYOUT_SUFFIX.sub("", typ) for typ in results]
    attributes = "" if pmode is None else f' {{pmode = "{pmode}"}}'
    arguments = ", ".join(f"%arg{index}: {typ}" for index, typ in enumerate(types))
    operands = ", ".join(f"%arg{index}" for index in range(len(types)))
    result_types = ", ".join(results)
    return (
        f"func.func @{name}({arguments}) -> ({result_types}) {{\n"
        f"  %low, %high = pto.vmi.vmull {operands}{attributes} : "
        f"{', '.join(types)} -> {result_types}\n"
        f"  return %low, %high : {result_types}\n"
        f"}}\n"
    )


def pretty_functions(text):
    functions = {}
    for chunk in FUNCTION_SPLIT.split(text)[1:]:
        name = chunk.split("(", 1)[0]
        functions[name] = chunk
    return functions


def vmull_root(block, name):
    roots = [line.strip() for line in block.splitlines() if "= pto.vmi.vmull " in line]
    if len(roots) != 1:
        raise ValueError(f"{name}: expected exactly one pto.vmi.vmull root")
    return roots[0]


def root_layout(root):
    layouts = re.findall(r"#pto\.vmi\.layout<([^>]*)>", root)
    if len(layouts) != 5 or len(set(layouts)) != 1:
        raise ValueError(f"VMULL ports do not share one layout: {layouts}")
    return layouts[0]


def root_element_count(root):
    pairs = re.findall(r"!pto\.vmi\.vreg<(\d+)x(i32|ui32),", root)
    if len(pairs) != 4 or len(set(pairs)) != 1:
        raise ValueError(f"VMULL data ports disagree: {pairs}")
    return int(pairs[0][0]), pairs[0][1]


def require_selection(block, name):
    selected = SELECTION.findall(vmull_root(block, name))
    if len(selected) != 1:
        raise ValueError(
            f"{name}: layout assignment recorded no unique generated VMULL "
            f"implementation: {selected}"
        )
    return selected[0]


def check_assigned_selection(assigned, expected):
    require_assigned_layouts(assigned, "vmull assigned")
    functions = pretty_functions(assigned)
    if set(functions) != set(expected):
        raise ValueError("assigned selection lost or added VMULL roots")
    selected = {}
    for name, rule in expected.items():
        root = vmull_root(functions[name], name)
        if root_layout(root) != rule.sources[0].layout:
            raise ValueError(f"{name}: assignment did not keep the declared layout")
        count, element = root_element_count(root)
        if (count, element) != (rule.count, rule.sources[0].element):
            raise ValueError(f"{name}: selected signature disagrees with the root")
        selected[name] = rule
    return functions, selected


def check_unassigned_selection(assigned, by_logical, by_id):
    require_assigned_layouts(assigned, "vmull unassigned")
    functions = pretty_functions(assigned)
    if set(functions) != set(by_logical):
        raise ValueError("unassigned selection lost or added VMULL roots")
    selected = {}
    for name, key in by_logical.items():
        rule = by_id.get(implementation)
        if rule is None:
            raise ValueError(
                f"{name}: selected unknown implementation {implementation}"
            )
        if (rule.sources[0].element, rule.count) != key:
            raise ValueError(f"{name}: selected {implementation} for the wrong root")
        root = vmull_root(functions[name], name)
        layout = root_layout(root)
        if layout != rule.sources[0].layout:
            raise ValueError(
                f"{name}: selected layout disagrees with the assigned root"
            )
        count, element = root_element_count(root)
        if (count, element) != (rule.count, rule.sources[0].element):
            raise ValueError(f"{name}: selected signature disagrees with the root")
        selected[name] = rule
    return selected


def return_operands(block):
    returns = [line.strip() for line in block if line.startswith('"func.return"')]
    if len(returns) != 1:
        raise ValueError("expected exactly one generic function return")
    match = re.search(r'"func\.return"\((.*?)\) :', returns[0])
    if not match:
        raise ValueError(f"unparsable generic return: {returns[0]}")
    return [item.strip() for item in match.group(1).split(",") if item.strip()]


def physical_vmulls(block):
    nodes = []
    for line in block:
        match = re.match(r'(%[A-Za-z0-9_.]+):2 = "pto\.vmull"\((.*?)\) :', line)
        if not match:
            continue
        operands = [item.strip() for item in match.group(2).split(",")]
        nodes.append((match.group(1), operands))
    return nodes


def check_sharding(block, expected_parts, name):
    arguments = re.findall(r"(%arg[0-9]+):", block[0])
    if len(arguments) != 3 * expected_parts:
        raise ValueError(f"{name}: physical argument arity is not a/b/mask parts")
    nodes = physical_vmulls(block)
    if len(nodes) != expected_parts:
        raise ValueError(
            f"{name}: emitted {len(nodes)} vmull nodes, expected {expected_parts}"
        )
    for index, (_, operands) in enumerate(nodes):
        wanted = [
            arguments[index],
            arguments[expected_parts + index],
            arguments[2 * expected_parts + index],
        ]
        if operands != wanted:
            raise ValueError(
                f"{name}: part {index} operands {operands} do not zip a/b/mask {wanted}"
            )
    wanted_return = [base + "#0" for base, _ in nodes] + [
        base + "#1" for base, _ in nodes
    ]
    if return_operands(block) != wanted_return:
        raise ValueError(
            f"{name}: return order is not all low parts followed by all high parts"
        )


def return_signature(block):
    returns = [line for line in block if line.startswith('"func.return"')]
    if len(returns) != 1 or ") : " not in returns[0]:
        raise ValueError("expected one typed function return")
    return returns[0].split(") : ", 1)[1]


def compare_fragments(expected, actual, names):
    for name in names:
        fragment = expected.get(f"fragment_{name}")
        lowered = actual.get(name)
        if fragment is None or lowered is None:
            raise ValueError(f"{name}: missing reference or lowered function")
        if function_argument_types(fragment) != function_argument_types(lowered):
            raise ValueError(f"{name}: physical input types differ")
        if return_signature(fragment) != return_signature(lowered):
            raise ValueError(f"{name}: physical return types differ")
        if canonical_block(fragment) != canonical_block(lowered):
            raise ValueError(f"{name}: physical DAG or return aliases differ")


def verify_fragments(tool, rules, names, schemas, active):
    fragments = []
    for name in names:
        graph = make_graph(rules[name], schemas, active)
        fragments.append(graph.mlir_function(name))
    verified = run(tool, module(fragments), ("-verify-each", "-mlir-print-op-generic"))
    return parse_functions(verified)


def assigned_roots(tool, rules, schemas, active):
    expected = {}
    functions = []
    for index, rule in enumerate(rules):
        for pmode in (None, "zero"):
            name = f"assigned_{index}_{pmode or 'absent'}"
            functions.append(logical_function(rule, name, assigned=True, pmode=pmode))
            expected[name] = rule
    assigned = run(
        tool, module(functions), ("-vmi-layout-assignment", "-verify-each")
    )
    pretty, selected = check_assigned_selection(assigned, expected)
    lowered = run(
        tool,
        assigned,
        ("-vmi-to-vpto", "-verify-each", "-mlir-print-op-generic"),
    )
    check_lowering_residual(lowered, "vmull assigned")
    blocks = parse_functions(lowered)
    expected_blocks = verify_fragments(tool, selected, expected, schemas, active)
    compare_fragments(expected_blocks, blocks, expected)
    for name, rule in selected.items():
        check_sharding(
            blocks[name],
            parts(rule.sources[0].element, rule.count, rule.sources[0].layout),
            name,
        )
    return len(expected), len(pretty)


def unassigned_roots(rules):
    by_logical = {}
    signatures = []
    for element in ELEMENTS:
        for count in COUNTS:
            representative = next(
                rule
                for rule in rules
                if rule.sources[0].element == element and rule.count == count
            )
            for pmode in (None, "zero"):
                name = f"unassigned_{element}_{count}_{pmode or 'absent'}"
                signatures.append(
                    logical_function(representative, name, assigned=False, pmode=pmode)
                )
                by_logical[name] = (element, count)
    return module(signatures), by_logical


def default_gate(tool, rules, by_logical, schemas, active):
    source, _ = unassigned_roots(rules)
    by_id = {rule.pattern: rule for rule in rules}
    assigned = run(tool, source, ("-vmi-layout-assignment", "-verify-each"))
    selected = check_unassigned_selection(assigned, by_logical, by_id)
    lowered = run(
        tool,
        assigned,
        ("-vmi-to-vpto", "-verify-each", "-mlir-print-op-generic"),
    )
    check_lowering_residual(lowered, "vmull default")
    blocks = parse_functions(lowered)
    expected_blocks = verify_fragments(tool, selected, selected, schemas, active)
    compare_fragments(expected_blocks, blocks, selected)
    return len(selected)


def kernel_module():
    functions = []
    for element in ELEMENTS:
        for count in COUNTS:
            name = kernel_name(element, count)
            vector = f"!pto.vmi.vreg<{count}x{element}>"
            mask = f"!pto.vmi.mask<{count}xpred>"
            pointer = f"!pto.ptr<{element}, ub>"
            functions.append(
                f"  func.func @{name}(%srcA: {pointer}, %srcB: {pointer}, "
                f"%dstLow: {pointer}, %dstHigh: {pointer}, %off: index) "
                f"attributes {{pto.kernel}} {{\n"
                f"    %a = pto.vmi.vload %srcA[%off] : {pointer} -> {vector}\n"
                f"    %b = pto.vmi.vload %srcB[%off] : {pointer} -> {vector}\n"
                f'    %mask = "pto.vmi.constant_mask"() '
                f"{{value = dense<true> : tensor<{count}xi1>}} : () -> {mask}\n"
                f"    %low, %high = pto.vmi.vmull %a, %b, %mask : "
                f"{vector}, {vector}, {mask} -> {vector}, {vector}\n"
                f"    pto.vmi.vstore %low, %dstLow[%off] : {vector}, {pointer}\n"
                f"    pto.vmi.vstore %high, %dstHigh[%off] : {vector}, {pointer}\n"
                f"    return\n"
                f"  }}\n"
            )
    return (
        "module attributes {pto.target_arch = "
        f'"{KERNEL_ARCH}", pto.kernel_kind = #pto.kernel_kind<vector>}} {{\n'
        + "\n".join(functions)
        + "\n}\n"
    )


def kernel_name(element, count):
    return f"vmull_{element}_{count}_load_store"


def run_compiler(compiler, directory):
    source = directory / "vmull-kernels.pto"
    source.write_text(kernel_module(), encoding="utf-8")
    output = directory / "vmull-kernels.ll"
    dump = directory / "vmull-kernels.assignment.mlir"
    result = subprocess.run(
        [
            str(compiler),
            f"--pto-arch={KERNEL_ARCH}",
            "--pto-backend=vpto",
            "--emit-vpto-llvm-ir",
            "--mlir-print-ir-after=vmi-layout-assignment",
            str(source),
            "-o",
            str(output),
        ],
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    dump.write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise ValueError(
            "ptoas load/vmull/store kernel failed:\n" + result.stderr[:8000]
        )
    return output, dump


def kernel_selection(dump, name):
    functions = pretty_functions(dump)
    if name not in functions:
        raise ValueError(f"{name}: assignment dump omitted the kernel")
    root = vmull_root(functions[name], name)
    implementations = SELECTION.findall(root)
    if len(implementations) > 1:
        raise ValueError(f"{name}: assignment recorded multiple implementations")
    implementation = implementations[0] if implementations else None
    element, count = kernel_key(name)
    layout = root_layout(root)
    suffix = LAYOUT_SUFFIXES.get(layout)
    if suffix is None:
        raise ValueError(f"{name}: unsupported kernel layout {layout}")
    expected = f"vmull_{element}_{suffix}_{count}"
    metadata = {
        "parts": parts(element, count, layout),
        "layout": layout,
        "element": element,
        "count": count,
    }
    return implementation, metadata, expected


def kernel_key(name):
    match = re.fullmatch(r"vmull_(i32|ui32)_(64|128|256)_load_store", name)
    if not match:
        raise ValueError(f"unknown kernel name {name}")
    return match.group(1), int(match.group(2))


def llvm_functions(text):
    functions = {}
    for chunk in re.split(r"(?m)^define void @", text)[1:]:
        name = chunk.split("(", 1)[0]
        if name.endswith("_mix_aiv"):
            functions[name[: -len("_mix_aiv")]] = chunk
    return functions


def definitions(block):
    return {
        match.group(1): match.group(2)
        for match in re.finditer(r"(?m)^\s*(%[A-Za-z0-9_.]+) = (.+)$", block)
    }


EXTRACT = re.compile(r"extractvalue \{[^{}]*\} (%[A-Za-z0-9_.]+), (\d+)$")
LOAD = re.compile(
    r"(%[A-Za-z0-9_.]+) = call \{ <64 x i32>, <32 x i8>, ptr addrspace\(6\) \} "
    r"@llvm\.hivm\.vldus\.post\.v64i32\(ptr addrspace\(6\) "
    r"(%[A-Za-z0-9_.]+),"
)
STORE = re.compile(
    r"(%[A-Za-z0-9_.]+) = call \{ <32 x i8>, ptr addrspace\(6\) \} "
    r"@llvm\.hivm\.vstus\.post\.v64i32\(<64 x i32> (%[A-Za-z0-9_.]+), "
    r"ptr addrspace\(6\) (%[A-Za-z0-9_.]+), i32"
)
VMULL = re.compile(
    r"(%[A-Za-z0-9_.]+) = call \{ <64 x i32>, <64 x i32> \} "
    r"@llvm\.hivm\.vmull\.([a-z0-9]+)\(<64 x i32> (%[A-Za-z0-9_.]+), "
    r"<64 x i32> (%[A-Za-z0-9_.]+), <256 x i1> (%[A-Za-z0-9_.]+)\)"
)


def extracts(defs):
    """Map every multi-result call value to its ``extractvalue`` uses."""
    result = {}
    for value, line in defs.items():
        match = EXTRACT.match(line.strip())
        if match:
            result.setdefault(match.group(1), {})[int(match.group(2))] = value
    return result


def pointer_provenance(value, defs, name, seen=None):
    """Return the kernel pointer argument and byte offset a pointer derives from."""
    seen = set() if seen is None else seen
    if value in seen:
        raise ValueError(f"{name}: pointer cycle at {value}")
    seen = seen | {value}
    line = defs.get(value)
    if line is None:
        raise ValueError(f"{name}: pointer {value} has no definition")
    base = re.search(
        r"getelementptr (?:i32|ui32), ptr addrspace\(6\) "
        r"(%[A-Za-z0-9_.]+), i64 %[A-Za-z0-9_.]+$",
        line.strip(),
    )
    if base:
        return base.group(1), 0
    forwarded = re.match(
        r"extractvalue \{[^{}]*ptr addrspace\(6\) \} "
        r"(%[A-Za-z0-9_.]+), (\d+)$",
        line.strip(),
    )
    if forwarded is None:
        raise ValueError(f"{name}: cannot trace pointer {value} to a kernel argument")
    producer = forwarded.group(1)
    index = int(forwarded.group(2))
    call = defs.get(producer)
    if call is None:
        raise ValueError(f"{name}: forwarded pointer {producer} is undefined")
    call_match = re.search(
        r"@llvm\.hivm\.(vldus|vstus)\.post[^\(]*\(.*?"
        r"ptr addrspace\(6\) (%[A-Za-z0-9_.]+),",
        call,
    )
    if call_match is None:
        raise ValueError(f"{name}: cannot trace pointer call {call}")
    kind = call_match.group(1)
    wanted = 2 if kind == "vldus" else 1
    if index != wanted:
        raise ValueError(f"{name}: {kind} pointer is not result {wanted}")
    increment = re.search(r", i32 (\d+)[,)]", call)
    if increment is None:
        raise ValueError(f"{name}: {kind} call has no post-increment: {call}")
    base, offset = pointer_provenance(call_match.group(2), defs, name, seen)
    return base, offset + int(increment.group(1))


def value_provenance(value, defs, load_source, load_chunk, vmull_part, name, seen=None):
    """Trace a physical value to its load chunk and layout transformation."""
    seen = set() if seen is None else seen
    if value in seen:
        raise ValueError(f"{name}: value cycle at {value}")
    seen = seen | {value}
    line = defs.get(value)
    if line is None:
        raise ValueError(f"{name}: value {value} has no definition")
    match = EXTRACT.match(line.strip())
    if match is None:
        raise ValueError(f"{name}: value {value} is not a result extraction")
    producer = match.group(1)
    index = int(match.group(2))
    call = defs.get(producer)
    if call is None:
        raise ValueError(f"{name}: producer {producer} has no definition")
    if "@llvm.hivm.vldus." in call:
        if index != 0:
            raise ValueError(f"{name}: load data is not result 0")
        return ("load", load_source[producer], load_chunk[producer])
    operands = re.findall(r"<64 x i32> (%[A-Za-z0-9_.]+)", call)
    if "@llvm.hivm.vdintlv." in call:
        if len(operands) != 2:
            raise ValueError(f"{name}: malformed deinterleave producer: {call}")
        return (
            "deintlv",
            value_provenance(
                operands[0],
                defs,
                load_source,
                load_chunk,
                vmull_part,
                name,
                seen,
            ),
            value_provenance(
                operands[1],
                defs,
                load_source,
                load_chunk,
                vmull_part,
                name,
                seen,
            ),
            index,
        )
    if "@llvm.hivm.vintlv." in call:
        if len(operands) != 2:
            raise ValueError(f"{name}: malformed interleave producer: {call}")
        return (
            "intlv",
            value_provenance(
                operands[0],
                defs,
                load_source,
                load_chunk,
                vmull_part,
                name,
                seen,
            ),
            value_provenance(
                operands[1],
                defs,
                load_source,
                load_chunk,
                vmull_part,
                name,
                seen,
            ),
            index,
        )
    if "@llvm.hivm.vmull." in call:
        part = vmull_part.get(producer)
        if part is None or index not in (0, 1):
            raise ValueError(f"{name}: unlabelled vmull product {producer}#{index}")
        return ("vmull", part, index)
    raise ValueError(f"{name}: unsupported value producer: {call}")


def expected_input(source, part, layout):
    """Provenance a vmull input must have for one physical part."""
    if layout == "contiguous":
        return ("load", source, part)
    if layout == "deinterleaved = 2":
        group, half = divmod(part, 2)
        return (
            "deintlv",
            ("load", source, 2 * group),
            ("load", source, 2 * group + 1),
            half,
        )
    raise ValueError(f"kernel provenance does not model layout {layout!r}")


def expected_product(kind, chunk, layout):
    """Provenance a low/high store must have for one physical chunk."""
    if layout == "contiguous":
        return ("vmull", chunk, kind)
    if layout == "deinterleaved = 2":
        group, half = divmod(chunk, 2)
        return (
            "intlv",
            ("vmull", 2 * group, kind),
            ("vmull", 2 * group + 1, kind),
            half,
        )
    raise ValueError(f"kernel provenance does not model layout {layout!r}")


def kernel_pointers(block, name):
    signature = block.splitlines()[0]
    args = signature.split("(", 1)[1].rsplit(") #", 1)[0]
    pointers = re.findall(r"ptr addrspace\(6\) (%[A-Za-z0-9_.]+)", args)
    if len(pointers) != 4:
        raise ValueError(f"{name}: unexpected kernel argument list")
    return pointers


def llvm_loads(block):
    loads = []
    for index, line in enumerate(block.splitlines()):
        match = LOAD.search(line)
        if match:
            loads.append(
                {
                    "line": index,
                    "value": match.group(1),
                    "pointer": match.group(2),
                }
            )
    return loads


def llvm_stores(block):
    stores = []
    for index, line in enumerate(block.splitlines()):
        match = STORE.search(line)
        if match:
            stores.append(
                {
                    "line": index,
                    "value": match.group(1),
                    "data": match.group(2),
                    "pointer": match.group(3),
                }
            )
    return stores


def llvm_vmulls(block):
    nodes = []
    for line in block.splitlines():
        match = VMULL.search(line)
        if match:
            nodes.append(
                {
                    "value": match.group(1),
                    "callee": match.group(2),
                    "a": match.group(3),
                    "b": match.group(4),
                    "mask": match.group(5),
                }
            )
    return nodes


def check_kernel(name, block, metadata):
    """Check chunk-level provenance for one real load/vmull/store kernel."""
    element, count = kernel_key(name)
    if (element, count) != (metadata["element"], metadata["count"]):
        raise ValueError(f"{name}: kernel metadata disagrees with its name")
    expected_parts = metadata["parts"]
    layout = metadata["layout"]
    if "!pto." in block:
        raise ValueError(f"{name}: LLVM retained a PTO type")
    src_a, src_b, dst_low, dst_high = kernel_pointers(block, name)
    defs = definitions(block)
    extracted = extracts(defs)
    loads = llvm_loads(block)
    if len(loads) != 2 * expected_parts:
        raise ValueError(f"{name}: load count is not twice the vmull part count")
    for load in loads:
        data = extracted.get(load["value"], {}).get(0)
        if data is None:
            raise ValueError(f"{name}: load {load['value']} has no data result")
        load["data"] = data
        load["base"], load["offset"] = pointer_provenance(load["pointer"], defs, name)
    load_source = {}
    load_chunk = {}
    for source, base in ((0, src_a), (1, src_b)):
        records = [load for load in loads if load["base"] == base]
        records.sort(key=lambda load: load["offset"])
        offsets = [load["offset"] for load in records]
        wanted = [index * PART_BYTES for index in range(expected_parts)]
        if offsets != wanted:
            raise ValueError(
                f"{name}: source {'ab'[source]} load addresses {offsets}, "
                f"expected {wanted}"
            )
        for index, load in enumerate(records):
            load_source[load["value"]] = source
            load_chunk[load["value"]] = index
    if len(load_source) != len(loads):
        raise ValueError(f"{name}: load routed outside the srcA/srcB arguments")

    vmulls = llvm_vmulls(block)
    if len(vmulls) != expected_parts:
        raise ValueError(f"{name}: vmull count is not the physical part count")
    callee = "v64s32" if element == "i32" else "v64u32"
    vmull_part = {}
    for node in vmulls:
        if node["callee"] != callee:
            raise ValueError(
                f"{name}: vmull callee {node['callee']}, expected {callee}"
            )
        provenance_a = value_provenance(
            node["a"], defs, load_source, load_chunk, {}, name
        )
        provenance_b = value_provenance(
            node["b"], defs, load_source, load_chunk, {}, name
        )
        matches = [
            part
            for part in range(expected_parts)
            if provenance_a == expected_input(0, part, layout)
            and provenance_b == expected_input(1, part, layout)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{name}: vmull {node['value']} consumes {provenance_a} / "
                f"{provenance_b}, which is not one physical a/b part"
            )
        part = matches[0]
        if part in vmull_part.values():
            raise ValueError(f"{name}: physical part {part} has two vmull nodes")
        vmull_part[node["value"]] = part
    if sorted(vmull_part.values()) != list(range(expected_parts)):
        raise ValueError(f"{name}: vmull nodes do not cover every physical part")

    stores = llvm_stores(block)
    if len(stores) != 2 * expected_parts:
        raise ValueError(f"{name}: store count is not twice the vmull part count")
    for index, store in enumerate(stores):
        kind = 0 if index < expected_parts else 1
        chunk = index % expected_parts
        label = "low" if kind == 0 else "high"
        provenance = value_provenance(
            store["data"],
            defs,
            load_source,
            load_chunk,
            vmull_part,
            name,
        )
        wanted = expected_product(kind, chunk, layout)
        if provenance != wanted:
            raise ValueError(
                f"{name}: store chunk {chunk} {label} provenance {provenance} "
                f"!= {wanted}"
            )
        base, offset = pointer_provenance(store["pointer"], defs, name)
        wanted_base = dst_low if kind == 0 else dst_high
        wanted_offset = chunk * PART_BYTES
        if (base, offset) != (wanted_base, wanted_offset):
            raise ValueError(
                f"{name}: store chunk {chunk} {label} address {(base, offset)} "
                f"!= {(wanted_base, wanted_offset)}"
            )


def check_llvm(llvm, kernels):
    if "!pto." in llvm:
        raise ValueError("LLVM retained a PTO type")
    functions = llvm_functions(llvm)
    expected_names = {
        kernel_name(element, count) for element in ELEMENTS for count in COUNTS
    }
    if set(functions) != expected_names:
        raise ValueError(
            f"LLVM kernels missing={expected_names - set(functions)} "
            f"extra={set(functions) - expected_names}"
        )
    for name, block in functions.items():
        if name not in kernels:
            raise ValueError(f"{name}: no assignment metadata for the LLVM kernel")
        check_kernel(name, block, kernels[name])
    return len(functions)


def replace_store_data(block, store, new_data):
    lines = block.splitlines()
    old = f"<64 x i32> {store['data']}, ptr"
    line = lines[store["line"]]
    if old not in line:
        raise ValueError(f"store line lost its data operand: {line}")
    lines[store["line"]] = line.replace(old, f"<64 x i32> {new_data}, ptr", 1)
    return "\n".join(lines) + "\n"


def replace_load_pointer(block, load, new_pointer):
    lines = block.splitlines()
    old = f"@llvm.hivm.vldus.post.v64i32(ptr addrspace(6) {load['pointer']},"
    line = lines[load["line"]]
    if old not in line:
        raise ValueError(f"load line lost its pointer operand: {line}")
    lines[load["line"]] = line.replace(
        old,
        f"@llvm.hivm.vldus.post.v64i32(ptr addrspace(6) {new_pointer},",
        1,
    )
    return "\n".join(lines) + "\n"


def check_mutations(functions, kernels, directory):
    """Prove the chunk/address checks reject same-kind swaps and wrong inputs."""
    name = "vmull_i32_128_load_store"
    if name not in functions:
        raise ValueError(f"{name}: mutation reference kernel is absent")
    block = functions[name]
    metadata = kernels[name]
    if metadata["parts"] < 2:
        raise ValueError(f"{name}: mutation reference kernel has too few chunks")
    stores = llvm_stores(block)
    if len(stores) != 2 * metadata["parts"]:
        raise ValueError(f"{name}: mutation reference kernel has wrong store count")
    mutations = []
    swapped = replace_store_data(
        replace_store_data(block, stores[0], stores[1]["data"]),
        stores[1],
        stores[0]["data"],
    )
    mutations.append(("low-chunk-swap", swapped, "store chunk"))
    duplicated = replace_store_data(block, stores[1], stores[0]["data"])
    mutations.append(("low-chunk-duplicate", duplicated, "store chunk"))
    high_swapped = replace_store_data(
        replace_store_data(block, stores[2], stores[3]["data"]),
        stores[3],
        stores[2]["data"],
    )
    mutations.append(("high-chunk-swap", high_swapped, "store chunk"))
    high_duplicated = replace_store_data(block, stores[3], stores[2]["data"])
    mutations.append(("high-chunk-duplicate", high_duplicated, "store chunk"))

    defs = definitions(block)
    loads = llvm_loads(block)
    for load in loads:
        load["base"], load["offset"] = pointer_provenance(load["pointer"], defs, name)
    src_a = kernel_pointers(block, name)[0]
    source_a = [load for load in loads if load["base"] == src_a]
    source_a.sort(key=lambda load: load["offset"])
    if len(source_a) < 2:
        raise ValueError(f"{name}: mutation reference kernel has one source chunk")
    wrong = replace_load_pointer(block, source_a[1], source_a[0]["pointer"])
    mutations.append(("input-address", wrong, "load addresses"))

    mutation_dir = directory / "mutations"
    mutation_dir.mkdir(parents=True, exist_ok=True)
    for label, mutated, token in mutations:
        if mutated == block:
            raise ValueError(f"{label}: mutation did not change the LLVM")
        (mutation_dir / f"{label}.ll").write_text(mutated, encoding="utf-8")
        try:
            check_kernel(name, mutated, metadata)
        except ValueError as error:
            if token not in str(error):
                raise ValueError(
                    f"{label}: rejected for an unexpected reason: {error}"
                ) from error
            continue
        raise ValueError(f"{label}: mutation was not detected")
    return len(mutations)


def assemble(llvm_as, llvm_path, directory):
    output = directory / "vmull-kernels.bc"
    result = subprocess.run(
        [str(llvm_as), str(llvm_path), "-o", str(output)],
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"llvm-as rejected the emitted IR:\n{result.stderr[:4000]}")
    return output.stat().st_size


def resolve(value):
    if value is None:
        return None
    candidate = Path(shutil.which(value) or value)
    if not candidate.is_file():
        raise ValueError(f"required tool is not available: {value}")
    return candidate.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", help="pto-test-opt with the VMI passes")
    parser.add_argument("--compiler", help="ptoas used for the LLVM kernel path")
    parser.add_argument("--llvm-as", help="optional LLVM assembler acceptance check")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tool = resolve(args.tool)
    compiler = resolve(args.compiler)
    llvm_as = resolve(args.llvm_as)

    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    active = ContextVar("vmull_graph")
    registry = Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = ODSOps(active.get, schemas)
    multiply_wide.register(registry.pattern, VReg, Mask, N, ops)
    rules = registry.rules

    domain = {
        (rule.sources[0].element, rule.count, rule.sources[0].layout) for rule in rules
    }
    identifiers = {rule.pattern for rule in rules}
    if domain != EXPECTED_DOMAIN or len(rules) != EXPECTED_RULES:
        raise ValueError(
            f"VMULL domain changed: rules={len(rules)} "
            f"missing={EXPECTED_DOMAIN - domain} extra={domain - EXPECTED_DOMAIN}"
        )
    if len(identifiers) != EXPECTED_RULES:
        raise ValueError("VMULL pattern identifiers are not unique")
    for rule in rules:
        if len(rule.sources) != 3 or len(rule.results) != 2:
            raise ValueError(f"{rule.pattern}: VMULL port arity changed")
        if rule.sources[2].granularity != "b32":
            raise ValueError(f"{rule.pattern}: VMULL predicate is not b32")

    counts = {
        (element, count, layout): parts(element, count, layout)
        for element, count, layout in EXPECTED_DOMAIN
    }
    expected_parts = {
        rule.pattern: counts[
            (rule.sources[0].element, rule.count, rule.sources[0].layout)
        ]
        for rule in rules
    }
    graphs = {rule.pattern: make_graph(rule, schemas, active) for rule in rules}
    for rule in rules:
        cost = graphs[rule.pattern].cost()
        if (
            cost["instructionTotal"] != expected_parts[rule.pattern]
            or cost["semantic"] != expected_parts[rule.pattern]
        ):
            raise ValueError(
                f"{rule.pattern}: VMULL semantic cost is not the part count"
            )
    fragments = [graphs[rule.pattern].mlir_function(rule.pattern) for rule in rules]
    verified = run(tool, module(fragments), ("-verify-each", "-mlir-print-op-generic"))
    physical = parse_functions(verified)
    if len(physical) != EXPECTED_RULES:
        raise ValueError("physical VMULL fragments were not all preserved")
    print(
        "VMULL physical: PASS "
        f"rules={EXPECTED_RULES} pmode_forms={EXPECTED_PMODE_FORMS} "
        f"parts={sorted(set(expected_parts.values()))}",
        flush=True,
    )

    failures = []
    by_logical = {}
    for rule in rules:
        by_logical.setdefault((rule.sources[0].element, rule.count), []).append(
            rule.pattern
        )

    try:
        assigned_count, _ = assigned_roots(
            tool,
            rules,
            schemas,
            active,
        )
        print(
            f"VMULL assigned: PASS roots={assigned_count} "
            "selected_id+sharding+low/high",
            flush=True,
        )
    except Exception as error:  # noqa: BLE001 - report every gate, then exit non-zero
        failures.append(("assigned", str(error)))
        print(f"VMULL assigned: FAIL {error}", flush=True)

    try:
        _, signature_map = unassigned_roots(rules)
        count = default_gate(tool, rules, signature_map, schemas, active)
        print(
            f"VMULL default gate: PASS layout_free={count} selected_id+DAG",
            flush=True,
        )
    except Exception as error:  # noqa: BLE001
        failures.append(("default-gate", str(error)))
        print(f"VMULL default gate: FAIL {error}", flush=True)

    llvm_parts = {}
    llvm_missing = []
    if compiler is not None:
        try:
            llvm_path, dump = run_compiler(compiler, args.output_dir)
            dump_text = dump.read_text(encoding="utf-8")
            for element in ELEMENTS:
                for count in COUNTS:
                    name = kernel_name(element, count)
                    implementation, metadata, expected = kernel_selection(
                        dump_text, name
                    )
                    llvm_parts[name] = metadata
                    if implementation is None:
                        llvm_missing.append(f"{name} (expected {expected})")
            if llvm_missing:
                raise ValueError(
                    "default assignment recorded no generated implementation: "
                    + ", ".join(llvm_missing)
                )
            print(
                f"VMULL llvm selection: PASS kernels={len(llvm_parts)} selected_id",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001
            failures.append(("llvm-selection", str(error)))
            print(f"VMULL llvm selection: FAIL {error}", flush=True)
    else:
        print("VMULL llvm selection: SKIP no --compiler", flush=True)

    llvm_kernel_ok = False
    if compiler is not None and llvm_parts:
        try:
            llvm_path = args.output_dir / "vmull-kernels.ll"
            kernels = check_llvm(llvm_path.read_text(encoding="utf-8"), llvm_parts)
            assembled = (
                assemble(llvm_as, llvm_path, args.output_dir)
                if llvm_as is not None
                else None
            )
            suffix = f" assembled_bytes={assembled}" if assembled is not None else ""
            print(
                f"VMULL llvm kernel: PASS kernels={kernels} "
                f"input-chunk+low/high-provenance+store-chunk-address{suffix}",
                flush=True,
            )
            llvm_kernel_ok = True
        except Exception as error:  # noqa: BLE001
            failures.append(("llvm-kernel", str(error)))
            print(f"VMULL llvm kernel: FAIL {error}", flush=True)

    if llvm_kernel_ok:
        try:
            llvm_path = args.output_dir / "vmull-kernels.ll"
            mutations = check_mutations(
                llvm_functions(llvm_path.read_text(encoding="utf-8")),
                llvm_parts,
                args.output_dir,
            )
            print(
                f"VMULL llvm mutations: PASS rejected={mutations} "
                "low/high-chunk-swap+low/high-chunk-duplicate+input-address",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001
            failures.append(("llvm-mutations", str(error)))
            print(f"VMULL llvm mutations: FAIL {error}", flush=True)
    else:
        print("VMULL llvm mutations: SKIP llvm kernel gate did not pass", flush=True)

    summary = {
        "rules": len(rules),
        "pmode_forms": EXPECTED_PMODE_FORMS,
        "parts": sorted(set(expected_parts.values())),
        "physical": "PASS",
        "assigned": "FAIL"
        if any(name == "assigned" for name, _ in failures)
        else "PASS",
        "default_gate": "FAIL"
        if any(name == "default-gate" for name, _ in failures)
        else "PASS",
        "llvm_selection": "FAIL"
        if any(name == "llvm-selection" for name, _ in failures)
        else ("PASS" if compiler is not None else "SKIP"),
        "llvm_kernel": "FAIL"
        if any(name == "llvm-kernel" for name, _ in failures)
        else ("PASS" if llvm_kernel_ok else "SKIP"),
        "llvm_mutations": "FAIL"
        if any(name == "llvm-mutations" for name, _ in failures)
        else ("PASS" if llvm_kernel_ok else "SKIP"),
        "failures": [{"phase": name, "reason": reason} for name, reason in failures],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("VMULL_FULL " + json.dumps(summary, sort_keys=True), flush=True)
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
