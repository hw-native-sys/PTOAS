# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Keep real logical mask producers through static expand assignment/lowering."""

import argparse
from pathlib import Path
import re
import subprocess

import check_vmipat_indexed_memory as indexed
from check_vmipat_ensure_layout import build_graph, g
from check_vmipat_ensure_layout_native import compare_native
from patterns import expand_load_static


def logical(rule, name, producer, *, tight=False):
    source = indexed.logical_port_type(rule.sources[0], rule.count)
    if tight and source.startswith("memref"):
        source = source.replace("8192x", f"{rule.count}x")
    vector = rule.results[0].type_name(rule.count)
    mask = rule.sources[2].type_name(rule.count)
    bits = indexed.STORAGE_BITS[rule.results[0].element]
    prefix = ["%off = arith.constant 0 : index"]
    if producer in ("create", "pto_create", "partial", "dynamic"):
        active = "%dynamic"
        if producer != "dynamic":
            active = "%active"
            op = "pto.constant" if producer == "pto_create" else "arith.constant"
            count = rule.count - 1 if producer == "partial" else rule.count
            prefix.append(f"%active = {op} {count} : index")
        prefix.append(f"%mask = pto.vmi.create_mask {active} : index -> {mask}")
    elif producer in ("constant", "false", "ensure", "ensure_false"):
        initial = mask
        if producer in ("ensure", "ensure_false"):
            granularity = 16 if bits == 8 else 8
            initial = (f"!pto.vmi.mask<{rule.count}xb{granularity}, "
                       "#pto.vmi.layout<deinterleaved = 2>>")
        value = "false" if producer in ("false", "ensure_false") else "true"
        target = "%original" if producer in ("ensure", "ensure_false") else "%mask"
        prefix.append(f'{target} = "pto.vmi.constant_mask"() '
                      f'{{value = dense<{value}> : vector<{rule.count}xi1>}} : () -> {initial}')
        if producer in ("ensure", "ensure_false"):
            intermediate = initial.replace("deinterleaved = 2", "contiguous")
            prefix.append(f'%relayout = "pto.vmi.ensure_mask_layout"(%original) '
                          f': ({initial}) -> {intermediate}')
            prefix.append(f'%mask = "pto.vmi.ensure_mask_granularity"(%relayout) '
                          f': ({intermediate}) -> {mask}')
    else:
        raise ValueError(producer)
    return (f"func.func @{name}(%src: {source}, %passthru: {vector}, %dynamic: index) -> {vector} {{\n"
            + "\n".join(prefix) + "\n"
            + f"%result = pto.vmi.expand_load %src[%off], %mask, %passthru : "
              f"{source}, {mask}, {vector} -> {vector}\nreturn %result : {vector}\n}}")


def expected(rule, name, schemas):
    graph = build_graph(rule, schemas)
    source = indexed.logical_port_type(rule.sources[0], rule.count)
    physical = indexed.physical_type(rule.results[0].element)
    arguments = [f"%src: {source}"]
    arguments += [f"%pass{i}: {physical}" for i in range(len(graph.outputs))]
    arguments.append("%dynamic: index")
    pointer = rule.sources[0].type
    body = ["%off = arith.constant 0 : index"]
    base = "%src"
    if source.startswith("memref"):
        base = "%base"
        body.append(f'%base = "pto.castptr"(%src) : ({source}) -> {pointer}')
    graph_body = "\n".join(graph.mlir_function(name).splitlines()[1:])
    graph_body = re.sub(r"%arg0\b", base, graph_body)
    graph_body = re.sub(r"%arg1\b", "%off", graph_body)
    results = ", ".join(value.type for value in graph.outputs)
    return (f"func.func @fragment_{name}({', '.join(arguments)}) -> ({results}) {{\n"
            + "\n".join(body) + "\n" + graph_body)


def run(tool, text, path, flags, *, reject=False):
    path.write_text(text, encoding="utf-8")
    result = subprocess.run([str(tool), str(path), *flags, "-verify-each"],
                            text=True, capture_output=True, timeout=180)
    path.with_suffix(".output.mlir").write_text(result.stdout, encoding="utf-8")
    path.with_suffix(".stderr").write_text(result.stderr, encoding="utf-8")
    if bool(result.returncode) != reject:
        raise ValueError(f"{path}: unexpected status {result.returncode}: {result.stderr}")
    return result.stdout


def module(functions):
    return "module {\n" + "\n".join(functions) + "\n}\n"


def check_negative_masks(tool, rules, directory, flags):
    """Partial and unknown masks must never select the all-active implementation."""
    checked = 0
    for producer in ("partial", "dynamic", "false", "ensure_false"):
        for start in range(0, len(rules), 32):
            batch = rules[start:start + 32]
            prefix = directory / f"negative-{producer}-{start}"
            roots = module(logical(rule, f"f{i}", producer) for i, rule in enumerate(batch))
            assigned = run(tool, roots, prefix.with_suffix(".roots.mlir"),
                           (*flags, "-vmi-layout-assignment", "-mlir-print-op-generic"))
            lowered = run(tool, assigned, prefix.with_suffix(".assigned.mlir"),
                          (*flags, "-vmi-to-vpto", "-mlir-print-op-generic"))
            indexed.check_lowering_residual(lowered, f"static expand negative {producer}")
            checked += len(batch)
    print(f"STATIC_EXPAND_NEGATIVE signatures={len(rules)} graphs={checked} PASS", flush=True)


def check_tight_envelopes(tool, rules, directory, flags):
    """A forced static choice cannot authorize a read beyond a tight memref."""
    checked = 0
    for rule in rules:
        source = indexed.logical_port_type(rule.sources[0], rule.count)
        bits = indexed.STORAGE_BITS[rule.results[0].element]
        if not source.startswith("memref") or rule.count * bits % 2048 == 0:
            continue
        text = logical(rule, "f0", "constant", tight=True)
        # Explicit selection exercises preflight and lowering even if solver
        # later learns to prefer the exact-read alternative for this case.
        text = text.replace("%mask, %passthru :", f'%mask, %passthru {{pto.vmipat.selected = "{rule.pattern}"}} :')
        prefix = directory / f"tight-{rule.pattern}"
        run(tool, module([text]), prefix.with_suffix(".verify.mlir"), ())
        run(tool, module([text]), prefix.with_suffix(".error.mlir"),
            (*flags, "-vmi-to-vpto=load-safety=error"), reject=True)
        diagnostic = prefix.with_suffix(".error.stderr").read_text(encoding="utf-8")
        if "generated physical read is not proven safe" not in diagnostic:
            raise ValueError("tight envelope failed for an unrelated reason")
        checked += 1
    if not checked:
        raise ValueError("no tight memref cases selected")
    print(f"STATIC_EXPAND_TIGHT rejected={checked} PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ods-json", type=Path)
    parser.add_argument("--negative-only", action="store_true")
    parser.add_argument("--tight-only", action="store_true")
    parser.add_argument("--emit-only", action="store_true", help="debug fixture verification; not root acceptance")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if sum((args.emit_only, args.negative_only, args.tight_only)) > 1:
        parser.error("choose only one of emit-only, negative-only and tight-only")
    tool = indexed.resolve_tool(args.tool)
    schemas = indexed.load_schemas(args.ods_json or Path(tool).parents[2] / "vmipat/PTOOps.json")
    registry = indexed.Registry(indexed.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    expand_load_static.register(registry.pattern, indexed.VReg, indexed.Mask, indexed.Scalar,
                                indexed.N, ops, indexed.physical_type)
    if len(registry.rules) != 336:
        raise ValueError("static expand domain must have 336 signatures")
    rules = registry.rules if args.limit is None else registry.rules[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    flags = ()
    if args.tight_only:
        check_tight_envelopes(tool, rules, args.output_dir, flags)
        return
    if args.negative_only:
        check_negative_masks(tool, rules, args.output_dir, flags)
        return
    checked = 0
    for producer in ("create", "pto_create", "constant", "ensure"):
        for start in range(0, len(rules), 32):
            batch = rules[start:start + 32]
            prefix = args.output_dir / f"{producer}-{start}"
            roots = module(logical(rule, f"f{i}", producer) for i, rule in enumerate(batch))
            reference = module(expected(rule, f"f{i}", schemas) for i, rule in enumerate(batch))
            # The native OneToN driver folds even physical integer adds.
            # Apply that same driver to the reference before exact DAG comparison.
            reference = run(tool, reference, prefix.with_suffix(".expected.mlir"),
                            ("-vmi-to-vpto", "-mlir-print-op-generic"))
            if args.emit_only:
                run(tool, roots, prefix.with_suffix(".roots.mlir"), ())
                continue
            assigned = run(tool, roots, prefix.with_suffix(".roots.mlir"),
                           (*flags, "-vmi-layout-assignment", "-mlir-print-op-generic"))
            lowered = run(tool, assigned, prefix.with_suffix(".assigned.mlir"),
                          (*flags, "-vmi-to-vpto", "-mlir-print-op-generic"))
            if "pto.vmi." in lowered or "unrealized_conversion_cast" in lowered:
                raise ValueError("static expand lowering left logical operations or casts")
            compare_native(indexed.parse_functions(reference), indexed.parse_functions(lowered), len(batch))
            checked += len(batch)
    if args.emit_only:
        print(f"STATIC_EXPAND_FIXTURES signatures={len(rules)} producers=4 root_native=NOT_RUN")
        return
    print(f"STATIC_EXPAND_NATIVE signatures={len(rules)} producers=4 graphs={checked} dag=PASS "
          "mode=default")


if __name__ == "__main__":
    main()
