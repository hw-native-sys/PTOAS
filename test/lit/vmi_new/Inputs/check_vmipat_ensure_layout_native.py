# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare real ensure_layout lowering with the selected typed physical DAG.

Reuse the indexed-memory generic MLIR parser and canonicalizer. Return aliases
are observable roots, including their order, multiplicity, types, and arity.
Natural assignment and forced candidate materialization are separate gates.
Both use default lowering. root_mode retains historical shard/manifest labels
only; it does not select another product pipeline.
"""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import subprocess

from check_vmipat_indexed_memory import (
    canonical_block, function_argument_types, parse_functions,
)
from vmipat_lane_oracle import _assigned_selections
import ensure_layout_shard as sharding


SIGNATURE_COUNT = sharding.EXPECTED_SIGNATURES
CANDIDATE_COUNT = sharding.EXPECTED_GRAPH_RULES
BATCH_SIZE = 128


def signature_key(rule):
    source, result = rule.sources[0], rule.results[0]
    return rule.count, source.element, source.layout, result.layout


def _module(functions):
    return "module {\n" + "\n".join(functions) + "\n}\n"


def _run(tool, text, path, flags=()):
    path.write_text(text, encoding="utf-8")
    result = subprocess.run([str(tool), str(path), *flags, "-verify-each"],
                            capture_output=True, text=True, timeout=180)
    path.with_suffix(".stderr").write_text(result.stderr, encoding="utf-8")
    path.with_suffix(".output.mlir").write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{path}: {result.stderr}")
    return result.stdout


def _return_signature(block):
    returns = [line for line in block if line.startswith('"func.return"')]
    if len(returns) != 1 or ") : " not in returns[0]:
        raise ValueError("expected one typed function return")
    return returns[0].split(") : ", 1)[1]


def compare_native(expected, native, count):
    """Require a typed, ordered DAG match for every function, without extras."""
    expected_names = {f"fragment_f{index}" for index in range(count)}
    native_names = {f"f{index}" for index in range(count)}
    if set(expected) != expected_names or set(native) != native_names:
        raise ValueError("native comparison has missing or extra functions")
    for index in range(count):
        before, after = expected[f"fragment_f{index}"], native[f"f{index}"]
        if function_argument_types(before) != function_argument_types(after):
            raise ValueError(f"f{index}: physical argument types or arity differ")
        if _return_signature(before) != _return_signature(after):
            raise ValueError(f"f{index}: physical return types or arity differ")
        if canonical_block(before) != canonical_block(after):
            raise ValueError(f"f{index}: typed physical DAG or return aliases differ")


def check_alias_controls(tool, directory):
    """The verifier accepts swapped aliases; the native comparator must not."""
    typ = "!pto.vreg<64xi32>"
    functions = []
    for index, (inputs, aliases) in enumerate(((2, (0, 1)), (1, (0, 0)), (2, (1,)))):
        arguments = ", ".join(f"%a{i}: {typ}" for i in range(inputs))
        outputs = ", ".join(f"%a{i}" for i in aliases)
        types = ", ".join(typ for _ in aliases)
        functions.append(f"func.func @f{index}({arguments}) -> ({types}) {{\n"
                         f"return {outputs} : {types}\n}}")
    text = _module(functions)
    native_text = _run(tool, text, directory / "alias-controls.mlir",
                       ("-mlir-print-op-generic",))
    native = parse_functions(native_text)
    expected = {f"fragment_{name}": block for name, block in native.items()}
    compare_native(expected, native, 3)
    # Feed a separately verified wrong function through the same parser and
    # comparison path used for lowered roots, rather than mutate its AST.
    swapped = text.replace("return %a0, %a1", "return %a1, %a0")
    mutant = parse_functions(_run(tool, swapped, directory / "swapped-alias.mlir",
                                  ("-mlir-print-op-generic",)))
    try:
        compare_native(expected, mutant, 3)
    except ValueError as error:
        if "return aliases differ" not in str(error):
            raise
    else:
        raise ValueError("native comparator accepted swapped physical return aliases")
    # Equal-typed operand multiplicity and result arity are separate hazards.
    mutations = (
        text.replace("return %a0, %a1", "return %a0, %a0"),
        text.replace(f"-> ({typ}, {typ})", f"-> ({typ})", 1).replace(
            f"return %a0, %a1 : {typ}, {typ}", f"return %a0 : {typ}"),
    )
    for index, mutation in enumerate(mutations):
        changed = parse_functions(_run(tool, mutation, directory / f"alias-negative-{index}.mlir",
                                       ("-mlir-print-op-generic",)))
        try:
            compare_native(expected, changed, 3)
        except ValueError:
            continue
        raise ValueError(f"native comparator accepted alias mutation {index}")
    print("ENSURE_LAYOUT_ALIAS_CONTROLS identity=pass expansion=pass contraction=pass negatives=3")


def _selected_rules(assigned, roots, registry):
    selections = _assigned_selections(assigned)
    if set(selections) != set(range(len(roots))):
        raise ValueError("assignment did not record exactly one implementation per root")
    selected = []
    for index, root in enumerate(roots):
        rule = registry.get(selections[index])
        if rule is None or signature_key(rule) != signature_key(root):
            raise ValueError(f"f{index}: selected implementation does not match the root signature")
        selected.append(rule)
    return selected


def _verify_roots(tool, schemas, roots, registry, args, selection, batch_index,
                  build_graph, check_semantics, root_text):
    prefix = args.output_dir / f"{args.root_mode}-{selection}-{batch_index}"
    text = _module(root_text(rule, f"f{index}", forced=selection == "forced")
                   for index, rule in enumerate(roots))
    selected = roots
    if selection == "natural":
        text = _run(tool, text, prefix.with_suffix(".logical.mlir"),
                    ("-vmi-layout-assignment",))
        selected = _selected_rules(text, roots, registry)
    fragments = []
    for index, rule in enumerate(selected):
        graph = build_graph(rule, schemas)
        check_semantics(rule, graph)
        fragments.append(graph.mlir_function(f"f{index}"))
    expected = parse_functions(_run(tool, _module(fragments),
                                    prefix.with_suffix(".expected.mlir"),
                                    ("-mlir-print-op-generic",)))
    flags = ["-vmi-to-vpto", "-mlir-print-op-generic"]
    lowered = _run(tool, text, prefix.with_suffix(".assigned.mlir"), flags)
    if "pto.vmi." in lowered or "unrealized_conversion_cast" in lowered:
        raise ValueError(f"{prefix}: lowering left logical VMI operations or casts")
    compare_native(expected, parse_functions(lowered), len(roots))
    return Counter("pack" if "_pack_" in rule.pattern else
                   "interleave" if "_interleave_" in rule.pattern else
                   "alias" if "_alias_" in rule.pattern else "gather" for rule in selected)


def run_root_checks(tool, schemas, rules, args, build_graph, check_semantics, root_text):
    registry = {rule.pattern: rule for rule in rules}
    if len(registry) != len(rules):
        raise ValueError("duplicate ensure_layout implementation IDs")
    eligible = [rule for rule in rules
                if not args.family or f"_{args.family}_" in rule.pattern]
    shard_requested = args.shard_index is not None or args.shard_count is not None
    if shard_requested and (args.limit is not None or args.family is not None):
        raise ValueError("sharding requires the complete domain; --limit/--family are subsets")
    check_alias_controls(tool, args.output_dir)
    expected_signatures = None if (args.limit or args.family) else SIGNATURE_COUNT
    expected_candidates = None if (args.limit or args.family) else CANDIDATE_COUNT
    groups = sharding.signature_groups(eligible, expected_signatures, expected_candidates)
    selections = ("natural", "forced") if args.selection == "all" else (args.selection,)
    for selection in selections:
        plan, selected_ids = sharding.resolve_signatures(groups, args, args.root_mode, selection)
        if plan is None:
            # Preserve the original unsharded enumeration order and --limit prefix.
            if selection == "natural":
                records = [groups[signature][0] for signature in groups]
            else:
                records = list(eligible)
            if args.limit:
                records = records[:args.limit]
        elif selection == "natural":
            records = [groups[signature][0] for signature in selected_ids]
        else:
            # Forced coverage materializes every candidate of each selected signature.
            records = [rule for signature in selected_ids for rule in groups[signature]]
        signatures = {signature_key(rule) for rule in records}
        if plan is None and not args.limit and not args.family:
            expected_count = SIGNATURE_COUNT if selection == "natural" else CANDIDATE_COUNT
            if len(records) != expected_count or len(signatures) != SIGNATURE_COUNT:
                raise ValueError(f"incomplete {selection} domain: {len(records)} candidates, "
                                 f"{len(signatures)} signatures")
        kinds = Counter()
        batches = 0
        for start in range(0, len(records), BATCH_SIZE):
            kinds.update(_verify_roots(tool, schemas, records[start:start + BATCH_SIZE],
                                       registry, args, selection, batches,
                                       build_graph, check_semantics, root_text))
            batches += 1
        suffix = ""
        if plan is not None:
            suffix = (f" shard={plan.shard_index}/{plan.shard_count}"
                      f" total_signatures={plan.total_rules} domain_fp={plan.domain_fingerprint}")
        print(f"ENSURE_LAYOUT signatures={len(signatures)} graphs={len(records)} "
              f"batches={batches} mode={args.root_mode} selection={selection} "
              f"dag=pass semantics=pass classes={dict(kinds)}" + suffix)
        if plan is not None:
            if selection == "natural":
                sharding.write_record(args.shard_record, plan,
                                      phases=(f"{args.root_mode}-natural",),
                                      signatures=len(signatures))
            else:
                sharding.write_record(args.shard_record, plan,
                                      phases=(f"{args.root_mode}-forced",),
                                      forced_candidates=len(records))
            print(plan.marker(), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run native ensure_layout alias negative controls")
    parser.add_argument("tool")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    executable = shutil.which(args.tool)
    if executable is None:
        raise RuntimeError(f"missing tool {args.tool}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    check_alias_controls(Path(executable).resolve(), args.output_dir)


if __name__ == "__main__":
    main()
