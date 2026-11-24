# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run one bounded shard of the complete producer acceptance domain.

The product checker still owns every graph, assignment, lowering, and semantic
check.  This adapter only selects the exact shard IDs from a product manifest,
keeps the complete candidate map available to the layout solver, and writes a
phase record after every check in the shard has completed.

Two domains are deliberately separate because their IDs are different:

* ``producer_rules``: the 60531 executable producer signatures.  One shard of
  this domain runs physical/direct/assigned/lowered checks on the default path.
* ``producer_unassigned``: the 931 stripped-layout signatures.  Its manifest
  stores every candidate rule for every signature, so the natural solver may
  choose a candidate that lives outside the shard without being rejected.

The global semantic sample set is loaded from the rules manifest instead of
being recomputed on the shard; otherwise a shard would silently drop samples
whose first representative is in another shard.

The ``default`` entry checks both domains without writing a matrix phase
record. All entries now use default lowering; ``strict`` remains only a
historical manifest phase label. Direct emission, pinned graph comparison,
natural assignment and the independent 702-key oracle are shared checks.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from contextvars import ContextVar
from pathlib import Path

HERE = Path(__file__).resolve()


def _find_product_root() -> Path:
    for parent in HERE.parents:
        if ((parent / "tools/vmipat-gen/patterns").is_dir()
                and (parent / "test/lit/vmi_new/Inputs").is_dir()):
            return parent
    raise SystemExit("cannot locate the product root from the shard adapter")


PRODUCT_ROOT = _find_product_root()
PRODUCT_INPUTS = PRODUCT_ROOT / "test/lit/vmi_new/Inputs"
GENERATOR = PRODUCT_ROOT / "tools/vmipat-gen"
for _path in (str(PRODUCT_INPUTS), str(GENERATOR)):
    if _path not in sys.path:
        sys.path.append(_path)

import check_vmipat_producers as checker  # noqa: E402
import matrix_shard  # noqa: E402
import producer_assignment as assignment  # noqa: E402
from vmipat_framework import load_schemas  # noqa: E402

MATRIX_RULES = "producer_rules"
MATRIX_UNASSIGNED = "producer_unassigned"
EXPECTED_RULES = 60531
EXPECTED_UNASSIGNED = 931
EXPECTED_SEMANTICS = 702
EXPECTED_COMPACT_SEMANTICS = 96
RULE_PHASE = "strict"
UNASSIGNED_PHASE = "unassigned"
DEFAULT_MANIFEST_DIR = PRODUCT_INPUTS.parent / "manifests"


def _run_id() -> str:
    run_id = os.environ.get("PTOAS_LIT_RUN_ID")
    if not run_id:
        raise SystemExit("PTOAS_LIT_RUN_ID is required for a producer shard record")
    return run_id


def _family_phase_subphases(matrix: str, phase: str) -> tuple[str, ...]:
    """Return the fixed FAMILY_PHASES sub-phases for one adapter phase.

    The manifest is untrusted input: it may not redefine the phase contract.
    The adapter therefore always takes the sub-phase tuple from
    ``matrix_shard.FAMILY_PHASES``, never from ``manifest["phases"]``.
    """
    family = matrix_shard.family_phases(matrix)
    if family is None:
        raise SystemExit(
            f"matrix {matrix!r} is missing from matrix_shard.FAMILY_PHASES")
    if phase not in family:
        raise SystemExit(
            f"matrix {matrix!r} has no fixed phase {phase!r}; "
            f"expected {list(family)}")
    return family[phase]


def write_phase_record(path, plan, *, matrix: str, phase: str, run_id: str) -> None:
    """Write one adapter phase record from the fixed family contract."""
    matrix_shard.write_record(
        path, plan, phases=_family_phase_subphases(matrix, phase), run_id=run_id)


def _load_manifest(path: Path, matrix: str, expected: int) -> dict:
    manifest = matrix_shard.load_manifest(path)
    if manifest["matrix"] != matrix:
        raise SystemExit(f"manifest matrix={manifest['matrix']!r} != {matrix!r}")
    if manifest["total_rules"] != expected:
        raise SystemExit(
            f"manifest {matrix} has {manifest['total_rules']} rules, expected {expected}")
    family = matrix_shard.family_phases(matrix)
    if family is None:
        raise SystemExit(
            f"matrix {matrix!r} is missing from matrix_shard.FAMILY_PHASES")
    if matrix_shard.manifest_phases(manifest) != family:
        raise SystemExit(
            f"manifest {matrix} phase contract differs from FAMILY_PHASES")
    return manifest


def _load_registry(args):
    tool = shutil.which(args.tool)
    if tool is None:
        raise SystemExit("pto-test-opt is missing")
    ods_json = args.ods_json or Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    schemas = load_schemas(Path(ods_json))
    active = ContextVar("producer_shard_acceptance")
    all_rules, blocked = checker._registry(schemas, active)
    executable = [rule for rule in all_rules
                  if not checker._blocked_constant(rule)]
    if len(executable) != EXPECTED_RULES:
        raise SystemExit(
            f"executable producer domain has {len(executable)} rules, "
            f"expected {EXPECTED_RULES}")
    return tool, schemas, active, executable, blocked


def _plan_matches_manifest(plan, manifest: dict) -> None:
    declared = manifest["shards"][plan.shard_index]
    if list(plan.rule_ids) != declared["rule_ids"]:
        raise SystemExit(
            f"shard {plan.shard_index} IDs differ from the manifest")
    if matrix_shard.rule_ids_sha256(plan.rule_ids) != declared["rule_ids_sha256"]:
        raise SystemExit(
            f"shard {plan.shard_index} digest differs from the manifest")
    if plan.domain_fingerprint != manifest["domain_fingerprint"]:
        raise SystemExit("shard domain fingerprint differs from the manifest")


def _select_rules(manifest: dict, executable, args):
    ids = [rule.pattern for rule in executable]
    plan = matrix_shard.plan_shard(
        MATRIX_RULES, ids, args.shard_index, args.shard_count,
        expected_count=EXPECTED_RULES)
    _plan_matches_manifest(plan, manifest)
    by_id = {rule.pattern: rule for rule in executable}
    selected = [by_id[rule_id] for rule_id in plan.rule_ids]
    return plan, selected


def _record_program(rule) -> tuple[str, str]:
    data = (checker.constant_data(rule, 0, canonical=True)
            if rule.op in checker.CONSTANT_ROOTS else None)
    program = checker.LAYOUT_SUFFIX.sub("", checker.logical_function(rule, data))
    return program, checker.FRAGMENT_NAME.sub("@fragment", program)


def _select_unassigned(manifest: dict, executable, args):
    plan = matrix_shard.plan_shard(
        MATRIX_UNASSIGNED, manifest["rule_ids"], args.shard_index,
        args.shard_count, expected_count=EXPECTED_UNASSIGNED)
    _plan_matches_manifest(plan, manifest)
    by_pattern = {rule.pattern: rule for rule in executable}
    candidates = manifest["candidate_patterns"]
    representatives = manifest["representatives"]
    programs = {}
    solver_candidates = {}
    for signature in plan.rule_ids:
        if signature not in candidates or signature not in representatives:
            raise SystemExit(f"manifest has no candidates for signature {signature}")
        representative = by_pattern.get(representatives[signature])
        if representative is None:
            raise SystemExit(f"representative rule is missing for signature {signature}")
        program, normalized = _record_program(representative)
        actual = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if actual != signature:
            raise SystemExit(
                f"representative {representative.pattern} has signature {actual!r}, "
                f"expected {signature!r}")
        if representatives[signature] not in candidates[signature]:
            raise SystemExit(
                f"representative {representative.pattern} is not a candidate of "
                f"{signature}")
        programs[signature] = (program, representative)
        for pattern in candidates[signature]:
            rule = by_pattern.get(pattern)
            if rule is None:
                raise SystemExit(f"candidate rule {pattern} is not registered")
            solver_candidates[pattern] = rule
    return plan, programs, solver_candidates


def _check_functions(text: str, expected: set[str], label: str):
    functions = assignment.parse_module(text)
    by_name = {function.name: function for function in functions}
    if set(by_name) != expected:
        missing = sorted(expected - set(by_name))
        extra = sorted(set(by_name) - expected)
        raise ValueError(
            f"producer {label} function set differs: missing={missing} extra={extra}")
    return functions


def _verify_unassigned(tool, schemas, programs, by_pattern, *, batch_size):
    """Validate layout-free signatures once through default assignment/lowering."""
    ordered = list(programs.values())
    bound = 0
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start:start + batch_size]
        text = checker.common.module([program for program, _ in batch])
        rules_by_name = {f"fragment_{rule.pattern}": rule
                         for _, rule in batch}
        expected = set(rules_by_name)
        bound_text = checker.common.run(
            tool, text, ("-vmi-layout-assignment", checker.GENERIC))
        for typ in checker.VMI_TYPE.findall(bound_text):
            if "#pto.vmi.layout<" not in typ:
                raise ValueError(
                    f"layout assignment left an unassigned VMI port: {typ}")
        for function in _check_functions(
                bound_text, expected, "unassigned assignment"):
            rule = rules_by_name[function.name]
            assignment.validate_assignment(
                function, rule, by_pattern, require_io_types=False)
        lowered = checker.common.run(
            tool, bound_text, ("-vmi-to-vpto", checker.GENERIC))
        for function in _check_functions(lowered, expected, "unassigned lowering"):
            assignment.validate_lowered_ops(function, schemas)
        if "pto.vmi." in lowered or "unrealized_conversion_cast" in lowered:
            raise ValueError("unassigned producer left logical operations")
        bound += len(batch)
    return bound


def _check_semantic_manifest(manifest: dict, executable):
    """Assert the manifest and the independent oracle describe the same keys."""
    registry_keys = checker.validate_semantic_key_set(executable)
    registry_map = checker.semantic_key_map(executable)
    declared = manifest.get("semantic_keys")
    if not isinstance(declared, list) or not declared:
        raise SystemExit("manifest has no semantic_keys list")
    declared_map = {}
    for entry in declared:
        try:
            key = tuple(entry["key"])
            pattern = entry["pattern"]
        except (KeyError, TypeError) as error:
            raise SystemExit(f"malformed semantic_keys entry: {error}") from error
        if key in declared_map:
            raise SystemExit(f"duplicate semantic key in manifest: {key}")
        declared_map[key] = pattern
    if declared_map != registry_map:
        missing = sorted(set(registry_map) - set(declared_map))
        extra = sorted(set(declared_map) - set(registry_map))
        changed = sorted(key for key in set(registry_map) & set(declared_map)
                         if registry_map[key] != declared_map[key])
        raise SystemExit(
            f"manifest semantic keys differ from the independent oracle: "
            f"missing={missing[:3]} extra={extra[:3]} changed={changed[:3]}")
    compact = sum(1 for key in registry_keys
                  if key[0] == checker.SEMANTIC_GROUP_BROADCAST and key[4] == 0)
    mask_splats = frozenset(key for key in registry_keys
                           if key[0] == "pto.vmi.constant_mask" and len(key) == 5)
    baseline = len(registry_keys) - compact - len(mask_splats)
    if len(registry_keys) != EXPECTED_SEMANTICS:
        raise SystemExit(
            f"semantic key set has {len(registry_keys)} keys, "
            f"expected {EXPECTED_SEMANTICS}")
    if compact != EXPECTED_COMPACT_SEMANTICS:
        raise SystemExit(
            f"compact semantic key set has {compact} keys, "
            f"expected {EXPECTED_COMPACT_SEMANTICS}")
    counts = manifest.get("semantic_key_counts") or {}
    compact_set = frozenset(key for key in registry_keys
                            if key[0] == checker.SEMANTIC_GROUP_BROADCAST and key[4] == 0)
    baseline_set = registry_keys - compact_set - mask_splats
    expected_counts = {
        "baseline": baseline, "compact_group_broadcast": compact,
        "mask_splat": len(mask_splats), "total": len(registry_keys),
        "baseline_sha256": checker.semantic_keys_digest(baseline_set),
        "compact_sha256": checker.semantic_keys_digest(compact_set),
        "mask_splat_sha256": checker.semantic_keys_digest(mask_splats),
        "original_sha256": checker.semantic_keys_digest(registry_keys - mask_splats),
        "total_sha256": checker.semantic_keys_digest(registry_keys),
    }
    if counts != expected_counts:
        raise SystemExit("manifest semantic_key_counts disagree with the oracle")
    return registry_keys, baseline, compact


def _semantic_selection(manifest: dict, executable):
    """Return the manifest's oracle key set and its selected semantics."""
    semantic_keys, baseline_keys, compact_keys = _check_semantic_manifest(
        manifest, executable)
    global_semantics = frozenset(manifest["semantic_patterns"])
    expected_semantics = frozenset(checker.select_semantics(executable))
    if global_semantics != expected_semantics:
        raise SystemExit(
            "manifest semantic sample set differs from the complete domain")
    if len(global_semantics) != EXPECTED_SEMANTICS:
        raise SystemExit(
            f"semantic pattern set has {len(global_semantics)} patterns, "
            f"expected {EXPECTED_SEMANTICS}")
    if frozenset(checker.semantic_key_map(executable).values()) != global_semantics:
        raise SystemExit(
            "semantic key representative set differs from semantic patterns")
    return global_semantics, semantic_keys, baseline_keys, compact_keys


def run_rules(args, tool, schemas, active, executable, blocked) -> int:
    manifest = _load_manifest(args.rules_manifest, MATRIX_RULES, EXPECTED_RULES)
    plan, selected = _select_rules(manifest, executable, args)
    semantic_keys, baseline_keys, compact_keys = _check_semantic_manifest(
        manifest, executable)
    global_semantics = frozenset(manifest["semantic_patterns"])
    expected_semantics = checker.select_semantics(executable)
    if global_semantics != frozenset(expected_semantics):
        raise SystemExit(
            "manifest semantic sample set differs from the complete domain")
    if len(global_semantics) != EXPECTED_SEMANTICS:
        raise SystemExit(
            f"semantic pattern set has {len(global_semantics)} patterns, "
            f"expected {EXPECTED_SEMANTICS}")
    full_by_pattern = {rule.pattern: rule for rule in executable}
    acceptance = checker.ProducerAcceptance(
        tool, schemas, selected, args.batch_size, active, blocked)
    acceptance.semantic_patterns = global_semantics
    acceptance.by_pattern = full_by_pattern
    # The rules shard does not need the stripped-layout programs; keep run()
    # focused on the selected rules.
    acceptance._record_unassigned = lambda rule, sequence: None
    checked = acceptance.run()
    if checked != plan.rule_count:
        raise SystemExit(
            f"rule shard ran {checked} rules, expected {plan.rule_count}")
    shard_semantics = sum(1 for rule in selected
                          if rule.pattern in global_semantics)
    run_id = _run_id()
    write_phase_record(args.shard_record, plan, matrix=MATRIX_RULES,
                       phase=RULE_PHASE, run_id=run_id)
    print(f"PRODUCERS_SHARD_RULES matrix={MATRIX_RULES} "
          f"shard={plan.shard_index}/{plan.shard_count} rules={plan.rule_count} "
          f"total_rules={plan.total_rules} domain_fp={plan.domain_fingerprint}")
    print(f"PRODUCERS_SEMANTIC_KEYS baseline={baseline_keys} "
          f"compact={compact_keys} mask_splat=126 total={len(semantic_keys)} independent=pass")
    print(f"PRODUCERS_SEMANTICS samples={shard_semantics} "
          f"checks={acceptance.semantics} logical=pass "
          f"global={len(global_semantics)}")
    print(f"PRODUCERS_ACTUAL selected=pass bridges=pass dataflow=pass "
          f"semantic_rules={acceptance.actual_rules} "
          f"semantic_checks={acceptance.actual_checks}")
    print(f"PRODUCERS_CHECK rules={checked} physical=pass direct=pass "
          f"assigned=pass")
    return 0


def _run_semantics_domain(args, tool, schemas, active, executable, blocked, *,
                          patterns, semantic_keys, baseline_keys,
                          compact_keys, default: bool) -> int:
    """Run one complete 702-key semantic domain through the selected pipeline."""
    selected = [rule for rule in executable if rule.pattern in patterns]
    if len(selected) != len(patterns):
        raise SystemExit(
            f"selected {len(selected)} semantic rules for {len(patterns)} patterns")
    full_by_pattern = {rule.pattern: rule for rule in executable}
    acceptance = checker.ProducerAcceptance(
        tool, schemas, selected, args.batch_size, active, blocked)
    acceptance.semantic_patterns = patterns
    acceptance.by_pattern = full_by_pattern
    acceptance._record_unassigned = lambda rule, sequence: None
    checked = acceptance.run()
    if checked != len(patterns):
        raise SystemExit(
            f"semantic run checked {checked} rules, expected {len(patterns)}")
    if acceptance.semantics != len(patterns):
        raise SystemExit(
            f"semantic run sampled {acceptance.semantics} rules, "
            f"expected {len(patterns)}")
    # Execute direct and assigned lowering once each for every rule.
    expected_actual = len(patterns) * 2
    if acceptance.actual_rules != expected_actual:
        raise SystemExit(
            f"semantic run lowered {acceptance.actual_rules} rules, "
            f"expected {expected_actual}")
    if acceptance.actual_checks < expected_actual:
        raise SystemExit(
            f"semantic run made {acceptance.actual_checks} checks, "
            f"expected at least {expected_actual}")
    print(f"PRODUCERS_SEMANTIC_KEYS baseline={baseline_keys} "
          f"compact={compact_keys} mask_splat=126 total={len(semantic_keys)} independent=pass")
    if default:
        print(f"PRODUCERS_DEFAULT_SEMANTIC_DOMAIN rules={checked} "
              f"samples={acceptance.semantics} checks={acceptance.actual_checks} "
              f"actual_rules={acceptance.actual_rules} physical=pass direct=pass "
              f"default-assigned=pass default-lowered=pass")
        print("PRODUCERS_DEFAULT_SEMANTIC_SCOPE full=pass")
    else:
        print(f"PRODUCERS_SEMANTIC_DOMAIN rules={checked} "
              f"samples={acceptance.semantics} checks={acceptance.actual_checks} "
              f"actual_rules={acceptance.actual_rules} "
              f"physical=pass direct=pass assigned=pass lowered=pass")
    return 0


def run_semantics(args, tool, schemas, active, executable, blocked) -> int:
    """Strict semantic domain entry; keeps the original selection contract."""
    semantic_keys = checker.validate_semantic_key_set(executable)
    semantic_map = checker.semantic_key_map(executable)
    compact_keys = sum(1 for key in semantic_keys
                       if key[0] == checker.SEMANTIC_GROUP_BROADCAST
                       and key[4] == 0)
    baseline_keys = sum(1 for key in semantic_keys
                        if not (key[0] == checker.SEMANTIC_GROUP_BROADCAST and key[4] == 0)
                        and not (key[0] == "pto.vmi.constant_mask" and len(key) == 5))
    return _run_semantics_domain(
        args, tool, schemas, active, executable, blocked,
        patterns=frozenset(semantic_map.values()),
        semantic_keys=semantic_keys, baseline_keys=baseline_keys,
        compact_keys=compact_keys, default=False)


def run_default_semantics(args, tool, schemas, active, executable, blocked) -> int:
    """Independent default semantic domain entry."""
    manifest = _load_manifest(args.rules_manifest, MATRIX_RULES, EXPECTED_RULES)
    patterns, semantic_keys, baseline_keys, compact_keys = _semantic_selection(
        manifest, executable)
    return _run_semantics_domain(
        args, tool, schemas, active, executable, blocked,
        patterns=patterns, semantic_keys=semantic_keys,
        baseline_keys=baseline_keys, compact_keys=compact_keys, default=True)


def run_default(args, tool, schemas, active, executable, blocked) -> int:
    """Independent full-domain default acceptance shard.

    This entry writes no phase record and checks both rule and layout-free
    domains. It shares direct emission, pinned graphs, natural assignment and
    lowered semantics with the manifest-recording entries.
    """
    manifest = _load_manifest(args.rules_manifest, MATRIX_RULES, EXPECTED_RULES)
    plan, selected = _select_rules(manifest, executable, args)
    global_semantics, semantic_keys, baseline_keys, compact_keys = (
        _semantic_selection(manifest, executable))
    full_by_pattern = {rule.pattern: rule for rule in executable}
    acceptance = checker.ProducerAcceptance(
        tool, schemas, selected, args.batch_size, active, blocked)
    acceptance.semantic_patterns = global_semantics
    acceptance.by_pattern = full_by_pattern
    acceptance._record_unassigned = lambda rule, sequence: None
    checked = acceptance.run()
    if checked != plan.rule_count:
        raise SystemExit(
            f"default rule shard ran {checked} rules, expected {plan.rule_count}")
    expected_actual = sum(
        1 for rule in selected
        if rule.op in checker.ACTUAL_SEMANTIC_ROOTS
        or rule.pattern in global_semantics)
    if acceptance.assigned_rules != checked:
        raise SystemExit(
            f"default rule shard validated {acceptance.assigned_rules} "
            f"assignments, expected {checked}")
    if acceptance.actual_rules != 2 * expected_actual:
        raise SystemExit(
            f"default rule shard lowered {acceptance.actual_rules} semantic "
            f"rules, expected {2 * expected_actual}")
    if acceptance.actual_checks < 2 * expected_actual:
        raise SystemExit(
            f"default rule shard made {acceptance.actual_checks} lowered "
            f"semantic checks, expected at least {2 * expected_actual}")
    unassigned_manifest = _load_manifest(
        args.unassigned_manifest, MATRIX_UNASSIGNED, EXPECTED_UNASSIGNED)
    signature_plan, programs, solver_candidates = _select_unassigned(
        unassigned_manifest, executable, args)
    bound = _verify_unassigned(
        tool, schemas, programs, solver_candidates,
        batch_size=args.batch_size)
    if bound != signature_plan.rule_count:
        raise SystemExit(
            f"default unassigned shard checked {bound} signatures, "
            f"expected {signature_plan.rule_count}")
    shard_semantics = sum(1 for rule in selected
                          if rule.pattern in global_semantics)
    excluded = manifest.get("excluded") or {}
    excluded_rules = excluded.get("rules", 0)
    print(f"PRODUCERS_DEFAULT_SHARD matrix={MATRIX_RULES} "
          f"shard={plan.shard_index}/{plan.shard_count} rules={plan.rule_count} "
          f"total_rules={plan.total_rules} domain_fp={plan.domain_fingerprint}")
    print(f"PRODUCERS_DEFAULT_EXCLUDED rules={excluded_rules} "
          f"required={plan.total_rules + excluded_rules} "
          f"accepted={plan.total_rules} tf32={excluded.get('tf32', 0)} "
          f"custom={excluded.get('custom', 0)} "
          f"contract={excluded.get('contract', 'blocked')} "
          f"subset={excluded.get('subset', 'explicit')}")
    print(f"PRODUCERS_SEMANTIC_KEYS baseline={baseline_keys} "
          f"compact={compact_keys} mask_splat=126 total={len(semantic_keys)} independent=pass")
    print(f"PRODUCERS_DEFAULT_SEMANTICS samples={shard_semantics} "
          f"checks={acceptance.semantics} logical=pass "
          f"global={len(global_semantics)}")
    print(f"PRODUCERS_DEFAULT_RULES rules={checked} assignment=pass "
          f"lowering=pass dag=pass semantics=pass "
          f"semantic_rules={acceptance.actual_rules} "
          f"semantic_checks={acceptance.actual_checks}")
    print(f"PRODUCERS_DEFAULT_SHARD_UNASSIGNED matrix={MATRIX_UNASSIGNED} "
          f"shard={signature_plan.shard_index}/{signature_plan.shard_count} "
          f"signatures={signature_plan.rule_count} "
          f"total_signatures={signature_plan.total_rules} "
          f"domain_fp={signature_plan.domain_fingerprint}")
    print(f"PRODUCERS_DEFAULT_UNASSIGNED signatures={bound} "
          f"assignment=pass lowering=pass candidates={len(solver_candidates)}")
    print(f"PRODUCERS_DEFAULT_SCOPE shard={plan.shard_index}/"
          f"{plan.shard_count} full=not-run")
    return 0


def run_unassigned(args, tool, schemas, active, executable, blocked) -> int:
    manifest = _load_manifest(args.unassigned_manifest, MATRIX_UNASSIGNED,
                              EXPECTED_UNASSIGNED)
    plan, programs, solver_candidates = _select_unassigned(
        manifest, executable, args)
    bound = _verify_unassigned(
        tool, schemas, programs, solver_candidates,
        batch_size=args.batch_size)
    if bound != plan.rule_count:
        raise SystemExit(
            f"unassigned shard checked {bound} signatures, expected {plan.rule_count}")
    run_id = _run_id()
    write_phase_record(args.shard_record, plan, matrix=MATRIX_UNASSIGNED,
                       phase=UNASSIGNED_PHASE, run_id=run_id)
    print(f"PRODUCERS_SHARD_UNASSIGNED matrix={MATRIX_UNASSIGNED} "
          f"shard={plan.shard_index}/{plan.shard_count} "
          f"signatures={plan.rule_count} total_signatures={plan.total_rules} "
          f"domain_fp={plan.domain_fingerprint}")
    print(f"PRODUCERS_UNASSIGNED signatures={bound} assigned=pass "
          f"lowering=pass candidates={len(solver_candidates)}")
    if args.default:
        print(f"PRODUCERS_DEFAULT_UNASSIGNED signatures={bound} "
              f"assignment=pass lowering=pass")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("rules", "unassigned", "semantics", "default",
                 "default-semantics"))
    parser.add_argument("tool")
    parser.add_argument("--ods-json", type=Path)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int)
    parser.add_argument("--shard-record", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--default", action="store_true")
    parser.add_argument("--rules-manifest", type=Path,
                        default=DEFAULT_MANIFEST_DIR / "producer_rules.json")
    parser.add_argument("--unassigned-manifest", type=Path,
                        default=DEFAULT_MANIFEST_DIR / "producer_unassigned.json")
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        raise SystemExit("batch size must be positive")
    if args.mode in ("rules", "unassigned"):
        if (args.shard_index is None or args.shard_count is None
                or args.shard_record is None):
            raise SystemExit(
                "--shard-index, --shard-count, and --shard-record are required")
        if not 0 <= args.shard_index < args.shard_count:
            raise SystemExit("shard index is outside the shard count")
    if args.mode == "default":
        if args.shard_index is None or args.shard_count is None:
            raise SystemExit(
                "default mode requires --shard-index and --shard-count")
        if args.shard_record is not None:
            raise SystemExit(
                "default mode is independent of the matrix phase protocol and "
                "must not write --shard-record")
        if not 0 <= args.shard_index < args.shard_count:
            raise SystemExit("shard index is outside the shard count")
    tool, schemas, active, executable, blocked = _load_registry(args)
    if args.mode == "rules":
        return run_rules(args, tool, schemas, active, executable, blocked)
    if args.mode == "semantics":
        return run_semantics(args, tool, schemas, active, executable, blocked)
    if args.mode == "default-semantics":
        return run_default_semantics(
            args, tool, schemas, active, executable, blocked)
    if args.mode == "default":
        return run_default(args, tool, schemas, active, executable, blocked)
    return run_unassigned(args, tool, schemas, active, executable, blocked)


if __name__ == "__main__":
    raise SystemExit(main())
