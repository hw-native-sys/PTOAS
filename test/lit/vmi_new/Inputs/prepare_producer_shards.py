# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate the complete producer-domain manifests and one lit entry per shard.

The generator validates the full executable registry, the complete semantic
selection, and the complete stripped-layout signature map before it writes any
manifest.  It never samples: the rule manifest contains all 60531 executable
patterns and the unassigned manifest contains all 931 signatures plus every
candidate rule for every signature.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
VMI_NEW = HERE.parents[1]


def _find_product_root() -> Path:
    for parent in HERE.parents:
        if ((parent / "tools/vmipat-gen/patterns").is_dir()
                and (parent / "test/lit/vmi_new/Inputs").is_dir()):
            return parent
    raise SystemExit("cannot locate the product root from the manifest generator")


PRODUCT_ROOT = _find_product_root()
PRODUCT_INPUTS = PRODUCT_ROOT / "test/lit/vmi_new/Inputs"
GENERATOR = PRODUCT_ROOT / "tools/vmipat-gen"
for _path in (str(PRODUCT_INPUTS), str(GENERATOR)):
    if _path not in sys.path:
        sys.path.append(_path)

import check_vmipat_producers as checker  # noqa: E402
import matrix_shard  # noqa: E402
from vmipat_framework import load_schemas  # noqa: E402

MATRIX_RULES = "producer_rules"
MATRIX_UNASSIGNED = "producer_unassigned"
EXPECTED_RULES = 60531
EXPECTED_UNASSIGNED = 931
EXPECTED_SEMANTICS = 702
EXPECTED_COMPACT_SEMANTICS = 96
RULE_PHASE = "strict"
UNASSIGNED_PHASE = "unassigned"
RULE_PHASES = (RULE_PHASE,)
UNASSIGNED_PHASES = (UNASSIGNED_PHASE,)
RULE_SUBPHASES = ("physical", "direct", "assigned", "lowered")
UNASSIGNED_SUBPHASES = ("assignment", "lowered")
TOOL = "pto-test-opt"

LICENSE = """// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
"""


def _fixed_phases(matrix: str, phase: str,
                  subphases: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Return the public family contract, refusing a local copy that drifted."""
    family = matrix_shard.family_phases(matrix)
    expected = {phase: subphases}
    if family != expected:
        raise SystemExit(
            f"matrix_shard.FAMILY_PHASES[{matrix!r}] is {family!r}, "
            f"expected {expected!r}")
    return family


def _load_registry(ods_json: Path):
    schemas = load_schemas(ods_json)
    from contextvars import ContextVar
    active = ContextVar("producer_manifest")
    rules, blocked = checker._registry(schemas, active)
    executable = [rule for rule in rules if not checker._blocked_constant(rule)]
    if len(executable) != EXPECTED_RULES:
        raise SystemExit(
            f"executable producer domain has {len(executable)} rules, "
            f"expected {EXPECTED_RULES}")
    return executable, blocked


def _signature_map(executable):
    representatives = {}
    candidates = {}
    for rule in executable:
        data = (checker.constant_data(rule, 0, canonical=True)
                if rule.op in checker.CONSTANT_ROOTS else None)
        program = checker.LAYOUT_SUFFIX.sub("", checker.logical_function(rule, data))
        normalized = checker.FRAGMENT_NAME.sub("@fragment", program)
        signature = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        representatives.setdefault(signature, rule.pattern)
        candidates.setdefault(signature, []).append(rule.pattern)
    if len(representatives) != EXPECTED_UNASSIGNED:
        raise SystemExit(
            f"stripped-layout domain has {len(representatives)} signatures, "
            f"expected {EXPECTED_UNASSIGNED}")
    all_patterns = [rule.pattern for rule in executable]
    covered = [pattern for patterns in candidates.values() for pattern in patterns]
    if len(covered) != len(all_patterns) or set(covered) != set(all_patterns):
        raise SystemExit("stripped-layout candidates do not cover the executable domain")
    if len(set(covered)) != len(covered):
        raise SystemExit("a rule was assigned to more than one stripped-layout signature")
    return representatives, {signature: sorted(patterns)
                             for signature, patterns in candidates.items()}


def _write_json(path: Path, payload: dict) -> None:
    matrix_shard.write_json(path, payload)
    print(f"MANIFEST matrix={payload['matrix']} shards={payload['shard_count']} "
          f"rules={payload['total_rules']} domain_fp={payload['domain_fingerprint']} "
          f"out={path}")


def _shard_arguments(index: int, count: int, record: str) -> str:
    return (f"--shard-index {index} --shard-count {count} "
            f"--shard-record {record}")


def lit_entry(index: int, count: int, rule_plan, signature_plan) -> str:
    make_tmp = ("%python -c \"import pathlib; "
                "pathlib.Path(r'%t').mkdir(parents=True, exist_ok=True)\"")
    rules = (f"%python %S/Inputs/check_producer_shard.py rules {TOOL} "
             f"{_shard_arguments(index, count, '%t/rules-strict.json')} "
             f"> %t/rules.log 2>&1")
    unassigned = (f"%python %S/Inputs/check_producer_shard.py unassigned {TOOL} "
                  f"{_shard_arguments(index, count, '%t/unassigned.json')} "
                  f"> %t/unassigned.log 2>&1")
    write_rules = (
        f"%python %S/Inputs/shard_record.py write "
        f"--manifest %S/manifests/{MATRIX_RULES}.json --matrix {MATRIX_RULES} "
        f"--shard-index {index} --shard-count {count} --out %t/rules/shard.json "
        f"--require-run-id --phase-record {RULE_PHASE}=%t/rules-strict.json "
        f"> %t/rules-write.log 2>&1")
    write_unassigned = (
        f"%python %S/Inputs/shard_record.py write "
        f"--manifest %S/manifests/{MATRIX_UNASSIGNED}.json "
        f"--matrix {MATRIX_UNASSIGNED} --shard-index {index} "
        f"--shard-count {count} --out %t/unassigned/shard.json "
        f"--require-run-id --phase-record "
        f"{UNASSIGNED_PHASE}=%t/unassigned.json > %t/unassigned-write.log 2>&1")
    final = ("bash -o pipefail -c 'cat %t/rules.log %t/unassigned.log "
             "%t/rules-write.log %t/unassigned-write.log | FileCheck %s'")
    run = " && ".join((make_tmp, rules, unassigned, write_rules,
                       write_unassigned, final))
    return (LICENSE + "\n"
            "// Generated by prepare_producer_shards.py.  One bounded RUN only.\n"
            f"// RUN: {run}\n"
            f"// CHECK: PRODUCERS_SHARD_RULES matrix={MATRIX_RULES} "
            f"shard={index}/{count} rules={rule_plan.rule_count} "
            f"total_rules={rule_plan.total_rules} "
            f"domain_fp={rule_plan.domain_fingerprint}\n"
            f"// CHECK: PRODUCERS_SEMANTIC_KEYS baseline=480 compact=96 mask_splat=126 "
            f"total={EXPECTED_SEMANTICS} independent=pass\n"
            f"// CHECK: PRODUCERS_SEMANTICS samples={{{{[0-9]+}}}} "
            f"checks={{{{[0-9]+}}}} logical=pass global={EXPECTED_SEMANTICS}\n"
            f"// CHECK: PRODUCERS_CHECK rules={rule_plan.rule_count} "
            f"physical=pass direct=pass assigned=pass\n"
            f"// CHECK: PRODUCERS_SHARD_UNASSIGNED matrix={MATRIX_UNASSIGNED} "
            f"shard={index}/{count} signatures={signature_plan.rule_count} "
            f"total_signatures={signature_plan.total_rules} "
            f"domain_fp={signature_plan.domain_fingerprint}\n"
            f"// CHECK: PRODUCERS_UNASSIGNED "
            f"signatures={signature_plan.rule_count} assigned=pass "
            "lowering=pass candidates={{[0-9]+}}\n"
            f"// CHECK: MATRIX_SHARD_OK matrix={MATRIX_RULES} "
            f"shard={index}/{count} rules={rule_plan.rule_count} "
            f"total_rules={rule_plan.total_rules} "
            f"domain_fp={rule_plan.domain_fingerprint} phases={RULE_PHASE}\n"
            f"// CHECK: MATRIX_SHARD_OK matrix={MATRIX_UNASSIGNED} "
            f"shard={index}/{count} rules={signature_plan.rule_count} "
            f"total_rules={signature_plan.total_rules} "
            f"domain_fp={signature_plan.domain_fingerprint} "
            f"phases={UNASSIGNED_PHASE}\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-count", type=int, default=64)
    parser.add_argument("--ods-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=VMI_NEW)
    args = parser.parse_args(argv)
    if args.shard_count < 1:
        raise SystemExit("shard count must be positive")
    executable, blocked = _load_registry(args.ods_json)
    representatives, candidates = _signature_map(executable)
    # The independent oracle enumerates 480 pre-existing keys plus the 96
    # registered compact group_broadcast keys (slots=0).  It fails on registry
    # drift, a missing compact scenario, or a filter regression; the count is
    # never derived from whatever the live selection happens to return.
    semantic_keys = checker.validate_semantic_key_set(executable)
    semantic_map = checker.semantic_key_map(executable)
    semantics = frozenset(semantic_map.values())
    compact = frozenset(key for key in semantic_keys
                        if key[0] == checker.SEMANTIC_GROUP_BROADCAST
                        and key[4] == 0)
    mask_splats = frozenset(key for key in semantic_keys
                           if key[0] == "pto.vmi.constant_mask" and len(key) == 5)
    baseline = semantic_keys - compact - mask_splats
    if len(semantics) != EXPECTED_SEMANTICS:
        raise SystemExit(
            f"complete semantic sample set has {len(semantics)} patterns, "
            f"expected {EXPECTED_SEMANTICS}")
    if len(compact) != EXPECTED_COMPACT_SEMANTICS:
        raise SystemExit(
            f"compact semantic key set has {len(compact)} keys, "
            f"expected {EXPECTED_COMPACT_SEMANTICS}")
    if len(baseline) != checker.EXPECTED_BASELINE_KEY_COUNT:
        raise SystemExit(
            f"baseline semantic key set has {len(baseline)} keys, "
            f"expected {checker.EXPECTED_BASELINE_KEY_COUNT}")
    rule_ids = sorted(rule.pattern for rule in executable)
    signature_ids = sorted(representatives)
    canonical_rules, rule_plans = matrix_shard.plan_all(
        MATRIX_RULES, rule_ids, args.shard_count, expected_count=EXPECTED_RULES)
    canonical_signatures, signature_plans = matrix_shard.plan_all(
        MATRIX_UNASSIGNED, signature_ids, args.shard_count,
        expected_count=EXPECTED_UNASSIGNED)
    out = args.out
    manifest_dir = out / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    rule_manifest = matrix_shard.manifest_dict(
        MATRIX_RULES, canonical_rules, rule_plans,
        phases=_fixed_phases(MATRIX_RULES, RULE_PHASE, RULE_SUBPHASES))
    rule_manifest["semantic_patterns"] = sorted(semantics)
    rule_manifest["semantic_keys"] = [
        {"key": list(key), "pattern": semantic_map[key]}
        for key in sorted(semantic_map)
    ]
    rule_manifest["semantic_key_counts"] = {
        "baseline": len(baseline),
        "compact_group_broadcast": len(compact),
        "mask_splat": len(mask_splats),
        "mask_splat_sha256": checker.semantic_keys_digest(mask_splats),
        "total": len(semantic_keys),
        "baseline_sha256": checker.EXPECTED_BASELINE_KEY_SHA256,
        "compact_sha256": checker.EXPECTED_COMPACT_KEY_SHA256,
        "original_sha256": checker.EXPECTED_ALL_KEY_SHA256,
        "total_sha256": checker.semantic_keys_digest(semantic_keys),
    }
    rule_manifest["excluded"] = {
        "rules": len(blocked),
        "tf32": sum(1 for rule in blocked if rule.results[0].element == "tf32"),
        "custom": sum(1 for rule in blocked
                      if rule.results[0].element.startswith("!pto.")),
        "contract": "blocked",
        "subset": "explicit",
    }
    _write_json(manifest_dir / f"{MATRIX_RULES}.json", rule_manifest)
    signature_manifest = matrix_shard.manifest_dict(
        MATRIX_UNASSIGNED, canonical_signatures, signature_plans,
        phases=_fixed_phases(MATRIX_UNASSIGNED, UNASSIGNED_PHASE,
                             UNASSIGNED_SUBPHASES))
    signature_manifest["representatives"] = representatives
    signature_manifest["candidate_patterns"] = candidates
    signature_manifest["rule_domain"] = {
        "matrix": MATRIX_RULES,
        "total_rules": len(canonical_rules),
        "rule_ids_sha256": matrix_shard.rule_ids_sha256(canonical_rules),
    }
    _write_json(manifest_dir / f"{MATRIX_UNASSIGNED}.json", signature_manifest)
    for index, (rule_plan, signature_plan) in enumerate(
            zip(rule_plans, signature_plans)):
        path = out / f"producer_rules.shard-{index:03d}-of-{args.shard_count:03d}.pto"
        path.write_text(lit_entry(index, args.shard_count,
                                  rule_plan, signature_plan))
    print(f"LIT_ENTRIES count={len(rule_plans)} dir={out}")
    print(f"DOMAIN rules={len(canonical_rules)} signatures={len(canonical_signatures)} "
          f"semantics={len(semantics)} baseline={len(baseline)} "
          f"compact={len(compact)} blocked={len(blocked)} "
          f"candidate_occurrences={sum(len(v) for v in candidates.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
