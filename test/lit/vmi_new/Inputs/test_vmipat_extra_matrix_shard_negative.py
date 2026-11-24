# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Formal fast negatives for the two extra-family v2 shard protocol.

Every rejection goes through the shipped product helpers: ``shard_record``
checks one phase record against an exact manifest shard plan, and
``matrix_shard.accept_merged`` checks the complete final-record set.  No
generator is imported, so this test is safe to run on every lit invocation.
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from pathlib import Path

import matrix_shard
import shard_record

FAMILIES = (
    "ensure_layout_graphs",
    "ensure_layout_strict_natural",
    "ensure_layout_strict_forced",
    "group_broadcast_load",
    "group_broadcast_load_unassigned",
)


def load_manifests(directory: Path) -> dict[str, dict]:
    manifests = {}
    for family in FAMILIES:
        manifests[family] = matrix_shard.load_manifest(directory / f"{family}.json")
    return manifests


def plan_for(manifest: dict, index: int = 0):
    return matrix_shard.plan_shard(
        manifest["matrix"], manifest["rule_ids"], index,
        manifest["shard_count"], expected_count=manifest["total_rules"])


def write_phase(path: Path, plan, phases, run_id: str) -> None:
    matrix_shard.write_record(path, plan, phases=phases, run_id=run_id)


def expect_reject(label: str, action, rejections: list[str]) -> None:
    try:
        action()
    except (SystemExit, matrix_shard.MatrixShardError):
        rejections.append(label)
        return
    raise AssertionError(f"negative case was accepted: {label}")


def final_record(manifest: dict, plan, run_id: str) -> dict:
    phases = matrix_shard.manifest_phases(manifest)
    if not phases:
        raise AssertionError(f"{manifest['matrix']} has no phase contract")
    rule_digest = plan.as_dict()["rule_ids_sha256"]
    phase_records = [{
        "schema": matrix_shard.RECORD_SCHEMA,
        "status": "pass",
        "phase": label,
        "phases": list(subphases),
        "rule_ids_sha256": rule_digest,
        "sha256": "0" * 64,
    } for label, subphases in phases.items()]
    payload = plan.as_dict(status="pass")
    payload.update(phases=list(phases), run_id=run_id, phase_records=phase_records)
    return payload


def merged_records(manifest: dict, run_id: str) -> list[dict]:
    return [final_record(manifest, plan_for(manifest, index), run_id)
            for index in range(manifest["shard_count"])]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_dir", type=Path)
    args = parser.parse_args()
    manifests = load_manifests(args.manifest_dir)
    rejections: list[str] = []
    positives: list[str] = []
    run_id = "native884-negative-current"
    stale = "native884-negative-stale"

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for family, manifest in manifests.items():
            plan = plan_for(manifest)
            phases = matrix_shard.manifest_phases(manifest)
            label = next(iter(phases))
            record = root / f"{family}.json"
            write_phase(record, plan, phases[label], run_id)
            shard_record.verify_record(plan, record, phases[label], label=label,
                                       run_id=run_id, require_run_id=True)
            positives.append(f"{family}:phase")
            expect_reject(
                f"{family}:stale-run",
                lambda plan=plan, record=record, label=label, phases=phases:
                shard_record.verify_record(plan, record, phases[label], label=label,
                                           run_id=stale, require_run_id=True),
                rejections)
            expect_reject(
                f"{family}:wrong-subphase",
                lambda plan=plan, record=record, label=label:
                shard_record.verify_record(plan, record, ("not-this-phase",), label=label,
                                           run_id=run_id, require_run_id=True),
                rejections)
            mutated = json.loads(record.read_text())
            mutated["rule_ids_sha256"] = "f" * 64
            bad_digest = root / f"{family}.bad-digest.json"
            bad_digest.write_text(json.dumps(mutated))
            expect_reject(
                f"{family}:wrong-digest",
                lambda plan=plan, path=bad_digest, label=label, phases=phases:
                shard_record.verify_record(plan, path, phases[label], label=label,
                                           run_id=run_id, require_run_id=True),
                rejections)
            substituted = json.loads(record.read_text())
            substituted["rule_ids"] = [f"substituted-{index}" for index in
                                       range(len(substituted["rule_ids"]))]
            same_count = root / f"{family}.same-count.json"
            same_count.write_text(json.dumps(substituted))
            expect_reject(
                f"{family}:equal-count-substitution",
                lambda plan=plan, path=same_count, label=label, phases=phases:
                shard_record.verify_record(plan, path, phases[label], label=label,
                                           run_id=run_id, require_run_id=True),
                rejections)

        merge_manifest = manifests["group_broadcast_load_unassigned"]
        records = merged_records(merge_manifest, run_id)
        summary = matrix_shard.accept_merged(merge_manifest, copy.deepcopy(records),
                                             expected_run_id=run_id)
        positive = f"{merge_manifest['matrix']}:merged:{summary['shards']}"
        positives.append(positive)
        expect_reject("merged:missing-shard",
                      lambda: matrix_shard.accept_merged(
                          merge_manifest, copy.deepcopy(records[:-1]),
                          expected_run_id=run_id), rejections)
        duplicate = copy.deepcopy(records)
        duplicate.append(copy.deepcopy(duplicate[0]))
        expect_reject("merged:duplicate-shard",
                      lambda: matrix_shard.accept_merged(
                          merge_manifest, duplicate, expected_run_id=run_id), rejections)
        different = copy.deepcopy(records)
        different[0]["domain_fingerprint"] = "0" * 64
        expect_reject("merged:different-domain",
                      lambda: matrix_shard.accept_merged(
                          merge_manifest, different, expected_run_id=run_id), rejections)
        stale_records = merged_records(merge_manifest, stale)
        expect_reject("merged:stale-run",
                      lambda: matrix_shard.accept_merged(
                          merge_manifest, stale_records, expected_run_id=run_id), rejections)
        relabelled = copy.deepcopy(records)
        relabelled[0]["phases"] = ["wrong-phase"]
        expect_reject("merged:wrong-phase",
                      lambda: matrix_shard.accept_merged(
                          merge_manifest, relabelled, expected_run_id=run_id), rejections)
        bad_final_digest = copy.deepcopy(records)
        bad_final_digest[0]["rule_ids_sha256"] = "1" * 64
        expect_reject("merged:wrong-digest",
                      lambda: matrix_shard.accept_merged(
                          merge_manifest, bad_final_digest, expected_run_id=run_id), rejections)

    print(f"EXTRA_MATRIX_SHARD_NEGATIVE_OK families={len(manifests)} "
          f"positives={len(positives)} rejections={len(rejections)} "
          f"cases={','.join(rejections)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
