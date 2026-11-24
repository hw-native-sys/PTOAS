# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Negative controls for strict phase-record and merge acceptance."""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

import matrix_shard
import shard_record

RUN = "run-2026-11-17T00:00:00Z"

PHASES = {
    "group_store_exact_graphs": ("exact",),
    "group_packed_store": ("graphs", "roots-strict", "roots-default"),
    "group_load_dense": ("roots",),
}


def _plan(matrix, count=2, shard_count=2):
    ids = [f"{matrix}-rule-{index:03d}" for index in range(11)]
    canonical, plans = matrix_shard.plan_all(matrix, ids, shard_count)
    manifest = matrix_shard.manifest_dict(matrix, canonical, plans)
    return plans[count], manifest


def _namespace(manifest_path, plan, records, out, *, run_id=RUN,
               require_run_id=True):
    return argparse.Namespace(
        manifest=manifest_path, matrix=plan.matrix,
        shard_index=plan.shard_index, shard_count=plan.shard_count,
        phase_records=records, out=out, run_id=run_id,
        require_run_id=require_run_id)


class PhaseRecordWriteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        os.environ.pop("PTOAS_LIT_RUN_ID", None)
        ids = [f"packed-rule-{index:03d}" for index in range(11)]
        canonical, plans = matrix_shard.plan_all("group_packed_store", ids, 2)
        self.manifest = matrix_shard.manifest_dict(
            "group_packed_store", canonical, plans)
        self.manifest_path = self.root / "manifest.json"
        matrix_shard.write_json(self.manifest_path, self.manifest)
        self.plan = plans[0]
        self.records = {}
        for label, subphases in matrix_shard.FAMILY_PHASES["group_packed_store"].items():
            path = self.root / f"{label}.json"
            matrix_shard.write_record(path, self.plan, phases=subphases,
                                      run_id=RUN)
            self.records[label] = path
        self.specs = [f"{label}={path}" for label, path in self.records.items()]
        self.out = self.root / "final.json"

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, specs=None, **overrides):
        args = _namespace(self.manifest_path, self.plan,
                          self.specs if specs is None else specs, self.out,
                          **overrides)
        return shard_record.write_record(args)

    def test_exact_phase_set_is_required(self):
        with self.assertRaisesRegex(SystemExit, "at least one --phase-record"):
            self._run([])

    def test_duplicate_label_rejected(self):
        with self.assertRaisesRegex(SystemExit, "duplicate phase label"):
            self._run(self.specs + [self.specs[0]])

    def test_missing_label_rejected(self):
        with self.assertRaisesRegex(SystemExit, "missing \\['roots-default'\\]"):
            self._run(self.specs[:-1])

    def test_extra_label_rejected(self):
        extra = self.root / "extra.json"
        matrix_shard.write_record(extra, self.plan, phases=("extra",), run_id=RUN)
        with self.assertRaisesRegex(SystemExit, "extra \\['extra'\\]"):
            self._run(self.specs + [f"extra={extra}"])

    def test_reordered_labels_rejected(self):
        with self.assertRaisesRegex(SystemExit, "expected .*roots-strict"):
            self._run([self.specs[1], self.specs[0], self.specs[2]])

    def test_mislabeled_phase_rejected(self):
        with self.assertRaisesRegex(SystemExit, "phases .* != .*roots-strict"):
            self._run([f"graphs={self.records['graphs']}",
                       f"roots-strict={self.records['graphs']}",
                       f"roots-default={self.records['roots-default']}"])

    def test_stale_phase_run_rejected(self):
        stale = self.root / "stale.json"
        matrix_shard.write_record(stale, self.plan, phases=("roots-strict",),
                                  run_id="old-run")
        with self.assertRaisesRegex(SystemExit, "stale record"):
            self._run([self.specs[0], f"roots-strict={stale}", self.specs[2]])

    def test_missing_run_id_rejected(self):
        with self.assertRaisesRegex(SystemExit, "requires a fresh run id"):
            self._run(run_id=None, require_run_id=True)

    def test_failed_phase_record_rejected(self):
        failed = self.root / "failed.json"
        payload = json.loads(self.records["roots-strict"].read_text())
        payload["status"] = "fail"
        failed.write_text(json.dumps(payload))
        with self.assertRaisesRegex(SystemExit, "status 'fail'"):
            self._run([self.specs[0], f"roots-strict={failed}", self.specs[2]])

    def test_bad_schema_rejected(self):
        bad = self.root / "bad-schema.json"
        payload = json.loads(self.records["roots-strict"].read_text())
        payload["schema"] = "wrong"
        bad.write_text(json.dumps(payload))
        with self.assertRaisesRegex(SystemExit, "schema 'wrong'"):
            self._run([self.specs[0], f"roots-strict={bad}", self.specs[2]])

    def test_arbitrary_subphases_rejected(self):
        bad = self.root / "bad-phases.json"
        matrix_shard.write_record(bad, self.plan, phases=("arbitrary",),
                                  run_id=RUN)
        with self.assertRaisesRegex(SystemExit, "phases \\['arbitrary'\\]"):
            self._run([self.specs[0], f"roots-strict={bad}", self.specs[2]])

    def test_valid_write_records_exact_phases(self):
        self.assertEqual(self._run(), 0)
        final = json.loads(self.out.read_text())
        self.assertEqual(final["schema"], matrix_shard.RECORD_SCHEMA)
        self.assertEqual(final["status"], "pass")
        self.assertEqual(final["run_id"], RUN)
        self.assertEqual(final["phases"], ["graphs", "roots-strict", "roots-default"])
        self.assertEqual([item["phase"] for item in final["phase_records"]],
                         ["graphs", "roots-strict", "roots-default"])
        self.assertEqual(final["phase_records"][1]["phases"], ["roots-strict"])

    def test_accept_requires_all_shards_and_same_run(self):
        canon, plans = matrix_shard.plan_all(
            "group_packed_store", self.manifest["rule_ids"], 2)
        records = []
        for plan in plans:
            path = self.root / f"final-{plan.shard_index}.json"
            record_specs = []
            for label, subphases in matrix_shard.FAMILY_PHASES["group_packed_store"].items():
                phase = self.root / f"{plan.shard_index}-{label}.json"
                matrix_shard.write_record(phase, plan, phases=subphases,
                                          run_id=RUN)
                record_specs.append(f"{label}={phase}")
            args = _namespace(self.manifest_path, plan, record_specs, path)
            self.assertEqual(shard_record.write_record(args), 0)
            records.append(json.loads(path.read_text()))
        summary = matrix_shard.accept_merged(self.manifest, records,
                                             expected_run_id=RUN)
        self.assertEqual(summary["rules"], 11)
        with self.assertRaisesRegex(matrix_shard.MatrixShardError, "missing 1 shard"):
            matrix_shard.accept_merged(self.manifest, records[:-1],
                                       expected_run_id=RUN)
        stale = copy.deepcopy(records)
        stale[0]["run_id"] = "old-run"
        with self.assertRaisesRegex(matrix_shard.MatrixShardError, "run_id"):
            matrix_shard.accept_merged(self.manifest, stale, expected_run_id=RUN)


class ManifestPhaseContractTest(unittest.TestCase):
    def test_manifest_has_exact_phase_set(self):
        plan, manifest = _plan("group_store_exact_graphs", count=0)
        self.assertEqual(manifest["phases"], {"exact": ["semantics", "physical", "roots"]})
        self.assertEqual(manifest["shards"][0]["phases"], ["exact"])
        self.assertEqual(matrix_shard.verify_manifest(manifest)[0], tuple(manifest["rule_ids"]))

    def test_group_load_dense_phase_contract(self):
        plan, manifest = _plan("group_load_dense", count=0)
        self.assertEqual(
            manifest["phases"],
            {"roots": ["semantics", "physical", "forced", "natural", "envelope"]})
        self.assertEqual(manifest["shards"][0]["phases"], ["roots"])
        self.assertEqual(matrix_shard.verify_manifest(manifest)[0],
                         tuple(manifest["rule_ids"]))

    def test_group_load_dense_missing_and_stale_records_rejected(self):
        plan, manifest = _plan("group_load_dense", count=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            phase = root / "roots.json"
            matrix_shard.write_record(
                phase, plan, phases=("semantics", "physical", "forced",
                                     "natural", "envelope"), run_id=RUN)
            output = root / "final.json"
            args = _namespace(root / "manifest.json", plan, [], output)
            args.manifest.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(SystemExit, "at least one --phase-record"):
                shard_record.write_record(args)
            args.phase_records = [f"roots={phase}"]
            stale = json.loads(phase.read_text())
            stale["run_id"] = "old-run"
            phase.write_text(json.dumps(stale))
            with self.assertRaisesRegex(SystemExit, "stale record"):
                shard_record.write_record(args)

    def test_missing_phase_contract_rejected(self):
        _, manifest = _plan("group_store_exact_graphs", count=0)
        broken = copy.deepcopy(manifest)
        del broken["phases"]
        with self.assertRaisesRegex(matrix_shard.MatrixShardError, "phase set"):
            matrix_shard.verify_manifest(broken)

    def test_extra_phase_contract_rejected(self):
        _, manifest = _plan("group_store_exact_graphs", count=0)
        broken = copy.deepcopy(manifest)
        broken["phases"]["extra"] = ["extra"]
        with self.assertRaisesRegex(matrix_shard.MatrixShardError, "phase set"):
            matrix_shard.verify_manifest(broken)

    def test_shard_phase_labels_rejected(self):
        _, manifest = _plan("group_store_exact_graphs", count=0)
        broken = copy.deepcopy(manifest)
        broken["shards"][0]["phases"] = ["wrong"]
        with self.assertRaisesRegex(matrix_shard.MatrixShardError, "phases"):
            matrix_shard.verify_manifest(broken)

    def test_record_without_phases_rejected(self):
        plan, _ = _plan("group_store_exact_graphs", count=0)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                        "at least one phase"):
                matrix_shard.write_record(Path(directory) / "record.json", plan)
            with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                        "status must be 'pass'"):
                matrix_shard.write_record(Path(directory) / "fail.json", plan,
                                          status="fail", phases=("exact",))


class GroupLoadDenseManifestTest(unittest.TestCase):
    def test_real_manifest_and_missing_stale_controls(self):
        path = (Path(__file__).resolve().parent.parent / "manifests" /
                "group_load_dense.json")
        manifest = matrix_shard.load_manifest(path)
        self.assertEqual(manifest["matrix"], "group_load_dense")
        self.assertEqual(manifest["shard_count"], 64)
        self.assertEqual(manifest["total_rules"], 16320)
        self.assertEqual(len(manifest["rule_ids"]), 16320)
        self.assertEqual(manifest["phases"],
                         {"roots": ["semantics", "physical", "forced",
                                    "natural", "envelope"]})
        self.assertEqual([shard["rule_count"] for shard in manifest["shards"]],
                         [255] * 64)
        plan = matrix_shard.plan_shard(
            "group_load_dense", manifest["rule_ids"], 0, 64,
            expected_count=16320)
        record = plan.as_dict(status="pass")
        record["run_id"] = "fresh-run"
        with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                    "missing 63 shard"):
            matrix_shard.accept_merged(manifest, [record],
                                       expected_run_id="fresh-run")
        stale = copy.deepcopy(record)
        stale["run_id"] = "old-run"
        with self.assertRaisesRegex(matrix_shard.MatrixShardError, "run_id"):
            matrix_shard.accept_merged(manifest, [stale],
                                       expected_run_id="fresh-run")


if __name__ == "__main__":
    unittest.main(verbosity=2)
