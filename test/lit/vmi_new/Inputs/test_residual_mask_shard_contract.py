# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fast controls for the complete residual ensure-mask shard manifest.

The shard runs themselves are accepted by the shipped ``shard_record.py`` and
``matrix_shard.py`` helpers.  This file never invokes the native tool; it proves
the independent expected domain, the exact 64-way partition, and the
missing/duplicate/relabelled/stale/same-count-replacement
rejection gates on the shipped manifest.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _parent in HERE.parents:
    _inputs = _parent / "test/lit/vmi_new/Inputs"
    if (_parent / "tools/vmipat-gen/patterns").is_dir() and _inputs.is_dir():
        if str(_inputs) not in sys.path:
            sys.path.append(str(_inputs))
        break

import matrix_shard  # noqa: E402
import shard_record  # noqa: E402
import residual_mask_shard  # noqa: E402
import check_vmipat_residual_masks as checker  # noqa: E402

MANIFEST = HERE.parent / "manifests" / f"{residual_mask_shard.MATRIX}.json"
RUN = "residual-mask-contract-run"
EXPECTED_CANDIDATES = 23556
EXPECTED_SEMANTICS = 47112
EXPECTED_SHARDS = 64
COMPACT_GROUP_SIGNATURES = 3648
COMPACT_SIDE_PER_STRIDE = 960
EXPECTED_PHASES = {
    "graph": ("domain", "semantics", "physical"),
    "strict": ("domain", "semantics", "physical",
               "direct-strict", "assigned-strict"),
    "default": ("domain", "semantics", "physical",
                "direct-default", "assigned-default"),
}


def _compact(layout) -> bool:
    return (layout[0] == "num_groups" and layout[3] == 0
            and layout[2] in (2, 4))


def _phase_record(plan, label: str, phases) -> dict:
    record = plan.as_dict(status="pass")
    record["phases"] = list(phases)
    record["run_id"] = RUN
    return record


def _final_record(plan, phases) -> dict:
    record = plan.as_dict(status="pass")
    record["phases"] = list(phases)
    record["run_id"] = RUN
    record["phase_records"] = [
        {
            "schema": matrix_shard.RECORD_SCHEMA,
            "status": "pass",
            "phase": label,
            "phases": list(phases[label]),
            "rule_ids_sha256": record["rule_ids_sha256"],
            "sha256": "synthetic",
        }
        for label in phases
    ]
    return record


class ResidualDomainTest(unittest.TestCase):
    """Prove the independent finite domain, not the generator's own count."""

    @classmethod
    def setUpClass(cls):
        cls.expected = checker.expected_signatures()

    def test_expected_candidate_and_semantic_counts(self):
        self.assertEqual(len(self.expected), EXPECTED_CANDIDATES)
        self.assertEqual(2 * len(self.expected), EXPECTED_SEMANTICS)
        self.assertEqual(len(self.expected), len(set(self.expected)))

    def test_compact_group_stride2_and_stride4_are_present(self):
        sources = {stride: [signature for signature in self.expected
                            if _compact(signature[2][1])
                            and signature[2][1][2] == stride]
                   for stride in (2, 4)}
        results = {stride: [signature for signature in self.expected
                            if _compact(signature[3][1])
                            and signature[3][1][2] == stride]
                   for stride in (2, 4)}
        for stride in (2, 4):
            self.assertEqual(len(sources[stride]), COMPACT_SIDE_PER_STRIDE)
            self.assertEqual(len(results[stride]), COMPACT_SIDE_PER_STRIDE)
        compact = [signature for signature in self.expected
                   if _compact(signature[2][1]) or _compact(signature[3][1])]
        self.assertEqual(len(compact), COMPACT_GROUP_SIGNATURES)

    def test_duplicate_domain_is_rejected(self):
        ids = [signature_id for signature_id in
               json.loads(MANIFEST.read_text())["rule_ids"]]
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.validate_domain(ids[:-1] + [ids[0]], EXPECTED_CANDIDATES)


class ResidualManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = matrix_shard.load_manifest(MANIFEST)
        cls.phases = matrix_shard.manifest_phases(cls.manifest)
        cls.canonical, cls.plans = matrix_shard.plan_all(
            residual_mask_shard.MATRIX, cls.manifest["rule_ids"],
            EXPECTED_SHARDS, expected_count=EXPECTED_CANDIDATES)

    def test_manifest_identity(self):
        manifest = self.manifest
        self.assertEqual(manifest["matrix"], residual_mask_shard.MATRIX)
        self.assertEqual(manifest["shard_count"], EXPECTED_SHARDS)
        self.assertEqual(manifest["total_rules"], EXPECTED_CANDIDATES)
        self.assertEqual(len(manifest["rule_ids"]), EXPECTED_CANDIDATES)
        self.assertEqual(len(set(manifest["rule_ids"])), EXPECTED_CANDIDATES)
        self.assertEqual(manifest["rule_ids"], sorted(manifest["rule_ids"]))
        self.assertEqual(
            manifest["rule_ids_sha256"],
            matrix_shard.rule_ids_sha256(manifest["rule_ids"]))
        self.assertEqual(self.phases, {
            label: tuple(subphases)
            for label, subphases in residual_mask_shard.PHASES.items()})

    def test_shard_partition_is_complete_and_disjoint(self):
        covered = []
        for index, (shard, plan) in enumerate(zip(self.manifest["shards"],
                                                  self.plans)):
            self.assertEqual(shard["shard_index"], index)
            self.assertEqual(list(plan.rule_ids), shard["rule_ids"])
            self.assertEqual(
                matrix_shard.rule_ids_sha256(plan.rule_ids),
                shard["rule_ids_sha256"])
            self.assertEqual(shard["rule_count"], plan.rule_count)
            self.assertEqual(shard["total_rules"], EXPECTED_CANDIDATES)
            self.assertEqual(shard["phases"], list(self.phases))
            covered.extend(shard["rule_ids"])
        self.assertEqual(covered, list(self.manifest["rule_ids"]))
        self.assertEqual(len(covered), len(set(covered)))
        self.assertEqual(set(covered), set(self.manifest["rule_ids"]))

    def test_manifest_missing_rule_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["rule_ids"] = manifest["rule_ids"][:-1]
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.verify_manifest(manifest)

    def test_manifest_duplicate_rule_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["rule_ids"][1] = manifest["rule_ids"][0]
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.verify_manifest(manifest)

    def test_manifest_same_count_substitution_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["rule_ids"][0] = "substituted_rule_id"
        self.assertEqual(len(set(manifest["rule_ids"])),
                         len(manifest["rule_ids"]))
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.verify_manifest(manifest)



class ResidualFamilyPhaseContractTest(unittest.TestCase):
    """Negative controls for the fixed public FAMILY_PHASES contract.

    The parent's reproduction deleted ``default`` from the real manifest and
    from all 64 shard phase lists.  Without a fixed family entry,
    ``manifest_phases`` trusted that declaration and accepted the manifest.
    These controls require ``load_manifest`` (not just ``verify_manifest``) to
    reject a missing/relabelled phase before any record can be accepted.
    """

    @classmethod
    def setUpClass(cls):
        cls.manifest = matrix_shard.load_manifest(MANIFEST)

    def _assert_load_rejected(self, manifest, pattern: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(matrix_shard.MatrixShardError, pattern):
                matrix_shard.load_manifest(path)

    def test_public_family_contract_is_exact(self):
        self.assertIn(residual_mask_shard.MATRIX, matrix_shard.FAMILY_PHASES)
        family = matrix_shard.family_phases(residual_mask_shard.MATRIX)
        self.assertEqual(family, EXPECTED_PHASES)
        self.assertEqual(residual_mask_shard.PHASES, EXPECTED_PHASES)
        self.assertEqual(list(residual_mask_shard.PHASES),
                         ["graph", "strict", "default"])
        self.assertEqual(matrix_shard.manifest_phases(self.manifest),
                         EXPECTED_PHASES)
        # family_phases returns a copy, so callers cannot mutate the contract.
        family["graph"] = ("relabelled",)
        self.assertEqual(
            matrix_shard.FAMILY_PHASES[residual_mask_shard.MATRIX]["graph"],
            EXPECTED_PHASES["graph"])

    def test_deleted_default_and_all_shard_default_labels_are_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        del manifest["phases"]["default"]
        for shard in manifest["shards"]:
            self.assertIn("default", shard["phases"])
            shard["phases"] = [label for label in shard["phases"]
                               if label != "default"]
        self.assertEqual(len(manifest["shards"]), EXPECTED_SHARDS)
        self.assertTrue(all("default" not in shard["phases"]
                            for shard in manifest["shards"]))
        self._assert_load_rejected(manifest, "phase set")

    def test_strict_subchecks_replaced_with_default_are_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["phases"]["strict"] = list(EXPECTED_PHASES["default"])
        self.assertNotEqual(manifest["phases"]["strict"],
                            list(EXPECTED_PHASES["strict"]))
        self._assert_load_rejected(manifest, "phase set")

    def test_shard_phase_label_desync_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["shards"][0]["phases"] = ["graph", "strict"]
        self._assert_load_rejected(manifest, "shard 0 phases")


class ResidualRecordNegativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = matrix_shard.load_manifest(MANIFEST)
        cls.phases = matrix_shard.manifest_phases(cls.manifest)
        cls.canonical, cls.plans = matrix_shard.plan_all(
            residual_mask_shard.MATRIX, cls.manifest["rule_ids"],
            EXPECTED_SHARDS, expected_count=EXPECTED_CANDIDATES)
        cls.records = [_final_record(plan, cls.phases) for plan in cls.plans]
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def _verify(self, record, label="graph"):
        path = self.directory / f"{label}.json"
        path.write_text(json.dumps(record))
        shard_record.verify_record(
            self.plans[record["shard_index"]], path,
            self.phases[label], label=label, run_id=RUN)

    def test_valid_phase_record_is_accepted(self):
        self._verify(_phase_record(self.plans[0], "graph",
                                   self.phases["graph"]))

    def test_strict_record_cannot_fill_default_phase(self):
        record = _phase_record(self.plans[0], "strict", self.phases["strict"])
        path = self.directory / "strict-as-default.json"
        path.write_text(json.dumps(record))
        with self.assertRaises(SystemExit):
            shard_record.verify_record(
                self.plans[0], path, self.phases["default"],
                label="default", run_id=RUN)

    def test_stale_run_id_is_rejected(self):
        record = _phase_record(self.plans[0], "graph", self.phases["graph"])
        record["run_id"] = "stale-run"
        with self.assertRaises(SystemExit):
            self._verify(record)

    def test_wrong_subphase_is_rejected(self):
        record = _phase_record(self.plans[0], "graph", ["domain"])
        with self.assertRaises(SystemExit):
            self._verify(record)

    def test_wrong_rule_digest_is_rejected(self):
        record = _phase_record(self.plans[0], "graph", self.phases["graph"])
        record["rule_ids_sha256"] = "0" * 64
        with self.assertRaises(SystemExit):
            self._verify(record)

    def test_same_count_rule_substitution_is_rejected(self):
        record = _phase_record(self.plans[0], "graph", self.phases["graph"])
        replacement = self.plans[1].rule_ids[0]
        self.assertNotIn(replacement, record["rule_ids"])
        record["rule_ids"] = [replacement] + record["rule_ids"][1:]
        self.assertEqual(len(record["rule_ids"]), record["rule_count"])
        with self.assertRaises(SystemExit):
            self._verify(record)

    def test_valid_merged_records_are_accepted(self):
        summary = matrix_shard.accept_merged(
            self.manifest, self.records, expected_run_id=RUN)
        self.assertEqual(summary["rules"], EXPECTED_CANDIDATES)
        self.assertEqual(summary["shards"], EXPECTED_SHARDS)

    def test_missing_shard_is_rejected(self):
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.accept_merged(
                self.manifest, self.records[1:], expected_run_id=RUN)

    def test_duplicate_shard_is_rejected(self):
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.accept_merged(
                self.manifest, self.records + [copy.deepcopy(self.records[0])],
                expected_run_id=RUN)

    def test_different_domain_fingerprint_is_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]["domain_fingerprint"] = "0" * 64
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.accept_merged(self.manifest, records,
                                       expected_run_id=RUN)

    def test_stale_merged_run_id_is_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]["run_id"] = "stale-run"
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.accept_merged(self.manifest, records,
                                       expected_run_id=RUN)

    def test_relabelled_merged_phase_is_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]["phases"] = list(self.phases)[:-1]
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.accept_merged(self.manifest, records,
                                       expected_run_id=RUN)

    def test_phase_record_set_mismatch_is_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]["phase_records"] = records[0]["phase_records"][:-1]
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.accept_merged(self.manifest, records,
                                       expected_run_id=RUN)

    def test_same_count_merged_substitution_is_rejected(self):
        records = copy.deepcopy(self.records)
        replacement = self.plans[1].rule_ids[0]
        records[0]["rule_ids"] = ([replacement]
                                  + records[0]["rule_ids"][1:])
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.accept_merged(self.manifest, records,
                                       expected_run_id=RUN)

    def test_wrong_matrix_is_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]["matrix"] = "other_matrix"
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.accept_merged(self.manifest, records,
                                       expected_run_id=RUN)


if __name__ == "__main__":
    unittest.main()
