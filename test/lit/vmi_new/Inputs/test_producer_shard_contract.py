# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fast controls for the complete producer shard manifests and records.

These tests never invoke the native tool.  They load the product manifests,
prove the exact 60531/931 domains are fully partitioned, and exercise the same
record/merge gates the lit shards use with missing, duplicate, mislabeled,
stale, and same-count-replacement records.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
VMI_NEW = HERE.parent
for _parent in HERE.parents:
    _inputs = _parent / "test/lit/vmi_new/Inputs"
    _generator = _parent / "tools/vmipat-gen"
    if _generator.joinpath("patterns").is_dir() and _inputs.is_dir():
        for _path in (str(_inputs), str(_generator)):
            if _path not in sys.path:
                sys.path.append(_path)
        break

import check_producer_shard as producer_adapter
import check_vmipat_producers as checker
import matrix_shard
import shard_record
MANIFESTS = VMI_NEW / "manifests"
RULE_MANIFEST = MANIFESTS / "producer_rules.json"
UNASSIGNED_MANIFEST = MANIFESTS / "producer_unassigned.json"
RUN = "producer-shard-fast-run"
EXPECTED_RULES = 60531
EXPECTED_SIGNATURES = 931
# The independent oracle is 480 pre-existing keys plus the 96 registered
# compact group_broadcast keys (slots=0): 4 elements x 3 counts x 2 groups
# x 2 source strides x 2 result families.  The historical 501 monolith count
# is not a passing condition; this patch extends the missing compact coverage.
EXPECTED_SEMANTICS = 702
EXPECTED_BASELINE_SEMANTICS = 480
EXPECTED_COMPACT_SEMANTICS = 96
SEMANTIC_ELEMENTS = ("i8", "f16", "f32", "!pto.hif8")
SEMANTIC_COUNTS = (8, 64, 256)
COMPACT_PATTERN = re.compile(
    r"^group_broadcast_(?P<element>[a-z0-9]+)_g(?P<groups>[0-9]+)"
    r"s(?P<slots>[0-9]+)ls(?P<stride>[0-9]+)_to_"
    r"(?P<family>[a-z0-9]+)_(?P<count>[0-9]+)$")
SHARD_COUNT = 64


def _expected_compact_keys() -> set[tuple]:
    return {
        ("pto.vmi.group_broadcast", element, count, groups, 0, stride, family)
        for element in SEMANTIC_ELEMENTS
        for count in SEMANTIC_COUNTS
        for groups in (1, 8)
        for stride in (1, 4)
        for family in ("c", "d2")
    }


def _fast_records(manifest: dict, plans, *, run_id: str = RUN) -> list[dict]:
    """Build valid final records without repeating full-domain validation."""
    phases = matrix_shard.manifest_phases(manifest)
    if phases is None:
        raise AssertionError(f"{matrix} manifest has no phase contract")
    records = []
    for plan in plans:
        base = plan.as_dict(status="pass")
        phase_records = []
        for label, subphases in phases.items():
            phase_records.append({
                "schema": matrix_shard.RECORD_SCHEMA,
                "status": "pass",
                "phase": label,
                "phases": list(subphases),
                "rule_ids_sha256": base["rule_ids_sha256"],
                "sha256": "",
            })
        record = dict(base)
        record["phases"] = list(phases)
        record["run_id"] = run_id
        record["phase_records"] = phase_records
        records.append(record)
    return records


class ProducerManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rule_manifest = matrix_shard.load_manifest(RULE_MANIFEST)
        cls.signature_manifest = matrix_shard.load_manifest(UNASSIGNED_MANIFEST)

    def test_rule_manifest_is_exact(self):
        manifest = self.rule_manifest
        self.assertEqual(manifest["matrix"], "producer_rules")
        self.assertEqual(manifest["total_rules"], EXPECTED_RULES)
        self.assertEqual(manifest["shard_count"], SHARD_COUNT)
        self.assertEqual(len(manifest["rule_ids"]), EXPECTED_RULES)
        self.assertEqual(
            manifest["phases"],
            {"strict": ["physical", "direct", "assigned", "lowered"]})
        self.assertEqual(len(manifest["semantic_patterns"]),
                         EXPECTED_SEMANTICS)
        self.assertTrue(set(manifest["semantic_patterns"])
                        <= set(manifest["rule_ids"]))
        self.assertEqual(
            manifest["excluded"],
            {"rules": 791, "tf32": 113, "custom": 678,
             "contract": "blocked", "subset": "explicit"})
        self.assertEqual(
            manifest["semantic_key_counts"],
            {"baseline": EXPECTED_BASELINE_SEMANTICS,
             "compact_group_broadcast": EXPECTED_COMPACT_SEMANTICS,
             "mask_splat": 126,
             "total": EXPECTED_SEMANTICS,
             "baseline_sha256": (
                 "af933ec75c2bdf4e05be8bb8cad59ff68365ac917ee7d6a246189b675bd3e18a"),
             "compact_sha256": (
                 "c163fe38d578f9a58d63e3a93268bcfc5e9e58cebdab551346ed5ca357a9616b"),
             "mask_splat_sha256": (
                 "d9ece7d380c38bec09b79250c722ac34e73295839d00d224b518e2cf67d219e4"),
             "total_sha256": (
                 "d0c66b8208f7a659da9e2011f7202b581b555621af7d544d5c29849e02de6fa8"),
             "original_sha256": (
                 "2905b01203e5797d40bb963ee3d0feee628ae2da2132aa1f5b313da311e7f120")})

    def test_semantic_keys_are_exact_independent_set(self):
        entries = self.rule_manifest["semantic_keys"]
        self.assertEqual(len(entries), EXPECTED_SEMANTICS)
        by_key = {}
        for entry in entries:
            key = tuple(entry["key"])
            self.assertNotIn(key, by_key)
            by_key[key] = entry["pattern"]
        compact = {key: pattern for key, pattern in by_key.items()
                   if key[0] == "pto.vmi.group_broadcast" and key[4] == 0}
        splats = {key for key in by_key
                  if key[0] == "pto.vmi.constant_mask" and len(key) == 5}
        generic = {key for key in by_key
                   if key[0] == "pto.vmi.constant_mask" and len(key) == 4}
        self.assertEqual(splats, {key + ("splat",) for key in generic})
        self.assertEqual(len(splats), 126)
        baseline = set(by_key) - set(compact) - splats
        self.assertEqual(len(baseline), EXPECTED_BASELINE_SEMANTICS)
        self.assertEqual(len(compact), EXPECTED_COMPACT_SEMANTICS)
        self.assertEqual(set(compact), _expected_compact_keys())
        counts = {}
        for key in baseline:
            counts[key[0]] = counts.get(key[0], 0) + 1
        self.assertEqual(counts, {
            "pto.vmi.constant": 108,
            "pto.vmi.group_broadcast": 192,
            "pto.vmi.create_group_mask": 36,
            "pto.vmi.constant_mask": 126,
            "pto.vmi.active_prefix_index": 18,
        })
        # The stored pattern must encode the exact key axes.  This protects
        # against pairing a compact key with an unrelated representative.
        for key, pattern in compact.items():
            match = COMPACT_PATTERN.match(pattern)
            self.assertIsNotNone(match, pattern)
            self.assertEqual(key[1].removeprefix("!pto."),
                             match.group("element"))
            self.assertEqual(key[2], int(match.group("count")))
            self.assertEqual(key[3], int(match.group("groups")))
            self.assertEqual(key[4], int(match.group("slots")))
            self.assertEqual(key[5], int(match.group("stride")))
            self.assertEqual(key[6], match.group("family"))

    def test_semantic_key_patterns_are_the_manifest_patterns(self):
        patterns = {entry["pattern"]
                    for entry in self.rule_manifest["semantic_keys"]}
        self.assertEqual(patterns,
                         set(self.rule_manifest["semantic_patterns"]))
        self.assertTrue(patterns <= set(self.rule_manifest["rule_ids"]))

    def test_semantic_oracle_accepts_exact_and_rejects_compact_loss(self):
        keys = {tuple(entry["key"])
                for entry in self.rule_manifest["semantic_keys"]}
        self.assertEqual(checker.validate_semantic_keys(keys), keys)
        compact = sorted(key for key in keys
                         if key[0] == "pto.vmi.group_broadcast" and key[4] == 0)
        self.assertEqual(len(compact), EXPECTED_COMPACT_SEMANTICS)
        with self.assertRaisesRegex(ValueError,
                                    "compact semantic key set differs"):
            checker.validate_semantic_keys(keys - {compact[0]})
        # Same count, wrong compact representative: swapping a compact key
        # for a duplicate baseline key must not pass as a count-only sample.
        baseline = sorted(keys - set(compact))
        substituted = (keys - {compact[0]}) | {baseline[0]}
        with self.assertRaisesRegex(ValueError,
                                    "compact semantic key set differs"):
            checker.validate_semantic_keys(substituted)

    def test_semantic_oracle_rejects_missing_mask_splat(self):
        keys = {tuple(entry["key"])
                for entry in self.rule_manifest["semantic_keys"]}
        splats = sorted(key for key in keys
                        if key[0] == "pto.vmi.constant_mask" and len(key) == 5)
        self.assertEqual(len(splats), 126)
        with self.assertRaisesRegex(ValueError, "mask splat semantic keys"):
            checker.validate_semantic_keys(keys - {splats[0]})

    def test_semantic_oracle_rejects_baseline_drift(self):
        keys = {tuple(entry["key"])
                for entry in self.rule_manifest["semantic_keys"]}
        baseline = sorted(key for key in keys
                          if not (key[0] == "pto.vmi.group_broadcast"
                                  and key[4] == 0))
        mutated = (keys - {baseline[0]}) | {
            ("pto.vmi.constant", baseline[0][1], baseline[0][2],
             baseline[0][3], "drifted")}
        with self.assertRaises(ValueError):
            checker.validate_semantic_keys(mutated)

    def test_rule_partition_is_complete_and_disjoint(self):
        manifest = self.rule_manifest
        _, plans = matrix_shard.plan_all(
            "producer_rules", manifest["rule_ids"], manifest["shard_count"],
            expected_count=EXPECTED_RULES)
        covered = []
        for index, (shard, plan) in enumerate(zip(manifest["shards"], plans)):
            self.assertEqual(list(plan.rule_ids), shard["rule_ids"])
            self.assertEqual(
                matrix_shard.rule_ids_sha256(plan.rule_ids),
                shard["rule_ids_sha256"])
            covered.extend(shard["rule_ids"])
        self.assertEqual(covered, list(manifest["rule_ids"]))
        self.assertEqual(len(covered), len(set(covered)))
        self.assertEqual(set(covered), set(manifest["rule_ids"]))

    def test_semantic_patterns_are_assigned_to_exactly_one_shard(self):
        owner = {}
        for shard in self.rule_manifest["shards"]:
            for pattern in shard["rule_ids"]:
                self.assertNotIn(pattern, owner)
                owner[pattern] = shard["shard_index"]
        for pattern in self.rule_manifest["semantic_patterns"]:
            self.assertIn(pattern, owner)

    def test_signature_manifest_is_exact_and_covers_all_candidates(self):
        manifest = self.signature_manifest
        rule_ids = set(self.rule_manifest["rule_ids"])
        self.assertEqual(manifest["matrix"], "producer_unassigned")
        self.assertEqual(manifest["total_rules"], EXPECTED_SIGNATURES)
        self.assertEqual(manifest["shard_count"], SHARD_COUNT)
        self.assertEqual(len(manifest["rule_ids"]), EXPECTED_SIGNATURES)
        self.assertEqual(manifest["phases"],
                         {"unassigned": ["assignment", "lowered"]})
        signatures = set(manifest["rule_ids"])
        candidates = manifest["candidate_patterns"]
        self.assertEqual(set(candidates), signatures)
        self.assertEqual(set(manifest["representatives"]), signatures)
        all_candidates = [pattern for patterns in candidates.values()
                          for pattern in patterns]
        self.assertEqual(len(all_candidates), EXPECTED_RULES)
        self.assertEqual(len(set(all_candidates)), EXPECTED_RULES)
        self.assertEqual(set(all_candidates), rule_ids)
        for signature in signatures:
            self.assertIn(manifest["representatives"][signature],
                          candidates[signature])
            self.assertTrue(candidates[signature])
        self.assertEqual(manifest["rule_domain"]["total_rules"],
                         EXPECTED_RULES)
        self.assertEqual(manifest["rule_domain"]["rule_ids_sha256"],
                         self.rule_manifest["rule_ids_sha256"])

    def test_signature_partition_is_complete_and_disjoint(self):
        manifest = self.signature_manifest
        _, plans = matrix_shard.plan_all(
            "producer_unassigned", manifest["rule_ids"],
            manifest["shard_count"], expected_count=EXPECTED_SIGNATURES)
        covered = []
        for shard, plan in zip(manifest["shards"], plans):
            self.assertEqual(list(plan.rule_ids), shard["rule_ids"])
            covered.extend(shard["rule_ids"])
        self.assertEqual(covered, list(manifest["rule_ids"]))
        self.assertEqual(len(covered), len(set(covered)))


EXPECTED_RULE_PHASES = {
    "strict": ("physical", "direct", "assigned", "lowered"),
}
EXPECTED_UNASSIGNED_PHASES = {
    "unassigned": ("assignment", "lowered"),
}
EXPECTED_RESIDUAL_PHASES = {
    "graph": ("domain", "semantics", "physical"),
    "strict": ("domain", "semantics", "physical",
               "direct-strict", "assigned-strict"),
    "default": ("domain", "semantics", "physical",
                "direct-default", "assigned-default"),
}


class ProducerFamilyPhaseContractTest(unittest.TestCase):
    """Negative controls for the fixed public FAMILY_PHASES contract.

    The parent reproduction replaced every real manifest's ``phases`` values
    with ``["pretend"]``.  Because ``producer_rules`` and
    ``producer_unassigned`` were missing from ``FAMILY_PHASES``,
    ``load_manifest`` trusted that declaration.  These controls require the
    real manifests, ``load_manifest``, and the adapter record writer to use the
    fixed family contract instead of the manifest's own phase object.
    """

    @classmethod
    def setUpClass(cls):
        cls.rule_manifest = matrix_shard.load_manifest(RULE_MANIFEST)
        cls.unassigned_manifest = matrix_shard.load_manifest(UNASSIGNED_MANIFEST)

    def _assert_load_rejected(self, manifest: dict, pattern: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(matrix_shard.MatrixShardError, pattern):
                matrix_shard.load_manifest(path)

    def test_public_family_contract_is_fixed_and_preserves_residual(self):
        for matrix, expected in (
                ("producer_rules", EXPECTED_RULE_PHASES),
                ("producer_unassigned", EXPECTED_UNASSIGNED_PHASES)):
            self.assertIn(matrix, matrix_shard.FAMILY_PHASES)
            self.assertEqual(matrix_shard.FAMILY_PHASES[matrix], expected)
            family = matrix_shard.family_phases(matrix)
            self.assertEqual(family, expected)
            # family_phases returns a copy, not the mutable global entry.
            family[next(iter(family))] = ("relabelled",)
            self.assertEqual(matrix_shard.FAMILY_PHASES[matrix], expected)
        # The existing residual_mask_matrix contract from the product tree is
        # still present and unchanged; this patch adds the producer entries.
        self.assertEqual(matrix_shard.family_phases("residual_mask_matrix"),
                         EXPECTED_RESIDUAL_PHASES)
        self.assertEqual(list(EXPECTED_RESIDUAL_PHASES),
                         ["graph", "strict", "default"])

    def test_real_rule_manifest_tampered_subphases_rejected(self):
        manifest = copy.deepcopy(self.rule_manifest)
        manifest["phases"] = {"strict": ["pretend"]}
        # Exact parent evidence shape: shard labels stay "strict"; only the
        # top-level sub-phase tuple is replaced.
        self.assertEqual(manifest["shards"][0]["phases"], ["strict"])
        self._assert_load_rejected(manifest, "phase set")

    def test_real_unassigned_manifest_tampered_subphases_rejected(self):
        manifest = copy.deepcopy(self.unassigned_manifest)
        manifest["phases"] = {"unassigned": ["pretend"]}
        self.assertEqual(manifest["shards"][0]["phases"], ["unassigned"])
        self._assert_load_rejected(manifest, "phase set")

    def test_real_manifest_shard_subphase_labels_rejected(self):
        for base in (self.rule_manifest, self.unassigned_manifest):
            manifest = copy.deepcopy(base)
            for shard in manifest["shards"]:
                shard["phases"] = ["pretend"]
            self._assert_load_rejected(manifest, "shard 0 phases")

    def test_adapter_phase_records_use_the_fixed_contract(self):
        # The writer helper has no manifest argument, so a tampered ``phases``
        # object cannot change the sub-phase tuple it records.
        checks = (
            (self.rule_manifest, "producer_rules", "strict",
             EXPECTED_RULE_PHASES["strict"], EXPECTED_RULES),
            (self.unassigned_manifest, "producer_unassigned", "unassigned",
             EXPECTED_UNASSIGNED_PHASES["unassigned"], EXPECTED_SIGNATURES),
        )
        with tempfile.TemporaryDirectory() as directory:
            for manifest, matrix, label, subphases, count in checks:
                plan = matrix_shard.plan_shard(
                    matrix, manifest["rule_ids"], 0, SHARD_COUNT,
                    expected_count=count)
                path = Path(directory) / f"{matrix}.json"
                producer_adapter.write_phase_record(
                    path, plan, matrix=matrix, phase=label, run_id=RUN)
                record = json.loads(path.read_text())
                self.assertEqual(record["phases"], list(subphases))
                self.assertNotIn("phase_records", record)
                self.assertEqual(record["run_id"], RUN)

    def test_adapter_load_rejects_real_manifest_subphase_tamper(self):
        checks = (
            (self.rule_manifest, "producer_rules", EXPECTED_RULES, "strict"),
            (self.unassigned_manifest, "producer_unassigned",
             EXPECTED_SIGNATURES, "unassigned"),
        )
        for base, matrix, expected, label in checks:
            manifest = copy.deepcopy(base)
            manifest["phases"] = {label: ["pretend"]}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "manifest.json"
                path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                            "phase set"):
                    producer_adapter._load_manifest(path, matrix, expected)




class ProducerRecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = matrix_shard.load_manifest(RULE_MANIFEST)
        cls.phases = matrix_shard.manifest_phases(cls.manifest)
        _, cls.plans = matrix_shard.plan_all(
            "producer_rules", cls.manifest["rule_ids"],
            cls.manifest["shard_count"], expected_count=EXPECTED_RULES)
        cls.records = _fast_records(cls.manifest, cls.plans)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _accept(self, records):
        return matrix_shard.accept_merged(
            self.manifest, records, expected_run_id=RUN)

    def _write_args(self, phase_records, *, run_id=RUN):
        manifest = self.manifest
        plan = self.plans[0]
        return argparse.Namespace(
            manifest=RULE_MANIFEST, matrix="producer_rules", shard_index=0,
            shard_count=manifest["shard_count"],
            phase_records=phase_records,
            out=self.root / "single-final.json", run_id=run_id,
            require_run_id=True)

    def test_complete_records_accept(self):
        summary = self._accept(self.records)
        self.assertEqual(summary["matrix"], "producer_rules")
        self.assertEqual(summary["shards"], SHARD_COUNT)
        self.assertEqual(summary["rules"], EXPECTED_RULES)

    def test_missing_shard_rejected(self):
        with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                    "missing 1 shard record"):
            self._accept(self.records[:-1])

    def test_duplicate_shard_rejected(self):
        records = copy.deepcopy(self.records)
        records.append(copy.deepcopy(records[0]))
        with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                    "duplicate shard_index 0"):
            self._accept(records)

    def test_wrong_phase_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]["phases"] = ["wrong"]
        with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                    "phases"):
            self._accept(records)

    def test_stale_run_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]["run_id"] = "old-run"
        with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                    "run_id"):
            self._accept(records)

    def test_same_count_replacement_id_rejected(self):
        records = copy.deepcopy(self.records)
        replacement = self.manifest["rule_ids"][-1]
        self.assertNotIn(replacement, records[0]["rule_ids"])
        record = records[0]
        rule_ids = list(record["rule_ids"])
        rule_ids[0] = replacement
        record["rule_ids"] = rule_ids
        record["rule_ids_sha256"] = matrix_shard.rule_ids_sha256(rule_ids)
        self.assertEqual(record["rule_count"], len(rule_ids))
        with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                    "rule ID list differs"):
            self._accept(records)

    def test_duplicate_id_same_count_rejected(self):
        records = copy.deepcopy(self.records)
        record = records[0]
        rule_ids = list(record["rule_ids"])
        rule_ids[0] = rule_ids[1]
        record["rule_ids"] = rule_ids
        record["rule_ids_sha256"] = matrix_shard.rule_ids_sha256(rule_ids)
        with self.assertRaisesRegex(matrix_shard.MatrixShardError,
                                    "rule ID list differs"):
            self._accept(records)

    def test_phase_writer_accepts_valid_record(self):
        plan = self.plans[0]
        phase = self.root / "valid-phase.json"
        matrix_shard.write_record(phase, plan,
                                  phases=self.phases["strict"], run_id=RUN)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                shard_record.write_record(
                    self._write_args([f"strict={phase}"])), 0)
        final = json.loads((self.root / "single-final.json").read_text())
        self.assertEqual(final["phases"], ["strict"])
        self.assertEqual([item["phase"] for item in final["phase_records"]],
                         ["strict"])

    def test_unassigned_phase_writer_accepts_valid_record(self):
        manifest = matrix_shard.load_manifest(UNASSIGNED_MANIFEST)
        phases = matrix_shard.manifest_phases(manifest)
        _, plans = matrix_shard.plan_all(
            "producer_unassigned", manifest["rule_ids"],
            manifest["shard_count"], expected_count=EXPECTED_SIGNATURES)
        plan = plans[0]
        phase = self.root / "valid-unassigned-phase.json"
        matrix_shard.write_record(phase, plan,
                                  phases=phases["unassigned"], run_id=RUN)
        out = self.root / "unassigned-final.json"
        args = argparse.Namespace(
            manifest=UNASSIGNED_MANIFEST, matrix="producer_unassigned",
            shard_index=0, shard_count=manifest["shard_count"],
            phase_records=[f"unassigned={phase}"], out=out, run_id=RUN,
            require_run_id=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(shard_record.write_record(args), 0)
        final = json.loads(out.read_text())
        self.assertEqual(final["phases"], ["unassigned"])
        self.assertEqual(final["phase_records"][0]["phases"],
                         ["assignment", "lowered"])

    def test_phase_writer_rejects_wrong_label(self):
        with self.assertRaisesRegex(SystemExit,
                                    "phase record set does not match"):
            with contextlib.redirect_stdout(io.StringIO()):
                shard_record.write_record(self._write_args(
                    [f"wrong={self.root / 'producer_rules-0-strict.json'}"]))

    def test_phase_writer_rejects_stale_run(self):
        plan = self.plans[0]
        stale = self.root / "stale-phase.json"
        matrix_shard.write_record(stale, plan, phases=self.phases["strict"],
                                  run_id="old-run")
        with self.assertRaisesRegex(SystemExit, "stale record"):
            with contextlib.redirect_stdout(io.StringIO()):
                shard_record.write_record(self._write_args(
                    [f"strict={stale}"]))

    def test_phase_writer_rejects_tampered_subphases(self):
        # A phase record may not replace the fixed strict sub-phases with an
        # arbitrary label, even if its schema/status/digest look valid.
        plan = self.plans[0]
        tampered = self.root / "tampered-subphase.json"
        matrix_shard.write_record(tampered, plan, phases=("pretend",),
                                  run_id=RUN)
        with self.assertRaisesRegex(SystemExit, "phases"):
            with contextlib.redirect_stdout(io.StringIO()):
                shard_record.write_record(self._write_args(
                    [f"strict={tampered}"]))

    def test_phase_writer_rejects_missing_phase(self):
        with self.assertRaisesRegex(SystemExit, "at least one --phase-record"):
            with contextlib.redirect_stdout(io.StringIO()):
                shard_record.write_record(self._write_args([]))

if __name__ == "__main__":
    unittest.main(verbosity=2)
