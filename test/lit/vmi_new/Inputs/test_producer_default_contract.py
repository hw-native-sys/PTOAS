# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Controls for producer manifests and default protocol validation.

These tests never invoke the native tool. They check manifest domains and
partition plans, and reject invalid phase records and incomplete domains.
They do not require the retired generated lit shard entry files.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for _parent in HERE.parents:
    _inputs = _parent / "test/lit/vmi_new/Inputs"
    _generator = _parent / "tools/vmipat-gen"
    if _generator.joinpath("patterns").is_dir() and _inputs.is_dir():
        for _path in (str(_inputs), str(_generator)):
            if _path not in sys.path:
                sys.path.append(_path)
        break

import check_producer_shard as producer_adapter  # noqa: E402
import matrix_shard  # noqa: E402

MANIFESTS = producer_adapter.DEFAULT_MANIFEST_DIR
EXPECTED_RULES = 60531
EXPECTED_SIGNATURES = 931
EXPECTED_SEMANTICS = 702
EXPECTED_BASELINE_SEMANTICS = 480
EXPECTED_COMPACT_SEMANTICS = 96
SHARD_COUNT = 64

# Frozen before this change.  A default entry may not edit, delete, or relabel
# any of these 15 public matrices.
EXPECTED_MANIFESTS = {
    "channel_split_matrix.json": (
        "channel_split_matrix", 400,
        {"merge-check": ("merge-check",),
         "merge-snapshot": ("merge-snapshot",),
         "split-check": ("split-check",),
         "split-snapshot": ("split-snapshot",)},
        "72f436d377e0b294812e9949b9f46cb6a4ef7b74143a1cb73fcddadb7db44b06",
        "7ef6d95f8d89630af82deceb23855772b8d82bd8163034d2e1fd358c842af6ab"),
    "ensure_layout_graphs.json": (
        "ensure_layout_graphs", 53121,
        {"graph": ("graph", "semantics", "physical")},
        "45b59698e0b813d7b81582754bb38c89fbc081fc1cb0c2a95cb47008b435d978",
        "8502a530ba9f2b589169ee4fdbe1729afb3fa6138944974ff96901c15b1b7625"),
    "ensure_layout_strict_forced.json": (
        "ensure_layout_strict_forced", 49075,
        {"strict-forced": ("strict-forced",)},
        "a4bbaef9b45704a7ef1ae1d75d304eb8959419c7ff6e7bc751bf0d5cb9358380",
        "a45e909cd3b0950017703682f6cbfea87cfb4a2d728c61ac2b3ef596c6818964"),
    "ensure_layout_strict_natural.json": (
        "ensure_layout_strict_natural", 49075,
        {"strict-natural": ("strict-natural",)},
        "e7b70770b265345ba1cc1d6ef828de882a576f7dc97908e0b4a6bf38f9392780",
        "a45e909cd3b0950017703682f6cbfea87cfb4a2d728c61ac2b3ef596c6818964"),
    "group_broadcast_load.json": (
        "group_broadcast_load", 17952,
        {"build": ("forced-roots", "assigned-roots")},
        "9806a0576a34b39ffe2ff29830c8d1c591e54f585881c66a46351d56a8d3665f",
        "6da146e96ff02554701bc2d11c59ba7dc9fbd619293cb8f31c20dd7aff6dd2cd"),
    "group_broadcast_load_unassigned.json": (
        "group_broadcast_load_unassigned", 1632,
        {"unassigned": ("unassigned",)},
        "a367316e5dbecde10f78633cdc37290317456c9c7087afe68a6551a5adae240e",
        "ac7edb5497d3fbc566f03d581ed800094859ab1ba3d0b524c6199db79228f379"),
    "group_load_dense.json": (
        "group_load_dense", 16320,
        {"roots": ("semantics", "physical", "forced", "natural",
                   "envelope")},
        "34091e48fb820f000d0cf66f2e2437ec9cae34edb3a52b08d6ba50626e0cef8e",
        "0a69c288e75f932a6abc2b5ce7f7094d3546c4bf92d90097fbe9d63e6538753c"),
    "group_packed_store.json": (
        "group_packed_store", 8352,
        {"graphs": ("semantics", "physical"),
         "roots-default": ("roots-default",),
         "roots-strict": ("roots-strict",)},
        "fd8be12d96f019fb8f9a097fac3254fca550ce635a52c182c665e7898c1d96e0",
        "434d7f0eff115cab6da30d490b3044a1759bf41eb4b204e602cf79f5bce0c8e2"),
    "group_store_exact_graphs.json": (
        "group_store_exact_graphs", 22272,
        {"exact": ("semantics", "physical", "roots")},
        "a294ed7b8a6091af25c7760f01a7fa5eb6d8c9b3655ae1b60dfc5e05b2db9b31",
        "f9995c19075ec3c86356821ef07227477f6933d40ff41edf0abde5ce0fb71d98"),
    "producer_rules.json": (
        "producer_rules", EXPECTED_RULES,
        {"strict": ("physical", "direct", "assigned", "lowered")},
        "cc5a2ee92ee8411f6ed25bf413e25faf00ff738783737b42d31826db62d64d1c",
        "ab680ad4fd7e4eaf5cfc7aa65b104b69b90189373eb3ec0366c846d106769e0a"),
    "producer_unassigned.json": (
        "producer_unassigned", EXPECTED_SIGNATURES,
        {"unassigned": ("assignment", "lowered")},
        "f3907c6caaf156bdeb4e1239d6a0e1d703fecbcf020f8d41e256dd175f26c8cb",
        "f97d23dac5caf7423eb5c81de06c07558a19773d9e96a9124b22fcce8181b0ad"),
    "reductions_graphs.json": (
        "reductions_graphs", 930,
        {"reductions": ("physical", "selected", "unassigned", "default")},
        "d436b736073aa647e45d7aa655819357e6fde3fba622fa6e32d4d015b78cf11e",
        "822a12d3a63b713e0dded6dd5106484a469916e84c0710a085e7a29f19861700"),
    "residual_mask_matrix.json": (
        "residual_mask_matrix", 23556,
        {"default": ("domain", "semantics", "physical", "direct-default",
                     "assigned-default"),
         "graph": ("domain", "semantics", "physical"),
         "strict": ("domain", "semantics", "physical", "direct-strict",
                    "assigned-strict")},
        "60ce50ea93ef8f541bd5964fb6c9b3f684d29a4ee31ef4c6df23fb74de189eb1",
        "96114af5c5cf38b60a1c70ba0c0288fc4b6b707363c8148ae9b569236af0b048"),
    "zip_unzip_graphs.json": (
        "zip_unzip_graphs", 19836,
        {"assigned": ("logical-bytes", "physical", "assigned")},
        "e3b281d23e762a22a71a2ad6c9ee82952c6aaaa2336df119b55971cebbc78903",
        "4b20919dc5224a282b4218ed9833dcf66b074c42550faf3404156bdd01cd6f3d"),
}

EXPECTED_FAMILY_PHASES = {
    "group_store_exact_graphs": {
        "exact": ("semantics", "physical", "roots")},
    "group_packed_store": {
        "graphs": ("semantics", "physical"),
        "roots-strict": ("roots-strict",),
        "roots-default": ("roots-default",)},
    "zip_unzip_graphs": {
        "assigned": ("logical-bytes", "physical", "assigned")},
    "reductions_graphs": {
        "reductions": ("physical", "selected", "unassigned", "default")},
    "channel_split_matrix": {
        "split-snapshot": ("split-snapshot",),
        "split-check": ("split-check",),
        "merge-snapshot": ("merge-snapshot",),
        "merge-check": ("merge-check",)},
    "group_load_dense": {
        "roots": ("semantics", "physical", "forced", "natural", "envelope")},
    "residual_mask_matrix": {
        "graph": ("domain", "semantics", "physical"),
        "strict": ("domain", "semantics", "physical", "direct-strict",
                   "assigned-strict"),
        "default": ("domain", "semantics", "physical", "direct-default",
                    "assigned-default")},
    "producer_rules": {
        "strict": ("physical", "direct", "assigned", "lowered")},
    "producer_unassigned": {
        "unassigned": ("assignment", "lowered")},
}


def _normalized(phases):
    return {label: tuple(subphases) for label, subphases in phases.items()}


class ProducerDefaultManifestSnapshotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifests = {
            path.name: matrix_shard.load_manifest(path)
            for path in sorted(MANIFESTS.glob("*.json"))
        }
        cls.rules = cls.manifests["producer_rules.json"]
        cls.signatures = cls.manifests["producer_unassigned.json"]

    def test_all_15_manifests_keep_frozen_domain_and_phases(self):
        self.assertEqual(set(self.manifests), set(EXPECTED_MANIFESTS))
        for name, (matrix, total, phases, fingerprint, ids_sha) in (
                EXPECTED_MANIFESTS.items()):
            manifest = self.manifests[name]
            self.assertEqual(manifest["matrix"], matrix, name)
            self.assertEqual(manifest["total_rules"], total, name)
            self.assertEqual(_normalized(manifest["phases"]), phases, name)
            self.assertEqual(manifest["domain_fingerprint"], fingerprint, name)
            self.assertEqual(manifest["rule_ids_sha256"], ids_sha, name)

    def test_public_family_phases_are_frozen(self):
        self.assertEqual(
            {name: matrix_shard.family_phases(name)
             for name in EXPECTED_FAMILY_PHASES},
            EXPECTED_FAMILY_PHASES)
        # The default entries are outside this protocol: producer families
        # still expose only their existing strict/unassigned phase.
        self.assertEqual(
            matrix_shard.FAMILY_PHASES["producer_rules"],
            {"strict": ("physical", "direct", "assigned", "lowered")})
        self.assertEqual(
            matrix_shard.FAMILY_PHASES["producer_unassigned"],
            {"unassigned": ("assignment", "lowered")})

    def test_producer_manifests_are_exact_and_partitioned(self):
        self.assertEqual(self.rules["total_rules"], EXPECTED_RULES)
        self.assertEqual(self.signatures["total_rules"], EXPECTED_SIGNATURES)
        _, rule_plans = matrix_shard.plan_all(
            "producer_rules", self.rules["rule_ids"], SHARD_COUNT,
            expected_count=EXPECTED_RULES)
        _, signature_plans = matrix_shard.plan_all(
            "producer_unassigned", self.signatures["rule_ids"], SHARD_COUNT,
            expected_count=EXPECTED_SIGNATURES)
        rule_covered = [rule_id for plan in rule_plans for rule_id in plan.rule_ids]
        signature_covered = [
            rule_id for plan in signature_plans for rule_id in plan.rule_ids]
        self.assertEqual(rule_covered, list(self.rules["rule_ids"]))
        self.assertEqual(signature_covered, list(self.signatures["rule_ids"]))
        for index, plan in enumerate(rule_plans):
            self.assertEqual(
                list(plan.rule_ids), self.rules["shards"][index]["rule_ids"])
        for index, plan in enumerate(signature_plans):
            self.assertEqual(
                list(plan.rule_ids), self.signatures["shards"][index]["rule_ids"])

    def test_semantic_manifest_still_has_the_complete_702_key_domain(self):
        entries = self.rules["semantic_keys"]
        self.assertEqual(len(entries), EXPECTED_SEMANTICS)
        by_key = {}
        for entry in entries:
            key = tuple(entry["key"])
            self.assertNotIn(key, by_key)
            by_key[key] = entry["pattern"]
        compact = {key: pattern for key, pattern in by_key.items()
                   if key[0] == "pto.vmi.group_broadcast" and key[4] == 0}
        self.assertEqual(len(compact), EXPECTED_COMPACT_SEMANTICS)
        self.assertEqual(len(by_key) - len(compact) - 126,
                         EXPECTED_BASELINE_SEMANTICS)
        self.assertEqual(
            {pattern for pattern in by_key.values()},
            set(self.rules["semantic_patterns"]))


class ProducerDefaultEntryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = matrix_shard.load_manifest(
            MANIFESTS / "producer_rules.json")

    def test_default_entry_refuses_a_matrix_phase_record(self):
        with tempfile.TemporaryDirectory() as directory:
            record = Path(directory) / "strict.json"
            with self.assertRaisesRegex(
                    SystemExit, "must not write --shard-record"):
                producer_adapter.main([
                    "default", "pto-test-opt", "--shard-index", "0",
                    "--shard-count", str(SHARD_COUNT),
                    "--shard-record", str(record)])

    def test_default_entry_requires_a_shard_selection(self):
        with self.assertRaisesRegex(
                SystemExit, "requires --shard-index and --shard-count"):
            producer_adapter.main(["default", "pto-test-opt"])

    def test_unassigned_empty_domain_runs_no_commands(self):
        self.assertEqual(
            producer_adapter._verify_unassigned(
                None, None, {}, {}, batch_size=1), 0)

    def test_wrong_shard_count_is_rejected_against_the_manifest(self):
        plan = matrix_shard.plan_shard(
            "producer_rules", self.rules["rule_ids"], 0,
            SHARD_COUNT - 1, expected_count=EXPECTED_RULES)
        with self.assertRaisesRegex(SystemExit, "IDs differ from the manifest"):
            producer_adapter._plan_matches_manifest(plan, self.rules)

    def test_domain_shrink_is_rejected(self):
        dropped = list(self.rules["rule_ids"])[:-1]
        with self.assertRaises(matrix_shard.MatrixShardError):
            matrix_shard.plan_shard(
                "producer_rules", dropped, 0, SHARD_COUNT,
                expected_count=EXPECTED_RULES)

    def test_same_count_replacement_is_rejected_by_the_manifest_gate(self):
        plan = matrix_shard.plan_shard(
            "producer_rules", self.rules["rule_ids"], 0, SHARD_COUNT,
            expected_count=EXPECTED_RULES)
        payload = copy.deepcopy(self.rules)
        replacement = payload["rule_ids"][-1]
        shard_ids = list(payload["shards"][0]["rule_ids"])
        shard_ids[0] = replacement
        payload["shards"][0]["rule_ids"] = shard_ids
        payload["shards"][0]["rule_ids_sha256"] = (
            matrix_shard.rule_ids_sha256(shard_ids))
        with self.assertRaisesRegex(SystemExit, "IDs differ from the manifest"):
            producer_adapter._plan_matches_manifest(plan, payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
