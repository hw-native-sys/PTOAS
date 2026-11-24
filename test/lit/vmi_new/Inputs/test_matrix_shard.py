# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fast unit tests for the generator-free shard partition and merge gate."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import matrix_shard as shard


def _record(plan):
    return json.loads(json.dumps(plan.as_dict(status="pass")))


class PartitionTest(unittest.TestCase):
    def test_complete_balanced_partition(self):
        ids = [f"rule-{index:05d}" for index in range(1000)]
        canonical, plans = shard.plan_all("demo", reversed(ids), 7, expected_count=1000)
        self.assertEqual(canonical, tuple(sorted(ids)))
        covered = [rule_id for plan in plans for rule_id in plan.rule_ids]
        self.assertEqual(covered, list(canonical))
        self.assertEqual(len(set(covered)), len(covered))
        sizes = [plan.rule_count for plan in plans]
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        self.assertEqual(sum(sizes), len(canonical))
        for index, plan in enumerate(plans):
            self.assertEqual((plan.start, plan.end), (plan.start, plan.start + plan.rule_count))
            self.assertEqual(plan.rule_count, len(plan.rule_ids))
            self.assertEqual(plan.domain_fingerprint,
                             shard.domain_fingerprint("demo", canonical))
            self.assertEqual(plan.shard_index, index)

    def test_single_and_many_shards(self):
        ids = [f"id-{index}" for index in range(11)]
        for count in (1, 3, 11, 20):
            canonical, plans = shard.plan_all("demo", ids, count)
            covered = [rule_id for plan in plans for rule_id in plan.rule_ids]
            self.assertEqual(covered, list(canonical))
            self.assertEqual(len(plans), count)

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(shard.MatrixShardError, "duplicate stable rule ID"):
            shard.validate_domain(["a", "b", "a"])

    def test_empty_domain_rejected(self):
        with self.assertRaisesRegex(shard.MatrixShardError, "domain is empty"):
            shard.validate_domain([])

    def test_wrong_expected_count_rejected(self):
        with self.assertRaisesRegex(shard.MatrixShardError, "expected 3"):
            shard.validate_domain(["a", "b"], expected_count=3)

    def test_bad_shard_requests_rejected(self):
        with self.assertRaisesRegex(shard.MatrixShardError, "positive integer"):
            shard.shard_bounds(10, 0, 0)
        with self.assertRaisesRegex(shard.MatrixShardError, r"in \[0, 4\)"):
            shard.shard_bounds(10, 4, 4)
        with self.assertRaisesRegex(shard.MatrixShardError, "nonnegative integer"):
            shard.shard_bounds(-1, 4, 0)

    def test_helper_does_not_import_generator(self):
        self.assertNotIn("vmipat_gen", sys.modules)
        self.assertNotIn("patterns", sys.modules)


class MergeAcceptanceTest(unittest.TestCase):
    def setUp(self):
        ids = [f"rule-{index:04d}" for index in range(97)]
        self.canonical, self.plans = shard.plan_all("demo", ids, 5, expected_count=97)
        self.manifest = shard.manifest_dict("demo", self.canonical, self.plans)

    def test_all_shards_accepted(self):
        summary = shard.accept_merged(self.manifest, [_record(plan) for plan in self.plans])
        self.assertEqual(summary["matrix"], "demo")
        self.assertEqual(summary["shards"], 5)
        self.assertEqual(summary["rules"], 97)
        self.assertEqual(summary["domain_fingerprint"],
                         shard.domain_fingerprint("demo", self.canonical))

    def test_manifest_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            shard.write_json(path, self.manifest)
            loaded = shard.load_manifest(path)
            self.assertEqual(loaded, self.manifest)

    def test_missing_shard_rejected(self):
        records = [_record(plan) for plan in self.plans[:-1]]
        with self.assertRaisesRegex(shard.MatrixShardError, r"missing 1 shard"):
            shard.accept_merged(self.manifest, records)

    def test_duplicate_shard_rejected(self):
        records = [_record(plan) for plan in self.plans]
        records.append(copy.deepcopy(records[0]))
        with self.assertRaisesRegex(shard.MatrixShardError, "duplicate shard_index 0"):
            shard.accept_merged(self.manifest, records)

    def test_different_domain_fingerprint_rejected(self):
        records = [_record(plan) for plan in self.plans]
        records[2]["domain_fingerprint"] = "0" * 64
        with self.assertRaisesRegex(shard.MatrixShardError, "different domain fingerprint"):
            shard.accept_merged(self.manifest, records)

    def test_tampered_rule_ids_rejected(self):
        records = [_record(plan) for plan in self.plans]
        records[1]["rule_ids"][0] = "rule-tampered"
        with self.assertRaises(shard.MatrixShardError, msg="must reject tampered IDs"):
            shard.accept_merged(self.manifest, records)

    def test_failed_shard_rejected(self):
        records = [_record(plan) for plan in self.plans]
        records[3]["status"] = "fail"
        with self.assertRaisesRegex(shard.MatrixShardError, "not 'pass'"):
            shard.accept_merged(self.manifest, records)

    def test_tampered_manifest_partition_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["shards"][0]["rule_ids"] = ["rule-9999"]
        with self.assertRaisesRegex(shard.MatrixShardError, "do not match the partition"):
            shard.verify_manifest(manifest)

    def test_tampered_manifest_fingerprint_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["domain_fingerprint"] = "f" * 64
        with self.assertRaisesRegex(shard.MatrixShardError, "fingerprint"):
            shard.verify_manifest(manifest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
