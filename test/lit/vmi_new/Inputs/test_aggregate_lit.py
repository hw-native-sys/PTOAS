# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Negative/positive controls for aggregating llvm-lit output records."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import aggregate_lit
import matrix_shard
import shard_record

RUN = "lit-run-1"


class AggregateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manifests = self.root / "manifests"
        self.manifests.mkdir()
        self.out = self.root / "lit-output"
        ids = [f"channel-cell-{index:03d}" for index in range(11)]
        canonical, plans = matrix_shard.plan_all(
            "channel_split_matrix", ids, 3)
        self.manifest = matrix_shard.manifest_dict(
            "channel_split_matrix", canonical, plans)
        matrix_shard.write_json(
            self.manifests / "channel_split_matrix.json", self.manifest)
        self.plans = plans
        self.records = [self._write_final(plan) for plan in plans]

    def tearDown(self):
        self.tmp.cleanup()

    def _write_final(self, plan):
        phase_records = []
        for label, subphases in matrix_shard.FAMILY_PHASES["channel_split_matrix"].items():
            path = self.root / f"phase-{plan.shard_index}-{label}.json"
            matrix_shard.write_record(path, plan, phases=subphases, run_id=RUN)
            phase_records.append(f"{label}={path}")
        out = self.root / "records" / f"shard-{plan.shard_index}.json"
        args = type("Args", (), {
            "manifest": self.manifests / "channel_split_matrix.json",
            "matrix": plan.matrix, "shard_index": plan.shard_index,
            "shard_count": plan.shard_count, "phase_records": phase_records,
            "out": out, "run_id": RUN, "require_run_id": True,
        })()
        shard_record.write_record(args)
        return json.loads(out.read_text())

    def _publish(self, records):
        for number, record in enumerate(records):
            path = self.out / "vmi_new" / f"test-{number}.pto.tmp" / "shard.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))

    def _run(self, *extra):
        argv = ["--lit-output", str(self.out),
                "--manifest-dir", str(self.manifests),
                "--run-id", RUN, *extra]
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = aggregate_lit.main(argv)
        return result, stdout.getvalue(), stderr.getvalue()

    def test_complete_fresh_run_accepted(self):
        self._publish(self.records)
        result, stdout, stderr = self._run()
        self.assertEqual(result, 0, stderr)
        self.assertIn("LIT_AGGREGATE_OK matrix=channel_split_matrix", stdout)
        self.assertIn("LIT_AGGREGATE_ALL_OK", stdout)

    def test_missing_shard_rejected(self):
        self._publish(self.records[:-1])
        result, _, stderr = self._run()
        self.assertEqual(result, 2)
        self.assertIn("missing 1 shard record(s): 2", stderr)

    def test_stale_run_rejected(self):
        self._publish(self.records)
        stale = json.loads(json.dumps(self.records[0]))
        stale["run_id"] = "old-run"
        self._publish([stale])
        result, _, stderr = self._run()
        self.assertEqual(result, 2)
        self.assertIn("stale record run_id 'old-run'", stderr)

    def test_duplicate_shard_rejected(self):
        self._publish(self.records + [self.records[0]])
        result, _, stderr = self._run()
        self.assertEqual(result, 2)
        self.assertIn("duplicate shard_index 0", stderr)

    def test_unknown_matrix_rejected(self):
        self._publish(self.records)
        alien = json.loads(json.dumps(self.records[0]))
        alien["matrix"] = "alien"
        self._publish([alien])
        result, _, stderr = self._run()
        self.assertEqual(result, 2)
        self.assertIn("unknown matrix 'alien'", stderr)

    def test_no_records_rejected(self):
        self.out.mkdir(parents=True)
        with self.assertRaisesRegex(SystemExit, "no shard.json"):
            self._run()

    def test_default_manifest_dir_is_inputs_sibling(self):
        """Product layout: Inputs/aggregate_lit.py defaults to vmi_new/manifests."""
        vmi_new = self.root / "vmi_new"
        product_inputs = vmi_new / "Inputs"
        product_inputs.mkdir(parents=True)
        product_manifests = vmi_new / "manifests"
        product_manifests.mkdir()
        matrix_shard.write_json(
            product_manifests / "channel_split_matrix.json", self.manifest)
        fake_module = product_inputs / "aggregate_lit.py"
        fake_module.write_text("# test placeholder\n")
        self._publish(self.records)

        real_file = aggregate_lit.__file__
        aggregate_lit.__file__ = str(fake_module)
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                result = aggregate_lit.main(
                    ["--lit-output", str(self.out), "--run-id", RUN])
        finally:
            aggregate_lit.__file__ = real_file
        self.assertEqual(result, 0, stderr.getvalue())
        self.assertIn("LIT_AGGREGATE_ALL_OK", stdout.getvalue())

    def test_family_filter(self):
        self._publish(self.records)
        result, stdout, _ = self._run("--family", "channel_split_matrix")
        self.assertEqual(result, 0)
        self.assertIn("LIT_AGGREGATE_ALL_OK families=1", stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
