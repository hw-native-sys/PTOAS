#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit and M1 basic mutation self-tests for EmitC sync protocol guardrails."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_sync_emitc_corpus import (  # noqa: E402
    BUFID_MANUAL_SYNC_DIAG,
    EXPLICIT_TMP_DIAG,
    CorpusTarget,
    build_manifest_payload,
    classify_execution_result,
    compare_with_manifest,
    discover_corpus,
    make_record_key,
    transform_l2_static_valid,
    transform_l2_strip_addr,
)
from emitc_sync_protocol import analyze_emitc_cpp  # noqa: E402


CLEAN_KERNEL = """
static AICORE inline void ptoas_auto_sync_tail(PTOAutoSyncTailMode mode) {
  switch (mode) {
    case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
      set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
      wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
      break;
    default:
      pipe_barrier(PIPE_ALL);
      break;
  }
}

__global__ AICORE void clean_kernel(GM_ADDR a) {
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
}
"""


class Layer1ProtocolAndMutationTests(unittest.TestCase):
    def test_clean_straight_line_and_preamble_skipped(self) -> None:
        res = analyze_emitc_cpp(CLEAN_KERNEL, "a3")
        self.assertEqual(res.functions_analyzed, 1)
        self.assertTrue(res.is_fully_modeled)
        self.assertEqual(res.violations, [])
        self.assertEqual(res.counts.static_set_flags, 3)
        self.assertEqual(res.counts.static_wait_flags, 3)
        self.assertEqual(res.counts.auto_sync_tails, 1)

    def test_mutation_delete_single_set_flag(self) -> None:
        mutated = CLEAN_KERNEL.replace(
            "  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);\n", "", 1
        )
        res = analyze_emitc_cpp(mutated, "a3")
        kinds = {v.kind for v in res.violations}
        self.assertIn("unmatched_wait", kinds)

    def test_mutation_delete_single_wait_flag(self) -> None:
        mutated = CLEAN_KERNEL.replace(
            "  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);\n", "", 1
        )
        res = analyze_emitc_cpp(mutated, "a3")
        kinds = {v.kind for v in res.violations}
        self.assertTrue(
            "double_set_while_pending" in kinds or "leaked_set" in kinds
        )

    def test_mutation_unacknowledged_reuse_straight_line(self) -> None:
        cpp = """
        __global__ AICORE void bad_reuse() {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        """
        res = analyze_emitc_cpp(cpp, "a3")
        kinds = {v.kind for v in res.violations}
        self.assertIn("unacknowledged_event_reuse", kinds)

    def test_mutation_double_set_while_pending(self) -> None:
        cpp = """
        __global__ AICORE void double_set() {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        """
        res = analyze_emitc_cpp(cpp, "a3")
        kinds = {v.kind for v in res.violations}
        self.assertIn("double_set_while_pending", kinds)

    def test_loop_prime_drain_clean_and_reuse_mutation(self) -> None:
        clean_loop = """
        __global__ AICORE void loop_ok(int n) {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
          for (int i = 0; i < n; ++i) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
          }
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
        """
        res_ok = analyze_emitc_cpp(clean_loop, "a3")
        self.assertTrue(res_ok.is_fully_modeled)
        self.assertEqual(res_ok.total_loops, 1)
        self.assertEqual(res_ok.modeled_loops, 1)
        self.assertEqual(res_ok.violations, [])

        # Mutation: remove reverse-direction sync inside loop so MTE2->V reuses EVENT_ID0 unacknowledged.
        bad_loop = """
        __global__ AICORE void loop_bad(int n) {
          for (int i = 0; i < n; ++i) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          }
        }
        """
        res_bad = analyze_emitc_cpp(bad_loop, "a3")
        kinds = {v.kind for v in res_bad.violations}
        self.assertIn("unacknowledged_event_reuse", kinds)

    def test_nested_loops_do_not_double_count_modeled_loops(self) -> None:
        nested = """
        extern "C" {
        __global__ AICORE void nested_loops(int m, int n) {
          for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
              set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
              wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
              set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
              wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            }
          }
        }
        }
        """
        res = analyze_emitc_cpp(nested, "a5")
        self.assertEqual(res.functions_analyzed, 1)
        self.assertEqual(res.total_loops, 2)
        self.assertEqual(res.modeled_loops, 2)
        self.assertEqual(res.unmodeled_loops, 0)
        self.assertEqual(res.violations, [])

    def test_extern_c_signature_and_static_positive_trip_loop(self) -> None:
        cpp = """
        extern "C" __global__ AICORE void conv_like() {
          const int64_t lo = 0;
          const int64_t hi = 512;
          const int64_t step = 256;
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
          for (int64_t k = lo; k < hi; k += step) {
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
          }
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        """
        res = analyze_emitc_cpp(cpp, "a5")
        self.assertEqual(res.functions_analyzed, 1)
        self.assertTrue(res.is_fully_modeled)
        self.assertEqual(res.violations, [])

    def test_branch_balance_clean_and_imbalance_mutation(self) -> None:
        clean_if = """
        __global__ AICORE void if_ok(bool cond) {
          if (cond) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          } else {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
          }
        }
        """
        res_ok = analyze_emitc_cpp(clean_if, "a5")
        self.assertEqual(res_ok.violations, [])

        bad_if = """
        __global__ AICORE void if_bad(bool cond) {
          if (cond) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          }
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        """
        res_bad = analyze_emitc_cpp(bad_if, "a5")
        kinds = {v.kind for v in res_bad.violations}
        self.assertIn("branch_event_imbalance", kinds)

        # Unacked reuse across an if-merge must still be caught, and cleared by a return path.
        unacked_after_if = """
        __global__ AICORE void if_unacked(bool cond) {
          if (cond) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          }
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        """
        self.assertIn(
            "unacknowledged_event_reuse",
            {v.kind for v in analyze_emitc_cpp(unacked_after_if, "a3").violations},
        )

        acked_after_if = """
        __global__ AICORE void if_acked(bool cond) {
          if (cond) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          }
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
          wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        """
        self.assertEqual(analyze_emitc_cpp(acked_after_if, "a3").violations, [])

    def test_bufid_clean_and_mutations(self) -> None:
        clean_buf = """
        __global__ AICORE void buf_ok() {
          get_buf(PIPE_MTE2, 0, 0);
          rls_buf(PIPE_MTE2, 0, 0);
          get_buf(PIPE_V, 0, 0);
          rls_buf(PIPE_V, 0, 0);
        }
        """
        self.assertEqual(analyze_emitc_cpp(clean_buf, "a5").violations, [])
        self.assertIn(
            "bufid_unsupported_on_arch",
            {v.kind for v in analyze_emitc_cpp(clean_buf, "a3").violations},
        )

        nested = """
        __global__ AICORE void buf_nested() {
          get_buf(PIPE_MTE2, 3, 0);
          get_buf(PIPE_V, 3, 0);
          rls_buf(PIPE_MTE2, 3, 0);
        }
        """
        self.assertIn(
            "bufid_nested_acquire",
            {v.kind for v in analyze_emitc_cpp(nested, "a5").violations},
        )

        mismatch = """
        __global__ AICORE void buf_mismatch() {
          get_buf(PIPE_MTE2, 4, 0);
          rls_buf(PIPE_V, 4, 0);
        }
        """
        kinds = {v.kind for v in analyze_emitc_cpp(mismatch, "a5").violations}
        self.assertIn("bufid_pipe_mismatch", kinds)

        unmatched = """
        __global__ AICORE void buf_unmatched() {
          rls_buf(PIPE_V, 7, 0);
        }
        """
        self.assertIn(
            "bufid_unmatched_release",
            {v.kind for v in analyze_emitc_cpp(unmatched, "a5").violations},
        )

        leaked = """
        __global__ AICORE void buf_leak() {
          get_buf(PIPE_V, 9, 0);
        }
        """
        self.assertIn(
            "bufid_leaked_hold",
            {v.kind for v in analyze_emitc_cpp(leaked, "a5").violations},
        )

    def test_illegal_hardware_ids_and_pipes(self) -> None:
        cpp = """
        __global__ AICORE void illegal_ids() {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID8);
          set_flag(PIPE_V, PIPE_S, EVENT_ID7);
          set_flag(PIPE_ALL, PIPE_V, EVENT_ID0);
          get_buf(PIPE_V, 32, 0);
        }
        """
        res = analyze_emitc_cpp(cpp, "a5")
        kinds = {v.kind for v in res.violations}
        self.assertIn("illegal_event_id", kinds)
        self.assertIn("illegal_pipe", kinds)
        self.assertIn("illegal_buf_id", kinds)

    def test_dynamic_sync_and_unmodeled_cf_marked_unknown(self) -> None:
        dyn_cpp = """
        __global__ AICORE void dyn_sync(int eid) {
          set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(eid));
          wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(eid));
        }
        """
        res_dyn = analyze_emitc_cpp(dyn_cpp, "a3")
        self.assertEqual(res_dyn.violations, [])
        self.assertTrue(res_dyn.has_dynamic_sync)
        self.assertFalse(res_dyn.is_fully_modeled)

        goto_cpp = """
        __global__ AICORE void goto_fn(int n) {
          for (int i = 0; i < n; ++i) {
            if (i == 1) { break; }
          }
        }
        """
        res_cf = analyze_emitc_cpp(goto_cpp, "a3")
        self.assertEqual(res_cf.violations, [])
        self.assertEqual(res_cf.unmodeled_loops, 1)
        self.assertFalse(res_cf.is_fully_modeled)

    def test_mixed_cube_vec_sections_analyzed_independently(self) -> None:
        mixed_cpp = """
        __global__ AICORE void mixed_kernel() {
        #if defined(__DAV_CUBE__)
          set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
          wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        #endif
        #if defined(__DAV_VEC__)
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        #endif
        }
        """
        res = analyze_emitc_cpp(mixed_cpp, "a5")
        self.assertTrue(res.is_fully_modeled)
        self.assertEqual(res.violations, [])


class ManifestRatchetContractTests(unittest.TestCase):
    def _make_pass_rec(
        self,
        rel_path: str = "Qwen3DecodeA5/k.pto",
        arch: str = "a5",
        level: str = "level3",
        variant: str = "raw",
        engine: str = "insert",
        modeled_loops: int = 2,
        pipe_all: int = 1,
    ) -> dict:
        return {
            "key": make_record_key(rel_path, arch, level, variant, engine),
            "category": "model",
            "rel_path": rel_path,
            "arch": arch,
            "level": level,
            "variant": variant,
            "engine": engine,
            "status": "PASS",
            "functions_analyzed": 1,
            "total_loops": modeled_loops,
            "modeled_loops": modeled_loops,
            "unmodeled_loops": 0,
            "has_dynamic_sync": False,
            "unmodeled_reasons": [],
            "counts": {"pipe_all_barriers": pipe_all},
        }

    def test_missing_manifest_record_fails(self) -> None:
        rec = self._make_pass_rec()
        manifest = build_manifest_payload([rec])
        report = compare_with_manifest([], manifest)
        self.assertFalse(report.ok)
        self.assertTrue(any("MISSING_RECORD" in item for item in report.failures))

    def test_pass_to_unknown_or_unsupported_fails(self) -> None:
        rec = self._make_pass_rec()
        manifest = build_manifest_payload([rec])

        degraded_unknown = dict(rec, status="UNKNOWN", has_dynamic_sync=True)
        rep1 = compare_with_manifest([degraded_unknown], manifest)
        self.assertFalse(rep1.ok)
        self.assertTrue(any("REGRESSION_FROM_PASS" in item for item in rep1.failures))

        degraded_unsup = dict(rec, status="UNSUPPORTED")
        rep2 = compare_with_manifest([degraded_unsup], manifest)
        self.assertFalse(rep2.ok)

    def test_expected_reject_wrong_diag_or_crash_fails(self) -> None:
        target = CorpusTarget("model", "ProDecodeA5/m.pto", "a5", "level3", ("bufid",))
        base_rec = classify_execution_result(
            target, "level3", "raw", "bufid", 1, f"error: {BUFID_MANUAL_SYNC_DIAG}", None
        )
        self.assertEqual(base_rec["status"], "EXPECTED_REJECT")
        manifest = build_manifest_payload([base_rec])

        crash_rec = classify_execution_result(
            target, "level3", "raw", "bufid", -6, "Assertion `x` failed", None
        )
        self.assertEqual(crash_rec["status"], "FAIL")
        rep_crash = compare_with_manifest([crash_rec], manifest)
        self.assertFalse(rep_crash.ok)
        self.assertTrue(any("EXPECTED_REJECT_BROKEN" in item for item in rep_crash.failures))

        wrong_diag_rec = classify_execution_result(
            target, "level3", "raw", "bufid", 1, f"error: {EXPLICIT_TMP_DIAG}", None
        )
        rep_diag = compare_with_manifest([wrong_diag_rec], manifest)
        self.assertFalse(rep_diag.ok)
        self.assertTrue(any("EXPECTED_REJECT_DIAG_CHANGED" in item for item in rep_diag.failures))

    def test_loop_coverage_regression_fails(self) -> None:
        base_rec = self._make_pass_rec(modeled_loops=3)
        manifest = build_manifest_payload([base_rec])
        curr_rec = self._make_pass_rec(modeled_loops=2)
        curr_rec["total_loops"] = 3
        curr_rec["unmodeled_loops"] = 1
        report = compare_with_manifest([curr_rec], manifest)
        self.assertFalse(report.ok)
        self.assertTrue(any("LOOP_COVERAGE_REGRESSION" in item for item in report.failures))

    def test_pipe_all_increase_is_trend_only_non_blocking(self) -> None:
        base_rec = self._make_pass_rec(pipe_all=1)
        manifest = build_manifest_payload([base_rec])
        curr_rec = self._make_pass_rec(pipe_all=4)
        report = compare_with_manifest([curr_rec], manifest)
        self.assertTrue(report.ok)
        self.assertTrue(any("PIPE_ALL_TREND" in note for note in report.trend_notes))

    def test_raw_level3_and_derived_level2_variants_distinct(self) -> None:
        k_raw = make_record_key("Qwen3DecodeA3/k.pto", "a3", "level3", "raw", "insert")
        k_l2 = make_record_key("Qwen3DecodeA3/k.pto", "a3", "level2", "l2_strip_addr", "insert")
        k_static = make_record_key(
            "Qwen3DecodeA3/k.pto", "a3", "level2", "l2_static_valid", "insert"
        )
        self.assertEqual(len({k_raw, k_l2, k_static}), 3)

        src = (
            "%0 = pto.alloc_tile addr = %c0 valid_row = %r valid_col = %c : "
            "!pto.tile_buf<loc=vec, dtype=f32, rows=32, cols=32, v_row=?, v_col=?>"
        )
        self.assertNotIn("addr = %c0", transform_l2_strip_addr(src))
        norm = transform_l2_static_valid(src)
        self.assertNotIn("addr = %c0", norm)
        self.assertNotIn("valid_row =", norm)
        self.assertIn("rows=32, cols=32, v_row=32, v_col=32", norm)

    def test_repo_model_corpus_inventory_count(self) -> None:
        targets = discover_corpus(REPO_ROOT / "test" / "samples")
        model_targets = [t for t in targets if t.category == "model"]
        a3_models = [t for t in model_targets if t.arch == "a3"]
        a5_models = [t for t in model_targets if t.arch == "a5"]
        raw_l3_runs = sum(len(t.engines) for t in model_targets)
        self.assertEqual(len(a3_models), 141)
        self.assertEqual(len(a5_models), 488)
        self.assertEqual(len(model_targets), 629)
        self.assertEqual(raw_l3_runs, 1746)


if __name__ == "__main__":
    unittest.main()
