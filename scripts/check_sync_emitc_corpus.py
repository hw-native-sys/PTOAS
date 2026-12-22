#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Multi-engine TileOp + EmitC synchronization corpus scanner and CI ratchet.

Compiles the PTOAS model and sample direct-.pto corpus across sync engines
(InsertSync, UnifiedSync, and A5 BufidSync), analyzes emitted C++ using the
independent Layer-1 protocol checker (`emitc_sync_protocol.py`), and enforces
manifest-based non-regression gates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from emitc_sync_protocol import AnalysisResult, analyze_emitc_cpp  # noqa: E402


MANIFEST_SCHEMA_VERSION = 1

ENGINE_FLAGS: dict[str, str] = {
    "insert": "--enable-insert-sync",
    "unified": "--enable-unified-sync",
    "bufid": "--enable-bufid_sync",
}

ARCH_ENGINES: dict[str, tuple[str, ...]] = {
    "a3": ("insert", "unified"),
    "a5": ("insert", "unified", "bufid"),
}

SAMPLE_CORPUS_DIRS: tuple[str, ...] = (
    "Sync",
    "CommSync",
    "ConvPipeline",
    "Img2col",
    "MatMul",
    "FlashAttention",
    "FFN",
    "GQA",
)

A5_ONLY_SAMPLE_DIRS = frozenset({"ConvPipeline", "Img2col"})
A5_ONLY_SYNC_BASENAMES = frozenset({
    "decode_projection_incore_0",
    "rmsnorm_incore_0",
    "test_a5_buf_sync",
    "test_tmov_col_major_16x1_align_a5",
    "test_tmov_row_major_1x16_control_a5",
})

CRASH_MARKERS: tuple[str, ...] = (
    "Assertion ",
    "PLEASE submit a bug report",
    "Stack dump:",
    "Segmentation fault",
    "LLVM ERROR:",
    "UNREACHABLE executed",
    "Aborted",
)

EXPLICIT_TMP_DIAG = "requires explicit tmp"
STATIC_TCVT_TMP_DIAG = "requires static tile_buf shapes to materialize implicit tcvt tmp"
BUFID_MANUAL_SYNC_DIAG = "--enable-bufid_sync cannot be combined with manual"
BUFID_UNSUPPORTED_GET_DIAG = "bufid_sync cannot encode get_buf for unsupported pipe"
BUFID_UNSUPPORTED_RLS_DIAG = "bufid_sync cannot encode rls_buf for unsupported pipe"
FLAG_ID_OVERFLOW_DIAG = "fit within 16 hardware flag ids"
TASSIGN_SYNC_DIAG = "pto.tassign requires"
LEGACY_PARSE_DIAGS: tuple[str, ...] = (
    "expected 'v_row'",
    "expected non-function type",
)
LOC_PREFIX_RE = re.compile(r"^loc\([^)]*(?:\([^)]*\)[^)]*)*\):\s*")
ABS_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")

ADDR_STRIP_RE = re.compile(r" addr = %[A-Za-z0-9_]+")
VALID_OPERAND_STRIP_RE = re.compile(r" valid_row = %[A-Za-z0-9_]+ valid_col = %[A-Za-z0-9_]+")
VALID_SHAPE_STATIC_RE = re.compile(r"rows=([0-9]+), cols=([0-9]+), v_row=\?, v_col=\?")
TARGET_ARCH_A5_RE = re.compile(r'pto\.target_arch\s*=\s*"a5"')

STATUS_ORDER: dict[str, int] = {
    "PASS": 4,
    "UNKNOWN": 3,
    "EXPECTED_REJECT": 2,
    "UNSUPPORTED": 1,
    "FAIL": 0,
}


@dataclass(frozen=True)
class CorpusTarget:
    category: str
    rel_path: str
    arch: str
    level: str
    engines: tuple[str, ...]
    expect_invalid: bool = False


@dataclass
class ComparisonReport:
    ok: bool
    failures: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    trend_notes: list[str] = field(default_factory=list)


def make_record_key(rel_path: str, arch: str, level: str, variant: str, engine: str) -> str:
    return f"{rel_path}|{arch}|{level}|{variant}|{engine}"


def _is_model_dir(name: str) -> str | None:
    if name.startswith(("Qwen", "Deepseek")):
        if name.endswith("A3"):
            return "a3"
        if name.endswith("A5"):
            return "a5"
    return None


def _iter_direct_pto_files(sample_dir: Path) -> list[Path]:
    found: list[Path] = []
    for path in sorted(sample_dir.rglob("*.pto")):
        if "npu_validation" in path.parts:
            continue
        if path.name.endswith("-pto-ir.pto"):
            continue
        found.append(path)
    return found


def discover_corpus(samples_root: Path) -> list[CorpusTarget]:
    """Discover all model and sample direct-.pto targets under test/samples."""
    targets: list[CorpusTarget] = []
    if not samples_root.is_dir():
        return targets

    for entry in sorted(samples_root.iterdir()):
        if not entry.is_dir():
            continue
        model_arch = _is_model_dir(entry.name)
        if model_arch is None:
            continue
        for pto_file in _iter_direct_pto_files(entry):
            rel = pto_file.relative_to(samples_root).as_posix()
            targets.append(
                CorpusTarget(
                    category="model",
                    rel_path=rel,
                    arch=model_arch,
                    level="level3",
                    engines=ARCH_ENGINES[model_arch],
                )
            )

    for dir_name in SAMPLE_CORPUS_DIRS:
        sample_dir = samples_root / dir_name
        if not sample_dir.is_dir():
            continue
        for pto_file in _iter_direct_pto_files(sample_dir):
            rel = pto_file.relative_to(samples_root).as_posix()
            stem = pto_file.stem
            text = pto_file.read_text(encoding="utf-8", errors="replace")
            if dir_name in A5_ONLY_SAMPLE_DIRS:
                arch = "a5"
            elif dir_name == "Sync" and stem in A5_ONLY_SYNC_BASENAMES:
                arch = "a5"
            elif TARGET_ARCH_A5_RE.search(text):
                arch = "a5"
            else:
                arch = "a3"
            level = "level3" if (dir_name == "Sync" and " addr = " in text) else "level2"
            expect_invalid = stem.endswith(("_invalid", "_xfail"))
            targets.append(
                CorpusTarget(
                    category="sample",
                    rel_path=rel,
                    arch=arch,
                    level=level,
                    engines=ARCH_ENGINES[arch],
                    expect_invalid=expect_invalid,
                )
            )

    targets.sort(key=lambda item: item.rel_path)
    return targets


def transform_l2_strip_addr(pto_source: str) -> str:
    """Apply runop.sh level-3 to level-2 address stripping transform."""
    return ADDR_STRIP_RE.sub("", pto_source)


def transform_l2_static_valid(pto_source: str) -> str:
    """Apply runop.sh A3 level-2 static valid-shape normalization transform."""
    stripped = ADDR_STRIP_RE.sub("", pto_source)
    stripped = VALID_OPERAND_STRIP_RE.sub("", stripped)
    return VALID_SHAPE_STATIC_RE.sub(r"rows=\1, cols=\2, v_row=\1, v_col=\2", stripped)


def is_compiler_crash(returncode: int, stderr_text: str) -> bool:
    if returncode < 0 or returncode >= 128:
        return True
    return any(marker in stderr_text for marker in CRASH_MARKERS)


def summarize_diagnostic(stderr_text: str) -> str:
    lines = [line.strip() for line in stderr_text.splitlines() if line.strip()]
    chosen = ""
    for line in lines:
        if "error:" in line.lower() or line.startswith("Error:"):
            chosen = line
            break
    if not chosen and lines:
        chosen = lines[0]
    cleaned = LOC_PREFIX_RE.sub("", chosen)
    cleaned = ABS_PATH_RE.sub("<path>", cleaned)
    return cleaned[:240]


def match_unsupported_reason(
    target: CorpusTarget,
    engine: str,
    stderr_text: str,
) -> str | None:
    """Return canonical unsupported reason for documented non-crash limitations."""
    if engine == "bufid" and (
        BUFID_UNSUPPORTED_GET_DIAG in stderr_text
        or BUFID_UNSUPPORTED_RLS_DIAG in stderr_text
    ):
        return BUFID_UNSUPPORTED_GET_DIAG if BUFID_UNSUPPORTED_GET_DIAG in stderr_text else BUFID_UNSUPPORTED_RLS_DIAG
    if target.category == "sample" and target.rel_path.startswith("MatMul/"):
        for marker in LEGACY_PARSE_DIAGS:
            if marker in stderr_text:
                return f"legacy_ir:{marker}"
    return None


def match_expected_reject(
    target: CorpusTarget,
    variant: str,
    engine: str,
    stderr_text: str,
) -> str | None:
    """Return canonical expected diagnostic string if this rejection is a contract."""
    if engine == "bufid" and BUFID_MANUAL_SYNC_DIAG in stderr_text:
        return BUFID_MANUAL_SYNC_DIAG
    if target.expect_invalid and FLAG_ID_OVERFLOW_DIAG in stderr_text:
        return FLAG_ID_OVERFLOW_DIAG
    if TASSIGN_SYNC_DIAG in stderr_text:
        return TASSIGN_SYNC_DIAG
    if target.category == "model" and variant == "raw" and EXPLICIT_TMP_DIAG in stderr_text:
        return EXPLICIT_TMP_DIAG
    if (
        target.category == "model"
        and target.arch == "a3"
        and variant == "l2_strip_addr"
        and STATIC_TCVT_TMP_DIAG in stderr_text
    ):
        return STATIC_TCVT_TMP_DIAG
    return None


def classify_execution_result(
    target: CorpusTarget,
    level: str,
    variant: str,
    engine: str,
    returncode: int,
    stderr_text: str,
    analysis: AnalysisResult | None,
) -> dict[str, Any]:
    """Classify one ptoas + Layer-1 verification run into a manifest record."""
    key = make_record_key(target.rel_path, target.arch, level, variant, engine)
    base: dict[str, Any] = {
        "key": key,
        "category": target.category,
        "rel_path": target.rel_path,
        "arch": target.arch,
        "level": level,
        "variant": variant,
        "engine": engine,
    }

    if returncode != 0:
        diag_summary = summarize_diagnostic(stderr_text)
        if is_compiler_crash(returncode, stderr_text):
            base.update({
                "status": "FAIL",
                "failure_kind": "compile_crash",
                "returncode": returncode,
                "diag_summary": diag_summary,
            })
            return base

        expected_diag = match_expected_reject(target, variant, engine, stderr_text)
        if expected_diag is not None:
            base.update({
                "status": "EXPECTED_REJECT",
                "expected_diag": expected_diag,
                "diag_summary": diag_summary,
            })
            return base

        unsupported_reason = match_unsupported_reason(target, engine, stderr_text)
        if unsupported_reason is not None:
            base.update({
                "status": "UNSUPPORTED",
                "unsupported_reason": unsupported_reason,
                "diag_summary": diag_summary,
            })
            return base

        if target.expect_invalid:
            base.update({
                "status": "FAIL",
                "failure_kind": "unexpected_invalid_diag",
                "returncode": returncode,
                "diag_summary": diag_summary,
            })
            return base

        base.update({
            "status": "FAIL",
            "failure_kind": "compile_error",
            "returncode": returncode,
            "diag_summary": diag_summary,
        })
        return base

    if target.expect_invalid:
        base.update({
            "status": "FAIL",
            "failure_kind": "unexpected_compile_success",
            "diag_summary": "invalid testcase compiled unexpectedly",
        })
        return base

    assert analysis is not None
    counts = analysis.counts.to_dict()
    base.update({
        "functions_analyzed": analysis.functions_analyzed,
        "total_loops": analysis.total_loops,
        "modeled_loops": analysis.modeled_loops,
        "unmodeled_loops": analysis.unmodeled_loops,
        "has_dynamic_sync": analysis.has_dynamic_sync,
        "unmodeled_reasons": sorted(set(analysis.unmodeled_reasons)),
        "counts": counts,
    })

    if analysis.violations:
        violation_kinds: dict[str, int] = {}
        for item in analysis.violations:
            violation_kinds[item.kind] = violation_kinds.get(item.kind, 0) + 1
        base.update({
            "status": "FAIL",
            "failure_kind": "protocol_violation",
            "violation_count": len(analysis.violations),
            "violation_kinds": dict(sorted(violation_kinds.items())),
            "sample_violations": [
                f"{v.function}[{v.view}]:L{v.line}:{v.kind}:{v.detail}"
                for v in analysis.violations[:5]
            ],
        })
        return base

    if analysis.functions_analyzed == 0:
        base.update({
            "status": "UNKNOWN",
            "unmodeled_reasons": sorted(set(analysis.unmodeled_reasons + ["no_functions_extracted"])),
        })
        return base

    if not analysis.is_fully_modeled:
        base["status"] = "UNKNOWN"
        return base

    base["status"] = "PASS"
    return base


def _invoke_ptoas(
    ptoas_bin: str,
    pto_path: Path,
    arch: str,
    level: str,
    engine: str,
    timeout_sec: int,
) -> tuple[int, str, str]:
    cmd = [
        ptoas_bin,
        f"--pto-arch={arch}",
        f"--pto-level={level}",
        ENGINE_FLAGS[engine],
        str(pto_path),
        "-o",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout_sec}s"


def _run_one_target_engine(
    ptoas_bin: str,
    samples_root: Path,
    target: CorpusTarget,
    engine: str,
    timeout_sec: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    pto_path = samples_root / target.rel_path

    rc, stdout_cpp, stderr_txt = _invoke_ptoas(
        ptoas_bin, pto_path, target.arch, target.level, engine, timeout_sec
    )
    analysis = analyze_emitc_cpp(stdout_cpp, target.arch) if rc == 0 else None
    raw_rec = classify_execution_result(
        target, target.level, "raw", engine, rc, stderr_txt, analysis
    )
    records.append(raw_rec)

    if (
        target.category == "model"
        and target.level == "level3"
        and rc != 0
        and EXPLICIT_TMP_DIAG in stderr_txt
    ):
        source_text = pto_path.read_text(encoding="utf-8", errors="replace")
        with tempfile.TemporaryDirectory(prefix="ptoas_sync_m1_") as tmpdir:
            l2_path = Path(tmpdir) / "l2_strip_addr.pto"
            l2_path.write_text(transform_l2_strip_addr(source_text), encoding="utf-8")
            rc2, cpp2, err2 = _invoke_ptoas(
                ptoas_bin, l2_path, target.arch, "level2", engine, timeout_sec
            )
            analysis2 = analyze_emitc_cpp(cpp2, target.arch) if rc2 == 0 else None
            rec2 = classify_execution_result(
                target, "level2", "l2_strip_addr", engine, rc2, err2, analysis2
            )
            records.append(rec2)

            if target.arch == "a3" and rc2 != 0 and STATIC_TCVT_TMP_DIAG in err2:
                l2_static_path = Path(tmpdir) / "l2_static_valid.pto"
                l2_static_path.write_text(
                    transform_l2_static_valid(source_text), encoding="utf-8"
                )
                rc3, cpp3, err3 = _invoke_ptoas(
                    ptoas_bin, l2_static_path, target.arch, "level2", engine, timeout_sec
                )
                analysis3 = analyze_emitc_cpp(cpp3, target.arch) if rc3 == 0 else None
                rec3 = classify_execution_result(
                    target, "level2", "l2_static_valid", engine, rc3, err3, analysis3
                )
                records.append(rec3)

    return records


def build_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = {name: 0 for name in ("PASS", "UNKNOWN", "EXPECTED_REJECT", "UNSUPPORTED", "FAIL")}
    model_raw_l3 = 0
    model_derived_l2 = 0
    sample_records = 0
    total_loops = 0
    modeled_loops = 0
    unmodeled_loops = 0
    pipe_all_total = 0

    for rec in records:
        status = rec["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
        if rec["category"] == "model":
            if rec["variant"] == "raw" and rec["level"] == "level3":
                model_raw_l3 += 1
            else:
                model_derived_l2 += 1
        else:
            sample_records += 1

        total_loops += int(rec.get("total_loops", 0))
        modeled_loops += int(rec.get("modeled_loops", 0))
        unmodeled_loops += int(rec.get("unmodeled_loops", 0))
        counts = rec.get("counts")
        if isinstance(counts, dict):
            pipe_all_total += int(counts.get("pipe_all_barriers", 0))

    loop_ratio = round(modeled_loops / total_loops, 6) if total_loops > 0 else 1.0
    return {
        "total_records": len(records),
        "model_raw_level3_records": model_raw_l3,
        "model_derived_level2_records": model_derived_l2,
        "sample_records": sample_records,
        "status_counts": status_counts,
        "total_loops": total_loops,
        "modeled_loops": modeled_loops,
        "unmodeled_loops": unmodeled_loops,
        "modeled_loop_coverage_ratio": loop_ratio,
        "pipe_all_barriers_trend_only": pipe_all_total,
    }


def build_manifest_payload(records: list[dict[str, Any]]) -> dict[str, Any]:
    sorted_records = sorted(records, key=lambda rec: rec["key"])
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "summary": build_summary(sorted_records),
        "records": sorted_records,
    }


def format_manifest_json(payload: dict[str, Any]) -> str:
    """Serialize manifest with readable summary and 1-line-per-record diff friendliness."""
    summary_block = json.dumps(payload["summary"], indent=2)
    summary_indented = "\n".join(f"  {line}" for line in summary_block.splitlines())
    rec_lines = [
        "    " + json.dumps(rec, separators=(",", ":"))
        for rec in payload["records"]
    ]
    records_body = ",\n".join(rec_lines)
    return (
        "{\n"
        f'  "schema_version": {payload["schema_version"]},\n'
        f'  "summary": {summary_indented.lstrip()},\n'
        '  "records": [\n'
        f"{records_body}\n"
        "  ]\n"
        "}\n"
    )


def compare_with_manifest(
    current_records: list[dict[str, Any]],
    manifest_data: dict[str, Any],
    *,
    strict_zero_fail: bool = False,
) -> ComparisonReport:
    """Enforce the M1 CI blocking contract against a committed manifest."""
    failures: list[str] = []
    improvements: list[str] = []
    trend_notes: list[str] = []

    base_records_list = manifest_data.get("records", [])
    base_by_key = {rec["key"]: rec for rec in base_records_list}
    curr_by_key = {rec["key"]: rec for rec in current_records}

    for key, base_rec in sorted(base_by_key.items()):
        if key not in curr_by_key:
            failures.append(f"MISSING_RECORD: {key} (baseline status={base_rec['status']})")
            continue
        curr_rec = curr_by_key[key]
        base_status = base_rec["status"]
        curr_status = curr_rec["status"]

        if strict_zero_fail and curr_status == "FAIL":
            failures.append(
                f"STRICT_FAIL: {key} ({curr_rec.get('failure_kind', 'fail')}: "
                f"{curr_rec.get('diag_summary', '')})"
            )
            continue

        if base_status == "PASS" and curr_status != "PASS":
            failures.append(
                f"REGRESSION_FROM_PASS: {key} changed PASS -> {curr_status}"
            )
            continue

        if base_status == "UNKNOWN" and curr_status in ("UNSUPPORTED", "FAIL"):
            failures.append(
                f"REGRESSION_FROM_UNKNOWN: {key} changed UNKNOWN -> {curr_status}"
            )
            continue

        if base_status == "EXPECTED_REJECT":
            if curr_status == "EXPECTED_REJECT":
                base_diag = base_rec.get("expected_diag")
                curr_diag = curr_rec.get("expected_diag")
                if base_diag and curr_diag != base_diag:
                    failures.append(
                        f"EXPECTED_REJECT_DIAG_CHANGED: {key} expected '{base_diag}', got '{curr_diag}'"
                    )
            elif curr_status == "FAIL":
                failures.append(
                    f"EXPECTED_REJECT_BROKEN: {key} changed EXPECTED_REJECT -> FAIL "
                    f"({curr_rec.get('failure_kind', 'fail')}: {curr_rec.get('diag_summary', '')})"
                )
            elif curr_status == "UNSUPPORTED":
                failures.append(
                    f"EXPECTED_REJECT_DEGRADED: {key} changed EXPECTED_REJECT -> UNSUPPORTED"
                )
            else:
                improvements.append(f"IMPROVED: {key} changed EXPECTED_REJECT -> {curr_status}")
            continue

        if base_status == "UNSUPPORTED":
            if curr_status == "FAIL":
                failures.append(
                    f"REGRESSION_FROM_UNSUPPORTED: {key} changed UNSUPPORTED -> FAIL "
                    f"({curr_rec.get('failure_kind', 'fail')})"
                )
            elif curr_status in ("PASS", "UNKNOWN"):
                improvements.append(f"IMPROVED: {key} changed UNSUPPORTED -> {curr_status}")
            continue

        if base_status == "FAIL":
            if curr_status != "FAIL":
                improvements.append(f"FIXED: {key} changed FAIL -> {curr_status}")
            else:
                base_kind = base_rec.get("failure_kind", "")
                curr_kind = curr_rec.get("failure_kind", "")
                if base_kind != "compile_crash" and curr_kind == "compile_crash":
                    failures.append(f"NEW_CRASH: {key} degraded {base_kind} -> compile_crash")
                if base_kind == "protocol_violation" and curr_kind == "protocol_violation":
                    base_v = base_rec.get("violation_kinds", {})
                    curr_v = curr_rec.get("violation_kinds", {})
                    for vkind, vcount in sorted(curr_v.items()):
                        if vcount > base_v.get(vkind, 0):
                            failures.append(
                                f"VIOLATION_INCREASED: {key} {vkind} {base_v.get(vkind, 0)} -> {vcount}"
                            )
            continue

        if STATUS_ORDER.get(curr_status, -1) > STATUS_ORDER.get(base_status, -1):
            improvements.append(f"IMPROVED: {key} changed {base_status} -> {curr_status}")

    for key, curr_rec in sorted(curr_by_key.items()):
        if key in base_by_key:
            continue
        if curr_rec["status"] == "FAIL":
            failures.append(
                f"NEW_CASE_FAIL: {key} ({curr_rec.get('failure_kind', 'fail')}: "
                f"{curr_rec.get('diag_summary', '')})"
            )

    base_summary = manifest_data.get("summary") or build_summary(base_records_list)
    curr_summary = build_summary(current_records)

    base_modeled = int(base_summary.get("modeled_loops", 0))
    curr_modeled = int(curr_summary.get("modeled_loops", 0))
    base_ratio = float(base_summary.get("modeled_loop_coverage_ratio", 1.0))
    curr_ratio = float(curr_summary.get("modeled_loop_coverage_ratio", 1.0))

    if curr_modeled < base_modeled or curr_ratio + 1e-9 < base_ratio:
        failures.append(
            "LOOP_COVERAGE_REGRESSION: modeled loops dropped from "
            f"{base_modeled} ({base_ratio:.4f}) to {curr_modeled} ({curr_ratio:.4f})"
        )

    base_pipe_all = int(base_summary.get("pipe_all_barriers_trend_only", 0))
    curr_pipe_all = int(curr_summary.get("pipe_all_barriers_trend_only", 0))
    if curr_pipe_all != base_pipe_all:
        delta = curr_pipe_all - base_pipe_all
        trend_notes.append(
            f"PIPE_ALL_TREND (non-blocking): {base_pipe_all} -> {curr_pipe_all} ({delta:+d})"
        )

    return ComparisonReport(
        ok=len(failures) == 0,
        failures=failures,
        improvements=improvements,
        trend_notes=trend_notes,
    )


def run_corpus_sweep(
    ptoas_bin: str,
    samples_root: Path,
    jobs: int,
    timeout_sec: int,
    path_filter: str | None = None,
) -> list[dict[str, Any]]:
    targets = discover_corpus(samples_root)
    if path_filter:
        targets = [t for t in targets if path_filter in t.rel_path]

    work_items: list[tuple[CorpusTarget, str]] = [
        (target, engine)
        for target in targets
        for engine in target.engines
    ]
    records: list[dict[str, Any]] = []
    max_workers = max(1, jobs)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                _run_one_target_engine,
                ptoas_bin,
                samples_root,
                target,
                engine,
                timeout_sec,
            )
            for target, engine in work_items
        ]
        for future in as_completed(futures):
            records.extend(future.result())

    records.sort(key=lambda rec: rec["key"])
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run TileOp + EmitC multi-engine sync corpus verification."
    )
    parser.add_argument("--ptoas-bin", required=True, help="Path to ptoas binary.")
    parser.add_argument(
        "--samples-root",
        default=str(SCRIPT_DIR.parent / "test" / "samples"),
        help="Path to test/samples directory.",
    )
    parser.add_argument(
        "--manifest",
        default=str(SCRIPT_DIR.parent / "test" / "samples" / "sync_emitc_manifest.json"),
        help="Path to baseline manifest JSON.",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Write sweep results to --manifest instead of gating against it.",
    )
    parser.add_argument(
        "--strict-zero-fail",
        action="store_true",
        help="Fail CI if any record has status FAIL even when present in baseline.",
    )
    parser.add_argument(
        "--report-out",
        default="",
        help="Optional path to write full JSON sweep payload.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel worker threads for ptoas invocations.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Per-invocation ptoas timeout in seconds.",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Substring filter on rel_path (debugging only; invalid for manifest gate).",
    )
    args = parser.parse_args(argv)

    samples_root = Path(args.samples_root).resolve()
    manifest_path = Path(args.manifest).resolve()

    if args.filter and not args.update_manifest:
        print(
            "WARNING: --filter is active; missing manifest entries will still fail verification.",
            file=sys.stderr,
        )

    records = run_corpus_sweep(
        ptoas_bin=args.ptoas_bin,
        samples_root=samples_root,
        jobs=args.jobs,
        timeout_sec=args.timeout,
        path_filter=args.filter or None,
    )
    payload = build_manifest_payload(records)
    summary = payload["summary"]

    print(
        "EmitC sync corpus summary: "
        f"total={summary['total_records']} "
        f"(model_raw_l3={summary['model_raw_level3_records']}, "
        f"model_derived_l2={summary['model_derived_level2_records']}, "
        f"samples={summary['sample_records']}) "
        f"statuses={summary['status_counts']} "
        f"modeled_loops={summary['modeled_loops']}/{summary['total_loops']} "
        f"({summary['modeled_loop_coverage_ratio']:.4f}) "
        f"pipe_all_trend={summary['pipe_all_barriers_trend_only']}"
    )

    if args.report_out:
        out_path = Path(args.report_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(format_manifest_json(payload), encoding="utf-8")

    if args.update_manifest:
        if args.filter:
            print("ERROR: refusing to --update-manifest with --filter active.", file=sys.stderr)
            return 2
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(format_manifest_json(payload), encoding="utf-8")
        print(f"Updated manifest: {manifest_path}")
        return 0

    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = compare_with_manifest(
        records, manifest_data, strict_zero_fail=args.strict_zero_fail
    )

    for note in report.trend_notes:
        print(f"[TREND] {note}")
    for imp in report.improvements[:20]:
        print(f"[IMPROVED] {imp}")
    if len(report.improvements) > 20:
        print(f"[IMPROVED] ... and {len(report.improvements) - 20} more")

    if not report.ok:
        print(f"FAIL: {len(report.failures)} sync guardrail regression(s) detected:", file=sys.stderr)
        for fail in report.failures[:50]:
            print(f"  - {fail}", file=sys.stderr)
        if len(report.failures) > 50:
            print(f"  ... and {len(report.failures) - 50} more", file=sys.stderr)
        return 1

    print("PASS: all EmitC sync corpus guardrail contracts satisfied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
