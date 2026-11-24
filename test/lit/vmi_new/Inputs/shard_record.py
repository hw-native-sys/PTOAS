# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate phase records against a manifest and write one final shard record.

The final record may only be written after every phase named by the family
manifest produced a *fresh, passing* phase record.  Labels are explicit
(``--phase-record LABEL=PATH``) so a missing, duplicate, extra, or relabelled
phase cannot silently satisfy the contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import matrix_shard


def load_manifest(path: Path) -> dict:
    try:
        return matrix_shard.load_manifest(path)
    except matrix_shard.MatrixShardError as error:
        raise SystemExit(f"invalid manifest {path}: {error}") from error


def load_plan(manifest: dict, matrix: str, index: int, count: int):
    if manifest["matrix"] != matrix:
        raise SystemExit(f"manifest matrix={manifest['matrix']!r} != {matrix!r}")
    if manifest["shard_count"] != count:
        raise SystemExit(f"manifest shard_count={manifest['shard_count']} != {count}")
    phases = matrix_shard.manifest_phases(manifest)
    if not phases:
        raise SystemExit(f"manifest {manifest['matrix']!r} has no phase contract")
    plan = matrix_shard.plan_shard(matrix, manifest["rule_ids"], index, count,
                                   expected_count=manifest["total_rules"])
    if plan.domain_fingerprint != manifest["domain_fingerprint"]:
        raise SystemExit("manifest domain fingerprint does not match the requested shard")
    return plan, phases


def _read_record(path: Path) -> dict:
    try:
        record = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"phase did not write a valid record {path}: {error}") from error
    if not isinstance(record, dict):
        raise SystemExit(f"phase record {path} is not a JSON object")
    return record


def verify_record(plan, path: Path, expected_phases, *, label: str | None = None,
                  run_id: str | None = None, require_run_id: bool = False) -> dict:
    """Verify schema/status/identity and the exact phase set of one record."""
    prefix = f"phase {label!r} " if label is not None else ""
    record = _read_record(path)
    expected = plan.as_dict(status="pass")
    if record.get("schema") != matrix_shard.RECORD_SCHEMA:
        raise SystemExit(f"{prefix}record {path}: schema "
                         f"{record.get('schema')!r} != {matrix_shard.RECORD_SCHEMA}")
    if record.get("status") != "pass":
        raise SystemExit(f"{prefix}record {path}: status "
                         f"{record.get('status')!r} != 'pass'")
    for key in ("matrix", "shard_index", "shard_count", "total_rules",
                "domain_fingerprint", "rule_ids", "rule_ids_sha256", "rule_count"):
        if record.get(key) != expected.get(key):
            raise SystemExit(f"{prefix}record {path} differs from manifest at {key!r}")
    declared = record.get("phases")
    if not isinstance(declared, list) or not declared:
        raise SystemExit(f"{prefix}record {path}: phases must be a nonempty list")
    if expected_phases is not None and declared != list(expected_phases):
        raise SystemExit(f"{prefix}record {path}: phases {declared!r} != "
                         f"{list(expected_phases)}")
    if record.get("rule_count") != len(record.get("rule_ids", [])):
        raise SystemExit(f"{prefix}record {path}: rule_count does not match rule_ids")
    recorded_run = record.get("run_id")
    if require_run_id and not run_id:
        raise SystemExit("a run id is required but neither --run-id nor "
                         "PTOAS_LIT_RUN_ID was provided")
    if run_id is not None and recorded_run != run_id:
        raise SystemExit(f"{prefix}record {path}: run_id {recorded_run!r} != "
                         f"current run {run_id!r} (stale record)")
    return record


def _parse_phase_record(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise SystemExit(f"--phase-record must be LABEL=PATH, got {spec!r}")
    label, value = spec.split("=", 1)
    label = label.strip()
    if not label or not value:
        raise SystemExit(f"--phase-record must be LABEL=PATH, got {spec!r}")
    return label, Path(value)


def _phase_digest(record: dict) -> str:
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_phase(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    plan, phases = load_plan(manifest, args.matrix, args.shard_index, args.shard_count)
    expected = phases.get(args.phase, ()) if args.phase else None
    if args.phase and args.phase not in phases:
        raise SystemExit(f"unknown phase {args.phase!r}; expected {list(phases)}")
    verify_record(plan, args.record, expected, label=args.phase,
                  run_id=args.run_id)
    print(f"PHASE_RECORD_OK matrix={args.matrix} shard={plan.shard_index}/"
          f"{plan.shard_count} phase={args.phase or 'any'}", flush=True)
    return 0


def write_record(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    plan, phases = load_plan(manifest, args.matrix, args.shard_index, args.shard_count)
    run_id = args.run_id or os.environ.get("PTOAS_LIT_RUN_ID") or None
    if args.require_run_id and not run_id:
        raise SystemExit("write requires a fresh run id: pass --run-id or set "
                         "PTOAS_LIT_RUN_ID")
    if not args.phase_records:
        raise SystemExit("write requires at least one --phase-record LABEL=PATH")

    parsed: dict[str, Path] = {}
    for spec in args.phase_records:
        label, path = _parse_phase_record(spec)
        if label in parsed:
            raise SystemExit(f"duplicate phase label {label!r}")
        parsed[label] = path
    expected_labels = list(phases)
    if list(parsed) != expected_labels:
        missing = [label for label in expected_labels if label not in parsed]
        extra = [label for label in parsed if label not in phases]
        ordered = [label for label in parsed if label in phases]
        raise SystemExit(
            "phase record set does not match family manifest: "
            f"expected {expected_labels}, got {list(parsed)}"
            + (f"; missing {missing}" if missing else "")
            + (f"; extra {extra}" if extra else "")
            + (f"; order {ordered}" if not missing and not extra else ""))

    phase_records = []
    output = Path(args.out).resolve()
    for label in expected_labels:
        path = parsed[label]
        if path.resolve() == output:
            raise SystemExit(f"phase record {path} is the final output path")
        record = verify_record(plan, path, phases[label], label=label,
                               run_id=run_id, require_run_id=args.require_run_id)
        phase_records.append({
            "schema": matrix_shard.RECORD_SCHEMA,
            "status": "pass",
            "phase": label,
            "phases": list(phases[label]),
            "rule_ids_sha256": record["rule_ids_sha256"],
            "sha256": _phase_digest(record),
        })

    matrix_shard.write_record(args.out, plan, phases=expected_labels,
                              run_id=run_id, phase_records=phase_records)
    print(f"MATRIX_SHARD_OK matrix={args.matrix} shard={plan.shard_index}/{plan.shard_count} "
          f"rules={plan.rule_count} total_rules={plan.total_rules} "
          f"domain_fp={plan.domain_fingerprint} phases={','.join(expected_labels)}"
          + (f" run_id={run_id}" if run_id else ""), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("verify-phase", verify_phase), ("write", write_record)):
        sub = subparsers.add_parser(name)
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--matrix", required=True)
        sub.add_argument("--shard-index", type=int, required=True)
        sub.add_argument("--shard-count", type=int, required=True)
        sub.add_argument("--run-id", help="fresh run id; defaults to PTOAS_LIT_RUN_ID")
        sub.set_defaults(func=handler)
    verify_parser = subparsers.choices["verify-phase"]
    verify_parser.add_argument("--record", type=Path, required=True)
    verify_parser.add_argument("--phase", help="also require this exact family phase")
    write_parser = subparsers.choices["write"]
    write_parser.add_argument("--out", type=Path, required=True)
    write_parser.add_argument("--phase-record", dest="phase_records", action="append",
                              default=[], metavar="LABEL=PATH")
    write_parser.add_argument("--require-run-id", action="store_true")
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except matrix_shard.MatrixShardError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
