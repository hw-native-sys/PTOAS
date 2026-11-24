# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Aggregate real llvm-lit ``%t/shard.json`` records into a coverage verdict.

Run this after a fresh llvm-lit invocation whose test output root was selected
with ``PTOAS_LIT_OUTPUT_ROOT``.  (LLVM lit's own ``--output`` option writes a
JSON test-result file, not a test output root.)  Every final record must carry
the same fresh ``PTOAS_LIT_RUN_ID``; a stale record from an earlier run is
rejected even when it sits in the output tree.  The merge gate then requires
exactly one passing record for every planned shard of every manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matrix_shard


def load_output_records(root: Path) -> list[dict]:
    if not root.is_dir():
        raise SystemExit(f"lit output directory does not exist: {root}")
    paths = sorted(root.rglob("shard.json"))
    if not paths:
        raise SystemExit(f"no shard.json records under lit output {root}")
    records = []
    for path in paths:
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"cannot read lit record {path}: {error}") from error
        if not isinstance(record, dict):
            raise SystemExit(f"lit record {path} is not a JSON object")
        record["_path"] = str(path)
        records.append(record)
    return records


def load_manifests(directory: Path) -> dict[str, dict]:
    if not directory.is_dir():
        raise SystemExit(f"manifest directory does not exist: {directory}")
    manifests = {}
    for path in sorted(directory.glob("*.json")):
        manifest = matrix_shard.load_manifest(path)
        matrix = manifest["matrix"]
        if matrix in manifests:
            raise SystemExit(f"duplicate manifest for matrix {matrix!r}")
        manifests[matrix] = manifest
    if not manifests:
        raise SystemExit(f"no family manifests in {directory}")
    return manifests


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lit-output", type=Path, required=True,
                        help="fresh lit test output root selected by "
                             "PTOAS_LIT_OUTPUT_ROOT; scanned for shard.json")
    parser.add_argument("--manifest-dir", type=Path,
                        default=here.parent / "manifests",
                        help="family manifest directory "
                             "(default: the vmi_new/manifests sibling)")
    parser.add_argument("--run-id", default=os.environ.get("PTOAS_LIT_RUN_ID"),
                        help="run id shared with the lit invocation; defaults to "
                             "PTOAS_LIT_RUN_ID.  Aggregation requires an explicit "
                             "id even though ordinary lit runs generate one.")
    parser.add_argument("--family", action="append",
                        help="aggregate only these matrices (default: every manifest)")
    args = parser.parse_args(argv)
    if not args.run_id:
        raise SystemExit("aggregation requires --run-id or PTOAS_LIT_RUN_ID")
    manifests = load_manifests(args.manifest_dir)
    families = args.family or list(manifests)
    unknown = [matrix for matrix in families if matrix not in manifests]
    if unknown:
        raise SystemExit(f"unknown family/families: {unknown}")

    records = load_output_records(args.lit_output)
    by_matrix: dict[str, list[dict]] = {}
    errors: list[str] = []
    for record in records:
        matrix = record.get("matrix")
        origin = record.get("_path", "<record>")
        if matrix not in manifests:
            errors.append(f"{origin}: unknown matrix {matrix!r}")
            continue
        if matrix not in families:
            continue
        if record.get("run_id") != args.run_id:
            errors.append(f"{origin}: stale record run_id "
                          f"{record.get('run_id')!r} != {args.run_id!r}")
            continue
        by_matrix.setdefault(matrix, []).append(record)

    for matrix in families:
        family_records = by_matrix.get(matrix, [])
        if not family_records:
            errors.append(f"{matrix}: no fresh record under {args.lit_output}")
            continue
        try:
            summary = matrix_shard.accept_merged(
                manifests[matrix], family_records, expected_run_id=args.run_id)
        except matrix_shard.MatrixShardError as error:
            errors.append(f"{matrix}: {error}")
            continue
        print(f"LIT_AGGREGATE_OK matrix={matrix} shards={summary['shards']} "
              f"rules={summary['rules']} domain_fp={summary['domain_fingerprint']} "
              f"run_id={args.run_id}", flush=True)
    if errors:
        print("LIT_AGGREGATE_REJECT:\n- " + "\n- ".join(errors), file=sys.stderr)
        return 2
    print(f"LIT_AGGREGATE_ALL_OK families={len(families)} run_id={args.run_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
