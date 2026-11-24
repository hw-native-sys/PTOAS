# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Deterministic whole-domain sharding for exhaustive VMIPAT lit matrices.

The helper is deliberately generator-free so its partition and acceptance
algorithm can be unit tested without importing ``tools/vmipat-gen``.  A matrix
checker first validates its *complete* legal domain and unique stable IDs, then
calls :func:`plan_all`/:func:`resolve_shard`.  Shards are contiguous balanced
slices of the lexicographically sorted IDs, which makes the plan independent of
generator enumeration order.

Every shard run writes a record containing the exact rule IDs it executed.  The
merge gate requires one record per planned shard, rejects duplicates and
missing shards, rejects a different domain fingerprint, and rebuilds the full
sorted ID list from the records to prove there is no overlap or omission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

SCHEMA = "ptoas-vmipat-matrix-shard/v1"
RECORD_SCHEMA = "ptoas-vmipat-matrix-shard-record/v1"
_FINGERPRINT_DOMAIN = b"PTOAS-VMIPAT-MATRIX-SHARD-v1\0"

# The exact, ordered phase set one final shard record must prove.  A phase
# label is the lit-visible phase (one checker invocation); its value is the
# ordered set of sub-phases the checker itself reports in the phase record.
# The manifest must repeat this contract, but the fixed entry is authoritative:
# a manifest cannot add, remove, or relabel a phase or sub-phase.
FAMILY_PHASES: dict[str, dict[str, tuple[str, ...]]] = {
    "group_store_exact_graphs": {
        "exact": ("semantics", "physical", "roots"),
    },
    "group_packed_store": {
        "graphs": ("semantics", "physical"),
        "roots-strict": ("roots-strict",),
        "roots-default": ("roots-default",),
    },
    "zip_unzip_graphs": {
        "assigned": ("logical-bytes", "physical", "assigned"),
    },
    "reductions_graphs": {
        "reductions": ("physical", "selected", "unassigned", "default"),
    },
    "channel_split_matrix": {
        "split-snapshot": ("split-snapshot",),
        "split-check": ("split-check",),
        "merge-snapshot": ("merge-snapshot",),
        "merge-check": ("merge-check",),
    },
    "group_load_dense": {
        "roots": ("semantics", "physical", "forced", "natural", "envelope"),
    },
    "residual_mask_matrix": {
        "graph": ("domain", "semantics", "physical"),
        "strict": ("domain", "semantics", "physical",
                   "direct-strict", "assigned-strict"),
        "default": ("domain", "semantics", "physical",
                    "direct-default", "assigned-default"),
    },
    # The producer families are fixed public contracts too.  Their manifests
    # and phase records must name these exact sub-phases; a manifest cannot
    # redefine the contract by editing its own ``phases`` object.
    "producer_rules": {
        "strict": ("physical", "direct", "assigned", "lowered"),
    },
    "producer_unassigned": {
        "unassigned": ("assignment", "lowered"),
    },
}


class MatrixShardError(ValueError):
    """A domain, shard plan, or merged-acceptance invariant was violated."""


def _require_text(value: str, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise MatrixShardError(f"{what} must be a nonempty string")
    if "\0" in value or "\n" in value or "\r" in value:
        raise MatrixShardError(f"{what} contains a forbidden character: {value!r}")
    return value


def _validate_phase_map(phases, what: str = "phase set") -> dict[str, tuple[str, ...]]:
    """Validate ``{phase_label: (ordered sub-phase labels)}`` and return a copy."""
    if not isinstance(phases, dict) or not phases:
        raise MatrixShardError(f"{what} must be a nonempty object")
    result: dict[str, tuple[str, ...]] = {}
    for label, subphases in phases.items():
        label = _require_text(label, f"{what} label")
        if label in result:
            raise MatrixShardError(f"{what} has duplicate label {label!r}")
        if isinstance(subphases, str) or not isinstance(subphases, (list, tuple)):
            raise MatrixShardError(f"{what}[{label!r}] must be a list of sub-phase labels")
        checked = tuple(_require_text(item, f"{what}[{label!r}] sub-phase")
                        for item in subphases)
        if not checked:
            raise MatrixShardError(f"{what}[{label!r}] must be nonempty")
        if len(set(checked)) != len(checked):
            raise MatrixShardError(f"{what}[{label!r}] has duplicate sub-phases")
        result[label] = checked
    return result


def family_phases(matrix: str) -> dict[str, tuple[str, ...]] | None:
    """Return the immutable phase contract for a known product family."""
    phases = FAMILY_PHASES.get(matrix)
    return dict(phases) if phases is not None else None


def manifest_phases(manifest: dict) -> dict[str, tuple[str, ...]] | None:
    """Validate the manifest phase contract, returning it when present."""
    matrix = manifest.get("matrix") if isinstance(manifest, dict) else None
    expected = FAMILY_PHASES.get(matrix) if isinstance(matrix, str) else None
    if expected is not None:
        actual = _validate_phase_map(manifest.get("phases"), "manifest phase set")
        if actual != expected:
            raise MatrixShardError(
                f"manifest phase set for {matrix!r} is "
                f"{dict(actual)!r} != {dict(expected)!r}")
        # Use the canonical family order, not JSON sort order.
        return dict(expected)
    if "phases" not in manifest:
        return None
    actual = _validate_phase_map(manifest.get("phases"), "manifest phase set")
    shards = manifest.get("shards")
    if isinstance(shards, list) and shards and isinstance(shards[0], dict):
        declared = shards[0].get("phases")
        if (isinstance(declared, list) and len(declared) == len(actual)
                and set(declared) == set(actual)):
            return {label: actual[label] for label in declared}
    return actual


def canonical_rule_ids(ids: Iterable[str]) -> tuple[str, ...]:
    """Return sorted unique stable IDs, rejecting duplicates and empty domains."""
    checked = tuple(_require_text(rule_id, "rule ID") for rule_id in ids)
    if not checked:
        raise MatrixShardError("rule domain is empty")
    seen: set[str] = set()
    for rule_id in checked:
        if rule_id in seen:
            raise MatrixShardError(f"duplicate stable rule ID: {rule_id}")
        seen.add(rule_id)
    return tuple(sorted(checked))


def validate_domain(ids: Iterable[str], expected_count: int | None = None) -> tuple[str, ...]:
    """Validate uniqueness/count before any shard is selected."""
    canonical = canonical_rule_ids(ids)
    if expected_count is not None and len(canonical) != expected_count:
        raise MatrixShardError(
            f"complete domain has {len(canonical)} rules, expected {expected_count}")
    return canonical


def _update_digest(digest, value: str) -> None:
    digest.update(value.encode("utf-8"))
    digest.update(b"\0")


def domain_fingerprint(matrix: str, ids: Sequence[str]) -> str:
    """Fingerprint the matrix name and the complete sorted rule-ID domain."""
    matrix = _require_text(matrix, "matrix")
    digest = hashlib.sha256()
    digest.update(_FINGERPRINT_DOMAIN)
    _update_digest(digest, matrix)
    digest.update(str(len(ids)).encode("ascii") + b"\0")
    for rule_id in ids:
        _update_digest(digest, rule_id)
    return digest.hexdigest()


def rule_ids_sha256(ids: Sequence[str]) -> str:
    """Digest one shard's exact ordered ID list."""
    digest = hashlib.sha256()
    for rule_id in ids:
        _update_digest(digest, rule_id)
    return digest.hexdigest()


def shard_bounds(total: int, shard_count: int, shard_index: int) -> tuple[int, int]:
    """Balanced contiguous bounds [start, end) for one shard."""
    if not isinstance(total, int) or total < 0:
        raise MatrixShardError(f"total rule count must be a nonnegative integer: {total!r}")
    if not isinstance(shard_count, int) or shard_count < 1:
        raise MatrixShardError(f"shard count must be a positive integer: {shard_count!r}")
    if not isinstance(shard_index, int) or not 0 <= shard_index < shard_count:
        raise MatrixShardError(
            f"shard index must be in [0, {shard_count}): {shard_index!r}")
    start = total * shard_index // shard_count
    end = total * (shard_index + 1) // shard_count
    return start, end


@dataclass(frozen=True)
class ShardPlan:
    """One row of a shard plan plus its machine-checkable record."""

    matrix: str
    shard_index: int
    shard_count: int
    total_rules: int
    start: int
    end: int
    rule_ids: tuple[str, ...]
    domain_fingerprint: str

    @property
    def rule_count(self) -> int:
        return len(self.rule_ids)

    def as_dict(self, *, status: str | None = None) -> dict:
        data = {
            "shard_index": self.shard_index,
            "shard_count": self.shard_count,
            "total_rules": self.total_rules,
            "first_index": self.start,
            "last_index": self.end,
            "rule_count": self.rule_count,
            "first_id": self.rule_ids[0] if self.rule_ids else None,
            "last_id": self.rule_ids[-1] if self.rule_ids else None,
            "rule_ids_sha256": rule_ids_sha256(self.rule_ids),
            "rule_ids": list(self.rule_ids),
        }
        if status is not None:
            data.update(schema=RECORD_SCHEMA, matrix=self.matrix,
                        domain_fingerprint=self.domain_fingerprint, status=status)
        return data

    def marker(self, prefix: str = "MATRIX_SHARD_PHASE_OK") -> str:
        return (f"{prefix} matrix={self.matrix} shard={self.shard_index}/{self.shard_count} "
                f"rules={self.rule_count} total_rules={self.total_rules} "
                f"domain_fp={self.domain_fingerprint}")


def _plan_canonical(matrix: str, canonical: Sequence[str], shard_count: int,
                    shard_index: int) -> ShardPlan:
    start, end = shard_bounds(len(canonical), shard_count, shard_index)
    return ShardPlan(matrix=matrix, shard_index=shard_index, shard_count=shard_count,
                     total_rules=len(canonical), start=start, end=end,
                     rule_ids=tuple(canonical[start:end]),
                     domain_fingerprint=domain_fingerprint(matrix, canonical))


def plan_all(matrix: str, ids: Iterable[str], shard_count: int,
             expected_count: int | None = None) -> tuple[tuple[str, ...], tuple[ShardPlan, ...]]:
    """Validate the full domain once, then produce every shard plan."""
    canonical = validate_domain(ids, expected_count)
    plans = tuple(_plan_canonical(matrix, canonical, shard_count, index)
                  for index in range(shard_count))
    covered = [rule_id for plan in plans for rule_id in plan.rule_ids]
    if tuple(covered) != canonical:
        raise MatrixShardError("internal shard partition is not a complete permutation")
    return canonical, plans


def plan_shard(matrix: str, ids: Iterable[str], shard_index: int, shard_count: int,
               expected_count: int | None = None) -> ShardPlan:
    canonical = validate_domain(ids, expected_count)
    return _plan_canonical(matrix, canonical, shard_count, shard_index)


def add_shard_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--shard-index", type=int,
                        help="zero-based shard index; requires --shard-count")
    parser.add_argument("--shard-count", type=int,
                        help="number of independent shards for this matrix")
    parser.add_argument("--shard-record", type=Path,
                        help="write this shard's pass record as JSON")


def resolve_shard(matrix: str, rules: Sequence, args: argparse.Namespace,
                  expected_count: int | None = None) -> tuple[ShardPlan | None, list]:
    """Select one shard after the caller has validated the complete domain.

    Returns ``(None, list(rules))`` when shard flags are absent, preserving the
    original unsharded checker path.  The record is intentionally *not* written
    here: it may only exist after every check in the shard completed.
    """
    index = getattr(args, "shard_index", None)
    count = getattr(args, "shard_count", None)
    if index is None and count is None:
        return None, list(rules)
    if index is None or count is None:
        raise MatrixShardError("--shard-index and --shard-count must be used together")
    ids = [getattr(rule, "pattern", None) for rule in rules]
    if any(not isinstance(rule_id, str) or not rule_id for rule_id in ids):
        raise MatrixShardError("every rule must expose a nonempty stable 'pattern' ID")
    plan = plan_shard(matrix, ids, index, count, expected_count)
    by_id = {rule_id: rule for rule_id, rule in zip(ids, rules)}
    if len(by_id) != len(ids):
        raise MatrixShardError("rule objects do not have unique stable IDs")
    return plan, [by_id[rule_id] for rule_id in plan.rule_ids]


def write_json(path: Path | str, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def write_record(path: Path | str, plan: ShardPlan, *, status: str = "pass",
                 phases: Sequence[str] = (), run_id: str | None = None,
                 phase_records: Sequence[dict] = ()) -> None:
    """Write one pass record; a record without a phase set is never accepted."""
    if status != "pass":
        raise MatrixShardError(f"record status must be 'pass', not {status!r}")
    if run_id is None:
        run_id = os.environ.get("PTOAS_LIT_RUN_ID") or None
    checked = tuple(_require_text(phase, "record phase") for phase in phases)
    if not checked:
        raise MatrixShardError("record requires at least one phase")
    if len(set(checked)) != len(checked):
        raise MatrixShardError("record has duplicate phases")
    payload = plan.as_dict(status=status)
    payload["phases"] = list(checked)
    if run_id is not None:
        payload["run_id"] = _require_text(run_id, "run id")
    if phase_records:
        payload["phase_records"] = list(phase_records)
    write_json(path, payload)


def manifest_dict(matrix: str, canonical: Sequence[str],
                  plans: Sequence[ShardPlan],
                  phases: dict[str, Sequence[str]] | None = None) -> dict:
    if phases is None:
        phases = FAMILY_PHASES.get(matrix)
    normalized = (_validate_phase_map(phases, "manifest phase set")
                  if phases is not None else None)
    shards = [plan.as_dict() for plan in plans]
    if normalized is not None:
        for shard in shards:
            shard["phases"] = list(normalized)
    payload = {
        "schema": SCHEMA,
        "matrix": matrix,
        "shard_count": len(plans),
        "total_rules": len(canonical),
        "domain_fingerprint": domain_fingerprint(matrix, canonical),
        "rule_ids_sha256": rule_ids_sha256(canonical),
        "rule_ids": list(canonical),
        "shards": shards,
    }
    if normalized is not None:
        payload["phases"] = {label: list(subphases)
                             for label, subphases in normalized.items()}
    return payload


def verify_manifest(manifest: dict) -> tuple[tuple[str, ...], tuple[dict, ...]]:
    """Check a manifest's internal partition before trusting it."""
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise MatrixShardError(f"manifest schema must be {SCHEMA}")
    matrix = _require_text(manifest.get("matrix"), "manifest matrix")
    phase_map = manifest_phases(manifest)
    shard_count = manifest.get("shard_count")
    if not isinstance(shard_count, int) or shard_count < 1:
        raise MatrixShardError("manifest shard_count must be a positive integer")
    rule_ids = manifest.get("rule_ids")
    if not isinstance(rule_ids, list):
        raise MatrixShardError("manifest rule_ids must be a list")
    canonical = validate_domain(rule_ids, manifest.get("total_rules"))
    if domain_fingerprint(matrix, canonical) != manifest.get("domain_fingerprint"):
        raise MatrixShardError("manifest domain fingerprint does not match its rule IDs")
    if rule_ids_sha256(canonical) != manifest.get("rule_ids_sha256"):
        raise MatrixShardError("manifest full rule-ID digest does not match its rule IDs")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or len(shards) != shard_count:
        raise MatrixShardError("manifest shard list length differs from shard_count")
    for index, shard in enumerate(shards):
        if not isinstance(shard, dict):
            raise MatrixShardError(f"manifest shard {index} is not an object")
        expected = _plan_canonical(matrix, canonical, shard_count, index)
        if shard.get("shard_index") != index:
            raise MatrixShardError(f"manifest shard {index} has index {shard.get('shard_index')!r}")
        if shard.get("rule_ids") != list(expected.rule_ids):
            raise MatrixShardError(f"manifest shard {index} rule IDs do not match the partition")
        if shard.get("rule_ids_sha256") != rule_ids_sha256(expected.rule_ids):
            raise MatrixShardError(f"manifest shard {index} digest does not match its rule IDs")
        if shard.get("rule_count") != expected.rule_count:
            raise MatrixShardError(f"manifest shard {index} rule count differs")
        if shard.get("total_rules") != len(canonical):
            raise MatrixShardError(f"manifest shard {index} total_rules differs")
        if phase_map is not None:
            if shard.get("phases") != list(phase_map):
                raise MatrixShardError(
                    f"manifest shard {index} phases {shard.get('phases')!r} != "
                    f"{list(phase_map)}")
    return canonical, tuple(shards)


def load_manifest(path: Path | str) -> dict:
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise MatrixShardError(f"cannot read manifest {path}: {error}") from error
    verify_manifest(payload)
    return payload


def load_records(records_dir: Path | str) -> list[dict]:
    records_dir = Path(records_dir)
    if not records_dir.is_dir():
        raise MatrixShardError(f"records directory does not exist: {records_dir}")
    records = []
    for path in sorted(records_dir.glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise MatrixShardError(f"cannot read record {path}: {error}") from error
        if not isinstance(record, dict):
            raise MatrixShardError(f"record {path} is not an object")
        record["_path"] = str(path)
        records.append(record)
    if not records:
        raise MatrixShardError(f"records directory is empty: {records_dir}")
    return records


def accept_merged(manifest: dict, records: Sequence[dict], *,
                  expected_run_id: str | None = None) -> dict:
    """Accept a merge only when every planned shard ran exactly once and passed."""
    canonical, shards = verify_manifest(manifest)
    matrix = manifest["matrix"]
    shard_count = manifest["shard_count"]
    expected_fp = manifest["domain_fingerprint"]
    phase_map = manifest_phases(manifest)
    errors: list[str] = []
    by_index: dict[int, dict] = {}
    for record in records:
        origin = record.get("_path", "<record>")
        index = record.get("shard_index")
        if not isinstance(index, int) or not 0 <= index < shard_count:
            errors.append(f"{origin}: invalid shard_index {index!r}")
            continue
        if index in by_index:
            errors.append(f"{origin}: duplicate shard_index {index} "
                          f"(also {by_index[index].get('_path', '<record>')})")
            continue
        by_index[index] = record
        if record.get("schema") != RECORD_SCHEMA:
            errors.append(f"{origin}: schema is not {RECORD_SCHEMA}")
        if record.get("matrix") != matrix:
            errors.append(f"{origin}: matrix {record.get('matrix')!r} != {matrix!r}")
        if record.get("shard_count") != shard_count:
            errors.append(f"{origin}: shard_count {record.get('shard_count')!r} != {shard_count}")
        if record.get("total_rules") != len(canonical):
            errors.append(f"{origin}: total_rules {record.get('total_rules')!r} != {len(canonical)}")
        if record.get("domain_fingerprint") != expected_fp:
            errors.append(f"{origin}: different domain fingerprint")
        if record.get("status") != "pass":
            errors.append(f"{origin}: status is {record.get('status')!r}, not 'pass'")
        if expected_run_id is not None:
            if record.get("run_id") != expected_run_id:
                errors.append(f"{origin}: run_id {record.get('run_id')!r} != "
                              f"expected {expected_run_id!r}")
        if phase_map is not None:
            labels = list(phase_map)
            if record.get("phases") != labels:
                errors.append(f"{origin}: phases {record.get('phases')!r} != {labels}")
            phase_records = record.get("phase_records")
            if not isinstance(phase_records, list):
                errors.append(f"{origin}: missing phase_records list")
            else:
                seen = [item.get("phase") for item in phase_records
                        if isinstance(item, dict)]
                if seen != labels:
                    errors.append(f"{origin}: phase record labels {seen!r} != {labels}")
                for item in phase_records:
                    if not isinstance(item, dict):
                        continue
                    label = item.get("phase")
                    if item.get("schema") != RECORD_SCHEMA or item.get("status") != "pass":
                        errors.append(f"{origin}: phase {label!r} lacks a passing record schema")
                    if label in phase_map and item.get("phases") != list(phase_map[label]):
                        errors.append(f"{origin}: phase {label!r} sub-phases "
                                      f"{item.get('phases')!r} != {list(phase_map[label])}")
                    if item.get("rule_ids_sha256") != shards[index].get("rule_ids_sha256"):
                        errors.append(f"{origin}: phase {label!r} rule digest differs "
                                      "from the shard plan")
        expected = shards[index]
        if record.get("rule_ids") != expected.get("rule_ids"):
            errors.append(f"{origin}: rule ID list differs from shard {index} plan")
        if record.get("rule_ids_sha256") != expected.get("rule_ids_sha256"):
            errors.append(f"{origin}: rule-ID digest differs from shard {index} plan")
        if record.get("rule_count") != expected.get("rule_count"):
            errors.append(f"{origin}: rule_count differs from shard {index} plan")
    missing = sorted(set(range(shard_count)) - set(by_index))
    if missing:
        shown = ",".join(map(str, missing[:12]))
        errors.append(f"missing {len(missing)} shard record(s): {shown}"
                      + ("..." if len(missing) > 12 else ""))
    merged = [rule_id for index in sorted(by_index)
              for rule_id in by_index[index].get("rule_ids", [])]
    if merged != list(canonical):
        if len(merged) != len(canonical):
            errors.append(f"merged rules={len(merged)}, domain rules={len(canonical)}")
        else:
            errors.append("merged rule IDs differ from the canonical domain "
                          "(duplicate or unexpected shard content)")
    if errors:
        raise MatrixShardError("merged acceptance rejected:\n- " + "\n- ".join(errors))
    return {"matrix": matrix, "shards": shard_count, "rules": len(canonical),
            "domain_fingerprint": expected_fp}


def _read_ids(path: Path) -> list[str]:
    text = path.read_text()
    if path.suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict):
            payload = payload.get("rule_ids")
        if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
            raise MatrixShardError(f"{path}: expected a JSON list of rule IDs")
        return payload
    return [line.strip() for line in text.splitlines() if line.strip()]


def _command_plan(args: argparse.Namespace) -> int:
    ids = _read_ids(args.ids_file)
    canonical, plans = plan_all(args.matrix, ids, args.shard_count, args.expected_count)
    manifest = manifest_dict(args.matrix, canonical, plans)
    write_json(args.out, manifest)
    print(f"MANIFEST matrix={args.matrix} shards={len(plans)} rules={len(canonical)} "
          f"domain_fp={manifest['domain_fingerprint']} out={args.out}")
    return 0


def _command_accept(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    records = load_records(args.records)
    summary = accept_merged(manifest, records, expected_run_id=args.run_id)
    print(f"MERGED_ACCEPT matrix={summary['matrix']} shards={summary['shards']} "
          f"rules={summary['rules']} domain_fp={summary['domain_fingerprint']}"
          + (f" run_id={args.run_id}" if args.run_id else ""))
    return 0


def _command_show(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    canonical, shards = verify_manifest(manifest)
    if args.shard_index is None:
        for shard in shards:
            print(f"shard={shard['shard_index']}/{manifest['shard_count']} "
                  f"rules={shard['rule_count']} first={shard['first_id']} last={shard['last_id']}")
    else:
        shard = shards[args.shard_index]
        for rule_id in shard["rule_ids"]:
            print(rule_id)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan", help="write a shard manifest from rule IDs")
    plan_parser.add_argument("--matrix", required=True)
    plan_parser.add_argument("--ids-file", type=Path, required=True)
    plan_parser.add_argument("--shard-count", type=int, required=True)
    plan_parser.add_argument("--expected-count", type=int)
    plan_parser.add_argument("--out", type=Path, required=True)
    plan_parser.set_defaults(func=_command_plan)
    accept_parser = subparsers.add_parser("accept", help="accept a merged shard run")
    accept_parser.add_argument("--manifest", type=Path, required=True)
    accept_parser.add_argument("--records", type=Path, required=True)
    accept_parser.add_argument("--run-id",
                               help="require every record to carry this fresh run id")
    accept_parser.set_defaults(func=_command_accept)
    show_parser = subparsers.add_parser("show", help="show a manifest or one shard")
    show_parser.add_argument("--manifest", type=Path, required=True)
    show_parser.add_argument("--shard-index", type=int)
    show_parser.set_defaults(func=_command_show)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except MatrixShardError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
