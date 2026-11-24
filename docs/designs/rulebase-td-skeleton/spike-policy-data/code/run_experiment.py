# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Driver for the policy-data derivation experiment (X1-X5).

Run from anywhere:
    python3 code/run_experiment.py --repo <authority-tree>

It writes data/results.json and exits non-zero if any claim fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
SPIKE_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

import emit  # noqa: E402
import isomorphism  # noqa: E402
import legacy_policy  # noqa: E402
import oracle  # noqa: E402
from model import TypeDef  # noqa: E402
from policy import Policy, RuntimePattern, load_types  # noqa: E402

#: Functions whose line count is the measured legacy parameter-policy surface.
CPP_FUNCTIONS = (
    (
        "kSupportedPatVLLanes",
        "lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp",
        r"constexpr int64_t kSupportedPatVLLanes",
    ),
    (
        "getStaticPrefixPattern",
        "lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp",
        r"std::optional<std::string> getStaticPrefixPattern\(int64_t activeLanes\) \{",
    ),
    (
        "getPrefixPattern",
        "lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp",
        r"std::optional<std::string> getPrefixPattern\(int64_t activeLanes,$",
    ),
    (
        "createPrefixMaskForActiveLanes",
        "lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp",
        r"FailureOr<Value> createPrefixMaskForActiveLanes\(Location loc, MaskType maskType,$",
    ),
    (
        "getGroupSlotTruncPrefixToken",
        "lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp",
        r"static StringRef getGroupSlotTruncPrefixToken\(int64_t slots\) \{",
    ),
    (
        "vmiRuleNarrowSourceViewType",
        "lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp",
        r"VRegType VMIRuleEmitter::vmiRuleNarrowSourceViewType\(",
    ),
    (
        "createRuleVcvtResult",
        "lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp",
        r"FailureOr<Value> VMIRuleEmitter::createRuleVcvtResult\(",
    ),
)

ACTIVE_LANES_INLINE = "activeLanes = slots * (laneStride > 0 ? laneStride : 1)"


def _norm_policy(value):
    if isinstance(value, RuntimePattern):
        return ("runtime", value.op_template)
    return ("static", value)


def _norm_legacy(value, runtime_op):
    if value is None:
        return ("runtime", runtime_op)
    return ("static", value)


def experiment_policy_differential(policy):
    """X1: data policy vs the legacy C++ transcription over a full sweep."""
    mismatches = []
    checks = 0
    for lane in range(-4, 141):
        got = _norm_policy(
            policy.derive("getStaticPrefixPattern", {"activeLanes": lane, "bits": 32})
        )
        want = _norm_legacy(
            legacy_policy.get_static_prefix_pattern(lane), "pto.plt_b32"
        )
        checks += 1
        if got != want:
            mismatches.append(["getStaticPrefixPattern", lane, list(got), list(want)])
    for lane in range(-4, 141):
        for lanes_per_part in (16, 32, 64, 128):
            got = _norm_policy(
                policy.derive(
                    "getPrefixPattern",
                    {"activeLanes": lane, "lanesPerPart": lanes_per_part, "bits": 16},
                )
            )
            want = _norm_legacy(
                legacy_policy.get_prefix_pattern(lane, lanes_per_part), "pto.plt_b16"
            )
            checks += 1
            if got != want:
                mismatches.append(
                    ["getPrefixPattern", [lane, lanes_per_part], list(got), list(want)]
                )
    for slots in (1, 2, 3, 4, 8):
        got = _norm_policy(
            policy.derive("getGroupSlotTruncPrefixToken", {"slots": slots})
        )
        want = _norm_legacy(legacy_policy.get_group_slot_trunc_prefix_token(slots), "")
        checks += 1
        if got != want:
            mismatches.append(
                ["getGroupSlotTruncPrefixToken", slots, list(got), list(want)]
            )
    return {"checks": checks, "mismatches": mismatches, "ok": not mismatches}


def experiment_ssa(policy, types, ops, rules, cases, golden):
    """X2/X3: data + ODS construction vs the captured real IR and the golden trace."""
    entries = []
    failures = []
    for rule in rules:
        graph = emit.emit_rule(rule, types, policy, ops)
        case = cases[rule.case]
        oracle_graph = oracle.extract(
            SPIKE_DIR / "data" / case["file"],
            case["func"],
            case["slots"],
            case.get("inputs", []),
        )
        iso = isomorphism.isomorphic(graph, oracle_graph)
        emitted = isomorphism.node_multiset(graph)
        gold = sorted(tuple(step) for step in golden[rule.rule_id])
        trace_match = emitted == gold
        entry = {
            "rule": rule.rule_id,
            "plan": rule.plan,
            "iso": iso,
            "trace_match": trace_match,
            "emitted_nodes": len(graph.nodes),
            "oracle_nodes": len(oracle_graph.nodes),
            "multiset": [list(item) for item in emitted],
        }
        entries.append(entry)
        if not (iso and trace_match):
            failures.append(entry)
    return {"results": entries, "failures": failures, "ok": not failures}


def experiment_negative_control(policy, types, ops, cases):
    """The isomorphism check must reject a wrong policy or a wrong packed view."""
    data = json.loads((SPIKE_DIR / "data" / "policy.json").read_text(encoding="utf-8"))
    for derivation in data["derivations"]:
        if derivation["name"] == "getStaticPrefixPattern":
            derivation["supported_lanes"] = [
                lane for lane in derivation["supported_lanes"] if lane != 8
            ]
    perturbed = Policy(data, types)
    rules = {
        rule.rule_id: rule
        for rule in emit.load_rules(SPIKE_DIR / "data" / "rules.json")
    }
    lane_rule = rules["R_TI_16_8_GS_LANE"]
    lane_case = cases[lane_rule.case]
    lane_graph = emit.emit_rule(lane_rule, types, perturbed, ops)
    lane_oracle = oracle.extract(
        SPIKE_DIR / "data" / lane_case["file"],
        lane_case["func"],
        lane_case["slots"],
        lane_case.get("inputs", []),
    )
    policy_rejected = not isomorphism.isomorphic(lane_graph, lane_oracle)

    bad_types = dict(types)
    bad_types["bf16x2"] = TypeDef(
        name="bf16x2", kind="vreg", elem="bf16", elem_bits=16, packed=2, of="f32"
    )
    packed_rule = rules["R_TF_BF16X2_F4_D4_C"]
    packed_case = cases[packed_rule.case]
    packed_graph = emit.emit_rule(packed_rule, bad_types, policy, ops)
    packed_oracle = oracle.extract(
        SPIKE_DIR / "data" / packed_case["file"],
        packed_case["func"],
        packed_case["slots"],
        packed_case.get("inputs", []),
    )
    packed_rejected = not isomorphism.isomorphic(packed_graph, packed_oracle)
    return {
        "policy_perturbation_rejected": policy_rejected,
        "packed_view_perturbation_rejected": packed_rejected,
        "ok": policy_rejected and packed_rejected,
    }


def _code_digest():
    digest = hashlib.sha256()
    for path in sorted(CODE_DIR.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_probe_types():
    raw = json.loads(
        (SPIKE_DIR / "data" / "types-probe-f16x2.json").read_text(encoding="utf-8")
    )
    table = {}
    for name, fields in raw.items():
        table[name] = TypeDef(
            name=name,
            kind=fields["kind"],
            elem=fields.get("elem", ""),
            elem_bits=fields.get("elem_bits", 0),
            lanes=fields.get("lanes", 0),
            packed=fields.get("packed", 1),
            of=fields.get("of", ""),
        )
    return table


def experiment_extensibility(policy, types, ops):
    """X4: a same-family rule and a new type are data-only changes."""
    before = _code_digest()
    probe_types = dict(types)
    probe_types.update(_load_probe_types())
    graphs = []
    for rule in emit.load_rules(SPIKE_DIR / "data" / "rules-probe.json"):
        graph = emit.emit_rule(rule, probe_types, policy, ops)
        patterns = sorted(
            node.attrs.get("pattern", "")
            for node in graph.nodes
            if node.op.startswith("pto.pset")
        )
        graphs.append(
            {
                "rule": rule.rule_id,
                "plan": rule.plan,
                "nodes": len(graph.nodes),
                "patterns": patterns,
                "multiset": [list(item) for item in isomorphism.node_multiset(graph)],
            }
        )
    after = _code_digest()
    return {
        "framework_digest_stable": before == after,
        "probes": graphs,
        "ok": before == after,
    }


def _count_function(repo, relative_path, pattern):
    lines = (repo / relative_path).read_text(encoding="utf-8").splitlines()
    start = None
    for index, line in enumerate(lines):
        if re.search(pattern, line):
            start = index
            break
    if start is None:
        return 0
    depth = 0
    opened = False
    for offset in range(start, len(lines)):
        for char in lines[offset]:
            if char == "{":
                depth += 1
                opened = True
            elif char == "}":
                depth -= 1
        if opened and depth == 0:
            return offset - start + 1
    return 0


def experiment_cpp_surface(repo):
    """X5: measure the legacy C++ parameter-policy surface that the data replaces."""
    symbols = []
    total = 0
    for name, relative_path, pattern in CPP_FUNCTIONS:
        count = _count_function(repo, relative_path, pattern)
        symbols.append({"symbol": name, "file": relative_path, "lines": count})
        total += count
    emitter = (repo / "lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp").read_text(
        encoding="utf-8"
    )
    inline = emitter.count(ACTIVE_LANES_INLINE)
    symbols.append(
        {
            "symbol": "activeLanes inline selection",
            "file": "lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp",
            "lines": inline,
        }
    )
    total += inline
    bf16_predicate = repo / "lib/PTO/IR/PTOTypeUtils.cpp"
    predicate_lines = 0
    if bf16_predicate.is_file():
        predicate_lines = sum(
            1
            for line in bf16_predicate.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("bool mlir::pto::isPTOBF16x2Type")
        )
    symbols.append(
        {
            "symbol": "isPTOBF16x2Type predicate",
            "file": "lib/PTO/IR/PTOTypeUtils.cpp",
            "lines": predicate_lines,
        }
    )
    total += predicate_lines

    # Remaining generic C++: the derivation registry/dispatch is the one fixed
    # place a policy kind is added; it does not grow with rule count.
    interpreter = repo / "lib/PTO/Transforms/VMIToVPTO/VMIRuleStepInterpreter.cpp"
    fixed_lines = 0
    if interpreter.is_file():
        fixed_lines = sum(
            1
            for line in interpreter.read_text(encoding="utf-8").splitlines()
            if "getStaticPrefixPattern" in line
            or "getGroupSlotTruncPrefixToken" in line
            or "PAT_ALLF" in line
        )
    return {
        "replaced": {"symbols": symbols, "total_lines": total},
        "remaining": {
            "symbols": [
                {
                    "symbol": "derivation registry/dispatch",
                    "file": "lib/PTO/Transforms/VMIToVPTO/VMIRuleStepInterpreter.cpp",
                    "lines": fixed_lines,
                }
            ],
            "total_lines": fixed_lines,
            "note": "fixed per policy kind; independent of rule count",
        },
    }


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="authoritative tree root")
    parser.add_argument("--out", default=str(SPIKE_DIR / "data" / "results.json"))
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()

    types = load_types(SPIKE_DIR / "data" / "types.json")
    data = json.loads((SPIKE_DIR / "data" / "policy.json").read_text(encoding="utf-8"))
    policy = Policy(data, types)
    ops = json.loads((SPIKE_DIR / "data" / "ods-ops.json").read_text(encoding="utf-8"))
    cases = json.loads((SPIKE_DIR / "data" / "cases.json").read_text(encoding="utf-8"))
    golden = json.loads(
        (SPIKE_DIR / "data" / "golden.json").read_text(encoding="utf-8")
    )

    results = {
        "policy_differential": experiment_policy_differential(policy),
        "ssa": experiment_ssa(
            policy,
            types,
            ops,
            emit.load_rules(SPIKE_DIR / "data" / "rules.json"),
            cases,
            golden,
        ),
        "extensibility": experiment_extensibility(policy, types, ops),
        "negative_control": experiment_negative_control(policy, types, ops, cases),
        "cpp_surface": experiment_cpp_surface(repo),
    }
    results["ok"] = all(
        section["ok"] for key, section in results.items() if "ok" in section
    )
    Path(args.out).write_text(
        json.dumps(results, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=1, sort_keys=True))
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
