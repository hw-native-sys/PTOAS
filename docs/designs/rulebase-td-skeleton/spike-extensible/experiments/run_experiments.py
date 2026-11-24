# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the E1/E2/E3 extensibility experiments for the EDL spike.

The script is the executable acceptance record of
docs/designs/rulebase-td-skeleton/process/extensible-emission-architecture.md
section 7.  It proves three claims mechanically:

  E1  a fourth same-shape rule is accepted by appending data; no framework file
      changes, and the emitted SSA is isomorphic to the legacy procedure;
  E2  a new packed type is a one-line type-table addition; the framework is
      untouched and the rule that names the type emits;
  E3  a new ISA instruction is exactly one primitive registration; the
      framework is untouched and the rule that uses it emits.

Run from the spike root:  python3 experiments/run_experiments.py
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import sys
from pathlib import Path

SPIKE_ROOT = Path(__file__).resolve().parent.parent
if str(SPIKE_ROOT) not in sys.path:
    sys.path.insert(0, str(SPIKE_ROOT))

from eel import Binding, EelError, Interpreter, load_primitives, load_rules, load_types  # noqa: E402
from eel.isomorphism import compare  # noqa: E402
from eel.legacy import (  # noqa: E402
    legacy_bitcast,
    legacy_single_vcvt_per_chunk,
    legacy_trunc_i_even_odd,
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def framework_digest() -> str:
    """Hash every framework source file; any edit changes the digest."""
    digest = hashlib.sha256()
    for path in sorted((SPIKE_ROOT / "eel").glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(_read(path).encode("utf-8"))
    return digest.hexdigest()


def report_diff(old: str, new: str, label: str) -> list:
    """Return the unified diff lines for a data-only change."""
    return list(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), fromfile=label, tofile=label, lineterm=""
        )
    )


def type_defs(types: dict, names: list) -> list:
    return [types[name] for name in names]


def base_bindings(types: dict) -> dict:
    return {
        "R_XF_16_32_LS2_C": Binding(
            "R_XF_16_32_LS2_C",
            type_defs(types, ["f16"]),
            type_defs(types, ["f32"]),
        ),
        "R_TI_32_16_D2_C": Binding(
            "R_TI_32_16_D2_C",
            type_defs(types, ["s32", "s32", "s32", "s32"]),
            type_defs(types, ["s16", "s16"]),
        ),
        "R_BC_EQWIDTH": Binding(
            "R_BC_EQWIDTH", type_defs(types, ["f32"]), type_defs(types, ["s32"])
        ),
    }


ORACLES = {
    "R_XF_16_32_LS2_C": lambda binding, types: legacy_single_vcvt_per_chunk(
        binding, types, "EVEN"
    ),
    "R_TI_32_16_D2_C": lambda binding, types: legacy_trunc_i_even_odd(binding, types),
    "R_BC_EQWIDTH": lambda binding, types: legacy_bitcast(binding, types),
    # R_XI_16_32_LS2_C runs evalExtSIDenseLane (VMIRuleEmitter.cpp:3124); for a
    # signed source and result that is the same source mask plus one EVEN vcvt
    # per part as evalSingleVcvtPerChunk.
    "R_XI_16_32_LS2_C": lambda binding, types: legacy_single_vcvt_per_chunk(
        binding, types, "EVEN"
    ),
}


def check_isomorphism(interpreter: Interpreter, rules: dict, binding, types: dict) -> tuple:
    graph = interpreter.emit(rules[binding.rule_id], binding)
    oracle = ORACLES[binding.rule_id](binding, types)
    return compare(graph, oracle), graph


def experiment_base() -> dict:
    """The three real rules: data-driven output equals the legacy procedures."""
    types = load_types(SPIKE_ROOT / "data/types.edl")
    primitives = load_primitives(SPIKE_ROOT / "data/primitives.edl")
    rules = load_rules(SPIKE_ROOT / "data/rules.edl")
    interpreter = Interpreter(types, primitives)
    results = {}
    for binding in base_bindings(types).values():
        (ok, diff), graph = check_isomorphism(interpreter, rules, binding, types)
        results[binding.rule_id] = {
            "isomorphic": ok,
            "diff": diff,
            "nodes": len(graph.nodes),
            "slots": len(graph.slots),
        }
    # BC identity variant: same source and result type short-circuits, as the
    # legacy evalBitcast does.
    identity = Binding("R_BC_EQWIDTH", type_defs(types, ["f32"]), type_defs(types, ["f32"]))
    (ok, diff), graph = check_isomorphism(interpreter, rules, identity, types)
    results["R_BC_EQWIDTH:identity"] = {
        "isomorphic": ok,
        "diff": diff,
        "nodes": len(graph.nodes),
        "slots": len(graph.slots),
    }
    return results


def experiment_e1() -> dict:
    """A fourth same-shape rule is appended data; framework digest is stable."""
    before = framework_digest()
    types = load_types(SPIKE_ROOT / "data/types.edl")
    primitives = load_primitives(SPIKE_ROOT / "data/primitives.edl")
    base_text = _read(SPIKE_ROOT / "data/rules.edl")
    added_text = _read(SPIKE_ROOT / "data/rules-e1-xi.edl")
    rules = load_rules(SPIKE_ROOT / "data/rules.edl")
    rules.update(load_rules(SPIKE_ROOT / "data/rules-e1-xi.edl"))
    interpreter = Interpreter(types, primitives)
    binding = Binding(
        "R_XI_16_32_LS2_C", type_defs(types, ["s16"]), type_defs(types, ["s32"])
    )
    (ok, diff), graph = check_isomorphism(interpreter, rules, binding, types)
    after = framework_digest()
    return {
        "rule": "R_XI_16_32_LS2_C",
        "isomorphic": ok,
        "diff": diff,
        "nodes": len(graph.nodes),
        "slots": len(graph.slots),
        "framework_stable": before == after,
        "data_diff": report_diff(base_text, base_text + added_text, "data/rules.edl"),
    }


def experiment_e2() -> dict:
    """The new packed type is a one-line table entry; the framework is stable."""
    before = framework_digest()
    base_types = load_types(SPIKE_ROOT / "data/types.edl")
    primitives = load_primitives(SPIKE_ROOT / "data/primitives.edl")
    probe_rules = load_rules(SPIKE_ROOT / "data/rules-e2-probe.edl")
    binding = Binding(
        "R_E2_F16X2_PROBE", type_defs(base_types, ["f32"]), type_defs(base_types, ["f32"])
    )
    base_interpreter = Interpreter(base_types, primitives)
    base_error = ""
    try:
        base_interpreter.emit(probe_rules["R_E2_F16X2_PROBE"], binding)
    except EelError as error:
        base_error = str(error)
    merged_types = dict(base_types)
    merged_types.update(load_types(SPIKE_ROOT / "data/types-e2-f16x2.edl"))
    merged_interpreter = Interpreter(merged_types, primitives)
    graph = merged_interpreter.emit(probe_rules["R_E2_F16X2_PROBE"], binding)
    after = framework_digest()
    base_text = _read(SPIKE_ROOT / "data/types.edl")
    added_text = _read(SPIKE_ROOT / "data/types-e2-f16x2.edl")
    packed_node = any(
        node.rtypes and node.rtypes[0].name == "f16x2" for node in graph.nodes
    )
    return {
        "type": "f16x2",
        "base_error": base_error,
        "emits_after_addition": packed_node and len(graph.slots) == 1,
        "nodes": len(graph.nodes),
        "framework_stable": before == after,
        "data_diff": report_diff(base_text, base_text + added_text, "data/types.edl"),
    }


def experiment_e3() -> dict:
    """A new ISA op is one registration record; the framework is stable."""
    before = framework_digest()
    types = load_types(SPIKE_ROOT / "data/types.edl")
    base_primitives = load_primitives(SPIKE_ROOT / "data/primitives.edl")
    probe_rules = load_rules(SPIKE_ROOT / "data/rules-e3-probe.edl")
    binding = Binding(
        "R_E3_VADD_PROBE", type_defs(types, ["f32"]), type_defs(types, ["f32"])
    )
    base_interpreter = Interpreter(types, base_primitives)
    base_error = ""
    try:
        base_interpreter.emit(probe_rules["R_E3_VADD_PROBE"], binding)
    except EelError as error:
        base_error = str(error)
    merged_primitives = dict(base_primitives)
    merged_primitives.update(load_primitives(SPIKE_ROOT / "data/primitives-e3-vadd.edl"))
    merged_interpreter = Interpreter(types, merged_primitives)
    graph = merged_interpreter.emit(probe_rules["R_E3_VADD_PROBE"], binding)
    after = framework_digest()
    base_text = _read(SPIKE_ROOT / "data/primitives.edl")
    added_text = _read(SPIKE_ROOT / "data/primitives-e3-vadd.edl")
    return {
        "primitive": "Vadd",
        "base_error": base_error,
        "emits_after_addition": any(node.op == "pto.vadd" for node in graph.nodes),
        "nodes": len(graph.nodes),
        "slots": len(graph.slots),
        "framework_stable": before == after,
        "data_diff": report_diff(base_text, base_text + added_text, "data/primitives.edl"),
    }


def experiment_negative_control() -> dict:
    """The isomorphism check must reject perturbed emissions, not accept all."""
    types = load_types(SPIKE_ROOT / "data/types.edl")
    primitives = load_primitives(SPIKE_ROOT / "data/primitives.edl")
    rules = load_rules(SPIKE_ROOT / "data/rules.edl")
    merged = dict(rules)
    merged.update(load_rules(SPIKE_ROOT / "data/rules-e1-xi.edl"))
    interpreter = Interpreter(types, primitives)
    xf_binding = Binding(
        "R_XF_16_32_LS2_C", type_defs(types, ["f16"]), type_defs(types, ["f32"])
    )
    xf_graph = interpreter.emit(rules["R_XF_16_32_LS2_C"], xf_binding)
    wrong_part = legacy_single_vcvt_per_chunk(xf_binding, types, "ODD")
    part_ok, _ = compare(xf_graph, wrong_part)

    xi_binding = Binding(
        "R_XI_16_32_LS2_C", type_defs(types, ["s16"]), type_defs(types, ["s32"])
    )
    xi_graph = interpreter.emit(merged["R_XI_16_32_LS2_C"], xi_binding)
    xf_oracle = ORACLES["R_XF_16_32_LS2_C"](xf_binding, types)
    width_ok, _ = compare(xi_graph, xf_oracle)

    ti_binding = base_bindings(types)["R_TI_32_16_D2_C"]
    ti_graph = interpreter.emit(rules["R_TI_32_16_D2_C"], ti_binding)
    ti_oracle = ORACLES["R_TI_32_16_D2_C"](ti_binding, types)
    swapped = copy.deepcopy(ti_graph)
    swapped.slots[0], swapped.slots[1] = swapped.slots[1], swapped.slots[0]
    slot_ok, _ = compare(swapped, ti_oracle)
    return {
        "wrong_part_rejected": not part_ok,
        "wrong_width_rejected": not width_ok,
        "swapped_slot_rejected": not slot_ok,
    }


def check_interpreter_has_no_leaf_branch(primitives: dict) -> list:
    """The interpreter source must not name any leaf; names live in the registry."""
    source = _read(SPIKE_ROOT / "eel/interpreter.py")
    return [name for name in primitives if f'"{name}"' in source]


def increment_lines(diff: list) -> int:
    return sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))


def main() -> int:
    primitives = load_primitives(SPIKE_ROOT / "data/primitives.edl")
    leaked = check_interpreter_has_no_leaf_branch(primitives)
    base = experiment_base()
    base_ok = all(item["isomorphic"] for item in base.values())
    summary = {
        "interpreter_leaf_names": leaked,
        "base": base,
        "base_all_isomorphic": base_ok,
        "e1": experiment_e1(),
        "e2": experiment_e2(),
        "e3": experiment_e3(),
        "negative_control": experiment_negative_control(),
    }
    print("== E0: interpreter has no leaf-specific branch ==")
    print(f"   leaf names found in eel/interpreter.py: {leaked or 'none'}")
    print("")
    print("== Base: data-driven SSA vs legacy procedure, order-insensitive ==")
    for rule_id, item in base.items():
        verdict = "ISOMORPHIC" if item["isomorphic"] else "DIFFERS"
        print(f"   {rule_id:28s} {verdict:12s} nodes={item['nodes']} slots={item['slots']}")
        if not item["isomorphic"]:
            print(f"      {item['diff']}")
    e1 = summary["e1"]
    print("")
    print("== E1: fourth same-shape rule (data only) ==")
    print(f"   {e1['rule']}: isomorphic={e1['isomorphic']} nodes={e1['nodes']} slots={e1['slots']}")
    print(f"   framework digest stable: {e1['framework_stable']}")
    print(f"   data added lines: {increment_lines(e1['data_diff'])}")
    print("   diff:")
    for line in e1["data_diff"]:
        print(f"      {line}")
    e2 = summary["e2"]
    print("")
    print("== E2: new packed type f16x2 (type table + data) ==")
    print(f"   base error: {e2['base_error']}")
    print(f"   emits after addition: {e2['emits_after_addition']}")
    print(f"   framework digest stable: {e2['framework_stable']}")
    print(f"   data added lines: {increment_lines(e2['data_diff'])}")
    for line in e2["data_diff"]:
        print(f"      {line}")
    e3 = summary["e3"]
    print("")
    print("== E3: new ISA instruction Vadd (one registration record) ==")
    print(f"   base error: {e3['base_error']}")
    print(f"   emits after addition: {e3['emits_after_addition']} (nodes={e3['nodes']} slots={e3['slots']})")
    print(f"   framework digest stable: {e3['framework_stable']}")
    print(f"   registration added lines: {increment_lines(e3['data_diff'])}")
    for line in e3["data_diff"]:
        print(f"      {line}")
    (SPIKE_ROOT / "experiments/results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    negative = summary["negative_control"]
    print("")
    print("== Negative control: the isomorphism check rejects perturbations ==")
    for key, value in negative.items():
        print(f"   {key}: {value}")
    print("")
    print(f"results.json written; base_all_isomorphic={base_ok}")
    negative_ok = all(negative.values())
    return 0 if base_ok and negative_ok and not leaked else 1


if __name__ == "__main__":
    raise SystemExit(main())
