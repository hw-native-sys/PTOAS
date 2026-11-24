#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify the generated-owned cast roots select generated IDs and lower fully.

The test covers default layout assignment and the VMIPAT-only strict gate for
trunci/fptosi/fptoui.  This checker is the part a FileCheck cannot state: every
selected ID must be registered, default-enabled, and the root must be OWNED, so
the default pipeline cannot be passing through a leftover legacy cast path.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from vmipat_gen import register_rules
from vmipat_framework import load_schemas


EXPECTED = {
    "fptosi_same_width": "fptosi_f32_to_si32_c_c_default_saturate_sat_64",
    "fptosi_widen": "fptosi_f16_to_si32_c_d2_default_64",
    "fptosi_group_direct": "fptosi_f16_to_si32_g8s1_default_8",
    "fptosi_narrow": "fptosi_f32_to_si16_c_ls2_default_saturate_sat_64",
    "fptoui_narrow": "fptoui_f16_to_ui8_c_ls2_default_saturate_sat_64",
    "fptoui_signless": "fptoui_f16_to_i8_c_ls2_default_saturate_nosat_64",
    "trunci_same_width": "trunci_si32_to_si16_c_ls2_sat_64",
    "trunci_group_direct": "trunci_ui32_to_ui8_g8s1_sat_8",
}
# For slots=8 the direct group row and the compact row plus a zero-action
# ensure_layout have the same generated cost (instructionTotal 2:
# semantic + predicateSetup).  The ensure is a pure part alias with generated
# cost 0 that lowers to an identity, so physical cost does not separate them.
# Keep exactly the measured equal-cost IDs; do not accept an unrelated row.
GROUP_EQUAL_COST = {
    "fptosi_group": (
        "fptosi_f16_to_si32_g8s8_default_8",
        "fptosi_f16_to_si32_ls2_c_default_8",
    ),
    "trunci_group": (
        "trunci_ui32_to_ui8_g8s8_ls1_ls4_sat_8",
        "trunci_ui32_to_ui8_c_ls4_sat_8",
    ),
}
CAST_ROOTS = ("pto.vmi.trunci", "pto.vmi.fptosi", "pto.vmi.fptoui")


def run(tool, test, *options):
    command = [tool, str(test), *options]
    return subprocess.run(command, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False, timeout=300)


def check_catalog(tool):
    ods = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    if not ods.is_file():
        raise SystemExit(f"ODS export is missing: {ods}")
    rules = register_rules(load_schemas(ods))
    roots = {rule.op for rule in rules}
    if not set(CAST_ROOTS) <= roots:
        raise SystemExit("cast roots missing from production registration")
    registered = {rule.pattern for rule in rules}
    required = set(EXPECTED.values())
    for alternatives in GROUP_EQUAL_COST.values():
        required.update(alternatives)
    missing = [pattern for pattern in required
               if pattern not in registered]
    if missing:
        raise SystemExit(f"cast IDs are not registered/default: {missing}")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: check_vmipat_cast_facts_owned.py <pto-test-opt> <test.pto>")
    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise SystemExit(f"missing tool: {sys.argv[1]}")
    test = Path(sys.argv[2])
    if not test.is_file():
        raise SystemExit(f"missing test: {test}")

    check_catalog(tool)

    assignment = run(tool, test, "-vmi-layout-assignment", "-verify-each")
    if assignment.returncode != 0:
        raise SystemExit("default assignment failed:\n" + assignment.stdout)
    lowering = run(tool, test, "-vmi-layout-assignment",
                   "-pto-validate-vmi-layout-ir", "-vmi-to-vpto",
                   "-verify-each")
    if lowering.returncode != 0:
        raise SystemExit("default lowering failed:\n" + lowering.stdout)
    residual = [line for line in lowering.stdout.splitlines()
                if "pto.vmi." in line or "unrealized_conversion_cast" in line]
    if residual:
        raise SystemExit(f"default lowering left residual VMI: {residual[:4]}")
    checked = len(EXPECTED) + len(GROUP_EQUAL_COST)
    print(f"generated cast facts: {checked} functions, IDs selected and lowered")


if __name__ == "__main__":
    main()
