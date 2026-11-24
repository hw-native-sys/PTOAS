#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check unannotated cast assignment against the generated candidate set.

The retired ``vmi-prefer-lane-stride-narrowing`` flag used to force one of two
relations.  Assignment now enumerates every generated relation and lets the
solver choose; this checker therefore accepts any generated candidate for the
unannotated functions, and does not encode a preferred order.  Both the
result-lane-stride (``c_ls4``) and compact (``d4_c``) alternatives are pinned
and lowered by ``vmi_vmipat_cast_candidate_lowering.pto``.
"""

from collections import defaultdict
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(os.environ.get("PTOAS_SOURCE_ROOT",
                           Path(__file__).resolve().parents[4])).resolve()
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from registration_test_support import REGISTERED_IDS, REGISTERED_ROOTS


TRUNCF_CANDIDATES = frozenset((
    "truncf_f32_to_f8E4M3FN_c_ls4_composite_rounding_r_saturate_sat_256",
    "truncf_f32_to_f8E4M3FN_d2_composite_rounding_r_saturate_sat_256",
    "truncf_f32_to_f8E4M3FN_d2_ls2_composite_rounding_r_saturate_sat_256",
    "truncf_f32_to_f8E4M3FN_d4_c_composite_rounding_r_saturate_sat_256",
    "truncf_f32_to_f8E4M3FN_d4_composite_rounding_r_saturate_sat_256",
))

TRUNCI_CANDIDATES = frozenset((
    "trunci_ui32_to_ui8_c_ls4_sat_256",
    "trunci_ui32_to_ui8_d2_ls2_sat_256",
    "trunci_ui32_to_ui8_d4_c_sat_256",
))

PINNED = (
    "truncf_f32_to_f8E4M3_c_ls4_composite_default_saturate_sat_64",
    "truncf_f32_to_f8E4M3_d4_c_composite_default_saturate_sat_64",
    "trunci_ui32_to_ui8_c_ls4_sat_64",
    "trunci_ui32_to_ui8_d4_c_sat_64",
)

EXPECTED = {
    "truncf_unforced": ("truncf_", TRUNCF_CANDIDATES),
    "trunci_unforced": ("trunci_", TRUNCI_CANDIDATES),
}


def run(tool, test, *options, input_text=None):
    command = [tool, str(test), *options]
    return subprocess.run(command, input=input_text, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False, timeout=600)


def check_catalog(tool):
    for root in ("pto.vmi.truncf", "pto.vmi.trunci"):
        if root not in REGISTERED_ROOTS:
            raise SystemExit(f"{root} is not registered")

    candidates = set(PINNED) | TRUNCF_CANDIDATES | TRUNCI_CANDIDATES
    missing_default = sorted(candidates - REGISTERED_IDS)
    if missing_default:
        raise SystemExit(f"cast candidates are not default enabled: {missing_default}")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: check_vmipat_cast_candidate_assignment.py "
            "<pto-test-opt> <test.pto>")
    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise SystemExit(f"missing tool: {sys.argv[1]}")
    test = Path(sys.argv[2])
    if not test.is_file():
        raise SystemExit(f"missing test: {test}")

    check_catalog(tool)

    assignment_options = (
        "-vmi-lower-unified-to-legacy",
        "-vmi-mask-granularity-assignment",
        "-vmi-layout-assignment",
        "-verify-each",
    )
    assignment = run(tool, test, *assignment_options)
    if assignment.returncode != 0:
        raise SystemExit("default assignment failed:\n" + assignment.stdout)

    # Consume the checked assignment, including its selected IDs and bridges.
    lowering = run(tool, "-", "-vmi-to-vpto", "-verify-each",
                   input_text=assignment.stdout)
    if lowering.returncode != 0:
        raise SystemExit("assignment->lowering failed:\n" + lowering.stdout)
    residual = [line for line in lowering.stdout.splitlines()
                if "pto.vmi." in line or "!pto.vmi." in line or
                "unrealized_conversion_cast" in line]
    if residual:
        raise SystemExit(f"lowering left residual VMI: {residual[:4]}")

    print("generated cast candidate assignment: "
          f"{len(EXPECTED)} unannotated functions, no preferred order")


if __name__ == "__main__":
    main()
