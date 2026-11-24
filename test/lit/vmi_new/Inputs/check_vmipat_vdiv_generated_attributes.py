#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generated-attribute integration check for the vdiv precision selectors.

This permanent lit driver exercises the built PTO dialect, not the scratch
predicate unit.  It parses and prints every generated ``#pto<div_precision
...>`` spelling through ``pto-test-opt``, rejects an unknown spelling, and
rejects a wrong typed attribute class on ``pto.divf``.

Missing generated cases are failures: this permanent test requires the rebuilt
product dialect.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOKENS = (
    "intrinsic",
    "diff_compensation",
    "precision_1ulp_ftz_true",
    "precision_0ulp_ftz_true",
    "precision_0ulp_ftz_false",
    "precision_1ulp_ftz_false",
)
NEW_PROBE = "precision_1ulp_ftz_true"


def run_tool(tool, text, *args):
    """Run pto-test-opt on one temporary module with an argument vector."""
    with tempfile.TemporaryDirectory(prefix="vdiv_attr_") as directory:
        source = Path(directory) / "probe.pto"
        source.write_text(text, encoding="utf-8")
        return subprocess.run(
            [tool, *args, source, "-o", "-"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )


def generic_module(token):
    return f'''module {{
  "test.attr_probe"() {{precisionType = #pto<div_precision {token}>}} : () -> ()
}}
'''


def scalar_module(attribute):
    attr_text = "" if attribute is None else f" {{precisionType = {attribute}}}"
    return f'''module attributes {{pto.target_arch = "a5"}} {{
  func.func @probe(%a: f32, %b: f32) -> f32 {{
    %q = pto.divf %a, %b{attr_text} : f32
    return %q : f32
  }}
}}
'''


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool", default="pto-test-opt")
    parser.add_argument(
        "--allow-missing-op",
        action="store_true",
        help="skip the typed pto.divf checks when the probe tool registers only "
             "attributes; the permanent lit test does not pass this flag")
    args = parser.parse_args()

    tool = shutil.which(args.tool)
    if tool is None:
        return fail(f"cannot find {args.tool!r} on PATH")

    probe = run_tool(tool, generic_module(NEW_PROBE), "--allow-unregistered-dialect")
    if probe.returncode != 0:
        return fail("unexpected failure while probing the generated dialect:\n"
                    + probe.stderr)

    for token in TOKENS:
        result = run_tool(tool, generic_module(token),
                          "--allow-unregistered-dialect")
        if result.returncode != 0:
            return fail(f"generated parse/print failed for {token}:\n"
                        + result.stderr)
        if f"#pto<div_precision {token}>" not in result.stdout:
            return fail(f"printed form lost the {token} spelling:\n"
                        + result.stdout)

    unknown = run_tool(tool, generic_module("not_a_selector"),
                       "--allow-unregistered-dialect")
    if unknown.returncode == 0:
        return fail("the built dialect accepted an unknown div_precision case")
    if "error:" not in unknown.stderr or "DivPrecision" not in unknown.stderr:
        return fail("unknown case failure did not report the enum type:\n"
                    + unknown.stderr)

    wrong_class = run_tool(tool, scalar_module(
        "#pto<exp_precision high_precision>"))
    if wrong_class.returncode == 0:
        return fail("a pto.divf accepted a wrong typed attribute class")
    missing_op = "is unknown" in wrong_class.stderr
    if missing_op:
        if not args.allow_missing_op:
            return fail("the built tool does not register pto.divf:\n"
                        + wrong_class.stderr)
        print("SKIP: probe tool registers attributes but not pto.divf")
    elif "precisionType" not in wrong_class.stderr:
        return fail("wrong-class failure did not identify precisionType:\n"
                    + wrong_class.stderr)

    if not missing_op:
        absent = run_tool(tool, scalar_module(None))
        if absent.returncode != 0:
            return fail("an absent pto.divf precisionType no longer parses:\n"
                        + absent.stderr)
        if "precisionType" in absent.stdout:
            return fail("an absent precisionType was materialized by the printer")

    print("generated attribute parse/print: ok")
    print(f"checked selectors: {len(TOKENS)}")
    print("unknown selector rejected: ok")
    if missing_op:
        print("wrong typed attribute class: skipped (probe has no pto.divf)")
        print("absent default: skipped (probe has no pto.divf)")
    else:
        print("wrong typed attribute class rejected: ok")
        print("absent default preserved: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
