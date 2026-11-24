#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare catalog metadata and canonicalized MLIR fragments in one process."""

import argparse
import json
import re
import subprocess
from pathlib import Path


FRAGMENT = re.compile(r'R"VMI_PATTERN\((.*?)\)VMI_PATTERN"', re.DOTALL)
FIELD = re.compile(r'"(?:\\.|[^"\\])*"|-?\d+')


def read_catalog(path):
    text = path.read_text(encoding="utf-8")
    entries = []
    previous = text.index("kVMIPATPatterns[]")
    for match in FRAGMENT.finditer(text):
        start = text.rfind("    {", previous, match.start())
        if start < 0:
            raise ValueError(f"missing catalog row before fragment in {path}")
        header = text[start:match.start()]
        fields = tuple(json.loads(value) for value in FIELD.findall(header))
        if len(fields) != 17:
            raise ValueError(f"expected 17 catalog fields, got {len(fields)} in {path}")
        end = text.index("    },", match.end())
        predicate = FIELD.findall(text[match.end():end])
        if len(predicate) > 1:
            raise ValueError(f"expected at most one trailing predicate in {path}")
        fields += (json.loads(predicate[0]) if predicate else "",)
        fragment = match.group(1)
        if not fragment.startswith("module {\n") or not fragment.rstrip().endswith("}"):
            raise ValueError(f"invalid fragment module in {path}")
        entries.append((fields, fragment))
        previous = match.end()
    return entries


def canonical_module(entries, opt):
    body = "".join(fragment[len("module {\n"):].rstrip()[:-1] for _, fragment in entries)
    combined = "module {\n" + body + "}\n"
    completed = subprocess.run([str(opt)], input=combined, text=True,
                               capture_output=True, timeout=120, check=False)
    if completed.returncode:
        raise ValueError(f"fragment verifier failed: {completed.stderr[:4000]}")
    return completed.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--pto-test-opt", type=Path, required=True)
    args = parser.parse_args()
    oracle = read_catalog(args.oracle)
    candidate = read_catalog(args.candidate)
    if len(oracle) != len(candidate):
        raise ValueError(f"row count differs: {len(oracle)} != {len(candidate)}")
    for index, (old, new) in enumerate(zip(oracle, candidate)):
        if old[0] != new[0]:
            raise ValueError(f"metadata differs at row {index}: {old[0]} != {new[0]}")
    print(f"METADATA_EQUAL rows={len(oracle)}")
    old_ir = canonical_module(oracle, args.pto_test_opt)
    new_ir = canonical_module(candidate, args.pto_test_opt)
    if old_ir != new_ir:
        mismatch = next((index for index, (old, new) in enumerate(zip(old_ir, new_ir))
                         if old != new), min(len(old_ir), len(new_ir)))
        raise ValueError(f"canonical fragment graph differs at character {mismatch}")
    print(f"FRAGMENTS_EQUAL rows={len(oracle)} canonical_bytes={len(old_ir)}")


if __name__ == "__main__":
    main()
