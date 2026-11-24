# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify finite cast patterns are both default enabled and ODS valid."""

from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from vmipat_gen import register_rules
from vmipat_framework import load_schemas


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: check_vmipat_cast_default.py <pto-test-opt> [--relation] <pattern-id>...")
    relation_only = sys.argv[2] == "--relation"
    pattern_ids = sys.argv[3:] if relation_only else sys.argv[2:]
    if not pattern_ids:
        raise SystemExit("at least one pattern ID is required")
    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise SystemExit("pto-test-opt is missing")
    ods = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    if not ods.is_file():
        raise SystemExit(f"ODS export is missing: {ods}")
    registered = {rule.pattern: rule.op for rule in register_rules(load_schemas(ods))}
    missing = [name for name in pattern_ids if name not in registered]
    if missing:
        raise SystemExit(f"cast patterns are not default enabled: {missing}")
    print(f"default {'cast relations' if relation_only else 'cast patterns'}: {len(pattern_ids)}")


if __name__ == "__main__":
    main()
