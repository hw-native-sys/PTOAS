# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the vdiv selector integration suite against the selected build."""

import os
from pathlib import Path
import shutil
import sys
import unittest


def main():
    if len(sys.argv) != 2:
        raise ValueError("usage: check_vmipat_vdiv_selectors.py <pto-test-opt>")
    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise ValueError(f"missing test tool: {sys.argv[1]}")
    resolved = Path(tool).resolve()
    ods = resolved.parents[2] / "vmipat/PTOOps.json"
    if not ods.is_file():
        raise ValueError(f"missing ODS metadata: {ods}")
    os.environ.setdefault("VMIPAT_TEST_ODS_JSON", str(ods))
    os.environ.setdefault("PTO_TEST_OPT", str(resolved))
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root / "tools/vmipat-gen"))
    modules = ("test_vdiv_selector_registration", "test_vdiv_selector_graphs")
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun == 0:
        raise SystemExit(1)
    print(f"VMIPAT_VDIV_SELECTOR tests={result.testsRun} pass")


if __name__ == "__main__":
    main()
