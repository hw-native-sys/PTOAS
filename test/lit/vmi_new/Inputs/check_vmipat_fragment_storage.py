# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise catalog storage tests with this build's ODS metadata."""

import os
from pathlib import Path
import shutil
import sys
import unittest


def main():
    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise ValueError(f"missing physical verifier: {sys.argv[1]}")
    ods = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    if not ods.is_file():
        raise ValueError(f"missing build ODS metadata: {ods}")
    os.environ["VMIPAT_TEST_ODS_JSON"] = str(ods)
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root / "tools/vmipat-gen"))
    suite = unittest.defaultTestLoader.loadTestsFromName("test_fragment_pool")
    result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f"VMIPAT_FRAGMENT_STORAGE tests={result.testsRun} pass")


if __name__ == "__main__":
    main()
