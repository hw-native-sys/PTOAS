#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run a source PTODSL test without executing unrelated editable-install hooks."""

from pathlib import Path
import importlib
import runpy
import shutil
import sys
import sysconfig


def main():
    if not sys.flags.no_site:
        raise RuntimeError("invoke this helper with Python -S")
    if len(sys.argv) != 3:
        raise ValueError("expected pto-test-opt path and test script")
    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise ValueError("pto-test-opt is unavailable")
    build_python = Path(tool).resolve().parents[2] / "python"
    source_root = Path(__file__).resolve().parents[4]
    # Add dependency modules without processing .pth files or editable hooks.
    for key in ("purelib", "platlib"):
        path = sysconfig.get_path(key)
        if path not in sys.path:
            sys.path.append(path)
    sys.path.insert(0, str(build_python))
    # Load generated bindings before the source package.
    importlib.import_module("ptoas.mlir.ir")

    sys.path.insert(0, str(source_root / "ptodsl"))
    import ptodsl

    expected = (source_root / "ptodsl/ptodsl").resolve()
    if Path(ptodsl.__file__).resolve().parent != expected:
        raise RuntimeError("PTODSL did not load from this source worktree")
    script = Path(sys.argv[2]).resolve()
    sys.argv = [str(script)]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
