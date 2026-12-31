# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Test runner path handling with a stub emitter and a real C++ compiler."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


RUNTIME_DIR = Path(__file__).resolve().parent


class RunnerPathTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runtime = self.root / "test" / "linx" / "Runtime"
        self.driver_dir = self.runtime / "vadd"
        self.driver_dir.mkdir(parents=True)
        self.output = self.root / "output"
        self.output.mkdir()

        config = json.loads((RUNTIME_DIR / "config" / "cpu-sim.json").read_text(encoding="utf-8"))
        (self.runtime / "config").mkdir()
        config["cases"] = {"vadd": config["cases"]["vadd"]}
        (self.runtime / "config" / "cpu-sim.json").write_text(json.dumps(config), encoding="utf-8")
        shutil.copyfile(RUNTIME_DIR / "run_cpu_sim.py", self.runtime / "run_cpu_sim.py")
        (self.driver_dir / "main.cpp").write_text(
            '#include "generated.cpp"\n'
            '#include <cstdio>\n'
            'int main() {\n'
            '    if (kernel() == 42) return 0;\n'
            '    std::fputs("unexpected kernel result\\n", stderr);\n'
            '    return 1;\n'
            '}\n',
            encoding="utf-8",
        )
        self.ptoas = self.root / "ptoas"
        # The fixture input holds the C++ that the stub is meant to emit.
        self.ptoas.write_text(
            '#!/bin/sh\nif [ "$1" = --version ]; then echo "fixture emitter"; exit 0; fi\ncp "$2" "$4"\n',
            encoding="utf-8",
        )
        self.ptoas.chmod(0o755)

    def run_case(self, value):
        (self.driver_dir / "kernel.pto").write_text(f"int kernel() {{ return {value}; }}\n", encoding="utf-8")
        return subprocess.run(
            [sys.executable, self.runtime / "run_cpu_sim.py", "--ptoas", self.ptoas,
             "--pto-isa-root", self.root, "--output-dir", self.output,
             "--cxx", os.environ.get("CXX", "clang++")],
            capture_output=True,
            text=True,
        )

    def test_stale_source_file_does_not_hide_wrong_kernel_result(self):
        stale = self.driver_dir / "generated.cpp"
        stale.write_text("int kernel() { return 42; }\n", encoding="utf-8")
        result = self.run_case(41)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("unexpected kernel result", result.stderr)
        self.assertEqual(stale.read_text(encoding="utf-8"), "int kernel() { return 42; }\n")

    def test_legacy_output_executable_is_preserved(self):
        legacy = self.output / "vadd"
        legacy.write_bytes(b"legacy executable")
        result = self.run_case(42)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 suites passed", result.stdout)
        self.assertEqual(legacy.read_bytes(), b"legacy executable")


if __name__ == "__main__":
    unittest.main()
