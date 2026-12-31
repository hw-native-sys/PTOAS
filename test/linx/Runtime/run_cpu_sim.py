# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile and run the registered Linx CPU-SIM runtime tests."""

import argparse
import json
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path


RUNTIME_DIR = Path(__file__).resolve().parent
REPO_ROOT = RUNTIME_DIR.parents[2]


def run_command(*args):
    command = [str(arg) for arg in args]
    print(f"+ {shlex.join(command)}", flush=True)
    subprocess.run(command, check=True)


def run_case(args, output, name, kernels, compiler_flags):
    print(f"Linx CPU-SIM: {name}", flush=True)
    output.mkdir()
    for generated, source in kernels.items():
        run_command(args.ptoas, "--pto-arch=linx", REPO_ROOT / source, "-o", output / generated)

    driver = output / "main.cpp"
    shutil.copyfile(RUNTIME_DIR / name / "main.cpp", driver)
    executable = output / name
    run_command(args.cxx, *compiler_flags, "-I", output, driver, "-o", executable)
    run_command(executable)


def backend_revision(root, archive_revision):
    if (root / ".git").exists():
        return subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    return archive_revision or "unknown (archive without commit metadata)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptoas", required=True, help="path to the built PTOAS compiler")
    parser.add_argument("--pto-isa-root", required=True, type=Path, help="pinned PTO-ISA source tree")
    parser.add_argument("--pto-isa-revision", help="source commit of a PTO-ISA archive")
    parser.add_argument("--cxx", default="clang++", help="host C++ compiler")
    parser.add_argument("--output-dir", required=True, type=Path, help="directory for generated C++ and binaries")
    args = parser.parse_args()

    config = json.loads((RUNTIME_DIR / "config" / "cpu-sim.json").read_text(encoding="utf-8"))
    cases = config["cases"]
    if not cases:
        parser.error("no CPU-SIM suites are registered")
    isa_root = args.pto_isa_root.resolve()
    revision = backend_revision(isa_root, args.pto_isa_revision)
    print(f"PTO-ISA source revision: {revision} (manifest pin: {config['revision']})", flush=True)
    run_command(args.ptoas, "--version")
    run_command(args.cxx, "--version")

    suites = args.output_dir.resolve() / "suites"
    suites.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=suites))
    print(f"Linx CPU-SIM output: {run_dir}", flush=True)
    flags = [f"-std={config['cxx_standard']}", *config["compile_flags"]]
    flags.extend(f"-D{macro}" for macro in config["defines"])
    flags.extend(f"-I{isa_root / include}" for include in config["include_dirs"])
    for name, kernels in cases.items():
        run_case(args, run_dir / name, name, kernels, flags)
    print(f"Linx CPU-SIM: {len(cases)} suites passed", flush=True)


if __name__ == "__main__":
    main()
