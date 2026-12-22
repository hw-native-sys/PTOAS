# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile and run the registered Linx CPU-SIM runtime tests."""

import argparse
import contextlib
import json
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "test" / "linx" / "Runtime"
PTO_ISA_REPO = "https://gitcode.com/cann/pto-isa.git"


def run_command(*args):
    """Log the exact command and fail the gate on errors or stalls."""
    command = [str(arg) for arg in args]
    print(f"+ {shlex.join(command)}", flush=True)
    subprocess.run(command, check=True, timeout=300)


def run_case(args, output, name, kernels, compiler_flags):
    """Build the driver next to this invocation's generated sources."""
    print(f"Linx CPU-SIM: {name}", flush=True)
    output.mkdir()
    for generated, source in kernels.items():
        run_command(args.ptoas, "--pto-arch=linx", REPO_ROOT / source, "-o", output / generated)

    driver = output / "main.cpp"
    shutil.copyfile(RUNTIME_DIR / name / "main.cpp", driver)
    executable = output / name
    run_command(args.cxx, *compiler_flags, "-I", output, driver, "-o", executable)
    run_command(executable)


@contextlib.contextmanager
def backend_source(local_root, revision):
    """Fetch a clean pinned GitCode checkout in CI, or use an explicit local tree."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("PTO-ISA revision must be a full commit SHA")
    with contextlib.ExitStack() as stack:
        if local_root is None:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="linx-pto-isa-")))
            run_command("git", "init", "-q", root)
            run_command("git", "-C", root, "fetch", "--depth=1", "--no-tags", PTO_ISA_REPO, revision)
            run_command("git", "-C", root, "checkout", "--quiet", "--detach", revision)
        else:
            root = local_root.resolve(strict=True)
        if (root / ".git").exists():
            actual = subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"], text=True, timeout=30
            ).strip()
            if actual != revision:
                raise ValueError(f"PTO-ISA HEAD {actual} does not match manifest pin {revision}")
        else:
            actual = "unknown (local source without Git metadata)"
        print(f"PTO-ISA source revision: {actual} (manifest pin: {revision})", flush=True)
        yield root


def main():
    """Generate and execute each suite using the compiler from the current build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptoas", required=True, help="path to the built PTOAS compiler")
    parser.add_argument("--pto-isa-root", type=Path, help="use a local PTO-ISA tree instead of fetching the pin")
    parser.add_argument("--cxx", default="g++-15", help="host C++ compiler")
    parser.add_argument("--output-dir", required=True, type=Path, help="directory for generated C++ and binaries")
    args = parser.parse_args()

    config = json.loads((RUNTIME_DIR / "config" / "cpu-sim.json").read_text(encoding="utf-8"))
    cases = config["cases"]
    if not cases:
        parser.error("no CPU-SIM suites are registered")
    run_command(args.ptoas, "--version")
    run_command(args.cxx, "--version")

    # Keep generated kernels and binaries as per-run artifacts for debugging.
    run_dir = args.output_dir.resolve() / "suites" / f"run-{uuid.uuid4().hex}"
    run_dir.mkdir(mode=0o700, parents=True)
    print(f"Linx CPU-SIM output: {run_dir}", flush=True)
    flags = [f"-std={config['cxx_standard']}", *config["compile_flags"]]
    flags.extend(f"-D{macro}" for macro in config["defines"])
    with backend_source(args.pto_isa_root, config["revision"]) as isa_root:
        flags.extend(f"-I{isa_root / include}" for include in config["include_dirs"])
        for name, kernels in cases.items():
            run_case(args, run_dir / name, name, kernels, flags)
    print(f"Linx CPU-SIM: {len(cases)} suites passed", flush=True)


if __name__ == "__main__":
    main()
