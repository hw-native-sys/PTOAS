# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Derive VPTO op metadata from the dialect ODS with stock MLIR TableGen.

The spike's generic constructor needs, per op, exactly what a TableGen backend
would read: the mnemonic, the ordered value operands, the ordered attributes,
and the result names.  MLIR 19.1.7 has no JSON backend, but the ODS records are
already parsed by `llvm-tblgen --dump-json`, so this module reads that dump and
projects the spike's ops out of it.  Nothing here is compiled or installed; the
output is a committed data file (`data/ods-ops.json`) so the spike also runs on
a machine without the LLVM build tree.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


#: Records the two policy families construct.  A spike input, not a product
#: registry: construct.py consumes every entry through the same code path.
SPIKE_OPS = (
    "PTO_PsetB8Op",
    "PTO_PsetB16Op",
    "PTO_PsetB32Op",
    "PTO_PltB8Op",
    "PTO_PltB16Op",
    "PTO_PltB32Op",
    "PTO_VcvtOp",
    "PTO_VbitcastOp",
    "PTO_VorOp",
)

#: Regeneration is optional: data/ods-ops.json is committed, so the spike
#: runs without an LLVM tree.  When regenerating, supply the tree explicitly
#: (--llvm-dir or PTOAS_LLVM_DIR); no machine path is hard-coded here.
_TBLGEN_TIMEOUT_SECONDS = 300


class OdsError(Exception):
    """Raised when the ODS dump or one of its records cannot be read."""


def _constraint(records, ref):
    """Classify an ODS argument constraint as a value operand or an attribute."""
    if ref.get("kind") != "def":
        return {"type": ref.get("printable", ""), "is_attr": False, "optional": False}
    name = ref["def"]
    record = records.get(name)
    if record is None:
        return {"type": name, "is_attr": "Attr" in name, "optional": False}
    if record.get("!anonymous"):
        base = record.get("baseAttr", {})
        return {
            "type": base.get("def", name),
            "is_attr": True,
            "optional": bool(record.get("isOptional")),
        }
    superclasses = record.get("!superclasses", [])
    return {
        "type": name,
        "is_attr": "Attr" in superclasses or name.endswith("Attr"),
        "optional": False,
    }


def project(records, record_name):
    """Project one ODS operator record onto the spike's metadata shape."""
    record = records.get(record_name)
    if record is None:
        raise OdsError("ODS record not found: " + record_name)
    operands = []
    attributes = []
    for ref, arg_name in record["arguments"]["args"]:
        info = _constraint(records, ref)
        if info["is_attr"]:
            attributes.append(
                {"name": arg_name, "type": info["type"], "optional": info["optional"]}
            )
        else:
            operands.append({"name": arg_name, "type": info["type"]})
    results = [arg_name for _ref, arg_name in record["results"]["args"]]
    return {
        "record": record_name,
        "op": "pto." + record["opName"],
        "operands": operands,
        "attributes": attributes,
        "results": results,
    }


def run_tblgen(repo_root, llvm_dir):
    """Parse include/PTO/IR/PTOOps.td with llvm-tblgen --dump-json."""
    if not llvm_dir:
        raise OdsError(
            "an LLVM tree is required to regenerate the metadata; pass --llvm-dir "
            "or set PTOAS_LLVM_DIR (data/ods-ops.json is already committed)"
        )
    tblgen = Path(llvm_dir) / "build-shared" / "bin" / "llvm-tblgen"
    if not tblgen.is_file():
        raise OdsError("llvm-tblgen not found under " + str(tblgen))
    ods_path = Path(repo_root) / "include" / "PTO" / "IR" / "PTOOps.td"
    include_dirs = [
        Path(repo_root) / "include",
        Path(llvm_dir) / "build-shared" / "include",
        Path(llvm_dir) / "mlir" / "include",
        Path(llvm_dir) / "build-shared" / "tools" / "mlir" / "include",
    ]
    command = [str(tblgen), "--dump-json", str(ods_path)]
    for include_dir in include_dirs:
        command.extend(["-I", str(include_dir)])
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=_TBLGEN_TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        raise OdsError(
            "llvm-tblgen exit "
            + str(completed.returncode)
            + ": "
            + completed.stderr.strip()[:400]
        )
    return json.loads(completed.stdout)


def build_table(records):
    """Project SPIKE_OPS into the constructor's metadata table."""
    table = {}
    for record_name in SPIKE_OPS:
        projected = project(records, record_name)
        table[projected["op"]] = projected
    return table


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="authoritative tree root")
    parser.add_argument("--llvm-dir", default=os.environ.get("PTOAS_LLVM_DIR", ""))
    parser.add_argument("--out", required=True, help="output data file")
    args = parser.parse_args(argv)
    table = build_table(run_tblgen(args.repo, args.llvm_dir))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("wrote " + args.out + " with " + str(len(table)) + " ops")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
