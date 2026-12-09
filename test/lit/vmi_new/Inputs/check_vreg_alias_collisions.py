# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check VMI spelling conflicts against the built PTO operation catalog and parser."""

import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def alias_catalog(records):
    registered = {
        "pto." + records[name]["opName"]
        for name in records["!instanceof"]["Op"]
        if records[name]["opDialect"]["def"] == "PTO_Dialect"
    }
    aliases = defaultdict(set)
    for name in registered:
        if name.startswith("pto.vmi."):
            mnemonic = name[len("pto.vmi."):]
            stem = mnemonic[1:] if mnemonic.startswith("v") else mnemonic
            aliases["pto.t" + stem].add(name)
    return registered, aliases


PRINT_FLAGS = ["--mlir-print-op-generic", "--mlir-print-debuginfo", "--mlir-print-local-scope"]


def located_vmi_ops(output, filename):
    """Read generic operation names and their source coordinates from MLIR."""
    source_location = re.compile(r' loc\("' + re.escape(filename) + r'":(\d+):(\d+)\)$')
    for line in output.splitlines():
        op = re.search(r'"(pto\.vmi\.[\w.]+)"\(', line)
        location = source_location.search(line)
        if op and location:
            yield op[1], int(location[1]), int(location[2])


def check_overload_examples(tool, fixture, aliases):
    # The parser supplies the original spelling's location even when the source
    # spans several lines. Only bare short forms count towards overload coverage.
    source = fixture.read_text(encoding="utf-8")
    encoded = source.encode()
    offsets = [0]
    for line in encoded.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    spelling = re.compile(rb"(pto\.[\w.]+)(?:\s|//[^\n]*)*(vreg\b)?")
    result = subprocess.run([tool, *PRINT_FLAGS], input=source, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(result.stderr)
    observed = defaultdict(set)
    for target, row, column in located_vmi_ops(result.stdout, "<stdin>"):
        token = spelling.match(encoded, offsets[row - 1] + column - 1)
        if token and not token[2]:
            observed[token[1].decode()].add(target)
    for short, candidates in sorted(aliases.items()):
        missing = candidates - observed[short]
        if len(candidates) > 1 and missing:
            raise SystemExit(f"{short}: add a dispatch case to {fixture.name} for {', '.join(sorted(missing))}")


def check_registered_hooks(tool, aliases, shared):
    # Use a generic body for every shape. If the empty body fails verification,
    # MLIR still prints the operation it created in its diagnostic note. A tile
    # parser rejecting the spelling before operation creation cannot pass.
    probes = [
        (short, keyword)
        for short in sorted(shared)
        for keyword in ("", "vreg ")
    ]
    source = "\n// -----\n".join(
        f'{short} {keyword}() : () -> () loc("hook":{row}:1)'
        for row, (short, keyword) in enumerate(probes, 1)
    )
    result = subprocess.run([tool, *PRINT_FLAGS, "--split-input-file", "--mlir-print-op-on-diagnostic"],
                            input=source, capture_output=True, text=True)
    if result.returncode not in (0, 1):
        raise SystemExit(result.stderr)
    # A probe may appear in stdout (valid op) or stderr (verifier note).
    resolved = {row: target for target, row, _ in located_vmi_ops(result.stdout + result.stderr, "hook")}
    for row, (short, keyword) in enumerate(probes, 1):
        if resolved.get(row) not in aliases[short]:
            raise SystemExit(f"{short} {keyword}(): expected {' or '.join(sorted(aliases[short]))}, "
                             f"got {resolved.get(row, 'no VMI operation from the registered PTO parser')}")


if __name__ == "__main__":
    operations, spellings = alias_catalog(json.loads(Path(os.environ["VMIPAT_TEST_ODS_JSON"]).read_bytes()))
    if not spellings:
        raise SystemExit("No PTO VMI operations found in the build's ODS catalog")
    check_overload_examples(sys.argv[1], Path(sys.argv[2]), spellings)
    check_registered_hooks(sys.argv[1], spellings, operations.intersection(spellings))
