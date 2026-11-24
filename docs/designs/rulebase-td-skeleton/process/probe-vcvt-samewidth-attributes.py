# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Measure same-width unified vcvt attributes against direct and legacy VPTO."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess


COUNTS = (1, 2, 4, 8, 64, 128, 256)
LAYOUT = "contiguous"
PHYSICAL = re.compile(r"\bpto\.(pset_b\d+|vcvt|vbitcast|vintlv|vdintlv|vor)\b")
ATTR = re.compile(r'(?:rnd|sat) = "[A-Z]+"')


@dataclass(frozen=True)
class Cell:
    source: str
    result: str
    count: int
    rounding: str = ""
    saturate: str = ""


def cells():
    for count in COUNTS:
        yield Cell("si32", "f32", count)
        for source, result in (("f32", "si32"), ("f16", "si16")):
            for saturation in ("SAT", "NOSAT"):
                for rounding in ("", "R", "A", "F", "C", "Z"):
                    yield Cell(source, result, count, rounding, saturation)
        for rounding in ("", "R", "A", "H", "Z"):
            yield Cell("f16", "bf16", count, rounding)
            for saturation in ("SAT", "NOSAT"):
                yield Cell("bf16", "f16", count, rounding, saturation)


def module_for(cell):
    source_type = f"!pto.vmi.vreg<{cell.count}x{cell.source}, #pto.vmi.layout<{LAYOUT}>>"
    result_type = f"!pto.vmi.vreg<{cell.count}x{cell.result}, #pto.vmi.layout<{LAYOUT}>>"
    attributes = []
    if cell.rounding:
        attributes.append(f'rounding = "{cell.rounding}"')
    if cell.saturate:
        attributes.append(f'saturate = "{cell.saturate}"')
    attrs = " {" + ", ".join(attributes) + "}" if attributes else ""
    return (f"module {{ func.func @probe(%x: {source_type}) -> {result_type} {{ "
            f"%y = pto.vmi.vcvt %x{attrs} : {source_type} -> {result_type} "
            f"return %y : {result_type} }} }}")


def lower(binary, program, passes):
    return subprocess.run((str(binary), "-", *passes, "-verify-each"),
                          input=program, text=True, capture_output=True,
                          timeout=30, check=False)


def check_cell(binary, cell):
    program = module_for(cell)
    direct = lower(binary, program, ("-vmi-to-vpto",))
    legacy = lower(binary, program, ("-vmi-lower-unified-to-legacy", "-vmi-to-vpto"))
    result = {"source": cell.source, "result": cell.result, "count": cell.count,
              "rounding": cell.rounding, "saturate": cell.saturate,
              "direct": direct.returncode == 0, "legacy": legacy.returncode == 0}
    if direct.returncode != 0 or legacy.returncode != 0:
        result["directError"] = direct.stderr.splitlines()[:1]
        result["legacyError"] = legacy.stderr.splitlines()[:1]
        return result
    result["equal"] = direct.stdout == legacy.stdout
    result["sha256"] = hashlib.sha256(direct.stdout.encode()).hexdigest()
    result["physical"] = PHYSICAL.findall(direct.stdout)
    result["vcvtAttrs"] = [ATTR.findall(line) for line in direct.stdout.splitlines()
                           if "pto.vcvt " in line]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    if not binary.is_file():
        parser.error("binary must be a regular file")
    with ThreadPoolExecutor(max_workers=8) as executor:
        records = list(executor.map(lambda cell: check_cell(binary, cell), cells()))
    failures = [row for row in records if not (row["direct"] and row["legacy"] and
                                             row.get("equal"))]
    if failures:
        raise RuntimeError(f"same-width VPTO failures: {failures[:3]}")
    for row in records:
        expected = [f'rnd = "{row["rounding"] or "R"}"']
        if row["saturate"]:
            expected.append(f'sat = "{row["saturate"]}"')
        if any(sorted(attrs) != sorted(expected) for attrs in row["vcvtAttrs"]):
            raise RuntimeError(f"physical attributes differ: {row}")
    by_signature = {(row["source"], row["result"], row["count"],
                     row["saturate"], row["rounding"]): row for row in records}
    default_pairs = 0
    for row in records:
        if row["rounding"]:
            continue
        explicit = by_signature.get((row["source"], row["result"], row["count"],
                                     row["saturate"], "R"))
        if explicit:
            default_pairs += 1
            if row["sha256"] != explicit["sha256"]:
                raise RuntimeError(f"default and explicit R differ: {row}")
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n"
                                    for row in records), encoding="utf-8")
    summary = Counter((row["source"], row["result"], row["direct"],
                       row["legacy"], row.get("equal")) for row in records)
    print(f"cells={len(records)} output={args.output}")
    for key, count in sorted(summary.items()):
        print(f"{key}: {count}")
    print(f"default_equals_R={default_pairs}")


if __name__ == "__main__":
    main()
