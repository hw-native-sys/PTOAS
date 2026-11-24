# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Recheck the four-stage group-slot, spine, and BF16 vcvt audit cells."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess


COUNTS = (1, 2, 4, 8, 64, 128, 256)
GROUP_COUNTS = (1, 2, 4, 8)
SAME_LAYOUTS = {
    "c": "contiguous",
    "d2": "deinterleaved = 2",
    "d4": "deinterleaved = 4",
    "ls2": "contiguous, lane_stride = 2",
    "ls4": "contiguous, lane_stride = 4",
    "d2ls2": "deinterleaved = 2, lane_stride = 2",
    "d2ls4": "deinterleaved = 2, lane_stride = 4",
    "d4ls2": "deinterleaved = 4, lane_stride = 2",
    "d4ls4": "deinterleaved = 4, lane_stride = 4",
}
STAGES = (
    (),
    ("-vmi-lower-unified-to-legacy", "-pto-validate-vmi-layout-ir"),
    ("-vmi-to-vpto",),
    ("-vmi-lower-unified-to-legacy", "-vmi-to-vpto"),
)
EXPECTED = {
    "group_slots": {"1111": 146, "1100": 32, "1000": 20, "1110": 16, "1010": 10},
    "group_shape_reject": {"0000": 12},
    "spine_16_32": {"1111": 56},
    "spine_fp8": {"1101": 28},
    "bf16_same_layout": {"1111": 84, "1010": 24, "1000": 144},
    "bf16_d4_to_c": {"1111": 4, "1010": 6, "1000": 4},
}


@dataclass(frozen=True)
class Cell:
    group: str
    source: str
    result: str
    count: int
    source_layout: str
    result_layout: str
    attributes: str = ""


def group_slot_cells():
    pairs = (
        ("bf16", "f32", "", 2),
        ("f32", "bf16", 'saturate = "SAT"', -2),
        ("f16", "f32", "", 2),
        ("f32", "f16", 'saturate = "SAT"', -2),
        ("bf16", "f16", 'saturate = "SAT"', 1),
        ("f16", "bf16", "", 1),
        ("si8", "f16", "", 2),
        ("si32", "f32", "", 1),
        ("ui8", "ui16", "", 2),
        ("si8", "si16", "", 2),
        ("si8", "si32", "", 4),
        ("ui8", "ui32", "", 4),
        ("si16", "si32", "", 2),
        ("si32", "si16", 'saturate = "SAT"', -2),
        ("si32", "si8", 'saturate = "NOSAT"', -4),
        ("ui32", "ui8", 'saturate = "SAT"', -4),
        ("f16", "si8", 'saturate = "SAT"', -2),
        ("f16", "f8E4M3FN", 'saturate = "SAT"', -2),
        ("f16", "ui8", 'saturate = "SAT"', -2),
        ("f32", "si32", 'saturate = "SAT"', 1),
    )
    for source, result, attributes, ratio in pairs:
        for count in GROUP_COUNTS:
            for slots in (1, 8):
                strides = [(1, 1)]
                if slots == 8 and ratio in (2, 4):
                    strides.append((ratio, 1))
                elif slots == 8 and ratio in (-2, -4):
                    strides.append((1, -ratio))
                for source_stride, result_stride in strides:
                    def layout(stride):
                        suffix = f", lane_stride = {stride}" if stride != 1 else ""
                        return f"num_groups = {count}, slots = {slots}{suffix}"

                    yield Cell("group_slots", source, result, count,
                               layout(source_stride), layout(result_stride), attributes)
    for count in (64, 128, 256):
        for groups in GROUP_COUNTS:
            layout = f"num_groups = {groups}, slots = 1"
            yield Cell("group_shape_reject", "f16", "f32", count,
                       layout, layout)


def spine_cells():
    pairs = (
        ("f32", "f16", 'saturate = "SAT"', 2),
        ("f16", "f32", "", 2),
        ("f32", "bf16", 'saturate = "SAT"', 2),
        ("bf16", "f32", "", 2),
        ("f32", "f8E4M3FN", 'saturate = "SAT"', 4),
        ("f8E4M3FN", "f32", "", 4),
    )
    for source, result, attributes, stride in pairs:
        group = "spine_fp8" if stride == 4 else "spine_16_32"
        for factor in (2, 4):
            dense = f"deinterleaved = {factor}"
            composite = f"{dense}, lane_stride = {stride}"
            source_layout, result_layout = ((dense, composite) if source == "f32"
                                            else (composite, dense))
            for count in COUNTS:
                yield Cell(group, source, result, count, source_layout,
                           result_layout, attributes)


def bf16_cells():
    pairs = (
        ("bf16", "f32", ""),
        ("f32", "bf16", 'saturate = "SAT"'),
        ("f32", "bf16", 'rounding = "Z", saturate = "SAT"'),
        ("f32", "bf16", 'rounding = "Z", saturate = "NOSAT"'),
    )
    for source, result, attributes in pairs:
        for count in COUNTS:
            for layout in SAME_LAYOUTS.values():
                yield Cell("bf16_same_layout", source, result, count,
                           layout, layout, attributes)
    for attributes in ('saturate = "SAT"',
                       'rounding = "Z", saturate = "NOSAT"'):
        for count in COUNTS:
            yield Cell("bf16_d4_to_c", "f32", "bf16", count,
                       "deinterleaved = 4", "contiguous", attributes)


def run_cell(binary, cell):
    source_type = (f"!pto.vmi.vreg<{cell.count}x{cell.source}, "
                   f"#pto.vmi.layout<{cell.source_layout}>>")
    result_type = (f"!pto.vmi.vreg<{cell.count}x{cell.result}, "
                   f"#pto.vmi.layout<{cell.result_layout}>>")
    attributes = f" {{{cell.attributes}}}" if cell.attributes else ""
    ir = (f"module {{ func.func @probe(%x: {source_type}) -> {result_type} {{ "
          f"%y = pto.vmi.vcvt %x{attributes} : {source_type} -> {result_type} "
          f"return %y : {result_type} }} }}")
    status = []
    for stage in STAGES:
        completed = subprocess.run((str(binary), "-", *stage), input=ir,
                                   text=True, capture_output=True, timeout=15,
                                   check=False)
        status.append("1" if completed.returncode == 0 else "0")
    return cell, "".join(status)


def documented_status(cell):
    if cell.group == "group_shape_reject":
        return "0000"
    if cell.group == "spine_16_32":
        return "1111"
    if cell.group == "spine_fp8":
        return "1101"
    if cell.group == "bf16_same_layout":
        if cell.count < 64:
            return "1000"
        if cell.source == "bf16" or 'rounding = "Z"' in cell.attributes:
            return "1111"
        return "1111" if cell.source_layout == "contiguous" else "1010"
    if cell.group == "bf16_d4_to_c":
        if cell.count < 4:
            return "1000"
        return "1010" if cell.count < 128 else "1111"

    group_slot = "num_groups = " in cell.source_layout
    if not group_slot:
        return None
    same_layout = cell.source_layout == cell.result_layout
    slots_one = "slots = 1" in cell.source_layout
    slots_eight = "slots = 8" in cell.source_layout
    if same_layout and slots_one and (cell.source, cell.result) in {
            ("f16", "f32"), ("f32", "f16"), ("bf16", "f32"),
            ("f32", "bf16")}:
        return "1111"
    if same_layout and slots_eight and (cell.source, cell.result) in {
            ("f16", "f32"), ("f32", "f16")}:
        return "1010"
    if same_layout and slots_eight and (cell.source, cell.result) in {
            ("bf16", "f32"), ("f32", "bf16")}:
        return "1010" if cell.count == 1 else "1111"
    if same_layout and (cell.source, cell.result) in {
            ("bf16", "f16"), ("f16", "bf16")}:
        return "1000"
    if same_layout and slots_eight and (cell.source, cell.result) in {
            ("si32", "f32"), ("f32", "si32"), ("si8", "si16"),
            ("si8", "si32"), ("ui8", "ui16"), ("ui8", "ui32"),
            ("si16", "si32")}:
        return "1111"
    if not same_layout and slots_eight and (cell.source, cell.result) in {
            ("f16", "f32"), ("bf16", "f32"), ("f32", "f16"),
            ("f32", "bf16")}:
        return "1111"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pto_test_opt", type=Path)
    args = parser.parse_args()
    binary = args.pto_test_opt.resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"not an executable file: {binary}")

    cells = [*group_slot_cells(), *spine_cells(), *bf16_cells()]
    if len(cells) != len(set(cells)):
        raise RuntimeError("duplicate probe cells")
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda cell: run_cell(binary, cell), cells))

    mismatches = [(cell, status, documented_status(cell)) for cell, status in results
                  if documented_status(cell) not in (None, status)]
    if mismatches:
        raise RuntimeError(f"documented cell boundaries changed: {mismatches[:3]}")

    for group, expected in EXPECTED.items():
        actual = Counter(status for cell, status in results if cell.group == group)
        if actual != expected:
            examples = [(cell, status) for cell, status in results
                        if cell.group == group and status not in expected]
            raise RuntimeError(f"{group}: expected {expected}, got {actual}; "
                               f"unexpected cells: {examples[:3]}")
        total = sum(actual.values())
        statuses = " ".join(f"{key}:{actual[key]}" for key in sorted(actual))
        print(f"{group}: total={total} intersection={actual['1111']} {statuses}")

    source_root = Path(__file__).resolve().parents[4]
    chain = source_root / "test/lit/vmi_new/vmi_layout_assignment_cast_roundtrip.pto"
    completed = subprocess.run(
        (str(binary), str(chain), "-vmi-lower-unified-to-legacy",
         "-vmi-mask-granularity-assignment", "-vmi-layout-assignment",
         "-vmi-to-vpto", "-verify-each"),
        text=True, capture_output=True, timeout=60, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"closed spine chain failed: {completed.stderr[:600]}")
    print("closed_spine_chain: exit=0")


if __name__ == "__main__":
    main()
