# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Real assignment -> lowering matrix for the supported two/four-channel domain.

The test builds one unannotated VMI function per (N,C,M,element), runs the
layout-assignment pass and the VMIPAT lowering, then evaluates the emitted
physical vintlv/vdintlv graph with an independent lane model.  It does not
import the channel pattern module or its tree helper.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys

LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
# Share the supported type domain, but keep lane evaluation independent of
# pattern graphs and the lowering implementation.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
from type_expansion import STORAGE_BITS

ELEMENTS = tuple(STORAGE_BITS.items())
PAD = object()
OP_RE = re.compile(
    r"^\s*(%[\w.]+), (%[\w.]+) = pto\.(vintlv|vdintlv) "
    r"(%[\w.]+), (%[\w.]+)")
RETURN_RE = re.compile(r"^\s*return\s+(.*?)\s*:")


def triples():
    result = set()
    for count in LEGAL_COUNTS:
        for per_channel in LEGAL_COUNTS:
            if per_channel > count or count % per_channel:
                continue
            channels = count // per_channel
            if channels in (2, 4):
                result.add((count, channels, per_channel))
    return tuple(sorted(result))


def chunk(values, lanes):
    parts = []
    for start in range(0, len(values), lanes):
        part = list(values[start:start + lanes])
        part.extend([PAD] * (lanes - len(part)))
        parts.append(part)
    return parts or [[]]


def vintlv(left, right):
    ordered = [value for pair in zip(left, right) for value in pair]
    return ordered[:len(left)], ordered[len(left):]


def vdintlv(left, right):
    ordered = list(left) + list(right)
    return ordered[::2], ordered[1::2]


def program(op, element, channels, count):
    per_channel = count // channels
    channel = f"!pto.vmi.vreg<{per_channel}x{element}>"
    result = f"!pto.vmi.vreg<{count}x{element}>"
    if op == "merge":
        args = ", ".join(f"%x{index}: {channel}" for index in range(channels))
        inputs = ", ".join(f"%x{index}" for index in range(channels))
        types = ", ".join([channel] * channels)
        body = (f'%r = "pto.vmi.channel_merge"({inputs}) : ({types}) '
                f"-> {result} return %r : {result}")
        return (f"module {{ func.func @merge({args}) -> {result} {{ "
                f"{body} }} }}\n")
    args = f"%src: {result}"
    outputs = ", ".join(f"%x{index}" for index in range(channels))
    types = ", ".join([channel] * channels)
    body = (f'{outputs} = "pto.vmi.channel_split"(%src) : ({result}) '
            f"-> ({types}) return {outputs} : {types}")
    return (f"module {{ func.func @split({args}) -> ({types}) {{ "
            f"{body} }} }}\n")


def lower(tool, text, passes):
    return subprocess.run(
        (tool, "-", *passes, "-verify-each"),
        input=text, text=True, capture_output=True, timeout=60, check=False)


def layout_channels(assigned, op):
    header = next(line for line in assigned.splitlines() if "func.func @" in line)
    layouts = re.findall(r"#pto.vmi.layout<([^>]+)>", header)
    layout = layouts[-1] if op == "merge" else layouts[0]
    if layout == "contiguous":
        return 1
    match = re.fullmatch(r"deinterleaved = ([24])", layout)
    if match is None:
        raise AssertionError(f"unsupported channel boundary layout: {layout}")
    return int(match.group(1))


def evaluate_physical(output, op, element, bits, channels, count, streams=1):
    lanes = 2048 // bits
    values = {}
    if op == "merge":
        per_channel = count // channels
        arg = 0
        for channel in range(channels):
            labels = [f"c{channel}:{lane}" for lane in range(per_channel)]
            for part in chunk(labels, lanes):
                values[f"%arg{arg}"] = part
                arg += 1
    else:
        labels = [f"s:{lane}" for lane in range(count)]
        for stream in range(streams):
            for part in chunk(labels[stream::streams], lanes):
                values[f"%arg{len(values)}"] = part
    returned = None
    for line in output.splitlines():
        match = OP_RE.match(line)
        if match:
            low_name, high_name, name, left_name, right_name = match.groups()
            transform = vintlv if name == "vintlv" else vdintlv
            low, high = transform(values[left_name], values[right_name])
            values[low_name] = low
            values[high_name] = high
            continue
        match = RETURN_RE.match(line)
        if match:
            returned = [item.strip() for item in match.group(1).split(",")]
    if returned is None:
        raise AssertionError("physical module has no return")
    outputs = [values[name] for name in returned]
    if op == "merge":
        per_stream = count // streams
        stream_parts = (per_stream + lanes - 1) // lanes
        recovered = []
        for stream in range(streams):
            start = stream * stream_parts
            recovered.append([value for part in outputs[start:start + stream_parts]
                              for value in part][:per_stream])
        actual = [value for group in zip(*recovered) for value in group]
        expected = [f"c{channel}:{lane}"
                    for lane in range(count // channels)
                    for channel in range(channels)]
    else:
        per_channel = count // channels
        channel_parts = (per_channel + lanes - 1) // lanes
        actual = []
        for channel in range(channels):
            start = channel * channel_parts
            recovered = [value for part in outputs[start:start + channel_parts]
                         for value in part]
            actual.extend(recovered[:per_channel])
        expected = [f"s:{lane * channels + channel}"
                    for channel in range(channels)
                    for lane in range(count // channels)]
    if actual != expected or any(value is PAD for value in actual):
        raise AssertionError(
            f"{op} lane identity failed: C={channels} N={count} {element}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    args = parser.parse_args()
    cells = 0
    for op in ("merge", "split"):
        for element, bits in ELEMENTS:
            for count, channels, _ in triples():
                assigned = lower(args.tool, program(op, element, channels, count),
                                 ("-vmi-layout-assignment",))
                if assigned.returncode:
                    raise AssertionError(assigned.stderr)
                streams = layout_channels(assigned.stdout, op)
                result = lower(args.tool, assigned.stdout, ("-vmi-to-vpto",))
                if result.returncode:
                    raise AssertionError(
                        f"{op} assignment/lowering failed: C={channels} "
                        f"N={count} {element}\n{result.stderr}")
                if "pto.vmi." in result.stdout:
                    raise AssertionError(
                        f"{op} lowering retained VMI: C={channels} N={count} "
                        f"{element}")
                evaluate_physical(result.stdout, op, element, bits, channels, count, streams)
                cells += 1
    print(f"CHANNEL_ALL_COUNTS triples={len(triples())} cells={cells} "
          f"assignment=pass lowering=pass lanes=pass no_vmi=pass")


if __name__ == "__main__":
    main()
