# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native exchange smoke tests. Run with the compiler built from this branch."""

import subprocess
import sys
from pathlib import Path
from ptoas.single_core import prepare, annotate, PLAN, SCHEDULE

compiler = sys.argv[1]
for name in ("softmax", "cube"):
    source = Path(__file__).with_name("single_core_" + name + ".pto").read_text()
    if name == "softmax":
        dynamic = source.replace("@softmax(", "@softmax(%bound: index, ").replace("to %n step", "to %bound step")
        for invalid, message in (
            (dynamic, "static loop bounds required"),
            (source.replace(", pto.kernel_kind = #pto.kernel_kind<vector>", ""), "kernel kind"),
        ):
            try:
                prepare(invalid, independent_iterations=True)
            except ValueError as error:
                assert message in str(error), str(error)
            else:
                raise AssertionError("unexpectedly accepted unsupported single-core input")
    request = prepare(source, independent_iterations=True)
    for key in request["buffer_ids"]:
        assert key.split("::")[1] + " = pto.alloc_tile" in request["ir"], key
    plan = dict(
        schema=PLAN,
        input_fingerprint=request["input_fingerprint"],
        loop_id=request["loop_id"],
        trip_count=request["trip_count"],
        schedule_semantics=SCHEDULE,
        buffers=[
            dict(buffer_id=key, count=2, slots=[i % 2 for i in range(request["trip_count"])])
            for key in request["buffer_ids"].values()
        ],
        predicted_latency_us=1.0,
    )
    # A5 row reductions do not access their legacy scratch operand.
    # It has no native lifetime to duplicate; the model also returns one slot.
    if name == "softmax":
        plan["buffers"][-1].update(count=1, slots=[0] * request["trip_count"])
    ir = annotate(request, plan)
    result = subprocess.run(
        [compiler, "-pto-cv-apply-schedule", "-pto-plan-memory", "-pto-resolve-buffer-select"],
        input=ir,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "scf.for" not in result.stdout
    assert "pto.cv.slot = 1" in result.stdout
print("single-core native exchange: softmax and cube passed")
