# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify CCU extraction and generate isolated malformed inputs for the shell test."""

import re
import sys
from pathlib import Path


def check(condition, detail):
    """Report the offending extractor output on failure."""
    if not condition:
        raise AssertionError(detail)


def write_negative_cases(work, original):
    """Vary one source contract at a time, keeping the original single file intact."""
    corrupt = original.replace("ctx1, stage0)", "ctx1)")
    check(corrupt != original, "no dependency to remove")
    (work / "missing.cpp").write_text(corrupt, encoding="utf-8")
    macro = original.replace("__global__ __aicore__ void", "__global__ AICORE void")
    check(macro != original, "missing explicit entry")
    (work / "macro.cpp").write_text(macro, encoding="utf-8")
    split = re.sub(r"return (TBROADCAST[^;]+);", r"auto done = \1; return done;", original)
    check(split != original, "missing terminal broadcast")
    (work / "split.cpp").write_text(split, encoding="utf-8")


def verify_outputs(work):
    """Compare stage routing, AIV rewrites and the manual GEMM AllReduce schedule."""
    reference_header = (work / "reference.hpp").read_text(encoding="utf-8")
    for name, stages in (
        ("single_file", "AllReduce: Reduce -> Broadcast"),
        ("collective", "FourStages: Gather -> Scatter -> Reduce -> Reduce"),
        ("p2p", "Exchange: Get -> Put"),
        ("mixed", "GetReduceNotify: Get -> Reduce -> PutNotify"),
        ("partition", "Distribute: Broadcast"),
        ("sync", "Fetch: Get"),
        ("gemm_ar", "AllReduce: Reduce -> Broadcast"),
    ):
        log = (work / f"{name}.log").read_text(encoding="utf-8")
        header = (work / f"{name}.hpp").read_text(encoding="utf-8")
        aiv = (work / f"{name}.out.cpp").read_text(encoding="utf-8")
        check("__ccu__" not in aiv and "ccu::GetContext()" not in aiv, aiv)
        check("PTOAS__SCALAR_GM_STORE_FLUSH" not in aiv, aiv)
        check(stages in log, log)
        check("pto::comm::ccu::CcuKernel<" in header, header)
        if name in ("single_file", "gemm_ar"):
            check(aiv.count("CcuExecContext ptoCcuContext_AllReduce") == 1, aiv)
            check(aiv.count(".Wait()") == 1 and "AllReduce(" not in aiv, aiv)
        if name == "partition":
            check("CcuFusionOpKind::Broadcast, 0u, 1u, 0u" in header, header)
            check("FetchSlice: Get" in log and "SubmitRouted_FetchSlice(" in aiv, log)
            check("= (GlobalTensor<" not in aiv, aiv)
        if name == "sync":
            check(aiv.count("CcuExecContext ptoCcuContext_Fetch") == 1, aiv)
            check(aiv.count("::SubmitRouted_Fetch(") == 2 and aiv.count(".Wait()") == 2, aiv)
        if name == "gemm_ar":
            nodes = r"CcuFusionOpKind::(?:Reduce|Broadcast),[^}]+"
            schedule = re.findall(nodes, header)
            check(schedule and schedule == re.findall(nodes, reference_header), header)
            check("kCompact = true" in header and "ccu::SubmitCcuProgram(" in aiv, header)
        if name == "collective":
            check("CcuFusionOpKind::Gather, 0u, 1u, 0u" in header and "HCCL_REDUCE_MAX" in header, header)
        if name == "mixed":
            check("CcuP2pOp::PutNotify" in aiv and "SubmitRouted_GetReduceNotify(" in aiv, aiv)
        if name == "p2p":
            check("TestCcuRoutedSample" in aiv and "SubmitRouted_Publish" in aiv, aiv)
        if name == "single_file":
            check("CcuFusionOpKind::Reduce, 0u, 2u, 1u" in header, header)
            check("CcuFusionOpKind::Broadcast, 2u, 1u, 1u" in header, header)
            check("ccu::SubmitCcuProgramViews<0u, 2u, 2u, 1u>" in aiv, aiv)
            write_negative_cases(work, (work / "single_file.cpp").read_text(encoding="utf-8"))
        print(f"{name}: SINGLE, {stages}")


if __name__ == "__main__":
    verify_outputs(Path(sys.argv[1]))
