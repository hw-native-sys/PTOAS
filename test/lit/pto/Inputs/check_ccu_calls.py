# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate independent AIV caller variants and their expected diagnostics."""

import sys
from itertools import count
from pathlib import Path


def write_cases(path, work):
    """Write accepted callers and rejected callers with expected diagnostics."""
    sync = path.read_text(encoding="utf-8")
    single = path.with_name("ccu_single_file.pto").read_text(encoding="utf-8")
    mixed = path.with_name("ccu_mixed.pto").read_text(encoding="utf-8")
    indices = count(1)

    def reject(text, before, after, diagnostic):
        if before not in text:
            raise ValueError(before)
        case = work / f"bad{next(indices)}.pto"
        case.write_text(text.replace(before, after, 1), encoding="utf-8")
        case.with_suffix(".txt").write_text(diagnostic, encoding="utf-8")

    wait = '%done = pto.comm.wait_async_event(%a : !e) {on_failure = "trap"} -> i1'
    submit = "%b = func.call @Fetch(%dst, %src, %peer) : (!v, !v, ui32) -> !e"
    reject(sync, 'on_failure = "trap"', 'on_failure = "ignore"', "expected on_failure to be 'return' or 'trap'")
    reject(sync, wait, "", "must be waited exactly once")
    reject(sync, wait, "%test = arith.cmpi eq, %v, %v : i32\n  scf.if %test { " + wait + " }",
           "must be waited exactly once")
    reject(sync, wait + "\n  " + submit, submit + "\n  " + wait, "resubmission before wait")
    reject(sync, wait, "%x = pto.load %out[%zero] : !pto.ptr<f16>, index -> f16\n  " + wait,
           "buffer access or resubmission before wait")
    reject(sync, wait, "%cond = arith.cmpi eq, %v, %v : i32\n"
           "  %ptr = arith.select %cond, %out, %in : !pto.ptr<f16>\n"
           "  %x = pto.load %ptr[%zero] : !pto.ptr<f16>, index -> f16\n  " + wait,
           "buffer access or resubmission before wait")
    reject(sync, wait, wait + "\n  " + wait.replace("done", "again"), "must be waited exactly once")
    reject(sync, "kernel_kind<vector>", "kernel_kind<cube>", "direct vector AIV entry")
    for name in ("defined", "set_mask_norm", "set_vector_mask", "ptoas_auto_sync_tail", "set_flag", "wait_flag",
                 "PTOAS__DCCI_SINGLE_CACHE_LINE", "PTOAS__GLOBAL_TENSOR_DATA", "get_block_idx"):
        reject(sync.replace("@Fetch", "@" + name), "@repeat", "@check_name", "reserved CCU function name")
    # A pointer argument has no implied alignment. A two-byte offset may
    # either break or restore alignment, depending on its unknown address.
    unknown = sync.replace("%src = pto.make_tensor_view %in,",
                           "%p = pto.addptr %in, %one : !pto.ptr<f16>, index -> !pto.ptr<f16>\n"
                           "  %src = pto.make_tensor_view %p,")
    (work / "valid.pto").write_text(unknown, encoding="utf-8")
    reject(sync, "%src = pto.make_tensor_view %in,",
           "%aligned = pto.assume_divisible %in, 8 : !pto.ptr<f16>\n"
           "  %p = pto.addptr %aligned, %one : !pto.ptr<f16>, index -> !pto.ptr<f16>\n"
           "  %src = pto.make_tensor_view %p,", "data address requires 8-byte alignment")
    reject(sync.replace("4xf16", "?xf16"), "constant 4 : index", "constant 3 : index",
           "multiple of 8 bytes")
    reject(sync, "func.func @repeat", "func.func private @external(!e)\nfunc.func @repeat",
           "CCU types allowed only in pto.ccu signatures")
    entry = sync.split("func.func @repeat", 1)[1].split("// CHECK-LABEL", 1)[0]
    reject(sync, "func.func @repeat", "func.func @another" + entry + "\nfunc.func @repeat", "multiple AIV entries")
    body = sync.split("private @Fetch", 1)[1].split("func.func @repeat", 1)[0]
    reject(sync, "func.func @repeat", "func.func private @fetch" + body + "func.func @repeat",
           "duplicate CCU registration name")
    reject(sync, "strides = [%one]", "strides = [%n]", "contiguous ND slice")
    reject(single.replace("8192xf16", "?xf16"), "%v1 = pto.make_tensor_view %a1, shape = [%n]",
           "%v1 = pto.make_tensor_view %a1, shape = [%one]", "same byte count")
    reject(single, "%root = arith.constant 1", "%root = arith.constant 0", "does not match fixed CCU root")
    collective = path.with_name("ccu_collective.pto").read_text(encoding="utf-8")
    reject(collective, "make_group(%v2, %v3", "make_group(%v0, %v1", "bind the same group")
    reject(collective, "%ev = func.call @FourStages",
           "%alias = func.call @FourStages(%a, %a, %c) : (!g, !g, !g) -> !e\n"
           "  %done = pto.comm.wait_async_event(%alias : !e) -> i1\n  %ev = func.call @FourStages",
           "bind the same group")
    reject(single, "AllReduce(%in, %out)", "AllReduce(%in, %in)", "unused CCU group")
    reject(single.replace("@AllReduce", "@set_intra_block"), "%ev = func.call",
           "pto.set_intra_block <PIPE_S>, 3\n    pto.wait_intra_block <PIPE_S>, 3\n    %ev = func.call",
           "CCU name conflicts with generated AIV call: set_intra_block")
    reject(single, "comm_group<2,", "comm_group<17,", "requires 1..16 ranks")
    reject(single, "comm_group<2,", "comm_group<0,", "requires 1..16 ranks")
    reject(single, "comm_group<2, !pto.tensor_view<8192xf16>", "comm_group<2, !pto.tensor_view<8192xf32>",
           "requires an ND FP16 GM view")
    slices = path.with_name("ccu_partition.pto").read_text(encoding="utf-8")
    pending = slices.replace("@FetchSlice(%target, %source", "@FetchSlice(%source, %target")
    load = "%x = pto.load %in0[%zero] : !pto.ptr<f16>, index -> f16\n  %fetched ="
    reject(pending, "%fetched =", load, "buffer access or resubmission before wait")
    (work / "valid_loop.pto").write_text(pending.replace("%fetched =", load.replace("%in0", "%in1")),
                                         encoding="utf-8")
    # Keep the bad layout on a direct group member, outside the control-flow joins.
    direct = next(line for line in slices.splitlines() if "%vb = pto.make_tensor_view" in line)
    reject(slices, direct, direct.replace("layout<nd>", "layout<dn>"), "ND layout on the source view")
    # %va only reaches the CCU through an if result and a loop-carried value.
    reject(slices, "strides = [%eight, %one]", "strides = [%eight, %two]", "contiguous ND slice")
    # The back edge can introduce a bad view even when the initial value is dense.
    crooked = direct.replace("%vb", "%strided").replace("%eight, %one", "%eight, %two")
    backedge = slices.replace("%source = scf.for", crooked + "\n"
                              "  %bad = pto.partition_view %strided, offsets = [%zero, %zero], "
                              "sizes = [%one, %four] : !v -> !s\n  %source = scf.for")
    reject(backedge, "%useAlt, %alt, %current", "%useAlt, %bad, %current", "contiguous ND slice")
    parent = slices.replace("%recv = pto.partition_view %vc",
                            "%parent = arith.select %choose, %vc, %vd : !v\n  %recv = pto.partition_view %parent")
    (work / "valid_parent.pto").write_text(parent, encoding="utf-8")
    bad_parent = parent.replace("%parent = arith.select %choose, %vc, %vd",
                                crooked.replace("%strided", "%bad0").replace("%in1", "%out0") + "\n" +
                                crooked.replace("%strided", "%bad1").replace("%in1", "%out1") + "\n"
                                "  %parent = arith.select %choose, %bad0, %bad1")
    reject(bad_parent, "%get = func.call @FetchSlice(%target,", "%get = func.call @FetchSlice(%recv,",
           "contiguous ND slice")
    reject(slices.replace("1x4xf16", "2x4xf16").replace("sizes = [%one", "sizes = [%two"),
           "@slices", "@strided", "contiguous ND slice")
    one_rank = mixed.replace("comm_group<2,", "comm_group<1,").replace(
        "%a, %b : !view, !view", "%a : !view").replace("%c, %d : !view, !view", "%c : !view")
    reject(one_rank, "@mixed", "@selfTransfer", "requires a peer distinct from self")
    check_routed_constants(mixed, work, reject)
    check_signal_offsets(mixed, work, reject)
    reject(mixed, "%ev = func.call @GetReduceNotify(%in, %out, %src, %dst,",
           "%base = pto.castptr %ready : !pto.ptr<i32, gm> -> !pto.ptr<f16>\n"
           "  %one = arith.constant 1 : index\n  %n = arith.constant 8192 : index\n"
           "  %overlap = pto.make_tensor_view %base, shape = [%n], strides = [%one] : !view\n"
           "  %ev = func.call @GetReduceNotify(%in, %out, %src, %overlap,", "overlaps the 8-byte signal slot")
    reject(mixed.replace("%dst, %ready, %seq, %self", "%dst, %p, %seq, %self"),
           "%ev = func.call", "%idx = arith.constant 1 : index\n"
           "  %aligned = pto.assume_divisible %ready, 8 : !pto.ptr<i32>\n"
           "  %p = pto.addptr %aligned, %idx : !pto.ptr<i32>, index -> !pto.ptr<i32>\n  %ev = func.call",
           "signal slot requires 8-byte alignment")


def check_routed_constants(mixed, work, reject):
    """group_at selects a slot. Only a local-root collective identifies the executing rank."""
    def bind(slot, peer):
        setup = f"""%slot_i = arith.constant {slot} : i32
  %slot = builtin.unrealized_conversion_cast %slot_i : i32 to ui32
  %peer_i = arith.constant {peer} : i32
  %target = builtin.unrealized_conversion_cast %peer_i : i32 to ui32
  %ev = func.call"""
        return mixed.replace("%ev = func.call", setup).replace("%seq, %self, %peer)", "%seq, %slot, %target)")

    reject(bind(99, 1), "@mixed", "@badSlot", "rank index outside CCU group")
    for peer in (2, 99, -1):
        reject(bind(0, peer), "@mixed", "@badPeer", "CCU peer outside rank range")

    def on_rank_zero(slot, peer):
        local_root = "%local = arith.constant 0 : i32\n  %in = pto.comm.make_group"
        return bind(slot, peer).replace("%in = pto.comm.make_group", local_root).replace("root(%root", "root(%local")

    reject(on_rank_zero(0, 0), "@mixed", "@localPeer", "requires a peer distinct from self")
    # On rank 0, selecting slot 1 for a transfer with peer 1 is legal.
    (work / "valid_slot.pto").write_text(on_rank_zero(1, 1), encoding="utf-8")
    member = """%base = pto.castptr %ready : !pto.ptr<i32, gm> -> !pto.ptr<f16>
  %aligned = pto.assume_divisible %base, 8 : !pto.ptr<f16>
  %delta = arith.constant 1 : index
  %one = arith.constant 1 : index
  %n = arith.constant 8192 : index
  %p = pto.addptr %aligned, %delta : !pto.ptr<f16>, index -> !pto.ptr<f16>
  %bad = pto.make_tensor_view %p, shape = [%n], strides = [%one] : !view
  %in = pto.comm.make_group(%bad,"""
    reject(bind(0, 1), "%in = pto.comm.make_group(%a,", member, "data address requires 8-byte alignment")
    indexed = bind(0, 1).replace("tput_async_notify(%dst,", "tput_async_notify(%localIn,")
    reject(indexed, "%in = pto.comm.make_group(%a,", member.replace("constant 1", "constant 0", 1),
           "overlaps the 8-byte signal slot")


def check_signal_offsets(mixed, work, reject):
    """Signal slots occupy eight bytes even though addptr counts i32 elements."""
    setup = """%base = pto.castptr %ready : !pto.ptr<i32, gm> -> !pto.ptr<f16>
  %one = arith.constant 1 : index
  %n = arith.constant 8192 : index
  %payload = pto.make_tensor_view %base, shape = [%n], strides = [%one] : !view
  %idx = arith.constant -2 : index
  %signal = pto.addptr %ready, %idx : !pto.ptr<i32>, index -> !pto.ptr<i32>
  %ev = func.call"""
    adjacent = mixed.replace("%ev = func.call", setup).replace("%src, %dst, %ready,", "%src, %payload, %signal,")
    (work / "valid_adjacent.pto").write_text(adjacent, encoding="utf-8")
    reject(adjacent, "constant -2 : index", "constant -1 : index", "overlaps the 8-byte signal slot")


if __name__ == "__main__":
    write_cases(Path(sys.argv[1]), Path(sys.argv[2]))
