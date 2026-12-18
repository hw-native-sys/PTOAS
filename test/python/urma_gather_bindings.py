# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from ptoas.mlir.dialects import pto
from ptoas.mlir.ir import Context, InsertionPoint, IntegerType, Location, Module, Type


def check_gather_bindings() -> None:
    """Check shared URMA handles, gather PUT and contiguous GET builders and zero-valued enums."""
    session_type = pto.AsyncSessionType.get_urma()
    event_type = pto.AsyncEventType.get_urma()
    if session_type != Type.parse("!pto.async_session<urma>") or event_type != Type.parse("!pto.async_event<urma>"):
        raise RuntimeError("URMA handle types do not round trip")
    if str(pto.AsyncSessionType.get()) != "!pto.async_session" or str(pto.AsyncEventType.get()) != "!pto.async_event":
        raise RuntimeError("legacy async handle constructors changed")

    module = Module.parse("""
        module attributes {pto.target_arch = "a5"} {
          func.func @gather(%workspace: !pto.ptr<i8, gm>, %dst: !pto.ptr<i8, gm>,
                            %segs: !pto.ptr<i8, gm>, %n: ui32, %scratch: !pto.tile_buf<vec, 1x1280xi8>,
                            %view: !pto.tensor_view<?xf32>)
              attributes {pto.kernel_kind = #pto.kernel_kind<vector>} {
            return
          }
        }
    """)
    block = module.body.operations[0].regions[0].blocks[0]
    workspace, dst, segs, count, scratch, view = block.arguments
    i1 = IntegerType.get_signless(1)
    with InsertionPoint.at_block_begin(block):
        scalar = pto.BuildUrmaSessionOp(session_type, i1, workspace)
        pto.TPutAsyncGatherOp(
            event_type, i1, count, scalar.session,
            dst=dst, segments=segs, segmentCount=count,
        )
        vector = pto.BuildUrmaSessionOp(session_type, i1, workspace, scratch=scratch)
        prefix = pto.TPutAsyncGatherOp(
            event_type, i1, count, vector.session,
            dst=dst, segments=segs, segmentCount=count,
            scratch=scratch, cqe_policy=0, submit_mode=0,
        )
        final = pto.TGetAsyncOp(
            event_type, i1, vector.session, peer=count, scratch=scratch,
            cqe_policy=pto.UrmaCqePolicy.Final, submit_mode=pto.AsyncSubmitMode.DeferAndSubmit,
        )
        pto.WaitAsyncEventOp(final.event, vector.session)
        get = pto.TGetAsyncOp(
            event_type, i1, scalar.session,
            dst=view, src=view, peer=count,
            cqe_policy=0, submit_mode=0,
        )
        put_final = pto.TPutAsyncGatherOp(
            event_type, i1, count, scalar.session,
            cqe_policy=pto.UrmaCqePolicy.Final, submit_mode=pto.AsyncSubmitMode.DeferAndSubmit,
        )
        pto.TestAsyncEventOp(put_final.event, scalar.session)
        payload = pto.comm_tget_async(event_type, i1, scalar.session, dst=view, src=view, peer=count)
        named = pto.comm_tget_async(
            event=event_type, post_ok=i1, session=scalar.session, dst=view, src=view, peer=count,
        )
        commit = pto.comm_tget_async(
            event=event_type, post_ok=i1, session=scalar.session, peer=count, cqe_policy=pto.UrmaCqePolicy.Final,
        )
    for results in (payload, named, commit):
        if [value.type for value in results] != [event_type, i1]:
            raise RuntimeError("explicit URMA GET result types changed")
    if any(str(op.cqe_policy) != "#pto.urma_cqe_policy<no_cqe>" for op in (prefix, get)):
        raise RuntimeError("explicit zero-valued no_cqe policy was dropped")
    if str(get.submit_mode) != "#pto.async_submit_mode<immediate>":
        raise RuntimeError("explicit zero-valued immediate mode was dropped")
    if not module.operation.verify() or not Module.parse(str(module)).operation.verify():
        raise RuntimeError("URMA transfer bindings produced invalid IR")

    with InsertionPoint.at_block_terminator(block):
        for operand, segments in (("dst", "1, 0, 1, 1, 0, 0"), ("src", "0, 1, 1, 1, 0, 0")):
            malformed = pto.TGetAsyncOp(event_type, i1, scalar.session, peer=count, **{operand: view})
            assembly = malformed.operation.get_asm(assume_verified=True)
            malformed.operation.erase()
            if (
                assembly.count("pto.comm.tget_async") != 1
                or f"operandSegmentSizes = array<i32: {segments}>" not in assembly
                or str(view.type) not in assembly
            ):
                raise RuntimeError(f"malformed URMA GET did not preserve its {operand}: {assembly}")


def check_legacy_async_builders() -> None:
    """Check that legacy builders still infer their unparameterized results."""
    module = Module.parse("""
        module {
          func.func @legacy(%workspace: !pto.ptr<i8, gm>, %scratch: !pto.tile_buf<vec, 1x1280xi8>,
                            %view: !pto.partition_tensor_view<128xf32>, %ctx: !pto.prefetch_async_context) {
            return
          }
        }
    """)
    block = module.body.operations[0].regions[0].blocks[0]
    workspace, scratch, view, prefetch_context = block.arguments
    with InsertionPoint.at_block_begin(block):
        session = pto.BuildAsyncSessionOp(scratch, workspace).result
        prefetch_session = pto.GetPrefetchAsyncSessionOp(prefetch_context).result
        put = pto.TPutAsyncOp(view, view, session).result
        event = pto.AsyncEventType.get()
        explicit = (
            pto.TPutAsyncOp(event, view, view, session).result,
            pto.comm_tput_async(event, view, view, session),
            pto.TPutAsyncOp(view, view, session, event=event).result,
            pto.comm_tput_async(view, view, session, event=event),
            pto.TGetAsyncOp(view, view, session, event=event).result,
            pto.comm_tget_async(view, view, session, event=event),
        )
        get = pto.TGetAsyncOp(view, view, session).result
        get_with_keywords = pto.TGetAsyncOp(dst=view, src=view, session=session).result
        get_func = pto.comm_tget_async(view, view, session)
        get_kw = pto.comm_tget_async(dst=view, src=view, session=session)
        prefetch = pto.TPrefetchAsyncOp(view, prefetch_context).result
    session_type = pto.AsyncSessionType.get()
    event_type = pto.AsyncEventType.get()
    if session.type != session_type or prefetch_session.type != session_type:
        raise RuntimeError("legacy async session result inference changed")
    events = (*explicit, put, get, get_with_keywords, get_func, get_kw, prefetch)
    if any(result.type != event_type for result in events):
        raise RuntimeError("legacy async event result inference changed")
    if not module.operation.verify() or not Module.parse(str(module)).operation.verify():
        raise RuntimeError("legacy async builders produced invalid IR")


def main() -> None:
    with Context() as context, Location.unknown(context):
        pto.register_dialect(context, load=True)
        check_gather_bindings()
        check_legacy_async_builders()


if __name__ == "__main__":
    main()
