# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the public CCU builders and the generic assembly parser."""

from ptoas.mlir.dialects import func, pto
from ptoas.mlir.ir import Context, InsertionPoint, Location, Module, Type, UnitAttr


def main():
    with Context() as ctx, Location.unknown(ctx):
        pto.register_dialect(ctx, load=True)
        module = Module.create()
        group = Type.parse("!pto.comm_group<2, !pto.tensor_view<16xf16>>")
        event = Type.parse("!pto.ccu_event")
        view = Type.parse("!pto.tensor_view<16xf16>")
        peer = Type.parse("ui32")
        signal = Type.parse("!pto.ptr<i32, gm>")
        value = Type.parse("i32")
        with InsertionPoint(module.body):
            f = func.FuncOp("AllReduce", ([group, group], [event]), visibility="private")
            f.attributes["pto.ccu"] = UnitAttr.get()
            block = f.add_entry_block()
            with InsertionPoint(block):
                src, dst = block.arguments
                tmp = pto.comm_scratch_like(src)
                reduced = pto.TReduceOp(inputGroup=src, outputGroup=tmp, event=event,
                                        reduceOp=pto.ReduceOpAttr.get(pto.ReduceOp.Sum, ctx))
                sent = pto.comm_tbroadcast(input_group=tmp, output_group=dst, deps=[reduced.result], event=event)
                func.ReturnOp([sent])
            f = func.FuncOp("Copy", ([view, view, peer], [event]), visibility="private")
            f.attributes["pto.ccu"] = UnitAttr.get()
            block = f.add_entry_block()
            with InsertionPoint(block):
                dst, src, rank = block.arguments
                get = pto.comm_tget_async(dst, src, peer=rank, event=event)
                put = pto.TPutAsyncOp(src, dst, peer=rank, event=event, deps=[get])
                get_again = pto.TGetAsyncOp(dst, src, peer=rank, event=event, deps=[put.result])
                sent = pto.comm_tput_async(src, dst, peer=rank, event=event, deps=[get_again.result])
                func.ReturnOp([sent])
            f = func.FuncOp("Publish", ([group, view, signal, value, peer, peer], [event]), visibility="private")
            f.attributes["pto.ccu"] = UnitAttr.get()
            block = f.add_entry_block()
            with InsertionPoint(block):
                src, dst, ready, seq, rank, target = block.arguments
                local = pto.comm_group_at(view, src, rank)
                publish = pto.comm_tput_async_notify(dst, local, ready, seq, target,
                                                     pto.NotifyOpAttr.get(pto.NotifyOp.Set, ctx))
                func.ReturnOp([publish])
            f = func.FuncOp("BuildGroups", ([view, view, view, view, value], []))
            block = f.add_entry_block()
            with InsertionPoint(block):
                a, b, c, d, root = block.arguments
                inputs = pto.comm_make_group(group, [a, b], root)
                outputs = pto.MakeGroupOp(group, [c, d], root)
                submit = func.CallOp([event], "AllReduce", [inputs, outputs.result])
                pto.comm_wait_async_event(submit.result)
                checked = func.CallOp([event], "AllReduce", [inputs, outputs.result])
                pto.comm_wait_async_event(checked.result, on_failure="trap")
                status = func.CallOp([event], "AllReduce", [inputs, outputs.result])
                pto.WaitAsyncEventOp(status.result, on_failure="return")
                func.ReturnOp([])

        generic = module.operation.get_asm(print_generic_op_form=True)
        for segments in ("0, 0, 0, 0, 0, 1, 1, 0", "0, 0, 0, 0, 1, 1, 1", "1, 1, 0, 1, 0, 0", "1, 1, 0, 1, 1"):
            if f"array<i32: {segments}>" not in generic:
                raise AssertionError(generic)
        for text in (generic, str(module)):
            for policy in ("trap", "return"):
                if f'on_failure = "{policy}"' not in text:
                    raise AssertionError(text)
            if not Module.parse(text).operation.verify():
                raise AssertionError(text)


if __name__ == "__main__":
    main()
