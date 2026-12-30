# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import unittest

from ptoas.mlir import ir
from ptoas.mlir.dialects import pto
from ptodsl._pipe_namespace import pipe


class ControlPipeTest(unittest.TestCase):
    def setUp(self):
        self.ctx = ir.Context()
        pto.register_dialect(self.ctx, load=True)

    def test_scalar_surface(self):
        with self.ctx, ir.Location.unknown():
            module = ir.Module.parse("""
              module attributes {pto.target_arch = "a5"} {
                func.func @vec(%v: i32) attributes {pto.kernel_kind = #pto.kernel_kind<vector>} {
                  return
                }
                func.func @cube() attributes {pto.kernel_kind = #pto.kernel_kind<cube>} {
                  return
                }
              }""")
            vec, cube = module.body.operations
            config = "#pto.ctrl_pipe<payload = i32, aivs = aiv1, merge = none>"
            with ir.InsertionPoint.at_block_begin(vec.regions[0].blocks[0]):
                tx = pipe.v2c(id=7, ctrl=config, slot_num=2, channel="req", peer_func="cube")
                tx.init_simd()
                tx.push(vec.regions[0].blocks[0].arguments[0])
                reply = pipe.c2v(id=8, ctrl=config, slot_num=2, channel="rsp", peer_func="cube")
                reply.init_simd()
                reply.pop()
                reply.free()
            with ir.InsertionPoint.at_block_begin(cube.regions[0].blocks[0]):
                rx = pipe.v2c(id=20, ctrl=config, slot_num=2, channel="req", peer_func="vec")
                rx.init_cube()
                value = rx.pop()
                rx.free()
                response = pipe.c2v(id=21, ctrl=config, slot_num=2, channel="rsp", peer_func="vec")
                response.init_cube()
                response.push(value)
            module.operation.verify()
            text = str(module)
            self.assertIn("aivs = aiv1", text)
            self.assertIn("pto.tpush_to_aic", text)
            self.assertIn("pto.tpop_from_aiv", text)
            self.assertIn("pto.tpush_to_aiv", text)
            self.assertIn("pto.tpop_from_aic", text)
            self.assertNotIn("slot_size", text)
            self.assertNotIn("reserve_buffer", text)
            ir.Module.parse(text).operation.verify()

    def test_directional_control_options(self):
        with self.ctx, ir.Location.unknown():
            ctrl = ir.Attribute.parse("#pto.ctrl_pipe<payload = i32, aivs = aiv1, merge = none>")
            options = dict(id=7, ctrl=ctrl, channel="msg", peer_func="peer", slot_num=2)
            for make_pipe in (pipe.c2v, pipe.v2c):
                with self.subTest(direction=make_pipe.__name__):
                    endpoint = make_pipe(slot_size=4, **options)
                    self.assertEqual(endpoint.slot_size, 4)
                    self.assertEqual(endpoint.entry_type, ir.IntegerType.get_signless(32))
                    self.assertRaisesRegex(ValueError, "i32 payload", make_pipe, slot_size=8, **options)
                    self.assertRaisesRegex(ValueError, "buffers or options", make_pipe, nosplit=False, **options)
                    self.assertRaises(TypeError, make_pipe, direction="c2v", **options)

    def test_public_builders(self):
        with self.ctx, ir.Location.unknown():
            ctrl = ir.Attribute.parse("#pto.ctrl_pipe<payload = i32, aivs = both, merge = none>")
            for prefix, stem in (("Aic", "aic"), ("Aiv", "aiv")):
                for builder in (getattr(pto, prefix + "InitializePipeOp"), getattr(pto, prefix + "InitializePipe"),
                                getattr(pto, stem + "_initialize_pipe")):
                    op = builder(1, ctrl=ctrl, channel="reply", peer_func="peer")
                    self.assertEqual(op.attributes["slot_size"].value, 4)
                    self.assertEqual(builder(1, 256).attributes["slot_size"].value, 256)
                    self.assertEqual(builder(dir_mask=1, slot_size=256).attributes["slot_size"].value, 256)
                op_class = getattr(pto, prefix + "InitializePipeOp")
                self.assertIs(getattr(pto, prefix + "InitializePipe"), op_class)
                factory = getattr(pto, stem + "_initialize_pipe")
                self.assertIsInstance(factory(1, 256).opview, op_class)
                self.assertIsInstance(factory(1, ctrl=ctrl, channel="reply", peer_func="peer").opview, op_class)
            for name in ("TPopCtrlOp", "TPopCtrl", "tpop_ctrl", "TPushCtrlOp", "InitializeCtrlPipeOp"):
                self.assertFalse(hasattr(pto, name))


if __name__ == "__main__":
    unittest.main()
