# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Exercise nested and deliberately interleaved TileLib traces."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest

from ptodsl._tracing.active import activate_runtime, activate_session, current_runtime, current_session


class TraceIsolationTest(unittest.TestCase):
    def test_nested_scope_restores_caller_on_exception(self):
        outer, session = object(), object()
        with activate_runtime(outer), activate_session(session):
            with self.assertRaisesRegex(ValueError, "trace stopped"):
                with activate_runtime(object()), activate_session(object()):
                    raise ValueError("trace stopped")
            self.assertIs(current_runtime(), outer)
            self.assertIs(current_session(), session)
            self.assertIsNone(current_runtime(str))
        self.assertIsNone(current_runtime())
        self.assertIsNone(current_session())

    def test_overlapping_workers(self):
        # A worker can release the GIL during materialization. Keep the other
        # trace active while the caller checks its state and exits first.
        started, finish = Event(), Event()

        def worker():
            inner, nested = object(), object()
            with activate_runtime(inner), activate_session(nested):
                started.set()
                self.assertTrue(finish.wait(10))
                self.assertIs(current_runtime(), inner)
                self.assertIs(current_session(), nested)
            self.assertIsNone(current_runtime())
            self.assertIsNone(current_session())

        outer, session = object(), object()
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                with activate_runtime(outer), activate_session(session):
                    other = executor.submit(worker)
                    self.assertTrue(started.wait(10))
                    self.assertIs(current_runtime(), outer)
                    self.assertIs(current_session(), session)
            finally:
                finish.set()
            other.result(timeout=10)
        self.assertIsNone(current_runtime())
        self.assertIsNone(current_session())


if __name__ == "__main__":
    unittest.main()
