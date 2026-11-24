# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Binary field layout, shared strings and stable publication."""
import struct
import tempfile
import unittest
from pathlib import Path
from catalog_binary import BinaryCatalog, HEADER, RECORD, INTEGER_FIELDS
from catalog_schema import FIELD_NAMES

class BinaryCatalogTest(unittest.TestCase):
    def test_fields_and_restat(self):
        row = [(-1 if i == 24 else i) if i in INTEGER_FIELDS else "shared" for i in range(len(FIELD_NAMES))]
        row[18] = b"\x00\xffcompressed\x00"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"
            for iteration in range(2):
                with BinaryCatalog(2, directory) as catalog:
                    catalog.add_rows([row, row])
                    catalog.write(path)
                if iteration == 0:
                    timestamp = path.stat().st_mtime_ns
                else:
                    self.assertEqual(timestamp, path.stat().st_mtime_ns)
            data = path.read_bytes()
            magic, rows, strings, roots, ids = HEADER.unpack_from(data)
            self.assertEqual((magic, rows), (b"VMIPAT05", 2))
            def decode(offset, raw=False):
                length, = struct.unpack_from("<Q", data, offset)
                value = data[offset+8:offset+8+length]
                return value if raw else value.decode()
            for index, value in enumerate(RECORD.unpack_from(data, HEADER.size)):
                self.assertEqual(value if index in INTEGER_FIELDS else decode(value, raw=index == 18), row[index])
            self.assertEqual(strings, HEADER.size + 2 * RECORD.size)
            self.assertEqual(struct.unpack_from("<QQ", data, roots), (0, 1))
            self.assertEqual(struct.unpack_from("<QQ", data, ids), (0, 1))

    def test_indexes_preserve_registration_order_within_root(self):
        rows = []
        for root, identifier in (("z", "b"), ("a", "c"), ("z", "a")):
            row = [0 if i in INTEGER_FIELDS else "" for i in range(len(FIELD_NAMES))]
            row[0], row[1] = root, identifier
            rows.append(row)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"
            with BinaryCatalog(len(rows), directory) as catalog:
                catalog.add_rows(rows[:1])
                catalog.add_rows(rows[1:])
                catalog.write(path)
            data = path.read_bytes()
            *_, roots, ids = HEADER.unpack_from(data)
            self.assertEqual(struct.unpack_from("<QQQ", data, roots), (1, 0, 2))
            self.assertEqual(struct.unpack_from("<QQQ", data, ids), (2, 0, 1))

    def test_reject_incomplete_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            with BinaryCatalog(1, directory) as catalog:
                with self.assertRaisesRegex(ValueError, f"{len(FIELD_NAMES)} fields"):
                    catalog.add_rows([[1]])
                with self.assertRaisesRegex(ValueError, "count mismatch"):
                    catalog.write(Path(directory) / "bad.bin")

if __name__ == "__main__":
    unittest.main()
