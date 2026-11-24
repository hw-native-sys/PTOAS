# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Versioned catalog data, generated directly from typed descriptor fields."""

import os
import shutil
import struct
import tempfile
import zlib
from pathlib import Path

from catalog_schema import FIELD_NAMES, INTEGER_FIELDS, render_reader
RECORD = struct.Struct("<" + "q" * len(FIELD_NAMES))
WORD = struct.Struct("<Q")
HEADER = struct.Struct("<8sQQQQ")


class BinaryCatalog:
    def __init__(self, row_count, directory):
        self.row_count = row_count
        self.string_offset = HEADER.size + row_count * RECORD.size
        self.pool = {}
        self.root_keys = []
        self.id_keys = []
        self.rows_written = 0
        self.rows = tempfile.TemporaryFile(dir=directory)
        try:
            self.strings = tempfile.TemporaryFile(dir=directory)
        except BaseException:
            self.rows.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.rows.close()
        self.strings.close()

    def intern(self, value):
        offset = self.pool.get(value)
        if offset is None:
            data = value if isinstance(value, bytes) else value.encode("utf-8")
            offset = self.string_offset + self.strings.tell()
            self.strings.write(WORD.pack(len(data)))
            self.strings.write(data)
            self.pool[value] = offset
        return offset

    def add_rows(self, rows):
        for row in rows:
            if len(row) != len(FIELD_NAMES):
                raise ValueError(f"binary catalog row must have {len(FIELD_NAMES)} fields")
            self.root_keys.append(row[0])
            self.id_keys.append(row[1])
            values = [value if index in INTEGER_FIELDS else self.intern(value)
                      for index, value in enumerate(row)]
            self.rows.write(RECORD.pack(*values))
            self.rows_written += 1

    def write(self, path):
        if self.rows_written != self.row_count:
            raise ValueError("binary catalog row count mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary = Path(output.name)
                root_index = self.string_offset + self.strings.tell()
                id_index = root_index + self.row_count * WORD.size
                output.write(HEADER.pack(b"VMIPAT05", self.row_count,
                                         self.string_offset, root_index, id_index))
                self.rows.seek(0)
                shutil.copyfileobj(self.rows, output)
                self.strings.seek(0)
                shutil.copyfileobj(self.strings, output)
                for keys in (self.root_keys, self.id_keys):
                    for index in sorted(range(self.row_count), key=lambda index: keys[index]):
                        output.write(WORD.pack(index))
            if path.exists() and files_equal(path, temporary):
                return
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def files_equal(left, right):
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as lhs, right.open("rb") as rhs:
        while True:
            chunk = lhs.read(1024 * 1024)
            if chunk != rhs.read(1024 * 1024):
                return False
            if not chunk:
                return True


def render_binary_declarations():
    return ("#ifndef PTO_VMIPAT_DEFINE_READER\n"
            "#define PTO_VMIPAT_BINARY_DATA 1\n"
            "llvm::ArrayRef<VMIPATPattern> getVMIPATPatterns();\n"
            "#else\n" + render_reader() + "#endif\n")


# Both writers use identical compressed fragment bytes; text adds base64.
FRAGMENT_COMPRESSION_LEVEL = 6


def compress_fragment(fragment):
    payload = fragment.encode("utf-8")
    if len(payload) > 0xFFFFFFFF:
        raise ValueError("physical fragment exceeds uint32 size")
    compressed = zlib.compress(payload, FRAGMENT_COMPRESSION_LEVEL)
    if zlib.decompress(compressed) != payload:
        raise ValueError("physical fragment compression is not byte-exact")
    return compressed, len(payload)


def binary_record(record, fragments):
    """Prepare one binary row using a batch-local pool of raw compressed bytes."""
    storage = fragments.get(record.fragment)
    if storage is None:
        storage = compress_fragment(record.fragment)
        fragments[record.fragment] = storage
    compressed, size = storage
    return record._replace(fragment="", compressedFragment=compressed, fragmentSize=size)
