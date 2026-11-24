# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared typed catalog schema; field order is the on-disk ABI."""

from typing import NamedTuple


class CatalogRecord(NamedTuple):
    opName: str
    id: str
    sourceTypes: str
    resultTypes: str
    resultCount: int
    rounding: str
    saturate: str
    pmode: str
    instructionTotal: int
    semantic: int
    predicateSetup: int
    interleave: int
    deinterleave: int
    unpack: int
    pack: int
    merge: int
    costRoles: str
    fragment: str
    compressedFragment: str | bytes
    fragmentSize: int
    predicate: str
    operandConditions: str
    memoryReads: int
    memoryWrites: int
    numGroups: int
    memorySetups: int
    order: str
    group: int
    attributeConstraints: str
    attributeConditions: str
    stateConditions: str
    assignmentEligible: int = 1


FIELD_NAMES = CatalogRecord._fields
INTEGER_FIELDS = frozenset(
    index for index, kind in enumerate(CatalogRecord.__annotations__.values()) if kind is int)
UNSIGNED_FIELDS = frozenset({"resultCount", "fragmentSize"})


def render_reader():
    lines = [f"  static constexpr uint64_t recordBytes = {len(FIELD_NAMES) * 8};",
             "  VMIPATPattern pattern(uint64_t index) const {",
             "    const auto offset = headerBytes + index * recordBytes;",
             "    VMIPATPattern row;"]
    for index, name in enumerate(FIELD_NAMES):
        value = f"word(offset + {index * 8})"
        if name in UNSIGNED_FIELDS:
            value = f"smallInteger({value})"
        elif index in INTEGER_FIELDS:
            value = f"static_cast<int64_t>({value})"
        else:
            value = f"string({value})"
        lines.append(f"    row.{name} = {value};")
    lines.extend(["    return row;", "  }"])
    return "\n".join(lines) + "\n"
