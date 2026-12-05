# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Candidate metadata shared by the Python registration and native code generator."""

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
    candidateKey: str = ""


FIELD_NAMES = CatalogRecord._fields
INTEGER_FIELDS = frozenset(
    index for index, kind in enumerate(CatalogRecord.__annotations__.values()) if kind is int)
