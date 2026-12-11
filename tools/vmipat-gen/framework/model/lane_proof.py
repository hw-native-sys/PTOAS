# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared lane-proof model; concrete instruction bindings belong to definitions."""

from dataclasses import dataclass
from enum import Enum


class LaneProofKind(Enum):
    UNKNOWN = ""
    SEED = "seed"
    PREFIX = "prefix"
    RAMP = "ramp"
    SPLAT = "splat"
    AND = "and"
    OR = "or"
    ADD = "add"
    MULTIPLY = "multiply"
    COMPARE = "compare"
    PREDICATE_NOT = "predicate_not"
    PREDICATE_AND = "predicate_and"
    PACK = "pack"
    UNPACK = "unpack"
    BITCAST = "bitcast"
    DEINTERLEAVE = "deinterleave"


@dataclass(frozen=True)
class LaneProof:
    kind: LaneProofKind = LaneProofKind.UNKNOWN
    bits: int = 0

    def __post_init__(self):
        if not isinstance(self.kind, LaneProofKind):
            raise TypeError("lane proof requires a typed semantic kind")
        fixed = self.kind in (LaneProofKind.SEED, LaneProofKind.PREFIX, LaneProofKind.DEINTERLEAVE)
        if not isinstance(self.bits, int) or isinstance(self.bits, bool):
            raise ValueError("lane proof granularity disagrees with its semantic kind")
        valid_bits = self.bits > 0 if fixed else self.bits == 0
        if not valid_bits:
            raise ValueError("lane proof granularity disagrees with its semantic kind")
