# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Closed proof operations with explicit evaluator bindings.

These bindings describe evaluator semantics, not lowering support.
Unannotated operations cannot establish a read-safety proof.
"""

from framework.model.lane_proof import LaneProof, LaneProofKind


# Explicit instruction semantics used only by the VMIPAT proof evaluator.
# Unknown operations establish no proof; ODS supplies signatures, not semantics.
LANE_PROOFS = {
    'PTO_VdupOp': LaneProof(LaneProofKind.SPLAT, 0),
    'PTO_PsetB8Op': LaneProof(LaneProofKind.SEED, 8),
    'PTO_PsetB16Op': LaneProof(LaneProofKind.SEED, 16),
    'PTO_PsetB32Op': LaneProof(LaneProofKind.SEED, 32),
    'PTO_PltB8Op': LaneProof(LaneProofKind.PREFIX, 8),
    'PTO_PltB16Op': LaneProof(LaneProofKind.PREFIX, 16),
    'PTO_PltB32Op': LaneProof(LaneProofKind.PREFIX, 32),
    'PTO_PpackOp': LaneProof(LaneProofKind.PACK, 0),
    'PTO_PunpackOp': LaneProof(LaneProofKind.UNPACK, 0),
    'PTO_PbitcastOp': LaneProof(LaneProofKind.BITCAST, 0),
    'PTO_PnotOp': LaneProof(LaneProofKind.PREDICATE_NOT, 0),
    'PTO_PandOp': LaneProof(LaneProofKind.PREDICATE_AND, 0),
    'PTO_VaddOp': LaneProof(LaneProofKind.ADD, 0),
    'PTO_VmulOp': LaneProof(LaneProofKind.MULTIPLY, 0),
    'PTO_VandOp': LaneProof(LaneProofKind.AND, 0),
    'PTO_VorOp': LaneProof(LaneProofKind.OR, 0),
    'PTO_VcmpsOp': LaneProof(LaneProofKind.COMPARE, 0),
    'PTO_PdintlvB8Op': LaneProof(LaneProofKind.DEINTERLEAVE, 8),
    'PTO_PdintlvB16Op': LaneProof(LaneProofKind.DEINTERLEAVE, 16),
    'PTO_PdintlvB32Op': LaneProof(LaneProofKind.DEINTERLEAVE, 32),
    'PTO_VciOp': LaneProof(LaneProofKind.RAMP, 0),
}
