// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- SlotAffineAnalysis.h - Tile slot affine compare         --*- C++ -*-===//
//
// Affine helpers for multi-buffer slots and dense full-row subviews.
// Subview proofs are kept separate from general memory aliasing.
// Small affine helper used by the multi-buffer sync path. InsertSync consumes
// it to decide, for two `pto.multi_tile_get`
// slot-index SSA expressions, whether they are provably equal modulo N,
// provably disjoint modulo N, or indeterminate. The result lets sync
// shrink event-id count or skip same-iter forward syncs entirely when
// producer and consumer touch different slots in every iteration.
//
//===----------------------------------------------------------------------===//

#ifndef PTO_TRANSFORMS_SLOTAFFINEANALYSIS_H
#define PTO_TRANSFORMS_SLOTAFFINEANALYSIS_H

#include "mlir/IR/Value.h"
#include <cstdint>
#include <optional>

namespace mlir {
namespace scf {
class ForOp;
} // namespace scf
namespace pto {

class MultiTileGetOp;

/// Three-valued relation between two multi-buffer slot SSA expressions
/// taken modulo `N`. Anything we cannot prove statically degrades to
/// `kUnknown`, which the callers treat conservatively (i.e. fall back to
/// the existing all-slots-may-overlap path).
enum class SlotRelation {
  kEqual,    // a(iv) == b(iv)  (mod N) for every iv
  kDisjoint, // a(iv) != b(iv)  (mod N) for every iv
  kUnknown,  // can neither prove equal nor disjoint
};

/// Find `pto.multi_tile_get` through subview, reshape and bitcast aliases.
/// Returns null if no such operation is found within the bounded view chain.
pto::MultiTileGetOp findMultiTileGetOp(mlir::Value v);

/// Return the slot SSA value carried by `pto.multi_tile_get`. Returns null
/// if the chain does not pass through a multi_tile_get.
mlir::Value findMultiTileSlotExpr(mlir::Value v);

/// Compare two slot SSA expressions modulo `N`. The analysis is
/// intentionally narrow: it accepts the forms commonly produced by
/// frontends and lowerings (`iv % N`, `(iv + c) % N`, `c`, and same-SSA
/// equality) and bails to `kUnknown` for anything else.
/// Examples (all with N == 2):
///   compareSlotSSA(%iv % 2, %iv % 2)         -> kEqual
///   compareSlotSSA((%iv + 1) % 2, %iv % 2)   -> kDisjoint
///   compareSlotSSA((%iv + 3) % 2, %iv % 2)   -> kDisjoint  // 3 % 2 == 1
///   compareSlotSSA((%iv + 2) % 2, %iv % 2)   -> kEqual     // 2 % 2 == 0
///   compareSlotSSA(%iv % 2, %j % 2)          -> kUnknown   // diff symbols
///   compareSlotSSA(arith.constant 0, arith.constant 1) -> kDisjoint
SlotRelation compareSlotSSA(mlir::Value a, mlir::Value b, uint32_t N);

struct SlotRotation {
    unsigned producerOffset;
    unsigned consumerOffset;
    unsigned lowerPhase;
};

struct EventSlotSelectorProof {
    // An absent rotation proves equal selectors with no fixed period.
    std::optional<SlotRotation> rotation;
};

/// Prove a common in-range selector or a unit-step phase shift on the loop IV.
/// The caller must still prove slot identity, execution frequency and order.
std::optional<EventSlotSelectorProof> proveEventSlotSelectors(
    Value producer, Value consumer, scf::ForOp loop, unsigned count);

/// Prove that two dense full-row subviews of the same allocation select
/// different rows in the same iteration. Byte-preserving tile aliases are
/// supported; unknown layouts, ranges, and arithmetic wrap retain dependencies.
/// Subview event modeling remains conservative inside loops; callers must
/// restrict this proof to accesses outside loops.
bool areDisjointSubviewSlots(mlir::Value a, mlir::Value b);

/// Prove that two dense full-row subviews touch different rows in every pair
/// of distinct iterations of `forOp`. Both accesses must select the loop's
/// induction variable from the same loop-invariant allocation. Only constant,
/// in-range bounds and a positive unit step are supported; rotating slots and
/// unknown accesses retain their loop-carried dependencies.
bool areSubviewIterationsDisjoint(mlir::Value a, mlir::Value b,
                                  scf::ForOp forOp);

} // namespace pto
} // namespace mlir

#endif // PTO_TRANSFORMS_SLOTAFFINEANALYSIS_H
