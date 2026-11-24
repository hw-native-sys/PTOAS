// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

//===- VMILayoutSupport.h - VMI layout support queries ------*- C++ -*-===//
//===----------------------------------------------------------------------===//

#ifndef PTO_TRANSFORMS_VMILAYOUTSUPPORT_H
#define PTO_TRANSFORMS_VMILAYOUTSUPPORT_H

#include "PTO/IR/PTO.h"
#include "PTO/IR/VPTOMemoryDist.h"
#include "PTO/Support/CodeConstants.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <string>

namespace mlir::pto {

struct VMIPATPattern;

/// Select the generated graph for fully assigned logical mask types.
FailureOr<const VMIPATPattern *>
findVMIPATMaskConversionPattern(StringRef root, VMIMaskType sourceType,
                                VMIMaskType resultType);

/// Select the least-cost generated conversion using the solver physical-cost
/// comparison. Alias returns may duplicate/reorder parts and change arity.
FailureOr<const VMIPATPattern *>
findVMIPATDataConversionPattern(VMIVRegType sourceType, VMIVRegType resultType);

struct VMIEnsureLayoutFact {
  VMILayoutAttr sourceLayout;
  VMILayoutAttr resultLayout;
  const VMIPATPattern *pattern = nullptr;
};

struct VMIEnsureMaskLayoutFact {
  VMILayoutAttr sourceLayout;
  VMILayoutAttr resultLayout;
  // True only for the identity-carrier relation.  A physical-lane permutation
  // such as contiguous <-> block_deinterleaved is never a forward, even when
  // both sides have the same physical arity.
  bool forwardsPhysicalParts = false;
};

enum class VMICastLayoutPort {
  Source,
  Result,
};

struct VMICastLayoutFact {
  VMILayoutAttr sourceLayout;
  VMILayoutAttr resultLayout;
  // Generated graph that produced this relation.
  const VMIPATPattern *pattern = nullptr;
  int64_t sourceBits = 0;
  int64_t resultBits = 0;
  // Extra rearrangement work a cast performs inside its own lowering.  A
  // generated fragment already carries its physical actions, so generated
  // facts leave this at zero; the solver still propagates it into the relation
  // cost.
  int64_t rearrangementCost = 0;
};

enum class VMIVexpdifLayoutPort {
  Source,
  Result,
};

/// A pto.vmi.vexpdif relation the VPTO lowering can realize.  The lowering
/// reads one 256-bit source register at a time, so a relation is legal only
/// when the physical parts of x/max, of the predicate, and of the result line
/// up the way the emitted pto.vexpdif ops produce them:
///
///  * An f32 source keeps its element width, so one source part produces one
///    result part and x, max, the mask, and the result share one layout.  The
///    layout must stay dense with lane_stride = 1: the mask follows the source
///    layout, and its physical granularity is granularity * lane_stride, which
///    the lowering accepts only while it still matches the data element width.
///  * An f16 source widens to f32.  One source part yields the even and the
///    odd lanes of that part as two result parts, so the result has to be
///    deinterleaved = 2 while x, max, and the mask keep their natural lane
///    order (contiguous).
///
/// sourceParts/resultParts are the physical part counts of the source and the
/// result under this relation.  The lowering also requires the mask to produce
/// exactly sourceParts parts and the element-width ratio to connect the two
/// counts, so a row only survives while those part counts agree.
struct VMIVexpdifLayoutFact {
  VMILayoutAttr sourceLayout;
  VMILayoutAttr resultLayout;
  int64_t sourceParts = 0;
  int64_t resultParts = 0;
  int64_t resultPartsPerSourcePart = 1;
  bool preferred = false;
};

class VMILayoutSupport {
public:
  FailureOr<VMIEnsureLayoutFact>
  getEnsureLayoutFact(VMIVRegType sourceType, VMIVRegType resultType,
                      std::string *reason = nullptr) const;

  FailureOr<VMIEnsureMaskLayoutFact>
  getEnsureMaskLayoutFact(VMIMaskType sourceType, VMIMaskType resultType,
                          std::string *reason = nullptr) const;

  // Generated cast candidates.  The generated VMIPAT catalog is the only
  // source of a cast relation for an owned root: each pattern supplies the
  // exact (sourceLayout, resultLayout) pair its lowering produces, and the
  // candidate carries the same physical cost the costed planner charges for
  // that graph.  Candidates are returned cheapest first with a deterministic
  // pattern-id tie-break; no preferred table or narrow-side heuristic is
  // consulted, so equal-cost candidates stay equal.
  //
  // `port`/`layout`, when present, require only the named side to equal
  // `layout`; the other side is chosen by the generated catalog.  This is how
  // propagation and rematerialization ask for the relations that can realize
  // an already-selected layout while the opposite end changes.  Without a
  // named port, both explicit query layouts constrain the relation.  In every
  // case the explicit query element count and element type must match both
  // sides of the pattern.  A candidate whose generated fragment cannot be
  // priced fails the query with a diagnostic instead of being dropped as if
  // the shape were unsupported.
  FailureOr<SmallVector<VMICastLayoutFact, mlir::pto::kValue4>>
  getGeneratedCastLayoutFacts(
      Operation *op, VMIVRegType sourceType, VMIVRegType resultType,
      std::optional<VMICastLayoutPort> port = std::nullopt,
      VMILayoutAttr layout = {}, std::string *reason = nullptr) const;
};

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMILAYOUTSUPPORT_H
