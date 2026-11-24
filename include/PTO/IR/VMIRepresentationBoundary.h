// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use this
// file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON AN
// "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR
// A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
// the full text of the License.

#ifndef PTO_IR_VMIREPRESENTATIONBOUNDARY_H
#define PTO_IR_VMIREPRESENTATIONBOUNDARY_H

#include "mlir/IR/OpDefinition.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::pto {

/// Marker for a register-only VMI operation whose logical result is a pure
/// function of logical lanes and whose physical layout is therefore only one
/// representation of that value.  The layout solver may keep the operation's
/// generated natural layout and materialize an independent `ensure_layout` at
/// each annotated operand/result boundary.
///
/// This trait is the ODS-side authority for the representation-boundary
/// property.  `tools/vmipat-gen/layout_metadata.py` reads it from the generated
/// ODS JSON and emits a sorted root-name table; no C++ code carries a per-root
/// operation list or parses a pattern type string.
///
/// Attach this trait only when the operation's semantics are a pure function of
/// logical lanes.  Do not attach it to a memory access, a structural transfer,
/// or an operation whose layout selects physical addresses/parts: those keep a
/// hard layout pin and must be normalized by their own contract.
template <typename ConcreteType>
class VMIRepresentationBoundary
    : public OpTrait::TraitBase<ConcreteType, VMIRepresentationBoundary> {
public:
  static llvm::StringLiteral getTraitName() {
    return llvm::StringLiteral("pto.vmi.representation_boundary");
  }
};

} // namespace mlir::pto

#endif // PTO_IR_VMIREPRESENTATIONBOUNDARY_H
