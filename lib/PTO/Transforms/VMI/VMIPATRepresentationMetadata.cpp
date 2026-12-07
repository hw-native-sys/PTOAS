// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use this
// file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON AN
// "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR
// A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
// the full text of the License.

//===- VMIPATRepresentationMetadata.cpp - generated boundary roots ---------===//
//
// The Python generator owns the representation-boundary classification.  It
// reads the ODS marker and emits a sorted root-name table.  This unit is the
// only native consumer: structural analysis asks about a root by name and never
// inspects an operation list, a pattern type string, or catalog row order.
//
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/VMIPATRepresentationMetadata.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"

// Generated alongside the native VMIPAT builders.  The table has one entry per marked
// root, so it is independent of the catalog row count and row order.
#include "VMIPATRepresentationMetadata.gen.inc"

using namespace mlir;

bool mlir::pto::isVMIPATRepresentationBoundaryRoot(llvm::StringRef root)
{
    if (root.empty()) {
        return false;
    }
    llvm::ArrayRef<llvm::StringLiteral> roots(
        kVMIPATRepresentationBoundaryRoots, kVMIPATRepresentationBoundaryRootCount);
    return llvm::is_contained(roots, root);
}
