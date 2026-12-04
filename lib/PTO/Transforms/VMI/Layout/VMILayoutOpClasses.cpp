// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
//
//===- VMILayoutOpClasses.cpp - VMI layout op classification --------------===//
//
// Generated representation metadata is the only root classification authority.
// Cast predicates follow source lanes and may use proven mask-layout ensures.
// Other concrete non-plain mask contracts remain hard at every caller.
//
//===----------------------------------------------------------------------===//

#include "PTO/IR/PTO.h"
#include "PTO/IR/IntegerVcvtContract.h"
#include "PTO/Transforms/VMILayoutPlanner.h"
#include "PTO/Transforms/VMIPATRepresentationMetadata.h"
#include "PTO/Transforms/VMIPATPatterns.h"

using namespace mlir;

bool mlir::pto::isVMILayoutRepresentationOp(Operation* op)
{
    if (!op) {
        return false;
    }
    bool representationOnly = isVMIPATRepresentationBoundaryRoot(getVMIPATSemanticRoot(op));
    if (!representationOnly) {
        return false;
    }
    // Mainline cast relations reconcile both the source data and its optional
    // predicate through independent ensure queries. A concrete predicate layout
    // must not disable that composition; the planner checks reachability and
    // pins explicit result layouts separately. Keep the whole normalized cast
    // family together rather than admitting individual shape signatures.
    if (isa<VMICvtOp, VMIExtFOp, VMITruncFOp, VMIFPToSIOp, VMIFPToUIOp, VMISIToFPOp, VMIExtSIOp, VMIExtUIOp,
            VMITruncIOp>(op)) {
        return true;
    }
    // A non-plain mask layout is a predicate-granularity / physical-mask
    // contract, not a value representation.  Keep it hard so e.g. a b32
    // lane_stride=2 carry op is still rejected instead of being rewritten as a
    // contiguous op plus mask ensures.
    auto hasHardMaskLayout = [](Type type) {
        auto mask = dyn_cast<VMIMaskType>(type);
        if (!mask) {
            return false;
        }
        VMILayoutAttr layout = mask.getLayoutAttr();
        return layout && (!layout.isContiguous() || layout.getLaneStride() != 1);
    };
    bool hardMaskOperand = llvm::any_of(op->getOperandTypes(), hasHardMaskLayout);
    bool hardMaskResult = llvm::any_of(op->getResultTypes(), hasHardMaskLayout);
    if (hardMaskOperand || hardMaskResult) {
        return false;
    }
    return true;
}
