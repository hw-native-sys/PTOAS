// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

#ifndef PTO_VMI_LAYOUT_TREE_DP_H
#define PTO_VMI_LAYOUT_TREE_DP_H

#include "VMILayoutBranchAndBound.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <queue>
#include <unordered_map>

namespace mlir::pto {

class VMILayoutTreeDp {
public:
    using Assignment = SmallVector<const LayoutRelationChoice*, 8>;
    using ConversionCost =
        llvm::function_ref<FailureOr<LayoutAssignmentCost>(OpOperand&, VMILayoutAttr, VMILayoutAttr)>;

    void compress(SmallVectorImpl<LayoutDecision>& decisions);
    // A subsequent solve for this tree can evict the returned assignments.
    ArrayRef<Assignment> solve(unsigned treeId, const VMILayoutPlan& plan, ConversionCost conversionCost);
    void printStatistics(llvm::raw_ostream& os) const;

private:
    struct Compression;
    struct DynamicProgram;
    using Layouts = SmallVector<VMILayoutAttr, 8>;
    struct LayoutsHash {
        size_t operator()(const Layouts& layouts) const
        {
            return llvm::hash_combine_range(layouts.begin(), layouts.end());
        }
    };
    struct Node {
        SmallVector<unsigned, 4> children;
        SmallVector<LayoutRelationChoice, 4> relations;
    };
    struct Tree {
        // Postorder: every child precedes its parent, and the root is last.
        SmallVector<Node, 8> nodes;
        SmallVector<Value, 8> values;
        SmallVector<OpOperand*, 8> uses;
        std::unordered_map<Layouts, SmallVector<Assignment, 4>, LayoutsHash> cache;
        // Track FIFO order without copying keys. Key pointers survive rehashes.
        std::queue<const Layouts*> insertionOrder;
    };
    SmallVector<Tree, 4> trees;
    uint64_t states = 0;
    uint64_t cacheHits = 0, cacheMisses = 0, cacheEvictions = 0;
};

} // namespace mlir::pto
#endif // PTO_VMI_LAYOUT_TREE_DP_H
