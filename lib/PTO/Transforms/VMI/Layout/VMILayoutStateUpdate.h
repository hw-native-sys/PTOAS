// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

#ifndef PTO_VMI_LAYOUT_STATE_UPDATE_H
#define PTO_VMI_LAYOUT_STATE_UPDATE_H

#include "VMILayoutBranchAndBound.h"

namespace mlir::pto {

/// Roll back only assignments introduced by this search branch or greedy trial.
class VMILayoutStateUpdate {
public:
    VMILayoutStateUpdate(VMILayoutPlan& plan, DenseMap<int, unsigned>& selectedGroups)
        : plan(plan), selectedGroups(selectedGroups)
    {}

    ~VMILayoutStateUpdate()
    {
        for (Value value : values) {
            plan.valueLayouts.erase(value);
        }
        for (OpOperand* use : uses) {
            plan.useLayouts.erase(use);
        }
        for (Operation* op : selections) {
            plan.selectedRelations.erase(op);
        }
        for (Operation* op : patternSelections) {
            plan.selectedPatterns.erase(op);
        }
        for (int group : groups) {
            selectedGroups.erase(group);
        }
    }
    VMILayoutStateUpdate(const VMILayoutStateUpdate&) = delete;
    VMILayoutStateUpdate& operator=(const VMILayoutStateUpdate&) = delete;

    LogicalResult apply(const LayoutRelationChoice& choice)
    {
        if (choice.group >= 0 && !assign(selectedGroups, choice.group, choice.groupChoice, groups)) {
            return failure();
        }
        for (const auto& [value, layout] : choice.values) {
            if (!assign(plan.valueLayouts, value, layout, values)) {
                return failure();
            }
        }
        for (const auto& [use, layout] : choice.uses) {
            if (!assign(plan.useLayouts, use, layout, uses)) {
                return failure();
            }
        }
        if (choice.op && !assign(plan.selectedRelations, choice.op, choice.relationId, selections)) {
            return failure();
        }
        if (choice.op && choice.patternId != UINT32_MAX &&
            !assign(plan.selectedPatterns, choice.op, choice.patternId, patternSelections)) {
            return failure();
        }
        return success();
    }

private:
    template <typename Key, typename Data>
    bool assign(DenseMap<Key, Data>& map, Key key, Data data, SmallVectorImpl<Key>& inserted)
    {
        auto [it, added] = map.try_emplace(key, data);
        if (added) {
            inserted.push_back(key);
        }
        return added || it->second == data;
    }
    VMILayoutPlan& plan;
    DenseMap<int, unsigned>& selectedGroups;
    SmallVector<Value, 8> values;
    SmallVector<OpOperand*, 8> uses;
    SmallVector<Operation*, 4> selections;
    SmallVector<Operation*, 4> patternSelections;
    SmallVector<int, 4> groups;
};

} // namespace mlir::pto

#endif // PTO_VMI_LAYOUT_STATE_UPDATE_H
