// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "VMIPATNativeLowering.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "PTO/IR/PTO.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::pto {
namespace {

// The generated code uses typed constructors; only payload values come from the root.
static Attribute resolveVMIPATElement(Operation* root, StringRef source, int64_t index, Type carrier)
{
    if (index < 0) {
        return {};
    }
    Attribute value;
    if (auto array = root->getAttrOfType<DenseI64ArrayAttr>(source)) {
        if (index >= array.size()) {
            return {};
        }
        value = IntegerAttr::get(IntegerType::get(root->getContext(), 64), array.asArrayRef()[index]);
    } else {
        auto dense = root->getAttrOfType<DenseElementsAttr>(source);
        if (!dense || index >= dense.getNumElements()) {
            return {};
        }
        value = dense.getValues<Attribute>()[index];
    }
    if (auto integer = dyn_cast<IntegerAttr>(value)) {
        auto target = dyn_cast<IntegerType>(carrier);
        if (!target || target.getWidth() < integer.getValue().getBitWidth()) {
            return {};
        }
        return IntegerAttr::get(target, integer.getValue().zext(target.getWidth()));
    }
    if (auto floating = dyn_cast<FloatAttr>(value)) {
        if (floating.getType() == carrier) {
            return value;
        }
        auto target = dyn_cast<IntegerType>(carrier);
        APInt bits = floating.getValue().bitcastToAPInt();
        if (target && target.getWidth() == bits.getBitWidth()) {
            return IntegerAttr::get(target, bits);
        }
    }
    return {};
}

struct DenseWindow {
    const char* attribute;
    ArrayRef<int16_t> lanes;
    unsigned table;
};

static Value emitDenseTemplate(unsigned table, int selector, Operation* root, PatternRewriter& b, ValueRange inputs);

static Value expandDenseWindow(DenseWindow window, Operation* root, PatternRewriter& builder)
{
    auto dense = root->getAttrOfType<DenseIntElementsAttr>(window.attribute);
    if (!dense || !dense.getElementType().isInteger(1)) {
        return {};
    }
    auto bits = dense.getValues<bool>();
    SmallVector<std::pair<int, int>> runs;
    for (auto [lane, logical] : llvm::enumerate(window.lanes)) {
        if (logical < -1 || logical >= dense.getNumElements()) {
            return {};
        }
        if (logical < 0 || !bits[logical]) {
            continue;
        }
        int position = static_cast<int>(lane);
        if (!runs.empty() && runs.back().second == position) {
            runs.back().second = position + 1;
        } else {
            runs.emplace_back(position, position + 1);
        }
    }
    auto prefix = [&](int count) { return emitDenseTemplate(window.table, count, root, builder, {}); };
    if (runs.empty() || (runs.size() == 1 && runs.front().first == 0)) {
        return prefix(runs.empty() ? 0 : runs.front().second);
    }
    Value active = prefix(window.lanes.size());
    Value result;
    for (auto [begin, end] : runs) {
        Value part = prefix(end);
        if (begin) {
            Value start = prefix(begin);
            part = emitDenseTemplate(window.table, -1, root, builder, {part, start, active});
        }
        if (result) {
            part = emitDenseTemplate(window.table, -2, root, builder, {result, part, active});
        }
        result = part;
    }
    return result;
}

static bool buildDenseWindows(
    Operation* root, PatternRewriter& builder, SmallVectorImpl<Value>& outputs, ArrayRef<DenseWindow> windows)
{
    for (DenseWindow window : windows) {
        Value result = expandDenseWindow(window, root, builder);
        if (!result) {
            return false;
        }
        outputs.push_back(result);
    }
    return true;
}
} // namespace

#include "VMIPATBuilderMetadata.gen.inc"
#include "VMIPATBuilders.gen.inc"

} // namespace mlir::pto
