// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

// Private facts live only for one conversion invocation. They never come from
// an IR attribute or selected implementation ID, and describe logical lanes.
class VMIPATConversionFacts : public RewriterBase::Listener {
public:
    bool contains(Value value) const { return allActive.contains(value); }

    void notifyOperationReplaced(Operation* op, ValueRange replacements) override
    {
        if (op->getNumResults() != replacements.size()) {
            return;
        }
        for (auto pair : llvm::zip(op->getResults(), replacements)) {
            Value before = std::get<0>(pair);
            Value after = std::get<1>(pair);
            if (after && isa<VMIMaskType>(before.getType()) && before.getType() == after.getType() &&
                (contains(before) || isVMIPATAllActiveMask(before))) {
                allActive.insert(after);
            }
        }
    }

    void notifyOperationModified(Operation* op) override
    {
        // Region semantics may depend on captured values not listed as operands.
        // Conservatively forget facts for region mutation; ordinary operand
        // replacement only invalidates values downstream of the modified op.
        if (op->getNumRegions()) {
            allActive.clear();
            return;
        }
        SmallVector<Value> invalid;
        for (Value value : allActive) {
            SmallVector<Value> pending{value};
            llvm::DenseSet<Value> visited;
            while (!pending.empty()) {
                Value current = pending.pop_back_val();
                if (!visited.insert(current).second) {
                    continue;
                }
                Operation* definition = current.getDefiningOp();
                if (!definition) {
                    continue;
                }
                if (definition == op || definition->getNumRegions()) {
                    invalid.push_back(value);
                    break;
                }
                llvm::append_range(pending, definition->getOperands());
            }
        }
        for (Value value : invalid) {
            allActive.erase(value);
        }
    }

    void notifyOperationErased(Operation* op) override
    {
        for (Value value : op->getResults()) {
            allActive.erase(value);
        }
    }

private:
    llvm::DenseSet<Value> allActive;
};

static LogicalResult materializeVMIPATCast(
    UnrealizedConversionCastOp cast, OneToNTypeConverter& converter, IRRewriter& rewriter,
    SmallVectorImpl<Value>& replacements)
{
    constexpr StringLiteral castKindName = "__one-to-n-type-conversion_cast-kind__";
    auto kind = cast->getAttrOfType<StringAttr>(castKindName);
    if (!kind) {
        return cast.emitError("invalid OneToN conversion cast kind");
    }
    if (kind.getValue() == "target") {
        if (cast->getNumOperands() != 1) {
            return cast.emitError("target OneToN cast requires one operand");
        }
        auto values =
            converter.materializeTargetConversion(rewriter, cast.getLoc(), cast.getResultTypes(), cast.getOperand(0));
        if (!values) {
            return cast.emitError("failed to create target materialization");
        }
        replacements = *values;
    } else {
        if (cast->getNumResults() != 1) {
            return cast.emitError("source/argument OneToN cast requires one result");
        }
        std::optional<Value> value;
        if (kind.getValue() == "source") {
            value = converter.materializeSourceConversion(
                rewriter, cast.getLoc(), cast.getResult(0).getType(), cast.getInputs());
        } else if (kind.getValue() == "argument" && llvm::all_of(cast.getInputs(), [](Value input) {
                       return isa<BlockArgument>(input);
                   })) {
            value = converter.materializeArgumentConversion(
                rewriter, cast.getLoc(), cast.getResult(0).getType(), cast.getInputs());
        } else {
            return cast.emitError("invalid OneToN source/argument cast");
        }
        if (!value || !*value) {
            return cast.emitError("failed to create source/argument materialization");
        }
        replacements.push_back(*value);
    }
    return success();
}

// LLVM19's public OneToN driver does not accept a listener. Preserve its
// greedy rewrite and source/target/argument materialization sequence locally.
static LogicalResult applyVMIPATOneToNConversion(
    Operation* root, OneToNTypeConverter& converter, const FrozenRewritePatternSet& patterns,
    VMIPATConversionFacts& facts)
{
    constexpr StringLiteral castKindName = "__one-to-n-type-conversion_cast-kind__";
    bool preexistingTag = false;
    root->walk([&](UnrealizedConversionCastOp cast) { preexistingTag |= cast->hasAttr(castKindName); });
    if (preexistingTag) {
        return root->emitError("input contains a reserved OneToN conversion cast tag");
    }
    GreedyRewriteConfig config;
    config.listener = &facts;
    if (failed(applyPatternsAndFoldGreedily(root, patterns, config))) {
        return root->emitError("failed to apply OneToN conversion patterns");
    }
    SmallVector<UnrealizedConversionCastOp> casts;
    root->walk([&](UnrealizedConversionCastOp cast) {
        if (cast->hasAttr(castKindName)) {
            casts.push_back(cast);
        }
    });
    IRRewriter rewriter(root->getContext(), &facts);
    for (auto cast : casts) {
        rewriter.setInsertionPoint(cast);
        SmallVector<Value> replacements;
        if (failed(materializeVMIPATCast(cast, converter, rewriter, replacements))) {
            return failure();
        }
        if (replacements.size() != cast->getNumResults()) {
            return cast.emitError("OneToN materialization result count mismatch");
        }
        for (auto pair : llvm::zip(replacements, cast.getResultTypes())) {
            if (!std::get<0>(pair) || std::get<0>(pair).getType() != std::get<1>(pair)) {
                return cast.emitError("OneToN materialization result type mismatch");
            }
        }
        rewriter.replaceOp(cast, replacements);
    }
    return success();
}
