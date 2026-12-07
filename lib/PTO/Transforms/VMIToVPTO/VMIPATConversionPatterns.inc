// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

// Default VMIPAT OneToN conversion patterns. Included by VMIToVPTO.cpp.

static FailureOr<SmallVector<Value>> materializeVMIPATFragment(
    Operation* op, const VMIPATPattern& pattern, ValueRange sourceParts, ArrayRef<Value> sourceMemrefs,
    TypeRange resultTypes, PatternRewriter& rewriter)
{
    rewriter.setInsertionPoint(op);
    Operation* previous = op->getPrevNode();
    auto insertedBegin = [&]() {
        return previous ? std::next(previous->getIterator()) : op->getBlock()->begin();
    };
    auto rollback = [&]() {
        while (op->getPrevNode() != previous) {
            rewriter.eraseOp(op->getPrevNode());
        }
    };
    SmallVector<Value> values;
    if (!buildVMIPATFragment(pattern.id, op, sourceParts, sourceMemrefs, rewriter, values)) {
        rollback();
        return rewriter.notifyMatchFailure(op, "native VMIPAT builder failed");
    }
    if (!llvm::equal(llvm::map_range(values, [](Value v) { return v.getType(); }), resultTypes)) {
        rollback();
        return rewriter.notifyMatchFailure(op, "native builder result types mismatch");
    }
    // Check ancestor-dependent constraints at the destination, just as the
    // former fragment clone did. No partially built graph escapes on failure.
    for (auto it = insertedBegin(); it != op->getIterator(); ++it) {
        it->removeAttr("pto.vmipat.cost_role");
        if (failed(mlir::verify(&*it))) {
            rollback();
            return rewriter.notifyMatchFailure(op, "VMIPAT operation is invalid in its destination context");
        }
    }
    return values;
}

struct OneToNVMIPATPattern : OneToNConversionPattern {
    OneToNVMIPATPattern(
        VMIToVPTOTypeConverter& converter, MLIRContext* context, StringRef rootName, VMILoadSafetyPolicy loadSafety,
        const VMIPATConversionFacts& facts)
        : OneToNConversionPattern(converter, rootName, PatternBenefit(200), context),
          loadSafety(loadSafety),
          facts(facts)
    {}

    LogicalResult matchAndRewrite(
        Operation* op, OneToNPatternRewriter& rewriter, const OneToNTypeMapping& operandMapping,
        const OneToNTypeMapping& resultMapping, ValueRange convertedOperands) const override
    {
        // Physical fragments require concrete layouts. The layout assignment
        // chooses those layouts; the resulting op signature identifies its graph.
        for (Type type : op->getOperandTypes()) {
            bool missingLayout = isa<VMIVRegType, VMIMaskType>(type) && !getVMIPatternPortLayout(type);
            if (missingLayout) {
                return failure();
            }
        }
        for (Type type : op->getResultTypes()) {
            if (isa<VMIVRegType, VMIMaskType>(type) && !getVMIPatternPortLayout(type)) {
                return failure();
            }
        }
        const VMIPATPattern* pattern = nullptr;
        PTOReadEnvelopeProof readSafety{PTOReadEnvelopeStatus::Proven, {}};
        if (failed(selectPattern(op, pattern, readSafety))) {
            return failure();
        }
        SmallVector<Value> sourceParts;
        SmallVector<Value> sourceMemrefs;
        if (failed(bindPorts(op, rewriter, operandMapping, convertedOperands, pattern, sourceParts, sourceMemrefs))) {
            return failure();
        }
        TypeRange resultTypes = resultMapping.getConvertedTypes();
        if (readSafety.status != PTOReadEnvelopeStatus::Proven) {
            if (loadSafety == VMILoadSafetyPolicy::Warn) {
                op->emitWarning("VMI generated physical read is not proven safe: ")
                    << readSafety.reason << " (load-safety=warn)";
            } else {
                op->emitRemark("VMI generated physical read accepted by load safety policy: ") << readSafety.reason;
            }
        }
        auto results = materializeVMIPATFragment(op, *pattern, sourceParts, sourceMemrefs, resultTypes, rewriter);
        if (failed(results)) {
            return failure();
        }
        rewriter.replaceOp(op, *results, resultMapping);
        return success();
    }

private:
    struct EligibleCandidate {
        const VMIPATPattern* pattern;
        PTOReadEnvelopeProof readSafety;
    };

    LogicalResult collectEligible(
        Operation* op, IntegerAttr selected, SmallVectorImpl<EligibleCandidate>& matches,
        std::string& ineligibleReason) const
    {
        SmallVector<const VMIPATPattern*> candidates;
        if (selected) {
            if (auto* chosen = findVMIPATPattern(static_cast<uint32_t>(selected.getInt()))) {
                candidates.push_back(chosen);
            }
        } else {
            candidates = getVMIPATCandidates(op, op->getName().getStringRef());
        }
        for (const VMIPATPattern* candidate : candidates) {
            if (!matchesVMIPATPattern(op, *candidate, [this](Value value) { return facts.contains(value); })) {
                continue;
            }
            PTOReadEnvelopeProof readSafety = getVMIPATReadSafety(op, candidate->operandConditions, loadSafety);
            bool eligible = isVMIPATReadEligible(readSafety.status, loadSafety);
            if (selected && selected.getInt() == candidate->id && !eligible) {
                // A recorded selection is authoritative.  Never replace it
                // with a different graph just because this one is unsafe.
                return op->emitError("VMI generated physical read is not proven safe: ")
                       << readSafety.reason
                       << " (selected VMIPAT implementation is ineligible under "
                          "load-safety policy)";
            }
            if (!eligible) {
                if (ineligibleReason.empty()) {
                    ineligibleReason = readSafety.reason;
                }
                continue;
            }
            matches.push_back({candidate, std::move(readSafety)});
        }
        return success();
    }

    LogicalResult selectPattern(Operation* op, const VMIPATPattern*& pattern, PTOReadEnvelopeProof& readSafety) const
    {
        auto selected = op->getAttrOfType<IntegerAttr>(kVMIPATSelectionAttr);
        if (op->hasAttr(kVMIPATSelectionAttr) && (!selected || !selected.getType().isSignlessInteger(32))) {
            return op->emitError("invalid VMIPAT selected implementation attribute");
        }
        SmallVector<EligibleCandidate, 4> matches;
        std::string ineligibleReason;
        if (failed(collectEligible(op, selected, matches, ineligibleReason))) {
            return failure();
        }
        if (matches.size() > 1) {
            return op->emitError("ambiguous VMIPAT lowering for ")
                   << "matching structured signature: "
                   << matches.front().pattern->id << " and " << matches[1].pattern->id;
        }
        if (!matches.empty() && (!selected || selected.getInt() == matches.front().pattern->id)) {
            pattern = matches.front().pattern;
            readSafety = std::move(matches.front().readSafety);
        }
        if (!pattern) {
            if (selected) {
                return op->emitError("selected VMIPAT implementation no longer matches the concrete signature");
            }
            if (!ineligibleReason.empty()) {
                return op->emitError("VMI generated physical read is not proven safe: ") << ineligibleReason;
            }
            return failure();
        }
        return success();
    }

    static LogicalResult applyStaticOffset(
        Operation* op, unsigned index, PtrType pointer, Value& address, OneToNPatternRewriter& rewriter)
    {
        auto memref = dyn_cast<MemRefType>(op->getOperand(index).getType());
        SmallVector<int64_t> strides;
        int64_t offset = 0;
        if (!memref || failed(getPTOMemRefStridesAndOffset(memref, strides, offset)) || ShapedType::isDynamic(offset)) {
            return rewriter.notifyMatchFailure(op, "missing static memref offset");
        }
        if (offset != 0) {
            Value displacement = rewriter.create<arith::ConstantIndexOp>(op->getLoc(), offset);
            address = rewriter.create<AddPtrOp>(op->getLoc(), pointer, address, displacement);
        }
        return success();
    }

    static LogicalResult bindPorts(
        Operation* op, OneToNPatternRewriter& rewriter, const OneToNTypeMapping& operandMapping,
        ValueRange convertedOperands, const VMIPATPattern* pattern, SmallVectorImpl<Value>& sourceParts,
        SmallVectorImpl<Value>& sourceMemrefs)
    {
        auto sourceSpecifications = pattern->sourceTypes;
        bool wrongSourceCount = sourceSpecifications.size() != op->getNumOperands();
        if (wrongSourceCount) {
            return failure();
        }
        for (unsigned index = 0; index < op->getNumOperands(); ++index) {
            ValueRange group = operandMapping.getConvertedValues(convertedOperands, index);
            uint32_t specification = sourceSpecifications[index];
            bool contiguous = isVMIPATContiguousMemRefPort(specification);
            if (isVMIPATMemRefPort(specification)) {
                auto pointer = dyn_cast_or_null<PtrType>(
                    getVMIPATPortType(specification, op->getContext()));
                bool invalidPointerPort = !pointer || group.size() != 1;
                if (invalidPointerPort) {
                    return failure();
                }
                Value address = materializeBufferPointer(
                    group.front(), pointer.getElementType(), pointer.getMemorySpace(), rewriter, op->getLoc());
                if (!address) {
                    return rewriter.notifyMatchFailure(op, "cannot materialize memref pointer port");
                }
                if (contiguous && failed(applyStaticOffset(op, index, pointer, address, rewriter))) {
                    return failure();
                }
                sourceParts.push_back(address);
                sourceMemrefs.push_back(
                    !contiguous && isa<MemRefType>(group.front().getType()) ? group.front() : Value{});
            } else {
                llvm::append_range(sourceParts, group);
                sourceMemrefs.append(group.size(), Value{});
            }
        }
        return success();
    }

    VMILoadSafetyPolicy loadSafety;
    const VMIPATConversionFacts& facts;
};

static void populateVMIPATPatterns(
    VMIToVPTOTypeConverter& converter, RewritePatternSet& patterns, VMILoadSafetyPolicy loadSafety,
    const VMIPATConversionFacts& facts)
{
    for (StringRef rootName : getVMIPATRootNames()) {
        patterns.add<OneToNVMIPATPattern>(converter, patterns.getContext(), rootName, loadSafety, facts);
    }
}
