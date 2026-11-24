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
    Operation* op, const VMIPATPattern& pattern, ValueRange sourceParts,
    ArrayRef<Value> sourceMemrefs, TypeRange resultTypes, PatternRewriter& rewriter)
{
    // Verify ancestor-dependent constraints in the destination region, not
    // the detached fragment function (which has no enclosing vecscope).
    llvm::Expected<std::string> fragmentText = getVMIPATFragmentText(pattern);
    if (!fragmentText) {
        std::string reason = llvm::toString(fragmentText.takeError());
        return rewriter.notifyMatchFailure(op, reason);
    }
    OwningOpRef<ModuleOp> fragment =
        parseSourceString<ModuleOp>(*fragmentText, ParserConfig(op->getContext(), /*verifyAfterParse=*/false));
    if (!fragment) {
        return rewriter.notifyMatchFailure(op, "invalid PTODSL fragment");
    }
    auto functions = fragment->getOps<func::FuncOp>();
    auto functionIt = functions.begin();
    if (functionIt == functions.end()) {
        return rewriter.notifyMatchFailure(op, "PTODSL fragment has no function");
    }
    func::FuncOp function = *functionIt++;
    bool invalidFragmentShape = functionIt != functions.end() || !function.getBody().hasOneBlock();
    if (invalidFragmentShape) {
        return rewriter.notifyMatchFailure(op, "PTODSL fragment must have one block");
    }
    if (failed(bindVMIPATAttributes(op, function.getBody().front()))) {
        return rewriter.notifyMatchFailure(op, "invalid VMIPAT root attribute binding");
    }
    auto ret = dyn_cast_or_null<func::ReturnOp>(function.getBody().front().getTerminator());
    bool mismatchedPorts =
        !ret || function.getNumArguments() != sourceParts.size() ||
        sourceMemrefs.size() != sourceParts.size() ||
        !llvm::equal(
            function.getArgumentTypes(), llvm::map_range(sourceParts, [](Value value) { return value.getType(); })) ||
        !llvm::equal(function.getResultTypes(), resultTypes) || !llvm::equal(ret.getOperandTypes(), resultTypes);
    if (mismatchedPorts) {
        return rewriter.notifyMatchFailure(op, "PTODSL physical ports disagree with requested types");
    }
    // Validate generated operand indices before cloning anything into the IR.
    for (Operation& node : function.getBody().front().without_terminator()) {
        auto ports = node.getAttrOfType<DenseI64ArrayAttr>("pto.vmipat.memref_operands");
        if (!ports) {
            continue;
        }
        bool bufferResults = llvm::any_of(node.getResultTypes(), [](Type type) {
            return isa<PtrType, BaseMemRefType>(type);
        });
        for (int64_t index : ports.asArrayRef()) {
            if (index < 0 || static_cast<uint64_t>(index) >= node.getNumOperands() || bufferResults) {
                return rewriter.notifyMatchFailure(op, "invalid VMIPAT memref operand binding");
            }
        }
    }
    IRMapping mapping;
    for (auto [argument, source] : llvm::zip_equal(function.getArguments(), sourceParts)) {
        mapping.map(argument, source);
    }
    rewriter.setInsertionPoint(op);
    SmallVector<Operation*> insertedNodes;
    for (Operation& fragmentOp : function.getBody().front().without_terminator()) {
        Operation* inserted = rewriter.clone(fragmentOp, mapping);
        // ODS-derived metadata permits direct identity-memref operands. Other
        // uses of the same port keep the pointer (e.g. stateful stream setup).
        if (auto ports = fragmentOp.getAttrOfType<DenseI64ArrayAttr>("pto.vmipat.memref_operands")) {
            for (int64_t index : ports.asArrayRef()) {
                auto argument = dyn_cast<BlockArgument>(fragmentOp.getOperand(index));
                if (argument && argument.getOwner() == &function.getBody().front()) {
                    Value memref = sourceMemrefs[argument.getArgNumber()];
                    if (memref) {
                        inserted->setOperand(index, memref);
                    }
                }
            }
        }
        inserted->removeAttr("pto.vmipat.memref_operands");
        inserted->removeAttr("pto.vmipat.cost_role");
        insertedNodes.push_back(inserted);
        if (failed(mlir::verify(inserted))) {
            // A plain PatternRewriter has no conversion transaction. No node
            // escapes before success, so erase the partial fragment in reverse.
            for (Operation* node : llvm::reverse(insertedNodes)) {
                rewriter.eraseOp(node);
            }
            return rewriter.notifyMatchFailure(op, "VMIPAT operation is invalid in its destination context");
        }
    }
    SmallVector<Value> results;
    for (Value value : ret.getOperands()) {
        results.push_back(mapping.lookup(value));
    }
    return results;
}

struct OneToNVMIPATPattern : OneToNConversionPattern {
    OneToNVMIPATPattern(
        VMIToVPTOTypeConverter& converter, MLIRContext* context, StringRef rootName,
        VMILoadSafetyPolicy loadSafety,
        const VMIPATConversionFacts &facts)
        : OneToNConversionPattern(converter, rootName, PatternBenefit(200), context),
          loadSafety(loadSafety), facts(facts)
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
        auto selected = op->getAttrOfType<StringAttr>(kVMIPATSelectionAttr);
        if (op->hasAttr(kVMIPATSelectionAttr) && !selected) {
            return op->emitError("invalid VMIPAT selected implementation attribute");
        }
        struct EligibleCandidate {
            const VMIPATPattern* pattern;
            PTOReadEnvelopeProof readSafety;
        };
        SmallVector<EligibleCandidate, 4> matches;
        std::string ineligibleReason;
        for (const VMIPATPattern* candidate : getVMIPATPatternsForRoot(op->getName().getStringRef())) {
            if (!matchesVMIPATPattern(op, *candidate,
                                      [this](Value value) { return facts.contains(value); })) {
                continue;
            }
            PTOReadEnvelopeProof readSafety =
                getVMIPATReadSafety(op, candidate->operandConditions, loadSafety);
            bool eligible = isVMIPATReadEligible(readSafety.status, loadSafety);
            if (selected && selected.getValue() == candidate->id && !eligible) {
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
        const VMIPATPattern* pattern = nullptr;
        PTOReadEnvelopeProof readSafety{PTOReadEnvelopeStatus::Proven, {}};
        if (matches.size() > 1) {
            return op->emitError("ambiguous VMIPAT lowering for ")
                   << matches.front().pattern->sourceTypes << " -> " << matches.front().pattern->resultTypes
                   << ": " << matches.front().pattern->id << " and " << matches[1].pattern->id;
        }
        if (!matches.empty() && (!selected || selected.getValue() == matches.front().pattern->id)) {
            pattern = matches.front().pattern;
            readSafety = std::move(matches.front().readSafety);
        }
        if (!pattern) {
            if (selected) {
                return op->emitError("selected VMIPAT implementation no longer matches the concrete signature");
            }
            if (!ineligibleReason.empty()) {
                return op->emitError("VMI generated physical read is not proven safe: ")
                       << ineligibleReason;
            }
            return failure();
        }
        SmallVector<StringRef> sourceSpecifications;
        StringRef(pattern->sourceTypes).split(sourceSpecifications, ';', -1, false);
        bool wrongSourceCount = sourceSpecifications.size() != op->getNumOperands();
        if (wrongSourceCount) {
            return failure();
        }
        SmallVector<Value> sourceParts;
        SmallVector<Value> sourceMemrefs;
        for (unsigned index = 0; index < op->getNumOperands(); ++index) {
            ValueRange group = operandMapping.getConvertedValues(convertedOperands, index);
            StringRef specification = sourceSpecifications[index];
            bool contiguous = specification.consume_front("contiguous_memref:");
            if (contiguous || specification.consume_front("identity_memref:")) {
                auto pointer = dyn_cast_or_null<PtrType>(parseType(specification, op->getContext()));
                bool invalidPointerPort = !pointer || group.size() != 1;
                if (invalidPointerPort) {
                    return failure();
                }
                Value address = materializeBufferPointer(
                    group.front(), pointer.getElementType(), pointer.getMemorySpace(), rewriter, op->getLoc());
                if (!address) {
                    return rewriter.notifyMatchFailure(op, "cannot materialize memref pointer port");
                }
                if (contiguous) {
                    auto memref = dyn_cast<MemRefType>(op->getOperand(index).getType());
                    SmallVector<int64_t> strides;
                    int64_t offset = 0;
                    if (!memref || failed(getPTOMemRefStridesAndOffset(memref, strides, offset)) ||
                        ShapedType::isDynamic(offset)) {
                        return rewriter.notifyMatchFailure(op, "missing static memref offset");
                    }
                    if (offset != 0) {
                        Value displacement = rewriter.create<arith::ConstantIndexOp>(op->getLoc(), offset);
                        address = rewriter.create<AddPtrOp>(op->getLoc(), pointer, address, displacement);
                    }
                }
                sourceParts.push_back(address);
                sourceMemrefs.push_back(!contiguous && isa<MemRefType>(group.front().getType())
                                           ? group.front() : Value{});
            } else {
                llvm::append_range(sourceParts, group);
                sourceMemrefs.append(group.size(), Value{});
            }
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
  VMILoadSafetyPolicy loadSafety;
  const VMIPATConversionFacts &facts;
};

static void populateVMIPATPatterns(VMIToVPTOTypeConverter &converter,
                                   RewritePatternSet &patterns,
                                   VMILoadSafetyPolicy loadSafety,
                                   const VMIPATConversionFacts &facts) {
  for (StringRef rootName : getVMIPATRootNames()) {
    patterns.add<OneToNVMIPATPattern>(
        converter, patterns.getContext(), rootName, loadSafety, facts);
  }
}
