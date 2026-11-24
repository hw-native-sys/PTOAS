// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

#pragma once
//===- VMIToVPTOPatternInternals7.inc - VMIToVPTO internals -*- C++ -*-===//
//===----------------------------------------------------------------------===//

Block *convertBranchDestBlock(Block *block, OneToNPatternRewriter &rewriter,
                              OneToNTypeConverter &typeConverter,
                              llvm::DenseMap<Block *, Block *> &converted) {
  auto [it, inserted] = converted.try_emplace(block, nullptr);
  if (!inserted) {
    return it->second;
  }

  OneToNTypeMapping argMapping(block->getArgumentTypes());
  if (failed(typeConverter.computeTypeMapping(block->getArgumentTypes(),
                                              argMapping)) ||
      !argMapping.hasNonIdentityConversion()) {
    it->second = block;
    return block;
  }

  Block *newBlock = rewriter.applySignatureConversion(block, argMapping);
  it->second = newBlock;
  return newBlock;
}

struct OneToNCFBranchOpPattern : OneToNOpConversionPattern<cf::BranchOp> {
  using OneToNOpConversionPattern<cf::BranchOp>::OneToNOpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::BranchOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    auto *converter = getTypeConverter<OneToNTypeConverter>();
    llvm::DenseMap<Block *, Block *> convertedBlocks;
    Block *dest = convertBranchDestBlock(op.getDest(), rewriter, *converter,
                                         convertedBlocks);
    if (!adaptor.getOperandMapping().hasNonIdentityConversion() &&
        dest == op.getDest()) {
      return failure();
    }

    rewriter.replaceOpWithNewOp<cf::BranchOp>(op, dest,
                                              adaptor.getFlatOperands());
    return success();
  }
};

struct OneToNCFCondBranchOpPattern
    : OneToNOpConversionPattern<cf::CondBranchOp> {
  using OneToNOpConversionPattern<cf::CondBranchOp>::OneToNOpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::CondBranchOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    auto *converter = getTypeConverter<OneToNTypeConverter>();
    llvm::DenseMap<Block *, Block *> convertedBlocks;
    Block *trueDest = convertBranchDestBlock(op.getTrueDest(), rewriter,
                                             *converter, convertedBlocks);
    Block *falseDest = convertBranchDestBlock(op.getFalseDest(), rewriter,
                                              *converter, convertedBlocks);

    if (!adaptor.getOperandMapping().hasNonIdentityConversion() &&
        trueDest == op.getTrueDest() && falseDest == op.getFalseDest()) {
      return failure();
    }

    ValueRange condition = adaptor.getCondition();
    bool conditionArityMismatch = condition.size() != 1;
    if (conditionArityMismatch) {
      return rewriter.notifyMatchFailure(
          op, "condition converted to multiple values");
    }

    SmallVector<Value> trueOperands;
    SmallVector<Value> falseOperands;
    ValueRange flatOperands = adaptor.getFlatOperands();
    const OneToNTypeMapping &operandMapping = adaptor.getOperandMapping();
    unsigned operandIndex = 1;
    for (unsigned i = 0, e = op.getNumTrueOperands(); i < e; ++i) {
      llvm::append_range(trueOperands, operandMapping.getConvertedValues(
                                           flatOperands, operandIndex++));
    }
    for (unsigned i = 0, e = op.getNumFalseOperands(); i < e; ++i) {
      llvm::append_range(falseOperands, operandMapping.getConvertedValues(
                                            flatOperands, operandIndex++));
    }

    rewriter.replaceOpWithNewOp<cf::CondBranchOp>(op, condition.front(),
                                                  trueDest, trueOperands,
                                                  falseDest, falseOperands);
    return success();
  }
};

struct OneToNCFSwitchOpPattern : OneToNOpConversionPattern<cf::SwitchOp> {
  using OneToNOpConversionPattern<cf::SwitchOp>::OneToNOpConversionPattern;

private:
  static void collectSwitchOperandSegments(
      ArrayRef<int32_t> segmentSizes, ValueRange flatOperands,
      const OneToNTypeMapping &operandMapping, unsigned &operandIndex,
      SmallVectorImpl<SmallVector<Value>> &storage,
      SmallVectorImpl<ValueRange> &segments) {
    storage.reserve(segmentSizes.size());
    segments.reserve(segmentSizes.size());
    for (int32_t segmentSize : segmentSizes) {
      SmallVector<Value> operands;
      for (int32_t index = 0; index < segmentSize; ++index) {
        llvm::append_range(operands, operandMapping.getConvertedValues(
                                         flatOperands, operandIndex++));
      }
      storage.push_back(std::move(operands));
    }
    for (SmallVector<Value> &operands : storage) {
      segments.push_back(operands);
    }
  }

  static Block *
  convertSwitchDestination(Block *destination, OneToNPatternRewriter &rewriter,
                           OneToNTypeConverter &converter,
                           llvm::DenseMap<Block *, Block *> &blocks) {
    return convertBranchDestBlock(destination, rewriter, converter, blocks);
  }

  static bool switchDestinationsChanged(cf::SwitchOp op,
                                        const Block *defaultDest,
                                        ArrayRef<Block *> caseDests) {
    if (defaultDest != op.getDefaultDestination()) {
      return true;
    }
    for (auto [oldDest, newDest] :
         llvm::zip(op.getCaseDestinations(), caseDests)) {
      if (oldDest != newDest) {
        return true;
      }
    }
    return false;
  }

public:
  LogicalResult
  matchAndRewrite(cf::SwitchOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    auto *converter = getTypeConverter<OneToNTypeConverter>();
    llvm::DenseMap<Block *, Block *> convertedBlocks;
    Block *defaultDest = convertSwitchDestination(
        op.getDefaultDestination(), rewriter, *converter, convertedBlocks);

    SmallVector<Block *> caseDests;
    caseDests.reserve(op.getCaseDestinations().size());
    for (Block *dest : op.getCaseDestinations()) {
      caseDests.push_back(convertSwitchDestination(dest, rewriter, *converter,
                                                   convertedBlocks));
    }

    bool changed = switchDestinationsChanged(op, defaultDest, caseDests) ||
                   adaptor.getOperandMapping().hasNonIdentityConversion();
    if (!changed) {
      return failure();
    }

    ValueRange flag = adaptor.getFlag();
    bool flagArityMismatch = flag.size() != 1;
    if (flagArityMismatch) {
      return rewriter.notifyMatchFailure(op,
                                         "flag converted to multiple values");
    }

    SmallVector<Value> defaultOperands;
    SmallVector<SmallVector<Value>> caseOperandStorage;
    SmallVector<ValueRange> caseOperands;
    ValueRange flatOperands = adaptor.getFlatOperands();
    const OneToNTypeMapping &operandMapping = adaptor.getOperandMapping();
    unsigned operandIndex = 1;
    for (unsigned i = 0, e = op.getDefaultOperands().size(); i < e; ++i) {
      llvm::append_range(defaultOperands, operandMapping.getConvertedValues(
                                              flatOperands, operandIndex++));
    }

    collectSwitchOperandSegments(op.getCaseOperandSegments(), flatOperands,
                                 operandMapping, operandIndex,
                                 caseOperandStorage, caseOperands);

    rewriter.replaceOpWithNewOp<cf::SwitchOp>(
        op, flag.front(), defaultDest, defaultOperands, op.getCaseValuesAttr(),
        caseDests, caseOperands);
    return success();
  }
};

struct OneToNSCFExecuteRegionOpPattern
    : OneToNOpConversionPattern<scf::ExecuteRegionOp> {
  using OneToNOpConversionPattern<
      scf::ExecuteRegionOp>::OneToNOpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ExecuteRegionOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes;
    const OneToNTypeMapping &resultMapping = adaptor.getResultMapping();
    for (unsigned i = 0, e = op->getNumResults(); i < e; ++i) {
      llvm::append_range(resultTypes, resultMapping.getConvertedTypes(i));
    }
    if (resultTypes == op->getResultTypes()) {
      return failure();
    }

    auto newOp =
        rewriter.create<scf::ExecuteRegionOp>(op.getLoc(), resultTypes);
    newOp->setAttrs(op->getAttrs());
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().end());
    rewriter.replaceOp(op, newOp->getResults(), resultMapping);
    return success();
  }
};

struct OneToNSCFIndexSwitchOpPattern
    : OneToNOpConversionPattern<scf::IndexSwitchOp> {
  using OneToNOpConversionPattern<
      scf::IndexSwitchOp>::OneToNOpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::IndexSwitchOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    ValueRange arg = adaptor.getArg();
    bool selectorArityMismatch = arg.size() != 1;
    if (selectorArityMismatch) {
      return rewriter.notifyMatchFailure(
          op, "index_switch selector converted to multiple values");
    }

    SmallVector<Type> resultTypes;
    const OneToNTypeMapping &resultMapping = adaptor.getResultMapping();
    for (unsigned i = 0, e = op->getNumResults(); i < e; ++i) {
      llvm::append_range(resultTypes, resultMapping.getConvertedTypes(i));
    }
    if (resultTypes == op->getResultTypes()) {
      return failure();
    }

    auto newOp = rewriter.create<scf::IndexSwitchOp>(
        op.getLoc(), resultTypes, arg.front(), op.getCases(), op.getNumCases());
    newOp->setAttrs(op->getAttrs());
    rewriter.inlineRegionBefore(op.getDefaultRegion(), newOp.getDefaultRegion(),
                                newOp.getDefaultRegion().end());
    for (auto [srcRegion, dstRegion] :
         llvm::zip(op.getCaseRegions(), newOp.getCaseRegions())) {
      rewriter.inlineRegionBefore(srcRegion, dstRegion, dstRegion.end());
    }
    rewriter.replaceOp(op, newOp->getResults(), resultMapping);
    return success();
  }
};

// OneToN structural materialization bridge; no semantic rule or cost lookup.
struct OneToNVMIUnpackOpPattern : OneToNOpConversionPattern<VMIUnpackOp> {
  using OneToNOpConversionPattern<VMIUnpackOp>::OneToNOpConversionPattern;

  LogicalResult
  matchAndRewrite(VMIUnpackOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    return lowerUnpackParts(op, adaptor, rewriter, *getTypeConverter());
  }
};

// OneToN structural materialization bridge; no semantic rule or cost lookup.
struct OneToNVMIPackOpPattern : OneToNOpConversionPattern<VMIPackOp> {
  using OneToNOpConversionPattern<VMIPackOp>::OneToNOpConversionPattern;

  LogicalResult
  matchAndRewrite(VMIPackOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    return lowerPackParts(op, adaptor, rewriter, *getTypeConverter());
  }
};

static void populateVMIStructuralPatterns(VMIToVPTOTypeConverter &typeConverter,
                                          RewritePatternSet &patterns) {
  populateFuncTypeConversionPatterns(typeConverter, patterns);
  scf::populateSCFStructuralOneToNTypeConversions(typeConverter, patterns);
  patterns.add<OneToNCFBranchOpPattern, OneToNCFCondBranchOpPattern,
               OneToNCFSwitchOpPattern>(typeConverter, patterns.getContext());
  patterns.add<OneToNSCFExecuteRegionOpPattern, OneToNSCFIndexSwitchOpPattern>(
      typeConverter, patterns.getContext());
  patterns.add<OneToNVMIUnpackOpPattern, OneToNVMIPackOpPattern>(
      typeConverter, patterns.getContext());
}

static WalkResult verifyNoResidualCreateMask(Operation *op) {
  if (auto createMask = dyn_cast<VMICreateMaskOp>(op)) {
    if (!createMask.getActiveLanes().getDefiningOp<arith::ConstantOp>()) {
      createMask.emitError()
          << kVMIDiagUnsupportedPrefix
          << "dynamic pto.vmi.create_mask active_lanes could not be lowered "
             "by the current runtime predicate generation plan";
      return WalkResult::interrupt();
    }
  }
  return WalkResult::advance();
}

LogicalResult verifyNoResidualVMIIR(ModuleOp module) {
  WalkResult result = module.walk([](Operation *op) {
    if (WalkResult result = verifyNoResidualCreateMask(op);
        result.wasInterrupted()) {
      return result;
    }
    bool hasResidualVMI = isVMIOp(op) || hasVMIType(op);
    if (hasResidualVMI) {
      op->emitError() << kVMIDiagResidualOpPrefix
                      << "failed to convert all VMI ops/types to VPTO";
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}
