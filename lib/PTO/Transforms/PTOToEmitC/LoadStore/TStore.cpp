// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
//===- TStore.cpp - LoadStore TStore op lowering --------------------------------===//
//===----------------------------------------------------------------------===//
// Preserve the existing overload arguments, prepending an optional A5 hint.
// Hinted FP stores use TSTORE: TSTORE_FP has no hint-first ISA overload.

#include "LoadStoreInternal.h"
#include "PTO/IR/PTOLayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "pto-emitc"

namespace mlir {
namespace pto {

constexpr unsigned kTStoreMaxTemplateArgumentCount = mlir::pto::kValue5;
constexpr unsigned kTStoreMaxOperandCount = mlir::pto::kValue3;

static std::optional<int64_t> getStaticNZColumnBlockStride(Value dst, Value convertedDst)
{
    Value root = dst;
    while (auto partition = root.getDefiningOp<pto::PartitionViewOp>()) {
        root = partition.getSource();
    }
    if (auto view = root.getDefiningOp<pto::MakeTensorViewOp>(); view && view.getStrides().size() == kPTOLayoutRank) {
        if (auto stride = getStaticIndexLikeValue(view.getStrides()[1])) {
            return stride;
        }
    }
    SmallVector<int64_t, kPTOLayoutRank> strides;
    const bool hasStrides = succeeded(getStaticTensorViewStrides(dst, convertedDst, kPTOLayoutRank, strides));
    const bool hasExpectedRank = strides.size() == kPTOLayoutRank;
    if (hasStrides && hasExpectedRank && strides[1] >= 0) {
        return strides[1];
    }
    return std::nullopt;
}

static LogicalResult verifyAccNZColumnBlockStride(
    TStoreOp op, TileBufType srcType, PartitionTensorViewType dstType, Value convertedDst)
{
    const auto space = dyn_cast_or_null<AddressSpaceAttr>(srcType.getMemorySpace());
    const bool isAcc = space && space.getAddressSpace() == AddressSpace::ACC;
    const bool isAccNZ = isAcc && resolveLayoutForGlobalTensor(op, op.getDst()) == Layout::NZ;
    if (!isAccNZ) {
        return success();
    }
    const auto shape = dstType.getShape();
    const bool hasExpectedRank = shape.size() == kPTOLayoutRank;
    if (!hasExpectedRank) {
        return success();
    }
    const bool singleColumnBlock = shape[0] == 1 && shape[1] == 1;
    const bool hasDynamicPitch = llvm::any_of(shape.drop_front(2), ShapedType::isDynamic);
    if (singleColumnBlock || hasDynamicPitch) {
        return success();
    }
    const auto stride = getStaticNZColumnBlockStride(op.getDst(), convertedDst);
    if (!stride) {
        return success();
    }
    int64_t rowStride = 0;
    int64_t compactStride = 0;
    const bool overflow =
        llvm::MulOverflow(shape[3], shape[4], rowStride) || llvm::MulOverflow(shape[2], rowStride, compactStride);
    if (overflow) {
        return op.emitOpError("EmitC Acc-to-GM NZ tstore compact column-block stride exceeds int64 range");
    }
    if (*stride != compactStride) {
        return op.emitOpError() << "EmitC Acc-to-GM NZ tstore requires compact column-block stride[1] == "
                                << compactStride << " (got " << *stride
                                << ") because PTO-ISA derives NZ dstStride from the partition shape";
    }
    return success();
}

static StringRef storeL2HintToken(StoreL2Hint hint) {
  switch (hint) {
  case StoreL2Hint::NormalFirstVictim:
    return "pto::TStoreL2Hint::NormalFirstVictim";
  case StoreL2Hint::NormalLastVictim:
    return "pto::TStoreL2Hint::NormalLastVictim";
  case StoreL2Hint::NormalPersistent:
    return "pto::TStoreL2Hint::NormalPersistent";
  case StoreL2Hint::NotAllocClean:
    return "pto::TStoreL2Hint::NotAllocClean";
  }
  return {};
}

static FailureOr<ArrayAttr> prependStoreL2Hint(
    TStoreOp op, ArrayAttr templateArgs, ConversionPatternRewriter &rewriter) {
  auto hint = op.getL2HintAttr();
  if (!hint) {
    return templateArgs;
  }
  StringRef token = storeL2HintToken(hint.getValue());
  if (token.empty()) {
    return op.emitOpError("unsupported store L2 hint");
  }
  SmallVector<Attribute> hintedArgs{
      emitc::OpaqueAttr::get(rewriter.getContext(), token)};
  if (templateArgs) {
    llvm::append_range(hintedArgs, templateArgs);
  }
  return rewriter.getArrayAttr(hintedArgs);
}

struct PTOTStoreToTSTORE : public OpConversionPattern<pto::TStoreOp> {
  using OpConversionPattern<pto::TStoreOp>::OpConversionPattern;

  static std::string stPhaseTok(pto::STPhase phase) {
    switch (phase) {
      case pto::STPhase::Unspecified: return "STPhase::Unspecified";
      case pto::STPhase::Partial: return "STPhase::Partial";
      case pto::STPhase::Final: return "STPhase::Final";
    }
    return "STPhase::Unspecified";
  }

  static std::string atomicTypeTok(pto::AtomicType atomicType) {
    switch (atomicType) {
      case pto::AtomicType::AtomicNone: return "AtomicType::AtomicNone";
      case pto::AtomicType::AtomicAdd: return "AtomicType::AtomicAdd";
    }
    return "AtomicType::AtomicNone";
  }

  static std::string reluPreModeTok(pto::ReluPreMode reluPreMode) {
    switch (reluPreMode) {
      case pto::ReluPreMode::NoRelu: return "ReluPreMode::NoRelu";
      case pto::ReluPreMode::NormalRelu: return "ReluPreMode::NormalRelu";
      case pto::ReluPreMode::ScalarRelu: return "ReluPreMode::ScalarRelu";
      case pto::ReluPreMode::VectorRelu: return "ReluPreMode::VectorRelu";
      case pto::ReluPreMode::Pwl: return "ReluPreMode::Pwl";
    }
    return "ReluPreMode::NoRelu";
  }

  LogicalResult matchAndRewrite(pto::TStoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!op.getDst())
      return rewriter.notifyMatchFailure(op, "expected outs(dst) on pto.tstore");

    Value src = adaptor.getSrc();
    Value dst = peelGlobalTensorConversionBridge(adaptor.getDst());
    Value fp;
    if (op.getFp())
      fp = adaptor.getFp();
    Value preQuantScalar;
    if (op.getPreQuantScalar()) {
      preQuantScalar = adaptor.getPreQuantScalar();
    }

    if (auto dstType =
            dyn_cast<pto::PartitionTensorViewType>(op.getDst().getType())) {
      if (auto srcType = dyn_cast<pto::TileBufType>(op.getSrc().getType())) {
        if (failed(verifyAccNZColumnBlockStride(op, srcType, dstType, dst))) {
          return failure();
        }
        auto transferDst = buildPackedFp4TransferGlobalTensor(
            rewriter, op, dst, op.getDst(), dstType, srcType);
        if (failed(transferDst)) {
          return failure();
        }
        dst = *transferDst;
      }
    }

    return emitTStore(op, rewriter, src, dst, dst, fp, preQuantScalar);
  }

  // Resolve the TSTORE overload family from the op attributes and emit the
  // call. See the overload table in the original body for the mapping.
  // Resolve the non-FP TSTORE overload's template arguments from the op
  // attributes (phase / atomic / relu / preQuant).
  FailureOr<ArrayAttr> resolveTStoreTemplateArgs(pto::TStoreOp op,
                                      ConversionPatternRewriter &rewriter,
                                      Value src, Value dstArg,
                                      Value preQuantScalar) const {
    auto *ctx = rewriter.getContext();
    const auto phase = op.getStPhase();
    const auto atomicType = op.getAtomicType();
    const auto reluPreMode = op.getReluPreMode();
    const bool hasPreQuantScalar = static_cast<bool>(preQuantScalar);
    const bool phaseNonDefault = phase != pto::STPhase::Unspecified;
    const bool atomicNonDefault = atomicType != pto::AtomicType::AtomicNone;
    const bool reluNonDefault = reluPreMode != pto::ReluPreMode::NoRelu;

    auto getOpaqueTok = [](Value v) -> FailureOr<std::string> {
      if (auto ot = mlir::dyn_cast<emitc::OpaqueType>(v.getType()))
        return ot.getValue().str();
      return FailureOr<std::string>();
    };

    ArrayAttr targs;
// Map op attributes/operands to the exact TSTORE overload family:
//  1) TSTORE(dst, src)
//  2) TSTORE<Phase>(dst, src)
//  3) TSTORE<TileData, GlobalData, AtomicType>(dst, src)
//  4) TSTORE<Phase, TileData, GlobalData, AtomicType>(dst, src)
//  5) TSTORE<TileData, GlobalData, AtomicType, ReluPreMode>(dst, src)
//  6) TSTORE<Phase, TileData, GlobalData, AtomicType, ReluPreMode>(dst, src)
//  7) TSTORE<TileData, GlobalData, AtomicType, ReluPreMode>(dst, src, preQuant)
//  8) TSTORE<Phase, TileData, GlobalData, AtomicType, ReluPreMode>(dst, src, preQuant)
if (!hasPreQuantScalar && !reluNonDefault && !atomicNonDefault) {
  if (phaseNonDefault) {
targs = rewriter.getArrayAttr({
    emitc::OpaqueAttr::get(ctx, stPhaseTok(phase)),
});
  } else {
targs = ArrayAttr{};
  }
} else {
  auto srcTokOr = getOpaqueTok(src);
  auto dstTokOr = getOpaqueTok(dstArg);
  if (failed(srcTokOr) || failed(dstTokOr))
    return failure();

  // Token list: [Phase], TileData, GlobalData, AtomicType[, ReluPreMode].
  SmallVector<Attribute, kTStoreMaxTemplateArgumentCount> targsList;
  if (phaseNonDefault)
    targsList.push_back(
        emitc::OpaqueAttr::get(ctx, stPhaseTok(phase)));
  targsList.push_back(emitc::OpaqueAttr::get(ctx, *srcTokOr));
  targsList.push_back(emitc::OpaqueAttr::get(ctx, *dstTokOr));
  targsList.push_back(
      emitc::OpaqueAttr::get(ctx, atomicTypeTok(atomicType)));
  // Atomic-only overloads (#3/#4) omit ReluPreMode; the relu/preQuant
  // families (#5-#8) keep it.
  if (hasPreQuantScalar || reluNonDefault)
    targsList.push_back(
        emitc::OpaqueAttr::get(ctx, reluPreModeTok(reluPreMode)));
  return rewriter.getArrayAttr(targsList);
}

    return targs;
  }

  LogicalResult emitTStore(pto::TStoreOp op,
                           ConversionPatternRewriter &rewriter, Value src,
                           Value dstArg, Value dst, Value fp,
                           Value preQuantScalar) const {
    const bool hasFp = static_cast<bool>(fp);
    const bool hasPreQuantScalar = static_cast<bool>(preQuantScalar);

    if (hasFp)
      return emitTStoreFp(op, rewriter, src, dstArg, dst, fp);

    auto targsOr = resolveTStoreTemplateArgs(op, rewriter, src, dstArg,
                                             preQuantScalar);
    if (failed(targsOr))
      return failure();
    auto hintedArgs = prependStoreL2Hint(op, *targsOr, rewriter);
    if (failed(hintedArgs)) {
      return failure();
    }
    ArrayAttr targs = *hintedArgs;

    SmallVector<Value, kTStoreMaxOperandCount> operands{dstArg, src};
    if (hasPreQuantScalar)
      operands.push_back(
          castScalarToCppType(rewriter, op.getLoc(), preQuantScalar,
                              "uint64_t"));

    emitTileCallAndReplace(op.getOperation(), rewriter, "TSTORE", targs,
                           operands, dst);
    return success();
  }

  // Fixed-point `TSTORE_FP(dst, src, fp)` path with optional atomic/relu
  // template arguments.
  LogicalResult emitTStoreFp(pto::TStoreOp op,
                             ConversionPatternRewriter &rewriter, Value src,
                             Value dstArg, Value dst, Value fp) const {
    auto *ctx = rewriter.getContext();
    const auto atomicType = op.getAtomicType();
    const auto reluPreMode = op.getReluPreMode();

    auto getOpaqueTok = [&rewriter, op](Value v, StringRef name) -> FailureOr<std::string> {
      if (auto ot = mlir::dyn_cast<emitc::OpaqueType>(v.getType()))
        return ot.getValue().str();
      return rewriter.notifyMatchFailure(op, (name + " must be emitc::OpaqueType").str());
    };

    ArrayAttr targs;
    SmallVector<Value, kTStoreMaxOperandCount> operands{dstArg, src, fp};
    if (atomicType != pto::AtomicType::AtomicNone ||
        reluPreMode != pto::ReluPreMode::NoRelu) {
      auto srcTokOr = getOpaqueTok(src, "src");
      auto dstTokOr = getOpaqueTok(dstArg, "dst");
      auto fpTokOr = getOpaqueTok(fp, "fp");
      if (failed(srcTokOr) || failed(dstTokOr) || failed(fpTokOr))
        return failure();
      targs = rewriter.getArrayAttr({
          emitc::OpaqueAttr::get(ctx, *srcTokOr),
          emitc::OpaqueAttr::get(ctx, *dstTokOr),
          emitc::OpaqueAttr::get(ctx, *fpTokOr),
          emitc::OpaqueAttr::get(ctx, atomicTypeTok(atomicType)),
          emitc::OpaqueAttr::get(ctx, reluPreModeTok(reluPreMode)),
      });
    } else {
      targs = ArrayAttr{};
    }

    // The hinted FP overload starts with <hint, phase>; TSTORE_FP starts
    // with <phase>. Both can deduce all three tile types without atomic/ReLU.
    targs = prependSTPhase(rewriter, op.getStPhase(), targs);
    auto hintedArgs = prependStoreL2Hint(op, targs, rewriter);
    if (failed(hintedArgs)) {
      return failure();
    }
    StringRef callee = op.getL2HintAttr() ? "TSTORE" : "TSTORE_FP";
    emitTileCallAndReplace(op.getOperation(), rewriter, callee, *hintedArgs,
                           operands, dst);
    return success();
  }
};

void populateLoadStoreTStorePatterns(RewritePatternSet &patterns,
                        TypeConverter &typeConverter, MLIRContext *ctx) {
  patterns.add<PTOTStoreToTSTORE>(typeConverter, ctx);
}

} // namespace pto
} // namespace mlir
