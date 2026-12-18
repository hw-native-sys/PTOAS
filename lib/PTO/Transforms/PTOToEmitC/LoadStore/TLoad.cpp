// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
//===- TLoad.cpp - LoadStore TLoad op lowering --------------------------------===//
//===----------------------------------------------------------------------===//
// L2 bypass byte offsets are applied to a copy of the source descriptor before
// calling ordinary TLOAD, preserving metadata and other users of the source.
// A5 native l2_hint selects the ISA template argument without an address alias.

#include "../PTOToEmitCEmitters.h"
#include "LoadStoreInternal.h"
#include "PTO/IR/PTOLayoutUtils.h"

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "pto-emitc"

namespace mlir {
namespace pto {

static StringRef loadL2HintToken(LoadL2Hint hint) {
  switch (hint) {
  case LoadL2Hint::NormalFirstVictim:
    return "pto::TLoadL2Hint::NormalFirstVictim";
  case LoadL2Hint::NormalLastVictim:
    return "pto::TLoadL2Hint::NormalLastVictim";
  case LoadL2Hint::NormalPersistent:
    return "pto::TLoadL2Hint::NormalPersistent";
  case LoadL2Hint::NotAllocKeep:
    return "pto::TLoadL2Hint::NotAllocKeep";
  case LoadL2Hint::NotAllocClean:
    return "pto::TLoadL2Hint::NotAllocClean";
  case LoadL2Hint::NotAllocDrop:
    return "pto::TLoadL2Hint::NotAllocDrop";
  }
  return {};
}

// TLOAD hands its partition descriptor to the A5 transfer paths whose FP4
// strides are nibble based.  TPREFETCH has a separate byte-based stride
// implementation and must keep the carrier descriptor unchanged.
static LogicalResult convertTransferSource(
    ConversionPatternRewriter &rewriter, Operation *op, Value &src,
    Value originalSrc, Type tileType) {
  auto partitionType =
      dyn_cast<pto::PartitionTensorViewType>(originalSrc.getType());
  auto dstType = dyn_cast<pto::TileBufType>(tileType);
  if (!partitionType || !dstType) {
    return success();
  }
  auto transferSrc = buildPackedFp4TransferGlobalTensor(
      rewriter, op, src, originalSrc, partitionType, dstType);
  if (failed(transferSrc)) {
    return failure();
  }
  src = *transferSrc;
  return success();
}

static FailureOr<Value> offsetTLoadSource(
    pto::TLoadOp op, Value src, Value offset,
    ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value data = materializeGlobalTensorDataPointer(
      rewriter, loc, src, op.getSrc().getType());
  const bool hasExpectedSource = isEmitCGlobalTensorLikeType(src.getType()) &&
                                 isa<emitc::PointerType>(data.getType());
  if (!hasExpectedSource) {
    return rewriter.notifyMatchFailure(
        op, "expected a GlobalTensor source for tload byte offset");
  }
  Value bytes = castToGMBytePointer(rewriter, loc, data);
  Value adjustedBytes =
      rewriter.create<emitc::AddOp>(loc, bytes.getType(), bytes, offset);
  Value adjustedData =
      rewriter.create<emitc::CastOp>(loc, data.getType(), adjustedBytes);
  Value adjustedSrc = rewriter.create<emitc::VariableOp>(
      loc, getEmitCVariableResultType(src.getType()),
      emitc::OpaqueAttr::get(rewriter.getContext(), ""));
  rewriter.create<emitc::AssignOp>(loc, adjustedSrc, src);
  rewriter.create<emitc::CallOpaqueOp>(loc, TypeRange{}, "TASSIGN", ArrayAttr{},
                                     ArrayAttr{},
                                     ValueRange{adjustedSrc, adjustedData});
  return adjustedSrc;
}

bool usesA5MxAVectorLoad(TLoadOp op)
{
    const bool isA5 = getTargetArch(op) == PTOArch::A5;
    const bool isVectorTile = isA5MxAVectorLoadTile(dyn_cast<TileBufType>(op.getDst().getType()));
    if (!isA5 || !isVectorTile) {
        return false;
    }
    Value source = op.getSrc();
    auto layout = getLayoutAttrFromViewType(source.getType());
    if (!layout) {
        layout = resolveLayoutFromValueChain(source);
    }
    return layout == Layout::MX_A_ND || layout == Layout::MX_A_DN;
}

static FailureOr<Value> buildMxAVectorLoadSource(
    ConversionPatternRewriter& rewriter, TLoadOp op, Value src, Value dst)
{
    Location loc = op.getLoc();
    auto type = cast<PartitionTensorViewType>(op.getSrc().getType());
    Value data = materializeGlobalTensorDataPointer(rewriter, loc, src, type);
    Type elem = type.getElementType();

    // The flat descriptor spans exactly the bytes requested by the destination.
    auto validCol = getKnownTileValidShapeAt(op.getDst(), op)[1];
    if (validCol) {
        return buildGlobalTensorViewFromPointer(rewriter, loc, data, elem, {*validCol});
    }
    auto indexType = emitc::OpaqueType::get(rewriter.getContext(), "int64_t");
    Value width = rewriter.create<emitc::CallOpaqueOp>(
        loc, TypeRange{indexType}, "PTOAS__TILE_GET_VALID_COL", ArrayAttr{}, ArrayAttr{}, ValueRange{dst}).getResult(0);
    Value unitStride = makeViewIndexConstant(rewriter, loc, 1);
    return buildRuntimeGlobalTensor(rewriter, loc, data, elem, {ShapedType::kDynamic}, {width}, {unitStride});
}

struct PTOAddPtrToEmitC : public OpConversionPattern<pto::AddPtrOp> {
  using OpConversionPattern<pto::AddPtrOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pto::AddPtrOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "failed to convert pointer type");
    Value ptr = adaptor.getPtr();
    Value offset = adaptor.getOffset();
    rewriter.replaceOpWithNewOp<emitc::AddOp>(op, resultType, ptr, offset);
    return success();
  }
};

struct PTOTLoadToTLOAD : public OpConversionPattern<pto::TLoadOp> {
  using OpConversionPattern<pto::TLoadOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pto::TLoadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!op.getDst())
      return rewriter.notifyMatchFailure(op, "expected outs(dst) on pto.tload");

    Value src = peelGlobalTensorConversionBridge(adaptor.getSrc());
    Value dst = adaptor.getDst();

    if (auto policy = op.getCachePolicyAttr();
        policy && policy.getValue() == pto::LoadCachePolicy::L2Bypass &&
        op.getOffset()) {
      auto adjustedSrc =
          offsetTLoadSource(op, src, adaptor.getOffset(), rewriter);
      if (failed(adjustedSrc)) {
        return failure();
      }
      src = *adjustedSrc;
    }

    if (failed(convertTransferSource(rewriter, op, src, op.getSrc(),
                                     op.getDst().getType())))
      return failure();

    if (usesA5MxAVectorLoad(op)) {
        auto flat = buildMxAVectorLoadSource(rewriter, op, src, dst);
        if (failed(flat)) {
            return failure();
        }
        src = *flat;
    }

    ArrayAttr templateArgs;
    if (auto hint = op.getL2HintAttr()) {
      StringRef token = loadL2HintToken(hint.getValue());
      if (token.empty()) {
        return op.emitOpError("unsupported load L2 hint");
      }
      templateArgs = rewriter.getArrayAttr(
          {emitc::OpaqueAttr::get(rewriter.getContext(), token)});
    }
    rewriter.create<emitc::CallOpaqueOp>(op.getLoc(), TypeRange{}, "TLOAD",
                                       ArrayAttr{}, templateArgs,
                                       ValueRange{dst, src});

    if (op->getNumResults() == 1) {
      rewriter.replaceOp(op, dst);
    } else {
      rewriter.eraseOp(op);
    }
    return success();
  }
};

struct PTOTPrefetchToTPREFETCH : public OpConversionPattern<pto::TPrefetchOp> {
  using OpConversionPattern<pto::TPrefetchOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pto::TPrefetchOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!op.getDst())
      return rewriter.notifyMatchFailure(op, "expected outs(dst) on pto.tprefetch");

    Value src = peelGlobalTensorConversionBridge(adaptor.getSrc());
    Value dst = adaptor.getDst();

    rewriter.create<emitc::CallOpaqueOp>(op.getLoc(), TypeRange{}, "TPREFETCH",
                                         ArrayAttr{}, ArrayAttr{},
                                         ValueRange{dst, src});
    rewriter.eraseOp(op);
    return success();
  }
};

struct PTOTPrefetchAsyncToEmitC
    : public OpConversionPattern<pto::TPrefetchAsyncOp> {
  using OpConversionPattern<pto::TPrefetchAsyncOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pto::TPrefetchAsyncOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value src = peelGlobalTensorConversionBridge(adaptor.getSrc());
    Type convertedSrcTy = getTypeConverter()->convertType(op.getSrc().getType());
    if (!convertedSrcTy || !isEmitCGlobalTensorLikeType(convertedSrcTy))
      return rewriter.notifyMatchFailure(op, "expected GlobalTensor-like src");

    Value prefetchCtx = adaptor.getCtx();

    Type eventTy = getTypeConverter()->convertType(op.getEvent().getType());
    if (!eventTy)
      return rewriter.notifyMatchFailure(
          op, "failed to convert tprefetch_async result type");

    Value event =
        rewriter
            .create<emitc::CallOpaqueOp>(
                op.getLoc(), TypeRange{eventTy}, "TPREFETCH_ASYNC", ArrayAttr{},
                ArrayAttr{}, ValueRange{src, prefetchCtx})
            .getResult(0);

    rewriter.replaceOp(op, ValueRange{event});
    return success();
  }
};

struct PTOMakePrefetchAsyncContextToEmitC
    : public OpConversionPattern<pto::MakePrefetchAsyncContextOp> {
  using OpConversionPattern<pto::MakePrefetchAsyncContextOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pto::MakePrefetchAsyncContextOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type ctxTy = getTypeConverter()->convertType(op.getCtx().getType());
    if (!ctxTy)
      return rewriter.notifyMatchFailure(
          op, "failed to convert make_prefetch_async_context result type");

    Value workspace = adaptor.getWorkspace();
    workspace = castToGMBytePointer(rewriter, op.getLoc(), workspace);

    Value ctx = rewriter
                    .create<emitc::CallOpaqueOp>(
                        op.getLoc(), TypeRange{ctxTy}, "pto::PrefetchAsyncContext",
                        ArrayAttr{}, ArrayAttr{}, ValueRange{workspace})
                    .getResult(0);

    rewriter.replaceOp(op, ValueRange{ctx});
    return success();
  }
};

struct PTOGetPrefetchAsyncSessionToEmitC
    : public OpConversionPattern<pto::GetPrefetchAsyncSessionOp> {
  using OpConversionPattern<pto::GetPrefetchAsyncSessionOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pto::GetPrefetchAsyncSessionOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type sessionTy = getTypeConverter()->convertType(op.getSession().getType());
    if (!sessionTy)
      return rewriter.notifyMatchFailure(
          op, "failed to convert get_prefetch_async_session result type");

    Value ctx = adaptor.getCtx();
    Value session = rewriter
                        .create<emitc::CallOpaqueOp>(
                            op.getLoc(), TypeRange{sessionTy},
                            "PTOAS__PREFETCH_CTX_SESSION", ArrayAttr{},
                            ArrayAttr{}, ValueRange{ctx})
                        .getResult(0);

    rewriter.replaceOp(op, ValueRange{session});
    return success();
  }
};

void populateLoadStoreTLoadPatterns(RewritePatternSet &patterns,
                        TypeConverter &typeConverter, MLIRContext *ctx) {
  patterns.add<PTOTLoadToTLOAD>(typeConverter, ctx);
  patterns.add<PTOTPrefetchToTPREFETCH>(typeConverter, ctx);
  patterns.add<PTOMakePrefetchAsyncContextToEmitC>(typeConverter, ctx);
  patterns.add<PTOGetPrefetchAsyncSessionToEmitC>(typeConverter, ctx);
  patterns.add<PTOTPrefetchAsyncToEmitC>(typeConverter, ctx);
  patterns.add<PTOAddPtrToEmitC>(typeConverter, ctx);
}

} // namespace pto
} // namespace mlir
