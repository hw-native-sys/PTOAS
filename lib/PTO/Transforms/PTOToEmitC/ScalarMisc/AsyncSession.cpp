// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// Async session lowering, including URMA Gather PUT and contiguous GET emission.
//===----------------------------------------------------------------------===//

#include "../PTOToEmitCEmitters.h"
#include "ScalarMiscInternal.h"
#include <type_traits>

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "pto-emitc"

namespace mlir {
namespace pto {

static void emitLoweredTPipeInit(
    Operation* op, ConversionPatternRewriter& rewriter, Type emitPipeTy, StringRef tpipeTok, ValueRange initOperands)
{
    auto pipeIdAttr = op->getAttrOfType<IntegerAttr>(kEmitCPipeVarIdAttr);
    if (!pipeIdAttr) {
        rewriter.replaceOpWithNewOp<emitc::CallOpaqueOp>(
            op, TypeRange{emitPipeTy}, tpipeTok, ArrayAttr{}, ArrayAttr{}, initOperands);
        return;
    }

    const int64_t pipeId = pipeIdAttr.getInt();
    Location loc = op->getLoc();
    if (op->hasAttr(kEmitCPipeDeferredAttr)) {
        std::string holderName = "v_pipe_holder" + std::to_string(pipeId);
        rewriter.create<emitc::CallOpaqueOp>(
            loc, TypeRange{}, holderName + ".emplace", ArrayAttr{}, ArrayAttr{}, initOperands);
        rewriter.replaceOpWithNewOp<emitc::LiteralOp>(op, emitPipeTy, holderName + ".get()");
        return;
    }

    std::string pipeName = "v_pipe" + std::to_string(pipeId);
    std::string declCallee = ("auto " + pipeName + " = " + tpipeTok).str();
    rewriter.create<emitc::CallOpaqueOp>(loc, TypeRange{}, declCallee, ArrayAttr{}, ArrayAttr{}, initOperands);
    rewriter.replaceOpWithNewOp<emitc::LiteralOp>(op, emitPipeTy, pipeName);
}

struct PTOInitializeL2G2LPipeToEmitC
    : public OpConversionPattern<mlir::pto::InitializeL2G2LPipeOp> {
  PTOInitializeL2G2LPipeToEmitC(TypeConverter &typeConverter, MLIRContext *ctx,
                                PTOArch targetArch)
      : OpConversionPattern<mlir::pto::InitializeL2G2LPipeOp>(typeConverter, ctx),
        targetArch(targetArch) {}

  LogicalResult matchAndRewrite(mlir::pto::InitializeL2G2LPipeOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto tpipeTok = buildTPipeTokenFromInitOp(op.getOperation(), targetArch);
    if (failed(tpipeTok))
      return rewriter.notifyMatchFailure(op, "failed to build TPipe token");

    auto *ctx = rewriter.getContext();
    auto emitPipeTy =
        cast<Type>(getTypeConverter()->convertType(op.getPipe().getType()));

    Value gmAddr = adaptor.getGmAddr();
    gmAddr = materializeGlobalTensorDataPointer(
        rewriter, op.getLoc(), gmAddr, op.getGmAddr().getType());
    Value localAddr =
        op.getLocalAddr() ? adaptor.getLocalAddr() : Value();
    auto i32Ty = emitc::OpaqueType::get(ctx, "int32_t");
    Value zero = makeEmitCIntConstant(rewriter, op.getLoc(), i32Ty, 0);

    Value c2vBuf = zero;
    Value v2cBuf = zero;
    if (op.getDirMask() == 1) {
      c2vBuf = localAddr ? localAddr : zero;
    } else if (op.getDirMask() == mlir::pto::kValue2) {
      v2cBuf = localAddr ? localAddr : zero;
    } else if (op.getDirMask() == mlir::pto::kValue3) {
      if (localAddr) {
        if (!op.getPeerLocalAddr()) {
          return rewriter.notifyMatchFailure(
              op, "bidirectional l2g2l pipe requires peer local buffer");
        }
        c2vBuf = localAddr;
        v2cBuf = adaptor.getPeerLocalAddr();
      }
    } else {
      return rewriter.notifyMatchFailure(op, "unsupported dir_mask");
    }

    emitLoweredTPipeInit(
        op.getOperation(), rewriter, emitPipeTy, *tpipeTok, ValueRange{gmAddr, c2vBuf, v2cBuf});
    return success();
  }

  PTOArch targetArch;
};

struct PTOInitializeL2LPipeToEmitC
    : public OpConversionPattern<mlir::pto::InitializeL2LPipeOp> {
  PTOInitializeL2LPipeToEmitC(TypeConverter &typeConverter, MLIRContext *ctx,
                              PTOArch targetArch)
      : OpConversionPattern<mlir::pto::InitializeL2LPipeOp>(typeConverter, ctx),
        targetArch(targetArch) {}

  LogicalResult matchAndRewrite(mlir::pto::InitializeL2LPipeOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto tpipeTok = buildTPipeTokenFromInitOp(op.getOperation(), targetArch);
    if (failed(tpipeTok))
      return rewriter.notifyMatchFailure(op, "failed to build TPipe token");

    auto *ctx = rewriter.getContext();
    auto emitPipeTy =
        cast<Type>(getTypeConverter()->convertType(op.getPipe().getType()));

    auto gmPtrTy =
        emitc::PointerType::get(emitc::OpaqueType::get(ctx, "__gm__ void"));
    Value nullGm =
        makeEmitCOpaqueConstant(rewriter, op.getLoc(), gmPtrTy, "nullptr");
    auto i32Ty = emitc::OpaqueType::get(ctx, "int32_t");
    Value zero = makeEmitCIntConstant(rewriter, op.getLoc(), i32Ty, 0);
    Value localAddr = adaptor.getLocalAddr();

    Value c2vBuf = zero;
    Value v2cBuf = zero;
    if (op.getDirMask() == 1) {
      c2vBuf = localAddr;
    } else if (op.getDirMask() == mlir::pto::kValue2) {
      v2cBuf = localAddr;
    } else if (op.getDirMask() == mlir::pto::kValue3) {
      c2vBuf = localAddr;
      v2cBuf = adaptor.getPeerLocalAddr();
    } else {
      return rewriter.notifyMatchFailure(op, "unsupported dir_mask");
    }

    emitLoweredTPipeInit(
        op.getOperation(), rewriter, emitPipeTy, *tpipeTok, ValueRange{nullGm, c2vBuf, v2cBuf});
    return success();
  }

  PTOArch targetArch;
};

struct PTOInitializeCtrlPipeToEmitC
    : public OpConversionPattern<InitializeCtrlPipeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(InitializeCtrlPipeOp op, OpAdaptor,
                                ConversionPatternRewriter &rewriter) const override {
    const bool v2c = op.getDirMask() == 4;
    StringRef ratio = op.getAivMask() == 1 ? "V1C1_VEC0" :
                      op.getAivMask() == 2 ? "V1C1_VEC1" : "V2C1_VECS";
    std::string token;
    llvm::raw_string_ostream os(token);
    os << "TPipe<" << op.getFlagBase() << ", Direction::"
       << (v2c ? "DIR_V2C_CTRL" : "DIR_C2V_CTRL") << ", 4, "
       << op.getSlotNum() << ", 2, false, false, CtrlPipeConfig<CtrlMergeMode::"
       << op.getMerge().upper() << ", VecCubeRatio::" << ratio << ">>";

    auto *ctx = rewriter.getContext();
    auto gmPtrTy =
        emitc::PointerType::get(emitc::OpaqueType::get(ctx, "__gm__ void"));
    Value nullGm =
        makeEmitCOpaqueConstant(rewriter, op.getLoc(), gmPtrTy, "nullptr");
    auto i32Ty = emitc::OpaqueType::get(ctx, "int32_t");
    Value zero = makeEmitCIntConstant(rewriter, op.getLoc(), i32Ty, 0);
    Value base = makeEmitCIntConstant(rewriter, op.getLoc(), i32Ty,
                                      op.getSsbufBase());
    Type type = getTypeConverter()->convertType(op.getPipe().getType());
    rewriter.replaceOpWithNewOp<emitc::CallOpaqueOp>(
        op, TypeRange{type}, token, ArrayAttr{}, ArrayAttr{},
        ValueRange{nullGm, v2c ? zero : base, v2c ? base : zero});
    return success();
  }
};

template <typename CtrlOp>
struct PTOControlTransferToEmitC : public OpConversionPattern<CtrlOp> {
  PTOControlTransferToEmitC(TypeConverter &converter, MLIRContext *ctx,
                            StringRef callee)
      : OpConversionPattern<CtrlOp>(converter, ctx), callee(callee) {}

  LogicalResult matchAndRewrite(CtrlOp op, typename CtrlOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> results;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(), results)))
      return failure();
    rewriter.replaceOpWithNewOp<emitc::CallOpaqueOp>(
        op, TypeRange(results), callee, ArrayAttr{}, ArrayAttr{},
        adaptor.getOperands());
    return success();
  }

  StringRef callee;
};

struct PTOBuildAsyncSessionToEmitC
    : public OpConversionPattern<mlir::pto::BuildAsyncSessionOp> {
  PTOBuildAsyncSessionToEmitC(const TypeConverter &typeConverter, MLIRContext *ctx)
      : OpConversionPattern<mlir::pto::BuildAsyncSessionOp>(typeConverter, ctx) {}

  LogicalResult matchAndRewrite(mlir::pto::BuildAsyncSessionOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto *ctx = rewriter.getContext();
    Location loc = op.getLoc();

    auto sessionTy = dyn_cast<emitc::OpaqueType>(
        getTypeConverter()->convertType(op.getSession().getType()));
    if (!sessionTy)
      return rewriter.notifyMatchFailure(op,
                                         "failed to convert async session type");

    FailureOr<Value> scratchTile =
        buildAsyncScratchTileValue(rewriter, loc, op.getScratch(),
                                   adaptor.getScratch());
    if (failed(scratchTile))
      return rewriter.notifyMatchFailure(op,
                                         "failed to materialize async scratch tile");

    Value workspace =
        castToGMBytePointer(rewriter, loc, adaptor.getWorkspace());

    Value session = rewriter
                        .create<emitc::VariableOp>(
                            loc, getEmitCVariableResultType(sessionTy),
                            emitc::OpaqueAttr::get(ctx, ""))
                        .getResult();
    session = loadEmitCVariableIfNeeded(rewriter, loc, session);

    Value syncIdVal = makeAsyncU32Constant(rewriter, loc, ctx, op.getSyncIdAttr(), 0);
    Value channelGroupIdxVal =
        buildChannelGroupIdxValue(rewriter, loc, ctx, op.getChannelGroupIdxAttr());
    Value baseConfig =
        buildSdmaBaseConfig(rewriter, loc, ctx, op.getBlockBytesAttr(),
                            op.getCommBlockOffsetAttr(), op.getQueueNumAttr());

    rewriter.create<emitc::CallOpaqueOp>(
        loc, TypeRange{}, "pto::comm::BuildAsyncSession<pto::comm::DmaEngine::SDMA>",
        ArrayAttr{}, ArrayAttr{},
        ValueRange{*scratchTile, workspace, session, syncIdVal, baseConfig,
                   channelGroupIdxVal});

    rewriter.replaceOp(op, session);
    return success();
  }

  // u32 constant from an optional integer attribute with a default.
  static Value makeAsyncU32Constant(ConversionPatternRewriter &rewriter,
                                    Location loc, MLIRContext *ctx,
                                    IntegerAttr attr, uint64_t defaultValue) {
    auto u32Ty = emitc::OpaqueType::get(ctx, "uint32_t");
    uint64_t value =
        attr ? static_cast<uint64_t>(getIntegerAttrSignedValue(attr))
             : defaultValue;
    return makeEmitCOpaqueConstant(rewriter, loc, u32Ty,
                                    std::to_string(value) + "u");
  }

  // channel_group_idx defaults to UINT32_MAX when the attribute is absent.
  static Value buildChannelGroupIdxValue(ConversionPatternRewriter &rewriter,
                                         Location loc, MLIRContext *ctx,
                                         IntegerAttr attr) {
    auto u32Ty = emitc::OpaqueType::get(ctx, "uint32_t");
    if (!attr)
      return makeEmitCOpaqueConstant(rewriter, loc, u32Ty, "UINT32_MAX");
    uint64_t value = static_cast<uint64_t>(getIntegerAttrSignedValue(attr));
    if (value == UINT32_MAX)
      return makeEmitCOpaqueConstant(rewriter, loc, u32Ty, "UINT32_MAX");
    return makeEmitCOpaqueConstant(rewriter, loc, u32Ty,
                                    std::to_string(value) + "u");
  }

  // SdmaBaseConfig{blockBytes, commBlockOffset, queueNum} aggregate.
  static Value buildSdmaBaseConfig(ConversionPatternRewriter &rewriter,
                                   Location loc, MLIRContext *ctx,
                                   IntegerAttr blockBytesAttr,
                                   IntegerAttr commBlockOffsetAttr,
                                   IntegerAttr queueNumAttr) {
    uint64_t blockBytes =
        blockBytesAttr
            ? static_cast<uint64_t>(
                  getIntegerAttrSignedValue(blockBytesAttr))
            : mlir::pto::kValue32 * mlir::pto::kValue1024;
    uint64_t commBlockOffset =
        commBlockOffsetAttr
            ? static_cast<uint64_t>(
                  getIntegerAttrSignedValue(commBlockOffsetAttr))
            : 0;
    uint64_t queueNum =
        queueNumAttr
            ? static_cast<uint64_t>(getIntegerAttrSignedValue(queueNumAttr))
            : 1;

    auto baseConfigTy =
        emitc::OpaqueType::get(ctx, "pto::comm::sdma::SdmaBaseConfig");
    Value baseConfig =
        rewriter
            .create<emitc::VariableOp>(
                loc, getEmitCVariableResultType(baseConfigTy),
                emitc::OpaqueAttr::get(
                    ctx, "{" + std::to_string(blockBytes) + "ULL, " +
                             std::to_string(commBlockOffset) + "ULL, " +
                             std::to_string(queueNum) + "u}"))
            .getResult();
    return loadEmitCVariableIfNeeded(rewriter, loc, baseConfig);
  }
};

// Keep side-effecting calls at their IR position when FormExpressions runs.
Value emitOrderedCommCall(
    ConversionPatternRewriter& rewriter, Location loc, Type resultType, StringRef callee, ValueRange args)
{
    auto expression = rewriter.create<emitc::ExpressionOp>(loc, resultType);
    expression.setDoNotInline(true);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.createBlock(&expression.getRegion());
    Value result =
        rewriter.create<emitc::CallOpaqueOp>(loc, TypeRange{resultType}, callee, ArrayAttr{}, ArrayAttr{}, args)
            .getResult(0);
    rewriter.create<emitc::YieldOp>(loc, result);
    return expression.getResult();
}

struct PTOBuildUrmaSessionToEmitC
    : public OpConversionPattern<BuildUrmaSessionOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      BuildUrmaSessionOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto *ctx = rewriter.getContext();
    auto sessionTy = getTypeConverter()->convertType(op.getSession().getType());
    auto boolTy = getTypeConverter()->convertType(op.getInitOk().getType());
    Value workspace = castToGMBytePointer(rewriter, loc, adaptor.getWorkspace());
    Value session = rewriter
        .create<emitc::VariableOp>(loc, getEmitCVariableResultType(sessionTy),
                                  emitc::OpaqueAttr::get(ctx, "{}"))
        .getResult();
    SmallVector<Value> args{workspace};
    if (Value scratch = op.getScratch()) {
      auto tile = buildAsyncScratchTileValue(rewriter, loc, scratch,
                                             adaptor.getScratch());
      if (failed(tile)) {
        return rewriter.notifyMatchFailure(op, "failed to materialize URMA scratch tile");
      }
      args.push_back(*tile);
    }
    args.push_back(session);
    Value initOk =
        emitOrderedCommCall(rewriter, loc, boolTy, "pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>", args);
    rewriter.replaceOp(op, ValueRange{session, initOk});
    return success();
  }
};

static StringRef urmaCqePolicyToken(UrmaCqePolicy policy) {
  switch (policy) {
  case UrmaCqePolicy::NoCqe:
    return "pto::comm::urma::UrmaCqePolicy::NoCqe";
  case UrmaCqePolicy::OneCqe:
    return "pto::comm::urma::UrmaCqePolicy::OneCqe";
  case UrmaCqePolicy::Final:
    return "pto::comm::urma::UrmaCqePolicy::Final";
  }
  llvm_unreachable("invalid URMA CQE policy");
}

static StringRef asyncSubmitModeToken(AsyncSubmitMode mode) {
  switch (mode) {
  case AsyncSubmitMode::Immediate:
    return "pto::comm::AsyncSubmitMode::IMMEDIATE";
  case AsyncSubmitMode::Defer:
    return "pto::comm::AsyncSubmitMode::DEFER";
  case AsyncSubmitMode::DeferAndSubmit:
    return "pto::comm::AsyncSubmitMode::DEFER_AND_SUBMIT";
  }
  llvm_unreachable("invalid async submit mode");
}

static std::string urmaTransferCallee(StringRef helper, UrmaCqePolicy policy, AsyncSubmitMode mode,
                                      IntegerAttr batchSize)
{
    std::string batch = batchSize ? std::to_string(batchSize.getValue().getZExtValue()) + "u" : "UINT32_MAX";
    return (llvm::Twine(helper) + urmaCqePolicyToken(policy) + ", " + asyncSubmitModeToken(mode) + ", " + batch + ">")
        .str();
}

template <typename TransferOp>
static LogicalResult emitUrmaTransfer(TransferOp op, const TypeConverter &converter,
                                      ConversionPatternRewriter &rewriter, StringRef callee, ValueRange args)
{
    Location loc = op.getLoc();
    Type eventTy = converter.convertType(op.getEvent().getType());
    Type boolTy = converter.convertType(op.getPostOk().getType());
    if (!eventTy || !boolTy) {
        return rewriter.notifyMatchFailure(op, "failed to convert URMA event or post status type");
    }
    Value event = emitOrderedCommCall(rewriter, loc, eventTy, callee, args);
    Value postFailed = rewriter.create<emitc::MemberOp>(loc, boolTy, rewriter.getStringAttr("postFailed"), event);
    Value postOk = rewriter.create<emitc::LogicalNotOp>(loc, boolTy, postFailed);
    rewriter.replaceOp(op, ValueRange{event, postOk});
    return success();
}

struct PTOUrmaGatherToEmitC : public OpConversionPattern<TPutAsyncGatherOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(TPutAsyncGatherOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override
    {
        Location loc = op.getLoc();
        auto *ctx = rewriter.getContext();
        Value dst = adaptor.getDst();
        Value segments = adaptor.getSegments();
        Value count = adaptor.getSegmentCount();
        const bool hasPayload = static_cast<bool>(dst);
        if (hasPayload) {
            dst = castToGMBytePointer(rewriter, loc, dst);
            segments = castToGMBytePointer(rewriter, loc, segments);
        } else {
            auto ptrTy = emitc::PointerType::get(emitc::OpaqueType::get(ctx, "__gm__ uint8_t"));
            dst = segments = makeEmitCOpaqueConstant(rewriter, loc, ptrTy, "nullptr");
            auto countTy = emitc::OpaqueType::get(ctx, "uint32_t");
            count = makeEmitCOpaqueConstant(rewriter, loc, countTy, "0u");
        }
        std::string callee = urmaTransferCallee("ptoas_urma_gather<",
                                                op.getCqePolicy(), op.getSubmitMode(), op.getBatchSizeAttr());
        return emitUrmaTransfer(op, *getTypeConverter(), rewriter, callee,
                                ValueRange{dst, segments, count, adaptor.getPeer(), adaptor.getSession()});
    }
};

struct PTOUrmaGetToEmitC : public OpConversionPattern<TGetAsyncOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(TGetAsyncOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override
    {
        if (!op.isUrma()) {
            return failure();
        }
        SmallVector<Value, 4> args;
        const bool hasPayload = static_cast<bool>(op.getDst());
        if (hasPayload) {
            args.push_back(peelGlobalTensorConversionBridge(adaptor.getDst()));
            args.push_back(peelGlobalTensorConversionBridge(adaptor.getSrc()));
        }
        args.push_back(adaptor.getPeer());
        args.push_back(adaptor.getSession());
        std::string callee =
            urmaTransferCallee(hasPayload ? "ptoas_urma_get<" : "ptoas_urma_get_commit<", op.getEffectiveCqePolicy(),
                               op.getEffectiveSubmitMode(), op.getBatchSizeAttr());
        return emitUrmaTransfer(op, *getTypeConverter(), rewriter, callee, args);
    }
};

template <typename AsyncOp>
struct PTOAsyncTransferToEmitC : public OpConversionPattern<AsyncOp> {
  using OpConversionPattern<AsyncOp>::OpConversionPattern;

  explicit PTOAsyncTransferToEmitC(const TypeConverter &typeConverter, MLIRContext *ctx,
                                   StringRef callee)
      : OpConversionPattern<AsyncOp>(typeConverter, ctx), callee(callee.str()) {}

  LogicalResult matchAndRewrite(AsyncOp op, typename AsyncOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if constexpr (std::is_same_v<AsyncOp, TGetAsyncOp>) {
        if (op.isUrma()) {
            return failure();
        }
    }
    Value dst = peelGlobalTensorConversionBridge(adaptor.getDst());
    Value src = peelGlobalTensorConversionBridge(adaptor.getSrc());
    Type convertedDstTy =
        this->getTypeConverter()->convertType(op.getDst().getType());
    Type convertedSrcTy =
        this->getTypeConverter()->convertType(op.getSrc().getType());
    if (!convertedDstTy || !convertedSrcTy ||
        !isEmitCGlobalTensorLikeType(convertedDstTy) ||
        !isEmitCGlobalTensorLikeType(convertedSrcTy))
      return rewriter.notifyMatchFailure(
          op, "expected GlobalTensor-like src and dst");

    Type eventTy = this->getTypeConverter()->convertType(op.getEvent().getType());
    if (!eventTy)
      return rewriter.notifyMatchFailure(op, "failed to convert async event type");

    rewriter.replaceOpWithNewOp<emitc::CallOpaqueOp>(
        op, TypeRange{eventTy}, callee, ArrayAttr{}, ArrayAttr{},
        ValueRange{dst, src, adaptor.getSession()});
    return success();
  }

  std::string callee;
};

template <typename AsyncEventOp>
struct PTOAsyncEventToEmitC : public OpConversionPattern<AsyncEventOp> {
  explicit PTOAsyncEventToEmitC(const TypeConverter &typeConverter, MLIRContext *ctx,
                                StringRef callee)
      : OpConversionPattern<AsyncEventOp>(typeConverter, ctx),
        callee(callee.str()) {}

  LogicalResult matchAndRewrite(AsyncEventOp op,
                                typename AsyncEventOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultTy =
        this->getTypeConverter()->convertType(op.getCompleted().getType());
    if (!resultTy)
      return rewriter.notifyMatchFailure(op, "failed to convert async event result type");

    if (auto wait = dyn_cast<WaitAsyncEventOp>(op.getOperation());
        wait && isa<CcuEventType>(wait.getEvent().getType())) {
        auto result = emitOrderedCommCall(rewriter, op.getLoc(), resultTy, "PTOAS__CCU_EVENT_WAIT", adaptor.getEvent());
        if (wait.getOnFailure() == "trap") {
            rewriter.create<emitc::CallOpaqueOp>(
                op.getLoc(), TypeRange{}, "PtoCcuRequire", ArrayAttr{}, ArrayAttr{}, ValueRange{result});
        }
        if (op->hasAttr("pto.ccu_sync")) {
            emitPipeBarrier(rewriter, op.getLoc(), "PIPE_ALL");
            emitInvalidateGmCacheAll(rewriter, op.getLoc());
            emitDsbDdr(rewriter, op.getLoc());
        }
        rewriter.replaceOp(op, result);
        return success();
    }
    if (cast<AsyncEventType>(op.getEvent().getType()).getEngine() == DmaEngine::Urma) {
        const Value args[] = {adaptor.getEvent(), adaptor.getSession()};
        rewriter.replaceOp(op, emitOrderedCommCall(rewriter, op.getLoc(), resultTy, callee, args));
        return success();
    }
    rewriter.replaceOpWithNewOp<emitc::CallOpaqueOp>(
        op, TypeRange{resultTy}, callee, ArrayAttr{}, ArrayAttr{},
        ValueRange{adaptor.getEvent(),
                   adaptor.getSession()});
    return success();
  }

  std::string callee;
};

void populateScalarMiscAsyncSessionPatterns(RewritePatternSet &patterns,
                        TypeConverter &typeConverter, MLIRContext *ctx,
                        PTOArch targetArch) {
  patterns.add<PTOBuildAsyncSessionToEmitC>(typeConverter, ctx);
  if (targetArch == PTOArch::A5) {
    patterns.add<PTOInitializeCtrlPipeToEmitC>(typeConverter, ctx);
    patterns.add<PTOControlTransferToEmitC<CtrlPushOp>>(typeConverter, ctx,
                                                        "PTOAS__CTRL_PUSH");
    patterns.add<PTOControlTransferToEmitC<CtrlPopOp>>(typeConverter, ctx,
                                                       "PTOAS__CTRL_POP");
    patterns.add<PTOControlTransferToEmitC<CtrlFreeOp>>(typeConverter, ctx,
                                                        "PTOAS__CTRL_FREE");
    patterns.add<PTOBuildUrmaSessionToEmitC, PTOUrmaGatherToEmitC, PTOUrmaGetToEmitC>(typeConverter, ctx);
  }
  patterns.add<PTOAsyncTransferToEmitC<pto::TPutAsyncOp>>(typeConverter, ctx,
      "pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::SDMA>");
  patterns.add<PTOAsyncTransferToEmitC<pto::TGetAsyncOp>>(typeConverter, ctx,
      "pto::comm::TGET_ASYNC<pto::comm::DmaEngine::SDMA>");
  patterns.add<PTOAsyncEventToEmitC<pto::WaitAsyncEventOp>>(typeConverter, ctx, "PTOAS__ASYNC_EVENT_WAIT");
  patterns.add<PTOAsyncEventToEmitC<pto::TestAsyncEventOp>>(typeConverter, ctx, "PTOAS__ASYNC_EVENT_TEST");
  patterns.add<PTOInitializeL2G2LPipeToEmitC>(typeConverter, ctx, targetArch);
  patterns.add<PTOInitializeL2LPipeToEmitC>(typeConverter, ctx, targetArch);
}

} // namespace pto
} // namespace mlir
