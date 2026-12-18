// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.
// Shared URMA checks cover gather PUT and contiguous GET sessions and events.

static bool getTensorLikeElementAndShape(Type ty, Type &elementType,
                                         ArrayRef<int64_t> &shape) {
  if (auto tvTy = dyn_cast<TensorViewType>(ty)) {
    elementType = tvTy.getElementType();
    shape = tvTy.getShape();
    return true;
  }
  return false;
}

static int8_t getInternalPipeEntrySplit(Operation *op) {
  if (auto alloc = dyn_cast<TAllocOp>(op))
    return alloc.getSplit();
  if (auto push = dyn_cast<TPushOp>(op))
    return push.getSplit();
  if (auto pop = dyn_cast<TPopOp>(op))
    return pop.getSplit();
  if (auto free = dyn_cast<TFreeOp>(op))
    return free.getSplit();
  return 0;
}

static LogicalResult verifyInternalPipeEntryShape(
    Operation *op, TensorViewType entryTy, Type slotElementType,
    ArrayRef<int64_t> slotShape) {
  if (slotElementType != entryTy.getElementType())
    return op->emitOpError(
        "expects pipe entry element type to match initialize_l2g2l_pipe gm_addr element type");
  if (slotShape.size() != static_cast<size_t>(entryTy.getRank()))
    return op->emitOpError(
        "expects pipe entry rank to match initialize_l2g2l_pipe gm_addr rank");
  for (auto [index, entryDim] : llvm::enumerate(entryTy.getShape())) {
    int64_t slotDim = slotShape[index];
    if (slotDim != ShapedType::kDynamic && entryDim != ShapedType::kDynamic &&
        slotDim != entryDim)
      return op->emitOpError()
             << "expects pipe entry dimension " << index
             << " to match initialize_l2g2l_pipe gm_addr dimension " << slotDim;
  }
  return success();
}

static LogicalResult verifyInternalPipeEntryBytes(
    Operation *op, TensorViewType entryTy, InitializeL2G2LPipeOp initOp) {
  auto elementCount = getStaticElementCount(entryTy.getShape());
  uint64_t elemBytes = getElemByteSize(entryTy.getElementType());
  if (!elementCount || elemBytes == 0)
    return success();
  uint64_t entryBytes = *elementCount * elemBytes;
  uint64_t slotBytes = static_cast<uint64_t>(initOp.getSlotSize());
  bool split = getInternalPipeEntrySplit(op) != 0;
  if (entryBytes == slotBytes || (split && entryBytes * mlir::pto::kValue2 == slotBytes))
      return success();
  return op->emitOpError()
         << "expects pipe entry byte size to match initialize_l2g2l_pipe slot_size"
         << (split ? " or half slot_size for split entries" : "")
         << " (got entry byte size = " << entryBytes
         << ", slot_size = " << initOp.getSlotSize() << ")";
}

static LogicalResult verifyTensorEntryMatchesInternalPipeInit(Operation *op,
                                                              Value pipeHandle,
                                                              Type entryTy) {
  auto entryViewTy = dyn_cast<TensorViewType>(entryTy);
  if (!entryViewTy) {
    return success();
  }

  auto initOp = pipeHandle.getDefiningOp<InitializeL2G2LPipeOp>();
  if (!initOp) {
    return op->emitOpError()
           << "expects !pto.tensor_view pipe entry to use a pipe produced by "
              "pto.initialize_l2g2l_pipe";
  }
  if (initOp.getLocalAddr()) {
    return op->emitOpError()
           << "expects !pto.tensor_view pipe entry to use global-only "
              "pto.initialize_l2g2l_pipe without local_addr";
  }

  Type slotElementType;
  ArrayRef<int64_t> slotShape;
  if (!getTensorLikeElementAndShape(initOp.getGmAddr().getType(),
slotElementType, slotShape)) {
    return op->emitOpError()
           << "expects !pto.tensor_view pipe entry to use "
              "pto.initialize_l2g2l_pipe gm_addr with tensor_view slot type";
  }

  if (failed(verifyInternalPipeEntryShape(op, entryViewTy, slotElementType,
                                          slotShape)))
    return failure();
  return verifyInternalPipeEntryBytes(op, entryViewTy, initOp);
}

static LogicalResult verifyAsyncSessionScratch(Operation *op, Value scratch,
                                                uint64_t minimumBytes) {
  Type scratchTy = scratch.getType();
  if (!isa<pto::TileBufType>(scratchTy)) {
    return op->emitOpError("expects scratch to be tile_buf type");
  }

  auto scratchSpace = getPTOMemorySpaceEnum(scratchTy);
  if (!scratchSpace || *scratchSpace != pto::AddressSpace::VEC) {
    return op->emitOpError("expects scratch to be in vec address space");
  }

  auto scratchShape = getShapeVec(scratchTy);
  if (scratchShape.empty() || scratchShape.size() > mlir::pto::kValue2) {
    return op->emitOpError("expects scratch to be rank-1 or rank-2");
  }
  for (int64_t dim : scratchShape) {
    if (dim == ShapedType::kDynamic) {
      return op->emitOpError("expects scratch to have a static shape");
    }
  }

  auto scratchBytes = getStaticByteSize(scratchTy);
  if (!scratchBytes) {
    return op->emitOpError("expects scratch byte size to be statically known");
  }
  if (*scratchBytes < minimumBytes) {
    return op->emitOpError("expects scratch to provide at least ")
           << minimumBytes << " bytes";
  }
  return success();
}

static LogicalResult verifyAsyncSessionAttrs(BuildAsyncSessionOp op) {
  if (auto attr = op.getSyncIdAttr()) {
      if (attr.getInt() < 0 || attr.getInt() > mlir::pto::kValue7)
          return op.emitOpError("expects sync_id in range [0, 7]");
  }
  if (auto attr = op.getBlockBytesAttr(); attr && attr.getInt() <= 0)
    return op.emitOpError("expects block_bytes to be greater than 0");
  if (auto attr = op.getCommBlockOffsetAttr(); attr && attr.getInt() < 0)
    return op.emitOpError("expects comm_block_offset to be non-negative");
  if (auto attr = op.getQueueNumAttr(); attr && attr.getInt() <= 0)
    return op.emitOpError("expects queue_num to be greater than 0");
  if (auto attr = op.getChannelGroupIdxAttr()) {
    llvm::APInt value = attr.getValue();
    if (value.isNegative())
      return op.emitOpError("expects channel_group_idx to be non-negative");
    if (value.ugt(UINT32_MAX))
      return op.emitOpError("expects channel_group_idx to fit in uint32");
  }
  return success();
}

LogicalResult BuildAsyncSessionOp::verify() {
  if (failed(verifyAsyncSessionScratch(getOperation(), getScratch(),
                                       sizeof(uint64_t)))) {
    return failure();
  }
  auto workspaceTy = dyn_cast<pto::PtrType>(getWorkspace().getType());
  if (!workspaceTy) {
    return emitOpError("expects workspace to be !pto.ptr type");
  }
  Type workspaceElemTy = workspaceTy.getElementType();
  if (!isByteIntegerType(workspaceElemTy)) {
    return emitOpError("expects workspace element type to be an 8-bit integer");
  }

  return verifyAsyncSessionAttrs(*this);
}

static bool isInsideSimtExecutionScope(Operation *op);

static LogicalResult verifyUrmaExecutionScope(Operation *op) {
  const auto target = getVerifierTargetArch(op);
  if (target != VerifierTargetArch::A5) {
    return op->emitOpError("requires the A5 target");
  }
  if (isInsideSimtExecutionScope(op)) {
    return op->emitOpError("is not supported in SIMT execution scope");
  }
  const bool inCube = isInsideCubeKernelOrSection(op);
  const bool inVector = isInsideVectorKernelOrSection(op);
  if (inCube || !inVector) {
    return op->emitOpError("requires an AIV kernel function or vector section");
  }
  return success();
}

static LogicalResult verifyUrmaBytePointer(Operation *op, Value value,
                                            StringRef name) {
  auto ptr = cast<pto::PtrType>(value.getType());
  auto memorySpace = ptr.getMemorySpace();
  const bool isGm = memorySpace && memorySpace.getAddressSpace() == pto::AddressSpace::GM;
  const bool isByte = ptr.getElementType().isSignlessInteger(mlir::pto::kValue8);
  if (!isGm || !isByte) {
    return op->emitOpError("expects ") << name << " to be !pto.ptr<i8, gm>";
  }
  return success();
}

LogicalResult pto::BuildUrmaSessionOp::verify() {
  const auto engine = getSession().getType().getEngine();
  if (engine != pto::DmaEngine::Urma) {
    return emitOpError("expects an !pto.async_session<urma> result");
  }
  if (failed(verifyUrmaExecutionScope(getOperation()))) {
    return failure();
  }
  if (failed(verifyUrmaBytePointer(getOperation(), getWorkspace(), "workspace"))) {
    return failure();
  }
  // PTO-ISA also checks sizeof(UrmaGatherSimtScratch) in its device builder.
  constexpr uint64_t kGatherSimtScratchBytes = 1184;
  if (Value scratch = getScratch()) {
        if (failed(verifyAsyncSessionScratch(getOperation(), scratch, kGatherSimtScratchBytes))) {
            return failure();
        }
        auto tile = cast<pto::TileBufType>(scratch.getType());
        const bool hasTwoDimensions = tile.getShape().size() == mlir::pto::kValue2;
        if (hasTwoDimensions) {
            return verifyTileBufLayoutConstraints(getOperation(), tile, "scratch");
        }
  }
  return success();
}

static LogicalResult verifyUrmaCommit(Operation *op, pto::UrmaCqePolicy policy, pto::AsyncSubmitMode mode)
{
    const bool publishes = mode == pto::AsyncSubmitMode::Immediate || mode == pto::AsyncSubmitMode::DeferAndSubmit;
    const bool final = policy == pto::UrmaCqePolicy::Final && publishes;
    const bool flush = policy == pto::UrmaCqePolicy::OneCqe && mode == pto::AsyncSubmitMode::DeferAndSubmit;
    if (!final && !flush) {
        return op->emitOpError("requires final with immediate or defer_and_submit, or one_cqe with defer_and_submit "
                               "for a payload-free commit");
    }
    return success();
}

static LogicalResult verifyUrmaTransferBase(Operation *op, Value session, pto::AsyncEventType eventType,
                                            pto::AsyncSubmitMode mode, IntegerAttr batchSize)
{
    const auto sessionEngine = cast<pto::AsyncSessionType>(session.getType()).getEngine();
    const auto eventEngine = eventType.getEngine();
    if (sessionEngine != pto::DmaEngine::Urma || eventEngine != pto::DmaEngine::Urma) {
        return op->emitOpError("expects !pto.async_session<urma> and !pto.async_event<urma>");
    }
    if (failed(verifyUrmaExecutionScope(op))) {
        return failure();
    }
    auto builder = session.getDefiningOp<pto::BuildUrmaSessionOp>();
    if (!builder || builder->getParentOfType<func::FuncOp>() != op->getParentOfType<func::FuncOp>()) {
        return op->emitOpError("requires a session from build_urma_session in the same function");
    }
    const bool deferred = mode != pto::AsyncSubmitMode::Immediate;
    const bool zeroBatchSize = batchSize && batchSize.getValue().isZero();
    if (deferred && zeroBatchSize) {
        return op->emitOpError("requires nonzero batch_size for deferred submission");
    }
    return success();
}

static LogicalResult verifyUrmaScratch(Operation *op, Value session, Value scratch)
{
    auto builder = session.getDefiningOp<pto::BuildUrmaSessionOp>();
    const bool mismatch = builder && builder.getScratch() != scratch;
    if (mismatch) {
        return op->emitOpError("requires the same scratch operand as build_urma_session");
    }
    return success();
}

LogicalResult pto::TPutAsyncGatherOp::verify()
{
    if (failed(verifyUrmaTransferBase(getOperation(), getSession(), getEvent().getType(), getSubmitMode(),
                                      getBatchSizeAttr()))) {
        return failure();
    }
    if (failed(verifyUrmaScratch(getOperation(), getSession(), getScratch()))) {
        return failure();
    }
    Value dst = getDst();
    Value segments = getSegments();
    Value count = getSegmentCount();
    if (!dst && !segments && !count) {
        return verifyUrmaCommit(getOperation(), getCqePolicy(), getSubmitMode());
    }
    if (!dst || !segments || !count) {
        return emitOpError("expects dst, segments and segment count together");
    }
    if (failed(verifyUrmaBytePointer(getOperation(), dst, "dst"))) {
        return failure();
    }
    return verifyUrmaBytePointer(getOperation(), segments, "segments");
}

static LogicalResult verifyAsyncEventSession(Operation* op, Value event, Value session)
{
    auto eventEngine = cast<pto::AsyncEventType>(event.getType()).getEngine();
    auto sessionEngine = cast<pto::AsyncSessionType>(session.getType()).getEngine();
    if (eventEngine != sessionEngine) {
        return op->emitOpError("requires matching async event and session engine types");
    }
    if (!eventEngine) {
        return success();
    }
    if (failed(verifyUrmaExecutionScope(op))) {
        return failure();
    }
    auto gather = event.getDefiningOp<pto::TPutAsyncGatherOp>();
    auto get = event.getDefiningOp<pto::TGetAsyncOp>();
    Value submittingSession = gather ? gather.getSession() : get ? get.getSession() : Value();
    if (submittingSession != session ||
        event.getDefiningOp()->getParentOfType<func::FuncOp>() != op->getParentOfType<func::FuncOp>()) {
        return op->emitOpError("requires a URMA event and its submitting session in the same function");
    }
    auto policy = gather ? gather.getCqePolicy() : get.getEffectiveCqePolicy();
    if (policy == pto::UrmaCqePolicy::NoCqe) {
        return op->emitOpError("cannot wait on or test a no_cqe URMA event");
    }
    return success();
}

LogicalResult pto::WaitAsyncEventOp::verify()
{
    if (isa<pto::CcuEventType>(getEvent().getType())) {
        if (getSession() || pto::inCcuFunction(*this) || !getEvent().getDefiningOp<func::CallOp>()) {
            return emitOpError("requires a CCU call result outside pto.ccu and no session");
        }
        if (auto policy = getOnFailure(); policy && *policy != "return" && *policy != "trap") {
            return emitOpError("expected on_failure to be 'return' or 'trap'");
        }
        return success();
    }
    if (getOnFailure()) {
        return emitOpError("on_failure is only valid for a CCU event");
    }
    if (!getSession()) {
        return emitOpError("requires a DMA session for a DMA event");
    }
    return verifyAsyncEventSession(getOperation(), getEvent(), getSession());
}

LogicalResult pto::TestAsyncEventOp::verify() {
  return verifyAsyncEventSession(getOperation(), getEvent(), getSession());
}

static LogicalResult verifyAsyncTransferOp(Operation *op, Value dst, Value src) {
  Type dstElemTy = getElemTy(dst.getType());
  Type srcElemTy = getElemTy(src.getType());
  if (!dstElemTy || !srcElemTy) {
    return op->emitOpError("expects src and dst to have element types");
  }
  if (dstElemTy != srcElemTy) {
    return op->emitOpError("expects src and dst to have the same element type");
  }
  if (failed(verifyAsyncFlatContiguous1DGMViewLike(op, dst, "dst")) ||
      failed(verifyAsyncFlatContiguous1DGMViewLike(op, src, "src"))) {
    return failure();
  }
  if (getShapeVec(dst.getType()) != getShapeVec(src.getType())) {
    return op->emitOpError("expects src and dst to have the same static shape");
  }
  return success();
}

LogicalResult TPutAsyncOp::verify()
{
    const bool ccuResult = isa<pto::CcuEventType>(getEvent().getType());
    if (pto::inCcuFunction(*this) || !getDeps().empty() || !getSession() || getPeer() || ccuResult) {
        return pto::verifyCcuStage(*this);
    }
    if (cast<pto::AsyncEventType>(getEvent().getType()).getEngine()) {
        return emitOpError("requires an unparameterized PTO async event");
    }
    return verifyAsyncTransferOp(getOperation(), getDst(), getSrc());
}

static ParseResult parseAsyncGetOperand(OpAsmParser &parser, StringRef keyword, OperationState &result, bool &present)
{
    present = succeeded(parser.parseOptionalKeyword(keyword));
    if (!present) {
        return success();
    }
    OpAsmParser::UnresolvedOperand operand;
    Type type;
    const auto parseFailed =
        parser.parseLParen() || parser.parseOperand(operand) || parser.parseColonType(type) || parser.parseRParen();
    if (parseFailed) {
        return failure();
    }
    return parser.resolveOperand(operand, type, result.operands);
}

static ParseResult parseCommTransfer(OpAsmParser& parser, OperationState& result)
{
    SmallVector<OpAsmParser::UnresolvedOperand> args(2);
    SmallVector<Type> types;
    auto loc = parser.getCurrentLocation();
    if (parser.parseLParen() || parser.parseOperand(args[0]) || parser.parseComma() || parser.parseOperand(args[1])) {
        return failure();
    }
    if (succeeded(parser.parseOptionalComma())) {
        SmallVector<OpAsmParser::UnresolvedOperand> buffers;
        if (parser.parseKeyword("buf") || parser.parseOperandList(buffers, OpAsmParser::Delimiter::Paren)) {
            return failure();
        }
        if (buffers.empty() || buffers.size() > 2) {
            return parser.emitError(loc, "expected one or two staging buffers");
        }
        args.append(buffers);
    }
    bool peer = false;
    int32_t deps = 0;
    if (parser.parseColonTypeList(types) || parser.parseRParen() ||
        parser.resolveOperands(args, types, loc, result.operands) ||
        parseAsyncGetOperand(parser, "peer", result, peer) || parseCommDependencies(parser, result, deps) ||
        parser.parseOptionalAttrDict(result.attributes)) {
        return failure();
    }
    result.addAttribute(
        "operandSegmentSizes",
        parser.getBuilder().getDenseI32ArrayAttr({1, 1, args.size() >= 3, args.size() == 4, peer, deps}));
    return success();
}

template <typename Op>
static void printCommTransfer(OpAsmPrinter& p, Op op)
{
    p << "(" << op.getDst() << ", " << op.getSrc();
    if (op.getPing()) {
        p << ", buf(" << op.getPing();
        if (op.getPong()) {
            p << ", " << op.getPong();
        }
        p << ")";
    }
    p << " : ";
    llvm::interleaveComma(op->getOperands().take_front(2 + !!op.getPing() + !!op.getPong()).getTypes(), p);
    p << ")";
    if (Value peer = op.getPeer()) {
        p << " peer(" << peer << " : " << peer.getType() << ")";
    }
    printCommDependencies(p, op.getDeps());
    p.printOptionalAttrDict(op->getAttrs(), {"operandSegmentSizes"});
}

ParseResult TPutOp::parse(OpAsmParser& parser, OperationState& result) { return parseCommTransfer(parser, result); }

ParseResult TGetOp::parse(OpAsmParser& parser, OperationState& result) { return parseCommTransfer(parser, result); }

void TPutOp::print(OpAsmPrinter& p) { printCommTransfer(p, *this); }
void TGetOp::print(OpAsmPrinter& p) { printCommTransfer(p, *this); }

ParseResult TGetAsyncOp::parse(OpAsmParser &parser, OperationState &result)
{
    auto loc = parser.getCurrentLocation();
    SmallVector<OpAsmParser::UnresolvedOperand, 3> operands;
    SmallVector<Type, 3> types;
    const auto parseOperandsFailed = parser.parseLParen() || parser.parseOperandList(operands) ||
                                     parser.parseColonTypeList(types) || parser.parseRParen();
    if (parseOperandsFailed) {
        return failure();
    }
    const auto operandCount = operands.size();
    const bool hasSession = operandCount != 2;
    const bool hasPayload = operandCount == 3 || !hasSession;
    int32_t deps = 0;
    if (!hasPayload && operandCount != 1) {
        return parser.emitError(loc, "expected (dst, src, session) or (session)");
    }
    bool hasPeer = false;
    bool hasScratch = false;
    const auto parseClausesFailed =
        parser.resolveOperands(operands, types, loc, result.operands) ||
        parseAsyncGetOperand(parser, "peer", result, hasPeer) ||
        parseAsyncGetOperand(parser, "scratch", result, hasScratch) || parseCommDependencies(parser, result, deps) ||
        parser.parseOptionalAttrDict(result.attributes) || parser.parseArrow() || parser.parseTypeList(result.types);
    if (parseClausesFailed) {
        return failure();
    }
    auto sizes =
        parser.getBuilder().getDenseI32ArrayAttr({hasPayload, hasPayload, hasSession, hasPeer, hasScratch, deps});
    result.addAttribute("operandSegmentSizes", sizes);
    return success();
}

void TGetAsyncOp::print(OpAsmPrinter &printer)
{
    Value dst = getDst();
    Value src = getSrc();
    const bool hasPayload = static_cast<bool>(dst);
    if (hasPayload != static_cast<bool>(src)) {
        // MLIR has already printed the operation name before calling this printer.
        constexpr bool printOpName = false;
        printer.printGenericOp(getOperation(), printOpName);
        return;
    }
    printer << '(';
    if (hasPayload) {
        printer << dst << ", " << src << (getSession() ? ", " : "");
    }
    if (getSession()) {
        printer << getSession();
    }
    printer << " : ";
    if (hasPayload) {
        printer << dst.getType() << ", " << src.getType() << (getSession() ? ", " : "");
    }
    if (getSession()) {
        printer << getSession().getType();
    }
    printer << ')';
    if (Value peer = getPeer()) {
        printer << " peer(" << peer << " : " << peer.getType() << ')';
    }
    if (Value scratch = getScratch()) {
        printer << " scratch(" << scratch << " : " << scratch.getType() << ')';
    }
    printCommDependencies(printer, getDeps());
    printer.printOptionalAttrDict((*this)->getAttrs(), {"operandSegmentSizes"});
    printer << " -> ";
    llvm::interleaveComma(getResultTypes(), printer, [&](Type type) { printer << type; });
}

static int64_t getUrmaGetViewLength(Value view, int64_t size)
{
    if (!ShapedType::isDynamic(size)) {
        return size;
    }
    if (auto partition = view.getDefiningOp<PartitionViewOp>()) {
        return getConstIndexValue(partition.getSizes().back()).value_or(size);
    }
    if (auto make = view.getDefiningOp<MakeTensorViewOp>()) {
        return getConstIndexValue(make.getShape().back()).value_or(size);
    }
    return size;
}

static FailureOr<int64_t> verifyUrmaGetView(Operation *op, Value value, StringRef name)
{
    auto shape = getGlobalLikeShape(op, value.getType(), name);
    if (failed(shape)) {
        return failure();
    }
    const bool logical1D = llvm::all_of(ArrayRef<int64_t>(*shape).drop_back(), [](int64_t dim) { return dim == 1; });
    const auto rank = shape->size();
    if (!logical1D || rank > mlir::pto::kValue5) {
        return op->emitOpError() << "expects " << name << " to be logically one-dimensional with rank at most 5";
    }
    int64_t size = getUrmaGetViewLength(value, shape->back());
    const bool staticSize = !ShapedType::isDynamic(size);
    if (staticSize && (size < 0 || size > INT32_MAX)) {
        return op->emitOpError() << "expects " << name << " length in [0, INT32_MAX] or dynamic";
    }
    while (auto partition = value.getDefiningOp<PartitionViewOp>()) {
        value = partition.getSource();
    }
    if (auto make = value.getDefiningOp<MakeTensorViewOp>()) {
        auto lastStride = getConstIndexValue(make.getStrides().back());
        if (staticSize && size != 0 && lastStride && *lastStride != 1) {
            return op->emitOpError() << "expects " << name << " to have a unit last stride";
        }
    }
    return size;
}

// Match the GlobalTensor layout used by EmitC for views and partitions.
static Attribute getUrmaGetViewLayout(Value view)
{
    MLIRContext *ctx = view.getContext();
    pto::ConvLayoutAttr convLayout;
    pto::LayoutAttr layout;
    while (view) {
        auto tensor = dyn_cast<TensorViewType>(view.getType());
        Attribute typeLayout = tensor ? tensor.getLayout() : cast<PartitionTensorViewType>(view.getType()).getLayout();
        if (!convLayout) {
            convLayout = dyn_cast_or_null<pto::ConvLayoutAttr>(typeLayout);
        }
        if (!layout) {
            layout = dyn_cast_or_null<pto::LayoutAttr>(typeLayout);
            auto *def = view.getDefiningOp();
            if (!layout && def) {
                layout = def->getAttrOfType<pto::LayoutAttr>("layout");
            }
        }
        auto partition = view.getDefiningOp<PartitionViewOp>();
        view = partition ? partition.getSource() : Value{};
    }
    if (convLayout) {
        return convLayout;
    }
    return layout ? layout : pto::LayoutAttr::get(ctx, Layout::ND);
}

static LogicalResult verifyUrmaGetPayload(Operation *op, Value dst, Value src)
{
    auto dstSize = verifyUrmaGetView(op, dst, "dst");
    if (failed(dstSize)) {
        return failure();
    }
    auto srcSize = verifyUrmaGetView(op, src, "src");
    if (failed(srcSize)) {
        return failure();
    }
    Type dstElement = getElemTy(dst.getType());
    Type srcElement = getElemTy(src.getType());
    if (dstElement != srcElement) {
        return op->emitOpError("expects src and dst to have the same element type");
    }
    Attribute dstLayout = getUrmaGetViewLayout(dst);
    Attribute srcLayout = getUrmaGetViewLayout(src);
    auto dstStorage = dyn_cast<pto::LayoutAttr>(dstLayout);
    auto srcStorage = dyn_cast<pto::LayoutAttr>(srcLayout);
    const bool packedDst = dstStorage && pto::isMxLayout(dstStorage.getLayout());
    const bool packedSrc = srcStorage && pto::isMxLayout(srcStorage.getLayout());
    if (packedDst || packedSrc) {
        return op->emitOpError("does not support packed MX layouts for URMA GET");
    }
    if (dstLayout != srcLayout) {
        return op->emitOpError() << "expects src and dst layouts to match, got src " << srcLayout << " and dst "
                                 << dstLayout;
    }
    const bool staticSizes = !ShapedType::isDynamic(*dstSize) && !ShapedType::isDynamic(*srcSize);
    if (staticSizes && *dstSize < *srcSize) {
        return op->emitOpError("expects dst to have at least as many elements as src");
    }
    return success();
}

static LogicalResult verifySdmaGet(TGetAsyncOp op)
{
    Value dst = op.getDst();
    Value src = op.getSrc();
    const bool hasPostStatus = static_cast<bool>(op.getPostOk());
    if (!dst || !src || hasPostStatus) {
        return op.emitOpError("expects SDMA dst, src and exactly one event result");
    }
    const bool hasUrmaControls =
        op.getPeer() || op.getScratch() || op.getCqePolicyAttr() || op.getSubmitModeAttr() || op.getBatchSizeAttr();
    if (hasUrmaControls) {
        return op.emitOpError("does not support peer, scratch or URMA submission attributes for SDMA");
    }
    return verifyAsyncTransferOp(op.getOperation(), dst, src);
}

LogicalResult TGetAsyncOp::verify()
{
    const auto dmaEvent = dyn_cast<pto::AsyncEventType>(getEvent().getType());
    if (pto::inCcuFunction(*this) || !getDeps().empty() || !getSession() || !dmaEvent) {
        return pto::verifyCcuStage(*this);
    }
    const auto sessionEngine = cast<pto::AsyncSessionType>(getSession().getType()).getEngine();
    if (sessionEngine != dmaEvent.getEngine()) {
        return emitOpError("requires matching async event and session engine types");
    }
    if (!isUrma()) {
        return verifySdmaGet(*this);
    }
    const bool hasUrmaOperands = getPeer() && getPostOk();
    if (!hasUrmaOperands) {
        return emitOpError("requires peer and a post status result for URMA");
    }
    const auto mode = getEffectiveSubmitMode();
    if (failed(verifyUrmaTransferBase(getOperation(), getSession(), dmaEvent, mode, getBatchSizeAttr()))) {
        return failure();
    }
    Value scratch = getScratch();
    if (scratch && failed(verifyUrmaScratch(getOperation(), getSession(), scratch))) {
        return failure();
    }
    Value dst = getDst();
    Value src = getSrc();
    if (!dst && !src) {
        return verifyUrmaCommit(getOperation(), getEffectiveCqePolicy(), mode);
    }
    if (!dst || !src) {
        return emitOpError("expects dst and src together");
    }
    return verifyUrmaGetPayload(getOperation(), dst, src);
}

static LogicalResult verifyCommTransferOp(Operation *op, Value dst, Value src,
                                          Value ping, Value pong) {
  if (failed(verifyCommGlobalLike(
          op, dst, "dst", CommGlobalShapePolicy::AllowDynamicPartitionView)) ||
      failed(verifyCommGlobalLike(
          op, src, "src", CommGlobalShapePolicy::AllowDynamicPartitionView)) ||
      failed(verifyCommStagingTileLike(op, ping, "ping")) ||
      failed(verifyCommPingPongSameType(op, ping, pong, "ping", "pong")))
    return failure();
  if (getElemTy(dst.getType()) != getElemTy(src.getType()))
    return op->emitOpError(
        "expects src and dst to have the same element type");
  if (getShapeVec(dst.getType()) != getShapeVec(src.getType()))
    return op->emitOpError(
        "expects src and dst to have the same static/dynamic shape signature");
  if (getElemTy(ping.getType()) != getElemTy(src.getType()))
    return op->emitOpError(
        "expects staging tile element type to match src/dst");
  return success();
}

LogicalResult TPutOp::verify()
{
    if (pto::inCcuFunction(*this) || !getDeps().empty() || getPeer() || !getPing()) {
        return pto::verifyCcuStage(*this);
    }
    return verifyCommTransferOp(getOperation(), getDst(), getSrc(), getPing(), getPong());
}

LogicalResult TGetOp::verify()
{
    if (pto::inCcuFunction(*this) || !getDeps().empty() || getPeer() || !getPing()) {
        return pto::verifyCcuStage(*this);
    }
    return verifyCommTransferOp(getOperation(), getDst(), getSrc(), getPing(), getPong());
}

static LogicalResult verifyCommSignalI32(Operation *op, Value signal,
                                         Value value, StringRef valueName) {
  if (failed(verifyCommSignalLike(op, signal, "signal")))
    return failure();
  auto valueTy = dyn_cast<IntegerType>(value.getType());
  if (!valueTy || valueTy.getWidth() != mlir::pto::kValue32)
      return op->emitOpError() << "expects " << valueName << " to be i32";
  return success();
}

LogicalResult TNotifyOp::verify()
{
    if (pto::inCcuFunction(*this) || !getDeps().empty() || getPeer() || isa<pto::PtrType>(getSignal().getType())) {
        return pto::verifyCcuStage(*this);
    }
    return verifyCommSignalI32(getOperation(), getSignal(), getValue(), "value");
}

LogicalResult TWaitOp::verify()
{
    if (pto::inCcuFunction(*this) || !getDeps().empty() || isa<pto::PtrType>(getSignal().getType())) {
        return pto::verifyCcuStage(*this);
    }
    return verifyCommSignalI32(getOperation(), getSignal(), getCmpValue(), "cmp_value");
}

LogicalResult TTestOp::verify()
{
    if (pto::inCcuFunction(*this) || !getDeps().empty() || isa<pto::PtrType>(getSignal().getType())) {
        return pto::verifyCcuStage(*this);
    }
    return verifyCommSignalI32(getOperation(), getSignal(), getCmpValue(), "cmp_value");
}

static LogicalResult verifySyncAllWorkspaceCapacity(Operation *op,
                                                    ArrayRef<int64_t> shape,
                                                    StringRef name) {
  if (shape.empty())
    return op->emitOpError() << "expects " << name << " to have rank >= 1";
  if (llvm::any_of(shape, [](int64_t dim) {
        return dim != ShapedType::kDynamic && dim <= 0;
      }))
    return op->emitOpError() << "expects " << name << " shape to be positive";
  if (llvm::is_contained(shape, ShapedType::kDynamic))
    return success();
  int64_t capacity = 1;
  for (int64_t dim : shape) {
    int64_t product = 0;
    if (llvm::MulOverflow(capacity, dim, product) != 0) {
        capacity = std::numeric_limits<int64_t>::max();
        break;
    }
    capacity = product;
  }
  if (capacity < mlir::pto::kValue16)
      return op->emitOpError() << "expects " << name
                               << " to contain at least 16 i32 elements (64 bytes), but static capacity is "
                               << capacity;
  return success();
}
