// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

bool mlir::pto::isCtrlPipe(Value handle) { return handle && handle.getDefiningOp<InitializeCtrlPipeOp>(); }

static LogicalResult verifyCtrlEndpoint(Operation* op, CtrlPipeAttr ctrl, int32_t dir, int32_t depth)
{
    if (!op->getParentOfType<func::FuncOp>()) {
        return op->emitOpError("control pipes require a function scope");
    }
    const auto arch = getTargetArch(op);
    if (arch != PTOArch::A5) {
        return op->emitOpError("control pipes require the A5 target");
    }
    auto channel = op->getAttrOfType<StringAttr>("channel");
    auto peer = op->getAttrOfType<FlatSymbolRefAttr>("peer_func");
    const bool validNames = channel && !channel.getValue().empty() && peer && !peer.getValue().empty();
    if (!validNames) {
        return op->emitOpError("control pipes require a nonempty channel and peer_func");
    }
    const bool isC2V = dir == 1;
    const bool isV2C = dir == mlir::pto::kValue2;
    if (!isC2V && !isV2C) {
        return op->emitOpError("control pipes require dir_mask = 1 or 2");
    }
    if (depth <= 0 || !ctrl.getPayload().isSignlessInteger(mlir::pto::kValue32)) {
        return op->emitOpError("control pipes require positive slot_num and i32 payload");
    }
    const bool hasMerge = ctrl.getMerge() != CtrlMerge::None;
    if (isC2V && hasMerge) {
        return op->emitOpError("C2V control broadcast requires merge = none");
    }
    const bool dualProducer = isV2C && ctrl.getAivs() == CtrlAivs::Both;
    if (dualProducer && !hasMerge) {
        return op->emitOpError("dual AIV V2C requires merge = or or and");
    }
    return success();
}

static LogicalResult verifyCtrlFrontendTransfer(Operation* op, Operation* init)
{
    auto ctrl = init->getAttrOfType<CtrlPipeAttr>("ctrl");
    Type payload;
    if (isa<TPushToAicOp, TPushToAivOp>(op)) {
        payload = op->getOperand(0).getType();
    } else if (isa<TPopFromAicOp, TPopFromAivOp>(op)) {
        payload = op->getResult(0).getType();
    }
    if (!ctrl) {
        if (payload && payload.isSignlessInteger(mlir::pto::kValue32)) {
            return op->emitOpError("scalar messages require a control pipe");
        }
        return success();
    }
    if (isa<TAllocToAivOp, TAllocToAicOp>(op)) {
        return op->emitOpError("control pipes do not support talloc");
    }
    if (payload && payload != ctrl.getPayload()) {
        return op->emitOpError("expected i32 control payload");
    }
    unsigned operands = isa<TPushToAicOp, TPushToAivOp>(op) ? 1 : 0;
    const bool validOperands =
        op->getNumOperands() == operands && op->getAttrOfType<IntegerAttr>("split").getInt() == 0;
    if (!validOperands) {
        return op->emitOpError("control messages require split = 0 and no entry, valid shape or subblock override");
    }
    return success();
}

LogicalResult InitializeCtrlPipeOp::verify()
{
    const bool hasCore = isInsideCubeKernelOrSection(*this) || isInsideVectorKernelOrSection(*this);
    if (!hasCore) {
        return emitOpError("requires a cube or vector kernel");
    }
    constexpr int64_t kLastFlagPairBase = 14;
    auto flag = getFlagBaseAttr();
    const bool invalidFlag = flag && (flag.getInt() < 0 || flag.getInt() > kLastFlagPairBase);
    if (invalidFlag) {
        return emitOpError("control flag pair must fit in hardware flags 0..15");
    }
    constexpr int64_t kWordBytes = sizeof(uint32_t);
    auto base = getSsbufBaseAttr();
    const bool invalidBase = base && (base.getInt() < 0 || base.getInt() % kWordBytes != 0);
    if (invalidBase) {
        return emitOpError("requires a non-negative, word-aligned SSBuffer base");
    }
    for (auto* user : getPipe().getUsers()) {
        if (!isa<TPushCtrlOp, TPopCtrlOp, TFreeOp>(user)) {
            return user->emitOpError("control pipe handle can only be used by tpush_ctrl, tpop_ctrl or tfree");
        }
    }
    return verifyCtrlEndpoint(*this, getCtrl(), getDirMask(), getSlotNumAttr().getInt());
}

static LogicalResult verifyCtrlTransfer(Operation* op, Value pipe, bool push)
{
    auto init = pipe.getDefiningOp<InitializeCtrlPipeOp>();
    if (!init) {
        return op->emitOpError("expects a handle from pto.initialize_ctrl_pipe");
    }
    bool cube = (init.getDirMask() == 1) == push;
    return verifyFrontendKernelKind(
        op, cube ? FunctionKernelKind::Cube : FunctionKernelKind::Vector, cube ? "cube" : "vector");
}

LogicalResult TPushCtrlOp::verify() { return verifyCtrlTransfer(*this, getPipeHandle(), true); }

LogicalResult TPopCtrlOp::verify() { return verifyCtrlTransfer(*this, getPipeHandle(), false); }

// A module-level check avoids inspecting a sibling function in a function pass.
static LogicalResult verifyCtrlPeer(Operation* op)
{
    auto func = op->getParentOfType<func::FuncOp>();
    auto peer = lookupPeerFuncAcrossContainer(op, op->getAttrOfType<FlatSymbolRefAttr>("peer_func"));
    if (!func || !peer || func == peer) {
        return op->emitOpError("requires a distinct control pipe peer function");
    }
    Operation* match = nullptr;
    unsigned count = 0;
    peer.walk([op, func, &match, &count](Operation* candidate) {
        const bool reciprocal =
            isa<AicInitializePipeOp, AivInitializePipeOp, InitializeCtrlPipeOp>(candidate) &&
            candidate->getAttr("ctrl") && candidate->getAttr("channel") == op->getAttr("channel") &&
            candidate->getAttr("dir_mask") == op->getAttr("dir_mask") &&
            lookupPeerFuncAcrossContainer(candidate, candidate->getAttrOfType<FlatSymbolRefAttr>("peer_func")) == func;
        if (reciprocal) {
            match = candidate;
            ++count;
        }
    });
    const bool paired = count == 1 && match && isInsideCubeKernelOrSection(match) != isInsideCubeKernelOrSection(op);
    if (!paired) {
        return op->emitOpError("expected one reciprocal control pipe endpoint on the opposite core");
    }
    auto depth = [](Operation* endpoint) {
        auto slots = endpoint->getAttrOfType<IntegerAttr>("slot_num");
        constexpr int64_t kDefaultCtrlDepth = 8;
        return slots ? slots.getInt() : kDefaultCtrlDepth;
    };
    auto lhs = op->getAttrOfType<CtrlPipeAttr>("ctrl");
    auto rhs = match->getAttrOfType<CtrlPipeAttr>("ctrl");
    const bool samePolicy = depth(op) == depth(match) && lhs.getPayload() == rhs.getPayload() &&
                            lhs.getAivs() == rhs.getAivs() && lhs.getMerge() == rhs.getMerge() &&
                            lhs.forwardEnabled() == rhs.forwardEnabled() &&
                            lhs.backwardEnabled() == rhs.backwardEnabled();
    if (!samePolicy) {
        return op->emitOpError("control pipe peers disagree on depth or message policy");
    }
    return success();
}

LogicalResult mlir::pto::verifyCtrlPipePairs(ModuleOp module)
{
    auto result = module.walk([](Operation* op) {
        const bool endpoint =
            isa<AicInitializePipeOp, AivInitializePipeOp, InitializeCtrlPipeOp>(op) && op->hasAttr("ctrl");
        if (endpoint && failed(verifyCtrlPeer(op))) {
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
}
