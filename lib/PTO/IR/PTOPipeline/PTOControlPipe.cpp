// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

LogicalResult InitializeCtrlPipeOp::verify() {
  if (getVerifierArchName(getOperation()) &&
      getVerifierTargetArch(getOperation()) != VerifierTargetArch::A5)
    return emitOpError("requires an A5 target");
  if (!(*this)->getParentOfType<func::FuncOp>())
    return emitOpError("must be nested under a func.func");
  if (getDirMask() != 4 && getDirMask() != 8)
    return emitOpError("requires dir_mask = 4 (V2C) or 8 (C2V)");
  if (getAivMask() < 1 || getAivMask() > 3)
    return emitOpError("requires aiv_mask = 1, 2 or 3");
  if (getMerge() != "none" && getMerge() != "or" && getMerge() != "and")
    return emitOpError("requires one of the merge modes [none, or, and]");
  if (getDirMask() == 4 && getAivMask() == 3 && getMerge() == "none")
    return emitOpError("raw V2C requires exactly one active AIV");
  if (getDirMask() == 8 && getMerge() != "none")
    return emitOpError("C2V broadcasts require merge = none");
  if (getFlagBaseAttr().getInt() < 0 || getFlagBase() > 14)
    return emitOpError("requires two consecutive flag IDs in [0, 15]");
  if (getSlotNumAttr().getInt() <= 0)
    return emitOpError("requires a positive slot_num");
  if (getSsbufBaseAttr().getInt() < 0 || getSsbufBase() % 4 != 0)
    return emitOpError("requires a nonnegative 4-byte aligned SSBUF base");
  // Compute the end in 64 bits before converting to a PTO-ISA byte offset.
  int64_t stride = getDirMask() == 4 && getAivMask() == 3 ? 8 : 4;
  if (getSsbufBase() + stride * getSlotNum() > INT32_MAX)
    return emitOpError("SSBUF control FIFO byte range overflows i32");
  for (Operation *user : getPipe().getUsers())
    if (!isa<CtrlPushOp, CtrlPopOp, CtrlFreeOp>(user))
      return emitOpError("only ctrl_push, ctrl_pop and ctrl_free may use a control pipe");
  return success();
}

static LogicalResult verifyCtrlEndpoint(Operation *op, Value pipe,
                                        bool producer) {
  auto init = pipe.getDefiningOp<InitializeCtrlPipeOp>();
  if (!init)
    return op->emitOpError("requires a direct pto.initialize_ctrl_pipe handle");
  bool cube = producer == (init.getDirMask() == 8);
  return cube ? verifyFrontendKernelKind(op, FunctionKernelKind::Cube, "cube")
              : verifyFrontendKernelKind(op, FunctionKernelKind::Vector,
                                         "vector");
}

LogicalResult CtrlPushOp::verify() {
  return verifyCtrlEndpoint(getOperation(), getPipe(), true);
}

LogicalResult CtrlPopOp::verify() {
  return verifyCtrlEndpoint(getOperation(), getPipe(), false);
}

LogicalResult CtrlFreeOp::verify() {
  return verifyCtrlEndpoint(getOperation(), getPipe(), false);
}
