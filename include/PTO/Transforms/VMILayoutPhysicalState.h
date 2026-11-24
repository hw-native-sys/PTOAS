// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

// Incremental physical layout state shared by candidate cost evaluation.
// Cost counters and the evaluation entry points are in VMILayoutCostModel.h.

#ifndef PTO_TRANSFORMS_VMILAYOUTPHYSICALSTATE_H
#define PTO_TRANSFORMS_VMILAYOUTPHYSICALSTATE_H

#include "PTO/Transforms/VMILayoutPlanner.h"
#include <memory>
#include <string>

namespace mlir::pto {

struct VMILayoutScopeCost;

struct VMILayoutFutureOperandRequest {
  OpOperand *use = nullptr;
  VMILayoutAttr targetLayout;
};

class VMILayoutPhysicalState {
public:
  VMILayoutPhysicalState();
  VMILayoutPhysicalState(const VMILayoutPhysicalState &);
  VMILayoutPhysicalState(VMILayoutPhysicalState &&) noexcept;
  VMILayoutPhysicalState &operator=(const VMILayoutPhysicalState &);
  VMILayoutPhysicalState &operator=(VMILayoutPhysicalState &&) noexcept;
  ~VMILayoutPhysicalState();

private:
  struct Impl;
  std::shared_ptr<Impl> impl;

  friend FailureOr<VMILayoutPhysicalState>
  appendVMILayoutPhysicalRelation(const VMILayoutPhysicalState &,
                                  const VMILayoutOpRelation &,
                                  const VMILayoutPlan &);
  friend FailureOr<std::string>
  getVMILayoutContinuationKey(const VMILayoutPhysicalState &,
                              ArrayRef<Operation *>);
  friend FailureOr<std::string>
  getVMILayoutContinuationKey(const VMILayoutPhysicalState &,
                              ArrayRef<Operation *>,
                              ArrayRef<VMILayoutFutureOperandRequest>);
  friend VMILayoutScopeCost
  getVMILayoutPhysicalCost(const VMILayoutPhysicalState &);
};


} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMILAYOUTPHYSICALSTATE_H
