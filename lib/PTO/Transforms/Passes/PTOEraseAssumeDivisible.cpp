// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTOEraseAssumeDivisible.cpp - erase the fact-only op ---------------===//
//
// `pto.assume_divisible` returns its operand unchanged. It exists only so the
// address analysis (`PTOAddressAnalysis.cpp`) can consume a value-attached
// divisibility/alignment fact, so it must survive until the last analysis
// consumer has run and then disappear: neither VPTO nor EmitC emission knows
// the op.
//
// This pass is the single erasure point. The pipelines run it
//   * after `vmi-to-vpto` in the VPTO backend, where the generated VMIPAT
//     patterns are the last consumer of the facts, and
//   * in the shared main lowering tail on the EmitC backend only, before the
//     final canonicalization and the EmitC conversion (that path has no
//     alignment consumer at all).
// Add it after any new stage that reads the fact, never before.
//
//===----------------------------------------------------------------------===//

#include "PTO/IR/PTO.h"
#include "PTO/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_PTOERASEASSUMEDIVISIBLE
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;

namespace {

struct PTOEraseAssumeDivisiblePass : public pto::impl::PTOEraseAssumeDivisibleBase<PTOEraseAssumeDivisiblePass> {
    void runOnOperation() override
    {
        // Collect first: the op is erased while the walk is still in flight.
        SmallVector<pto::AssumeDivisibleOp> facts;
        getOperation().walk([&facts](pto::AssumeDivisibleOp op) { facts.push_back(op); });
        for (pto::AssumeDivisibleOp fact : facts) {
            fact.getResult().replaceAllUsesWith(fact.getValue());
            fact.erase();
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createPTOEraseAssumeDivisiblePass()
{
    return std::make_unique<PTOEraseAssumeDivisiblePass>();
}
