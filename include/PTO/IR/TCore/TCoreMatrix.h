// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_IR_TCORE_MATRIX_H
#define PTO_IR_TCORE_MATRIX_H

#include "mlir/IR/Value.h"

namespace mlir::pto::tcore {

struct MatrixOperands {
    Value dst;
    Value lhs;
    Value rhs;
    Value acc;
    Value bias;
    Value scaleA;
    Value scaleB;
    Value groupM;
    Value quant;
    Value activation;
    Value cscale;
    Value rowIn;
    Value rowOut;
    Value groupOut;
    bool gemv = false;
    bool mx = false;
};

bool isMatrixOp(Operation* op);
int64_t getDefaultMatrixGroupRows(Operation* op, const MatrixOperands& operands);
// Returns empty primary operands when the scale mask or primary count is invalid.
MatrixOperands getMatrixOperands(Operation* op);

} // namespace mlir::pto::tcore
#endif
