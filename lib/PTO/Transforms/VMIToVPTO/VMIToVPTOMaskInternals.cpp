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
//===- VMIToVPTOMaskInternals.inc - VMIToVPTO internals -*- C++ -*-===//
//===----------------------------------------------------------------------===//

namespace vmi_to_vpto_mask_detail {

// P5 structural sub-batch (part 4): the byte-for-byte extraction of the
// deleted unpack pattern body.  OneToNVMIUnpackOpPattern in
// VMIToVPTOPatternInternals7.cpp (included after this unit) calls it directly;
// keep the signature in sync.
static LogicalResult lowerUnpackParts(
    VMIUnpackOp op,
    typename OneToNOpConversionPattern<VMIUnpackOp>::OpAdaptor adaptor,
    OneToNPatternRewriter &rewriter, TypeConverter &typeConverter) {
  ValueRange sourceParts = adaptor.getSource();
  bool arityMismatch = sourceParts.size() != op->getNumResults();
  if (arityMismatch) {
    return rewriter.notifyMatchFailure(
        op, "converted source part count must match unpack results");
  }
  replaceOpWithFlatConvertedValues(rewriter, op, sourceParts, typeConverter);
  return success();
}

// P5 structural sub-batch (part 4): the byte-for-byte extraction of the
// deleted pack pattern body.  OneToNVMIPackOpPattern in
// VMIToVPTOPatternInternals7.cpp (included after this unit) calls it directly;
// keep the signature in sync.
static LogicalResult
lowerPackParts(VMIPackOp op,
               typename OneToNOpConversionPattern<VMIPackOp>::OpAdaptor adaptor,
               OneToNPatternRewriter &rewriter, TypeConverter &typeConverter) {
  FailureOr<int64_t> arity = getVMIPhysicalArity(op.getResult().getType());
  SmallVector<Value> flatOperands =
      flattenOneToNOperands(adaptor.getOperands());
  bool arityMismatch =
      failed(arity) || static_cast<int64_t>(flatOperands.size()) != *arity;
  if (arityMismatch) {
    return rewriter.notifyMatchFailure(
        op, "pack part count must match converted VMI result arity");
  }
  replaceOpWithFlatConvertedValues(rewriter, op, flatOperands, typeConverter);
  return success();
}

} // namespace vmi_to_vpto_mask_detail

using namespace vmi_to_vpto_mask_detail;
