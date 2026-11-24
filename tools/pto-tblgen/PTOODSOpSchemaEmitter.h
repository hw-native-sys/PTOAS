// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR EXPRESS, INCLUDING BUT NOT LIMITED TO,
// THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root
// of the software repository for the full text of the License.

#ifndef PTOAS_TOOLS_PTO_TBLGEN_PTOODSOPSCHEMAEMITTER_H
#define PTOAS_TOOLS_PTO_TBLGEN_PTOODSOPSCHEMAEMITTER_H

namespace llvm {
class RecordKeeper;
class raw_ostream;
} // namespace llvm

void emitPTOODSOpSchema(llvm::RecordKeeper &records, llvm::raw_ostream &os);

#endif // PTOAS_TOOLS_PTO_TBLGEN_PTOODSOPSCHEMAEMITTER_H
