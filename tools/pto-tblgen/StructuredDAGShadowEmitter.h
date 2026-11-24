// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
// LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root
// of the software repository for the full text of the License.

#ifndef PTOAS_TOOLS_PTO_TBLGEN_STRUCTURED_DAG_SHADOW_EMITTER_H
#define PTOAS_TOOLS_PTO_TBLGEN_STRUCTURED_DAG_SHADOW_EMITTER_H

namespace llvm {
class RecordKeeper;
class raw_ostream;
} // namespace llvm

void emitStructuredDAGShadow(llvm::RecordKeeper &records, llvm::raw_ostream &os);

#endif // PTOAS_TOOLS_PTO_TBLGEN_STRUCTURED_DAG_SHADOW_EMITTER_H
