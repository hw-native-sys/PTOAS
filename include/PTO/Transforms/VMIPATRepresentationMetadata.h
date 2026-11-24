// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use this
// file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON AN
// "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR
// A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
// the full text of the License.

#ifndef PTO_TRANSFORMS_VMIPATREPRESENTATIONMETADATA_H
#define PTO_TRANSFORMS_VMIPATREPRESENTATIONMETADATA_H

#include "llvm/ADT/StringRef.h"

namespace mlir::pto {

/// Whether \p root is marked as a representation boundary by the generated
/// VMIPAT metadata.  The Python generator reads the ODS
/// `VMI_RepresentationBoundaryTrait` and emits a sorted root-name table; this
/// lookup is a generic name query, not a pattern type parse or a hand-maintained
/// operation list.  A root with no generated row is not marked.
bool isVMIPATRepresentationBoundaryRoot(llvm::StringRef root);

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMIPATREPRESENTATIONMETADATA_H
