# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# The parent directory registers the Ascend TableGen target first. The TCore
# definitions only include TCore and MLIR inputs.
list(REMOVE_ITEM LLVM_COMMON_DEPENDS PTOOpsIncGen)
set(TABLEGEN_OUTPUT "")
set(LLVM_TARGET_DEFINITIONS TCoreOps.td)
mlir_tablegen(TCoreDialect.h.inc -gen-dialect-decls -dialect=pto)
mlir_tablegen(TCoreDialect.cpp.inc -gen-dialect-defs -dialect=pto)
mlir_tablegen(TCoreOps.h.inc -gen-op-decls)
mlir_tablegen(TCoreOps.cpp.inc -gen-op-defs)
mlir_tablegen(TCoreTypes.h.inc -gen-typedef-decls -typedefs-dialect=pto)
mlir_tablegen(TCoreTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=pto)
mlir_tablegen(TCoreEnums.h.inc -gen-enum-decls)
mlir_tablegen(TCoreEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(TCoreAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=pto)
mlir_tablegen(TCoreAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=pto)
add_public_tablegen_target(TCorePTOOpsIncGen)
