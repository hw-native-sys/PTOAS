// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Independent TCore implementation of the textual pto.tcore operations and types.
#ifndef PTO_IR_TCORE_DIALECT_H
#define PTO_IR_TCORE_DIALECT_H
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "PTO/IR/TCore/TCoreDialect.h.inc"
namespace mlir {
class ModuleOp;
}
namespace mlir::pto::tcore {
constexpr int64_t kMaxTCoreDimension = UINT16_MAX;
class TileWriterOp;
bool usesCore4Writer(Value writer);
LogicalResult verifyCore4WriterState(TileWriterOp create);
LogicalResult verifyFragmentState(Block& body);
LogicalResult verifyModule(ModuleOp module);
bool isInteger16Or32(Type type);
bool isControlWord(Value value);
int64_t getElementBitWidth(Type type);
class TileBufType;
bool isPredicateBasisType(TileBufType type);
bool isPredicatePart(Type type);
Value getTileBacking(Value value);
int64_t getFragmentCapacity(Type type);
enum class CellPadding { None, RowTail, Full };
LogicalResult verifyFragmentRead(Operation& consumer, Value operand, bool writerLimited, CellPadding padding);
bool mayAliasTile(Value lhs, Value rhs);
TileBufType getTileType(Type type);
bool hasPartialCell(TileBufType type);
TileBufType getTileParentType(Type type);
int64_t getTileCapacity(TileBufType type);
int64_t getLastWordBytes(TileBufType type);
} // namespace mlir::pto::tcore
namespace mlir::OpTrait {
template <typename Op>
class TCoreMaskedRead : public TraitBase<Op, TCoreMaskedRead> {};
template <typename Op>
class TCoreMaskedWrite : public TraitBase<Op, TCoreMaskedWrite> {};
} // namespace mlir::OpTrait
#include "PTO/IR/TCore/TCoreEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "PTO/IR/TCore/TCoreTypes.h.inc"
#define GET_ATTRDEF_CLASSES
#include "PTO/IR/TCore/TCoreAttrs.h.inc"
#define GET_OP_CLASSES
#include "PTO/IR/TCore/TCoreOps.h.inc"
#endif
