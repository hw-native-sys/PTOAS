// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TCORE_TYPES_TD
#define PTO_TCORE_TYPES_TD
include "PTO/IR/TCore/TCoreDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "PTO/IR/TCore/TCoreEnums.td"
class TCorePTO_ShapedType<string name, string spelling> : TypeDef<PTO_Dialect, name> {
  let mnemonic = "tcore." # spelling;
  let parameters = (ins "int64_t":$rows, "int64_t":$cols, "::mlir::Type":$elementType);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}
// These encodings belong to the independent TCore dialect.
class TCorePTO_ElementType<string name, string spelling> : TypeDef<PTO_Dialect, name> {
  let mnemonic = "tcore." # spelling;
}
def TCorePTO_HF32 : TCorePTO_ElementType<"HF32", "hf32">;
def TCorePTO_F6E3M2 : TCorePTO_ElementType<"F6E3M2", "f6E3M2">;
def TCorePTO_F6E2M3 : TCorePTO_ElementType<"F6E2M3", "f6E2M3">;
def TCorePTO_U4x2 : TCorePTO_ElementType<"U4x2", "u4x2">;
def TCorePTO_HiF8 : TCorePTO_ElementType<"HiF8", "hif8">;
def TCorePTO_F8E8M0 : TCorePTO_ElementType<"F8E8M0", "f8E8M0">;
def TCorePTO_F8E6M2 : TCorePTO_ElementType<"F8E6M2", "f8E6M2">;
def TCorePTO_RcpE6M2 : TCorePTO_ElementType<"RcpE6M2", "rcpE6M2">;
def TCorePTO_HiF4x2 : TCorePTO_ElementType<"HiF4x2", "hif4x2">;
def TCorePTO_S4x2 : TCorePTO_ElementType<"S4x2", "s4x2">;
def TCorePTO_F4E2M1x2 : TCorePTO_ElementType<"F4E2M1x2", "f4E2M1x2">;
def TCorePTO_F4E1M2x2 : TCorePTO_ElementType<"F4E1M2x2", "f4E1M2x2">;

def TCorePTO_IndexedByteRange : TypeDef<PTO_Dialect, "IndexedByteRange"> {
  let mnemonic = "tcore.indexed_byte_range";
  let summary = "Inclusive signed byte displacements of indexed GM access starts";
}

def TCorePTO_TileBuf : TCorePTO_ShapedType<"TileBuf", "tile_buf"> {
  let summary = "TCore static tile buffer handle";
  let parameters = (ins EnumParameter<TCorePTO_TileLocation>:$location,
                        EnumParameter<TCorePTO_TileLayout>:$layout,
                        "int64_t":$rows, "int64_t":$cols, "::mlir::Type":$elementType,
                        "int64_t":$validRows, "int64_t":$validCols);
}
def TCorePTO_PredicateRef : TypeDef<PTO_Dialect, "PredicateRef"> {
  let summary = "Read-only reference to an initialized PTO-C predicate tile";
  let mnemonic = "tcore.predicate_ref";
  let parameters = (ins "::mlir::Type":$basis);
  let assemblyFormat = "`<` $basis `>`";
  let genVerifyDecl = 1;
}
def TCorePTO_GMView : TCorePTO_ShapedType<"GMView", "partition_tensor_view"> {
  let summary = "TCore static two-dimensional external memory view";
}
def TCorePTO_WeightView : TypeDef<PTO_Dialect, "WeightView"> {
  let mnemonic = "tcore.weight_view";
  let summary = "Contiguous GM weight elements addressed by packed weight parameters";
  let parameters = (ins "int64_t":$elements, "::mlir::Type":$elementType);
  let assemblyFormat = "`<` $elements `,` $elementType `>`";
  let genVerifyDecl = 1;
}

class TCorePTO_BorrowType<string name, string spelling> : TypeDef<PTO_Dialect, name> {
  let mnemonic = "tcore." # spelling;
  let parameters = (ins "::mlir::Type":$parent);
  let assemblyFormat = "`<` $parent `>`";
  let genVerifyDecl = 1;
}
class TCorePTO_FragmentType<string name, string spelling> : TypeDef<PTO_Dialect, name> {
  let mnemonic = "tcore." # spelling;
  let parameters = (ins "::mlir::Type":$parent, "::mlir::Type":$part);
  let assemblyFormat = "`<` $parent `,` $part `>`";
  let genVerifyDecl = 1;
}
def TCorePTO_ReinterpretView : TypeDef<PTO_Dialect, "ReinterpretView"> {
  let mnemonic = "tcore.reinterpret_view";
  let parameters = (ins "::mlir::Type":$backing, "::mlir::Type":$elementType);
  let assemblyFormat = "`<` $backing `,` $elementType `>`";
  let genVerifyDecl = 1;
}

def TCorePTO_Reader : TCorePTO_BorrowType<"Reader", "reader">;
def TCorePTO_Writer : TCorePTO_BorrowType<"Writer", "writer">;
def TCorePTO_ReadView : TCorePTO_FragmentType<"ReadView", "read_view">;
def TCorePTO_WriteView : TCorePTO_FragmentType<"WriteView", "write_view">;
#endif
