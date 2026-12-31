// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

include "PTO/IR/TCore/TCoreTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def TCorePTO_ReadTile :
    Arg<AnyTypeOf<[TCorePTO_TileReg, TCorePTO_ReinterpretView]>, "source tile", [MemRead]>;
def TCorePTO_WriteTile : Arg<TCorePTO_TileReg, "destination tile", [MemWrite]>;
class TCorePTO_Op<string name, list<Trait> traits = []> :
    Op<PTO_Dialect, "tcore." # name, traits>;
def TCorePTO_AllocTileOp : TCorePTO_Op<"alloc_tile", [MemoryEffects<[MemAlloc]>]> {
  let results = (outs TCorePTO_TileReg:$tile);
  let assemblyFormat = "attr-dict `:` type($tile)";
}
def TCorePTO_TLoadOp : TCorePTO_Op<"tload", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_GMView:$src, TCorePTO_WriteTile:$dst, OptionalAttr<TCorePTO_TmaPadAttr>:$pad);
  let assemblyFormat = "`ins` `(` $src `:` type($src) `)` `outs` `(` $dst `:` type($dst) `)` attr-dict";
  let hasVerifier = 1;
}
def TCorePTO_TStoreOp : TCorePTO_Op<"tstore", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_GMView:$dst);
  let assemblyFormat = "`ins` `(` $src `:` type($src) `)` `outs` `(` $dst `:` type($dst) `)` attr-dict";
  let hasVerifier = 1;
}
def TCorePTO_TAddOp : TCorePTO_Op<"tadd", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$lhs, TCorePTO_ReadTile:$rhs, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_TMatmulOp : TCorePTO_Op<"tmatmul", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$lhs, TCorePTO_ReadTile:$rhs, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $lhs `,` $rhs `:` type($lhs) `,` type($rhs) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_TCIOp : TCorePTO_Op<"tci", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins Variadic<AnyType>:$params, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    (`ins` `(` $params^ `:` type($params) `)`)? `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_TPackOp : TCorePTO_Op<"tpack", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src0, TCorePTO_ReadTile:$src1, AnyInteger:$control, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src0 `,` $src1 `,` $control `:` type($src0) `,` type($src1) `,` type($control) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_TUnpackOp : TCorePTO_Op<"tunpack", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, AnyInteger:$control, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $control `:` type($src) `,` type($control) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_TPermuteOp : TCorePTO_Op<"tpermute", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src0, TCorePTO_ReadTile:$src1, TCorePTO_ReadTile:$indices,
                       TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src0 `,` $src1 `,` $indices `:` type($src0) `,` type($src1) `,` type($indices) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_TShuffleOp : TCorePTO_Op<"tshuffle", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_ReadTile:$controls,
                       AnyInteger:$control, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $controls `,` $control `:` type($src) `,` type($controls) `,` type($control) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

class TCorePTO_UnaryOp<string name> : TCorePTO_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_WriteTile:$dst);
  let assemblyFormat = "`ins` `(` $src `:` type($src) `)` `outs` `(` $dst `:` type($dst) `)` attr-dict";
  let hasVerifier = 1;
}
def TCorePTO_TMovOp : TCorePTO_Op<"tmov", [MemoryEffects<[MemRead, MemWrite]>, SameVariadicOperandSize]> {
  let arguments = (ins Arg<Optional<AnyTypeOf<[TCorePTO_TileReg, TCorePTO_ReinterpretView]>>, "source", [MemRead]>:$src,
                       Arg<Optional<TCorePTO_TileReg>, "destination", [MemWrite]>:$dst);
  let assemblyFormat = [{
    (`ins` `(` $src^ `:` type($src) `)` `outs` `(` $dst `:` type($dst) `)`)? attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_TPrefetchOp : TCorePTO_Op<"tprefetch", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins TCorePTO_GMView:$src, Variadic<AnyTypeOf<[I32, UI32]>>:$dimensions);
  let assemblyFormat = "`ins` `(` $src (`,` $dimensions^)? `:` type($src) (`,` type($dimensions)^)? `)` attr-dict";
  let hasVerifier = 1;
}

def TCorePTO_TExpOp : TCorePTO_UnaryOp<"texp">;
def TCorePTO_TRowMaxOp : TCorePTO_UnaryOp<"trowmax">;
def TCorePTO_TRowSumOp : TCorePTO_UnaryOp<"trowsum">;
class TCorePTO_RowExpandOp<string name> : TCorePTO_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_ReadTile:$row, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $row `:` type($src) `,` type($row) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}
def TCorePTO_TRowExpandSubOp : TCorePTO_RowExpandOp<"trowexpandsub">;
def TCorePTO_TRowExpandDivOp : TCorePTO_RowExpandOp<"trowexpanddiv">;

def TCorePTO_ReinterpretTileOp : TCorePTO_Op<"reinterpret_tile"> {
  let arguments = (ins TCorePTO_TileReg:$source);
  let results = (outs TCorePTO_ReinterpretView:$view);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($view)";
  let hasVerifier = 1;
}
def TCorePTO_TLeaOp : TCorePTO_Op<"tlea", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, AnyInteger:$element_bits, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{`ins` `(` $src `,` $element_bits `:` type($src) `,` type($element_bits) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict }];
  let hasVerifier = 1;
}

def TCorePTO_PartitionViewOp : TCorePTO_Op<"partition_view", [Pure]> {
  let arguments = (ins TCorePTO_GMView:$base, I64:$row, I64:$col, I64:$rows, I64:$cols, Optional<I64>:$pitch);
  let results = (outs TCorePTO_GMView:$view);
  let assemblyFormat = [{
    $base `offsets` `(` $row `,` $col `)` `sizes` `(` $rows `,` $cols `)`
    (`strides` `(` $pitch^ `)`)? attr-dict `:` type($base) `->` type($view)
  }];
  let hasVerifier = 1;
}
