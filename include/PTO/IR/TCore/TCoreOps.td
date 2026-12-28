// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

include "PTO/IR/TCore/TCoreTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def TCorePTO_NumericRead :
    Type<And<[TCorePTO_ReadView.predicate, CPred<"!::mlir::pto::tcore::isPredicatePart($_self)">]>,
         "numeric read view">;
def TCorePTO_NumericWrite :
    Type<And<[TCorePTO_WriteView.predicate, CPred<"!::mlir::pto::tcore::isPredicatePart($_self)">]>,
         "numeric write view">;
def TCorePTO_PredRead :
    Type<And<[TCorePTO_ReadView.predicate, CPred<"::mlir::pto::tcore::isPredicatePart($_self)">]>,
         "predicate read view">;
def TCorePTO_ReadTile :
    Arg<AnyTypeOf<[TCorePTO_TileBuf, TCorePTO_NumericRead, TCorePTO_ReinterpretView]>, "source tile", [MemRead]>;
def TCorePTO_WriteTile : Arg<AnyTypeOf<[TCorePTO_TileBuf, TCorePTO_NumericWrite]>, "destination tile", [MemWrite]>;
def TCorePTO_MaskedRead : NativeOpTrait<"TCoreMaskedRead">;
def TCorePTO_MaskedWrite : NativeOpTrait<"TCoreMaskedWrite">;
class TCorePTO_Op<string name, list<Trait> traits = []> :
    Op<PTO_Dialect, "tcore." # name, traits>;
def TCorePTO_AllocTileOp : TCorePTO_Op<"alloc_tile", [MemoryEffects<[MemAlloc]>]> {
  let results = (outs TCorePTO_TileBuf:$tile);
  let assemblyFormat = "attr-dict `:` type($tile)";
}
def TCorePTO_TLoadOp : TCorePTO_Op<"tload", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins AnyTypeOf<[TCorePTO_GMView, TCorePTO_WeightView]>:$src, Variadic<AnyInteger>:$weight_words,
                       TCorePTO_WriteTile:$dst, OptionalAttr<TCorePTO_TmaPadAttr>:$pad,
                       OptionalAttr<TCorePTO_WeightLayoutAttr>:$weight_layout, OptionalAttr<I32Attr>:$pe_mask);
  let assemblyFormat = [{
    `ins` `(` $src `:` type($src) `)` (`weight` `(` $weight_words^ `:` type($weight_words) `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}
def TCorePTO_TLoadSharedOp : TCorePTO_Op<"tload.shared"> {
  let arguments = (ins Arg<TCorePTO_GMView, "source view", [MemRead]>:$src, I32Attr:$pe_mask);
  let results = (outs Res<TCorePTO_TileBuf, "published Shared tile", [MemAlloc, MemWrite]>:$tile);
  let assemblyFormat = "`ins` `(` $src `:` type($src) `)` attr-dict `->` type($tile)";
  let hasVerifier = 1;
}
def TCorePTO_TStoreOp : TCorePTO_Op<"tstore", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_GMView:$dst, OptionalAttr<I32Attr>:$pe_mask);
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

// Primary tiles retain the source order of the mathematical operation. Named
// clauses distinguish descriptor operands and the two auxiliary destinations.
class TCorePTO_MatrixOp<string name> :
    TCorePTO_Op<name, [AttrSizedOperandSegments, MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins Arg<Variadic<TCorePTO_TileBuf>, "matrix inputs", [MemRead]>:$primaries,
                       Optional<AnyTypeOf<[UI64, I64]>>:$group_m,
                       Arg<Optional<AnyTypeOf<[UI64, I64, TCorePTO_TileBuf]>>, "scalar or tile", [MemRead]>:$quant,
                       Arg<Optional<AnyTypeOf<[UI64, I64, TCorePTO_TileBuf]>>, "scalar or tile", [MemRead]>:$activation,
                       Arg<Optional<TCorePTO_TileBuf>, "matrix auxiliary tile", [MemRead]>:$cscale,
                       Arg<Optional<TCorePTO_TileBuf>, "matrix auxiliary tile", [MemRead]>:$row_in,
                       Arg<Optional<TCorePTO_TileBuf>, "matrix auxiliary tile", [MemWrite]>:$row_out,
                       Arg<Optional<TCorePTO_TileBuf>, "matrix auxiliary tile", [MemWrite]>:$group_out,
                       Arg<TCorePTO_TileBuf, "complete matrix destination", [MemWrite]>:$dst,
                       OptionalAttr<I32Attr>:$scale_mask,
                       OptionalAttr<StrAttr>:$pre_quant, OptionalAttr<StrAttr>:$relu, OptionalAttr<I32Attr>:$group_n,
                       UnitAttr:$transpose_a, UnitAttr:$transpose_b, UnitAttr:$raw_acc, UnitAttr:$acc_hint,
                       UnitAttr:$max_abs);
  let assemblyFormat = [{
    `ins` `(` $primaries `:` type($primaries) `)` `outs` `(` $dst `:` type($dst) `)`
    (`group_m` `(` $group_m^ `:` type($group_m) `)`)? (`quant` `(` $quant^ `:` type($quant) `)`)?
    (`activation` `(` $activation^ `:` type($activation) `)`)? (`cscale` `(` $cscale^ `:` type($cscale) `)`)?
    (`row_in` `(` $row_in^ `:` type($row_in) `)`)? (`row_out` `(` $row_out^ `:` type($row_out) `)`)?
    (`group_out` `(` $group_out^ `:` type($group_out) `)`)? attr-dict
  }];
  let hasVerifier = 1;
}
def TCorePTO_TMatmulOp : TCorePTO_MatrixOp<"tmatmul">;
def TCorePTO_TGemvOp : TCorePTO_MatrixOp<"tgemv">;
def TCorePTO_TMatmulAccOp : TCorePTO_MatrixOp<"tmatmul.acc">;
def TCorePTO_TGemvAccOp : TCorePTO_MatrixOp<"tgemv.acc">;
def TCorePTO_TMatmulBiasOp : TCorePTO_MatrixOp<"tmatmul.bias">;
def TCorePTO_TGemvBiasOp : TCorePTO_MatrixOp<"tgemv.bias">;
def TCorePTO_TMatmulMxOp : TCorePTO_MatrixOp<"tmatmul.mx">;
def TCorePTO_TGemvMxOp : TCorePTO_MatrixOp<"tgemv.mx">;
def TCorePTO_TMatmulMxAccOp : TCorePTO_MatrixOp<"tmatmul.mx.acc">;
def TCorePTO_TGemvMxAccOp : TCorePTO_MatrixOp<"tgemv.mx.acc">;
def TCorePTO_TMatmulMxBiasOp : TCorePTO_MatrixOp<"tmatmul.mx.bias">;
def TCorePTO_TGemvMxBiasOp : TCorePTO_MatrixOp<"tgemv.mx.bias">;

def TCorePTO_TCIOp : TCorePTO_Op<"tci", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins AnyInteger:$start, TCorePTO_WriteTile:$dst,
                       DefaultValuedAttr<BoolAttr, "false">:$descending);
  let assemblyFormat = [{
    `ins` `(` $start `:` type($start) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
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

def TCorePTO_TShufOp : TCorePTO_Op<"tshuf", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_ReadTile:$controls, AnyInteger:$control, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $controls `,` $control `:` type($src) `,` type($controls) `,` type($control) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_TGpr2TOp : TCorePTO_Op<"tgpr2t", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins AnyInteger:$gpr0, AnyInteger:$gpr1, AnyInteger:$gpr2, AnyInteger:$gpr3, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $gpr0 `,` $gpr1 `,` $gpr2 `,` $gpr3 `:` type($gpr0) `,` type($gpr1) `,` type($gpr2) `,` type($gpr3) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_GMovOp : TCorePTO_Op<"gmov", [TCorePTO_MaskedWrite, MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, AnyInteger:$peer_tid, TCorePTO_WriteTile:$dst,
                       OptionalAttr<I32Attr>:$pe_mask);
  let assemblyFormat = [{
    `ins` `(` $src `,` $peer_tid `:` type($src) `,` type($peer_tid) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

// Each PE materializes exactly one descriptor from its own writer.
def TCorePTO_WriterCore4Op : TCorePTO_Op<"writer_core4", [Pure]> {
  let arguments = (ins TCorePTO_Writer:$writer, StrArrayAttr:$stages, DenseI64ArrayAttr:$cell_offsets);
  let results = (outs TCorePTO_WriteView:$view);
  let assemblyFormat = "$writer attr-dict `:` type($writer) `->` type($view)";
  let hasVerifier = 1;
}

class TCorePTO_UnaryOp<string name> : TCorePTO_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_WriteTile:$dst);
  let assemblyFormat = "`ins` `(` $src `:` type($src) `)` `outs` `(` $dst `:` type($dst) `)` attr-dict";
  let hasVerifier = 1;
}
def TCorePTO_TMovOp : TCorePTO_Op<"tmov", [TCorePTO_MaskedRead, TCorePTO_MaskedWrite, MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_WriteTile:$dst, OptionalAttr<I32Attr>:$pe_mask);
  let assemblyFormat = "`ins` `(` $src `:` type($src) `)` `outs` `(` $dst `:` type($dst) `)` attr-dict";
  let hasVerifier = 1;
}

def TCorePTO_TTriOp : TCorePTO_Op<"ttri", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins TCorePTO_WriteTile:$dst);
  let assemblyFormat = "`outs` `(` $dst `:` type($dst) `)` attr-dict";
  let hasVerifier = 1;
}

def TCorePTO_TPrefetchOp : TCorePTO_Op<"tprefetch", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins TCorePTO_GMView:$src, Variadic<I32>:$dimensions);
  let assemblyFormat = "`ins` `(` $src (`,` $dimensions^)? `:` type($src) `)` attr-dict";
  let hasVerifier = 1;
}

def TCorePTO_IndexedByteRangeOp : TCorePTO_Op<"indexed_byte_range", [Pure]> {
  let arguments = (ins I64:$min, I64:$max);
  let results = (outs TCorePTO_IndexedByteRange:$range);
  let assemblyFormat = "$min `,` $max attr-dict";
  let hasVerifier = 1;
}

// All indexed gather forms write the result tile last in IR.
def TCorePTO_MGatherOp : TCorePTO_Op<"mgather", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_GMView:$src, TCorePTO_ReadTile:$indices,
                       Optional<TCorePTO_IndexedByteRange>:$range, TCorePTO_WriteTile:$dst,
                       OptionalAttr<TCorePTO_TmaPadAttr>:$pad);
  let assemblyFormat = [{
    `ins` `(` $src `,` $indices `:` type($src) `,` type($indices) `)`
    (`range` `(` $range^ `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_IndexedMask : Arg<AnyTypeOf<[TCorePTO_TileBuf, TCorePTO_NumericRead, TCorePTO_ReinterpretView,
                                         TCorePTO_PredicateRef, TCorePTO_PredRead]>,
                              "numeric mask or predicate", [MemRead]>;

def TCorePTO_MGatherMaskOp : TCorePTO_Op<"mgather.mask", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_GMView:$src, TCorePTO_ReadTile:$indices, TCorePTO_IndexedMask:$mask,
                       Optional<TCorePTO_IndexedByteRange>:$range, TCorePTO_WriteTile:$dst,
                       OptionalAttr<TCorePTO_TmaPadAttr>:$pad);
  let assemblyFormat = [{
    `ins` `(` $src `,` $indices `,` $mask `:` type($src) `,` type($indices) `,` type($mask) `)`
    (`range` `(` $range^ `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_MGatherCasOp : TCorePTO_Op<"mgather.cas", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_GMView:$src, TCorePTO_ReadTile:$indices, TCorePTO_ReadTile:$expected,
                       TCorePTO_ReadTile:$replacement,
                       Optional<TCorePTO_IndexedByteRange>:$range, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $indices `,` $expected `,` $replacement `:`
          type($src) `,` type($indices) `,` type($expected) `,` type($replacement) `)`
    (`range` `(` $range^ `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

class TCorePTO_MGatherAtomicOp<string name> : TCorePTO_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_GMView:$src, TCorePTO_ReadTile:$indices, TCorePTO_ReadTile:$value,
                       Optional<TCorePTO_IndexedByteRange>:$range, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $indices `,` $value `:` type($src) `,` type($indices) `,` type($value) `)`
    (`range` `(` $range^ `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}
def TCorePTO_MGatherExchOp : TCorePTO_MGatherAtomicOp<"mgather.exch">;
def TCorePTO_MGatherAddOp : TCorePTO_MGatherAtomicOp<"mgather.add">;
def TCorePTO_MGatherMinOp : TCorePTO_MGatherAtomicOp<"mgather.min">;
def TCorePTO_MGatherMaxOp : TCorePTO_MGatherAtomicOp<"mgather.max">;
def TCorePTO_MGatherAndOp : TCorePTO_MGatherAtomicOp<"mgather.and">;
def TCorePTO_MGatherOrOp : TCorePTO_MGatherAtomicOp<"mgather.or">;
def TCorePTO_MGatherXorOp : TCorePTO_MGatherAtomicOp<"mgather.xor">;
def TCorePTO_MGatherIncOp : TCorePTO_MGatherAtomicOp<"mgather.inc">;
def TCorePTO_MGatherDecOp : TCorePTO_MGatherAtomicOp<"mgather.dec">;

def TCorePTO_MScatterOp : TCorePTO_Op<"mscatter", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_ReadTile:$indices,
                       Optional<TCorePTO_IndexedByteRange>:$range, TCorePTO_GMView:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $indices `:` type($src) `,` type($indices) `)`
    (`range` `(` $range^ `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

def TCorePTO_MScatterMaskOp : TCorePTO_Op<"mscatter.mask", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_ReadTile:$indices, TCorePTO_IndexedMask:$mask,
                       Optional<TCorePTO_IndexedByteRange>:$range, TCorePTO_GMView:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $indices `,` $mask `:` type($src) `,` type($indices) `,` type($mask) `)`
    (`range` `(` $range^ `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

class TCorePTO_MScatterAtomicOp<string name> : TCorePTO_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$indices, TCorePTO_ReadTile:$value,
                       Optional<TCorePTO_IndexedByteRange>:$range, TCorePTO_GMView:$dst);
  let assemblyFormat = [{
    `ins` `(` $indices `,` $value `:` type($indices) `,` type($value) `)`
    (`range` `(` $range^ `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}
def TCorePTO_MScatterAddOp : TCorePTO_MScatterAtomicOp<"mscatter.add">;
def TCorePTO_MScatterMinOp : TCorePTO_MScatterAtomicOp<"mscatter.min">;
def TCorePTO_MScatterMaxOp : TCorePTO_MScatterAtomicOp<"mscatter.max">;
def TCorePTO_MScatterAndOp : TCorePTO_MScatterAtomicOp<"mscatter.and">;
def TCorePTO_MScatterOrOp : TCorePTO_MScatterAtomicOp<"mscatter.or">;
def TCorePTO_MScatterXorOp : TCorePTO_MScatterAtomicOp<"mscatter.xor">;
def TCorePTO_MScatterIncOp : TCorePTO_MScatterAtomicOp<"mscatter.inc">;
def TCorePTO_MScatterDecOp : TCorePTO_MScatterAtomicOp<"mscatter.dec">;

def TCorePTO_MScatterPopcOp : TCorePTO_Op<"mscatter.popc", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$indices,
                       Optional<TCorePTO_IndexedByteRange>:$range, TCorePTO_GMView:$dst);
  let assemblyFormat = [{
    `ins` `(` $indices `:` type($indices) `)` (`range` `(` $range^ `)`)?
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}

class TCorePTO_LocalIndexedOp<string name> : TCorePTO_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, TCorePTO_ReadTile:$indices,
                       TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{
    `ins` `(` $src `,` $indices `:` type($src) `,` type($indices) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict
  }];
  let hasVerifier = 1;
}
def TCorePTO_TGatherOp : TCorePTO_LocalIndexedOp<"tgather">;
def TCorePTO_TScatterOp : TCorePTO_LocalIndexedOp<"tscatter">;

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
  let arguments = (ins AnyTypeOf<[TCorePTO_TileBuf, TCorePTO_NumericRead]>:$source);
  let results = (outs TCorePTO_ReinterpretView:$view);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($view)";
  let hasVerifier = 1;
}
def TCorePTO_TileReaderOp : TCorePTO_Op<"tile_reader", []> {
  let arguments = (ins AnyTypeOf<[TCorePTO_TileBuf, TCorePTO_PredicateRef]>:$source);
  let results = (outs TCorePTO_Reader:$reader);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($reader)";
  let hasVerifier = 1;
}
def TCorePTO_TileWriterOp : TCorePTO_Op<"tile_writer", []> {
  let results = (outs TCorePTO_Writer:$writer);
  let assemblyFormat = "attr-dict `:` type($writer)";
}
class TCorePTO_PartOp<string name, Type ownerType, Type partType> : TCorePTO_Op<name> {
  let arguments = (ins ownerType:$owner, Variadic<I64>:$coords);
  let results = (outs partType:$view);
  let assemblyFormat = "$owner `[` $coords `]` attr-dict `:` type($owner) `->` type($view)";
  let hasVerifier = 1;
}
def TCorePTO_TileReadOp : TCorePTO_PartOp<"tile_read", TCorePTO_Reader, TCorePTO_ReadView>;
def TCorePTO_WriterFirstOp : TCorePTO_PartOp<"writer_first", TCorePTO_Writer, TCorePTO_WriteView>;
def TCorePTO_WriterMiddleOp : TCorePTO_PartOp<"writer_middle", TCorePTO_Writer, TCorePTO_WriteView>;
def TCorePTO_WriterLastOp : TCorePTO_PartOp<"writer_last", TCorePTO_Writer, TCorePTO_WriteView>;
def TCorePTO_WriterSingleOp : TCorePTO_PartOp<"writer_single", TCorePTO_Writer, TCorePTO_WriteView>;
def TCorePTO_WriterFinishOp : TCorePTO_Op<"writer_finish"> {
  let arguments = (ins TCorePTO_Writer:$writer);
  let results = (outs TCorePTO_TileBuf:$tile);
  let assemblyFormat = "$writer attr-dict `:` type($writer) `->` type($tile)";
  let hasVerifier = 1;
}
def TCorePTO_TLeaOp : TCorePTO_Op<"tlea", [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins TCorePTO_ReadTile:$src, I32:$element_bits, TCorePTO_WriteTile:$dst);
  let assemblyFormat = [{`ins` `(` $src `,` $element_bits `:` type($src) `,` type($element_bits) `)`
    `outs` `(` $dst `:` type($dst) `)` attr-dict }];
  let hasVerifier = 1;
}
