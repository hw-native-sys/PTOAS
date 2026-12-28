// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Validate the supported straight-line subset, then construct target-independent EmitC.
#include "PTO/Conversion/TCore/TCoreToEmitC.h"
#include "PTO/IR/TCore/TCoreDialect.h"
#include "PTO/IR/TCore/TCoreMatrix.h"
#include "PTO/Analysis/TCore/TCoreTileRoleAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Target/Cpp/CppEmitter.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

namespace mlir::pto::tcore {

static std::string elementName(Type type)
{
    if (auto integer = dyn_cast<IntegerType>(type)) {
        std::string prefix = integer.isUnsigned() ? "uint" : "int";
        return prefix + std::to_string(integer.getWidth()) + "_t";
    }
    return llvm::TypeSwitch<Type, const char*>(type)
        .Case<Float64Type>([](auto) { return "double"; })
        .Case<FloatTF32Type>([](auto) { return "__tf32"; })
        .Case<HF32Type>([](auto) { return "__hf32"; })
        .Case<F6E3M2Type>([](auto) { return "__fp6_e3m2"; })
        .Case<F6E2M3Type>([](auto) { return "__fp6_e2m3"; })
        .Case<U4x2Type>([](auto) { return "__uint4x2"; })
        .Case<Float32Type>([](auto) { return "float"; })
        .Case<Float16Type>([](auto) { return "__half"; })
        .Case<BFloat16Type>([](auto) { return "__bf16"; })
        .Case<Float8E4M3FNType>([](auto) { return "__fp8_e4m3"; })
        .Case<Float8E5M2Type>([](auto) { return "__fp8_e5m2"; })
        .Case<HiF4x2Type>([](auto) { return "__fp4_hif4x2"; })
        .Case<S4x2Type>([](auto) { return "__int4x2"; })
        .Case<HiF8Type>([](auto) { return "__hif8"; })
        .Case<F8E6M2Type>([](auto) { return "__fp8_e6m2"; })
        .Case<RcpE6M2Type>([](auto) { return "__fp8_rcpe6m2"; })
        .Case<F8E8M0Type>([](auto) { return "__fp8_e8m0"; })
        .Case<F4E2M1x2Type>([](auto) { return "__fp4_e2m1x2"; })
        .Case<F4E1M2x2Type>([](auto) { return "__fp4_e1m2x2"; })
        .Default([](Type) -> const char* { llvm_unreachable("verified TCore element type"); });
}

static StringRef layoutName(TileLayout layout)
{
    switch (layout) {
        case TileLayout::RowMajor:
            return "RowMajor";
        case TileLayout::M16:
            return "CubeM16";
        case TileLayout::M32:
            return "CubeM32";
        case TileLayout::N8:
            return "CubeN8";
    }
    llvm_unreachable("verified TCore layout");
}

static StringRef roleName(TileRole role)
{
    switch (role) {
        case TileRole::Vec:
            return "Vec";
        case TileRole::Left:
            return "Left";
        case TileRole::Right:
            return "Right";
    }
    llvm_unreachable("verified TCore role");
}

static std::string localTileName(TileBufType type, TileRole role)
{
    int64_t rows = type.getRows();
    if (type.getLayout() == TileLayout::N8 && type.getValidRows() == 1) {
        // CubeBias declares the full N8 CELL height, with one valid row.
        constexpr int64_t kN8BitsPerColumn = 128;
        int64_t bitWidth = getElementBitWidth(type.getElementType());
        int64_t cellRows = kN8BitsPerColumn >> llvm::Log2_64(bitWidth);
        rows = std::max(rows, cellRows);
    }
    return "pto::Tile<pto::TileType::" + roleName(role).str() + ", " + elementName(type.getElementType()) + ", " +
           std::to_string(rows) + ", " + std::to_string(type.getCols()) +
           ", pto::BLayout::" + layoutName(type.getLayout()).str() + ", " + std::to_string(type.getValidRows()) + ", " +
           std::to_string(type.getValidCols()) +
           ", pto::SLayout::NoneBox, 512, pto::PadValue::Null, pto::CompactMode::Null>";
}

static std::string tileName(TileBufType type, TileRole role)
{
    auto local = localTileName(type, role);
    return type.getLocation() == TileLocation::Shared ? "pto::SharedTile<" + local + ">" : local;
}

static Type lowerElementType(Type type)
{
    if (type.isF32()) {
        return type;
    }
    return emitc::OpaqueType::get(type.getContext(), elementName(type));
}

static Value call(OpBuilder& b, Location loc, StringRef name, TypeRange results, ValueRange args)
{
    auto op = b.create<emitc::CallOpaqueOp>(loc, results, name, ArrayAttr{}, ArrayAttr{}, args);
    return results.empty() ? Value{} : op.getResult(0);
}

static Value buildGM(OpBuilder& b, Location loc, GMViewType type, Value ptr, Value stride)
{
    std::string shape =
        "pto::Shape<1, 1, 1, " + std::to_string(type.getRows()) + ", " + std::to_string(type.getCols()) + ">";
    std::string strides = "pto::Stride<-1, -1, -1, -1, -1>";
    auto opaque = [&](StringRef text) { return emitc::OpaqueType::get(b.getContext(), text); };
    Value shapeValue = call(b, loc, shape, {opaque(shape)}, {});
    auto i32 = b.getI32Type();
    Value one = b.create<emitc::ConstantOp>(loc, i32, b.getI32IntegerAttr(1));
    // Singleton outer dimensions are never indexed; their strides can be one.
    Value strideValue = call(b, loc, strides, {opaque(strides)}, {one, one, one, stride, one});
    std::string gm = "pto::GlobalTensor<" + elementName(type.getElementType()) + ", " + shape + ", " + strides +
                     ", pto::Layout::ND>";
    return call(b, loc, gm, {opaque(gm)}, {ptr, shapeValue, strideValue});
}

// The pinned weight overload reads only data() and the packed shape/start words.
static Value buildWeightGM(OpBuilder& b, Location loc, WeightViewType weight, Value pointer)
{
    std::string gm = "pto::GlobalTensor<" + elementName(weight.getElementType()) +
                     ", pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>>";
    return call(b, loc, gm, {emitc::OpaqueType::get(b.getContext(), gm)}, {pointer});
}

static StringRef apiName(Operation& op)
{
    return llvm::TypeSwitch<Operation*, StringRef>(&op)
        .Case<TLoadOp>([](auto) { return "TLOAD"; })
        .Case<TStoreOp>([](auto) { return "TSTORE"; })
        .Case<TMovOp>([](auto) { return "TMOV"; })
        .Case<TTriOp>([](auto) { return "TTRI"; })
        .Case<TGatherOp>([](auto) { return "TGATHER"; })
        .Case<TScatterOp>([](auto) { return "TSCATTER"; })
        .Case<MGatherOp>([](auto) { return "MGATHER"; })
        .Case<MGatherMaskOp>([](auto) { return "MGATHER_MASK"; })
        .Case<MScatterOp>([](auto) { return "MSCATTER"; })
        .Case<MScatterMaskOp>([](auto) { return "MSCATTER_MASK"; })
        .Case<TLeaOp>([](auto) { return "TLEA"; })
        .Case<TAddOp>([](auto) { return "TADD"; })
        .Case<TMatmulOp>([](auto) { return "TMATMUL"; })
        .Case<TMatmulAccOp>([](auto) { return "TMATMUL_ACC"; })
        .Case<TMatmulBiasOp>([](auto) { return "TMATMUL_BIAS"; })
        .Case<TMatmulMxOp>([](auto) { return "TMATMUL_MX"; })
        .Case<TMatmulMxAccOp>([](auto) { return "TMATMUL_MX_ACC"; })
        .Case<TMatmulMxBiasOp>([](auto) { return "TMATMUL_MX_BIAS"; })
        .Case<TGemvOp>([](auto) { return "TGEMV"; })
        .Case<TGemvAccOp>([](auto) { return "TGEMV_ACC"; })
        .Case<TGemvBiasOp>([](auto) { return "TGEMV_BIAS"; })
        .Case<TGemvMxOp>([](auto) { return "TGEMV_MX"; })
        .Case<TGemvMxAccOp>([](auto) { return "TGEMV_MX_ACC"; })
        .Case<TGemvMxBiasOp>([](auto) { return "TGEMV_MX_BIAS"; })
        .Case<TPackOp>([](auto) { return "TPACK"; })
        .Case<TUnpackOp>([](auto) { return "TUNPACK"; })
        .Case<TPermuteOp>([](auto) { return "TPERMUTE"; })
        .Case<TShufOp>([](auto) { return "TSHUF"; })
        .Case<TGpr2TOp>([](auto) { return "TGPR2T"; })
        .Case<TExpOp>([](auto) { return "TEXP"; })
        .Case<TRowMaxOp>([](auto) { return "TROWMAX"; })
        .Case<TRowSumOp>([](auto) { return "TROWSUM"; })
        .Case<TRowExpandSubOp>([](auto) { return "TROWEXPANDSUB"; })
        .Case<TRowExpandDivOp>([](auto) { return "TROWEXPANDDIV"; })
        .Case<GMovOp>([](auto) { return "GMOV"; })
        .Default([](Operation*) -> StringRef { llvm_unreachable("verified TCore operation"); });
}

static StringRef atomicMGatherApiName(Operation* op)
{
    return llvm::TypeSwitch<Operation*, StringRef>(op)
        .Case<MGatherCasOp>([](auto) { return "MGATHER_CAS"; })
        .Case<MGatherExchOp>([](auto) { return "MGATHER_EXCH"; })
        .Case<MGatherAddOp>([](auto) { return "MGATHER_ADD"; })
        .Case<MGatherMinOp>([](auto) { return "MGATHER_MIN"; })
        .Case<MGatherMaxOp>([](auto) { return "MGATHER_MAX"; })
        .Case<MGatherAndOp>([](auto) { return "MGATHER_AND"; })
        .Case<MGatherOrOp>([](auto) { return "MGATHER_OR"; })
        .Case<MGatherXorOp>([](auto) { return "MGATHER_XOR"; })
        .Case<MGatherIncOp>([](auto) { return "MGATHER_INC"; })
        .Case<MGatherDecOp>([](auto) { return "MGATHER_DEC"; })
        .Default([](Operation*) { return StringRef{}; });
}

static StringRef atomicMScatterApiName(Operation* op)
{
    return llvm::TypeSwitch<Operation*, StringRef>(op)
        .Case<MScatterAddOp>([](auto) { return "MSCATTER_ADD"; })
        .Case<MScatterMinOp>([](auto) { return "MSCATTER_MIN"; })
        .Case<MScatterMaxOp>([](auto) { return "MSCATTER_MAX"; })
        .Case<MScatterAndOp>([](auto) { return "MSCATTER_AND"; })
        .Case<MScatterOrOp>([](auto) { return "MSCATTER_OR"; })
        .Case<MScatterXorOp>([](auto) { return "MSCATTER_XOR"; })
        .Case<MScatterIncOp>([](auto) { return "MSCATTER_INC"; })
        .Case<MScatterDecOp>([](auto) { return "MSCATTER_DEC"; })
        .Case<MScatterPopcOp>([](auto) { return "MSCATTER_POPC"; })
        .Default([](Operation*) { return StringRef{}; });
}

static bool needsGlobalTensor(Value arg)
{
    return llvm::any_of(arg.getUsers(), [](Operation* user) {
        return !isa<TPrefetchOp>(user) && atomicMGatherApiName(user).empty() && atomicMScatterApiName(user).empty();
    });
}

static Value lowerIndexedDimension(OpBuilder& b, Location loc, int64_t dimension)
{
    auto type = emitc::OpaqueType::get(b.getContext(), "uint32_t");
    auto literal = emitc::OpaqueAttr::get(b.getContext(), std::to_string(dimension) + "u");
    return b.create<emitc::ConstantOp>(loc, type, literal);
}

static void lowerPrefetch(TPrefetchOp op, OpBuilder& b, Value pointer, Value stride, Value cols, Value rows)
{
    auto loc = op.getLoc();
    auto type = op.getSrc().getType();
    auto r = type.getRows();
    auto c = type.getCols();
    cols = cols ? cols : lowerIndexedDimension(b, loc, c);
    rows = rows ? rows : lowerIndexedDimension(b, loc, r);
    std::string params = elementName(type.getElementType()) + ", " + std::to_string(r) + ", " + std::to_string(c) + ">";
    if (r > kMaxTCoreDimension || c > kMaxTCoreDimension || !llvm::isPowerOf2_64(c)) {
        call(b, loc, "ptoas_tcore::prefetchRectangle<" + params, {}, {pointer, stride, cols, rows});
        return;
    }
    std::string bounds = "ptoas_tcore::checkPrefetch<" + std::to_string(r) + ", " + std::to_string(c) + ">";
    call(b, loc, bounds, {}, {stride, cols, rows});
    std::string name = "ptoas_tcore::PrefetchView<" + params;
    Value view = call(b, loc, name, {emitc::OpaqueType::get(b.getContext(), name)}, {pointer, stride});
    call(b, loc, "TPREFETCH", {}, {view, cols, rows});
}

static Value lowerIndexedBase(OpBuilder& b, Location loc, Value pointer)
{
    auto baseType = emitc::OpaqueType::get(b.getContext(), "uint64_t");
    // The indexed RMW API takes the address as a 64-bit integer.
    return call(b, loc, "reinterpret_cast<uint64_t>", {baseType}, {pointer});
}

static void appendAtomicIndexedArgs(OpBuilder& b, Location loc, OperandRange inputs, TileBufType tile,
                                    const llvm::DenseMap<Value, Value>& values, SmallVectorImpl<Value>& args)
{
    bool bounded = isa<IndexedByteRangeType>(inputs.back().getType());
    auto tiles = bounded ? inputs.drop_back() : inputs;
    for (Value input : tiles) {
        args.push_back(values.lookup(input));
    }
    args.push_back(lowerIndexedDimension(b, loc, tile.getValidCols()));
    if (bounded) {
        args.push_back(values.lookup(inputs.back()));
    }
    args.push_back(lowerIndexedDimension(b, loc, tile.getValidRows()));
}

static void lowerAtomicMGather(Operation& op, OpBuilder& b, const llvm::DenseMap<Value, Value>& values,
                               Value pointer, StringRef api)
{
    Location loc = op.getLoc();
    auto operands = op.getOperands();
    auto dst = operands.back();
    auto type = getTileType(dst.getType());
    Value base = lowerIndexedBase(b, loc, pointer);
    SmallVector<Value> args{values.lookup(dst), base};
    appendAtomicIndexedArgs(b, loc, operands.drop_front().drop_back(), type, values, args);
    call(b, loc, api, {}, args);
}

static void lowerAtomicMScatter(Operation& op, OpBuilder& b, const llvm::DenseMap<Value, Value>& values,
                                Value pointer, StringRef api)
{
    Location loc = op.getLoc();
    auto operands = op.getOperands();
    auto indices = getTileType(operands.front().getType());
    SmallVector<Value> args{lowerIndexedBase(b, loc, pointer)};
    appendAtomicIndexedArgs(b, loc, operands.drop_back(), indices, values, args);
    call(b, loc, api, {}, args);
}

static Value lowerConstant(arith::ConstantOp constant, OpBuilder& b)
{
    auto attr = cast<IntegerAttr>(constant.getValue());
    constexpr unsigned kControlBitWidth = 64;
    bool controlWord = attr.getType().isSignlessInteger(kControlBitWidth);
    auto type = controlWord ? emitc::OpaqueType::get(b.getContext(), "uint64_t") : lowerElementType(attr.getType());
    auto literal = controlWord ? std::to_string(attr.getValue().getZExtValue()) + "ULL" : std::to_string(attr.getInt());
    return b.create<emitc::ConstantOp>(constant.getLoc(), type, emitc::OpaqueAttr::get(b.getContext(), literal));
}

static emitc::OpaqueAttr sequenceTileParameter(OpBuilder& b, Value dst)
{
    auto type = cast<emitc::OpaqueType>(dst.getType()).getValue();
    return emitc::OpaqueAttr::get(b.getContext(), "ptoas_tcore::TileTemplateArg<" + type.str() + ">");
}

static void lowerSequence(TCIOp op, OpBuilder& b, Value dst, Value start)
{
    // An i64 constant can also feed a control-word operand. Keep its unsigned
    // bit pattern there, but instantiate TCI with the signed element type.
    if (op.getStart().getType().isSignlessInteger(64) && op.getStart().getDefiningOp<arith::ConstantOp>()) {
        start = call(b, op.getLoc(), "static_cast<int64_t>", {lowerElementType(op.getStart().getType())}, {start});
    }
    auto args = b.getArrayAttr(
        {sequenceTileParameter(b, dst),
         TypeAttr::get(start.getType()), b.getI32IntegerAttr(op.getDescending() ? 1 : 0)});
    b.create<emitc::CallOpaqueOp>(op.getLoc(), TypeRange{}, "TCI", ArrayAttr{}, args, ValueRange{dst, start});
}

static Value callTemplate(OpBuilder& b, Location loc, StringRef name, TypeRange results, ValueRange args,
                          ArrayRef<Attribute> parameters)
{
    auto op = b.create<emitc::CallOpaqueOp>(loc, results, name, ArrayAttr{}, b.getArrayAttr(parameters), args);
    return results.empty() ? Value{} : op.getResult(0);
}

using LoweredValues = llvm::DenseMap<Value, Value>;

static Value lowerByteRange(IndexedByteRangeOp op, OpBuilder& b, Value min, Value max)
{
    auto type = emitc::OpaqueType::get(b.getContext(), "pto::IndexedByteRange");
    auto signed64 = emitc::OpaqueType::get(b.getContext(), "int64_t");
    // Existing i64 control constants lower as uint64_t bit patterns.
    auto signedBound = [&](Value bound) {
        return bound.getType() == signed64 ? bound :
               call(b, op.getLoc(), "static_cast<int64_t>", {signed64}, {bound});
    };
    constexpr llvm::StringLiteral makeRange = "[](int64_t lo, int64_t hi) { return pto::IndexedByteRange{lo, hi}; }";
    return call(b, op.getLoc(), makeRange, {type}, {signedBound(min), signedBound(max)});
}

static std::string padName(TmaPadAttr pad)
{
    std::string mode = stringifyTmaPad(pad.getValue()).str();
    mode.front() = llvm::toUpper(mode.front());
    return "ptoas_tcore::TmaPadValue::" + mode;
}

static void lowerPaddedTransfer(Operation& op, OpBuilder& b, ArrayRef<Value> args, TmaPadAttr pad)
{
    SmallVector<Attribute> params;
    // The call takes GM second. Explicit template types put GM last.
    constexpr unsigned kGm = 1;
    constexpr unsigned kIndex = 2;
    constexpr unsigned kMask = 3;
    auto templateArg = [&](Value value) {
        auto name = cast<emitc::OpaqueType>(value.getType()).getValue();
        return emitc::OpaqueAttr::get(b.getContext(), ("ptoas_tcore::TileTemplateArg<" + name + ">").str());
    };
    params.push_back(templateArg(args.front()));
    params.push_back(templateArg(args[kIndex]));
    if (isa<MGatherMaskOp>(op)) {
        params.push_back(templateArg(args[kMask]));
    }
    params.push_back(TypeAttr::get(args[kGm].getType()));
    params.push_back(emitc::OpaqueAttr::get(b.getContext(), padName(pad)));
    auto dst = op.getOperands().back().getType();
    auto elem = getTileType(dst).getElementType();
    const bool e8Min = isa<F8E8M0Type>(elem) && pad.getValue() == TmaPad::Min;
    const bool fp4 = isa<F4E2M1x2Type>(elem) && (pad.getValue() == TmaPad::Min || pad.getValue() == TmaPad::Max);
    bool repair = e8Min || fp4;
    bool fragment = repair && isa<WriteViewType>(dst);
    if (fragment) {
        // The CPU Writer commits exactly once. Fix padding before the commit.
        b.create<emitc::VerbatimOp>(op.getLoc(), "#ifdef __CPU_SIM");
        auto helper = isa<MGatherMaskOp>(op) ? "ptoas_tcore::gatherMaskedPart<" : "ptoas_tcore::gatherPart<";
        call(b, op.getLoc(), helper + padName(pad) + ">", {}, args);
        b.create<emitc::VerbatimOp>(op.getLoc(), "#else");
    }
    callTemplate(b, op.getLoc(), apiName(op), {}, args, params);
    if (fragment) {
        b.create<emitc::VerbatimOp>(op.getLoc(), "#endif");
    } else if (repair) {
        SmallVector<Value> repairArgs{args.front()};
        if (isa<MGatherMaskOp>(op)) {
            repairArgs.push_back(args[kMask]);
        }
        call(b, op.getLoc(), "ptoas_tcore::fixIndexedPadding<" + padName(pad) + ">", {}, repairArgs);
    }
}

struct LoweredGmArguments {
    LoweredValues pointers;
    LoweredValues strides;
    llvm::DenseSet<Operation*> wordOps;
};

static StringRef fragmentMethod(Operation& op)
{
    return llvm::TypeSwitch<Operation*, StringRef>(&op)
        .Case<TileReadOp>([](auto) { return "read"; })
        .Case<WriterFirstOp>([](auto) { return "first"; })
        .Case<WriterMiddleOp>([](auto) { return "middle"; })
        .Case<WriterLastOp>([](auto) { return "last"; })
        .Case<WriterSingleOp>([](auto) { return "single"; })
        .Default([](auto*) { return StringRef{}; });
}

static std::string fragmentTypeName(Type type, TileRole role)
{
    auto numeric = tileName(getTileType(type), isPredicatePart(type) ? TileRole::Vec : role);
    return isPredicatePart(type) ? "pto::PredicateTile<" + numeric + ">" : numeric;
}

// CPU-SIM advances the local Writer even for masked-off PEs. Reserve a
// disjoint placeholder interval per submission, including dynamic offsets
// interleaved with writer_core4. Only active PEs publish their actual CELLs.
struct WriterPlacement {
    static constexpr unsigned kAllPes = 15;
    unsigned active = kAllPes;
    int64_t inactiveOffset = 0;
};

static WriterPlacement placeWriter(Operation& op, llvm::DenseMap<Value, int64_t>& nextCell)
{
    if (op.getNumResults() != 1 || !isa<WriteViewType>(op.getResult(0).getType())) {
        return {};
    }
    auto view = op.getResult(0);
    auto mask = (*view.getUsers().begin())->getAttrOfType<IntegerAttr>("pe_mask");
    if (!mask || mask.getInt() == WriterPlacement::kAllPes ||
        getTileParentType(view.getType()).getLocation() != TileLocation::Shared) {
        return {};
    }
    constexpr int64_t kCellBytes = 128;
    auto& next = nextCell[op.getOperand(0)];
    WriterPlacement placement{static_cast<unsigned>(mask.getInt()), next};
    next += getFragmentCapacity(view.getType()) / kCellBytes;
    return placement;
}

static bool lowerFragment(Operation& op, OpBuilder& b, LoweredValues& values, const TCoreTileRoleAnalysis& roles,
                          WriterPlacement placement)
{
    if (op.getNumResults() != 1) {
        return false;
    }
    Value result = op.getResult(0);
    auto loc = op.getLoc();
    auto opaque = [&](const std::string& name) { return emitc::OpaqueType::get(b.getContext(), name); };
    if (auto reader = dyn_cast<TileReaderOp>(op)) {
        Value src = values.lookup(reader.getSource());
        auto parent = reader.getSource().getType();
        auto tile = isa<PredicateRefType>(parent) ? fragmentTypeName(parent, TileRole::Vec) :
                                                    cast<emitc::OpaqueType>(src.getType()).getValue().str();
        auto name = "pto::TileReader<" + tile + ">";
        values[result] = call(b, loc, name, {opaque(name)}, {src});
    } else if (auto writer = dyn_cast<TileWriterOp>(op)) {
        auto parent = writer.getWriter().getType().getParent();
        auto name = "pto::TileWriter<" + fragmentTypeName(parent, roles.getRole(result)) + ">";
        values[result] = call(b, loc, name, {opaque(name)}, {});
    } else if (auto finish = dyn_cast<WriterFinishOp>(op)) {
        auto type = opaque(fragmentTypeName(result.getType(), roles.getRole(result)));
        values[result] = call(b, loc, "ptoas_tcore::finish", {type}, {values.lookup(finish.getWriter())});
    } else {
        auto method = fragmentMethod(op);
        if (method.empty()) {
            return false;
        }
        SmallVector<Value> args;
        for (Value value : op.getOperands()) {
            args.push_back(values.lookup(value));
        }
        if (placement.active != WriterPlacement::kAllPes) {
            auto offset = "ptoas_tcore::writerOffset<" + std::to_string(placement.active) + ", " +
                          std::to_string(placement.inactiveOffset) + ">";
            args[1] = call(b, loc, offset, {args[1].getType()}, {args[1]});
        }
        auto owner = cast<emitc::OpaqueType>(args.front().getType()).getValue();
        std::string part = fragmentTypeName(result.getType(), roles.getRole(result));
        std::string callee = "ptoas_tcore::" + method.str() + "<" + part + ">";
        auto type = opaque("decltype(" + callee + "(std::declval<" + owner.str() + "&>(), 0, 0, 0))");
        values[result] = call(b, loc, callee, {type}, args);
    }
    return true;
}

static Attribute weightOrder(OpBuilder& b, WeightLayout layout)
{
    auto spelling = layout == WeightLayout::Ohwi2Nk ? "pto::OHWI2NK" : "pto::OIHW2NK";
    return emitc::OpaqueAttr::get(b.getContext(), spelling);
}

static Value lowerParameterWords(OpBuilder& b, Location loc, StringRef cppType, ValueRange words)
{
    auto type = emitc::OpaqueType::get(b.getContext(), cppType);
    // Brace-initialize aggregates on toolchains without C++20 parenthesized aggregate support.
    auto make = "[](auto... fields) { return " + cppType.str() + "{fields...}; }";
    return call(b, loc, make, {type}, words);
}

static void lowerSharedLoad(TLoadOp op, OpBuilder& b, const LoweredValues& values)
{
    auto dst = values.lookup(op.getDst());
    auto src = values.lookup(op.getSrc());
    auto mask = op.getPeMaskAttr();
    if (auto order = op.getWeightLayoutAttr()) {
        auto words = op.getWeightWords();
        Value params = lowerParameterWords(b, op.getLoc(), "pto::WeightTLOADParams",
                                           {values.lookup(words.front()), values.lookup(words.back())});
        SmallVector<Attribute> args{weightOrder(b, order.getValue())};
        if (mask) {
            args.push_back(mask);
        }
        callTemplate(b, op.getLoc(), "TLOAD", {}, {dst, src, params}, args);
        return;
    }
    callTemplate(b, op.getLoc(), "TLOAD", {}, {dst, src}, {mask});
}

static void lowerMaskedMove(Operation& op, OpBuilder& b, MutableArrayRef<Value> operands)
{
    if (isa<GMovOp>(op)) {
        std::swap(operands[1], operands[2]);
    }
    auto mask = op.getAttrOfType<IntegerAttr>("pe_mask");
    auto templateArgs = mask ? b.getArrayAttr({mask}) : ArrayAttr{};
    b.create<emitc::CallOpaqueOp>(op.getLoc(), TypeRange{}, apiName(op), ArrayAttr{}, templateArgs, operands);
}

static StringRef matrixOption(Operation& op, StringRef name)
{
    auto attr = op.getAttrOfType<StringAttr>(name);
    return attr ? attr.getValue() : "None";
}

static std::string quantExpression(Operation& op, const MatrixOperands& matrix)
{
    StringRef preQuant = matrixOption(op, "pre_quant");
    if (preQuant == "None") {
        return "pto::fixp::keep_acc()";
    }
    std::string mode = "<pto::FixpPreQuantMode::" + preQuant.str() + ">";
    if (!matrix.quant) {
        return "pto::fixp::convert" + mode + "()";
    }
    StringRef factory = isa<TileBufType>(matrix.quant.getType()) ? "vector" : "scalar";
    return "pto::fixp::" + factory.str() + mode + "(quant)";
}

static std::string fixpExpression(Operation& op, const MatrixOperands& matrix)
{
    std::string expr = quantExpression(op, matrix);
    StringRef relu = matrixOption(op, "relu");
    if (relu == "Relu") {
        expr += ".relu()";
    } else if (relu == "LRelu") {
        expr += ".lrelu(activation)";
    } else if (relu == "PRelu") {
        expr += ".prelu(activation)";
    }
    if (matrix.cscale) {
        expr += ".cscale(cscale)";
    }
    if (matrix.rowOut) {
        expr += matrix.rowIn ? ".row_max(rowIn, rowOut)" : ".row_max(rowOut)";
    }
    if (matrix.groupOut) {
        auto n = op.getAttrOfType<IntegerAttr>("group_n").getInt();
        expr += ".template group_max<" + std::to_string(n) + ">(groupOut)";
    }
    for (StringRef method : {"max_abs", "raw_acc", "acc_hint", "transpose_a", "transpose_b"}) {
        if (op.hasAttr(method)) {
            expr += "." + method.str() + "()";
        }
    }
    return expr;
}

static Value lowerMatrixOptions(Operation& op, OpBuilder& b, const MatrixOperands& matrix,
                                const LoweredValues& values, bool required)
{
    std::string expr = fixpExpression(op, matrix);
    if (!required && expr == "pto::fixp::keep_acc()") {
        return {};
    }
    auto inferred = emitc::OpaqueType::get(b.getContext(), "auto");
    SmallVector<Value> args;
    std::string parameters;
    auto bind = [&](Value operand, StringRef name) {
        if (operand) {
            parameters += (args.empty() ? "auto &" : ", auto &") + name.str();
            args.push_back(values.lookup(operand));
        }
    };
    bind(matrix.quant, "quant");
    bind(matrix.activation, "activation");
    bind(matrix.cscale, "cscale");
    bind(matrix.rowIn, "rowIn");
    bind(matrix.rowOut, "rowOut");
    bind(matrix.groupOut, "groupOut");
    if (args.empty()) {
        return b.create<emitc::ConstantOp>(op.getLoc(), inferred, emitc::OpaqueAttr::get(b.getContext(), expr));
    }
    // The options object captures tile references. Keep SSA operands explicit across the fluent C++ calls.
    const std::string factory = "[](" + parameters + ") { return " + expr + "; }";
    return call(b, op.getLoc(), factory, {inferred}, args);
}

static void lowerMatrix(Operation& op, OpBuilder& b, const LoweredValues& values)
{
    MatrixOperands matrix = getMatrixOperands(&op);
    bool oneScale = static_cast<bool>(matrix.scaleA) != static_cast<bool>(matrix.scaleB);
    bool explicitMask = matrix.mx && (oneScale || (matrix.groupM && !matrix.scaleA && !matrix.scaleB));
    Value missing;
    if (explicitMask) {
        // Explicit scale positions disambiguate same-role primary and scale tiles. groupM also needs both slots.
        auto type = emitc::OpaqueType::get(b.getContext(), "pto::fixp::NoOperand");
        missing = b.create<emitc::VariableOp>(op.getLoc(), type, emitc::OpaqueAttr::get(b.getContext(), ""));
    }
    SmallVector<Value> args{values.lookup(matrix.dst)};
    auto append = [&](Value value, Value fallback = {}) {
        if (value || fallback) {
            args.push_back(value ? values.lookup(value) : fallback);
        }
    };
    append(matrix.acc);
    append(matrix.gemv ? matrix.rhs : matrix.lhs);
    append(matrix.gemv ? matrix.scaleB : matrix.scaleA, missing);
    append(matrix.gemv ? matrix.lhs : matrix.rhs);
    append(matrix.gemv ? matrix.scaleA : matrix.scaleB, missing);
    append(matrix.bias);
    if (Value options = lowerMatrixOptions(op, b, matrix, values, explicitMask)) {
        args.push_back(options);
    }
    append(matrix.groupM);
    if (explicitMask) {
        callTemplate(b, op.getLoc(), apiName(op), {}, args, {op.getAttrOfType<IntegerAttr>("scale_mask")});
    } else {
        call(b, op.getLoc(), apiName(op), {}, args);
    }
}

static bool lowerTransferOperation(Operation& op, OpBuilder& b, LoweredValues& values,
                                   const TCoreTileRoleAnalysis& roles)
{
    // No producer participates. Skip binding even a borrowed Local input:
    // it may legally be uninitialized and the SDK rejects TMOV<0> to Shared.
    if (auto move = dyn_cast<TMovOp>(op); move && move.getPeMask() == 0 &&
        getTileType(move.getDst().getType()).getLocation() == TileLocation::Shared) {
        return true;
    }
    if (auto load = dyn_cast<TLoadSharedOp>(op)) {
        auto tile = load.getTile();
        auto shape = localTileName(tile.getType(), roles.getRole(tile));
        auto result = emitc::OpaqueType::get(b.getContext(), "pto::SharedTile<" + shape + ">");
        auto parameter = emitc::OpaqueAttr::get(b.getContext(), shape);
        values[tile] = callTemplate(b, op.getLoc(), "TLOAD", result, {values.lookup(load.getSrc())},
                                    {parameter, load.getPeMaskAttr()});
        return true;
    }
    auto load = dyn_cast<TLoadOp>(op);
    if (load && getTileParentType(load.getDst().getType()).getLocation() == TileLocation::Shared) {
        lowerSharedLoad(load, b, values);
    } else if (auto store = dyn_cast<TStoreOp>(op); store && store.getPeMaskAttr()) {
        callTemplate(b, op.getLoc(), "TSTORE", {},
                     {values.lookup(store.getDst()), values.lookup(store.getSrc())}, {store.getPeMaskAttr()});
    } else {
        return false;
    }
    return true;
}

static Value lowerCore4Writer(WriterCore4Op op, OpBuilder& b, Value writer, WriterPlacement placement)
{
    // The selected branch constructs the only descriptor submitted by this PE.
    std::string callee = "[](auto& writer) { switch (ptoas_tcore::corePe()) { ";
    auto part = tileName(getTileType(op.getView().getType()), TileRole::Vec);
    auto offsets = op.getCellOffsets();
    constexpr unsigned kFirstPe = 8;
    // Verification guarantees a stable, non-empty mask. Mirror the first
    // active PE's stage so inactive writers cannot close prematurely.
    unsigned first = llvm::countl_zero(placement.active) - llvm::countl_zero(kFirstPe);
    for (unsigned index = 0; index < offsets.size(); ++index) {
        bool active = placement.active & (kFirstPe >> index);
        auto stage = op.getStages()[active ? index : first];
        callee += index + 1 == offsets.size() ? "default: " : "case " + std::to_string(index) + ": ";
        callee += "return writer.template " + cast<StringAttr>(stage).getValue().str() + "<" + part + ">(" +
                  std::to_string(active ? offsets[index] : placement.inactiveOffset) + "); ";
    }
    callee += "} }";
    auto result = emitc::OpaqueType::get(b.getContext(), "auto");
    return call(b, op.getLoc(), callee, {result}, {writer});
}

static bool lowerAdvancedOperation(Operation& op, OpBuilder& b, const LoweredValues& values)
{
    if (isMatrixOp(&op)) {
        lowerMatrix(op, b, values);
        return true;
    }
    return false;
}

static bool lowerRawGmOperation(Operation& op, OpBuilder& b, const LoweredValues& values,
                                const LoweredGmArguments& gm)
{
    if (auto prefetch = dyn_cast<TPrefetchOp>(op)) {
        auto src = prefetch.getSrc();
        auto dims = prefetch.getDimensions();
        Value cols = dims.empty() ? Value{} : values.lookup(dims.front());
        Value rows = dims.empty() ? Value{} : values.lookup(dims.back());
        lowerPrefetch(prefetch, b, gm.pointers.lookup(src), gm.strides.lookup(src), cols, rows);
        return true;
    }
    if (StringRef api = atomicMGatherApiName(&op); !api.empty()) {
        lowerAtomicMGather(op, b, values, gm.pointers.lookup(op.getOperands().front()), api);
        return true;
    }
    if (StringRef api = atomicMScatterApiName(&op); !api.empty()) {
        lowerAtomicMScatter(op, b, values, gm.pointers.lookup(op.getOperands().back()), api);
        return true;
    }
    return false;
}

static void checkDynamicSelection(Operation& op, OpBuilder& b, const LoweredValues& values)
{
    auto tail = [](Value src) { return std::to_string(getLastWordBytes(getTileType(src.getType()))); };
    if (auto pack = dyn_cast<TPackOp>(op)) {
        if (!pack.getControl().getDefiningOp<arith::ConstantOp>()) {
            std::string check = "ptoas_tcore::checkPack<" + tail(pack.getSrc0()) + ", " + tail(pack.getSrc1()) + ">";
            call(b, op.getLoc(), check, {}, {values.lookup(pack.getControl())});
        }
    } else if (auto unpack = dyn_cast<TUnpackOp>(op)) {
        if (!unpack.getControl().getDefiningOp<arith::ConstantOp>()) {
            std::string check = "ptoas_tcore::checkUnpack<" + tail(unpack.getSrc()) + ">";
            call(b, op.getLoc(), check, {}, {values.lookup(unpack.getControl())});
        }
    }
}

static Value lowerReadOperand(Value input, Value lowered, const TCoreTileRoleAnalysis& roles, OpBuilder& b,
                              Location loc)
{
    if (!isa<ReinterpretViewType>(input.getType())) {
        return lowered;
    }
    auto name = tileName(getTileType(input.getType()), roles.getRole(input));
    auto callee = "ptoas_tcore::readView<" + name + ">";
    auto view = cast<emitc::OpaqueType>(lowered.getType()).getValue();
    auto result = emitc::OpaqueType::get(
        b.getContext(), "decltype(" + callee + "(std::declval<" + view.str() + "&>()))");
    return call(b, loc, callee, {result}, {lowered});
}

// A 64-bit M32 element consists of two consecutive U32 CELLs. The pinned
// SDK only accepts <=32-bit operands here. The CPU shuffle also needs to
// consume an independent row selector for each word, not one per element.
static bool lowerWordRearrangement(Operation& op, OpBuilder& b, SmallVectorImpl<Value>& args, bool wordMode)
{
    Value dst = args.front();
    bool split = false;
    for (unsigned i = 0; i < args.size(); ++i) {
        auto tile = getTileType(op.getOperand(i ? i - 1 : args.size() - 1).getType());
        if (!tile || getElementBitWidth(tile.getElementType()) != 64) {
            continue;
        }
        if (!split && !wordMode) {
            // A typed B64 consumer of this register needs native B64 support.
            // Do not hand a U32 descriptor to an arithmetic operation.
            b.create<emitc::VerbatimOp>(op.getLoc(), "#ifdef PTOAS_TCORE_DEVICE");
            call(b, op.getLoc(), apiName(op), {}, args);
            b.create<emitc::VerbatimOp>(op.getLoc(), "#else");
        }
        split = true;
        auto words = "pto::VecTileM32<uint32_t, 32, " + std::to_string(2 * tile.getCols()) + ", " +
                     std::to_string(tile.getValidRows()) + ", " + std::to_string(2 * tile.getValidCols()) + ">";
        auto type = emitc::OpaqueType::get(b.getContext(), words);
        Value tmp = b.create<emitc::VariableOp>(op.getLoc(), type, emitc::OpaqueAttr::get(b.getContext(), ""));
        if (i != 0) {
            call(b, op.getLoc(), "ptoas_tcore::copyStorage", {}, {tmp, args[i]});
        }
        args[i] = tmp;
    }
    if (!split) {
        return false;
    }
    call(b, op.getLoc(), apiName(op), {}, args);
    if (dst != args.front()) {
        call(b, op.getLoc(), "ptoas_tcore::copyStorage", {}, {dst, args.front()});
    }
    if (!wordMode) {
        b.create<emitc::VerbatimOp>(op.getLoc(), "#endif");
    }
    return true;
}

static bool isDoubleWordTile(Value value)
{
    auto tile = getTileType(value.getType());
    return tile && tile.getLayout() == TileLayout::M32 && getElementBitWidth(tile.getElementType()) == 64;
}

static bool isFragmentOperand(Value value)
{
    if (auto view = value.getDefiningOp<ReinterpretTileOp>()) {
        value = view.getSource();
    }
    return isa<ReadViewType, WriteViewType>(value.getType());
}

static llvm::DenseSet<Operation*> selectWordOperations(llvm::EquivalenceClasses<Operation*>& groups,
                                                       const llvm::DenseSet<Operation*>& accesses)
{
    llvm::DenseSet<Operation*> rearranged;
    llvm::DenseSet<Operation*> typed;
    llvm::DenseSet<Operation*> result;
    for (auto* op : accesses) {
        auto* group = groups.getLeaderValue(op);
        // Keep fragment descriptors intact. Replacing a view by its backing
        // tile loses the CELL offset and the Part geometry.
        if (llvm::any_of(op->getOperands(), isFragmentOperand)) {
            typed.insert(group);
        }
        if (isa<TPackOp, TUnpackOp, TPermuteOp, TShufOp>(op)) {
            rearranged.insert(group);
        } else if (auto move = dyn_cast<TMovOp>(op)) {
            // Shared ND -> Local CUBE may omit the default all-PE mask.
            if (!isDoubleWordTile(move.getSrc()) || !isDoubleWordTile(move.getDst())) {
                typed.insert(group);
            }
        } else if (!isa<TLoadOp, TStoreOp>(op)) {
            typed.insert(group);
        }
    }
    for (auto* op : accesses) {
        auto* group = groups.getLeaderValue(op);
        if (rearranged.contains(group) && !typed.contains(group)) {
            result.insert(op);
        }
    }
    return result;
}

static bool accessesDoubleWordTile(Operation& op)
{
    return !isa<ReinterpretTileOp>(op) && llvm::any_of(op.getOperands(), isDoubleWordTile);
}

// TLOAD sets the register descriptor. Use U32 throughout a raw-word chain,
// including copies and borrowed views. A write starts a new lifetime, so an
// earlier arithmetic use of the same allocation keeps its B64 descriptor.
static llvm::DenseSet<Operation*> findWordOperations(func::FuncOp source)
{
    llvm::EquivalenceClasses<Operation*> groups;
    llvm::DenseMap<Value, Operation*> definition;
    llvm::DenseSet<Operation*> accesses;
    for (auto& op : source.getBody().front()) {
        auto access = dyn_cast<MemoryEffectOpInterface>(&op);
        if (!access || !accessesDoubleWordTile(op)) {
            continue;
        }
        auto mask = op.getAttrOfType<IntegerAttr>("pe_mask");
        if (mask && mask.getInt() == 0) {
            continue;
        }
        constexpr int64_t kAllPes = 0xf;
        bool partial = op.hasTrait<OpTrait::TCoreMaskedWrite>() && mask && mask.getInt() != kAllPes;
        groups.insert(&op);
        accesses.insert(&op);
        SmallVector<MemoryEffects::EffectInstance> effects;
        access.getEffects(effects);
        for (const auto& effect : effects) {
            auto v = effect.getValue();
            if (v && isa<MemoryEffects::Read>(effect.getEffect()) && isDoubleWordTile(v)) {
                if (auto* writer = definition.lookup(getTileBacking(v))) {
                    groups.unionSets(writer, &op);
                }
            }
        }
        for (const auto& effect : effects) {
            auto v = effect.getValue();
            if (v && isa<MemoryEffects::Write>(effect.getEffect()) && isDoubleWordTile(v)) {
                // On unselected PEs the previous register descriptor survives.
                if (auto* previous = definition.lookup(getTileBacking(v)); partial && previous) {
                    groups.unionSets(previous, &op);
                }
                definition[getTileBacking(v)] = &op;
            }
        }
    }
    return selectWordOperations(groups, accesses);
}

static bool lowerCubeOperation(Operation& op, OpBuilder& b, SmallVectorImpl<Value>& args, bool wordMode)
{
    auto loc = op.getLoc();
    if (auto load = dyn_cast<TLoadOp>(op); load && wordMode) {
        auto pad = load.getPadAttr();
        auto callee = pad ? "ptoas_tcore::loadWords<" + padName(pad) + ">" : "ptoas_tcore::loadWords";
        call(b, loc, callee, {}, args);
        return true;
    }
    if (wordMode && isa<TStoreOp>(op)) {
        call(b, loc, "ptoas_tcore::storeWords", {}, args);
        return true;
    }
    if (auto load = dyn_cast<TLoadOp>(op); load && load.getPadAttr()) {
        call(b, loc, "ptoas_tcore::loadCube<" + padName(load.getPadAttr()) + ">", {}, args);
        return true;
    }
    if (isa<TShufOp>(op)) {
        auto word = args.back();
        args.back() = call(b, loc, "ptoas_tcore::shuffleControl", {word.getType()}, {word});
    }
    if (auto move = dyn_cast<TMovOp>(op)) {
        if (wordMode) {
            return lowerWordRearrangement(op, b, args, wordMode);
        }
        auto dst = getTileType(move.getDst().getType());
        auto src = getTileType(move.getSrc().getType());
        if (src == dst && dst.getLayout() != TileLayout::RowMajor && hasPartialCell(dst)) {
            if (isa<WriteViewType>(move.getDst().getType())) {
                call(b, loc, "ptoas_tcore::movePart", {}, args);
            } else {
                call(b, loc, "TMOV", {}, args);
                call(b, loc, "ptoas_tcore::copyCellTail", {}, args);
            }
            return true;
        }
    }
    return isa<TPackOp, TUnpackOp, TPermuteOp, TShufOp>(op) && lowerWordRearrangement(op, b, args, wordMode);
}

static void lowerReinterpretView(ReinterpretTileOp view, OpBuilder& b, LoweredValues& values,
                                 const LoweredGmArguments& gm)
{
    // Taking the address of a B64 view can spill a raw U32 register as B64.
    // Word-only consumers borrow the backing storage directly at the use.
    if (isDoubleWordTile(view.getView()) && llvm::all_of(view.getView().getUsers(), [&gm](Operation* user) {
            return gm.wordOps.contains(user);
        })) {
        return;
    }
    auto source = values.lookup(view.getSource());
    auto sourceName = cast<emitc::OpaqueType>(source.getType()).getValue();
    std::string callee = "pto::reinterpret_tile<" + elementName(view.getView().getType().getElementType()) + ">";
    auto type = emitc::OpaqueType::get(
        b.getContext(), "decltype(" + callee + "(std::declval<" + sourceName.str() + "&>()))");
    values[view.getView()] = call(b, view.getLoc(), callee, {type}, {source});
}

static void lowerTileCall(Operation& op, OpBuilder& b, LoweredValues& values, bool wordMode,
                          const TCoreTileRoleAnalysis& roles)
{
    checkDynamicSelection(op, b, values);
    // TCore IR is destination-last; the public C++ API is destination-first.
    SmallVector<Value> args{values.lookup(op.getOperands().back())};
    for (Value input : op.getOperands().drop_back()) {
        if (wordMode && isDoubleWordTile(input)) {
            input = getTileBacking(input);
        }
        args.push_back(lowerReadOperand(input, values.lookup(input), roles, b, op.getLoc()));
    }
    if (lowerCubeOperation(op, b, args, wordMode)) {
        return;
    }
    if (auto pad = op.getAttrOfType<TmaPadAttr>("pad")) {
        lowerPaddedTransfer(op, b, args, pad);
        return;
    }
    if (auto sequence = dyn_cast<TCIOp>(op)) {
        lowerSequence(sequence, b, args[0], args[1]);
        return;
    }
    bool maskedMove = isa<GMovOp>(op) || (isa<TMovOp>(op) && op.hasAttr("pe_mask"));
    if (maskedMove) {
        lowerMaskedMove(op, b, args);
        return;
    }
    call(b, op.getLoc(), apiName(op), {}, args);
}

static void lowerOperation(Operation& op, OpBuilder& b, LoweredValues& values, const LoweredGmArguments& gm,
                           const TCoreTileRoleAnalysis& roles, WriterPlacement placement)
{
    if (auto view = dyn_cast<ReinterpretTileOp>(op)) {
        lowerReinterpretView(view, b, values, gm);
        return;
    }
    if (auto descriptor = dyn_cast<WriterCore4Op>(op)) {
        Value writer = values.lookup(descriptor.getWriter());
        values[descriptor.getView()] = lowerCore4Writer(descriptor, b, writer, placement);
        return;
    }
    if (lowerFragment(op, b, values, roles, placement)) {
        return;
    }
    if (auto alloc = dyn_cast<AllocTileOp>(op)) {
        auto tileType = cast<TileBufType>(alloc.getTile().getType());
        auto type = emitc::OpaqueType::get(b.getContext(), tileName(tileType, roles.getRole(alloc.getTile())));
        values[alloc.getTile()] = b.create<emitc::VariableOp>(op.getLoc(), type,
                                                          emitc::OpaqueAttr::get(b.getContext(), ""));
        return;
    }
    if (auto range = dyn_cast<IndexedByteRangeOp>(op)) {
        Value low = values.lookup(range.getMin());
        values[range.getRange()] = lowerByteRange(range, b, low, values.lookup(range.getMax()));
        return;
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        values[constant.getResult()] = lowerConstant(constant, b);
        return;
    }
    if (isa<func::ReturnOp>(op)) {
        b.create<emitc::ReturnOp>(op.getLoc(), Value{});
        return;
    }
    bool lowered = lowerRawGmOperation(op, b, values, gm) ||
                   lowerAdvancedOperation(op, b, values) ||
                   lowerTransferOperation(op, b, values, roles);
    if (lowered) {
        return;
    }
    lowerTileCall(op, b, values, gm.wordOps.contains(&op), roles);
}

static void lowerFunction(func::FuncOp source, OpBuilder& b, const TCoreTileRoleAnalysis& roles)
{
    Location loc = source.getLoc();
    SmallVector<Type> arguments;
    for (Type type : source.getArgumentTypes()) {
        if (auto gm = dyn_cast<GMViewType>(type)) {
            arguments.push_back(emitc::PointerType::get(lowerElementType(gm.getElementType())));
            arguments.push_back(b.getI32Type());
        } else if (isa<PredicateRefType>(type)) {
            auto name = "const " + fragmentTypeName(type, TileRole::Vec) + "&";
            arguments.push_back(emitc::OpaqueType::get(b.getContext(), name));
        } else if (auto weight = dyn_cast<WeightViewType>(type)) {
            arguments.push_back(emitc::PointerType::get(lowerElementType(weight.getElementType())));
        } else {
            arguments.push_back(lowerElementType(type));
        }
    }
    auto func = b.create<emitc::FuncOp>(loc, source.getName(), b.getFunctionType(arguments, {}));
    func.setSpecifiersAttr(b.getStrArrayAttr({"extern \"C\""}));
    Block* body = func.addEntryBlock();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(body);
    LoweredValues values;
    LoweredGmArguments gmArguments;
    gmArguments.wordOps = findWordOperations(source);
    unsigned argIndex = 0;
    for (Value arg : source.getArguments()) {
        Value lowered = body->getArgument(argIndex++);
        if (auto gm = dyn_cast<GMViewType>(arg.getType())) {
            Value stride = body->getArgument(argIndex++);
            gmArguments.pointers[arg] = lowered;
            gmArguments.strides[arg] = stride;
            // Check all rectangular transfers before the first memory operation.
            if (llvm::any_of(arg.getUsers(), [](Operation* user) {
                    return isa<TLoadOp, TLoadSharedOp, TStoreOp>(user);
                })) {
                call(b, loc, "ptoas_tcore::checkStride<" + std::to_string(gm.getCols()) + ">", {}, {stride});
            }
            if (needsGlobalTensor(arg)) {
                values[arg] = buildGM(b, loc, gm, lowered, stride);
            }
        } else if (auto weight = dyn_cast<WeightViewType>(arg.getType())) {
            values[arg] = buildWeightGM(b, loc, weight, lowered);
        } else {
            values[arg] = lowered;
        }
    }
    llvm::DenseMap<Value, int64_t> nextCell;
    for (Operation& op : source.getBody().front()) {
        lowerOperation(op, b, values, gmArguments, roles, placeWriter(op, nextCell));
    }
}

static constexpr char kArgumentChecks[] = R"cpp(
#ifndef PTOAS_TCORE_ARGUMENT_CHECKS_DEFINED
#define PTOAS_TCORE_ARGUMENT_CHECKS_DEFINED
#if defined(__CPU_SIM) && defined(__cpp_exceptions)
#include <stdexcept>
#endif
namespace ptoas_tcore {
inline void require(bool ok, const char* message) {
    if (!ok) {
#if defined(__CPU_SIM) && defined(__cpp_exceptions)
        throw std::invalid_argument(message);
#else
        (void)message;
        __builtin_trap();
#endif
    }
}
template <int Cols>
void checkStride(int stride) {
    require(stride >= Cols, "GM row stride is smaller than the logical column count");
}
template <unsigned LeftBytes, unsigned RightBytes>
void checkPack(uint64_t word) {
    unsigned left = word & 255;
    unsigned right = (word >> 8) & 255;
    require((word >> 32) == 0 && left && right && left + right <= 4, "invalid TPACK byte selection");
    require(left <= LeftBytes && right <= RightBytes, "TPACK prefix extends beyond the valid source bytes");
}
template <unsigned Bytes>
void checkUnpack(uint64_t word) {
    unsigned offset = word & 255;
    unsigned count = (word >> 8) & 255;
    require((word >> 32) == 0 && count && offset + count <= 4, "invalid TUNPACK byte selection");
    require(offset + count <= Bytes, "TUNPACK selection extends beyond the valid source bytes");
}
} // namespace ptoas_tcore
#endif
)cpp";

// Keep compatibility with the pinned CPU-SIM and device SDK local to EmitC.
// Neither backend needs a separate IR op for explicit padding or 64-bit shuffles.
static constexpr char kCubeSupport[] = R"cpp(
#ifndef PTOAS_TCORE_CUBE_SUPPORT_DEFINED
#define PTOAS_TCORE_CUBE_SUPPORT_DEFINED
#ifndef PTOAS_TCORE_DEVICE
#include <cstring>
#endif
namespace ptoas_tcore {
namespace pad {
using namespace pto;
using Value = TmaPadValue;
}
using TmaPadValue = pad::Value;
template <TmaPadValue Pad, class D, class G>
void loadCube(D& dst, G& src) {
    if constexpr (requires { TLOAD<Pad>(dst, src); }) {
        TLOAD<Pad>(dst, src);
    } else {
#ifdef __CPU_SIM
        // PTO-ISA !2202 has the padding implementation but no public overload.
        // Negative infinity converts to NaN in E8M0. Its minimum is raw 0.
        using T = typename D::DType;
        constexpr auto mode = std::is_same_v<T, __fp8_e8m0> && Pad == TmaPadValue::Min
                                  ? TmaPadValue::Zero : Pad;
        cpu::output(dst, [&](auto& out) {
            cpu::load<15, static_cast<int>(mode)>(out, src);
            if constexpr (std::is_same_v<T, __fp4_e2m1x2> &&
                          (Pad == TmaPadValue::Min || Pad == TmaPadValue::Max)) {
                // Saturating E2M1 conversion of infinity produces +/-4.
                // Padding instead uses the representable extremes +/-6.
                constexpr unsigned fill = Pad == TmaPadValue::Max ? 0x7 : 0xf;
                for (int r = 0; r < D::PhysicalRows; ++r)
                    for (int c = r < out.GetValidRow() ? out.GetValidCol() : 0; c < D::PhysicalCols; ++c)
                        cpu::writeBits(out, r, c, fill);
            }
        });
#else
        TLOAD_CUBE<Pad>(dst, src);
#endif
    }
}
// Bind a new view of the same physical CELLs. A byte copy also preserves
// indeterminate padding without interpreting those bytes as typed values.
template <class D, class S>
void copyStorage(D& dst, S& src) {
#ifdef __CPU_SIM
    static_assert(D::LogicalTileBytes == S::LogicalTileBytes);
    cpu::output(dst, [&](auto& out) {
        const auto& input = src;
        std::memcpy(cpu::bytes(out), cpu::bytes(input), S::LogicalTileBytes);
    });
#else
    static_assert(sizeof(dst.data()) == sizeof(src.data()));
#ifdef PTOAS_TCORE_DEVICE
    dst.data() = src.data();
#else
    std::memcpy(&dst.data(), &src.data(), sizeof(dst.data()));
#endif
#endif
}
#ifdef PTOAS_TCORE_DEVICE
// Keep the external B64 pointer ABI and byte pitch, including padded strides.
template <class G>
struct WordGM {
    using DType = uint32_t;
    G& gm;
    auto data() const { return reinterpret_cast<uint32_t*>(gm.data()); }
    size_t GetStrideBytes(int dim) const { return gm.GetStrideBytes(dim); }
};
template <class T>
using WordTile = pto::VecTileM32<uint32_t, 32, 2 * T::Cols, T::ValidRow, 2 * T::ValidCol>;
} // namespace ptoas_tcore
template <class G>
struct pto::is_global<ptoas_tcore::WordGM<G>> : pto::is_global<G> {};
namespace ptoas_tcore {
#endif
template <TmaPadValue Pad = TmaPadValue::Zero, class D, class G>
void loadWords(D& dst, G& src) {
#ifdef PTOAS_TCORE_DEVICE
    WordTile<D> words;
    WordGM<G> gm{src};
    // Each B64 value fills a complete pair of M32 CELLs on its active row.
    loadCube<Pad>(words, gm);
    copyStorage(dst, words);
#else
    loadCube<Pad>(dst, src);
#endif
}
template <class G, class S>
void storeWords(G& dst, S& src) {
#ifdef PTOAS_TCORE_DEVICE
    WordTile<S> words;
    copyStorage(words, src);
    WordGM<G> gm{dst};
    TSTORE(gm, words);
#else
    if constexpr (std::is_same_v<typename G::DType, typename S::DType>) {
        TSTORE(dst, src);
    } else {
        auto view = pto::reinterpret_tile<typename G::DType>(src);
        TSTORE(dst, view);
    }
#endif
}
template <class D, class S>
auto readView(S& src) {
#ifdef PTOAS_TCORE_DEVICE
    // Older device overloads expect a concrete Tile. Bind it at the use
    // site so intervening writes to the borrowed allocation remain visible.
    D tile;
    copyStorage(tile, src);
    return tile;
#else
    return src;
#endif
}
template <class D, class S>
void copyCellTail(D& dst, S& src) {
#ifdef __CPU_SIM
    // The pinned TMOV copies valid elements only. Do not overwrite its payload.
    constexpr int width = (1024 / D::PhysicalRows) / D::CubeElementBits;
    const int end = (dst.GetValidCol() + width - 1) / width * width;
    for (int r = 0; r < dst.GetValidRow(); ++r)
        for (int c = dst.GetValidCol(); c < end; ++c)
            cpu::writeBits(dst, r, c, cpu::readBits(src, r, c));
#else
    (void)dst;
    (void)src;
#endif
}
template <class D, class S>
void movePart(D& dst, S& src) {
#ifdef __CPU_SIM
    cpu::output(dst, [&](auto& out) {
        cpu::copy(out, src);
        copyCellTail(out, src);
    });
#else
    TMOV(dst, src);
#endif
}
// The pinned CPU gather converts infinities instead of using the finite
// extrema for E8M0 Min and E2M1 Min/Max. Active payloads must stay bit-exact.
template <TmaPadValue Pad, class D, class... Mask>
void fixIndexedPadding(D& dst, Mask&... mask) {
#ifdef __CPU_SIM
    constexpr bool packed = std::is_same_v<typename D::DType, __fp4_e2m1x2>;
    constexpr unsigned pair = packed ? 2 : 1;
    constexpr unsigned fill = !packed ? 0 : (Pad == TmaPadValue::Max ? 0x7 : 0xf);
    for (int r = 0; r < D::PhysicalRows; ++r) {
        for (int c = 0; c < D::PhysicalCols; ++c) {
            if (r >= dst.GetValidRow() || c >= dst.GetValidCol() ||
                !(cpu::indexedMaskActive(mask, r, c / pair) && ...))
                cpu::writeBits(dst, r, c, fill);
        }
    }
#else
    (void)dst;
    ((void)mask, ...);
#endif
}
#ifdef __CPU_SIM
template <TmaPadValue Pad, class D, class G, class I, class M>
void gatherMaskedPart(D& dst, G& src, I& index, M& mask,
                      pto::IndexedByteRange range = cpu::unboundedRange) {
    cpu::output(dst, [&](auto& out) {
        cpu::memoryGather<int(Pad)>(out, src, index, mask, range);
        fixIndexedPadding<Pad>(out, mask);
    });
}
template <TmaPadValue Pad, class D, class G, class I>
void gatherPart(D& dst, G& src, I& index,
                pto::IndexedByteRange range = cpu::unboundedRange) {
    cpu::output(dst, [&](auto& out) {
        cpu::memoryGather<int(Pad)>(out, src, index, cpu::noOperand, range);
        fixIndexedPadding<Pad>(out);
    });
}
#endif
inline uint64_t shuffleControl(uint64_t word) {
    require((word >> 32) == 0, "reserved TSHUF control");
    return word & 0x00ffffffULL;
}
} // namespace ptoas_tcore
#endif
)cpp";

// The pinned TPREFETCH reads View::Cols for LB2 and GetStrideBytes for B.IOR.
static constexpr char kPrefetchSupport[] = R"cpp(
#ifndef PTOAS_TCORE_PREFETCH_VIEW_DEFINED
#define PTOAS_TCORE_PREFETCH_VIEW_DEFINED
namespace ptoas_tcore {
template <typename T, int Rows, int Width>
using PrefetchTensor = pto::GlobalTensor<T, pto::Shape<1, 1, 1, Rows, Width>, pto::Stride<1, 1, 1, pto::DYNAMIC, 1>>;
template <typename T, int Rows, int Width>
struct PrefetchView : PrefetchTensor<T, Rows, Width> {
    using Base = PrefetchTensor<T, Rows, Width>;
    static constexpr int Cols = Width;
    PrefetchView(T* pointer, int stride) : Base(pointer, {}, typename Base::Stride(stride)) {}
};
} // namespace ptoas_tcore

#ifdef PTOAS_TCORE_DEVICE
// The device API recognizes GM views through is_global rather than their members.
template <typename T, int Rows, int Width>
struct pto::is_global<ptoas_tcore::PrefetchView<T, Rows, Width>>
    : pto::is_global<ptoas_tcore::PrefetchTensor<T, Rows, Width>> {};
#endif

namespace ptoas_tcore {
constexpr unsigned kPrefetchWidth = 1u << 15;
constexpr unsigned kPrefetchHeight = UINT16_MAX;
template <unsigned Width, typename T>
void prefetchColumns(T* ptr, int stride, unsigned physical, unsigned cols, unsigned rows) {
    while (physical >= Width && cols != 0) {
        PrefetchView<T, kPrefetchHeight, Width> part(ptr, stride);
        unsigned count = cols < Width ? cols : Width;
        TPREFETCH(part, count, rows);
        cols -= count;
        physical -= Width;
        if (cols) {
            ptr += Width;
        }
    }
    if constexpr (Width > 1) {
        if (cols) {
            prefetchColumns<Width / 2>(ptr, stride, physical, cols, rows);
        }
    }
}
template <unsigned Rows, unsigned Cols>
void checkPrefetch(int stride, unsigned cols, unsigned rows) {
    require(cols && rows && cols <= Cols && rows <= Rows && stride > 0 && static_cast<unsigned>(stride) >= cols,
            "invalid prefetch rectangle or row stride");
}
template <typename T, unsigned Rows, unsigned Cols>
void prefetchRectangle(T* ptr, int stride, unsigned cols, unsigned rows) {
    checkPrefetch<Rows, Cols>(stride, cols, rows);
    for (size_t row = 0; row < rows; row += kPrefetchHeight) {
        unsigned height = rows - row < kPrefetchHeight ? rows - row : kPrefetchHeight;
        prefetchColumns<kPrefetchWidth>(ptr + row * stride, stride, Cols, cols, height);
    }
}
} // namespace ptoas_tcore
#endif
)cpp";

static void emitPrefetchView(ModuleOp module, OpBuilder& b)
{
    auto used = module.walk([](TPrefetchOp) { return WalkResult::interrupt(); });
    if (!used.wasInterrupted()) {
        return;
    }
    b.create<emitc::VerbatimOp>(module.getLoc(), kPrefetchSupport);
}

// The public C symbol is emitted verbatim. Reject invalid C++20 identifiers
// here so IR-only users can still round-trip the original MLIR symbol.
static bool isCppEntryName(StringRef name)
{
    if (name.empty() || llvm::isDigit(name.front()) ||
        !llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; })) {
        return false;
    }
    static constexpr StringRef reserved[] = {
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case",
        "catch", "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval",
        "constexpr", "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
        "default", "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern",
        "false", "float", "for", "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace",
        "new", "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private", "protected",
        "public", "register", "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true",
        "try", "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual", "void", "volatile",
        "wchar_t", "while", "xor", "xor_eq"};
    // A void kernel cannot be the C++ program entry point. The generated
    // namespaces and include guards also occupy names in every translation unit.
    static constexpr StringRef supportNames[] = {
        "main", "std", "pto", "ptoas_tcore", "PTOAS_TCORE_API_TYPES", "PTOAS_TCORE_DEVICE",
        "PTO_CPU_SIM_TARGET_TCORE", "PTO_NPU_ARCH_TCORE", "PTOAS_TCORE_ARGUMENT_CHECKS_DEFINED",
        "PTOAS_TCORE_PREFETCH_VIEW_DEFINED", "PTOAS_TCORE_CUBE_SUPPORT_DEFINED", "PTOAS_TCORE_FRAGMENT_METHODS"};
    return !llvm::is_contained(reserved, name) && !llvm::is_contained(supportNames, name);
}

static void emitFragmentSupport(ModuleOp module, OpBuilder& b)
{
    if (!module.walk([](Operation* op) {
        return isa<TileReaderOp, TileWriterOp>(op) ? WalkResult::interrupt() : WalkResult::advance();
    }).wasInterrupted()) {
        return;
    }
    b.create<emitc::VerbatimOp>(module.getLoc(), "#ifndef PTOAS_TCORE_FRAGMENT_METHODS\n"
                                                "#define PTOAS_TCORE_FRAGMENT_METHODS");
    b.create<emitc::VerbatimOp>(module.getLoc(), R"cpp(
#include <utility>
namespace ptoas_tcore {
inline unsigned corePe() {
#ifdef PTOAS_TCORE_DEVICE
    return __builtin_linx_get_thread_idx();
#else
    return pto::get_thread_idx();
#endif
}
template<unsigned Mask, unsigned Offset, class T>
T writerOffset(T actual) {
    return Mask & (8u >> corePe()) ? actual : static_cast<T>(Offset);
}
template<class Writer> auto finish(Writer& writer) { return writer.finish(); }
)cpp");
    for (StringRef method : {"read", "first", "middle", "last", "single"}) {
        std::string code = "template<class Part, class Owner, class... Coord> auto " + method.str() +
                           "(Owner& owner, Coord... coord) { return owner.template " + method.str() +
                           "<Part>(coord...); }";
        b.create<emitc::VerbatimOp>(module.getLoc(), code);
    }
    b.create<emitc::VerbatimOp>(module.getLoc(), "} // namespace ptoas_tcore\n#endif");
}

static LogicalResult verifyCppCapabilities(ModuleOp module)
{
    for (auto func : module.getOps<func::FuncOp>()) {
        if (!isCppEntryName(func.getName())) {
            return func.emitError("invalid or reserved TCore C++ entry name: ") << func.getName();
        }
    }
    auto result = module.walk([&](Operation* op) {
        if (isa<TAddOp>(op)) {
            for (Value operand : op->getOperands()) {
                auto tile = getTileParentType(operand.getType());
                bool shared = tile && tile.getLocation() == TileLocation::Shared;
                if (shared) {
                    op->emitOpError("shared tile C++ lowering is not implemented for this operation");
                    return WalkResult::interrupt();
                }
            }
        }
        return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
        return failure();
    }
    result = module.walk([](TLoadOp op) {
        auto location = getTileParentType(op.getDst().getType()).getLocation();
        if (location == TileLocation::Shared && !op.getWeightLayoutAttr() && !op.getPeMaskAttr()) {
            op.emitOpError("generating Shared TLOAD requires an explicit producer pe_mask");
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
}

// Translate public target selectors at the pinned SDK boundary.
static constexpr char kApiTypes[] = R"cpp(
#ifndef PTOAS_TCORE_API_TYPES
#define PTOAS_TCORE_API_TYPES
#if defined(__linx) || defined(PTO_NPU_ARCH_TCORE)
#define PTOAS_TCORE_DEVICE 1
#if defined(PTO_NPU_ARCH_TCORE) && !defined(PTO_NPU_ARCH_LINX)
#define PTO_NPU_ARCH_LINX PTO_NPU_ARCH_TCORE
#endif
#include <common/pto_tileop.hpp>
namespace ptoas_tcore {
template <class Tile> using TileTemplateArg = Tile;
}
#else
#if defined(PTO_CPU_SIM_TARGET_TCORE) && !defined(PTO_CPU_SIM_TARGET_LINX)
#define PTO_CPU_SIM_TARGET_LINX PTO_CPU_SIM_TARGET_TCORE
#endif
#include <pto/pto-inst.hpp>
namespace ptoas_tcore {
#ifdef __CPU_SIM
namespace cpu = pto::linx_cpu;
#endif
template <class Tile> using TileTemplateArg = Tile&;
}
#endif
#endif
)cpp";

LogicalResult emitCpp(ModuleOp module, llvm::raw_ostream& output)
{
    TCoreTileRoleAnalysis roles;
    if (failed(roles.verify(module))) {
        return failure();
    }
    if (failed(verifyCppCapabilities(module))) {
        return failure();
    }
    module.getContext()->getOrLoadDialect<emitc::EmitCDialect>();
    OwningOpRef<ModuleOp> converted = ModuleOp::create(module.getLoc());
    OpBuilder b(module.getContext());
    b.setInsertionPointToStart(converted->getBody());
    b.create<emitc::VerbatimOp>(module.getLoc(), kApiTypes);
    b.create<emitc::VerbatimOp>(module.getLoc(), kArgumentChecks);
    auto cube = module.walk([](Operation* op) {
        bool needsSupport = isa<TShufOp, TMovOp, TPackOp, TUnpackOp, TPermuteOp, ReinterpretTileOp>(op) ||
                            op->hasAttr("pad");
        return needsSupport ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (cube.wasInterrupted()) {
        b.create<emitc::VerbatimOp>(module.getLoc(), kCubeSupport);
    }
    emitPrefetchView(module, b);
    emitFragmentSupport(module, b);
    for (auto func : module.getOps<func::FuncOp>()) {
        lowerFunction(func, b, roles);
    }
    if (failed(verify(*converted))) {
        return failure();
    }
    return emitc::translateToCpp(*converted, output);
}

} // namespace mlir::pto::tcore
