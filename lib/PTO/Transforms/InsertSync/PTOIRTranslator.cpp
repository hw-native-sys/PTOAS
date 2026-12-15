// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "ColumnBroadcastSyncUtils.h"
#include "MxScaleAccess.h"
#include "SyncHelperCall.h"
#include "PTO/IR/PTOMultiBuffer.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/PTOTileStorage.h"
#include "PTO/Transforms/InsertSync/SyncMacroModel.h"
#include "PTO/Transforms/InsertSync/TPopSlotAnalysis.h"
#include "TileSubviewAddress.h"
#include "Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
// [P0 新增] 引入副作用接口和 PTO 接口
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <algorithm>
#include <limits>
#include <optional>

#define DEBUG_TYPE "pto-ir-translator"

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr size_t kTileRank2D = 2;
constexpr unsigned kMemoryEffectInlineCapacity = 4;
constexpr llvm::StringLiteral kTileOpEffectsAttr = "pto.tileop.effects";

using MemoryEffectVector =
    SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>,
                kMemoryEffectInlineCapacity>;

static uint64_t getStaticBufferSizeInBytes(ArrayRef<int64_t> shape,
                                           Type elementType) {
  uint64_t size = pto::getPTOStorageElemByteSize(elementType);
  if (size == 0) {
    return 0;
  }
  for (int64_t dim : shape) {
    if (dim <= 0 || __builtin_mul_overflow(size, static_cast<uint64_t>(dim), &size)) {
      return 0;
    }
  }
  return size;
}

// A conv tile reserves buffer_size elements of storage in L1 (the type's
// declared capacity, not the logical shape product).
static uint64_t getConvTileFootprintBytes(pto::ConvTileBufType type) {
  uint64_t elemBytes = pto::getPTOStorageElemByteSize(type.getElementType());
  int64_t bufferSize = type.getBufferSizeValue();
  if (elemBytes == 0 || bufferSize <= 0 ||
      static_cast<uint64_t>(bufferSize) >
          std::numeric_limits<uint64_t>::max() / elemBytes) {
    return 0;
  }
  return static_cast<uint64_t>(bufferSize) * elemBytes;
}

static uint64_t getTileBufferFootprintBytes(pto::TileBufType type)
{
    auto bytes = pto::getPTOTileStorageBytes(type);
    return succeeded(bytes) ? *bytes : 0;
}

static pto::AddressSpace getTileAddressSpace(pto::TileBufType type) {
  if (auto attr =
          dyn_cast_or_null<pto::AddressSpaceAttr>(type.getMemorySpace())) {
    return attr.getAddressSpace();
  }
  return pto::AddressSpace::MAT;
}

static bool isCubeAddressTile(Value value)
{
    auto tile = dyn_cast<TileBufType>(value.getType());
    if (!tile) {
        return false;
    }
    const auto space = getTileAddressSpace(tile);
    return space == AddressSpace::LEFT || space == AddressSpace::RIGHT || space == AddressSpace::SCALING;
}

static std::unique_ptr<BaseMemInfo> makeUnknownTileAddress(
    Value tile, AddressSpace space, std::optional<MxScaleBank> bank = std::nullopt)
{
    constexpr uint64_t unknownSize = 0;
    constexpr bool hasKnownPhysicalAddresses = false;
    constexpr bool aliasesUnknownRange = true;
    auto record = std::make_unique<BaseMemInfo>(
        tile, tile, space, SmallVector<uint64_t>{}, unknownSize, hasKnownPhysicalAddresses, aliasesUnknownRange);
    record->scaleBank = bank;
    return record;
}

static SmallVector<uint64_t> getMxScaleAddresses(Value payload, const Buffer2MemInfoMap &bufferInfo)
{
    auto it = bufferInfo.find(payload);
    if (it == bufferInfo.end()) {
        return {};
    }
    SmallVector<uint64_t> addresses;
    for (const auto &info : it->second) {
        if (!info->hasKnownPhysicalAddresses || info->aliasesUnknownRange || info->impreciseBase ||
            info->baseAddresses.empty()) {
            return {};
        }
        for (uint64_t address : info->baseAddresses) {
            addresses.push_back(address >> kMxScaleAddressShift);
        }
    }
    llvm::sort(addresses);
    addresses.erase(std::unique(addresses.begin(), addresses.end()), addresses.end());
    return addresses;
}

static bool isScaleTransferDestination(Operation* op, Value scale)
{
    if (auto move = dyn_cast_or_null<TMovOp>(op)) {
        return move.getDst() == scale;
    }
    auto extract = dyn_cast_or_null<TExtractOp>(op);
    return extract && extract.getDst() == scale;
}

static uint64_t getScaleAccessSize(Value scale, Operation* op, std::optional<MxScaleBank> bank, uint64_t footprint)
{
    const bool isMxScaleWrite = bank && isScaleTransferDestination(op, scale);
    return isMxScaleWrite ?
        getMxScaleTransferSizeBytes(cast<TileBufType>(scale.getType()), *bank, footprint) : footprint;
}

static std::unique_ptr<BaseMemInfo> cloneScaleAccess(
    const BaseMemInfo& info, Value scale, Operation* op, std::optional<MxScaleBank> bank)
{
    const uint64_t size = getScaleAccessSize(scale, op, bank, info.allocateSize);
    const uint64_t maxAddress = std::numeric_limits<uint64_t>::max() - size;
    const bool exceedsRange = llvm::any_of(info.baseAddresses, [maxAddress](uint64_t address) {
        return address > maxAddress;
    });
    const bool hasAddresses = !info.baseAddresses.empty();
    if (size == 0 || !hasAddresses || exceedsRange) {
        return makeUnknownTileAddress(scale, AddressSpace::SCALING, bank);
    }
    auto copy = info.clone();
    copy->allocateSize = size;
    copy->scaleBank = bank;
    return copy;
}

static std::unique_ptr<BaseMemInfo> makeScaleAddressRecord(
    Value scale, SmallVector<uint64_t> addresses, uint64_t size, MxScaleBank bank)
{
    const bool hasRange = size != 0 && !addresses.empty() &&
                          addresses.back() <= std::numeric_limits<uint64_t>::max() - size;
    if (!hasRange) {
        return makeUnknownTileAddress(scale, AddressSpace::SCALING, bank);
    }
    constexpr bool hasKnownPhysicalAddresses = true;
    auto record = std::make_unique<BaseMemInfo>(
        scale, scale, AddressSpace::SCALING, std::move(addresses), size, hasKnownPhysicalAddresses);
    record->scaleBank = bank;
    return record;
}

template <typename Callback>
static void forEachMxScaleRead(Operation* op, Callback&& callback)
{
    const bool isGemv = isa<TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(op);
    auto visit = [isGemv, &callback](auto mx) {
        callback(mx.getAScaleMutable(), mx.getA(), mx.getB(), MxScaleBank::Left, isGemv);
        callback(mx.getBScaleMutable(), mx.getA(), mx.getB(), MxScaleBank::Right, isGemv);
    };
    llvm::TypeSwitch<Operation*>(op)
        .Case<TMatmulMxOp, TMatmulMxAccOp, TMatmulMxBiasOp, TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(visit);
}

static void appendUniqueMemInfo(
    SmallVectorImpl<std::unique_ptr<BaseMemInfo>>& infos, std::unique_ptr<BaseMemInfo> candidate)
{
    if (!candidate) {
        return;
    }
    for (auto& info : infos) {
        if (info && *info == *candidate) {
            // impreciseBase 不参与 operator==：其余字段相同的精确/不精确记录
            // 视为同一条以便去重，但不能因此吞掉保守性 —— 合流时 OR 保留标记。
            // 否则 select 等多来源合流（精确臂先入、动态臂后入）会丢失包络
            // 语义，宏派生范围再次被错误缩窄。
            if (candidate->impreciseBase) {
                info->impreciseBase = true;
            }
            return;
        }
    }
    infos.emplace_back(std::move(candidate));
}

} // namespace

// 按 arith cast 语义重算整数值：trunci 截断、extui 零扩展、extsi 和
// index_cast 符号扩展或截断（index 按 64 位处理）。
static llvm::APInt applyIntegerCast(Operation *castOp, const llvm::APInt &in) {
  Type resultType = castOp->getResult(0).getType();
  unsigned width = resultType.isIndex() ? IndexType::kInternalStorageBitWidth
                                        : resultType.getIntOrFloatBitWidth();
  if (isa<arith::TruncIOp>(castOp)) {
    return in.trunc(width);
  }
  if (isa<arith::ExtUIOp>(castOp)) {
    return in.zext(width);
  }
  return in.sextOrTrunc(width);
}

// 只穿透整数 cast，并按每一步的语义精确计算结果；直接剥掉 cast 会把
// 例如 256 -> trunci i8 的 0 误认成 256，进而错判地址或窗口不重叠。
static bool getConstIndexValue(Value value, int64_t& out)
{
    if (!value) {
        return false;
    }
    SmallVector<Operation*, mlir::pto::kValue4> casts;
    while (Operation* def = value.getDefiningOp()) {
        if (!isa<arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(def)) {
            break;
        }
        casts.push_back(def);
        value = def->getOperand(0);
    }
    auto constOp = value.getDefiningOp<arith::ConstantOp>();
    auto intAttr = constOp ? dyn_cast<IntegerAttr>(constOp.getValue()) : IntegerAttr();
    if (!intAttr) {
        return false;
    }
    llvm::APInt bits = intAttr.getValue();
    for (Operation* castOp : llvm::reverse(casts)) {
        bits = applyIntegerCast(castOp, bits);
    }
    if (!bits.isSignedIntN(mlir::pto::kValue64)) {
        return false;
    }
    out = bits.getSExtValue();
    return true;
}

static std::optional<uint64_t> getKnownPhysicalAddress(Value value) {
  int64_t address = 0;
  if (!getConstIndexValue(value, address) || address < 0) {
    return std::nullopt;
  }
  return static_cast<uint64_t>(address);
}

static bool isLocalAddressSpace(pto::AddressSpace space) {
  return space != pto::AddressSpace::GM &&
         space != pto::AddressSpace::Zero;
}

static bool isAccValue(Value value) {
  auto tileType = dyn_cast<pto::TileBufType>(value.getType());
  if (!tileType) {
    return false;
  }
  auto addressSpace = dyn_cast_or_null<pto::AddressSpaceAttr>(
      tileType.getMemorySpace());
  return addressSpace && addressSpace.getAddressSpace() == pto::AddressSpace::ACC;
}

static void appendUniqueAccAccesses(
    SmallVectorImpl<const BaseMemInfo *> &accAccesses,
    ArrayRef<const BaseMemInfo *> accesses) {
  for (const BaseMemInfo *access : accesses) {
    if (access && access->scope == pto::AddressSpace::ACC &&
        !llvm::is_contained(accAccesses, access)) {
      accAccesses.push_back(access);
    }
  }
}

static void populateUFInfo(Operation *op, CompoundInstanceElement &compound) {
  // Every op that can carry a phase is visible to the token model; otherwise an
  // unrecognized publisher would look transparent and the analysis could pair a
  // consumer with the wrong publication. The `handoffEligible` flag keeps the
  // removable-hand-off set at the original three matmuls plus TSTORE for now.
    auto markProducer = [&compound](pto::AccPhase phase, bool eligible) {
        compound.ufInfo.role = UFRole::MatmulProducer;
        compound.ufInfo.accPhase = phase;
        compound.ufInfo.handoffEligible = eligible;
    };

  if (auto producer = dyn_cast<pto::UFAccProducerOpInterface>(op)) {
    markProducer(producer.getAccPhase(),
                 isa<pto::TMatmulOp, pto::TMatmulAccOp, pto::TMatmulBiasOp>(op));
  } else if (auto consumer = dyn_cast<pto::UFAccConsumerOpInterface>(op)) {
    if (isAccValue(consumer.getSrc())) {
      compound.ufInfo.role = UFRole::AccStore;
      compound.ufInfo.stPhase = consumer.getStPhase();
      compound.ufInfo.handoffEligible = isa<pto::TStoreOp>(op);
    }
  }

  if (compound.ufInfo.role == UFRole::MatmulProducer ||
      compound.ufInfo.role == UFRole::AccStore) {
    appendUniqueAccAccesses(compound.ufInfo.accAccesses, compound.defVec);
    appendUniqueAccAccesses(compound.ufInfo.accAccesses, compound.useVec);
  }
}

static pto::AddressSpace getPointerLikeAddressSpace(Type type) {
  if (auto space = pto::getPTOAddressSpaceAttr(type)) {
    return space.getAddressSpace();
  }
  return pto::AddressSpace::GM;
}

static bool isStaticRank2Shape(ArrayRef<int64_t> shape) {
  return shape.size() == kTileRank2D &&
         llvm::none_of(shape, [](int64_t dim) {
           return dim == ShapedType::kDynamic;
         });
}

static int64_t getTileMajorStride(pto::TileBufType type) {
  ArrayRef<int64_t> shape = type.getShape();
  int64_t rows = shape[0];
  int64_t cols = shape[1];
  bool rowMajor =
      type.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::RowMajor);
  int64_t stride = rowMajor ? cols : rows;
  if (type.getCompactModeI32() == static_cast<int32_t>(pto::CompactMode::RowPlusOne)) {
    ++stride;
  }
  return stride;
}

// A full-height, block-aligned ACC column window is one contiguous byte
// range. Other boxed rectangles must retain the conservative parent range.
struct AccColumnRange {
  uint64_t offset;
  uint64_t size;
  uint64_t sourceSize;
};

static bool hasContiguousAccColumnLayout(pto::TileBufType type) {
  Type elementType = type.getElementType();
  return getTileAddressSpace(type) == pto::AddressSpace::ACC &&
        (elementType.isF32() || elementType.isInteger(mlir::pto::kValue32)) &&
         type.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::ColMajor) &&
         type.getSLayoutValueI32() == static_cast<int32_t>(pto::SLayout::RowMajor) &&
        type.getSFractalSizeI32() == mlir::pto::kValue1024 &&
         type.getCompactModeI32() == static_cast<int32_t>(pto::CompactMode::Null);
}

static bool isAlignedAccColumnWindow(pto::SubViewOp op, int64_t rowOffset,
                                     int64_t colOffset) {
  constexpr int64_t blockExtent = 16;
  auto type = op.getSource().getType();
  int64_t rows = type.getShape()[0];
  int64_t cols = type.getShape()[1];
  int64_t rowSize = cast<IntegerAttr>(op.getSizes()[0]).getInt();
  int64_t colSize = cast<IntegerAttr>(op.getSizes()[1]).getInt();
  if (rows <= 0 || cols <= 0 || rows % blockExtent != 0 ||
      cols % blockExtent != 0 || rowOffset != 0 || rowSize != rows ||
      colOffset < 0 || colOffset > cols || colSize <= 0 ||
      colSize > cols - colOffset || colOffset % blockExtent != 0 ||
      colSize % blockExtent != 0) {
    return false;
  }
  return true;
}

static std::optional<AccColumnRange>
getContiguousAccColumnRange(pto::SubViewOp op) {
  constexpr uint64_t elemBytes = 4;
  auto type = op.getSource().getType();
  if (!hasContiguousAccColumnLayout(type) ||
      !isStaticRank2Shape(type.getShape()) ||
      op.getOffsets().size() != kTileRank2D ||
      !op.getSizes() || op.getSizes().size() != kTileRank2D) {
    return std::nullopt;
  }
  IntegerAttr rowAttr, colAttr;
  if (!matchPattern(op.getOffsets()[0], m_Constant(&rowAttr)) ||
      !matchPattern(op.getOffsets()[1], m_Constant(&colAttr)) ||
      !isAlignedAccColumnWindow(op, rowAttr.getInt(), colAttr.getInt())) {
    return std::nullopt;
  }
  int64_t rows = type.getShape()[0];
  int64_t cols = type.getShape()[1];
  int64_t colOffset = colAttr.getInt();
  int64_t colSize = cast<IntegerAttr>(op.getSizes()[1]).getInt();
  uint64_t maxBytes = std::numeric_limits<uint64_t>::max();
  if (static_cast<uint64_t>(rows) > maxBytes / elemBytes) {
    return std::nullopt;
  }
  uint64_t columnBytes = static_cast<uint64_t>(rows) * elemBytes;
  if (static_cast<uint64_t>(cols) > maxBytes / columnBytes) {
    return std::nullopt;
  }
  return AccColumnRange{static_cast<uint64_t>(colOffset) * columnBytes,
                        static_cast<uint64_t>(colSize) * columnBytes,
                        static_cast<uint64_t>(cols) * columnBytes};
}

// A single inherited base can also be a conservative envelope. Only refine
// sources rooted at an allocation through already-proven column windows;
// notably, a static child of a dynamic/partial-row view is not an exact view.
static Value getExactAccColumnRoot(Value source) {
  while (auto parent = source.getDefiningOp<pto::SubViewOp>()) {
    if (!getContiguousAccColumnRange(parent)) {
      return {};
    }
    source = parent.getSource();
  }
  return source.getDefiningOp<pto::AllocTileOp>() ? source : Value();
}

static bool canRefineAccColumnParents(
    const SmallVector<std::unique_ptr<BaseMemInfo>> &parents, Value root,
    const AccColumnRange &range) {
  if (!root || parents.empty()) {
    return false;
  }
  for (const auto &parent : parents) {
    if (!parent || parent->rootBuffer != root ||
        parent->baseAddresses.size() != 1 ||
        parent->allocateSize != range.sourceSize ||
        range.sourceSize > std::numeric_limits<uint64_t>::max() -
                               parent->baseAddresses.front()) {
      return false;
    }
  }
  return true;
}

static bool updateAccColumnAliasBufferInfo(
    pto::SubViewOp op, const AccColumnRange& range, Buffer2MemInfoMap& buffer2MemInfoMap)
{
    Value source = op.getSource();
    auto& parents = buffer2MemInfoMap[source];
    if (!canRefineAccColumnParents(parents, getExactAccColumnRoot(source), range)) {
        return false;
    }
    Value result = op.getResult();
    auto& resultInfos = buffer2MemInfoMap[result];
    for (const auto& parent : buffer2MemInfoMap[source]) {
        auto info = parent->clone(result);
        info->baseAddresses = {parent->baseAddresses.front() + range.offset};
        info->allocateSize = range.size;
        resultInfos.emplace_back(std::move(info));
    }
    return true;
}

// boxed Mat Tile 中一个矩形窗口的物理字节分段（相对 Tile 基址）。
struct BoxedTileRegion {
    SmallVector<uint64_t> offsets;
    uint64_t segmentBytes = 0;
};

// boxed INT8 Tile 的外层分形块尺寸；nz 表示 Nz 布局，否则为 Zn 布局。
// 分形内层尺寸均为 2 的幂，以 log2 记录，用移位和掩码代替除法和取余。
struct BoxedTileLayout {
    bool nz = false;
    int64_t rows = 0;
    int64_t cols = 0;
    unsigned innerRowsLog2 = 0;
    unsigned innerColsLog2 = 0;
};

// 仅接受 Mat 上普通 INT8、512B 分形、非 compact 的 Nz/Zn 静态 Tile。
static std::optional<BoxedTileLayout> getBoxedI8Layout(pto::TileBufType type)
{
    const bool hasUnsupportedLayout = !type || getTileAddressSpace(type) != pto::AddressSpace::MAT ||
                                      !type.getElementType().isInteger(mlir::pto::kValue8) ||
                                      !isStaticRank2Shape(type.getShape()) ||
                                      type.getSFractalSizeI32() != mlir::pto::kValue512 ||
                                      type.getCompactModeI32() != static_cast<int32_t>(pto::CompactMode::Null);
    if (hasUnsupportedLayout) {
        return std::nullopt;
    }
    int32_t bl = type.getBLayoutValueI32();
    int32_t sl = type.getSLayoutValueI32();
    bool nz = bl == static_cast<int32_t>(pto::BLayout::ColMajor) && sl == static_cast<int32_t>(pto::SLayout::RowMajor);
    bool zn = bl == static_cast<int32_t>(pto::BLayout::RowMajor) && sl == static_cast<int32_t>(pto::SLayout::ColMajor);
    if (!nz && !zn) {
        return std::nullopt;
    }
    constexpr unsigned kInnerShortLog2 = 4; // 16
    constexpr unsigned kInnerLongLog2 = 5;  // 32
    BoxedTileLayout layout;
    layout.nz = nz;
    layout.rows = type.getShape()[0];
    layout.cols = type.getShape()[1];
    layout.innerRowsLog2 = nz ? kInnerShortLog2 : kInnerLongLog2;
    layout.innerColsLog2 = nz ? kInnerLongLog2 : kInnerShortLog2;
    return layout;
}

// 一维窗口 [offset, offset + size) 落在 [0, extent) 内且按 2^innerLog2 对齐。
static bool isAlignedWindow(int64_t offset, int64_t size, int64_t extent, unsigned innerLog2)
{
    const uint64_t mask = (uint64_t{1} << innerLog2) - 1;
    return extent > 0 && offset >= 0 && size > 0 && offset <= extent - size &&
           (static_cast<uint64_t>(extent) & mask) == 0 && (static_cast<uint64_t>(offset) & mask) == 0 &&
           (static_cast<uint64_t>(size) & mask) == 0;
}

// 首尾相接的分段合并为一个连续范围，避免等价访问因表示不同而影响
// 后续同步去重。
static void mergeContiguousSegments(BoxedTileRegion& region)
{
    for (size_t i = 1; i < region.offsets.size(); ++i) {
        if (region.offsets[i] != region.offsets[i - 1] + region.segmentBytes) {
            return;
        }
    }
    if (region.offsets.size() > 1) {
        region.segmentBytes *= region.offsets.size();
        region.offsets.resize(1);
    }
}

// 仅证明 Mat 上普通 INT8、512B 分形的 Nz/Zn 布局，且窗口沿完整分形边界切分：
//   Nz: 每个外层块列（32 列）内各行连续存放，窗口每块列贡献一段；
//   Zn: 每个外层块行（32 行）内各列连续存放，窗口每块行贡献一段。
// 偏移与 pto-isa GetTileOffset 一致。其它 dtype/compact/未对齐窗口返回 nullopt，
// 由调用方保守回退。
static std::optional<BoxedTileRegion>
getBoxedTileRegion(pto::TileBufType type, int64_t rowOffset, int64_t colOffset,
                   int64_t rowSize, int64_t colSize) {
  auto layout = getBoxedI8Layout(type);
  if (!layout ||
      !isAlignedWindow(rowOffset, rowSize, layout->rows,
                       layout->innerRowsLog2) ||
      !isAlignedWindow(colOffset, colSize, layout->cols,
                       layout->innerColsLog2)) {
    return std::nullopt;
  }
  // 段数上限只用于约束编译期开销。
  constexpr int64_t kMaxSegments = 4096;
  // 以下各量已由 isAlignedWindow 保证非负且按分形对齐，移位即精确除法。
  bool nz = layout->nz;
  unsigned rowLog2 = layout->innerRowsLog2;
  unsigned colLog2 = layout->innerColsLog2;
  int64_t innerRows = int64_t{1} << rowLog2;
  int64_t innerCols = int64_t{1} << colLog2;
  int64_t count = nz ? static_cast<int64_t>(static_cast<uint64_t>(colSize) >> colLog2)
                     : static_cast<int64_t>(static_cast<uint64_t>(rowSize) >> rowLog2);
  if (count > kMaxSegments) {
    return std::nullopt;
  }

  BoxedTileRegion region;
  region.segmentBytes =
      static_cast<uint64_t>(nz ? rowSize * innerCols : colSize * innerRows);
  region.offsets.reserve(static_cast<size_t>(count));
  const int64_t colBlocks =
      static_cast<int64_t>(static_cast<uint64_t>(colOffset) >> colLog2);
  const int64_t rowBlocks =
      static_cast<int64_t>(static_cast<uint64_t>(rowOffset) >> rowLog2);
  for (int64_t block = 0; block < count; ++block) {
    int64_t offset =
        nz ? (colBlocks + block) * layout->rows * innerCols +
                 rowOffset * innerCols
           : (rowBlocks + block) * layout->cols * innerRows +
                 colOffset * innerRows;
    region.offsets.push_back(static_cast<uint64_t>(offset));
  }
  mergeContiguousSegments(region);
  return region;
}

// 嵌套 subview 可能继承更大父 Tile 的物理 stride，只有直接来自 alloc_tile
// 的源 Tile 才能用自身 shape 作为物理布局。
static std::optional<BoxedTileRegion>
getBoxedSubViewRegion(pto::SubViewOp op, pto::TileBufType sourceType) {
  if (!op.getSource().getDefiningOp<pto::AllocTileOp>() ||
      op.getOffsets().size() != kTileRank2D) {
    return std::nullopt;
  }
  auto sizesAttr = op.getSizes();
  if (!sizesAttr || sizesAttr.size() != kTileRank2D) {
    return std::nullopt;
  }
  int64_t rowOffset = 0;
  int64_t colOffset = 0;
  if (!getConstIndexValue(op.getOffsets()[0], rowOffset) ||
      !getConstIndexValue(op.getOffsets()[1], colOffset)) {
    return std::nullopt;
  }
  return getBoxedTileRegion(sourceType, rowOffset, colOffset,
                            cast<IntegerAttr>(sizesAttr[0]).getInt(),
                            cast<IntegerAttr>(sizesAttr[1]).getInt());
}

static std::optional<SmallVector<uint64_t>>
getPtoSubViewBaseAddresses(pto::SubViewOp op, pto::TileBufType sourceType,
                           int64_t elemBytes) {
  if (!isStaticRank2Shape(sourceType.getShape())) {
    return std::nullopt;
  }
  if (auto region = getBoxedSubViewRegion(op, sourceType)) {
    return region->offsets;
  }
  if (sourceType.getSLayoutValueI32() !=
      static_cast<int32_t>(pto::SLayout::NoneBox)) {
    return std::nullopt;
  }
  if (op.getOffsets().size() != kTileRank2D) {
    return std::nullopt;
  }

  int64_t rowOffset = 0;
  int64_t colOffset = 0;
  if (!getConstIndexValue(op.getOffsets()[0], rowOffset) ||
      !getConstIndexValue(op.getOffsets()[1], colOffset)) {
    return std::nullopt;
  }
  if (rowOffset < 0 || colOffset < 0) {
    return std::nullopt;
  }

  auto sizesAttr = op.getSizes();
  if (!sizesAttr || sizesAttr.size() != kTileRank2D) {
    return std::nullopt;
  }
  int64_t rowSize = cast<IntegerAttr>(sizesAttr[0]).getInt();
  int64_t colSize = cast<IntegerAttr>(sizesAttr[1]).getInt();
  if (rowSize <= 0 || colSize <= 0) {
    return std::nullopt;
  }

  bool rowMajor =
      sourceType.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::RowMajor);
  int64_t majorStride = getTileMajorStride(sourceType);

  SmallVector<uint64_t> addresses;
  if (rowMajor) {
    addresses.reserve(static_cast<size_t>(rowSize));
    for (int64_t row = 0; row < rowSize; ++row) {
      int64_t elemOffset = (rowOffset + row) * majorStride + colOffset;
      addresses.push_back(static_cast<uint64_t>(elemOffset * elemBytes));
    }
  } else {
    addresses.reserve(static_cast<size_t>(colSize));
    for (int64_t col = 0; col < colSize; ++col) {
      int64_t elemOffset = (colOffset + col) * majorStride + rowOffset;
      addresses.push_back(static_cast<uint64_t>(elemOffset * elemBytes));
    }
  }

  return addresses;
}

// Keeps the window arithmetic below inside 64 bits without per-expression
// overflow checks. GM views are far smaller than this in every real kernel.
static constexpr int64_t kMaxModelledViewExtent = 1LL << 31;

static uint64_t getGMViewElemBytes(Type type) {
  if (auto viewType = dyn_cast<pto::TensorViewType>(type)) {
    return pto::getPTOStorageElemByteSize(viewType.getElementType());
  }
  if (auto viewType = dyn_cast<pto::PartitionTensorViewType>(type)) {
    return pto::getPTOStorageElemByteSize(viewType.getElementType());
  }
  return 0;
}

static bool getModelledConstIndex(Value value, int64_t &out, int64_t lowerBound) {
  return getConstIndexValue(value, out) && out >= lowerBound &&
         out < kMaxModelledViewExtent;
}

/// Seeds a GM window from `pto.make_tensor_view`: the whole tensor, with the
/// innermost dimension as the contiguous run. Returns nullopt whenever any
/// extent is dynamic or the innermost dimension is not unit-strided, which
/// leaves the view on the existing conservative path.
static std::optional<GMWindow>
buildMakeTensorViewWindow(pto::MakeTensorViewOp op) {
  uint64_t elemBytes = getGMViewElemBytes(op.getResult().getType());
  if (elemBytes == 0) {
    return std::nullopt;
  }
  ValueRange shape = op.getShape();
  ValueRange strides = op.getStrides();
  if (shape.empty() || shape.size() != strides.size()) {
    return std::nullopt;
  }

  SmallVector<int64_t> shapeConst(shape.size());
  SmallVector<int64_t> strideConst(strides.size());
  for (auto [i, dim] : llvm::enumerate(shape)) {
    if (!getModelledConstIndex(dim, shapeConst[i], /*lowerBound=*/1)) {
      return std::nullopt;
    }
  }
  for (auto [i, stride] : llvm::enumerate(strides)) {
    if (!getModelledConstIndex(stride, strideConst[i], /*lowerBound=*/1)) {
      return std::nullopt;
    }
  }
  if (strideConst.back() != 1) {
    return std::nullopt;
  }

  GMWindow window;
  window.contigBytes = static_cast<uint64_t>(shapeConst.back()) * elemBytes;
  window.outerDims.reserve(shapeConst.size() - 1);
  for (size_t i = 0; i + 1 < shapeConst.size(); ++i) {
    window.outerDims.emplace_back(
        static_cast<uint64_t>(strideConst[i]) * elemBytes,
        static_cast<uint64_t>(shapeConst[i]));
  }
  return window;
}

/// Composes a `pto.partition_view` onto its source window. Composition rather
/// than replacement is what makes nested partition views land on the right
/// bytes.
static std::optional<GMWindow>
composePartitionViewWindow(const GMWindow &parent, pto::PartitionViewOp op,
                           uint64_t elemBytes) {
  ValueRange offsets = op.getOffsets();
  ValueRange sizes = op.getSizes();
  size_t rank = parent.outerDims.size() + 1;
  if (offsets.size() != rank || sizes.size() != rank) {
    return std::nullopt;
  }

  SmallVector<int64_t> offsetConst(rank);
  SmallVector<int64_t> sizeConst(rank);
  for (size_t i = 0; i < rank; ++i) {
    if (!getModelledConstIndex(offsets[i], offsetConst[i], /*lowerBound=*/0) ||
        !getModelledConstIndex(sizes[i], sizeConst[i], /*lowerBound=*/1)) {
      return std::nullopt;
    }
  }

  GMWindow window;
  window.contigBytes = static_cast<uint64_t>(sizeConst.back()) * elemBytes;
  uint64_t innerOffsetBytes =
      static_cast<uint64_t>(offsetConst.back()) * elemBytes;
  // A slice reaching past its parent's run would mean the modelled strides do
  // not describe the access; stay conservative instead of guessing.
  if (innerOffsetBytes + window.contigBytes > parent.contigBytes) {
    return std::nullopt;
  }
  window.byteOffset = parent.byteOffset + innerOffsetBytes;

  window.outerDims.reserve(parent.outerDims.size());
  for (size_t i = 0; i + 1 < rank; ++i) {
    auto [stride, count] = parent.outerDims[i];
    if (static_cast<uint64_t>(offsetConst[i]) +
            static_cast<uint64_t>(sizeConst[i]) >
        count) {
      return std::nullopt;
    }
    window.byteOffset += static_cast<uint64_t>(offsetConst[i]) * stride;
    window.outerDims.emplace_back(stride, static_cast<uint64_t>(sizeConst[i]));
  }
  return window;
}

namespace {

static bool isSyncHelperMemoryOperand(Type type) {
  return isa<pto::PtrType, pto::TileBufType, pto::ConvTileBufType,
             pto::TensorViewType, pto::PartitionTensorViewType>(type);
}

static pto::TCoreType getSyncHelperCoreType(pto::PipelineType pipe) {
  return pipe == pto::PipelineType::PIPE_M ? pto::TCoreType::CUBE
                                           : pto::TCoreType::VECTOR;
}

static Value getCallerTile(func::CallOp call, func::FuncOp callee, Value tile)
{
    auto arg = dyn_cast<BlockArgument>(tile);
    const Block* entry = &callee.getBody().front();
    const bool isEntryArgument = arg && arg.getOwner() == entry;
    if (!isEntryArgument) {
        return {};
    }
    const unsigned argIndex = arg.getArgNumber();
    return argIndex < call.getNumOperands() ? call.getOperand(argIndex) : Value();
}

static SmallVector<uint64_t> getHelperScaleAddresses(
    Value payload, Value callerPayload, const Buffer2MemInfoMap& bufferInfo)
{
    auto mayRebind = [](Value tile) {
        return tile && llvm::any_of(tile.getUsers(), [](Operation* user) { return isa<TAssignOp, TPopOp>(user); });
    };
    const bool canRebind = mayRebind(payload) || mayRebind(callerPayload);
    if (canRebind) {
        return {};
    }
    if (callerPayload) {
        return getMxScaleAddresses(callerPayload, bufferInfo);
    }
    auto alloc = payload.getDefiningOp<AllocTileOp>();
    auto address = alloc ? getKnownPhysicalAddress(alloc.getAddr()) : std::nullopt;
    return address ? SmallVector<uint64_t>{*address >> kMxScaleAddressShift} : SmallVector<uint64_t>();
}

} // namespace

// ============================================================================
// 1. 构建入口
// ============================================================================
void PTOIRTranslator::Build(FusionRegionModel fusionRegionModel, bool inspectHelperBodies)
{
    fusionRegionModel_ = fusionRegionModel;
    inspectHelperBodies_ = inspectHelperBodies;
    func_.walk([this](Operation* op) {
        const bool mxCall = isa<func::CallOp>(op) && mayReadA5MxScaleInCall(op, inspectHelperBodies_);
        tracksMxScale_ |= isMxTileOp(op) || mxCall;
        return tracksMxScale_ ? WalkResult::interrupt() : WalkResult::advance();
    });
    Region& funcRegion = func_.getBody();
    UpdateKernelArgMemInfo();
    CollectTPopBindings();
    RecursionIR(&funcRegion);
    // Value-level clients (e.g. identity TMOV removal) have no program
    // point. A rebound value must not look like a single fixed address.
    for (auto& info : previousBindings_) {
        buffer2MemInfoMap_[info->baseBuffer].push_back(std::move(info));
    }
    previousBindings_.clear();
}

void PTOIRTranslator::CollectTPopBindings()
{
    TPopSlotAnalysis slots;
    slots.build(func_);
    func_.walk([this, &slots](TPopOp pop) {
        Value tile = pop.getTile();
        auto bindings = slots.lookup(pop.getOperation());
        if (bindings.empty()) {
            return;
        }
        Block* owner = tile.getParentBlock();
        if (owner != pop->getBlock()) {
            conditionalBindings_[tile] = false;
        }
        for (const auto& info : bindings) {
            auto snapshot = info.clone();
            popBindings_[tile].push_back(snapshot.get());
            opAccessMemInfos_.push_back(std::move(snapshot));
        }
    });
}

void PTOIRTranslator::ApplyTPopBindings(Operation* op)
{
    // A nested rebind may be bypassed, or reach an earlier use on another
    // trip. Include all of its physical alternatives at every use, even in a
    // view captured before the first lexical rebind.
    if (!conditionalBindings_.empty()) {
        for (Value operand : op->getOperands()) {
            auto joined = conditionalBindings_.find(operand);
            if (joined == conditionalBindings_.end()) {
                continue;
            }
            if (joined->second) {
                continue;
            }
            joined->second = true;
            auto& infos = buffer2MemInfoMap_[operand];
            if (infos.empty()) {
                auto space = getTileAddressSpace(cast<TileBufType>(operand.getType()));
                infos.push_back(std::make_unique<BaseMemInfo>(
                    operand, operand, space, SmallVector<uint64_t>{0}, 0, false, true));
            }
            for (const BaseMemInfo* candidate : popBindings_[operand]) {
                auto copy = candidate->clone();
                copy->tpop.dropPosition();
                appendUniqueMemInfo(infos, std::move(copy));
            }
        }
    }
    auto pop = dyn_cast<TPopOp>(op);
    if (!pop || conditionalBindings_.contains(pop.getTile())) {
        return;
    }
    auto found = popBindings_.find(pop.getTile());
    if (found == popBindings_.end()) {
        return;
    }
    // A same-block TPOP overwrites the descriptor. Earlier instructions can
    // still point directly at its old record, so retain ownership until the
    // entire SyncIR is discarded.
    auto& current = buffer2MemInfoMap_[pop.getTile()];
    for (auto& info : current) {
        // An unbound declare_tile is only a placeholder, with no physical
        // address to contribute to the value-level map after the walk.
        if (!info->tpop.pop && pop.getTile().getDefiningOp<DeclareTileOp>()) {
            opAccessMemInfos_.push_back(std::move(info));
        } else {
            previousBindings_.push_back(std::move(info));
        }
    }
    current.clear();
    for (const BaseMemInfo* candidate : found->second) {
        if (candidate->tpop.pop == op) {
            current.push_back(candidate->clone());
        }
    }
}

// ============================================================================
// 2. 更新 Kernel 参数内存信息
// ============================================================================
void PTOIRTranslator::UpdateKernelArgMemInfo()
{
    for (Value funcArg : func_.getArguments()) {
        Type argType = funcArg.getType();
        auto space = pto::AddressSpace::Zero;
        uint64_t sizeInBytes = 0;
        SmallVector<uint64_t> baseAddresses{0};
        bool aliasesUnknownRange = false;

        if (auto ptrType = dyn_cast<pto::PtrType>(argType)) {
            space = ptrType.getMemorySpace().getAddressSpace();
        } else if (auto tileType = dyn_cast<pto::TileBufType>(argType)) {
            space = getTileAddressSpace(tileType);
            sizeInBytes = getTileBufferFootprintBytes(tileType);
        } else if (auto convType = dyn_cast<pto::ConvTileBufType>(argType)) {
            // A conv tile argument can carry TLOAD-to-TIMG2COL dependencies.
            space = pto::AddressSpace::MAT;
            if (auto attr = dyn_cast_or_null<pto::AddressSpaceAttr>(convType.getMemorySpace())) {
                space = attr.getAddressSpace();
            }
            sizeInBytes = getConvTileFootprintBytes(convType);
        } else if (auto multiType = dyn_cast<pto::MultiTileBufType>(argType)) {
            const pto::TileBufType slotType = multiType.getSlotType();
            space = getTileAddressSpace(slotType);
            sizeInBytes = getTileBufferFootprintBytes(slotType);
            // The slot starts are relative to the argument's unknown physical base.
            auto offsets = getExplicitMultiTileSlotOffsets(multiType, getTargetArch(func_));
            aliasesUnknownRange = failed(offsets);
            if (!aliasesUnknownRange) {
                baseAddresses.clear();
                for (int64_t offset : *offsets) {
                    baseAddresses.push_back(static_cast<uint64_t>(offset));
                }
            }
        } else if (auto viewType = dyn_cast<pto::TensorViewType>(argType)) {
            space = pto::AddressSpace::GM;
            sizeInBytes = getStaticBufferSizeInBytes(viewType.getShape(), viewType.getElementType());
        } else if (auto partitionType = dyn_cast<pto::PartitionTensorViewType>(argType)) {
            space = pto::AddressSpace::GM;
            sizeInBytes = getStaticBufferSizeInBytes(partitionType.getShape(), partitionType.getElementType());
        } else {
            continue;
        }

        buffer2MemInfoMap_[funcArg].emplace_back(std::make_unique<BaseMemInfo>(
            funcArg, funcArg, space, std::move(baseAddresses), sizeInBytes, false, aliasesUnknownRange));
    }
}

// ============================================================================
// 3. 递归遍历 IR (核心分发逻辑)
// ============================================================================

// 各分发函数返回 std::nullopt 表示该 op 不属于本类别，需继续尝试后续类别；
// 返回 WalkResult 表示已匹配并处理完毕（保持原 if/else-if 链的互斥语义）。

// --- Case A: 内存分配 (AllocTile / AllocMultiTile / Declare*) ---
std::optional<WalkResult>
PTOIRTranslator::dispatchAllocOp(Operation *op) {
  if (auto allocOp = dyn_cast<pto::AllocTileOp>(op)) {
    if (failed(UpdateAllocTileOpMemInfo(allocOp))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  }
  if (auto allocMultiOp = dyn_cast<pto::AllocMultiTileOp>(op)) {
    if (failed(UpdateAllocMultiTileOpMemInfo(allocMultiOp))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  }
  if (auto declareOp = dyn_cast<pto::DeclareTileOp>(op)) {
    if (failed(UpdateDeclareTileOpMemInfo(declareOp))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  }
  if (auto declareGlobalOp = dyn_cast<pto::DeclareGlobalOp>(op)) {
    if (failed(UpdateDeclareGlobalOpMemInfo(declareGlobalOp))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  }
  return std::nullopt;
}

// --- Case B: 别名/视图操作 ---
std::optional<WalkResult>
PTOIRTranslator::dispatchAliasViewOp(Operation *op) {
  if (auto makeViewOp = dyn_cast<pto::MakeTensorViewOp>(op)) {
    UpdateMakeTensorViewAliasBufferInfo(makeViewOp);
  } else if (auto subViewOp = dyn_cast<pto::PartitionViewOp>(op)) {
    UpdatePartitionViewAliasBufferInfo(subViewOp);
  } else if (auto addPtrOp = dyn_cast<pto::AddPtrOp>(op)) {
    UpdateAliasBufferInfo(addPtrOp.getResult(), addPtrOp.getPtr());
  } else if (auto castPtrOp = dyn_cast<pto::CastPtrOp>(op)) {
    if (isa<pto::PtrType>(castPtrOp.getInput().getType()) &&
        isa<pto::PtrType>(castPtrOp.getResult().getType())) {
      UpdateAliasBufferInfo(castPtrOp.getResult(), castPtrOp.getInput());
    } else if (isa<pto::PtrType>(castPtrOp.getInput().getType()) &&
               isa<IntegerType>(castPtrOp.getResult().getType())) {
      UpdateAliasBufferInfo(castPtrOp.getResult(), castPtrOp.getInput());
    } else if (isa<IntegerType>(castPtrOp.getInput().getType()) &&
               isa<pto::PtrType>(castPtrOp.getResult().getType()) &&
               failed(UpdateIntegerToPtrCastMemInfo(castPtrOp))) {
      return WalkResult::interrupt();
    }
  } else if (auto subViewOp = dyn_cast<pto::SubViewOp>(op)) {
    UpdateTileSubViewAliasBufferInfo(subViewOp);
  } else if (auto multiGet = dyn_cast<pto::MultiTileGetOp>(op)) {
    UpdateMultiTileGetAliasBufferInfo(multiGet);
  } else if (op->getNumResults() == 1 && getTileViewSource(op->getResult(0))) {
    UpdateAliasBufferInfo(op->getResult(0), getTileViewSource(op->getResult(0)));
  } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
    UpdateAliasBufferInfo(select.getResult(), select.getTrueValue());
    UpdateAliasBufferInfo(select.getResult(), select.getFalseValue());
    DropAmbiguousPosition(select.getResult());
  } else {
    return std::nullopt;
  }
  return WalkResult::advance();
}

// --- Case C/D: 控制流 (SCF)、同步宏指令、调用与计算指令 ---
std::optional<WalkResult> PTOIRTranslator::dispatchControlAndComputeOp(Operation* op)
{
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        UpdateForOpInfo(forOp);
        return WalkResult::skip();
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
        UpdateWhileOpInfo(whileOp);
        return WalkResult::skip();
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        UpdateIfOpInfo(ifOp);
        return WalkResult::skip();
    }
    if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
        UpdateYieldOpInfo(yieldOp);
    } else if (getSyncMacroModel(op)) {
        UpdateMacroOpInfo(op);
    } else if (isa<CallOpInterface>(op)) {
        // A modeled helper already carries the call in its compound node.
        auto callOp = dyn_cast<func::CallOp>(op);
        if (!callOp || !UpdateHelperCallInfo(callOp)) {
            auto opaqueCall = std::make_unique<PlaceHolderInstanceElement>(index++, 0);
            opaqueCall->elementOp = op;
            syncIR_.emplace_back(std::move(opaqueCall));
        }
    } else if (isa<pto::OpPipeInterface>(op)) {
        // --- Case D: 带有 OpPipeInterface 的计算/搬运指令 ---
        UpdatePTOOpInfo(op);
    } else {
        return std::nullopt;
    }
    return WalkResult::advance();
}

bool PTOIRTranslator::isAtomicVectorFusion(pto::FusionRegionOp region) const
{
    if (!pto::isTargetArchA5(region.getOperation())) {
        return false;
    }
    bool hasVectorOp = false;
    for (Operation& member : region.getBody().front()) {
        if (isa<pto::YieldOp, pto::AllocTileOp>(&member)) {
            continue;
        }
        // A locally computed slot would not dominate a boundary flag. Calls,
        // control flow and macro phases require their original internal order.
        if (member.getNumRegions() != 0 || isa<CallOpInterface, pto::MultiTileGetOp>(&member) ||
            getSyncMacroModel(&member)) {
            return false;
        }
        PipelineType pipe = getOpPipeline(&member);
        if (pipe == PipelineType::PIPE_V) {
            if (!isa<pto::PTO_DpsInitOpInterface>(&member) || !isa<MemoryEffectOpInterface>(&member)) {
                return false;
            }
            hasVectorOp = true;
        } else if (pipe != PipelineType::PIPE_UNASSIGNED || !isMemoryEffectFree(&member)) {
            return false;
        }
    }
    return hasVectorOp;
}

void PTOIRTranslator::UpdateFusionRegionOpInfo(pto::FusionRegionOp region)
{
    unsigned firstIndex = index;
    size_t first = syncIR_.size();
    bool atomic = fusionRegionModel_ == FusionRegionModel::AtomicVector && isAtomicVectorFusion(region);
    RecursionIR(&region.getBody());
    auto yield = cast<pto::YieldOp>(region.getBody().front().getTerminator());
    for (auto [result, source] : llvm::zip(region.getOutputs(), yield.getValues())) {
        UpdateAliasBufferInfo(result, source);
    }
    if (!atomic || first == syncIR_.size()) {
        return;
    }

    SmallVector<const BaseMemInfo*> defs;
    SmallVector<const BaseMemInfo*> uses;
    SmallVector<const BaseMemInfo*> columnBroadcastReads;
    for (size_t i = first; i < syncIR_.size(); ++i) {
        auto* compound = dyn_cast<CompoundInstanceElement>(syncIR_[i].get());
        if (!compound || compound->kPipeValue != PipelineType::PIPE_V || compound->macroOpInstanceId != -1 ||
            compound->ufInfo.role != UFRole::None) {
            return;
        }
        DepBaseMemInfoPairVec dependencies;
        if (memAnalyzer_.DepBetween(compound->defVec, columnBroadcastReads, dependencies)) {
            // This group needs an internal PIPE_ALL before storage reuse, so
            // keep the member anchors where that barrier must be emitted.
            return;
        }
        sync_detail::collectColumnBroadcastReads(compound, columnBroadcastReads);
        // Keep internal temporaries too: their planned storage may alias an
        // access outside this group even when the SSA value does not escape.
        llvm::append_range(defs, compound->defVec);
        llvm::append_range(uses, compound->useVec);
    }
    auto compound = std::make_unique<CompoundInstanceElement>(
        firstIndex, std::move(defs), std::move(uses), PipelineType::PIPE_V, region->getName());
    compound->elementOp = region.getOperation();
    compound->compoundCoreType = TCoreType::VECTOR;
    foldedFusionNodeCount_ += syncIR_.size() - first - 1;
    syncIR_.resize(first);
    syncIR_.push_back(std::move(compound));
    index = firstIndex + 1;
}

void PTOIRTranslator::RecursionIR(Region* region)
{
    auto result = region->walk<WalkOrder::PreOrder>([this](Operation* op) {
        if (!popBindings_.empty()) {
            ApplyTPopBindings(op);
        }
        if (auto fusion = dyn_cast<pto::FusionRegionOp>(op)) {
            UpdateFusionRegionOpInfo(fusion);
            return WalkResult::skip();
        }
        // 保持原有 if/else-if 链的互斥匹配顺序：A 内存分配 → B 别名/视图 →
        // C/D 控制流与计算指令，任一类别命中后不再尝试后续类别。
        if (auto allocResult = dispatchAllocOp(op)) {
            return *allocResult;
        }
        if (auto aliasResult = dispatchAliasViewOp(op)) {
            return *aliasResult;
        }
        if (auto controlResult = dispatchControlAndComputeOp(op)) {
            return *controlResult;
        }
        return WalkResult::advance();
    });
    if (result == WalkResult::interrupt()) {
        llvm_unreachable("PTO InjectSync Traverse IR Failed!");
    }
}

// ============================================================================
// 4. 处理本地 tile 分配
// ============================================================================
static std::unique_ptr<BaseMemInfo> getAllocTileInfo(pto::AllocTileOp op)
{
    Value tile = op.getResult();
    uint64_t bytes = 0;
    auto space = pto::AddressSpace::MAT;
    if (auto type = dyn_cast<pto::TileBufType>(tile.getType())) {
        bytes = getTileBufferFootprintBytes(type);
        space = getTileAddressSpace(type);
    } else if (auto convType = dyn_cast<pto::ConvTileBufType>(tile.getType())) {
        bytes = getConvTileFootprintBytes(convType);
    }
    // An unresolved explicit address may overlap any local allocation in
    // this space, unlike an allocation without an address (issue #1620).
    auto address = op.getAddr() ? getKnownPhysicalAddress(op.getAddr()) : std::nullopt;
    bool local = isLocalAddressSpace(space);
    bool unknown = local && ((op.getAddr() && !address) || bytes == 0);
    return std::make_unique<BaseMemInfo>(
        tile, tile, space, SmallVector<uint64_t>{address.value_or(0)}, bytes, local && address.has_value(), unknown);
}

LogicalResult PTOIRTranslator::UpdateAllocTileOpMemInfo(pto::AllocTileOp op)
{
    auto info = getAllocTileInfo(op);
    if (info->allocateSize == 0 && !popBindings_.contains(op.getResult())) {
        return failure();
    }
    buffer2MemInfoMap_[op.getResult()].push_back(std::move(info));
    return success();
}

LogicalResult PTOIRTranslator::UpdateAllocMultiTileOpMemInfo(AllocMultiTileOp op)
{
    Value result = op.getResult();
    const auto multiType = op.getResult().getType();
    const auto slotType = multiType.getSlotType();
    const uint64_t slotBytes = getTileBufferFootprintBytes(slotType);
    if (slotBytes == 0) {
        return failure();
    }

    const auto space = getTileAddressSpace(slotType);
    SmallVector<uint64_t> addresses;
    bool hasKnownAddresses = false;
    if (auto planned = op->getAttrOfType<DenseI64ArrayAttr>(kPtoMultiBufferAddrsAttrName)) {
        const bool hasAllSlots = planned.size() == multiType.getCount();
        if (!hasAllSlots) {
            return op.emitError("planned address count does not match slot count");
        }
        for (int64_t address : planned.asArrayRef()) {
            addresses.push_back(static_cast<uint64_t>(address));
        }
        hasKnownAddresses = true;
    } else if (Value base = op.getAddr()) {
        auto offsets = getExplicitMultiTileSlotOffsets(multiType, getTargetArch(op));
        if (failed(offsets)) {
            return op.emitError("requires a static slot shape and representable slot offsets");
        }
        auto knownBase = getKnownPhysicalAddress(base);
        const auto lastOffset = static_cast<uint64_t>(offsets->back());
        const auto maxBase = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - lastOffset;
        hasKnownAddresses = knownBase && *knownBase <= maxBase;
        const uint64_t baseAddress = hasKnownAddresses ? *knownBase : 0;
        for (int64_t offset : *offsets) {
            addresses.push_back(baseAddress + static_cast<uint64_t>(offset));
        }
    }

    if (addresses.empty()) {
        return op.emitError("requires planner-assigned slot addresses or a level3 base");
    }
    const bool local = isLocalAddressSpace(space);
    auto info = std::make_unique<BaseMemInfo>(
        result, result, space, std::move(addresses), slotBytes, hasKnownAddresses && local,
        !hasKnownAddresses && local);
    buffer2MemInfoMap_[result].emplace_back(std::move(info));
    return success();
}

LogicalResult
PTOIRTranslator::UpdateDeclareTileOpMemInfo(pto::DeclareTileOp op) {
  Value result = op.getTile();
  auto tileType = dyn_cast<pto::TileBufType>(result.getType());
  if (!tileType) {
    return op.emitError("requires a tile_buf result for sync analysis");
  }

  uint64_t sizeInBytes = getTileBufferFootprintBytes(tileType);
  if (sizeInBytes == 0 && !popBindings_.contains(result)) {
    return failure();
  }

  pto::AddressSpace space = pto::AddressSpace::MAT;
  if (auto attr = dyn_cast_or_null<pto::AddressSpaceAttr>(
          tileType.getMemorySpace())) {
    space = attr.getAddressSpace();
  }

  auto info = std::make_unique<BaseMemInfo>(
      result, result, space, SmallVector<uint64_t>{0}, sizeInBytes, false, sizeInBytes == 0);
  buffer2MemInfoMap_[result].emplace_back(info->clone());
  return success();
}

LogicalResult
PTOIRTranslator::UpdateDeclareGlobalOpMemInfo(pto::DeclareGlobalOp op) {
  Value res = op.getEntry();
  auto tensorViewType = dyn_cast<pto::TensorViewType>(res.getType());
  if (!tensorViewType) {
    return failure();
  }

  uint64_t sizeInBytes = 0;
  ArrayRef<int64_t> shape = tensorViewType.getShape();
  bool isStatic = llvm::all_of(shape, [](int64_t dim) {
    return dim != ShapedType::kDynamic;
  });
  if (isStatic) {
    int64_t elemSize = static_cast<int64_t>(
        pto::getPTOStorageElemByteSize(tensorViewType.getElementType()));
    if (elemSize == 0) {
      return failure();
    }
    int64_t numElements = 1;
    for (int64_t dim : shape) {
      numElements *= dim;
    }
    sizeInBytes = static_cast<uint64_t>(numElements * elemSize);
  }

  // declare_global is a symbolic GM entry placeholder whose address gets bound
  // later by talloc/tpop. Using the SSA result as both base/root lets
  // partition_view/tstore/tload and tpush/tpop share one alias chain so
  // InsertSync can recover the GM-slot handshake ordering.
  auto newMemInfo = std::make_unique<BaseMemInfo>(
      res,
      res,
      pto::AddressSpace::GM,
      SmallVector<uint64_t>{0},
      sizeInBytes);

  buffer2MemInfoMap_[res].emplace_back(newMemInfo->clone());
  return success();
}

// ============================================================================
// 5. [P0 修改] 更新 PTO Op 信息 (通用接口版)
// ============================================================================
void PTOIRTranslator::UpdatePTOOpInfo(Operation *op) {
  // 1. 获取流水线类型 (现在通过 Interface)
  UpdatePTOOpInfoWithPipeline(op, getOpPipeline(op));
}

bool PTOIRTranslator::appendMxScaleRead(
    Operation* op, OpOperand* operand, SmallVectorImpl<const BaseMemInfo*>& reads)
{
    if (!tracksMxScale_ || !operand || !isScalingTile(operand->get())) {
        return false;
    }
    bool modeled = false;
    auto appendRead = [this, operand, &reads, &modeled](
        OpOperand& scale, Value lhs, Value rhs, MxScaleBank bank, bool isGemv) {
        // Operand identity keeps the two banks distinct when both uses name the same SSA value.
        if (&scale == operand) {
            Value payload = bank == MxScaleBank::Left ? lhs : rhs;
            auto addresses = getMxScaleAddresses(payload, buffer2MemInfoMap_);
            constexpr bool boundDynamicValid = false;
            const uint64_t size = getA5MxScaleReadSize(lhs, rhs, bank, isGemv, boundDynamicValid);
            appendOwnedAccess(makeScaleAddressRecord(scale.get(), std::move(addresses), size, bank), reads);
            modeled = true;
        }
    };
    forEachMxScaleRead(op, appendRead);
    return modeled;
}

void PTOIRTranslator::UpdatePTOOpInfoWithPipeline(Operation* op, pto::PipelineType pipe, bool skipIfNoMemInfo)
{
    // 如果 Op 不属于任何关心的流水线，直接跳过，不建立 Sync 节点
    if (pipe == pto::PipelineType::PIPE_UNASSIGNED) {
        return;
    }

    SmallVector<const BaseMemInfo*> defVec;
    SmallVector<const BaseMemInfo*> useVec;
    // 2. [关键] 使用 MemoryEffects 接口自动获取读写依赖
    if (auto memEffect = dyn_cast<MemoryEffectOpInterface>(op)) {
        MemoryEffectVector effects;
        memEffect.getEffects(effects);
        for (auto& effect : effects) {
            Value val = effect.getValue();
            if (!val) {
                continue;
            }

            // 只有当 Value 在我们的 BufferMap 中有记录时，才视为有效依赖
            // (过滤掉比如 Loop Iterator 或其他标量)
            if (isa<MemoryEffects::Read>(effect.getEffect())) {
                auto* operand = effect.getEffectValue<OpOperand*>();
                if (appendMxScaleRead(op, operand, useVec)) {
                    continue;
                }
                if (!UpdateTExtractReadRegion(op, val, useVec)) {
                    UpdateDefUseVec({val}, useVec, op);
                }
            } else if (isa<MemoryEffects::Write>(effect.getEffect())) {
                UpdateDefUseVec({val}, defVec, op);
            }
        }
    } else {
        // 如果算子有 Pipe 属性但没实现 MemoryEffects，这是一个定义错误
        // 我们可以打印个 Warning 或者保持为空 (认为无副作用)
        LLVM_DEBUG(llvm::dbgs() << "Warning: Op " << op->getName() << " has Pipe but no MemoryEffects interface.\n");
    }

    const bool hasNoAccess = defVec.empty() && useVec.empty();
    if (skipIfNoMemInfo && hasNoAccess) {
        return;
    }

    // 3. 构建 Compound Node
    auto compoundElement = std::make_unique<CompoundInstanceElement>(index, defVec, useVec, pipe, op->getName());
    compoundElement->elementOp = op;
    populateUFInfo(op, *compoundElement);

    // 4. 设置 Core Type (用于区分 Cube/Vector 资源)
    // Matmul (M) 和 L1->L0 搬运 (MTE1) 通常涉及 Cube 资源
    if (pipe == pto::PipelineType::PIPE_M || pipe == pto::PipelineType::PIPE_MTE1) {
        compoundElement->compoundCoreType = pto::TCoreType::CUBE;
    } else {
        // MTE2, MTE3, Vector 归类为 Vector Core (或者对应 MTE 资源)
        compoundElement->compoundCoreType = pto::TCoreType::VECTOR;
    }

    syncIR_.emplace_back(std::move(compoundElement));
    index++;
}

void PTOIRTranslator::AppendMacroRangeInfos(ArrayRef<SyncMacroRange> ranges, SmallVector<const BaseMemInfo*>& vec)
{
    for (const SyncMacroRange& range : ranges) {
        if (!range.anchor || !buffer2MemInfoMap_.contains(range.anchor)) {
            continue;
        }
        const bool modelKnown = range.sizeBytes != 0;
        for (auto& memInfo : buffer2MemInfoMap_[range.anchor]) {
            auto copy = memInfo->clone();
            copy->gmWindow = std::nullopt;
            // Macro scratch can extend past the slot's physical extent.
            copy->tpop.dropPosition();
            // 派生 scratch 已超出锚点自身视图描述符覆盖的字节，锚点的
            // 行/槽位不相交证明（areDisjointSubviewSlots 等）对派生范围不成立：
            // 改挂根分配以禁用这些证明，保留按区间的保守判定。
            if (memInfo->rootBuffer) {
                copy->baseBuffer = memInfo->rootBuffer;
            }
            // 只有当锚点记录精确落在视图起点（单一基址、非包络、解析精确）
            // 且布局已知时才收窄为有限区间。动态偏移视图的记录是父缓冲区
            // 包络（基址并非视图实际起点，嵌套静态 subview 也会继承该标记），
            // 多段 boxed 记录无法界定线性派生的连续区域：这些情形连同布局
            // 未知一起退回零尺寸"未知范围"，由 MemAlias 保守判定可能别名。
            bool narrowed = false;
            if (modelKnown && !copy->impreciseBase && !copy->aliasesUnknownRange && copy->baseAddresses.size() == 1) {
                uint64_t shifted = 0;
                if (!__builtin_add_overflow(copy->baseAddresses.front(), range.offsetBytes, &shifted)) {
                    copy->baseAddresses.clear();
                    copy->baseAddresses.push_back(shifted);
                    copy->allocateSize = range.sizeBytes;
                    narrowed = true;
                }
            }
            if (!narrowed) {
                if (!copy->baseAddresses.empty()) {
                    uint64_t first = copy->baseAddresses.front();
                    copy->baseAddresses.clear();
                    copy->baseAddresses.push_back(first);
                }
                copy->allocateSize = 0;
            }
            vec.push_back(copy.get());
            opAccessMemInfos_.push_back(std::move(copy));
        }
    }
}

void PTOIRTranslator::MakeMacroCompound(
    Operation* op, PipelineType pipe, ValueRange defValues, ValueRange useValues, ArrayRef<SyncMacroRange> defRanges,
    ArrayRef<SyncMacroRange> useRanges, int macroPhaseId)
{
    SmallVector<const BaseMemInfo*> defVec;
    SmallVector<const BaseMemInfo*> useVec;
    UpdateDefUseVec(defValues, defVec, op);
    UpdateDefUseVec(useValues, useVec, op);
    AppendMacroRangeInfos(defRanges, defVec);
    AppendMacroRangeInfos(useRanges, useVec);

    auto compoundElement =
        std::make_unique<CompoundInstanceElement>(index, std::move(defVec), std::move(useVec), pipe, op->getName());
    compoundElement->elementOp = op;
    compoundElement->macroOpInstanceId = macroPhaseId;
    compoundElement->compoundCoreType = pipe == PipelineType::PIPE_M ? pto::TCoreType::CUBE : pto::TCoreType::VECTOR;
    syncIR_.emplace_back(std::move(compoundElement));
    index++;
}

void PTOIRTranslator::UpdateMacroOpInfo(Operation *op) {
  auto model = getSyncMacroModel(op);
  if (!model) {
    return;
  }
  for (const auto &phase : model->phases) {
      MakeMacroCompound(
          op, phase.pipe, ValueRange(phase.defValues), ValueRange(phase.useValues), phase.defRanges, phase.useRanges,
          phase.phaseId);
  }
}

void PTOIRTranslator::appendHelperScaleReads(
    func::CallOp call, func::FuncOp callee, llvm::DenseSet<OpOperand*>& mxUses,
    SmallVectorImpl<const BaseMemInfo*>& reads)
{
    constexpr bool inspectHelperBodies = true;
    const auto kind = classifyA5MxScaleCall(call, inspectHelperBodies);
    if (kind == A5MxScaleCallKind::Opaque) {
        appendOwnedAccess(makeUnknownTileAddress({}, AddressSpace::SCALING), reads);
    }
    if (kind != A5MxScaleCallKind::Modeled) {
        return;
    }
    auto recordRead = [this, call, callee, &mxUses, &reads](
        OpOperand& scale, Value lhs, Value rhs, MxScaleBank bank, bool isGemv) {
        mxUses.insert(&scale);
        Value callerScale = getCallerTile(call, callee, scale.get());
        Value payload = bank == MxScaleBank::Left ? lhs : rhs;
        Value callerPayload = getCallerTile(call, callee, payload);
        auto addresses = getHelperScaleAddresses(payload, callerPayload, buffer2MemInfoMap_);
        constexpr bool boundDynamicValid = false;
        const uint64_t size = getA5MxScaleReadSize(lhs, rhs, bank, isGemv, boundDynamicValid);
        appendOwnedAccess(makeScaleAddressRecord(callerScale, std::move(addresses), size, bank), reads);
    };
    callee.walk([&recordRead](Operation* op) { forEachMxScaleRead(op, recordRead); });
}

static bool onlyUsesMxScale(func::FuncOp callee, unsigned index, const llvm::DenseSet<OpOperand*>& mxUses)
{
    if (mxUses.empty()) {
        return false;
    }
    Value formal = callee.getArgument(index);
    return !formal.use_empty() && llvm::all_of(formal.getUses(), [&mxUses](OpOperand& use) {
        return mxUses.contains(&use);
    });
}

static StringRef getHelperEffect(ArrayAttr effects, unsigned index)
{
    if (effects) {
        if (auto effect = dyn_cast<StringAttr>(effects[index])) {
            return effect.getValue();
        }
    }
    return "readwrite";
}

void PTOIRTranslator::appendHelperOperandEffects(
    Value operand, Operation* call, StringRef effect, bool a5Cube,
    SmallVector<const BaseMemInfo*>& defs, SmallVector<const BaseMemInfo*>& uses)
{
    if (effect == "read" || effect == "readwrite") {
        UpdateDefUseVec({operand}, uses, call);
    }
    if (effect == "write" || effect == "readwrite") {
        if (a5Cube && isScalingTile(operand)) {
            appendOwnedAccess(makeUnknownTileAddress(operand, AddressSpace::SCALING), defs);
        } else {
            UpdateDefUseVec({operand}, defs, call);
        }
    }
}

bool PTOIRTranslator::UpdateHelperCallInfo(func::CallOp callOp)
{
    if (hasHelperCallFences(callOp)) {
        return false;
    }
    func::FuncOp callee = lookupSyncHelper(callOp);
    auto pipe = callee ? getSyncHelperPipe(callee) : std::nullopt;
    if (!pipe || *pipe == PipelineType::PIPE_UNASSIGNED) {
        return false;
    }

    SmallVector<const BaseMemInfo*> defVec;
    SmallVector<const BaseMemInfo*> useVec;
    llvm::DenseSet<OpOperand*> mxUses;
    const bool a5Cube = *pipe == PipelineType::PIPE_M && isTargetArchA5(callOp);
    if (a5Cube && inspectHelperBodies_) {
        appendHelperScaleReads(callOp, callee, mxUses, useVec);
    } else if (a5Cube) {
        appendOwnedAccess(makeUnknownTileAddress({}, AddressSpace::SCALING), useVec);
    }
    auto effects = callee->getAttrOfType<ArrayAttr>(kTileOpEffectsAttr);
    const bool preciseEffects = effects && effects.size() == callOp.getNumOperands();
    for (OpOperand& callOperand : callOp->getOpOperands()) {
        Value operand = callOperand.get();
        const unsigned operandIndex = callOperand.getOperandNumber();
        const bool memoryOperand = isSyncHelperMemoryOperand(operand.getType());
        if (!memoryOperand || onlyUsesMxScale(callee, operandIndex, mxUses)) {
            continue;
        }
        const StringRef effect = getHelperEffect(preciseEffects ? effects : ArrayAttr(), operandIndex);
        appendHelperOperandEffects(operand, callOp, effect, a5Cube, defVec, useVec);
    }
    const bool hasNoAccess = defVec.empty() && useVec.empty();
    if (hasNoAccess) {
        return false;
    }

    auto compoundElement = std::make_unique<CompoundInstanceElement>(index, defVec, useVec, *pipe, callOp->getName());
    compoundElement->elementOp = callOp;
    compoundElement->compoundCoreType = getSyncHelperCoreType(*pipe);
    syncIR_.emplace_back(std::move(compoundElement));
    index++;
    return true;
}

// ============================================================================
// 6. [P0 修改] 获取 Op 的 Pipeline 类型
// ============================================================================
pto::PipelineType PTOIRTranslator::getOpPipeline(Operation *op) const {
  // 1. 优先尝试通过接口获取
  if (auto pipeOp = dyn_cast<pto::OpPipeInterface>(op)) {
    // 注意：假设 pto::Pipe (ODS Enum) 和 pto::PipelineType (C++ Enum) 的数值定义是一致的
    // 或者在这里做一个 switch-case 映射
    // 目前假设直接 cast 是安全的 (0=S, 1=V, 2=M ...)
    return static_cast<pto::PipelineType>(pipeOp.getPipe());
  }
  // 2. 如果没实现接口，返回 Unassigned
  return pto::PipelineType::PIPE_UNASSIGNED;
}

// ============================================================================
// 7. 控制流处理 (SCF Support)
// ============================================================================

void PTOIRTranslator::DropAmbiguousPosition(Value result)
{
    auto found = buffer2MemInfoMap_.find(result);
    if (found == buffer2MemInfoMap_.end()) {
        return;
    }
    auto& infos = found->second;
    if (infos.empty()) {
        return;
    }
    const auto& first = infos.front()->tpop;
    // Absolute slot candidates can differ even for a single position.
    auto differs = [&first](const auto& info) {
        const auto& pos = info->tpop;
        return pos.origin != first.origin || pos.index != first.index || pos.loop != first.loop ||
               pos.count != first.count || pos.stride != first.stride;
    };
    if (llvm::any_of(infos, differs)) {
        for (auto& info : infos) {
            info->tpop.dropPosition();
        }
    }
}

// At loop entry UpdateFusionRegionOpInfo has not visited the backedge yet.
// Follow the same result-to-yield mapping without translating the body twice.
static Value getFusionYieldSource(Value tile)
{
    auto group = tile.getDefiningOp<pto::FusionRegionOp>();
    if (!group) {
        return {};
    }
    auto yield = dyn_cast<pto::YieldOp>(group.getBody().front().getTerminator());
    if (!yield) {
        return {};
    }
    for (auto [output, source] : llvm::zip(group.getOutputs(), yield.getValues())) {
        if (output == tile) {
            return source;
        }
    }
    return {};
}

// Collect every root reachable along init and backedge paths before visiting
// the loop body. The union is a fixed point even for cyclic iter_args: each
// descriptor contributes its own bindings and source edges exactly once.
bool PTOIRTranslator::UpdateCarriedTileInfo(Value result)
{
    auto type = dyn_cast<pto::TileBufType>(result.getType());
    if (!type || popBindings_.empty()) {
        return false;
    }
    SmallVector<Value> pending{result};
    llvm::DenseSet<Value> visited;
    SmallVector<std::unique_ptr<BaseMemInfo>> candidates;
    bool unknown = false;
    bool throughSubview = false;
    while (!pending.empty()) {
        Value tile = pending.pop_back_val();
        if (!tile || !visited.insert(tile).second) {
            continue;
        }
        auto bindings = popBindings_.find(tile);
        if (bindings != popBindings_.end()) {
            for (const BaseMemInfo* candidate : bindings->second) {
                appendUniqueMemInfo(candidates, candidate->clone(result));
            }
            if (tile.getDefiningOp<DeclareTileOp>()) {
                continue;
            }
        }
        if (auto it = buffer2MemInfoMap_.find(tile); it != buffer2MemInfoMap_.end()) {
            for (const auto& info : it->second) {
                appendUniqueMemInfo(candidates, info->clone(result));
            }
            continue;
        }
        if (auto alloc = tile.getDefiningOp<AllocTileOp>()) {
            appendUniqueMemInfo(candidates, getAllocTileInfo(alloc)->clone(result));
            continue;
        }
        if (Value source = getFusionYieldSource(tile)) {
            pending.push_back(source);
            continue;
        }
        // A view on a not-yet-visited backedge may accumulate a different
        // offset on every trip. Retain the entire enclosing allocation.
        throughSubview |= static_cast<bool>(tile.getDefiningOp<SubViewOp>());
        auto sources = getTileSources(tile);
        unknown |= sources.edges.empty();
        for (const auto& edge : sources.edges) {
            pending.push_back(edge.source);
        }
    }
    if (llvm::none_of(candidates, [](const auto& info) { return info->tpop.pop != nullptr; })) {
        return false;
    }
    for (auto& info : candidates) {
        info->tpop.dropPosition();
        info->impreciseBase |= throughSubview;
    }
    if (unknown) {
        auto space = getTileAddressSpace(type);
        candidates.push_back(std::make_unique<BaseMemInfo>(result, result, space, SmallVector<uint64_t>{0},
            /*allocateSize=*/0, /*hasKnownPhysicalAddresses=*/false, /*aliasesUnknownRange=*/true));
    }
    buffer2MemInfoMap_[result] = std::move(candidates);
    return true;
}

void PTOIRTranslator::UpdateForOpInfo(scf::ForOp forOp)
{
    auto forBeginElement = std::make_unique<LoopInstanceElement>(index, index, index);
    forBeginElement->elementOp = forOp.getOperation();
    auto* forBeginPtr = forBeginElement.get();
    syncIR_.emplace_back(std::move(forBeginElement));
    index++;

    for (auto [init, iter, result] : llvm::zip(forOp.getInitArgs(), forOp.getRegionIterArgs(), forOp.getResults())) {
        if (UpdateCarriedTileInfo(iter)) {
            // The result has the same alternatives, including zero trips.
            UpdateAliasBufferInfo(result, iter);
            continue;
        }
        UpdateAliasBufferInfo(iter, init);
        // The initial address describes only the first trip. Later trips can
        // visit different slices, so no GMWindow is carried across the loop.
        DropCarriedAddressPrecision(iter);
    }

    RecursionIR(&forOp.getRegion());

    forBeginPtr->endId = index;
    auto forEnd = forBeginPtr->CloneFor(KindOfLoop::LOOP_END);
    forEnd->elementOp = forOp.getOperation();
    syncIR_.emplace_back(std::move(forEnd));
    index++;
}

void PTOIRTranslator::UpdateWhileOpInfo(scf::WhileOp whileOp)
{
    auto loopBeginElement = std::make_unique<LoopInstanceElement>(index, index, index);
    loopBeginElement->elementOp = whileOp.getOperation();
    syncIR_.emplace_back(std::move(loopBeginElement));

    auto* loopBeginPtr = dyn_cast<LoopInstanceElement>(syncIR_.back().get());
    index++;

    for (auto [initArg, blockArg] : llvm::zip(whileOp.getInits(), whileOp.getBeforeArguments())) {
        if (!UpdateCarriedTileInfo(blockArg)) {
            UpdateAliasBufferInfo(blockArg, initArg);
            DropCarriedAddressPrecision(blockArg);
        }
    }

    RecursionIR(&whileOp.getBefore());
    const auto conditionArgs = whileOp.getConditionOp().getArgs();
    // Each condition operand reaches the body or, on the false path,
    // the corresponding result, including on the very first condition.
    for (auto [source, afterArg, result] :
         llvm::zip(conditionArgs, whileOp.getAfterArguments(), whileOp.getResults())) {
        if (UpdateCarriedTileInfo(afterArg)) {
            UpdateAliasBufferInfo(result, afterArg);
            continue;
        }
        UpdateAliasBufferInfo(afterArg, source);
        DropCarriedAddressPrecision(afterArg);
    }
    RecursionIR(&whileOp.getAfter());
    for (auto [source, result] : llvm::zip(conditionArgs, whileOp.getResults())) {
        const bool carriedCubeAddress = tracksMxScale_ && isCubeAddressTile(result);
        if (carriedCubeAddress) {
            UpdateAliasBufferInfo(result, source);
            DropCarriedAddressPrecision(result);
        }
    }

    loopBeginPtr->endId = index;
    auto forEnd = loopBeginPtr->CloneFor(KindOfLoop::LOOP_END);
    forEnd->elementOp = whileOp.getOperation();
    syncIR_.emplace_back(std::move(forEnd));
    index++;
}

void PTOIRTranslator::UpdateIfOpInfo(scf::IfOp ifOp) {
  auto ifBeginElement = std::make_unique<BranchInstanceElement>(index, index, KindOfBranch::IF_BEGIN);
  ifBeginElement->elementOp = ifOp.getOperation();
  auto *ifPtr = ifBeginElement.get();

  syncIR_.emplace_back(std::move(ifBeginElement));
  index++;

  // 1. 处理 Then 区域
  RecursionIR(&ifOp.getThenRegion());

  // Then 的结束占位符
  auto placeHolder = std::make_unique<PlaceHolderInstanceElement>(index, ifPtr->GetIndex());

  // 直接指向Then Block的yieldop
  placeHolder->elementOp = ifOp.getThenRegion().front().getTerminator();

  syncIR_.emplace_back(std::move(placeHolder));
  index++;

  ifPtr->branchId = index;

  // 2. 处理 Else 区域 (总是创建 SyncIR 节点，即使 IR 中没有 Else)
  auto ifElseElement = ifPtr->CloneBranch(KindOfBranch::ELSE_BEGIN);
  ifElseElement->elementOp = ifOp.getOperation();
  auto *elsePtr = ifElseElement.get();

  syncIR_.emplace_back(std::move(ifElseElement));
  index++;

  if (ifOp.elseBlock()) {
    RecursionIR(&ifOp.getElseRegion());
  }

  // Else 的结束占位符
  auto elsePlaceHolder = std::make_unique<PlaceHolderInstanceElement>(index, elsePtr->GetIndex());

  if (ifOp.elseBlock()) {
      // 如果有真实的 Else Block，映射到 ifOp (CodeGen 需定位到 Else Yield 前)
      elsePlaceHolder->elementOp = ifOp.getElseRegion().front().getTerminator();
      elsePlaceHolder->isVirtualElse = false;
  } else {
      // 如果没有 Else Block，标记为虚拟，映射到 ifOp
      elsePlaceHolder->elementOp = ifOp.getOperation();
      elsePlaceHolder->isVirtualElse = true;
      elsePlaceHolder->parentIfOp = ifOp.getOperation();
  }

  syncIR_.emplace_back(std::move(elsePlaceHolder));
  index++;

  elsePtr->endId = index;
  ifPtr->endId = index;

  // 3. If End
  auto ifEndElement = ifPtr->CloneBranch(KindOfBranch::IF_END);
  ifEndElement->elementOp = ifOp.getOperation();
  syncIR_.emplace_back(std::move(ifEndElement));
  index++;
  // Resolve each result position through the same source edges as the
  // verifier and view lowering. Keep all possible payloads at the join.
  for (Value result : ifOp.getResults()) {
    if (!isa<pto::TileBufType>(result.getType())) {
      continue;
    }
    for (const auto &edge : getTileSources(result).edges) {
      UpdateAliasBufferInfo(result, edge.source);
    }
    DropAmbiguousPosition(result);
  }
}

void PTOIRTranslator::UpdateYieldOpInfo(scf::YieldOp yieldOp)
{
    auto* parentOp = yieldOp->getParentOp();
    if (!parentOp || isa<scf::WhileOp>(parentOp)) {
        return;
    }

    // A loop result is whatever the last trip yielded, but the window modelled
    // inside the body describes the first. An scf.if result needs no such care:
    // both arms are recorded, and neither repeats.
    bool parentIsLoop = isa<LoopLikeOpInterface>(parentOp);
    for (auto [yieldVal, resultVal] : llvm::zip(yieldOp->getOpOperands(), parentOp->getResults())) {
        if (parentIsLoop && buffer2MemInfoMap_.contains(resultVal)) {
            continue; // Already joined init and backedge sources at loop entry.
        }
        const bool isTileSelection = isa<scf::IfOp>(parentOp) && isa<pto::TileBufType>(resultVal.getType());
        if (isTileSelection) {
            continue; // Both alternatives are propagated together at the if join.
        }
        UpdateAliasBufferInfo(resultVal, yieldVal.get());
        if (parentIsLoop) {
            DropCarriedAddressPrecision(resultVal);
        }
    }
}

// ============================================================================
// 8. 辅助函数
// ============================================================================
void PTOIRTranslator::UpdateAliasBufferInfo(Value result, Value source) {
  if (!result || !source) {
    return;
  }
  if (!buffer2MemInfoMap_.contains(source)) {
    auto tileType = dyn_cast<pto::TileBufType>(source.getType());
    if (tileType) {
      auto space = dyn_cast_or_null<pto::AddressSpaceAttr>(tileType.getMemorySpace());
      if (space) {
        // Missing provenance is an unknown range, never an empty access set.
        auto info = std::make_unique<BaseMemInfo>(
            result, source, space.getAddressSpace(), SmallVector<uint64_t>{0},
            /*allocateSize=*/0, /*hasKnownPhysicalAddresses=*/false,
            /*aliasesUnknownRange=*/true);
        appendUniqueMemInfo(buffer2MemInfoMap_[result], std::move(info));
      }
    }
    return;
  }

  auto &resultMemInfoVec = buffer2MemInfoMap_[result];
  for (auto &parentInfo : buffer2MemInfoMap_[source]) {
    appendUniqueMemInfo(resultMemInfoVec, parentInfo->clone(result));
  }
}

void PTOIRTranslator::UpdateConservativeAliasBufferInfo(Value result,
                                                        Value source) {
    // 记录退化为父缓冲区的保守包络：基址是父缓冲区起点而非视图实际起点。
    // 标记挂在记录上并随 clone 传播（含静态 subview 的
    // appendOffsetAliasMemInfos 路径），宏派生范围不得据此生成有限区间。
    UpdateAliasBufferInfo(result, source);
    auto it = buffer2MemInfoMap_.find(result);
    if (it != buffer2MemInfoMap_.end()) {
        for (auto& info : it->second) {
            info->impreciseBase = true;
        }
    }
}

// Same aliasing as UpdateAliasBufferInfo, plus the strided extent the view
// selects. The window is layered on top of the existing clone: dropping it
// only costs precision, so every bail-out below is safe.
void PTOIRTranslator::UpdateMakeTensorViewAliasBufferInfo(
    pto::MakeTensorViewOp op) {
  Value result = op.getResult();
  Value source = op.getPtr();
  if (!result || !source || !buffer2MemInfoMap_.contains(source)) {
    return;
  }

  std::optional<GMWindow> window = buildMakeTensorViewWindow(op);
  auto &resultMemInfoVec = buffer2MemInfoMap_[result];
  for (auto &parentInfo : buffer2MemInfoMap_[source]) {
    auto cloned = parentInfo->clone(result);
    // A window's offsets are relative to the root buffer, and the view starts
    // at `source`. Only when the two coincide is a zero base correct: an
    // intervening `pto.add_ptr` shifts the pointer without being modelled, so
    // the window would describe the wrong bytes.
    if (parentInfo->scope == pto::AddressSpace::GM &&
        !parentInfo->aliasesUnknownRange && source == parentInfo->rootBuffer) {
      cloned->gmWindow = window;
    }
    appendUniqueMemInfo(resultMemInfoVec, std::move(cloned));
  }
}

void PTOIRTranslator::UpdatePartitionViewAliasBufferInfo(
    pto::PartitionViewOp op) {
  Value result = op.getResult();
  Value source = op.getSource();
  if (!result || !source || !buffer2MemInfoMap_.contains(source)) {
    return;
  }

  uint64_t elemBytes = getGMViewElemBytes(source.getType());
  auto &resultMemInfoVec = buffer2MemInfoMap_[result];
  for (auto &parentInfo : buffer2MemInfoMap_[source]) {
    auto cloned = parentInfo->clone(result);
    // Composing onto the parent window, rather than rebuilding from the root,
    // is what makes a nested partition_view land on the right bytes.
    cloned->gmWindow =
        (elemBytes != 0 && parentInfo->gmWindow)
            ? composePartitionViewWindow(*parentInfo->gmWindow, op, elemBytes)
            : std::nullopt;
    appendUniqueMemInfo(resultMemInfoVec, std::move(cloned));
  }
}

// A loop-carried value can refer to a new slice or Cube address on each trip.
void PTOIRTranslator::DropCarriedAddressPrecision(Value value)
{
    auto infos = buffer2MemInfoMap_.find(value);
    if (infos == buffer2MemInfoMap_.end()) {
        return;
    }
    const bool carriedCubeAddress = tracksMxScale_ && isCubeAddressTile(value);
    for (auto& info : infos->second) {
        info->gmWindow = std::nullopt;
        if (carriedCubeAddress) {
            // A shared allocation root would allow alias analysis to compare the stale relative ranges.
            info->rootBuffer = value;
            info->baseAddresses.clear();
            info->allocateSize = 0;
            info->hasKnownPhysicalAddresses = false;
            info->aliasesUnknownRange = true;
            info->impreciseBase = true;
        }
    }
}

LogicalResult
PTOIRTranslator::UpdateIntegerToPtrCastMemInfo(pto::CastPtrOp op) {
  Value result = op.getResult();
  if (!result) {
    return failure();
  }

  // Preserve provenance across the explicit byte-address round trip:
  //   %addr = pto.castptr %ptr : !pto.ptr<T> -> i64
  //   %ptr2 = pto.castptr %addr : i64 -> !pto.ptr<U>
  // `ptr2` is the same address as `ptr`, possibly with a different element
  // type, so scalar memory ops must participate in the same GM dependency
  // chain as tile stores/loads through the original pointer.
  if (auto ptrToInt = op.getInput().getDefiningOp<pto::CastPtrOp>();
      ptrToInt && isa<pto::PtrType>(ptrToInt.getInput().getType()) &&
      isa<IntegerType>(ptrToInt.getResult().getType())) {
    UpdateConservativeAliasBufferInfo(result, ptrToInt.getInput());
    if (buffer2MemInfoMap_.contains(result)) {
      return success();
    }
  }

  // A raw integer address may still point at any object in its address space.
  // Keep it in the sync IR instead of letting scalar ops be dropped by
  // skipIfNoMemInfo=true.
  auto space = getPointerLikeAddressSpace(result.getType());
  auto newMemInfo = std::make_unique<BaseMemInfo>(
      result, result, space, SmallVector<uint64_t>{0},
      /*allocateSize=*/0, /*hasKnownPhysicalAddresses=*/false,
      /*aliasesUnknownRange=*/true);
  buffer2MemInfoMap_[result].emplace_back(newMemInfo->clone());
  return success();
}

void PTOIRTranslator::UpdateMultiTileGetAliasBufferInfo(
    pto::MultiTileGetOp op) {
  UpdateSlotSelectedAliasBufferInfo(op.getResult(), op.getSource(),
                                    op.getSlot());
}

void PTOIRTranslator::UpdateSlotSelectedAliasBufferInfo(Value result,
                                                        Value source,
                                                        Value slot) {
  if (!result || !source) {
    return;
  }
  if (!buffer2MemInfoMap_.contains(source)) {
    return;
  }

  IntegerAttr constAttr;
  bool isConstSlot = matchPattern(slot, m_Constant(&constAttr));
  int64_t constSlotIdx = isConstSlot ? constAttr.getValue().getSExtValue() : -1;

  auto &resultMemInfoVec = buffer2MemInfoMap_[result];
  for (auto &parentInfo : buffer2MemInfoMap_[source]) {
    auto newInfo = parentInfo->clone(result);
    // Multi-buffer parent: `baseAddresses` lists every physical slot's
    // planner-assigned offset. For a constant slot index, narrow it to just
    // that one slot so MemAlias's range-overlap check returns false when
    // two const-slot uses pick different slots. For a dynamic slot index,
    // keep all addresses -- the runtime SSA could resolve to any slot, so
    // sync must conservatively treat the use as touching all of them.
    if (isConstSlot && constSlotIdx >= 0 &&
        constSlotIdx < static_cast<int64_t>(newInfo->baseAddresses.size()) &&
        newInfo->baseAddresses.size() > 1) {
      uint64_t pickAddr =
          newInfo->baseAddresses[static_cast<size_t>(constSlotIdx)];
      newInfo->baseAddresses.clear();
      newInfo->baseAddresses.push_back(pickAddr);
    }
    resultMemInfoVec.emplace_back(std::move(newInfo));
  }
}

// 计算 SubView 结果 segment 的大小（按主序维度取连续方向的大小）。
static uint64_t getSubViewSegmentSize(pto::SubViewOp op,
                                      pto::TileBufType sourceType,
                                      unsigned elemBytes) {
  if (auto region = getBoxedSubViewRegion(op, sourceType)) {
    return region->segmentBytes;
  }
  auto sizesAttr = op.getSizes();
  int64_t rowSize = cast<IntegerAttr>(sizesAttr[0]).getInt();
  int64_t colSize = cast<IntegerAttr>(sizesAttr[1]).getInt();
  bool rowMajor =
      sourceType.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::RowMajor);
  return static_cast<uint64_t>((rowMajor ? colSize : rowSize) *
                               static_cast<int64_t>(elemBytes));
}

// 校验所有父 buffer 的 MemInfo 均为单基地址且已分配，方可精确推导别名。
static bool hasSingleBaseAllocatedParents(
    const llvm::SmallVector<std::unique_ptr<BaseMemInfo>> &parentInfos) {
  for (auto &parentInfo : parentInfos) {
    if (!parentInfo || parentInfo->baseAddresses.size() != 1 ||
        parentInfo->allocateSize == 0) {
      return false;
    }
  }
  return true;
}

// 父 Tile 地址已知、不与未知范围别名，且 [0, end) 落在其分配范围内。
static bool fitsKnownParentRange(
    const llvm::SmallVector<std::unique_ptr<BaseMemInfo>> &parentInfos,
    uint64_t end) {
  for (auto &parentInfo : parentInfos) {
    if (!parentInfo || parentInfo->aliasesUnknownRange ||
        !parentInfo->hasKnownPhysicalAddresses ||
        parentInfo->baseAddresses.size() != 1 ||
        end > parentInfo->allocateSize ||
        parentInfo->baseAddresses[0] >
            std::numeric_limits<uint64_t>::max() - end) {
      return false;
    }
  }
  return true;
}

// 为 result 克隆 source 的每个父 MemInfo，基址按 offsets 偏移，大小为 segmentSize。
static void appendOffsetAliasMemInfos(Buffer2MemInfoMap &buffer2MemInfoMap,
                                      Value result, Value source,
                                      ArrayRef<uint64_t> offsets,
                                      uint64_t segmentSize) {
  auto &resultMemInfoVec = buffer2MemInfoMap[result];
  for (auto &parentInfo : buffer2MemInfoMap[source]) {
    auto newInfo = parentInfo->clone(result);
    SmallVector<uint64_t> addresses;
    addresses.reserve(offsets.size());
    uint64_t parentBase = parentInfo->baseAddresses[0];
    for (uint64_t offset : offsets) {
      addresses.push_back(parentBase + offset);
    }
    newInfo->baseAddresses = std::move(addresses);
    newInfo->allocateSize = segmentSize;
    resultMemInfoVec.emplace_back(std::move(newInfo));
  }
}

void PTOIRTranslator::UpdateTileSubViewAliasBufferInfo(pto::SubViewOp op)
{
    Value result = op.getResult();
    Value source = op.getSource();
    if (!result || !source) {
        return;
    }
    if (!buffer2MemInfoMap_.contains(source)) {
        return;
    }

    auto sourceType = dyn_cast<pto::TileBufType>(source.getType());
    if (!sourceType) {
        UpdateConservativeAliasBufferInfo(result, source);
        return;
    }
    const bool packedFp4 = getPTOTilePhysicalElemBitWidth(sourceType) == kValue4;
    if (packedFp4) {
        UpdateConservativeAliasBufferInfo(result, source);
        return;
    }

    if (auto range = getContiguousAccColumnRange(op)) {
        if (!updateAccColumnAliasBufferInfo(op, *range, buffer2MemInfoMap_)) {
            UpdateConservativeAliasBufferInfo(result, source);
        }
        return;
    }

    const auto& parents = buffer2MemInfoMap_[source];
    const bool fromPop = llvm::any_of(parents, [](const auto& info) { return info->tpop.pop != nullptr; });
    if (fromPop && llvm::any_of(parents, [](const auto& info) {
            return info->impreciseBase || info->aliasesUnknownRange;
        })) {
        UpdateConservativeAliasBufferInfo(result, source);
        return;
    }
    unsigned elemBytes = pto::getPTOStorageElemByteSize(sourceType.getElementType());
    auto subViewAddresses =
        elemBytes == 0 ? std::nullopt : getPtoSubViewBaseAddresses(op, sourceType, static_cast<int64_t>(elemBytes));
    if (!subViewAddresses || subViewAddresses->empty()) {
        UpdateConservativeAliasBufferInfo(result, source);
        return;
    }

    uint64_t segmentSize = getSubViewSegmentSize(op, sourceType, elemBytes);

    if (!hasSingleBaseAllocatedParents(parents)) {
        UpdateConservativeAliasBufferInfo(result, source);
        return;
    }
    // A slot-position proof only applies to bytes inside that slot.
    if (fromPop || getBoxedSubViewRegion(op, sourceType)) {
        uint64_t end = 0;
        bool overflow = __builtin_add_overflow(subViewAddresses->back(), segmentSize, &end);
        if (overflow || !fitsKnownParentRange(parents, end)) {
            UpdateConservativeAliasBufferInfo(result, source);
            return;
        }
    }

    appendOffsetAliasMemInfos(buffer2MemInfoMap_, result, source, *subViewAddresses, segmentSize);
}

namespace {
// A GMWindow models the strided box a view chain selects. Only instructions
// that address the view densely -- one contiguous run per row across the whole
// box, exactly as the view strides lay it out -- can rely on it: for those the
// window is an upper bound of the touched bytes. Index-driven accesses
// (mgather/mscatter/tgather/tscatter) address the table from its base pointer
// and ignore the GM row stride (pto-isa: tablePtr + idx in elem mode,
// table + idx * validCols in row mode), so a column-slice window does not
// bound their access at all, and any unmodelled access must stay conservative
// too. A TLOAD with an effective byte offset also addresses a different region
// from the source view, so its view window is not a safe bound. TSTORE has one
// more A5 corner case: a single-row or single-column tile may select the
// opposite physical layout and become one contiguous burst. That transfer is
// wider than the row-strided view window. Deny-by-default: a helper call or a
// future op keeps working safely, it just loses the window precision.
static bool isPotentiallyNonStridedTStore(Operation *op) {
  auto tstore = dyn_cast<pto::TStoreOp>(op);
  if (!tstore) {
    return false;
  }

  auto sourceType = dyn_cast<pto::TileBufType>(tstore.getSrc().getType());
  if (!sourceType) {
    // Conv tiles and future source types do not have the rank-2 TileBuf
    // layout information needed to prove that the transfer is strided.
    return true;
  }

  ArrayRef<int64_t> shape = sourceType.getShape();
  if (shape.size() != kTileRank2D) {
    return true;
  }
  return llvm::any_of(shape, [](int64_t dim) {
    return dim == ShapedType::kDynamic || dim == 1;
  });
}

bool accessCoversViewBox(Operation *op) {
  if (auto tload = dyn_cast<pto::TLoadOp>(op)) {
    // PTO_TLoad applies the operand only for the L2-bypass form. An offset
    // under the default policy is ignored and does not invalidate the window.
    auto policy = tload.getCachePolicyAttr();
    if (tload.getOffset() && policy &&
        policy.getValue() == pto::LoadCachePolicy::L2Bypass) {
      return false;
    }
  }
  if (isPotentiallyNonStridedTStore(op)) {
    return false;
  }
  return isa<pto::TLoadOp, pto::TStoreOp, pto::TPrefetchOp, pto::CommTGatherOp,
             pto::CommTScatterOp, pto::TBroadcastOp, pto::TReduceOp, pto::TPutOp,
             pto::TGetOp>(op);
}
} // namespace

void PTOIRTranslator::appendOwnedAccess(
    std::unique_ptr<BaseMemInfo> info, SmallVectorImpl<const BaseMemInfo*>& accesses)
{
    accesses.push_back(info.get());
    opAccessMemInfos_.push_back(std::move(info));
}

void PTOIRTranslator::appendScaleAccess(Value value, Operation* access, SmallVectorImpl<const BaseMemInfo*>& accesses)
{
    // EmitC selects the transfer's destination bank from the same tile role.
    const auto bank = getMxScaleBank(value);
    auto infoIt = buffer2MemInfoMap_.find(value);
    const bool hasInfo = infoIt != buffer2MemInfoMap_.end() && !infoIt->second.empty();
    if (!hasInfo) {
        appendOwnedAccess(makeUnknownTileAddress(value, AddressSpace::SCALING, bank), accesses);
        return;
    }
    for (const auto& info : infoIt->second) {
        const bool known = info->hasKnownPhysicalAddresses && !info->aliasesUnknownRange && !info->impreciseBase;
        if (known) {
            appendOwnedAccess(cloneScaleAccess(*info, value, access, bank), accesses);
        } else {
            appendOwnedAccess(makeUnknownTileAddress(value, AddressSpace::SCALING, bank), accesses);
        }
    }
}

void PTOIRTranslator::UpdateDefUseVec(ValueRange values, SmallVector<const BaseMemInfo*>& vec, Operation* accessOp)
{
    const bool keepWindows = accessOp && accessCoversViewBox(accessOp);
    const bool isReceive = isa_and_nonnull<TPopOp>(accessOp);
    for (Value value : values) {
        if (isReceive && popBindings_.contains(value)) {
            // A conditional descriptor can retain multiple reaching bindings.
            // The write itself always goes to the newly consumed slot.
            for (const BaseMemInfo* candidate : popBindings_[value]) {
                if (candidate->tpop.pop == accessOp) {
                    vec.push_back(candidate);
                }
            }
            continue;
        }
        if (isScalingTile(value)) {
            appendScaleAccess(value, accessOp, vec);
            continue;
        }
        auto infoIt = buffer2MemInfoMap_.find(value);
        if (infoIt == buffer2MemInfoMap_.end()) {
            continue;
        }
        for (const auto& info : infoIt->second) {
            if (keepWindows) {
                vec.push_back(info.get());
            } else {
                // Preserve shared windows for later box-covering consumers.
                auto copy = info->clone();
                copy->gmWindow = std::nullopt;
                vec.push_back(copy.get());
                opAccessMemInfos_.push_back(std::move(copy));
            }
        }
    }
}

// TEXTRACT 源与目标为同 dtype/布局的 MAT->LEFT/RIGHT 搬运，目标为非 compact
// 的静态 Tile 时，读窗口才能由目标物理 shape 推出。
static bool isRefinableTExtract(pto::TileBufType sourceType,
                                pto::TileBufType destType) {
  if (!sourceType || !destType || !isStaticRank2Shape(destType.getShape()) ||
      sourceType.getElementType() != destType.getElementType() ||
      sourceType.getBLayoutValueI32() != destType.getBLayoutValueI32() ||
      sourceType.getSLayoutValueI32() != destType.getSLayoutValueI32() ||
      sourceType.getSFractalSizeI32() != destType.getSFractalSizeI32() ||
      destType.getCompactModeI32() !=
          static_cast<int32_t>(pto::CompactMode::Null)) {
    return false;
  }
  pto::AddressSpace destSpace = getTileAddressSpace(destType);
  return destSpace == pto::AddressSpace::LEFT ||
         destSpace == pto::AddressSpace::RIGHT;
}

// 用目标物理 shape 覆盖最大读取范围，而不是可能动态变化的 valid shape。
static std::optional<BoxedTileRegion>
getTExtractReadRegion(pto::TExtractOp extract) {
  auto sourceType = dyn_cast<pto::TileBufType>(extract.getSrc().getType());
  auto destType = dyn_cast<pto::TileBufType>(extract.getDst().getType());
  if (!isRefinableTExtract(sourceType, destType)) {
    return std::nullopt;
  }
  int64_t rowOffset = 0;
  int64_t colOffset = 0;
  if (!getConstIndexValue(extract.getIndexRow(), rowOffset) ||
      !getConstIndexValue(extract.getIndexCol(), colOffset)) {
    return std::nullopt;
  }
  return getBoxedTileRegion(sourceType, rowOffset, colOffset,
                            destType.getShape()[0], destType.getShape()[1]);
}

bool PTOIRTranslator::UpdateTExtractReadRegion(
    Operation *op, Value source, SmallVector<const BaseMemInfo *> &vec) {
  auto extract = dyn_cast<pto::TExtractOp>(op);
  if (!extract || source != extract.getSrc() ||
      !source.getDefiningOp<pto::AllocTileOp>()) {
    return false;
  }
  auto region = getTExtractReadRegion(extract);
  auto found = buffer2MemInfoMap_.find(source);
  if (!region || region->offsets.empty() || found == buffer2MemInfoMap_.end() ||
      found->second.empty() ||
      !fitsKnownParentRange(found->second,
                            region->offsets.back() + region->segmentBytes)) {
    return false;
  }
  // 读窗口只属于这条指令，不能写回源 Tile 的全局别名表。
  for (auto &parentInfo : found->second) {
    auto info = parentInfo->clone(source);
    info->baseAddresses.clear();
    for (uint64_t offset : region->offsets) {
      info->baseAddresses.push_back(parentInfo->baseAddresses[0] + offset);
    }
    info->allocateSize = region->segmentBytes;
    vec.push_back(info.get());
    opAccessMemInfos_.push_back(std::move(info));
  }
  return true;
}

// ============================================================================
// 9. 调试与打印支持
// ============================================================================

std::string PTOIRTranslator::getPipelineName(pto::PipelineType pipe) const {
  switch (pipe) {
  case pto::PipelineType::PIPE_MTE1: return "MTE1";
  case pto::PipelineType::PIPE_MTE2: return "MTE2";
  case pto::PipelineType::PIPE_MTE3: return "MTE3";
  case pto::PipelineType::PIPE_M:    return "CUBE";
  case pto::PipelineType::PIPE_V:    return "VECTOR";
  case pto::PipelineType::PIPE_S:    return "SCALAR";
  case pto::PipelineType::PIPE_ALL:  return "BARRIER";
  default: return "UNKNOWN";
  }
}

void PTOIRTranslator::printMemInfoList(
    llvm::raw_ostream& os, const SmallVector<const BaseMemInfo*>& list, AsmState& state) const
{
    os << "[";
    bool first = true;
    for (const auto *info : list) {
        if (!first) {
            os << ", ";
        }
        if (info->rootBuffer) {
            info->rootBuffer.printAsOperand(os, state);
        } else {
            os << "<unknown tile>";
        }
        // [Fix] 打印 MAT 或 VEC 或 GM
        if (info->scope == pto::AddressSpace::GM) {
            os << "(GM)";
        } else if (info->scope == pto::AddressSpace::MAT) {
            os << "(MAT)";
        } else if (info->scope == pto::AddressSpace::VEC) {
            os << "(VEC)";
        } else {
            os << "(Other)"; // 处理 LEFT/RIGHT/ACC 等其他情况
        }
        if (info->gmWindow) {
            const GMWindow &window = *info->gmWindow;
            os << "{off=" << window.byteOffset << ",contig=" << window.contigBytes;
            for (auto [stride, count] : window.outerDims) {
                os << ",[" << stride << "x" << count << "]";
            }
            os << "}";
        }
        first = false;
    }
    os << "]";
}

void PTOIRTranslator::print() {
  llvm::errs() << "\n=== PTO IR Translator Dump ===\n";

  AsmState state(func_);

  llvm::errs() << "--- Buffer Analysis (Value -> Root) ---\n";
  for (auto &it : buffer2MemInfoMap_) {
    Value v = it.first;
    auto &infoList = it.second;

    llvm::errs() << "  ";
    v.printAsOperand(llvm::errs(), state);
    llvm::errs() << " -> ";

    for (auto &mem : infoList) {
        mem->rootBuffer.printAsOperand(llvm::errs(), state);
        llvm::errs() << " ";
    }
    llvm::errs() << "\n";
  }

  llvm::errs() << "\n--- SyncIR Structure ---\n";
  for (const auto &element : syncIR_) {
    unsigned id = element->GetIndex();
    llvm::errs() << llvm::formatv("{0,4}: ", id);

    switch (element->GetKind()) {
    case InstanceElement::KindTy::COMPOUND: {
      auto *comp = dyn_cast<CompoundInstanceElement>(element.get());
      llvm::errs() << "COMPOUND [" << getPipelineName(comp->kPipeValue) << "] ";
      llvm::errs() << comp->opName.getStringRef() << "\n";

      llvm::errs() << "      DEF: ";
      printMemInfoList(llvm::errs(), comp->defVec, state);
      llvm::errs() << "\n      USE: ";
      printMemInfoList(llvm::errs(), comp->useVec, state);
      llvm::errs() << "\n";
      break;
    }
    case InstanceElement::KindTy::LOOP:
        llvm::errs() << "LOOP\n"; break;
    case InstanceElement::KindTy::BRANCH:
        llvm::errs() << "BRANCH\n"; break;
    case InstanceElement::KindTy::PLACE_HOLDER:
        llvm::errs() << "PLACE_HOLDER\n"; break;
    }
  }
  llvm::errs() << "==============================\n\n";
}
