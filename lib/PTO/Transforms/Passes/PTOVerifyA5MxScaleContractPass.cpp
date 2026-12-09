// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOMultiBuffer.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/Transforms/Passes.h"
#include "../Support/TileSubviewAddress.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include <array>
#include <limits>

using namespace mlir;
using namespace mlir::pto;

namespace {

struct ScaleRead {
    Operation* op;
    Value payload;
    MxScaleBank bank;
    Value accessKey;
};

struct ScaleWrite {
    Operation* op;
    Value tile;
    // SCALING storage without an MX layout belongs to Fixpipe FBUF.
    std::optional<MxScaleBank> bank;
    Value accessKey;
};

struct ScaleUse {
    SmallVector<ScaleWrite> writes;
    SmallVector<ScaleRead> reads;
};

using ScaleUses = llvm::MapVector<Value, ScaleUse>;

std::optional<uint64_t> nonnegativeConstant(Value value)
{
    if (!value) {
        return std::nullopt;
    }
    auto constant = getConstantIntValue(value);
    if (!constant || *constant < 0) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(*constant);
}

struct StaticTileAddress {
    uint64_t bytes;
    TileBufType physicalType;
};

bool hasOtherAddressMutation(Value tile, Operation* ignoredAssignment)
{
    return llvm::any_of(tile.getUsers(), [tile, ignoredAssignment](Operation* user) {
        if (auto assign = dyn_cast<TAssignOp>(user)) {
            return user != ignoredAssignment && assign.getTile() == tile;
        }
        if (auto pop = dyn_cast<TPopOp>(user)) {
            return pop.getTile() == tile;
        }
        return false;
    });
}

bool mayChangeDescriptorAddress(Value tile)
{
    // TASSIGN results share the original mutable descriptor. Ignore only the
    // sequence of assignments that forms this result's own SSA ancestry.
    Operation* ignoredAssignment = nullptr;
    while (!hasOtherAddressMutation(tile, ignoredAssignment)) {
        auto assign = tile.getDefiningOp<TAssignOp>();
        if (!assign) {
            return false;
        }
        ignoredAssignment = assign;
        tile = assign.getTile();
    }
    return true;
}

Value getAddressPreservingSource(Value tile)
{
    if (auto bitcast = tile.getDefiningOp<BitcastOp>()) {
        return bitcast.getSrc();
    }
    if (auto reshape = tile.getDefiningOp<TReshapeOp>()) {
        return reshape.getSrc();
    }
    if (auto copy = tile.getDefiningOp<CopyTileDescriptorOp>()) {
        return copy.getSource();
    }
    return {};
}

enum class ScaleKeyKind { Storage, Descriptor };

Value getScaleAccessKey(Value tile, ScaleKeyKind kind)
{
    // An offset subview can address different bytes in shared storage.
    // Descriptor keys keep those subviews and independent handles separate.
    while (!mayChangeDescriptorAddress(tile)) {
        Value source = getAddressPreservingSource(tile);
        if (auto subview = tile.getDefiningOp<SubViewOp>()) {
            const bool zeroOffsets = llvm::all_of(subview.getOffsets(), [](Value offset) {
                return getConstantIntValue(offset) == 0;
            });
            if (zeroOffsets || kind == ScaleKeyKind::Storage) {
                source = subview.getSource();
            }
        }
        const bool stableSource = source && !mayChangeDescriptorAddress(source);
        if (!stableSource) {
            break;
        }
        tile = source;
    }
    return tile;
}

Value getTileAddressOperand(Value tile)
{
    if (!tile) {
        return {};
    }
    if (auto alloc = tile.getDefiningOp<AllocTileOp>()) {
        return alloc.getAddr();
    }
    auto assign = tile.getDefiningOp<TAssignOp>();
    return assign ? assign.getAddr() : Value{};
}

uint64_t addStaticAddress(uint64_t base, uint64_t offset)
{
    // Saturation preserves the distinction between an unknown address and a
    // known unsigned overflow, which is outside every MX memory bank.
    constexpr uint64_t maxAddress = std::numeric_limits<uint64_t>::max();
    return offset > maxAddress - base ? maxAddress : base + offset;
}

std::optional<uint64_t> getSlotAddress(MultiTileGetOp get)
{
    auto alloc = get.getSource().getDefiningOp<AllocMultiTileOp>();
    auto slot = nonnegativeConstant(get.getSlot());
    if (!alloc || !slot) {
        return std::nullopt;
    }
    if (auto planned = alloc->getAttrOfType<DenseI64ArrayAttr>(kPtoMultiBufferAddrsAttrName)) {
        ArrayRef<int64_t> addresses = planned.asArrayRef();
        const bool knownAddress = *slot < addresses.size() && addresses[*slot] >= 0;
        if (!knownAddress) {
            return std::nullopt;
        }
        return static_cast<uint64_t>(addresses[*slot]);
    }
    auto base = nonnegativeConstant(alloc.getAddr());
    auto offsets = getExplicitMultiTileSlotOffsets(alloc.getResult().getType(), getTargetArch(alloc));
    const bool knownOffset = succeeded(offsets) && *slot < offsets->size() && (*offsets)[*slot] >= 0;
    if (!base || !knownOffset) {
        return std::nullopt;
    }
    const auto offset = static_cast<uint64_t>((*offsets)[*slot]);
    return addStaticAddress(*base, offset);
}

std::optional<StaticTileAddress> getStaticTileAddress(Value tile)
{
    auto type = dyn_cast<TileBufType>(tile.getType());
    if (!type || mayChangeDescriptorAddress(tile)) {
        return std::nullopt;
    }
    if (auto subview = tile.getDefiningOp<SubViewOp>()) {
        auto parent = getStaticTileAddress(subview.getSource());
        if (!parent) {
            return std::nullopt;
        }
        auto offset = getStaticTileSubviewByteOffset(subview, parent->physicalType);
        if (!offset) {
            return std::nullopt;
        }
        return StaticTileAddress{addStaticAddress(parent->bytes, *offset),
                                 getTileSubviewPhysicalType(subview, parent->physicalType)};
    }
    if (Value source = getAddressPreservingSource(tile)) {
        auto address = getStaticTileAddress(source);
        const bool reinterpretsType = isa_and_nonnull<BitcastOp, TReshapeOp>(tile.getDefiningOp());
        if (address && reinterpretsType) {
            address->physicalType = type;
        }
        return address;
    }
    auto get = tile.getDefiningOp<MultiTileGetOp>();
    auto bytes = get ? getSlotAddress(get) : nonnegativeConstant(getTileAddressOperand(tile));
    return bytes ? std::optional<StaticTileAddress>(StaticTileAddress{*bytes, type}) : std::nullopt;
}

std::optional<uint64_t> getStaticAddress(Value tile)
{
    auto address = getStaticTileAddress(tile);
    return address ? std::optional<uint64_t>(address->bytes) : std::nullopt;
}

Value getTransferDestination(Operation* op)
{
    return llvm::TypeSwitch<Operation*, Value>(op)
        .Case<TMovOp, TExtractOp>([](auto transfer) { return transfer.getDst(); })
        .Default(Value{});
}

bool isSingleRowScaleLeft(TileBufType type, MxScaleBank bank)
{
    auto shape = type.getShape();
    return bank == MxScaleBank::Left && shape.size() == kValue2 && shape.front() == 1;
}

bool usesCompactScaleExtents(TileBufType type)
{
    return type.getCompactModeI32() == static_cast<int32_t>(CompactMode::Normal);
}

std::array<Value, kValue2> getAllocationValidOperands(Value tile)
{
    if (auto alloc = tile.getDefiningOp<AllocTileOp>()) {
        return {alloc.getValidRow(), alloc.getValidCol()};
    }
    auto get = tile.getDefiningOp<MultiTileGetOp>();
    auto alloc = get ? get.getSource().getDefiningOp<AllocMultiTileOp>() : AllocMultiTileOp{};
    if (alloc) {
        return {alloc.getValidRow(), alloc.getValidCol()};
    }
    return {};
}

bool hasKnownValidShapeUsers(Value tile)
{
    // A descriptor must not escape or be mutated before using its initializer.
    return llvm::all_of(tile.getUsers(), [tile](Operation* user) {
        return getTransferDestination(user) == tile ||
            isa<TMatmulMxOp, TMatmulMxAccOp, TMatmulMxBiasOp, TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(user);
    });
}

TileBufType resolveConstantValidShape(Value tile, MxScaleBank bank)
{
    auto type = cast<TileBufType>(tile.getType());
    const bool readsValid = usesCompactScaleExtents(type) || isSingleRowScaleLeft(type, bank);
    const auto initialShape = type.getValidShape();
    const bool rankTwo = type.getShape().size() == kValue2 && initialShape.size() == kValue2;
    const bool hasDynamicExtent = llvm::any_of(initialShape, [](int64_t extent) { return extent < 0; });
    if (!readsValid || !rankTwo || !hasDynamicExtent) {
        return type;
    }
    auto operands = getAllocationValidOperands(tile);
    const bool hasInitializer = (operands[0] || operands[1]) && hasKnownValidShapeUsers(tile);
    if (!hasInitializer) {
        return type;
    }

    SmallVector<int64_t, kValue2> shape(initialShape.begin(), initialShape.end());
    for (unsigned axis = 0; axis < kValue2; ++axis) {
        const bool dynamicExtent = ShapedType::isDynamic(shape[axis]);
        const auto constant = nonnegativeConstant(operands[axis]);
        const int64_t limit = type.getShape()[axis];
        const bool withinTile = constant && limit >= 0 && *constant <= static_cast<uint64_t>(limit);
        if (dynamicExtent && withinTile) {
            shape[axis] = static_cast<int64_t>(*constant);
        }
    }
    return TileBufType::get(type.getContext(), type.getShape(), type.getElementType(), type.getMemorySpace(),
                            shape, type.getConfigAttr());
}

TileBufType getScaleTransferType(Value tile, MxScaleBank bank, std::optional<StaticTileAddress> address)
{
    auto tileType = cast<TileBufType>(tile.getType());
    if (address && address->physicalType != tileType) {
        return address->physicalType;
    }
    return resolveConstantValidShape(tile, bank);
}

struct ScaleFootprint {
    std::optional<uint64_t> bytes;
    bool exact;
};

ScaleFootprint getScaleFootprint(TileBufType type, MxScaleBank bank)
{
    const auto shape = type.getShape();
    const auto valid = type.getValidShape();
    const bool singleRow = isSingleRowScaleLeft(type, bank);
    const bool usesValid = singleRow || usesCompactScaleExtents(type);
    const bool hasKnownRank = shape.size() == kValue2 && (!usesValid || valid.size() == kValue2);
    if (!hasKnownRank) {
        return {std::nullopt, false};
    }
    const auto extents = singleRow ? valid.drop_front() : (usesValid ? valid : shape);
    if (llvm::is_contained(extents, 0)) {
        return {0, true};
    }
    const bool exact = llvm::all_of(extents, [](int64_t extent) { return extent > 0; });
    const uint64_t size = getMxScaleTransferSizeBytes(type, bank, 0);
    if (size > 0) {
        return {size, exact};
    }
    // The helper returns zero on an unbounded shape or arithmetic overflow.
    // Once all extents are known positive, a zero result can only overflow.
    if (exact) {
        return {std::numeric_limits<uint64_t>::max(), true};
    }
    return {std::nullopt, false};
}

bool isPayloadAddressValid(uint64_t address)
{
    constexpr uint64_t payloadLimit = kA5MxScaleBankBytes << kMxScaleAddressShift;
    return address < payloadLimit && address % kA5MxPayloadAlignBytes == 0;
}

LogicalResult verifyPayload(const ScaleRead& read)
{
    auto address = getStaticAddress(read.payload);
    if (address && !isPayloadAddressValid(*address)) {
        return read.op->emitOpError(
            "A5 MX scale contract V1: payload address must be 512-byte aligned and below 65536");
    }
    return success();
}

LogicalResult collectScaleAccesses(Operation* op, ScaleUses& scaleUses)
{
    bool invalidPayload = false;
    Value dst = getTransferDestination(op);
    const bool writesScale = isScalingTile(dst);
    if (writesScale) {
        auto storage = getScaleAccessKey(dst, ScaleKeyKind::Storage);
        auto access = getScaleAccessKey(dst, ScaleKeyKind::Descriptor);
        scaleUses[storage].writes.push_back({op, dst, getMxScaleBank(dst), access});
    }
    auto recordRead = [&](Value tile, Value payload, MxScaleBank bank) {
        auto storage = getScaleAccessKey(tile, ScaleKeyKind::Storage);
        auto access = getScaleAccessKey(tile, ScaleKeyKind::Descriptor);
        const ScaleRead read{op, payload, bank, access};
        invalidPayload |= failed(verifyPayload(read));
        scaleUses[storage].reads.push_back(read);
    };
    auto recordReads = [&](auto mx) {
        recordRead(mx.getAScale(), mx.getA(), MxScaleBank::Left);
        recordRead(mx.getBScale(), mx.getB(), MxScaleBank::Right);
    };
    llvm::TypeSwitch<Operation*>(op)
        .Case<TMatmulMxOp, TMatmulMxAccOp, TMatmulMxBiasOp, TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(recordReads);
    return failure(invalidPayload);
}

LogicalResult verifyTransfer(const ScaleWrite& write)
{
    if (!write.bank) {
        return success();
    }
    auto address = getStaticTileAddress(write.tile);
    auto type = getScaleTransferType(write.tile, *write.bank, address);
    const auto footprint = getScaleFootprint(type, *write.bank);
    const uint64_t size = footprint.bytes.value_or(0);
    const bool invalidSize = footprint.exact && size > kA5MxScaleBankBytes;
    bool invalidInterval = false;
    if (address) {
        const uint64_t base = address->bytes;
        const bool invalidBase = base >= kA5MxScaleBankBytes || base % kA5MxScaleAlignBytes != 0;
        const bool overflows = !invalidBase && footprint.exact && size > kA5MxScaleBankBytes - base;
        invalidInterval = invalidBase || overflows;
    }
    if (invalidSize || invalidInterval) {
        return write.op->emitOpError(
            "A5 MX scale contract V1: scale write must be 32-byte aligned and fit in its 4096-byte bank");
    }
    return success();
}

bool mayCoverScaleAddress(Value tile, MxScaleBank bank, std::optional<uint64_t> start)
{
    auto address = getStaticTileAddress(tile);
    const auto transferType = getScaleTransferType(tile, bank, address);
    const auto footprint = getScaleFootprint(transferType, bank);
    if (footprint.bytes == 0) {
        return false;
    }
    if (!start || !address) {
        return true;
    }
    if (*start < address->bytes) {
        return false;
    }
    return !footprint.bytes || *start - address->bytes < *footprint.bytes;
}

LogicalResult verifyMapping(const ScaleUse& use, const ScaleRead& read, DominanceInfo& dominance)
{
    auto payload = getStaticAddress(read.payload);
    auto start = payload ? std::optional<uint64_t>(*payload >> kMxScaleAddressShift) : std::nullopt;
    bool hasAssociatedWrite = false;
    bool hasAssociatedBank = false;
    bool hasAssociatedMxWrite = false;
    for (const ScaleWrite& write : use.writes) {
        const bool dominates = dominance.properlyDominates(write.op, read.op);
        if (!dominates) {
            continue;
        }
        // Other potentially overlapping subviews can supply the bytes, but
        // only the associated descriptor can establish a mismatch.
        const bool associated = write.accessKey == read.accessKey;
        hasAssociatedWrite |= associated;
        hasAssociatedMxWrite |= associated && write.bank.has_value();
        if (write.bank != read.bank) {
            continue;
        }
        hasAssociatedBank |= associated;
        const bool mayCover = mayCoverScaleAddress(write.tile, read.bank, start);
        if (mayCover) {
            return success();
        }
    }
    if (!hasAssociatedWrite || (hasAssociatedBank && !start)) {
        return success();
    }
    auto diag = read.op->emitOpError() << "A5 MX scale contract V3: ";
    if (!hasAssociatedBank) {
        diag << (hasAssociatedMxWrite ? "scale writer uses the wrong bank for this operand"
                                     : "scale writer targets Fixpipe FBUF instead of the MX scale bank");
    } else {
        diag << "derived scale address " << start.value_or(0) << " lies outside the static write interval";
    }
    return failure();
}

LogicalResult verifyScaleContract(func::FuncOp func)
{
    ScaleUses scaleUses;
    DominanceInfo dominance(func);
    bool failedContract = false;
    func.walk([&](Operation* op) { failedContract |= failed(collectScaleAccesses(op, scaleUses)); });
    for (const auto& item : scaleUses) {
        const ScaleUse& use = item.second;
        for (const ScaleWrite& write : use.writes) {
            failedContract |= failed(verifyTransfer(write));
        }
        for (const ScaleRead& read : use.reads) {
            failedContract |= failed(verifyMapping(use, read, dominance));
        }
    }
    return failure(failedContract);
}

struct PTOVerifyA5MxScaleContractPass final
    : public PassWrapper<PTOVerifyA5MxScaleContractPass, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PTOVerifyA5MxScaleContractPass)

    StringRef getArgument() const override { return "pto-verify-a5-mx-scale-contract"; }

    void runOnOperation() override
    {
        if (failed(verifyScaleContract(getOperation()))) {
            signalPassFailure();
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createPTOVerifyA5MxScaleContractPass()
{
    return std::make_unique<PTOVerifyA5MxScaleContractPass>();
}
