// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "VMIVectorPacking.h"
#include "VMIIndexUtils.h"
#include "VMIStrideAccess.h"
#include "PTO/Analysis/PTOIntegerRange.h"
#include "PTO/Analysis/PTOScalarOps.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/MapVector.h"

using namespace mlir;
using namespace mlir::pto;

namespace {
constexpr int64_t rowWidth = 64;

struct RowAddress {
    Value pointer;
    Value base;
    int64_t displacement;
};

std::optional<RowAddress> rowAddress(Value pointer, Operation* context)
{
    auto add = pointer.getDefiningOp<AddPtrOp>();
    if (!add || !add.getOffset().getType().isInteger(32) ||
        cast<PtrType>(pointer.getType()).getMemorySpace().getAddressSpace() != AddressSpace::VEC ||
        !getLoopOffsetRange(add.getOffset(), context)) {
        return std::nullopt;
    }
    Value base = add.getOffset();
    int64_t displacement = 0;
    while (isScalarAddOp(base.getDefiningOp())) {
        Operation* op = base.getDefiningOp();
        Value lhs = getScalarLhs(op);
        Value rhs = getScalarRhs(op);
        if (!getConstantIndexValue(rhs)) {
            std::swap(lhs, rhs);
        }
        auto constant = getConstantIndexValue(rhs);
        if (!constant) {
            break;
        }
        displacement += *constant;
        base = lhs;
    }
    if (auto constant = getConstantIndexValue(base)) {
        displacement += *constant;
        base = {};
    }
    return RowAddress{add.getPtr(), base, displacement};
}

bool adjacent(Value first, Value second, Operation* context)
{
    auto low = rowAddress(first, context);
    auto high = rowAddress(second, context);
    if (!low || !high || first.getType() != second.getType() || low->pointer != high->pointer) {
        return false;
    }
    return low->base == high->base && high->displacement - low->displacement == rowWidth / 2;
}

Value widenedLoad(VMILoadOp load)
{
    auto type = cast<VMIVRegType>(load.getResult().getType());
    if (type.hasLayout() || type.getElementCount() != rowWidth || getConstantIndexValue(load.getOffset()) != 0) {
        return {};
    }
    if (type.getElementType().isF32()) {
        return load.getResult();
    }
    if (type.getElementType().isBF16() && load.getResult().hasOneUse()) {
        auto ext = dyn_cast<VMIExtFOp>(*load.getResult().user_begin());
        if (ext && ext->getBlock() == load->getBlock() && !cast<VMIVRegType>(ext.getResult().getType()).hasLayout() &&
            ext->getNumOperands() == 1 && cast<VMIVRegType>(ext.getResult().getType()).getElementType().isF32()) {
            return ext.getResult();
        }
    }
    return {};
}

Value createHalfSwapIndices(OpBuilder& builder, VMILoadOp load)
{
    OpBuilder::InsertionGuard guard(builder);
    if (auto loop = dyn_cast<scf::ForOp>(load->getParentOp())) {
        builder.setInsertionPoint(loop);
    }
    Location loc = load.getLoc();
    auto type = VMIVRegType::get(builder.getContext(), rowWidth, builder.getI32Type(), {});
    Value zero = builder.create<arith::ConstantIntOp>(loc, 0, 32);
    Value half = builder.create<arith::ConstantIntOp>(loc, rowWidth / 2, 32);
    Value ramp = builder.create<VMIIotaOp>(loc, type, zero, StringAttr());
    Value delta = builder.create<VMIBroadcastOp>(loc, type, half);
    return builder.create<VMIXOrIOp>(loc, type, ramp, delta, ValueRange{}, StringAttr());
}

void reuseLoads(Block& block)
{
    SmallVector<VMILoadOp> available;
    SmallVector<VMILoadOp> dead;
    Value indices;
    for (Operation& op : llvm::make_early_inc_range(block)) {
        auto load = dyn_cast<VMILoadOp>(op);
        if (!load) {
            if (!isMemoryEffectFree(&op)) {
                llvm::erase_if(available, [&](VMILoadOp prior) {
                    auto type = cast<VMIVRegType>(prior.getResult().getType());
                    int64_t bytes = getPTOStorageElemByteSize(type.getElementType());
                    return mayAccessUBRange(&op, prior.getSource(), rowWidth / 2 * bytes, rowWidth * bytes, false);
                });
            }
            continue;
        }
        Value target = widenedLoad(load);
        if (!target || target.use_empty()) {
            continue;
        }
        auto match = llvm::find_if(available, [&](VMILoadOp prior) {
            Value source = widenedLoad(prior);
            if (!source || source.getType() != target.getType() || source.getParentBlock() != &block) {
                return false;
            }
            return source.getDefiningOp()->isBeforeInBlock(load) && adjacent(prior.getSource(), load.getSource(), load);
        });
        if (match == available.end() || !onlyLowLanesUsed(target, {}, rowWidth / 2)) {
            available.push_back(load);
            continue;
        }
        OpBuilder builder(load);
        Location loc = load.getLoc();
        if (!indices) {
            indices = createHalfSwapIndices(builder, load);
        }
        Value high = builder.create<VMIVselrOp>(loc, target.getType(), widenedLoad(*match), indices);
        target.replaceAllUsesWith(high);
        dead.push_back(load);
    }
    for (auto load : dead) {
        if (!load.getResult().use_empty()) {
            (*load.getResult().user_begin())->erase();
        }
        load.erase();
    }
}

// Each pair represents two logical vectors backed by one contiguous span.
// Layout is shared by all operands in a lane-wise expression graph.
struct Stream {
    Value low, high;
    Value ptr, offset;
    VMITruncFOp narrow;
};

struct LoopAccesses {
    SmallVector<VMILoadOp> loads;
    SmallVector<VMIMaskedStoreOp> stores;
    SmallVector<VMIGatherOp> gathers;
    SmallVector<VMIScatterOp> scatters;
};

struct PackingPlan {
    scf::ForOp loop;
    SmallVector<Stream> reads;
    Stream write;
    SmallVector<Operation*> arithmetic;
    llvm::DenseSet<Value> varying;
    Value mask;
    VMIVRegType fp32;
    bool interleaved = false;
    bool analyze();
    bool independent();

private:
    bool collectOperations(LoopAccesses& accesses);
    bool collectArithmetic(Operation& op);
    bool matchInterleaved(LoopAccesses& accesses);
    bool matchStores(LoopAccesses& accesses);
    bool pairLoads(SmallVectorImpl<VMILoadOp>& loads);
    bool normalizeInput(Value& part);
    bool normalizeOutput();
    bool validateGraph();
    bool validTripCount(Value offset);
    bool hasRowStride(Value offset);
};

bool PackingPlan::collectArithmetic(Operation& op)
{
    if (!isMemoryEffectFree(&op) || op.getNumRegions()) {
        return false;
    }
    bool vectorInput =
        llvm::any_of(op.getOperandTypes(), [](Type type) { return isa<VMIVRegType, VMIMaskType>(type); });
    if (vectorInput && !isPackingLaneWise(&op) &&
        !isa<VMIExtFOp, VMITruncFOp, VMIBitcastOp, VMIVshlOp, VMIShlSOp, VMIOrIOp>(op)) {
        return false;
    }
    if ((isPackingLaneWise(&op) || isa<VMIBroadcastOp>(op)) &&
        cast<VMIVRegType>(op.getResult(0).getType()).getElementType().isF32()) {
        arithmetic.push_back(&op);
    }
    return true;
}

bool PackingPlan::collectOperations(LoopAccesses& accesses)
{
    auto& [loads, stores, gathers, scatters] = accesses;
    varying.insert(loop.getInductionVar());
    for (Operation& op : loop.getBody()->without_terminator()) {
        if (llvm::any_of(op.getOperands(), [&](Value v) { return varying.contains(v); })) {
            varying.insert(op.getResults().begin(), op.getResults().end());
        }
        if (auto store = dyn_cast<VMIMaskedStoreOp>(op)) {
            stores.push_back(store);
        } else if (auto scatter = dyn_cast<VMIScatterOp>(op)) {
            scatters.push_back(scatter);
        } else if (isa<VMILoadOp, VMIGatherOp>(op)) {
            if (!stores.empty() || !scatters.empty()) {
                return false;
            }
            if (auto load = dyn_cast<VMILoadOp>(op)) {
                loads.push_back(load);
            } else {
                gathers.push_back(cast<VMIGatherOp>(op));
            }
        } else if (!collectArithmetic(op)) {
            return false;
        }
    }
    return true;
}

std::optional<StrideAccess> matchInterleavedGather(VMIGatherOp gather, Value mask, const Stream& write)
{
    auto access = matchStrideAccess(gather.getIndices(), mask, gather.getResult());
    if (!access || access->base || !access->outerOffset || access->start < 0 || access->start > 1 ||
        (write.offset && write.offset != access->outerOffset) || gather.getSource() != write.ptr ||
        gather.getMask() != mask) {
        return std::nullopt;
    }
    return access;
}

bool PackingPlan::matchInterleaved(LoopAccesses& accesses)
{
    auto& gathers = accesses.gathers;
    auto& scatters = accesses.scatters;
    if (gathers.size() != 2 || scatters.size() != 2 || !accesses.stores.empty()) {
        return false;
    }
    mask = gathers.front().getMask();
    write.ptr = gathers.front().getSource();
    auto ptr = dyn_cast<PtrType>(write.ptr.getType());
    bool isHalfRowActive = getStrideActiveLanes(mask) == rowWidth / 2;
    if (!ptr || !isHalfRowActive) {
        return false;
    }
    Value parts[2];
    for (auto gather : gathers) {
        auto access = matchInterleavedGather(gather, mask, write);
        if (!access || parts[access->start] ||
            cast<VMIVRegType>(gather.getResult().getType()).getElementType() != ptr.getElementType()) {
            return false;
        }
        auto match = llvm::find_if(scatters, [&](VMIScatterOp scatter) {
            bool sameIndices = scatter.getIndices() == gather.getIndices();
            return sameIndices && scatter.getDestination() == write.ptr && scatter.getMask() == mask;
        });
        if (match == scatters.end()) {
            return false;
        }
        write.offset = access->outerOffset;
        parts[access->start] = gather.getResult();
        (access->start ? write.high : write.low) = match->getValue();
        if (!access->start) {
            constexpr int64_t registerBytes = kVMIMaxContiguousLoadBlocks * kVMIVCGBlockBytes;
            int64_t bytes = getPTOStorageElemByteSize(ptr.getElementType());
            if (!isInterleavedAddressAligned(write.ptr, write.offset)) {
                return false;
            }
            if (!isUBRangeInBounds(write.ptr, access->minStart * bytes, access->maxStart * bytes + registerBytes,
                                   gather)) {
                return false;
            }
        }
    }
    reads.push_back({parts[0], parts[1], write.ptr, write.offset, {}});
    return true;
}

bool PackingPlan::matchStores(LoopAccesses& accesses)
{
    auto& stores = accesses.stores;
    if (!accesses.scatters.empty() || stores.size() != 2 || stores[0].getMask() != stores[1].getMask() ||
        getConstantIndexValue(stores[0].getOffset()) != 0 || getConstantIndexValue(stores[1].getOffset()) != 0 ||
        !adjacent(stores[0].getDestination(), stores[1].getDestination(), stores[1])) {
        return false;
    }
    mask = stores[0].getMask();
    write = {stores[0].getValue(), stores[1].getValue(), stores[0].getDestination(), {}, {}};
    return true;
}

bool PackingPlan::pairLoads(SmallVectorImpl<VMILoadOp>& loads)
{
    using Entry = std::pair<int64_t, VMILoadOp>;
    llvm::MapVector<std::pair<Value, Value>, SmallVector<Entry>> groups;
    for (auto load : loads) {
        auto address = rowAddress(load.getSource(), load);
        if (!address || getConstantIndexValue(load.getOffset()) != 0) {
            return false;
        }
        groups[{address->pointer, address->base}].emplace_back(address->displacement, load);
    }
    for (auto& group : groups) {
        auto& entries = group.second;
        if (entries.size() % 2) {
            return false;
        }
        llvm::stable_sort(entries, [](const Entry& lhs, const Entry& rhs) { return lhs.first < rhs.first; });
        for (size_t index = 0; index < entries.size(); index += 2) {
            auto [start, low] = entries[index];
            auto [end, high] = entries[index + 1];
            if (end - start != rowWidth / 2 || low.getSource().getType() != high.getSource().getType()) {
                return false;
            }
            reads.push_back({low.getResult(), high.getResult(), low.getSource(), {}, {}});
        }
    }
    return true;
}

bool PackingPlan::normalizeInput(Value& part)
{
    if (part.getType() == fp32) {
        return true;
    }
    auto type = cast<VMIVRegType>(part.getType());
    if (!type.getElementType().isBF16() || type.hasLayout() || type.getElementCount() != rowWidth ||
        !part.hasOneUse()) {
        return false;
    }
    auto ext = dyn_cast<VMIExtFOp>(*part.user_begin());
    if (!ext || ext->getNumOperands() != 1 || ext.getResult().getType() != fp32) {
        return false;
    }
    part = ext.getResult();
    return true;
}

bool PackingPlan::normalizeOutput()
{
    if (write.low.getType() != write.high.getType()) {
        return false;
    }
    if (write.low.getType() != fp32) {
        auto type = cast<VMIVRegType>(write.low.getType());
        auto a = write.low.getDefiningOp<VMITruncFOp>();
        auto b = write.high.getDefiningOp<VMITruncFOp>();
        if (!type.getElementType().isBF16() || type.hasLayout() || type.getElementCount() != rowWidth || !a || !b ||
            a->getNumOperands() != 1 || b->getNumOperands() != 1 || a->getAttrs() != b->getAttrs() ||
            (a.getRounding() && *a.getRounding() != "R")) {
            return false;
        }
        write.narrow = a;
        write.low = a->getOperand(0);
        write.high = b->getOperand(0);
    }
    return true;
}

bool PackingPlan::validateGraph()
{
    fp32 = VMIVRegType::get(loop.getContext(), rowWidth, Float32Type::get(loop.getContext()), {});
    llvm::DenseSet<Value> available;
    for (auto& input : reads) {
        for (Value* part : {&input.low, &input.high}) {
            if (!normalizeInput(*part)) {
                return false;
            }
            available.insert(*part);
        }
    }
    auto isAvailable = [&](Value operand) {
        if (operand == mask || available.contains(operand)) {
            return true;
        }
        if (operand.getType() != fp32 || !loop.isDefinedOutsideOfLoop(operand)) {
            return false;
        }
        auto constant = operand.getDefiningOp<VMIConstantOp>();
        bool isSplat = constant && cast<DenseElementsAttr>(constant.getValue()).isSplat();
        return operand.getDefiningOp<VMIBroadcastOp>() || isSplat;
    };
    for (auto* op : arithmetic) {
        if (op->getResult(0).getType() != fp32) {
            return false;
        }
        if (auto broadcast = dyn_cast<VMIBroadcastOp>(op)) {
            if (varying.contains(broadcast.getValue()) || !loop.isDefinedOutsideOfLoop(broadcast.getValue())) {
                return false;
            }
        } else if (!llvm::all_of(op->getOperands(), isAvailable)) {
            return false;
        }
        available.insert(op->getResult(0));
    }
    return normalizeOutput() && !reads.empty() && available.contains(write.low) && available.contains(write.high);
}

bool PackingPlan::analyze()
{
    if ((loop.getBody()->getOps<VMIMaskedStoreOp>().empty() && loop.getBody()->getOps<VMIScatterOp>().empty()) ||
        loop.getNumResults() || !loop.getInductionVar().getType().isIndex()) {
        return false;
    }
    LoopAccesses accesses;
    if (!collectOperations(accesses)) {
        return false;
    }
    interleaved = !accesses.gathers.empty();
    if (!(interleaved ? matchInterleaved(accesses) : matchStores(accesses))) {
        return false;
    }
    auto maskType = cast<VMIMaskType>(mask.getType());
    bool isHalfRowActive = getStrideActiveLanes(mask) == rowWidth / 2;
    bool matchesRowWidth = maskType.getElementCount() == rowWidth;
    if (!isHalfRowActive || !matchesRowWidth) {
        return false;
    }
    return pairLoads(accesses.loads) && validateGraph();
}

bool PackingPlan::hasRowStride(Value offset)
{
    Operation* mul = offset.getDefiningOp();
    if (isScalarAddOp(mul)) {
        Value base = getScalarLhs(mul);
        Value stride = getScalarRhs(mul);
        if (varying.contains(base)) {
            std::swap(base, stride);
        }
        if (varying.contains(base)) {
            return false;
        }
        mul = stride.getDefiningOp();
    }
    if (!isScalarMulOp(mul)) {
        return false;
    }
    Value factor = getScalarRhs(mul);
    Value induction = getScalarLhs(mul);
    if (getConstantIndexValue(factor) != rowWidth) {
        std::swap(factor, induction);
    }
    Operation* index = induction.getDefiningOp();
    if (isScalarTruncOp(index)) {
        index = index->getOperand(0).getDefiningOp();
    }
    bool rowScale = getConstantIndexValue(factor) == rowWidth;
    return rowScale && isScalarIndexCastOp(index) && index->getOperand(0) == loop.getInductionVar();
}

std::optional<UBByteRange> streamRange(const Stream& stream, Operation* context)
{
    integer_range::AddressRange range{0, 0};
    if (stream.offset) {
        auto offset = getLoopOffsetRange(stream.offset, context);
        if (!offset || offset->lo < 0 || offset->hi > INT32_MAX) {
            return std::nullopt;
        }
        range = *offset;
    }
    int64_t bytes = getPTOStorageElemByteSize(cast<PtrType>(stream.ptr.getType()).getElementType());
    return getUBByteRange(stream.ptr, range.lo * bytes, (range.hi + rowWidth) * bytes, context);
}

bool PackingPlan::validTripCount(Value offset)
{
    if (!offset.getType().isInteger(16) && !offset.getType().isInteger(32)) {
        return false;
    }
    int64_t maxTrips = (offset.getType().isInteger(16) ? INT16_MAX : INT32_MAX) / rowWidth + 1;
    auto upper = getConstantIndexValue(loop.getUpperBound());
    if (!upper || *upper < 2 || *upper > maxTrips) {
        return false;
    }
    return getConstantIndexValue(loop.getLowerBound()) == 0 && getConstantIndexValue(loop.getStep()) == 1;
}

// Moving the next iteration's reads above a write is legal for an
// in-place unit-stride stream or a provably disjoint allocation range.
bool PackingPlan::independent()
{
    auto ptr = write.ptr.getDefiningOp<AddPtrOp>();
    Value base = write.offset ? write.ptr : ptr.getPtr();
    Value offset = write.offset ? write.offset : ptr.getOffset();
    Operation* context = loop.getBody()->getTerminator();
    if (!validTripCount(offset) || varying.contains(base) || !hasRowStride(offset) ||
        !getLoopOffsetRange(offset, context)) {
        return false;
    }
    auto data = streamRange(write, context);
    for (const auto& input : reads) {
        if (input.ptr == write.ptr && input.offset == write.offset) {
            continue;
        }
        if (interleaved && varying.contains(input.ptr)) {
            return false;
        }
        auto other = streamRange(input, context);
        if (!data || !other || (data->begin < other->end && other->begin < data->end)) {
            return false;
        }
    }
    return true;
}

// Rebuild just the address expressions needed by the new full-row loads.
Value materialize(OpBuilder& builder, IRMapping& map, Block* body, Value value)
{
    if (map.contains(value) || value.getParentBlock() != body) {
        return map.lookupOrDefault(value);
    }
    Operation* op = value.getDefiningOp();
    for (Value operand : op->getOperands()) {
        materialize(builder, map, body, operand);
    }
    builder.clone(*op, map);
    return map.lookup(value);
}

class VMIVectorPacking {
public:
    explicit VMIVectorPacking(PackingPlan& plan) : plan(plan), loop(plan.loop), builder(loop), loc(loop.getLoc()) {}
    void emit(bool independent);

private:
    PackingPlan& plan;
    scf::ForOp loop;
    OpBuilder builder;
    Location loc;
    Value width, active;
    Value indices[2];
    IRMapping common;

    Value get(IRMapping& map, Value value) { return materialize(builder, map, loop.getBody(), value); }
    Operation* shuffle(Value a, Value b, bool zip);
    void buildIndices();
    void pack(const Stream& input, IRMapping& map, IRMapping* next);
    void hoistInvariants();
    Value loadRow(const Stream& input, Value ptr, Value offset);
    void storeRow(IRMapping& addresses, Value value, Value offset);
    void emitBody(Value index, bool two);
};

Operation* VMIVectorPacking::shuffle(Value a, Value b, bool zip)
{
    if (zip) {
        return builder.create<VMIVintlvOp>(loc, plan.fp32, plan.fp32, a, b, active, StringAttr());
    }
    return builder.create<VMIVdintlvOp>(loc, plan.fp32, plan.fp32, a, b, active, StringAttr());
}

void VMIVectorPacking::buildIndices()
{
    if (plan.interleaved && plan.reads.size() > 1) {
        OpBuilder ib(loop);
        if (auto outer = dyn_cast<scf::ForOp>(loop->getParentOp())) {
            ib.setInsertionPoint(outer);
        }
        auto type = VMIVRegType::get(builder.getContext(), rowWidth, builder.getI32Type(), {});
        Value zero = ib.create<arith::ConstantIntOp>(loc, 0, 32);
        Value ramp = ib.create<VMIIotaOp>(loc, type, zero, StringAttr());
        auto splat = [&](int32_t value) -> Value {
            Value scalar = ib.create<arith::ConstantIntOp>(loc, value, 32);
            return ib.create<VMIBroadcastOp>(loc, type, scalar);
        };
        indices[0] = ib.create<VMIAndIOp>(loc, type, ramp, splat(31), ValueRange{}, StringAttr());
        indices[1] = ib.create<VMIOrIOp>(loc, type, indices[0], splat(32), ValueRange{}, StringAttr());
    }
}

void VMIVectorPacking::pack(const Stream& input, IRMapping& map, IRMapping* next)
{
    Value a = get(map, input.low);
    if (plan.interleaved) {
        map.map(input.low, builder.create<VMIVselrOp>(loc, plan.fp32, a, indices[0]).getResult());
        map.map(input.high, builder.create<VMIVselrOp>(loc, plan.fp32, a, indices[1]).getResult());
        return;
    }
    Value b = next ? get(*next, input.low) : a;
    Operation* halves = shuffle(a, b, true);
    map.map(input.low, halves->getResult(0));
    map.map(input.high, halves->getResult(1));
}

void VMIVectorPacking::hoistInvariants()
{
    for (Operation& op : loop.getBody()->without_terminator()) {
        if (op.getNumResults() == 1 && !plan.varying.contains(op.getResult(0)) &&
            !isa<VMIVRegType, VMIMaskType>(op.getResult(0).getType()) && isPure(&op)) {
            get(common, op.getResult(0));
        }
    }
    for (auto& input : plan.reads) {
        if (!input.offset && !plan.varying.contains(input.ptr)) {
            pack(input, common, nullptr);
        }
    }
    for (auto* op : plan.arithmetic) {
        if (!plan.varying.contains(op->getResult(0))) {
            get(common, op->getResult(0));
        }
    }
}

Value VMIVectorPacking::loadRow(const Stream& input, Value ptr, Value offset)
{
    auto ext = input.low.getDefiningOp<VMIExtFOp>();
    if (!ext) {
        return builder.create<VMILoadOp>(loc, plan.fp32, ptr, offset);
    }
    Value raw = ext->getOperand(0);
    Value row = builder.create<VMILoadOp>(loc, raw.getType(), ptr, offset);
    IRMapping conversion;
    conversion.map(raw, row);
    return builder.clone(*ext, conversion)->getResult(0);
}

void VMIVectorPacking::storeRow(IRMapping& addresses, Value value, Value offset)
{
    if (plan.write.narrow) {
        IRMapping conversion;
        conversion.map(plan.write.low, value);
        value = builder.clone(*plan.write.narrow, conversion)->getResult(0);
    }
    if (!plan.interleaved) {
        offset = builder.create<arith::ConstantIndexOp>(loc, 0);
    }
    builder.create<VMIStoreOp>(loc, value, get(addresses, plan.write.ptr), offset);
}

void VMIVectorPacking::emitBody(Value index, bool two)
{
    IRMapping map = common;
    IRMapping next = common;
    map.map(loop.getInductionVar(), index);
    if (two && !plan.interleaved) {
        Value other = builder.create<arith::AddIOp>(loc, index, loop.getStep());
        next.map(loop.getInductionVar(), other);
    }
    Value offsets[2];
    for (const auto& input : plan.reads) {
        if (map.contains(input.low)) {
            continue;
        }
        if (!input.offset) {
            pack(input, map, two ? &next : nullptr);
            continue;
        }
        Value ptr = get(map, input.ptr);
        Value start = get(map, input.offset);
        offsets[0] = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), start);
        Value a = loadRow(input, ptr, offsets[0]);
        Value b = a;
        if (two) {
            offsets[1] = builder.create<arith::AddIOp>(loc, offsets[0], width);
            b = loadRow(input, ptr, offsets[1]);
        }
        Operation* split = shuffle(a, b, false);
        map.map(input.low, split->getResult(0));
        map.map(input.high, split->getResult(1));
    }
    Value low = get(map, plan.write.low);
    Value high = get(map, plan.write.high);
    Operation* rows = shuffle(low, high, plan.interleaved);
    storeRow(map, rows->getResult(0), offsets[0]);
    if (two) {
        storeRow(plan.interleaved ? map : next, rows->getResult(1), offsets[1]);
    }
}

void VMIVectorPacking::emit(bool independent)
{
    width = builder.create<arith::ConstantIndexOp>(loc, rowWidth);
    active = builder.create<VMICreateMaskOp>(loc, plan.mask.getType(), width);
    common.map(plan.mask, active);
    buildIndices();
    Value end = loop.getUpperBound();
    Value step = loop.getStep();
    bool tail = false;
    if (independent) {
        hoistInvariants();
        int64_t count = *getConstantIndexValue(end);
        tail = count % 2;
        end = builder.create<arith::ConstantIndexOp>(loc, count - tail);
        step = builder.create<arith::ConstantIndexOp>(loc, 2);
    }
    auto replacement = builder.create<scf::ForOp>(loc, loop.getLowerBound(), end, step);
    builder.setInsertionPointToStart(replacement.getBody());
    emitBody(replacement.getInductionVar(), independent);
    if (tail) {
        builder.setInsertionPoint(loop);
        emitBody(end, false);
    }
    loop.erase();
}
} // namespace

void mlir::pto::combinePartialVectors(ModuleOp module)
{
    module.walk([](scf::ForOp loop) {
        PackingPlan plan;
        plan.loop = loop;
        if (!plan.analyze()) {
            return;
        }
        bool independent = plan.independent();
        if (!independent) {
            auto destination = plan.write.ptr.getDefiningOp<AddPtrOp>();
            if (plan.interleaved || plan.reads.size() != 1 || !destination ||
                !isInterleavedAddressAligned(destination.getPtr(), destination.getOffset())) {
                return;
            }
        }
        VMIVectorPacking(plan).emit(independent);
    });
    module.walk([](Block* block) { reuseLoads(*block); });
}
