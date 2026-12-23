// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTOPlanMemoryModern.cpp - modern static local memory planner -------===//
// Interval placement jointly budgets tiles and pinned reservations. Liveness
// and alias analysis define conflicts; all byte ranges are verified before
// addresses are materialized.

#include <limits>
#include <tuple>
#include "PTOPlanMemoryPolicy.h"
#include "PTOPlanMxScale.h"
#include "PTO/IR/PTOMultiBuffer.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/PTOTileStorage.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/Passes.h"
#include "Utils.h"
#include "IntervalMemoryAllocator.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::pto;

namespace {
struct MemSpec {
    uint64_t capacityBytes = 0;
    uint64_t alignmentBytes = 1;
};

struct RootInfo {
    Value root;
    Operation* defOp = nullptr;
    AddressSpace space = AddressSpace::Zero;
    std::optional<MxScaleBank> mxBank;
    uint64_t rawSlotBytes = 0;
    uint64_t slotBytes = 0;
    uint64_t totalBytes = 0;
    uint64_t alignmentBytes = 1;
    uint64_t slotCount = 1;
    unsigned allocIndex = 0;
    unsigned freeIndex = 0;
    bool hasWriter = false;
    bool hasUseBeforeFirstWrite = false;
    bool hasScaleLifetime = false;
    bool hasFixpipeWrite = false;
    unsigned accessCount = 0;
    unsigned writeAccessCount = 0;
    unsigned loopAccessCount = 0;
    unsigned pipeVAccessCount = 0;
    unsigned mteAccessCount = 0;
    SmallVector<uint64_t> offsets;
};

using RootList = SmallVector<Value, mlir::pto::kValue4>;

struct OpAccess {
    Operation* op = nullptr;
    PIPE pipe = PIPE::PIPE_ALL;
    unsigned opIndex = 0;
    bool inLoop = false;
    RootList reads;
    RootList writes;
};

using RootPairKey = std::pair<Value, Value>;

static RootPairKey makeOrderedRootPairKey(Value lhs, Value rhs)
{
    const auto lhsOpaque = lhs.getAsOpaquePointer();
    const auto rhsOpaque = rhs.getAsOpaquePointer();
    return lhsOpaque < rhsOpaque ? RootPairKey{lhs, rhs} : RootPairKey{rhs, lhs};
}

struct ConflictFacts {
    DenseMap<Value, RootList> forbidAlias;
    DenseSet<Value> loadDerivedRoots;
    DenseSet<Value> tpopConsumerRoots;
    DenseMap<Value, SmallVector<unsigned>> tpopConsumerWriteIndices;
    DenseMap<Value, RootList> branchExclusiveRoots;
    DenseSet<Value> loopCarriedRoots;
    SmallVector<OpAccess> opAccesses;
    DenseMap<RootPairKey, uint64_t> pairReusePenalty;
    bool targetHazardEnabled = false;
};

static bool areBranchExclusive(Value lhs, Value rhs, const ConflictFacts& facts)
{
    const bool isLoopCarried = facts.loopCarriedRoots.contains(lhs) || facts.loopCarriedRoots.contains(rhs);
    if (isLoopCarried) {
        return false;
    }
    auto it = facts.branchExclusiveRoots.find(lhs);
    if (it == facts.branchExclusiveRoots.end()) {
        return false;
    }
    return llvm::is_contained(it->second, rhs);
}

static uint64_t alignUp(uint64_t value, uint64_t align)
{
    if (align == 0) {
        return value;
    }
    return ((value + align - 1) / align) * align;
}

static std::optional<AddressSpace> getBufferAddressSpace(Type type)
{
    if (auto tileType = dyn_cast<TileBufType>(type)) {
        if (auto attr = dyn_cast_or_null<AddressSpaceAttr>(tileType.getMemorySpace())) {
            return attr.getAddressSpace();
        }
        return std::nullopt;
    }

    if (auto convType = dyn_cast<ConvTileBufType>(type)) {
        if (auto attr = dyn_cast_or_null<AddressSpaceAttr>(convType.getMemorySpace())) {
            return attr.getAddressSpace();
        }
        return std::nullopt;
    }

    if (auto multiType = dyn_cast<MultiTileBufType>(type)) {
        return getBufferAddressSpace(multiType.getSlotType());
    }

    return std::nullopt;
}

static bool isPlannableLocalSpace(std::optional<AddressSpace> space)
{
    return space && *space != AddressSpace::GM && *space != AddressSpace::Zero;
}

static MemSpec getMemSpec(PTOArch arch, AddressSpace space)
{
    switch (space) {
        case AddressSpace::VEC:
            return {arch == PTOArch::A5 ? 253952ULL : 196608ULL, 256};
        case AddressSpace::MAT:
            return {524288ULL, 256};
        case AddressSpace::LEFT:
        case AddressSpace::RIGHT:
            return {65536ULL, 4096};
        case AddressSpace::ACC:
            return {arch == PTOArch::A5 ? 262144ULL : 131072ULL, 4096};
        case AddressSpace::BIAS:
            return {65536ULL, 256};
        case AddressSpace::SCALING:
            return {arch == PTOArch::A5 ? 4096ULL : 196608ULL, 256};
        case AddressSpace::GM:
        case AddressSpace::Zero:
            break;
    }
    return {};
}

static FailureOr<uint64_t> computeConvTileBytes(ConvTileBufType type)
{
    uint64_t elemBytes = getPTOStorageElemByteSize(type.getElementType());
    const bool invalidCapacity = elemBytes == 0 || type.getBufferSizeValue() <= 0;
    if (invalidCapacity) {
        return failure();
    }
    uint64_t bufferSize = static_cast<uint64_t>(type.getBufferSizeValue());
    const bool overflows = bufferSize > std::numeric_limits<uint64_t>::max() / elemBytes;
    if (overflows) {
        return failure();
    }
    return bufferSize * elemBytes;
}

static FailureOr<uint64_t> computeStaticBufferBytes(Value value)
{
    if (auto tileType = dyn_cast<TileBufType>(value.getType())) {
        return getPTOTileStorageBytes(tileType);
    }
    if (auto convType = dyn_cast<ConvTileBufType>(value.getType())) {
        return computeConvTileBytes(convType);
    }
    if (auto multiType = dyn_cast<MultiTileBufType>(value.getType())) {
        return getPTOTileStorageBytes(multiType.getSlotType());
    }
    return failure();
}

static LogicalResult setRootBufferExtent(RootInfo& info, uint64_t rawSlotBytes, PTOArch arch)
{
    uint64_t slotCount = 1;
    if (auto multiType = dyn_cast<MultiTileBufType>(info.root.getType())) {
        slotCount = multiType.getCount();
    } else if (auto attr = info.defOp->getAttrOfType<IntegerAttr>(pto::kPtoMultiBufferAttrName)) {
        slotCount = attr.getValue().getZExtValue();
    }

    MemSpec spec = getMemSpec(arch, info.space);
    uint64_t footprint = rawSlotBytes;
    if (arch == PTOArch::A5 && info.space == AddressSpace::SCALING) {
        auto slotType = getMxScaleAllocationSlotType(info.root);
        info.mxBank = slotType ? getMxScaleBank(slotType.getElementType(), slotType.getConfigAttr()) : std::nullopt;
        if (slotType) {
            const auto scaleBytes = getPTOTileAllocationFootprint(slotType, arch);
            if (failed(scaleBytes)) {
                return info.defOp->emitError("cannot bound an A5 scale slot for memory planning");
            }
            footprint = std::max(footprint, *scaleBytes);
        }
        if (info.mxBank) {
            spec = {kA5MxScaleBankBytes, kA5MxScaleAlignBytes};
        }
    }

    const uint64_t largest = std::numeric_limits<uint64_t>::max();
    if (slotCount == 0 || footprint > largest - (spec.alignmentBytes - 1)) {
        return info.defOp->emitError("local buffer extent is too large for memory planning");
    }
    const uint64_t slotBytes = alignUp(footprint, spec.alignmentBytes);
    if (slotBytes > largest / slotCount) {
        return info.defOp->emitError("multi-buffer extent is too large for memory planning");
    }
    info.rawSlotBytes = footprint;
    info.slotBytes = slotBytes;
    info.totalBytes = slotBytes * slotCount;
    info.alignmentBytes = spec.alignmentBytes;
    info.slotCount = slotCount;
    return success();
}

static void appendUniqueRoot(RootList& roots, Value root)
{
    if (llvm::is_contained(roots, root)) {
        return;
    }
    roots.push_back(root);
}

static RootList unionRoots(const RootList& lhs, const RootList& rhs)
{
    RootList result = lhs;
    for (Value root : rhs) {
        appendUniqueRoot(result, root);
    }
    return result;
}

static SmallVector<Value> getWrittenNonDpsOperands(Operation* op, ValueRange dpsInits)
{
    SmallVector<Value> scratchOperands;
    auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memEffect) {
        return scratchOperands;
    }

    SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, mlir::pto::kValue8> effects;
    memEffect.getEffects(effects);
    for (const auto& effect : effects) {
        if (!isa<MemoryEffects::Write>(effect.getEffect())) {
            continue;
        }
        Value value = effect.getValue();
        if (!value) {
            continue;
        }
        if (!llvm::is_contained(op->getOperands(), value)) {
            continue;
        }
        if (llvm::is_contained(dpsInits, value)) {
            continue;
        }
        if (!llvm::is_contained(scratchOperands, value)) {
            scratchOperands.push_back(value);
        }
    }
    return scratchOperands;
}

static bool isInsideLoop(Operation* op)
{
    return op->getParentOfType<scf::ForOp>() != nullptr || op->getParentOfType<scf::WhileOp>() != nullptr;
}

static ValueRange getDpsInits(Operation* op)
{
    if (auto dpsOp = dyn_cast<pto::PTO_DpsInitOpInterface>(op)) {
        return dpsOp.getDpsInits();
    }
    if (auto dpsOp = dyn_cast<DestinationStyleOpInterface>(op)) {
        return dpsOp.getDpsInits();
    }
    return ValueRange();
}

struct PlannerAnalysis {
    func::FuncOp func;
    DenseMap<Value, RootList> valueToRoots;
    DenseSet<Value> splitTpopDerivedValues;
    SmallVector<Operation*> linearOps;
    DenseMap<Operation*, unsigned> opToIndex;
    SmallVector<RootInfo> roots;
    DenseMap<Value, unsigned> rootIndexByValue;
    ConflictFacts facts;
    struct DeferredLoopOuterExemption {
        Operation* loopOp = nullptr;
        unsigned loopStartIndex = 0;
        unsigned loopEndIndex = 0;
        unsigned rootIndex = 0;
    };
    SmallVector<DeferredLoopOuterExemption> deferredLoopOuterExemptions;
    bool failed = false;

    explicit PlannerAnalysis(func::FuncOp func) : func(func)
    {
        facts.targetHazardEnabled = getTargetArch(func.getOperation()) == PTOArch::A3;
    }

    RootList getRoots(Value value) const
    {
        auto it = valueToRoots.find(value);
        if (it == valueToRoots.end()) {
            return {};
        }
        return it->second;
    }

    void setRoots(Value value, const RootList& roots)
    {
        if (roots.empty()) {
            return;
        }
        valueToRoots[value] = roots;
    }

    void mergeRoots(Value value, const RootList& roots)
    {
        if (roots.empty()) {
            return;
        }
        setRoots(value, unionRoots(getRoots(value), roots));
    }

    void addRoot(Value value, Operation* defOp)
    {
        if (rootIndexByValue.contains(value)) {
            return;
        }

        auto space = getBufferAddressSpace(value.getType());
        if (!isPlannableLocalSpace(space)) {
            return;
        }

        auto bytesOr = computeStaticBufferBytes(value);
        if (mlir::failed(bytesOr)) {
            defOp->emitError(
                "requires a static local buffer shape and known element "
                "byte size for memory planning");
            failed = true;
            return;
        }

        RootInfo info;
        info.root = value;
        info.defOp = defOp;
        info.space = *space;
        if (mlir::failed(setRootBufferExtent(info, *bytesOr, getTargetArch(func)))) {
            failed = true;
            return;
        }
        roots.push_back(info);
        rootIndexByValue[value] = roots.size() - 1;
        valueToRoots[value] = RootList{value};
    }

    void markAliasUse(Value value, unsigned index)
    {
        for (Value root : getRoots(value)) {
            auto found = rootIndexByValue.find(root);
            if (found == rootIndexByValue.end()) {
                continue;
            }
            RootInfo& info = roots[found->second];
            if (index < info.allocIndex) {
                info.allocIndex = index;
            }
            info.freeIndex = std::max(info.freeIndex, index);
        }
    }

    void markDataUse(Value value, unsigned index)
    {
        markAliasUse(value, index);
        for (Value root : getRoots(value)) {
            auto found = rootIndexByValue.find(root);
            const bool unreadBeforeWrite = found != rootIndexByValue.end() && !roots[found->second].hasWriter;
            if (unreadBeforeWrite) {
                roots[found->second].hasUseBeforeFirstWrite = true;
            }
        }
    }

    void markWrite(Value value, unsigned index)
    {
        for (Value root : getRoots(value)) {
            auto found = rootIndexByValue.find(root);
            if (found == rootIndexByValue.end()) {
                continue;
            }
            RootInfo& info = roots[found->second];
            // Fresh local allocations have no incoming data. Even a conditional
            // or single-slot first write can start the interval. A prior write
            // through any alias pins that start, including across branches.
            // Loop back-edges separately require a guaranteed full overwrite.
            if (!info.hasWriter && !info.hasUseBeforeFirstWrite) {
                info.allocIndex = index;
            }
            info.hasWriter = true;
            info.freeIndex = std::max(info.freeIndex, index);
        }
    }

    void addForbidAlias(Value a, Value b)
    {
        if (a == b) {
            return;
        }
        const bool bothPlanned = rootIndexByValue.contains(a) && rootIndexByValue.contains(b);
        if (!bothPlanned) {
            return;
        }
        appendUniqueRoot(facts.forbidAlias[a], b);
        appendUniqueRoot(facts.forbidAlias[b], a);
    }

    bool hasForbidAlias(Value a, Value b) const
    {
        if (a == b) {
            return false;
        }
        auto it = facts.forbidAlias.find(a);
        if (it == facts.forbidAlias.end()) {
            return false;
        }
        return llvm::is_contained(it->second, b);
    }

    void addForbidAliasBetweenRoots(const RootList& lhsRoots, const RootList& rhsRoots)
    {
        for (Value lhs : lhsRoots) {
            for (Value rhs : rhsRoots) {
                addForbidAlias(lhs, rhs);
            }
        }
    }

    void markRoots(DenseSet<Value>& set, const RootList& roots) const
    {
        for (Value root : roots) {
            set.insert(root);
        }
    }

    bool rootsContain(const DenseSet<Value>& set, const RootList& roots) const
    {
        return llvm::any_of(roots, [&set](Value root) { return set.contains(root); });
    }

    bool isSplitTpopDerived(Value value) const
    {
        return splitTpopDerivedValues.contains(value);
    }

    bool operandsContainSplitTpopDerived(Operation* op) const
    {
        return llvm::any_of(op->getOperands(), [this](Value operand) { return isSplitTpopDerived(operand); });
    }

    bool operandsContainLoadDerivedRoot(Operation* op) const
    {
        return llvm::any_of(op->getOperands(), [this](Value operand) {
            return rootsContain(facts.loadDerivedRoots, getRoots(operand));
        });
    }

    void propagateSplitTpopDerived(Value result, ValueRange sources)
    {
        if (!result) {
            return;
        }
        if (llvm::any_of(sources, [this](Value source) { return isSplitTpopDerived(source); })) {
            splitTpopDerivedValues.insert(result);
        }
    }

    void propagateSplitTpopDerivedFromRoots(Value result, Value source)
    {
        if (!result || !source) {
            return;
        }
        if (isSplitTpopDerived(source)) {
            splitTpopDerivedValues.insert(result);
        }
    }

    void propagateSplitTpopDerivedFromOperands(Operation* op)
    {
        if (!operandsContainSplitTpopDerived(op)) {
            return;
        }
        for (Value result : op->getResults()) {
            splitTpopDerivedValues.insert(result);
        }
    }

    bool isRootDefinedInRegion(Value root, const Region& region) const
    {
        auto it = rootIndexByValue.find(root);
        if (it == rootIndexByValue.end()) {
            return false;
        }

        Operation* defOp = roots[it->second].defOp;
        for (Operation* cur = defOp; cur; cur = cur->getParentOp()) {
            const bool insideRegion = cur->getParentRegion() == &region;
            if (insideRegion) {
                return true;
            }
        }
        return false;
    }

    void addBranchExclusivePair(Value lhs, Value rhs)
    {
        if (lhs == rhs) {
            return;
        }
        const bool bothPlanned = rootIndexByValue.contains(lhs) && rootIndexByValue.contains(rhs);
        if (!bothPlanned) {
            return;
        }
        appendUniqueRoot(facts.branchExclusiveRoots[lhs], rhs);
        appendUniqueRoot(facts.branchExclusiveRoots[rhs], lhs);
    }

    void recordIfBranchExclusivity(scf::IfOp ifOp)
    {
        const bool hasNoResults = ifOp.getNumResults() == 0;
        if (hasNoResults) {
            return;
        }

        auto thenYield = cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
        auto elseYield = cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator());
        for (auto [thenVal, elseVal] : llvm::zip(thenYield.getResults(), elseYield.getResults())) {
            RootList thenLocalRoots;
            RootList elseLocalRoots;
            for (Value root : getRoots(thenVal)) {
                if (isRootDefinedInRegion(root, ifOp.getThenRegion())) {
                    appendUniqueRoot(thenLocalRoots, root);
                }
            }
            for (Value root : getRoots(elseVal)) {
                if (isRootDefinedInRegion(root, ifOp.getElseRegion())) {
                    appendUniqueRoot(elseLocalRoots, root);
                }
            }

            for (Value thenRoot : thenLocalRoots) {
                for (Value elseRoot : elseLocalRoots) {
                    addBranchExclusivePair(thenRoot, elseRoot);
                }
            }
        }
    }

    void recordDpsScratchConflicts(Operation* op, ValueRange dpsInits)
    {
        RootList outputRoots;
        for (Value init : dpsInits) {
            outputRoots = unionRoots(outputRoots, getRoots(init));
        }
        if (outputRoots.empty()) {
            return;
        }

        for (Value scratch : getWrittenNonDpsOperands(op, dpsInits)) {
            addForbidAliasBetweenRoots(getRoots(scratch), outputRoots);
            for (Value operand : op->getOperands()) {
                if (operand == scratch || llvm::is_contained(dpsInits, operand)) {
                    continue;
                }
                addForbidAliasBetweenRoots(getRoots(scratch), getRoots(operand));
            }
        }
    }

    void recordInplacePolicyConflicts(Operation* op, ValueRange dpsInits)
    {
        RootList outputRoots;
        for (Value init : dpsInits) {
            outputRoots = unionRoots(outputRoots, getRoots(init));
        }
        if (outputRoots.empty()) {
            return;
        }

        InplacePolicy policy = getInplacePolicy(op);
        if (policy.notInplaceSafe) {
            for (Value operand : op->getOperands()) {
                if (llvm::is_contained(dpsInits, operand)) {
                    continue;
                }
                addForbidAliasBetweenRoots(getRoots(operand), outputRoots);
            }
        }

        for (unsigned operandIndex : policy.forbidOutputAliasOperands) {
            if (operandIndex >= op->getNumOperands()) {
                continue;
            }
            Value operand = op->getOperand(operandIndex);
            if (llvm::is_contained(dpsInits, operand)) {
                continue;
            }
            addForbidAliasBetweenRoots(getRoots(operand), outputRoots);
        }

        for (Value operand : policy.forbidOutputAliasValues) {
            const bool skipOperand = !static_cast<bool>(operand) || llvm::is_contained(dpsInits, operand);
            if (skipOperand) {
                continue;
            }
            addForbidAliasBetweenRoots(getRoots(operand), outputRoots);
        }
    }

    void addOutputPairAliasConflicts(Value lhsOutput, Value rhsOutput)
    {
        if (lhsOutput == rhsOutput) {
            return;
        }
        for (Value lhsRoot : getRoots(lhsOutput)) {
            for (Value rhsRoot : getRoots(rhsOutput)) {
                if (!areBranchExclusive(lhsRoot, rhsRoot, facts)) {
                    addForbidAlias(lhsRoot, rhsRoot);
                }
            }
        }
    }

    void recordDistinctWriteOutputConflicts(Operation* op, ValueRange dpsInits)
    {
        // Two distinct written destination operands of the same op cannot alias
        // each other even when one output is dead (point lifetime `[k, k]`) and
        // its layout matches the other output: the op writes both destinations
        // and a later write would clobber an earlier live output.
        SmallVector<Value> writtenOutputs(dpsInits.begin(), dpsInits.end());
        for (Value scratch : getWrittenNonDpsOperands(op, dpsInits)) {
            if (!llvm::is_contained(writtenOutputs, scratch)) {
                writtenOutputs.push_back(scratch);
            }
        }
        for (size_t lhsIdx = 0; lhsIdx < writtenOutputs.size(); ++lhsIdx) {
            for (size_t rhsIdx = lhsIdx + 1; rhsIdx < writtenOutputs.size(); ++rhsIdx) {
                addOutputPairAliasConflicts(writtenOutputs[lhsIdx], writtenOutputs[rhsIdx]);
            }
        }
    }

    void recordDpsInplaceConflicts(Operation* op, ValueRange dpsInits)
    {
        recordDistinctWriteOutputConflicts(op, dpsInits);
        const bool hasPayloadDpsInits = isa<pto::PTO_DpsInitOpInterface>(op) && !dpsInits.empty();
        if (!hasPayloadDpsInits) {
            return;
        }

        recordDpsScratchConflicts(op, dpsInits);
        recordInplacePolicyConflicts(op, dpsInits);
    }

    void recordSemanticNoAliasConflicts(Operation* op)
    {
        for (const auto& [lhs, rhs] : getSemanticNoAliasPairs(op)) {
            addForbidAliasBetweenRoots(getRoots(lhs), getRoots(rhs));
        }
    }

    void recordLoadDerivedRoots(Operation* op, ValueRange dpsInits)
    {
        if (!isa<pto::TLoadOp, pto::TPrefetchOp>(op)) {
            return;
        }

        for (Value init : dpsInits) {
            markRoots(facts.loadDerivedRoots, getRoots(init));
        }
    }

    void recordTpopConsumerRoots(Operation* op, ValueRange dpsInits, unsigned opIndex)
    {
        if (!facts.targetHazardEnabled) {
            return;
        }
        const bool mixesTpopAndLoad = operandsContainSplitTpopDerived(op) && operandsContainLoadDerivedRoot(op);
        if (!mixesTpopAndLoad) {
            return;
        }

        RootList outputRoots;
        for (Value init : dpsInits) {
            outputRoots = unionRoots(outputRoots, getRoots(init));
        }
        markRoots(facts.tpopConsumerRoots, outputRoots);
        for (Value root : outputRoots) {
            SmallVector<unsigned>& indices = facts.tpopConsumerWriteIndices[root];
            if (!llvm::is_contained(indices, opIndex)) {
                indices.push_back(opIndex);
            }
        }
    }

    void recordDpsTargetHazardFacts(Operation* op, ValueRange dpsInits, unsigned opIndex)
    {
        const bool hasPayloadDpsInits = isa<pto::PTO_DpsInitOpInterface>(op) && !dpsInits.empty();
        if (!hasPayloadDpsInits) {
            return;
        }

        recordLoadDerivedRoots(op, dpsInits);
        recordTpopConsumerRoots(op, dpsInits, opIndex);
    }

    void appendAccessRoots(RootList& dst, Value value) const
    {
        for (Value root : getRoots(value)) {
            appendUniqueRoot(dst, root);
        }
    }

    void recordRootAccessStats(ArrayRef<Value> accessRoots, PIPE pipe, bool isWrite, bool inLoop)
    {
        for (Value root : accessRoots) {
            auto found = rootIndexByValue.find(root);
            if (found == rootIndexByValue.end()) {
                continue;
            }
            RootInfo& info = roots[found->second];
            ++info.accessCount;
            if (isWrite) {
                ++info.writeAccessCount;
            }
            if (inLoop) {
                ++info.loopAccessCount;
            }
            if (pipe == PIPE::PIPE_V) {
                ++info.pipeVAccessCount;
            }
            if (pipe == PIPE::PIPE_MTE2 || pipe == PIPE::PIPE_MTE3) {
                ++info.mteAccessCount;
            }
        }
    }

    void recordOpAccess(Operation* op, ValueRange dpsInits)
    {
        auto pipeOp = dyn_cast<pto::OpPipeInterface>(op);
        auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
        if (!pipeOp || !memEffect) {
            return;
        }

        OpAccess access;
        access.op = op;
        access.pipe = pipeOp.getPipe();
        access.opIndex = facts.opAccesses.size();
        access.inLoop = isInsideLoop(op);

        SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, mlir::pto::kValue8> effects;
        memEffect.getEffects(effects);
        for (const auto& effect : effects) {
            Value value = effect.getValue();
            if (!value) {
                continue;
            }
            if (isa<MemoryEffects::Read>(effect.getEffect())) {
                appendAccessRoots(access.reads, value);
            }
            if (isa<MemoryEffects::Write>(effect.getEffect())) {
                appendAccessRoots(access.writes, value);
            }
        }

        // Some PTO tile ops expose DPS destinations through the project-specific
        // interface even when a future op forgets to model MemoryEffects. Keep the
        // performance side table conservative by treating DPS inits as writes.
        for (Value init : dpsInits) {
            appendAccessRoots(access.writes, init);
        }

        const bool hasAccess = !access.reads.empty() || !access.writes.empty();
        if (hasAccess) {
            recordRootAccessStats(access.reads, access.pipe, false, access.inLoop);
            recordRootAccessStats(access.writes, access.pipe, true, access.inLoop);
            facts.opAccesses.push_back(std::move(access));
        }
    }

    void recordSplitTpopDerivedValue(Operation* op)
    {
        if (!facts.targetHazardEnabled) {
            return;
        }

        if (auto pop = dyn_cast<pto::TPopFromAicOp>(op)) {
            const bool hasSplit = pop.getSplit() != 0;
            if (hasSplit) {
                splitTpopDerivedValues.insert(pop.getTile());
            }
            return;
        }

        if (auto pop = dyn_cast<pto::TPopOp>(op)) {
            const bool hasSplit = pop.getSplit() != 0;
            if (hasSplit) {
                splitTpopDerivedValues.insert(pop.getTile());
            }
            return;
        }

        propagateSplitTpopDerivedFromOperands(op);
    }

    void seedForIterArgAliases(scf::ForOp forOp)
    {
        if (forOp.getRegion().empty()) {
            return;
        }
        Block& body = forOp.getRegion().front();
        for (auto [iterArg, initArg] : llvm::zip(body.getArguments().drop_front(1), forOp.getInitArgs())) {
            setRoots(iterArg, getRoots(initArg));
        }
    }

    void mapRegionBranchValues(ValueRange sources, ValueRange destinations)
    {
        for (auto [source, destination] : llvm::zip(sources, destinations)) {
            mergeRoots(destination, getRoots(source));
            propagateSplitTpopDerivedFromRoots(destination, source);
        }
    }

    void seedRegionBranchEntryAliases(RegionBranchOpInterface branchOp)
    {
        SmallVector<RegionSuccessor> successors;
        branchOp.getSuccessorRegions(RegionBranchPoint::parent(), successors);
        for (RegionSuccessor successor : successors) {
            if (successor.isParent()) {
                continue;
            }
            mapRegionBranchValues(branchOp.getEntrySuccessorOperands(successor), successor.getSuccessorInputs());
        }
    }

    void finalizeRegionBranchAliasesFromRegion(RegionBranchOpInterface branchOp, Region& region)
    {
        if (region.empty()) {
            return;
        }

        SmallVector<RegionSuccessor> successors;
        branchOp.getSuccessorRegions(region, successors);
        for (RegionSuccessor successor : successors) {
            ValueRange destinations = successor.getSuccessorInputs();
            if (destinations.empty()) {
                continue;
            }

            for (Block& block : region) {
                auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(block.getTerminator());
                if (!terminator) {
                    continue;
                }
                mapRegionBranchValues(terminator.getSuccessorOperands(successor), destinations);
            }
        }
    }

    void finalizeRegionBranchAliases(RegionBranchOpInterface branchOp)
    {
        for (Region& region : branchOp->getRegions()) {
            finalizeRegionBranchAliasesFromRegion(branchOp, region);
        }
    }

    // Keep every root carried across a loop-region back-edge live for the whole
    // loop, ignoring branch-exclusivity from a single iteration.
    void markLoopCarriedRootsLive(const RootList& loopCarriedRoots, unsigned loopStartIndex, unsigned loopEndIndex)
    {
        for (Value root : loopCarriedRoots) {
            auto found = rootIndexByValue.find(root);
            if (found == rootIndexByValue.end()) {
                continue;
            }
            facts.loopCarriedRoots.insert(root);
            RootInfo& info = roots[found->second];
            info.allocIndex = std::min(info.allocIndex, loopStartIndex);
            info.freeIndex = std::max(info.freeIndex, loopEndIndex);
        }
    }

    bool isFullRootPureOverwrite(Operation* op, Value init, const RootInfo& info) const
    {
        if (info.slotCount != 1 || classifyDestinationAccess(op, init) != DestinationAccess::WriteOnly) {
            return false;
        }
        return opMustFullyOverwriteRoot(op, init, info.root, info.rawSlotBytes);
    }

    bool opTouchesRoot(Operation* op, Value root) const
    {
        for (Value operand : op->getOperands()) {
            if (llvm::is_contained(getRoots(operand), root)) {
                return true;
            }
        }
        return false;
    }

    bool regionOpTouchesRoot(Operation& op, Value root) const
    {
        bool nestedTouchesRoot = false;
        op.walk([this, &op, root, &nestedTouchesRoot](Operation* nested) {
            const bool touchesNested = nested != &op && opTouchesRoot(nested, root);
            if (touchesNested) {
                nestedTouchesRoot = true;
            }
        });
        return nestedTouchesRoot || opTouchesRoot(&op, root);
    }

    // Returns true iff every execution path from the start of `block` reaches a
    // full pure overwrite of `info.root` before any data read, partial write, or
    // control-flow/nested-region access to `info.root`.
    bool blockMustKillBeforeRead(Block& block, const RootInfo& info) const
    {
        for (Operation& op : block) {
            if (isRootProjectionOp(&op)) {
                continue;
            }
            // Conservatively stop at nested regions (scf.if / nested loops) that
            // touch `info.root` before we have seen a top-level must-kill write.
            const bool hasRegions = op.getNumRegions() > 0;
            if (hasRegions) {
                if (regionOpTouchesRoot(op, info.root)) {
                    return false;
                }
                continue;
            }

            ValueRange dpsInits = getDpsInits(&op);
            for (Value operand : op.getOperands()) {
                if (llvm::is_contained(dpsInits, operand)) {
                    continue;
                }
                if (llvm::is_contained(getRoots(operand), info.root)) {
                    return false;
                }
            }
            bool killsRoot = false;
            for (Value init : dpsInits) {
                if (!llvm::is_contained(getRoots(init), info.root)) {
                    continue;
                }
                if (!isFullRootPureOverwrite(&op, init, info)) {
                    return false;
                }
                killsRoot = true;
            }
            if (killsRoot) {
                return true;
            }
        }
        return false;
    }

    enum class LoopKillExemption : uint8_t {
        None,
        AlwaysSafe,
        SafeUnlessLiveOut,
    };

    LoopKillExemption classifyLoopBodyKillExemption(Operation* loopOp, const RootInfo& info) const
    {
        if (info.slotCount != 1) {
            return LoopKillExemption::None;
        }
        if (auto forOp = dyn_cast<scf::ForOp>(loopOp)) {
            // scf.for exits only at the end of a full body iteration, so a
            // guaranteed full pure overwrite before any read leaves the final
            // written value intact on exit even when the root is live-out.
            if (blockMustKillBeforeRead(*forOp.getBody(), info)) {
                return LoopKillExemption::AlwaysSafe;
            }
            return LoopKillExemption::None;
        }
        if (auto whileOp = dyn_cast<scf::WhileOp>(loopOp)) {
            Block& before = whileOp.getBefore().front();
            Block& after = whileOp.getAfter().front();
            bool beforeTouchesRoot = false;
            Value rootValue = info.root;
            before.walk([this, rootValue, &beforeTouchesRoot](Operation* nested) {
                const bool touchesBefore = !isRootProjectionOp(nested) && opTouchesRoot(nested, rootValue);
                if (touchesBefore) {
                    beforeTouchesRoot = true;
                }
            });
            if (beforeTouchesRoot) {
                return blockMustKillBeforeRead(before, info) ? LoopKillExemption::AlwaysSafe : LoopKillExemption::None;
            }
            // Overwrites that happen only in `after` are skipped on the final
            // exiting `before` check, so they are only safe when not live-out.
            if (blockMustKillBeforeRead(after, info)) {
                return LoopKillExemption::SafeUnlessLiveOut;
            }
            return LoopKillExemption::None;
        }
        return LoopKillExemption::None;
    }

    void extendOuterRootsAcrossLoop(Operation* loopOp, unsigned loopStartIndex, unsigned loopEndIndex)
    {
        // A root defined outside the loop and touched in the body usually remains
        // live across the back-edge. Extending both endpoints covers roots whose
        // first write inside the loop deferred allocIndex past an earlier
        // loop-local scratch (e.g. a double-buffered multi-tile written before the
        // previous slot is read) as well as roots whose last use precedes a later
        // scratch.
        //
        // Exemption: a single-slot outer root with no live value entering the
        // loop (allocIndex > loopStartIndex) that is guaranteed to be fully pure-
        // overwritten before any read on every iteration carries nothing across
        // the back-edge. For scf.for and scf.while-before kills this remains safe
        // even when live-out; for scf.while-after kills we defer the live-out
        // check to finalizeDeferredLoopExemptions after the whole function walk.
        for (size_t rootIdx = 0; rootIdx < roots.size(); ++rootIdx) {
            RootInfo& info = roots[rootIdx];
            Value rootValue = info.root;
            bool definedInsideLoop = llvm::any_of(loopOp->getRegions(), [this, rootValue](const Region& region) {
                return isRootDefinedInRegion(rootValue, region);
            });
            if (definedInsideLoop || info.freeIndex < loopStartIndex) {
                continue;
            }
            LoopKillExemption exemption = LoopKillExemption::None;
            if (info.allocIndex > loopStartIndex) {
                exemption = classifyLoopBodyKillExemption(loopOp, info);
            }
            if (exemption == LoopKillExemption::AlwaysSafe) {
                continue;
            }
            if (exemption == LoopKillExemption::SafeUnlessLiveOut) {
                deferredLoopOuterExemptions.push_back(
                    {loopOp, loopStartIndex, loopEndIndex, static_cast<unsigned>(rootIdx)});
                continue;
            }
            info.allocIndex = std::min(info.allocIndex, loopStartIndex);
            info.freeIndex = std::max(info.freeIndex, loopEndIndex);
        }
    }

    // Re-evaluate deferred loop-local exemptions once the full function walk has
    // recorded all post-loop uses. If a root is observed after `loopEndIndex`,
    // its last written value must survive the loop exit (including an scf.while
    // final `before` check that exits without re-entering `after`), so restore
    // the full back-edge lifetime across the loop.
    void finalizeDeferredLoopExemptions()
    {
        for (const DeferredLoopOuterExemption& entry : deferredLoopOuterExemptions) {
            RootInfo& info = roots[entry.rootIndex];
            const bool liveOutPastLoop = info.freeIndex > entry.loopEndIndex;
            if (liveOutPastLoop) {
                info.allocIndex = std::min(info.allocIndex, entry.loopStartIndex);
                info.freeIndex = std::max(info.freeIndex, entry.loopEndIndex);
            }
        }
    }

    void finalizeForLoopLiveness(scf::ForOp forOp, unsigned loopStartIndex, unsigned loopEndIndex)
    {
        extendOuterRootsAcrossLoop(forOp, loopStartIndex, loopEndIndex);

        auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        auto zippedArgs =
            llvm::zip(forOp.getRegionIterArgs(), forOp.getResults(), forOp.getInitArgs(), yieldOp.getResults());
        for (auto [iterArg, result, initArg, yielded] : zippedArgs) {
            RootList loopCarriedRoots = unionRoots(getRoots(initArg), getRoots(yielded));
            setRoots(iterArg, loopCarriedRoots);
            setRoots(result, loopCarriedRoots);

            // Every possible root of an iter arg may be consumed on a later
            // iteration. Conservatively keep the family live for the whole loop and
            // do not apply branch-exclusivity from one iteration across the back-edge.
            markLoopCarriedRootsLive(loopCarriedRoots, loopStartIndex, loopEndIndex);
        }
    }

    void finalizeWhileLoopLiveness(scf::WhileOp whileOp, unsigned loopStartIndex, unsigned loopEndIndex)
    {
        extendOuterRootsAcrossLoop(whileOp, loopStartIndex, loopEndIndex);

        // scf.while may carry tile roots through both before/after regions:
        // init -> before args -> condition args -> after args -> yield -> before
        // args. Keep every participating root live across the whole region branch
        // cycle so a later linear operation in one region cannot reuse storage that
        // a future iteration still reads.
        RootList loopCarriedRoots;
        for (Value init : whileOp.getInits()) {
            loopCarriedRoots = unionRoots(loopCarriedRoots, getRoots(init));
        }
        for (Value result : whileOp.getResults()) {
            loopCarriedRoots = unionRoots(loopCarriedRoots, getRoots(result));
        }
        for (Region& region : whileOp->getRegions()) {
            for (Block& block : region) {
                for (BlockArgument arg : block.getArguments()) {
                    loopCarriedRoots = unionRoots(loopCarriedRoots, getRoots(arg));
                }
                if (auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(block.getTerminator())) {
                    for (Value operand : terminator->getOperands()) {
                        loopCarriedRoots = unionRoots(loopCarriedRoots, getRoots(operand));
                    }
                }
            }
        }

        markLoopCarriedRootsLive(loopCarriedRoots, loopStartIndex, loopEndIndex);
    }

    // Register a freshly-seen root-producing alloc (alloc_tile without a
    // planned address, or alloc_multi_tile) and mark its lifetime point.
    void registerRootAlloc(Operation* op, Value result, unsigned index)
    {
        addRoot(result, op);
        if (failed) {
            return;
        }
        auto found = rootIndexByValue.find(result);
        if (found != rootIndexByValue.end()) {
            roots[found->second].allocIndex = index;
            roots[found->second].freeIndex = index;
        }
    }

    // Root aliasing: propagate roots through value-forwarding ops.
    void recordRootAliases(Operation* op)
    {
        if (!isRootProjectionOp(op)) {
            if (auto branchOp = dyn_cast<RegionBranchOpInterface>(op)) {
                seedRegionBranchEntryAliases(branchOp);
            }
            return;
        }
        const bool hasSingleViewSrc =
            op->getNumResults() == 1 && static_cast<bool>(getTileViewSource(op->getResult(0)));
        if (hasSingleViewSrc) {
            Value result = op->getResult(0);
            Value source = getTileViewSource(result);
            setRoots(result, getRoots(source));
            propagateSplitTpopDerived(result, ValueRange{source});
        } else if (auto multiGet = dyn_cast<pto::MultiTileGetOp>(op)) {
            setRoots(multiGet.getResult(), getRoots(multiGet.getSource()));
            propagateSplitTpopDerived(multiGet.getResult(), ValueRange{multiGet.getSource()});
        } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
            setRoots(select.getResult(), unionRoots(getRoots(select.getTrueValue()), getRoots(select.getFalseValue())));
            propagateSplitTpopDerived(select.getResult(), ValueRange{select.getTrueValue(), select.getFalseValue()});
        }
    }

    // Projections extend the interval without making entry contents live.
    // Other operands are data uses; DPS inits retain their read/write effects.
    void recordAccesses(Operation* op, unsigned index, ValueRange dpsInits)
    {
        bool aliasOnly = isRootProjectionOp(op);
        for (Value operand : op->getOperands()) {
            if (llvm::is_contained(dpsInits, operand)) {
                continue;
            }
            if (aliasOnly) {
                markAliasUse(operand, index);
            } else {
                markDataUse(operand, index);
            }
        }
        // Record all possible reads before committing any first write. Two
        // different destinations may refer to the same root through views.
        for (Value init : dpsInits) {
            if (classifyDestinationAccess(op, init) != DestinationAccess::WriteOnly) {
                markDataUse(init, index);
            }
        }
        for (Value init : dpsInits) {
            markWrite(init, index);
        }
    }

    // Recurse into nested regions, keeping region-branch alias bookkeeping in
    // sync.
    void walkNestedRegions(Operation* op)
    {
        if (auto branchOp = dyn_cast<RegionBranchOpInterface>(op)) {
            for (Region& nested : op->getRegions()) {
                walkRegion(nested);
                if (failed) {
                    return;
                }
                finalizeRegionBranchAliasesFromRegion(branchOp, nested);
            }
        } else {
            for (Region& nested : op->getRegions()) {
                walkRegion(nested);
                if (failed) {
                    return;
                }
            }
        }
    }

    // Post-visit bookkeeping for structured control flow and fact recording.
    void finalizeOperationFacts(Operation* op, unsigned index, ValueRange dpsInits)
    {
        if (auto branchOp = dyn_cast<RegionBranchOpInterface>(op)) {
            finalizeRegionBranchAliases(branchOp);
        }

        if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
            const bool hasResults = ifOp.getNumResults() != 0;
            if (hasResults) {
                recordIfBranchExclusivity(ifOp);
            }
        } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
            unsigned loopEndIndex = linearOps.empty() ? index : linearOps.size() - 1;
            finalizeForLoopLiveness(forOp, index, loopEndIndex);
        } else if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
            unsigned loopEndIndex = linearOps.empty() ? index : linearOps.size() - 1;
            finalizeWhileLoopLiveness(whileOp, index, loopEndIndex);
        } else if (auto fusionRegion = dyn_cast<pto::FusionRegionOp>(op)) {
            auto yieldOp = cast<pto::YieldOp>(fusionRegion.getBody().front().getTerminator());
            for (auto [result, yielded] : llvm::zip(fusionRegion.getResults(), yieldOp.getOperands())) {
                setRoots(result, getRoots(yielded));
            }
        }

        recordSplitTpopDerivedValue(op);
        recordDpsTargetHazardFacts(op, dpsInits, index);
        recordDpsInplaceConflicts(op, dpsInits);
        recordSemanticNoAliasConflicts(op);
        recordOpAccess(op, dpsInits);
    }

    bool registerLocalAllocOp(Operation* op, unsigned index)
    {
        if (auto allocTile = dyn_cast<pto::AllocTileOp>(op)) {
            if (!allocTile.getAddr()) {
                if (isA5IgnoredTmpAlloc(allocTile)) {
                    return true;
                }
                registerRootAlloc(op, allocTile.getResult(), index);
            }
            return false;
        }
        if (auto allocMulti = dyn_cast<pto::AllocMultiTileOp>(op)) {
            if (!allocMulti.getAddr()) {
                registerRootAlloc(op, allocMulti.getResult(), index);
            }
        }
        return false;
    }

    void walkRegion(Region& region)
    {
        for (Block& block : region) {
            for (Operation& opRef : block) {
                Operation* op = &opRef;
                unsigned index = linearOps.size();
                linearOps.push_back(op);
                opToIndex[op] = index;

                if (registerLocalAllocOp(op, index)) {
                    continue;
                }

                recordRootAliases(op);

                ValueRange dpsInits = getDpsInits(op);
                recordAccesses(op, index, dpsInits);

                walkNestedRegions(op);
                if (failed) {
                    return;
                }

                finalizeOperationFacts(op, index, dpsInits);
            }
        }
    }
};

static bool lifetimesStrictlyOverlap(const RootInfo& lhs, const RootInfo& rhs)
{
    return !(lhs.freeIndex <= rhs.allocIndex || rhs.freeIndex <= lhs.allocIndex);
}

static bool gateLifetimeAndPhi(const RootInfo& lhs, const RootInfo& rhs, const ConflictFacts& facts)
{
    if (!lifetimesStrictlyOverlap(lhs, rhs)) {
        return true;
    }

    // Gate 5 is intentionally embedded in Gate 1: branch-local roots yielded from
    // opposite scf.if branches are mutually exclusive at runtime, so their
    // post-phi liveness extension does not by itself forbid reuse.
    return !lhs.hasScaleLifetime && !rhs.hasScaleLifetime && areBranchExclusive(lhs.root, rhs.root, facts);
}

static bool hasTargetHazard(const RootInfo& input, const RootInfo& writer, const ConflictFacts& facts)
{
    if (!facts.targetHazardEnabled) {
        return false;
    }

    const bool relevantPair =
        facts.loadDerivedRoots.contains(input.root) && facts.tpopConsumerRoots.contains(writer.root);
    if (!relevantPair) {
        return false;
    }

    auto found = facts.tpopConsumerWriteIndices.find(writer.root);
    if (found == facts.tpopConsumerWriteIndices.end()) {
        return false;
    }

    return llvm::is_contained(found->second, input.freeIndex);
}

static bool gateTargetHazard(const RootInfo& lhs, const RootInfo& rhs, const ConflictFacts& facts)
{
    return !hasTargetHazard(lhs, rhs, facts) && !hasTargetHazard(rhs, lhs, facts);
}

static bool gateSemanticNoAlias(const RootInfo& lhs, const RootInfo& rhs, const PlannerAnalysis& analysis)
{
    return !analysis.hasForbidAlias(lhs.root, rhs.root);
}

static bool canShare(const RootInfo& lhs, const RootInfo& rhs, const PlannerAnalysis& analysis)
{
    const ConflictFacts& facts = analysis.facts;
    const bool lifetimeAndHazardOk = gateLifetimeAndPhi(lhs, rhs, facts) && gateTargetHazard(lhs, rhs, facts);
    return lifetimeAndHazardOk && gateSemanticNoAlias(lhs, rhs, analysis);
}

static uint64_t loopWeightedPenalty(uint64_t penalty, const OpAccess& lhs, const OpAccess& rhs)
{
    constexpr uint64_t kLoopWeight = 4;
    return (lhs.inLoop || rhs.inLoop) ? penalty * kLoopWeight : penalty;
}

static void addAdjacentRootPairPenalties(
    ArrayRef<Value> lhsRoots, ArrayRef<Value> rhsRoots, uint64_t penalty, DenseSet<RootPairKey>& seenPairs,
    DenseMap<RootPairKey, uint64_t>& pairReusePenalty)
{
    for (Value lhsRoot : lhsRoots) {
        for (Value rhsRoot : rhsRoots) {
            if (lhsRoot == rhsRoot) {
                continue;
            }
            const RootPairKey key = makeOrderedRootPairKey(lhsRoot, rhsRoot);
            if (seenPairs.insert(key).second) {
                pairReusePenalty[key] += penalty;
            }
        }
    }
}

static void recordAdjacentOpPairPenalties(
    const OpAccess& lhs, const OpAccess& rhs, DenseMap<RootPairKey, uint64_t>& pairReusePenalty)
{
    constexpr uint64_t kPipeVOverlapPenalty = 10;
    constexpr uint64_t kMte3ToMte2Penalty = 20;

    if (lhs.pipe == PIPE::PIPE_V && rhs.pipe == PIPE::PIPE_V) {
        const uint64_t penalty = loopWeightedPenalty(kPipeVOverlapPenalty, lhs, rhs);
        DenseSet<RootPairKey> seenPairs;
        addAdjacentRootPairPenalties(lhs.writes, rhs.reads, penalty, seenPairs, pairReusePenalty);
        addAdjacentRootPairPenalties(lhs.writes, rhs.writes, penalty, seenPairs, pairReusePenalty);
        addAdjacentRootPairPenalties(lhs.reads, rhs.writes, penalty, seenPairs, pairReusePenalty);
    }

    if (lhs.pipe == PIPE::PIPE_MTE3 && rhs.pipe == PIPE::PIPE_MTE2) {
        const uint64_t penalty = loopWeightedPenalty(kMte3ToMte2Penalty, lhs, rhs);
        DenseSet<RootPairKey> seenPairs;
        addAdjacentRootPairPenalties(lhs.reads, rhs.writes, penalty, seenPairs, pairReusePenalty);
    }
}

static void buildPairReusePenaltyTable(ConflictFacts& facts)
{
    facts.pairReusePenalty.clear();
    const size_t accessCount = facts.opAccesses.size();
    for (size_t i = 1; i < accessCount; ++i) {
        recordAdjacentOpPairPenalties(facts.opAccesses[i - 1], facts.opAccesses[i], facts.pairReusePenalty);
    }
}

static uint64_t getRootPairReuseCost(Value lhsRoot, Value rhsRoot, const ConflictFacts& facts)
{
    if (lhsRoot == rhsRoot) {
        return 0;
    }
    const auto found = facts.pairReusePenalty.find(makeOrderedRootPairKey(lhsRoot, rhsRoot));
    return found == facts.pairReusePenalty.end() ? 0 : found->second;
}

static bool isHotRoot(const RootInfo& info)
{
    const bool hasPipeOrRepeatedAccess =
        info.accessCount >= mlir::pto::kValue2 || info.pipeVAccessCount > 0 || info.mteAccessCount > 0;
    if (info.loopAccessCount > 0 && hasPipeOrRepeatedAccess) {
        return true;
    }

    // Some PTODSL kernels express repeated work through task/block parallelism
    // rather than an explicit scf.for in PTO IR. Repeated local accesses on
    // PIPE_V/MTE are still hot enough that over-clustering can hurt scheduling.
    const bool hasPipeAccess = info.pipeVAccessCount > 0 || info.mteAccessCount > 0;
    return info.accessCount >= mlir::pto::kValue2 && hasPipeAccess;
}

static uint64_t getRootHotness(const RootInfo& info)
{
    uint64_t hotness = info.accessCount;
    hotness += static_cast<uint64_t>(info.loopAccessCount) * mlir::pto::kValue2;
    hotness += static_cast<uint64_t>(info.writeAccessCount);
    hotness += static_cast<uint64_t>(info.pipeVAccessCount) * mlir::pto::kValue2;
    hotness += static_cast<uint64_t>(info.mteAccessCount) * mlir::pto::kValue2;
    return hotness;
}

static uint64_t getPairHotReuseCost(const RootInfo& info, const RootInfo& other)
{
    const bool bothHot = isHotRoot(info) && isHotRoot(other);
    if (!bothHot) {
        return 0;
    }
    constexpr uint64_t kHotClusterPenalty = 6;
    constexpr uint64_t kLoopHotClusterPenalty = 12;
    uint64_t cost = kHotClusterPenalty + std::min(getRootHotness(info), getRootHotness(other));
    if (info.loopAccessCount > 0 && other.loopAccessCount > 0) {
        cost += kLoopHotClusterPenalty;
    }
    return cost;
}

static SmallVector<uint64_t> buildSlotOffsets(uint64_t base, uint64_t slotBytes, uint64_t slotCount)
{
    SmallVector<uint64_t> offsets;
    offsets.reserve(slotCount);
    for (uint64_t slot = 0; slot < slotCount; ++slot) {
        offsets.push_back(base + slot * slotBytes);
    }
    return offsets;
}

static LogicalResult validateManualReserveBufferBase(pto::ReserveBufferOp reserveOp, const MemSpec& spec)
{
    auto baseAttr = reserveOp.getBaseAttr();
    if (!baseAttr) {
        return reserveOp.emitError("expects 'base' when 'auto' is false");
    }

    int64_t signedBase = baseAttr.getInt();
    if (signedBase < 0) {
        return reserveOp.emitError("expects 'base' to be non-negative when present");
    }

    uint64_t base = static_cast<uint64_t>(signedBase);
    const bool misaligned = spec.alignmentBytes != 0 && (base % spec.alignmentBytes != 0);
    if (misaligned) {
        auto diag = reserveOp.emitError("expects 'base' to be aligned to ");
        diag << spec.alignmentBytes << " bytes for " << stringifyEnum(reserveOp.getLocation().getAddressSpace());
        return diag;
    }

    uint64_t size = static_cast<uint64_t>(reserveOp.getSize());
    if (base > spec.capacityBytes || size > spec.capacityBytes - base) {
        auto diag = reserveOp.emitError("reserved range exceeds ");
        diag << stringifyEnum(reserveOp.getLocation().getAddressSpace()) << " capacity: base " << base;
        diag << " + size " << size << " > " << spec.capacityBytes << " bytes";
        return diag;
    }

    return success();
}

static LogicalResult validateReserveBufferForPlanMemory(pto::ReserveBufferOp reserveOp, PTOArch arch)
{
    MemSpec spec = getMemSpec(arch, reserveOp.getLocation().getAddressSpace());

    if (reserveOp.getAutoAlloc()) {
        if (reserveOp.getBaseAttr()) {
            return reserveOp.emitError(
                "unexpected pre-populated 'base' on auto reserve_buffer before "
                "pto-plan-memory; omit 'base' and let pto-plan-memory assign it");
        }
        return success();
    }

    if (mlir::failed(validateManualReserveBufferBase(reserveOp, spec))) {
        return failure();
    }

    return reserveOp.emitError(
        "pto.reserve_buffer with explicit 'base' (auto = false) is not "
        "supported in PlanMemory; use --pto-level=level3 or set auto = true");
}

class AllocTileOpAddPlannedAddressPattern : public OpRewritePattern<pto::AllocTileOp> {
public:
    explicit AllocTileOpAddPlannedAddressPattern(
        MLIRContext* context, DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets)
        : OpRewritePattern<pto::AllocTileOp>(context), buffer2Offsets(std::move(buffer2Offsets)) {}

    LogicalResult matchAndRewrite(pto::AllocTileOp op, PatternRewriter& rewriter) const override
    {
        if (op.getAddr()) {
            return failure();
        }

        Type tileType = op.getResult().getType();
        if (!isa<TileBufType, ConvTileBufType>(tileType)) {
            return failure();
        }

        auto it = buffer2Offsets.find(op.getResult());
        const bool missingOffset = it == buffer2Offsets.end() || it->second.empty();
        if (missingOffset) {
            return failure();
        }

        const bool nonSingleton = it->second.size() != 1;
        if (nonSingleton) {
            return rewriter.notifyMatchFailure(op, "single alloc_tile root expects exactly one planned address");
        }

        Value addr = rewriter.create<arith::ConstantIntOp>(op.getLoc(), it->second.front(), mlir::pto::kValue64);
        auto planned = rewriter.create<pto::AllocTileOp>(
            op.getLoc(), tileType, addr, op.getValidRow() ? op.getValidRow() : Value(),
            op.getValidCol() ? op.getValidCol() : Value(), pto::ConvTileConfigAttr());
        for (NamedAttribute attr : op->getAttrs()) {
            const bool isSegmentSizeAttr = attr.getName().getValue() == "operandSegmentSizes";
            if (isSegmentSizeAttr) {
                continue;
            }
            planned->setAttr(attr.getName(), attr.getValue());
        }

        rewriter.replaceOp(op, planned.getResult());
        return success();
    }

private:
    DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets;
};

class AllocMultiTileOpAddPlannedAddressesPattern : public OpRewritePattern<pto::AllocMultiTileOp> {
public:
    explicit AllocMultiTileOpAddPlannedAddressesPattern(
        MLIRContext* context, DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets)
        : OpRewritePattern<pto::AllocMultiTileOp>(context), buffer2Offsets(std::move(buffer2Offsets)) {}

    LogicalResult matchAndRewrite(pto::AllocMultiTileOp op, PatternRewriter& rewriter) const override
    {
        const bool alreadyPlanned =
            static_cast<bool>(op.getAddr()) || op->hasAttr(pto::kPtoMultiBufferAddrsAttrName);
        if (alreadyPlanned) {
            return failure();
        }

        auto it = buffer2Offsets.find(op.getResult());
        const bool missingOffset = it == buffer2Offsets.end() || it->second.empty();
        if (missingOffset) {
            return failure();
        }
        const bool mismatchedCount = it->second.size() != op.getResult().getType().getCount();
        if (mismatchedCount) {
            return rewriter.notifyMatchFailure(op, "planned address count does not match multi_tile_buf count");
        }

        SmallVector<int64_t> addrs;
        addrs.reserve(it->second.size());
        for (uint64_t offset : it->second) {
            addrs.push_back(static_cast<int64_t>(offset));
        }
        rewriter.modifyOpInPlace(op, [&op, &rewriter, &addrs] {
            op->setAttr(pto::kPtoMultiBufferAddrsAttrName, rewriter.getDenseI64ArrayAttr(addrs));
        });
        return success();
    }

private:
    DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets;
};

static LogicalResult materializePlannedOffsets(func::FuncOp func, DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets)
{
    RewritePatternSet patterns(func.getContext());
    patterns.add<AllocTileOpAddPlannedAddressPattern>(patterns.getContext(), buffer2Offsets);
    patterns.add<AllocMultiTileOpAddPlannedAddressesPattern>(patterns.getContext(), buffer2Offsets);
    if (mlir::failed(applyPatternsAndFoldGreedily(func, std::move(patterns)))) {
        return failure();
    }
    return success();
}
} // namespace

// Interval planning owns the complete space budget, including reservations.
// Pinned roots live for the entire function and never share storage.
static LogicalResult collectPinnedRoots(func::FuncOp func, SmallVectorImpl<RootInfo>& pinned)
{
    bool invalid = false;
    func.walk([func, &pinned, &invalid](pto::ReserveBufferOp op) {
        if (failed(validateReserveBufferForPlanMemory(op, getTargetArch(func)))) {
            invalid = true;
            return;
        }
        MemSpec spec = getMemSpec(getTargetArch(func), op.getLocation().getAddressSpace());
        uint64_t size = static_cast<uint64_t>(op.getSize());
        uint64_t remainder = (spec.alignmentBytes == 0) ? 0 : (size % spec.alignmentBytes);
        uint64_t padding = (remainder == 0) ? 0 : (spec.alignmentBytes - remainder);
        const bool overflowsAlignedSize = size > (std::numeric_limits<uint64_t>::max() - padding);
        if (overflowsAlignedSize) {
            op.emitError("reserved buffer size overflows after alignment");
            invalid = true;
            return;
        }
        RootInfo info;
        info.root = op.getResult();
        info.defOp = op;
        info.space = op.getLocation().getAddressSpace();
        info.totalBytes = size + padding;
        info.slotBytes = info.totalBytes;
        info.alignmentBytes = spec.alignmentBytes;
        info.freeIndex = std::numeric_limits<unsigned>::max();
        pinned.push_back(info);
    });
    return failure(invalid);
}

// This linear-lifetime estimate is diagnostic only. Branch-exclusive values
// may overlap in the linear walk, so it is not a proven runtime lower bound.
static uint64_t estimatePeakLiveBytes(ArrayRef<RootInfo*> roots)
{
    enum class EventKind : uint8_t {
        IntervalEnd = 0,
        IntervalStart = 1,
        PointStart = 2,
        PointEnd = 3,
    };
    SmallVector<std::tuple<unsigned, EventKind, uint64_t>> events;
    for (const RootInfo* info : roots) {
        if (info->allocIndex < info->freeIndex) {
            events.emplace_back(info->allocIndex, EventKind::IntervalStart, info->totalBytes);
            events.emplace_back(info->freeIndex, EventKind::IntervalEnd, info->totalBytes);
        } else {
            events.emplace_back(info->allocIndex, EventKind::PointStart, info->totalBytes);
            events.emplace_back(info->allocIndex, EventKind::PointEnd, info->totalBytes);
        }
    }
    llvm::sort(events);
    uint64_t current = 0;
    uint64_t peak = 0;
    for (const auto& event : events) {
        EventKind kind = std::get<1>(event);
        uint64_t size = std::get<mlir::pto::kValue2>(event);
        if (kind == EventKind::IntervalStart || kind == EventKind::PointStart) {
            current += std::min(size, std::numeric_limits<uint64_t>::max() - current);
            peak = std::max(peak, current);
        } else {
            current -= std::min(current, size);
        }
    }
    return peak;
}

static LogicalResult reportIntervalOverflow(
    func::FuncOp func, StringRef poolName, ArrayRef<RootInfo*> roots, const AllocFailure& allocationFailure,
    uint64_t capacity)
{
    Operation* failedOp = func;
    if (allocationFailure.failedId < roots.size()) {
        failedOp = roots[allocationFailure.failedId]->defOp;
    }
    uint64_t peakLiveBytes = estimatePeakLiveBytes(roots);
    auto diagnostic = failedOp->emitError();
    diagnostic << poolName << " overflow: cannot place a " << allocationFailure.requestedBytes << "-byte buffer";
    diagnostic << "\n  capacity: " << capacity << " bytes";
    diagnostic << "\n  already planned: " << allocationFailure.plannedBytes << " bytes";
    diagnostic << "\n  largest free hole: " << allocationFailure.largestFreeGapBytes << " bytes";
    diagnostic << "\n  peak live (linear lifetime estimate): " << peakLiveBytes << " bytes";
    if (peakLiveBytes <= capacity && allocationFailure.requestedBytes <= capacity) {
        diagnostic << "\n  note: allocation may be limited by fragmentation or additional alias constraints; ";
        diagnostic << "please attach the IR to an issue";
    }
    return failure();
}

struct CoPlacementRelations {
    DenseSet<std::pair<unsigned, unsigned>> coPlacedPairs;
    DenseSet<std::pair<unsigned, unsigned>> shiftedOverlapForbiddenPairs;
};

struct OperandRootRef {
    unsigned operandPos;
    unsigned rootIndex;
    Value operand;
    Value root;
    uint64_t slotBytes;
};

static void recordOpCoPlacementPairs(
    ArrayRef<OperandRootRef> touched, const ConflictFacts& facts, CoPlacementRelations& relations)
{
    for (unsigned lhs = 0; lhs < touched.size(); ++lhs) {
        for (unsigned rhs = lhs + 1; rhs < touched.size(); ++rhs) {
            const bool sameOperandOrRoot =
                touched[lhs].operandPos == touched[rhs].operandPos || touched[lhs].rootIndex == touched[rhs].rootIndex;
            const bool skipPair = sameOperandOrRoot || areBranchExclusive(touched[lhs].root, touched[rhs].root, facts);
            if (skipPair) {
                continue;
            }
            const std::pair<unsigned, unsigned> key{
                std::min(touched[lhs].rootIndex, touched[rhs].rootIndex),
                std::max(touched[lhs].rootIndex, touched[rhs].rootIndex)};
            const bool safeToCoPlace = operandsCanSafelyCoPlace(
                touched[lhs].operand, touched[lhs].root, touched[lhs].slotBytes,
                touched[rhs].operand, touched[rhs].root, touched[rhs].slotBytes);
            if (safeToCoPlace) {
                relations.coPlacedPairs.insert(key);
            } else {
                relations.shiftedOverlapForbiddenPairs.insert(key);
            }
        }
    }
}

static CoPlacementRelations collectCoPlacementRelations(
    func::FuncOp func, ArrayRef<RootInfo*> roots, const PlannerAnalysis& analysis)
{
    CoPlacementRelations relations;
    DenseMap<Value, unsigned> indexByRoot;
    for (auto [index, info] : llvm::enumerate(roots)) {
        indexByRoot[info->root] = static_cast<unsigned>(index);
    }
    SmallVector<OperandRootRef> touched;
    // Collected straight from the operand lists rather than from the recorded
    // accesses: those only exist for ops that declare memory effects, and an
    // op that forgets to declare them would silently lose the guarantee. Skip
    // pure control-flow / terminator / address-projection ops, which only
    // forward SSA values rather than reading or writing buffer contents.
    //
    // Two distinct roots touched by distinct operands of the same instruction
    // may only share storage in place when both operands are proven to start at
    // the exact same static byte offset from their roots (for example, both
    // directly at offset 0). Candidate roots of the SAME operand (e.g. an
    // scf.if result selecting between mutually exclusive branch allocations)
    // are never active simultaneously and must not conflict with each other;
    // likewise, branch-exclusive pairs cannot coexist at runtime.
    func.walk([&touched, &indexByRoot, &analysis, &relations, roots](Operation* op) {
        const bool skipCoPlace =
            op->hasTrait<OpTrait::IsTerminator>() || isa<RegionBranchOpInterface>(op) || isRootProjectionOp(op);
        if (skipCoPlace) {
            return;
        }
        touched.clear();
        for (auto [operandPos, operand] : llvm::enumerate(op->getOperands())) {
            for (Value root : analysis.getRoots(operand)) {
                auto found = indexByRoot.find(root);
                if (found != indexByRoot.end()) {
                    const uint64_t slotBytes = roots[found->second]->slotBytes;
                    touched.push_back({static_cast<unsigned>(operandPos), found->second, operand, root, slotBytes});
                }
            }
        }
        recordOpCoPlacementPairs(touched, analysis.facts, relations);
    });
    return relations;
}

static LogicalResult planIntervalAddressSpace(
    func::FuncOp func, ArrayRef<RootInfo*> roots, const PlannerAnalysis& analysis,
    DenseMap<Value, SmallVector<uint64_t>>& buffer2Offsets, const MemSpec& spec, StringRef poolName,
    ArrayRef<ReservedRange> reserved = {})
{
    SmallVector<AllocRequest> requests;
    for (auto [index, info] : llvm::enumerate(roots)) {
        const bool isPinned = isa<pto::ReserveBufferOp>(info->defOp);
        requests.push_back(
            {static_cast<unsigned>(index), info->totalBytes, info->alignmentBytes, info->allocIndex, isPinned});
    }
    CoPlacementRelations relations = collectCoPlacementRelations(func, roots, analysis);
    auto conflict = [&relations, roots, &analysis](unsigned lhs, unsigned rhs) {
        if (relations.shiftedOverlapForbiddenPairs.contains({std::min(lhs, rhs), std::max(lhs, rhs)})) {
            return true;
        }
        return !canShare(*roots[lhs], *roots[rhs], analysis);
    };
    auto coPlace = [&relations](unsigned lhs, unsigned rhs) {
        return relations.coPlacedPairs.contains({std::min(lhs, rhs), std::max(lhs, rhs)});
    };
    // Pair reuse costs depend only on the two roots, not candidate offsets;
    // compute each unordered pair once.
    DenseMap<std::pair<unsigned, unsigned>, uint64_t> pairCosts;
    auto cost = [&pairCosts, roots, &analysis](unsigned lhs, unsigned rhs) {
        std::pair<unsigned, unsigned> key{std::min(lhs, rhs), std::max(lhs, rhs)};
        auto cached = pairCosts.find(key);
        if (cached == pairCosts.end()) {
            const uint64_t pairCost = getRootPairReuseCost(roots[lhs]->root, roots[rhs]->root, analysis.facts);
            const uint64_t fixedCost = pairCost + getPairHotReuseCost(*roots[lhs], *roots[rhs]);
            cached = pairCosts.try_emplace(key, fixedCost).first;
        }
        return cached->second;
    };
    AllocFailure allocationFailure;
    auto result = allocateIntervals(requests, spec.capacityBytes, conflict, cost, coPlace, allocationFailure, reserved);
    if (!result.has_value()) {
        return reportIntervalOverflow(func, poolName, roots, allocationFailure, spec.capacityBytes);
    }
    if (!verifyAllocationInvariants(requests, *result, spec.capacityBytes, conflict, coPlace, reserved)) {
        return func.emitError("internal error: interval memory allocation invariant violated");
    }
    for (auto [index, info] : llvm::enumerate(roots)) {
        uint64_t offset = result->offsets[index];
        if (auto reserve = dyn_cast<pto::ReserveBufferOp>(info->defOp)) {
            reserve->setAttr(
                "base", IntegerAttr::get(IntegerType::get(func.getContext(), mlir::pto::kValue32), offset));
        } else {
            info->offsets = buildSlotOffsets(offset, info->slotBytes, info->slotCount);
            buffer2Offsets[info->root] = info->offsets;
        }
    }
    return success();
}

static RootInfo& getPlannedRoot(PlannerAnalysis& analysis, Value value)
{
    return analysis.roots[analysis.rootIndexByValue.find(value)->second];
}

static LogicalResult applyScaleWriteRequirements(
    PlannerAnalysis& analysis, ArrayRef<ScaleWriteRequirement> requirements)
{
    for (const ScaleWriteRequirement& write : requirements) {
        RootInfo& info = getPlannedRoot(analysis, write.root);
        if (!write.bank) {
            if (info.mxBank) {
                return info.defOp->emitError("scale allocation cannot mix MX and Fixpipe storage");
            }
            info.hasFixpipeWrite = true;
            continue;
        }
        if (info.hasFixpipeWrite) {
            return info.defOp->emitError("scale allocation cannot mix MX and Fixpipe storage");
        }
        const bool differentBank = info.mxBank && info.mxBank != write.bank;
        if (differentBank) {
            return info.defOp->emitError("scale allocation is written in different physical banks");
        }
        const uint64_t existing = info.mxBank ? info.slotBytes : info.rawSlotBytes;
        const uint64_t footprint = std::max(existing, write.end);
        if (footprint > kA5MxScaleBankBytes) {
            return info.defOp->emitError("MX scale write exceeds its 4096-byte bank");
        }
        info.mxBank = write.bank;
        info.alignmentBytes = kA5MxScaleAlignBytes;
        info.slotBytes = alignUp(footprint, info.alignmentBytes);
        const uint64_t maxSlots = info.slotBytes ? kA5MxScaleBankBytes / info.slotBytes : 0;
        if (info.slotCount > maxSlots) {
            return info.defOp->emitError("MX scale ring exceeds its 4096-byte bank");
        }
        info.totalBytes = info.slotBytes * info.slotCount;
    }
    return success();
}

static LogicalResult reserveMxPayloadSlot(RootInfo& payload, uint64_t scaleEnd)
{
    const uint64_t requiredPayload = scaleEnd << kMxScaleAddressShift;
    payload.slotBytes = std::max(payload.slotBytes, alignUp(requiredPayload, payload.alignmentBytes));
    const auto largest = std::numeric_limits<uint64_t>::max();
    if (payload.slotBytes > largest / payload.slotCount) {
        return payload.defOp->emitError("multi-buffer extent is too large for memory planning");
    }
    payload.totalBytes = payload.slotBytes * payload.slotCount;
    return success();
}

static LogicalResult foldScaleExtent(PlannerAnalysis& analysis, const MxScaleAllocationLink& link)
{
    RootInfo& payload = getPlannedRoot(analysis, link.payload);
    RootInfo& scale = getPlannedRoot(analysis, link.scale);
    if (scale.slotCount != payload.slotCount) {
        return scale.defOp->emitError(
            "MX scale and payload rings must select the same slot "
            "and have the same slot count");
    }
    if (scale.hasFixpipeWrite) {
        return scale.defOp->emitError("scale allocation cannot mix MX and Fixpipe storage");
    }
    if (scale.mxBank && scale.mxBank != link.bank) {
        return scale.defOp->emitError("MX scale bank does not match the operand position");
    }
    const uint64_t rootBytes = scale.mxBank ? scale.slotBytes : scale.rawSlotBytes;
    const uint64_t footprint = std::max(link.scaleEnd, rootBytes);
    if (footprint > kA5MxScaleBankBytes) {
        return scale.defOp->emitError("MX scale footprint exceeds its 4096-byte bank");
    }
    const uint64_t scaleBytes = alignUp(footprint, kA5MxScaleAlignBytes);
    if (link.scaleDelta > kA5MxScaleBankBytes - scaleBytes) {
        return scale.defOp->emitError("MX scale subview footprint exceeds its 4096-byte bank");
    }
    if (failed(reserveMxPayloadSlot(payload, link.scaleDelta + scaleBytes))) {
        return failure();
    }
    payload.allocIndex = std::min(payload.allocIndex, scale.allocIndex);
    payload.freeIndex = std::max(payload.freeIndex, scale.freeIndex);
    payload.hasScaleLifetime = true;

    scale.mxBank = link.bank;
    scale.alignmentBytes = kA5MxScaleAlignBytes;
    scale.slotBytes = scaleBytes;
    scale.totalBytes = scale.slotBytes * scale.slotCount;
    return success();
}

static void projectScaleAccesses(PlannerAnalysis& analysis, const DenseMap<Value, RootList>& shadows)
{
    auto project = [&shadows](const RootList& roots) {
        RootList result = roots;
        for (Value root : roots) {
            auto found = shadows.find(root);
            if (found != shadows.end()) {
                result = unionRoots(result, found->second);
            }
        }
        return result;
    };
    SmallVector<std::pair<RootList, RootList>> exclusions;
    for (const auto& [root, neighbors] : analysis.facts.forbidAlias) {
        const bool hasShadowNeighbor = llvm::any_of(neighbors, [&shadows](Value neighbor) {
            return shadows.contains(neighbor);
        });
        const bool hasShadowConstraint = shadows.contains(root) || hasShadowNeighbor;
        if (hasShadowConstraint) {
            exclusions.emplace_back(project(RootList{root}), project(neighbors));
        }
    }
    for (const auto& [roots, neighbors] : exclusions) {
        analysis.addForbidAliasBetweenRoots(roots, neighbors);
    }
    for (OpAccess& access : analysis.facts.opAccesses) {
        access.reads = project(access.reads);
        access.writes = project(access.writes);
    }
}

static LogicalResult foldScaleConstraints(PlannerAnalysis& analysis, ArrayRef<MxScaleAllocationLink> links)
{
    DenseMap<Value, RootList> shadows;
    for (const MxScaleAllocationLink& link : links) {
        if (failed(foldScaleExtent(analysis, link))) {
            return failure();
        }
        appendUniqueRoot(shadows[link.scale], link.payload);
    }
    if (!shadows.empty()) {
        projectScaleAccesses(analysis, shadows);
    }
    return success();
}

static LogicalResult verifyExternalMxScaleBanks(const PlannerAnalysis& analysis, const MxScalePlan& plan)
{
    for (const RootInfo& info : analysis.roots) {
        const bool conflicts = info.mxBank && plan.externalReadBanks.contains(*info.mxBank);
        if (conflicts) {
            return info.defOp->emitError(
                "cannot plan local MX scale storage in a bank used by an external "
                "MX payload and scale pair; use level3 with explicit addresses");
        }
    }
    if (Operation* read = plan.unboundedExternalRead) {
        return read->emitError("cannot bound an external MX scale read; use level3 with explicit addresses");
    }
    return success();
}

static LogicalResult reserveIndirectShadowPayloads(PlannerAnalysis& analysis, const MxScalePlan& plan)
{
    for (const auto& entry : plan.indirectReads) {
        if (failed(reserveMxPayloadSlot(getPlannedRoot(analysis, entry.first), entry.second))) {
            return failure();
        }
    }
    for (const MxScaleAllocationLink& link : plan.links) {
        if (plan.indirectReads.contains(link.payload)) {
            Operation* payloadDef = getPlannedRoot(analysis, link.payload).defOp;
            return payloadDef->emitError(
                "cannot plan an MX payload with both local and external scales; use level3 with explicit addresses");
        }
        const auto payloadSpace = getPlannedRoot(analysis, link.payload).space;
        for (const auto& entry : plan.indirectReads) {
            if (getPlannedRoot(analysis, entry.first).space == payloadSpace) {
                analysis.addForbidAlias(link.payload, entry.first);
            }
        }
    }
    return success();
}

static FailureOr<MxScalePlan> prepareMxScalePlan(PlannerAnalysis& analysis, PTOArch arch)
{
    if (arch != PTOArch::A5) {
        return MxScalePlan{};
    }
    auto getRoots = [&analysis](Value value) { return analysis.getRoots(value); };
    const auto requirements = collectScaleWriteRequirements(analysis.func, getRoots);
    if (failed(requirements)) {
        return failure();
    }
    if (failed(applyScaleWriteRequirements(analysis, *requirements))) {
        return failure();
    }
    auto plan = collectMxScalePlan(analysis.func, getRoots);
    if (failed(plan)) {
        return failure();
    }
    if (failed(foldScaleConstraints(analysis, plan->links))) {
        return failure();
    }
    const bool hasLocalScale =
        llvm::any_of(analysis.roots, [](const RootInfo& info) { return info.mxBank.has_value(); });
    if (failed(verifyNoImplicitMxScaleAccessForPlanning(analysis.func, hasLocalScale, getRoots))) {
        return failure();
    }
    if (failed(verifyExternalMxScaleBanks(analysis, *plan))) {
        return failure();
    }
    if (failed(reserveIndirectShadowPayloads(analysis, *plan))) {
        return failure();
    }
    return plan;
}

static void deriveScaleAddresses(
    PlannerAnalysis& analysis, ArrayRef<MxScaleAllocationLink> links,
    DenseMap<Value, SmallVector<uint64_t>>& buffer2Offsets)
{
    for (const MxScaleAllocationLink& link : links) {
        RootInfo& scale = getPlannedRoot(analysis, link.scale);
        for (uint64_t offset : getPlannedRoot(analysis, link.payload).offsets) {
            scale.offsets.push_back((offset >> kMxScaleAddressShift) + link.scaleDelta);
        }
        buffer2Offsets[scale.root] = scale.offsets;
    }
}

static void appendIndirectScaleReservations(
    PlannerAnalysis& analysis, const DenseMap<Value, uint64_t>& indirectReads, AddressSpace payloadSpace,
    SmallVectorImpl<ReservedRange>& ranges)
{
    for (const auto& entry : indirectReads) {
        const RootInfo& payload = getPlannedRoot(analysis, entry.first);
        if (payload.space != payloadSpace) {
            continue;
        }
        for (uint64_t offset : payload.offsets) {
            ranges.emplace_back(offset >> kMxScaleAddressShift, (offset + payload.slotBytes) >> kMxScaleAddressShift);
        }
    }
}

static LogicalResult planMxScaleBanks(
    PlannerAnalysis& analysis, const MxScalePlan& plan, DenseMap<Value, SmallVector<uint64_t>>& buffer2Offsets)
{
    const std::tuple<MxScaleBank, AddressSpace, StringRef> kScaleBanks[] = {
        {MxScaleBank::Left, AddressSpace::LEFT, "L0A_MX"},
        {MxScaleBank::Right, AddressSpace::RIGHT, "L0B_MX"},
    };
    for (const auto& [bank, payloadSpace, name] : kScaleBanks) {
        SmallVector<ReservedRange> shadows;
        SmallVector<RootInfo*> unpaired;
        appendIndirectScaleReservations(analysis, plan.indirectReads, payloadSpace, shadows);
        for (RootInfo& info : analysis.roots) {
            if (info.mxBank != bank) {
                continue;
            }
            if (!info.offsets.empty()) {
                for (uint64_t offset : info.offsets) {
                    shadows.emplace_back(offset, offset + info.slotBytes);
                }
                continue;
            }
            unpaired.push_back(&info);
        }
        constexpr MemSpec spec{kA5MxScaleBankBytes, kA5MxScaleAlignBytes};
        if (failed(planIntervalAddressSpace(analysis.func, unpaired, analysis, buffer2Offsets, spec, name, shadows))) {
            return failure();
        }
    }
    return success();
}

// Reject any live alloc_tile that still has no planned address.
static LogicalResult verifyNoUnplannedAllocTile(func::FuncOp func)
{
    bool hasUnplannedAllocTile = false;
    func.walk([&hasUnplannedAllocTile](pto::AllocTileOp op) {
        if (op.getAddr()) {
            return;
        }
        if (op->use_empty()) {
            return;
        }
        bool isIgnoredTmp = isA5IgnoredTmpAlloc(op);
        if (isIgnoredTmp) {
            return;
        }
        op.emitError("PTOPlanMemory failed to assign an address to pto.alloc_tile");
        hasUnplannedAllocTile = true;
    });
    if (hasUnplannedAllocTile) {
        return failure();
    }
    return success();
}

static LogicalResult planStandardAddressSpaces(
    func::FuncOp func, PTOArch arch, PlannerAnalysis& analysis, DenseMap<Value, SmallVector<uint64_t>>& buffer2Offsets)
{
    llvm::MapVector<AddressSpace, SmallVector<RootInfo*>> rootsBySpace;
    for (RootInfo& info : analysis.roots) {
        if (!info.mxBank.has_value()) {
            rootsBySpace[info.space].push_back(&info);
        }
    }

    SmallVector<RootInfo> pinned;
    if (failed(collectPinnedRoots(func, pinned))) {
        return failure();
    }
    for (RootInfo& info : pinned) {
        rootsBySpace[info.space].push_back(&info);
    }

    for (auto& entry : rootsBySpace) {
        const auto spec = getMemSpec(arch, entry.first);
        const auto name = entry.first == AddressSpace::SCALING ? StringRef("FBUF") : stringifyEnum(entry.first);
        const auto planned = planIntervalAddressSpace(func, entry.second, analysis, buffer2Offsets, spec, name);
        if (failed(planned)) {
            return failure();
        }
    }
    return success();
}

static LogicalResult runModernPlanMemory(func::FuncOp func, llvm::StringRef memMode)
{
    if (!memMode.equals_insensitive("local")) {
        func.emitError("unsupported mem-mode '") << memMode << "'; only 'local' is currently implemented";
        return failure();
    }

    PlannerAnalysis analysis(func);
    analysis.walkRegion(func.getBody());
    if (analysis.failed) {
        return failure();
    }
    analysis.finalizeDeferredLoopExemptions();

    DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets;
    const auto arch = getTargetArch(func);
    auto scalePlan = prepareMxScalePlan(analysis, arch);
    if (failed(scalePlan)) {
        return failure();
    }
    buildPairReusePenaltyTable(analysis.facts);

    if (failed(planStandardAddressSpaces(func, arch, analysis, buffer2Offsets))) {
        return failure();
    }

    deriveScaleAddresses(analysis, scalePlan->links, buffer2Offsets);
    if (arch == PTOArch::A5 && failed(planMxScaleBanks(analysis, *scalePlan, buffer2Offsets))) {
        return failure();
    }

    if (analysis.failed || mlir::failed(materializePlannedOffsets(func, buffer2Offsets))) {
        return failure();
    }
    if (failed(verifySemanticNoAliasRanges(func))) {
        return failure();
    }

    return verifyNoUnplannedAllocTile(func);
}

namespace mlir::pto {
#define GEN_PASS_DEF_PLANMEMORY
#include "PTO/Transforms/Passes.h.inc"
} // namespace mlir::pto

namespace {
struct PlanMemoryModernPass : public mlir::pto::impl::PlanMemoryBase<PlanMemoryModernPass> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanMemoryModernPass)

    using Base::Base;

    StringRef getArgument() const final { return "pto-plan-memory"; }
    StringRef getDescription() const final { return "Plan local memory using the modern PTO planner"; }
    StringRef getName() const final { return "PlanMemoryModern"; }

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<mlir::pto::PTODialect>();
        registry.insert<mlir::arith::ArithDialect>();
        registry.insert<mlir::func::FuncDialect>();
        registry.insert<mlir::scf::SCFDialect>();
    }

    void runOnOperation() override
    {
        ModuleOp moduleOp = getOperation();
        SmallVector<func::FuncOp> funcs;
        moduleOp.walk([&funcs](func::FuncOp funcOp) {
            // `pto.tileop.helper` identifies compute-only helpers, not whether a
            // child module needs memory planning.  Skip those helpers themselves,
            // while planning every ordinary function in nested backend modules.
            if (!funcOp->hasAttr("pto.tileop.helper")) {
                funcs.push_back(funcOp);
            }
        });

        if (!enabled) {
            // Automatic planning was explicitly disabled: assign no address, but
            // still verify that every live alloc_tile already carries an addr, so we
            // never emit code in which all buffers alias address 0.
            for (func::FuncOp funcOp : funcs) {
                if (failed(verifyNoUnplannedAllocTile(funcOp))) {
                    signalPassFailure();
                    return;
                }
            }
            return;
        }

        for (func::FuncOp funcOp : funcs) {
            if (failed(runModernPlanMemory(funcOp, memMode))) {
                signalPassFailure();
                return;
            }
        }
    }
};
} // namespace

std::unique_ptr<Pass> mlir::pto::createPlanMemoryModernPass(const PlanMemoryOptions& options)
{
    return std::make_unique<PlanMemoryModernPass>(options);
}
