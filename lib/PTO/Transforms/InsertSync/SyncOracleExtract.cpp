// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- SyncOracleExtract.cpp - Shared sync-op extractor (oracle) ----------===//
//
// Implements the two extraction views (see SyncOracleExtract.h) that the gates
// read a compilation's emitted sync through.
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/InsertSync/SyncOracleExtract.h"
#define GEN_PASS_DEF_PTODUMPSYNCEXTRACT
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOSyncUtils.h"
#include "PTO/Transforms/Passes.h"
#include "PTO/Transforms/SlotAffineAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Mutex.h"
#include <limits>

namespace mlir {
namespace pto {
namespace func = ::mlir::func;

#include "PTO/Transforms/Passes.h.inc"

} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

std::optional<int> getEventConstant(Value value)
{
    APInt constant;
    const bool isConstant = matchPattern(value, m_ConstantInt(&constant));
    constexpr unsigned kEventConstantWidth = std::numeric_limits<int>::digits + 1;
    const bool valid = isConstant && constant.isSignedIntN(kEventConstantWidth);
    if (!valid) {
        return std::nullopt;
    }
    return static_cast<int>(constant.sextOrTrunc(kEventConstantWidth).getSExtValue());
}

} // namespace

std::optional<oracle::DynamicEventSelector> mlir::pto::oracle::decodeDynamicEventSelector(Value eventId)
{
    DynamicEventSelector result;
    llvm::SmallVector<std::pair<unsigned, int>> cases;
    Value remainder = eventId;
    while (auto select = remainder.getDefiningOp<arith::SelectOp>()) {
        auto compare = select.getCondition().getDefiningOp<arith::CmpIOp>();
        const bool validCompare = compare && compare.getPredicate() == arith::CmpIPredicate::eq;
        const bool validCase = validCompare && cases.size() < kMaxMultiBufferCount;
        if (!validCase) {
            return std::nullopt;
        }
        auto index = getEventConstant(compare.getRhs());
        auto id = getEventConstant(select.getTrueValue());
        const bool validIndex = index && id && *index > 0 && static_cast<unsigned>(*index) < kMaxMultiBufferCount;
        if (!validIndex) {
            return std::nullopt;
        }
        const bool sameLane = !result.lane || result.lane == compare.getLhs();
        if (!sameLane) {
            return std::nullopt;
        }
        result.lane = compare.getLhs();
        cases.emplace_back(static_cast<unsigned>(*index), *id);
        remainder = select.getFalseValue();
    }
    auto first = getEventConstant(remainder);
    const bool validDefault = first && !cases.empty() && cases.size() < kMaxMultiBufferCount;
    if (!validDefault) {
        return std::nullopt;
    }
    result.eventIds.resize(cases.size() + 1);
    result.eventIds[0] = *first;
    llvm::SmallVector<unsigned> assignedLanes{0};
    llvm::SmallVector<int> assignedIds{*first};
    for (auto [index, id] : cases) {
        const bool uniqueCase = index < result.eventIds.size() && !llvm::is_contained(assignedLanes, index) &&
                                !llvm::is_contained(assignedIds, id);
        if (!uniqueCase) {
            return std::nullopt;
        }
        result.eventIds[index] = id;
        assignedLanes.push_back(index);
        assignedIds.push_back(id);
    }
    return result;
}

namespace {

struct BoundaryCandidate {
    oracle::SlotBoundaryGroup group;
    llvm::SmallVector<int> primes;
    llvm::SmallVector<int> drains;
    llvm::SmallVector<int> dynamicLanes;
    Value delta;
    Block* block = nullptr;
    PipelineType src = PipelineType::PIPE_UNASSIGNED;
    PipelineType dst = PipelineType::PIPE_UNASSIGNED;
    unsigned lastPrime = 0;
    unsigned firstDrain = std::numeric_limits<unsigned>::max();
    const oracle::IRSyncRecord* producer = nullptr;
    const oracle::IRSyncRecord* consumer = nullptr;
};

std::optional<oracle::DynamicEventSelector> decodeBodySelector(Operation* op)
{
    Value eventId;
    if (auto set = dyn_cast_or_null<pto::SetFlagDynOp>(op)) {
        eventId = set.getEventId();
    } else if (auto wait = dyn_cast_or_null<pto::WaitFlagDynOp>(op)) {
        eventId = wait.getEventId();
    }
    auto selector = eventId ? oracle::decodeDynamicEventSelector(eventId) : std::nullopt;
    if (!selector) {
        return std::nullopt;
    }
    auto rem = selector->lane.getDefiningOp<arith::RemUIOp>();
    auto count = rem ? getEventConstant(rem.getRhs()) : std::nullopt;
    const bool bodyLane = count && *count >= 0 && static_cast<size_t>(*count) == selector->eventIds.size();
    if (!bodyLane) {
        return std::nullopt;
    }
    selector->lane = rem.getLhs();
    return selector;
}

bool addDynamicDrain(BoundaryCandidate& candidate, const oracle::IRSyncRecord& record)
{
    auto wait = dyn_cast<pto::WaitFlagDynOp>(record.op);
    auto selector = wait ? oracle::decodeDynamicEventSelector(wait.getEventId()) : std::nullopt;
    if (!selector) {
        return false;
    }
    auto mask = selector->lane.getDefiningOp<arith::AndIOp>();
    auto add = mask ? mask.getLhs().getDefiningOp<arith::AddIOp>() : arith::AddIOp();
    auto lane = add ? getEventConstant(add.getLhs()) : std::nullopt;
    auto limit = mask ? getEventConstant(mask.getRhs()) : std::nullopt;
    const bool plainAdd = add && add.getOverflowFlags() == arith::IntegerOverflowFlags::none;
    const bool canonical = plainAdd && lane && limit && *lane >= 0 &&
                           static_cast<size_t>(*lane) < selector->eventIds.size() &&
                           *limit >= 0 && static_cast<size_t>(*limit) == selector->eventIds.size() - 1;
    if (!canonical || llvm::is_contained(candidate.dynamicLanes, *lane)) {
        return false;
    }
    const bool sameDelta = !candidate.delta || candidate.delta == add.getRhs();
    const bool sameMap = candidate.group.eventIds.empty() || candidate.group.eventIds == selector->eventIds;
    if (!sameDelta || !sameMap) {
        return false;
    }
    candidate.delta = add.getRhs();
    candidate.group.eventIds = selector->eventIds;
    candidate.dynamicLanes.push_back(*lane);
    return true;
}

bool addBoundaryRecord(BoundaryCandidate& candidate, const oracle::IRSyncRecord& record)
{
    const bool sameDomain = record.op && record.op->getBlock() == candidate.block &&
                            record.srcPipeType == candidate.src && record.dstPipeType == candidate.dst;
    if (!sameDomain) {
        return false;
    }
    if (record.opName == "pto.set_flag") {
        if (record.eventId < 0 || record.eventId > std::numeric_limits<int>::max()) {
            return false;
        }
        const bool unique = !llvm::is_contained(candidate.primes, static_cast<int>(record.eventId));
        if (!unique) {
            return false;
        }
        candidate.primes.push_back(static_cast<int>(record.eventId));
        candidate.lastPrime = record.order;
        candidate.group.first = candidate.group.first ? candidate.group.first : record.op;
    } else {
        candidate.firstDrain = std::min(candidate.firstDrain, record.order);
        candidate.group.last = record.op;
        if (record.opName == "pto.wait_flag") {
            if (record.eventId < 0 || record.eventId > std::numeric_limits<int>::max()) {
                return false;
            }
            const bool unique = !llvm::is_contained(candidate.drains, static_cast<int>(record.eventId));
            if (!unique) {
                return false;
            }
            candidate.drains.push_back(static_cast<int>(record.eventId));
        } else if (!addDynamicDrain(candidate, record)) {
            return false;
        }
    }
    candidate.group.operations.push_back(record.op);
    return true;
}

bool containsBoundaryIds(const BoundaryCandidate& candidate, const oracle::DynamicEventSelector& selector)
{
    const bool primesMatch = llvm::all_of(candidate.primes, [&](int id) {
        return llvm::is_contained(selector.eventIds, id);
    });
    return primesMatch && llvm::all_of(candidate.drains, [&](int id) {
        return llvm::is_contained(selector.eventIds, id);
    });
}

bool findBoundaryBodyMap(BoundaryCandidate& candidate, llvm::ArrayRef<oracle::IRSyncRecord> records)
{
    Operation* carrier = nullptr;
    for (const auto& record : records) {
        auto loop = record.op ? record.op->getParentOfType<scf::ForOp>() : scf::ForOp();
        const bool inDomain = loop && loop->getBlock() == candidate.block &&
                              candidate.group.first->isBeforeInBlock(loop) &&
                              loop->isBeforeInBlock(candidate.group.last);
        const bool inside = inDomain && record.order > candidate.lastPrime && record.order < candidate.firstDrain &&
                            record.srcPipeType == candidate.src && record.dstPipeType == candidate.dst;
        if (!inside) {
            continue;
        }
        Value eventId;
        if (auto set = dyn_cast<pto::SetFlagDynOp>(record.op)) {
            eventId = set.getEventId();
        } else if (auto wait = dyn_cast<pto::WaitFlagDynOp>(record.op)) {
            eventId = wait.getEventId();
        }
        auto selector = eventId ? oracle::decodeDynamicEventSelector(eventId) : std::nullopt;
        if (!selector || !containsBoundaryIds(candidate, *selector)) {
            continue;
        }
        const bool compatibleMap = candidate.group.eventIds.empty() || candidate.group.eventIds == selector->eventIds;
        if (!compatibleMap) {
            return false;
        }
        if (carrier && carrier != loop.getOperation()) {
            return false;
        }
        carrier = loop.getOperation();
        candidate.group.eventIds = selector->eventIds;
        auto& endpoint = record.opName == "pto.set_flag_dyn" ? candidate.producer : candidate.consumer;
        if (endpoint) {
            return false;
        }
        endpoint = &record;
    }
    const bool paired = candidate.producer && candidate.consumer &&
                        candidate.producer->op->getBlock() == candidate.consumer->op->getBlock();
    if (paired) {
        candidate.group.carrier = carrier;
        candidate.group.srcPipe = candidate.src;
        candidate.group.dstPipe = candidate.dst;
        candidate.group.bodyOperations = {candidate.producer->op, candidate.consumer->op};
    }
    return paired;
}

bool belongsToBoundaryFamily(Operation* op, ArrayRef<oracle::SlotBoundaryGroup> boundaries)
{
    return llvm::any_of(boundaries, [op](const auto& group) {
        return llvm::is_contained(group.operations, op) || llvm::is_contained(group.bodyOperations, op);
    });
}

const oracle::IRSyncRecord* findUnprimedConsumer(
    const oracle::IRSyncRecord& producer, const oracle::DynamicEventSelector& selector,
    ArrayRef<oracle::IRSyncRecord> records, const llvm::SmallPtrSetImpl<Operation*>& consumed, scf::ForOp loop)
{
    for (const auto& record : records) {
        const bool candidate = record.op && record.opName == "pto.wait_flag_dyn" && record.order > producer.order &&
                               record.op->getBlock() == producer.op->getBlock() && !consumed.contains(record.op) &&
                               record.srcPipeType == producer.srcPipeType && record.dstPipeType == producer.dstPipeType;
        if (!candidate) {
            continue;
        }
        auto other = decodeBodySelector(record.op);
        if (!other || other->eventIds != selector.eventIds) {
            continue;
        }
        auto proof =
            proveEventSlotSelectors(selector.lane, other->lane, loop, static_cast<unsigned>(selector.eventIds.size()));
        const bool equal =
            proof && (!proof->rotation || proof->rotation->producerOffset == proof->rotation->consumerOffset);
        if (equal) {
            return &record;
        }
    }
    return nullptr;
}

void setCarrierSpan(oracle::SlotBoundaryGroup& group, ArrayRef<oracle::IRSyncRecord> records)
{
    for (const auto& record : records) {
        const bool inside = record.op && group.carrier->isProperAncestor(record.op);
        if (!inside) {
            continue;
        }
        group.first = group.first ? group.first : record.op;
        group.last = record.op;
    }
}

Value unmaskBoundaryValue(Value value, unsigned count)
{
    auto mask = value.getDefiningOp<arith::AndIOp>();
    auto limit = mask ? getEventConstant(mask.getRhs()) : std::nullopt;
    const bool valid = limit && *limit >= 0 && static_cast<unsigned>(*limit) == count - 1;
    return valid ? mask.getLhs() : Value();
}

bool hasCanonicalExitDelta(Value delta, scf::ForOp loop, unsigned count)
{
    const bool powerOfTwo = count >= kValue2 && count <= kMaxMultiBufferCount && (count & (count - 1)) == 0;
    if (!powerOfTwo) {
        return false;
    }
    Value difference = unmaskBoundaryValue(delta, count);
    auto sub = difference ? difference.getDefiningOp<arith::SubIOp>() : arith::SubIOp();
    const bool plainSub = sub && sub.getOverflowFlags() == arith::IntegerOverflowFlags::none;
    if (!plainSub) {
        return false;
    }
    Value end = unmaskBoundaryValue(sub.getLhs(), count);
    Value begin = unmaskBoundaryValue(sub.getRhs(), count);
    auto maximum = end ? end.getDefiningOp<arith::MaxSIOp>() : arith::MaxSIOp();
    if (!maximum || begin != loop.getLowerBound()) {
        return false;
    }
    return (maximum.getLhs() == loop.getLowerBound() && maximum.getRhs() == loop.getUpperBound()) ||
           (maximum.getRhs() == loop.getLowerBound() && maximum.getLhs() == loop.getUpperBound());
}

std::optional<uint32_t> boundaryLaneMask(ArrayRef<int> ids, ArrayRef<int> lanes, bool physicalIds)
{
    const bool validCount = ids.size() >= kValue2 && ids.size() <= kMaxMultiBufferCount;
    if (!validCount) {
        return std::nullopt;
    }
    uint32_t mask = 0;
    for (int value : lanes) {
        if (!physicalIds && value < 0) {
            return std::nullopt;
        }
        auto found = physicalIds ? llvm::find(ids, value) : ids.end();
        size_t lane = physicalIds ? static_cast<size_t>(found - ids.begin()) : static_cast<size_t>(value);
        if (lane >= ids.size()) {
            return std::nullopt;
        }
        mask |= uint32_t{1} << lane;
    }
    return mask;
}

uint32_t expectedPendingMask(unsigned phase, unsigned consumer, unsigned distance, unsigned count)
{
    if (count == 0) {
        return 0;
    }
    if (count == 1 || count > kMaxMultiBufferCount || distance > count) {
        return 0;
    }
    uint32_t mask = 0;
    for (unsigned pending = 0; pending < distance; ++pending) {
        unsigned lane = (phase + consumer + pending) % count;
        mask |= uint32_t{1} << lane;
    }
    return mask;
}

bool validateStaticDrain(
    const BoundaryCandidate& candidate, scf::ForOp loop, const SlotRotation& rotation, unsigned distance,
    unsigned count, uint32_t prime)
{
    if (count == 0) {
        return false;
    }
    APInt upper;
    APInt lower;
    const bool constantBounds = matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) &&
                                matchPattern(loop.getLowerBound(), m_ConstantInt(&lower));
    constexpr unsigned kIndexWidth = std::numeric_limits<uint64_t>::digits;
    const bool bounded = constantBounds && upper.getBitWidth() <= kIndexWidth && lower.getBitWidth() <= kIndexWidth;
    if (!bounded) {
        const uint32_t all = (uint32_t{1} << count) - 1;
        auto drain = boundaryLaneMask(candidate.group.eventIds, candidate.drains, true);
        return prime == all && drain && *drain == all;
    }
    int64_t end = upper.sextOrTrunc(kIndexWidth).getSExtValue();
    int64_t begin = lower.sextOrTrunc(kIndexWidth).getSExtValue();
    unsigned phase = end > begin ? static_cast<uint64_t>(end) % count : rotation.lowerPhase;
    auto drain = boundaryLaneMask(candidate.group.eventIds, candidate.drains, true);
    return drain && *drain == expectedPendingMask(phase, rotation.consumerOffset, distance, count);
}

bool validateBoundaryTransfer(const BoundaryCandidate& candidate)
{
    auto loop = dyn_cast_or_null<scf::ForOp>(candidate.group.carrier);
    auto producer = decodeBodySelector(candidate.producer->op);
    auto consumer = decodeBodySelector(candidate.consumer->op);
    if (!loop || !producer || !consumer) {
        return false;
    }
    unsigned count = static_cast<unsigned>(candidate.group.eventIds.size());
    if (count < kValue2 || count > kMaxMultiBufferCount) {
        return false;
    }
    auto proof = proveEventSlotSelectors(producer->lane, consumer->lane, loop, count);
    auto prime = boundaryLaneMask(candidate.group.eventIds, candidate.primes, true);
    if (!proof || !prime) {
        return false;
    }
    bool forward = candidate.producer->order < candidate.consumer->order;
    const bool eachIteration = candidate.producer->op->getBlock() == loop.getBody();
    if (!proof->rotation || !eachIteration) {
        const uint32_t all = (uint32_t{1} << count) - 1;
        auto drain = boundaryLaneMask(candidate.group.eventIds, candidate.drains, true);
        const bool sameSelector = !proof->rotation ||
                                  proof->rotation->producerOffset == proof->rotation->consumerOffset;
        return sameSelector && !forward && candidate.dynamicLanes.empty() && *prime == all && drain && *drain == all;
    }
    const auto& rotation = *proof->rotation;
    unsigned distance = (rotation.producerOffset + count - rotation.consumerOffset) % count;
    distance = distance == 0 && !forward ? count : distance;
    const uint32_t expected = expectedPendingMask(rotation.lowerPhase, rotation.consumerOffset, distance, count);
    if (*prime != expected) {
        return false;
    }
    if (!candidate.dynamicLanes.empty()) {
        auto origin = boundaryLaneMask(candidate.group.eventIds, candidate.dynamicLanes, false);
        return origin && *origin == *prime && hasCanonicalExitDelta(candidate.delta, loop, count);
    }
    return validateStaticDrain(candidate, loop, rotation, distance, count, *prime);
}

} // namespace

llvm::SmallVector<oracle::SlotBoundaryGroup> mlir::pto::oracle::collectMatchedSlotBoundaries(
    llvm::ArrayRef<IRSyncRecord> records)
{
    llvm::MapVector<int64_t, llvm::SmallVector<const IRSyncRecord*>> owners;
    for (const auto& record : records) {
        auto owner = record.op ? record.op->getAttrOfType<IntegerAttr>(kSlotBoundaryOwnerAttr) : IntegerAttr();
        constexpr unsigned kOwnerWidth = std::numeric_limits<int64_t>::digits + 1;
        const bool signlessNonNeg = owner && owner.getType().isSignlessInteger(kOwnerWidth) &&
                                    !owner.getValue().isNegative();
        const bool validOwner = signlessNonNeg && owner.getInt() <= std::numeric_limits<int>::max();
        if (validOwner) {
            owners[owner.getInt()].push_back(&record);
        }
    }
    llvm::SmallVector<SlotBoundaryGroup> candidates;
    llvm::DenseMap<Operation*, unsigned> bodyClaims;
    for (const auto& owner : owners) {
        BoundaryCandidate candidate;
        const auto& first = *owner.second.front();
        candidate.block = first.op->getBlock();
        candidate.src = first.srcPipeType;
        candidate.dst = first.dstPipeType;
        bool matched = owner.second.size() <= 2 * kMaxMultiBufferCount;
        for (const auto* record : owner.second) {
            matched = matched && addBoundaryRecord(candidate, *record);
        }
        const bool cardinality = !candidate.primes.empty() &&
                                 candidate.primes.size() == candidate.drains.size() + candidate.dynamicLanes.size();
        const bool oneDrainKind = candidate.drains.empty() || candidate.dynamicLanes.empty();
        if (matched && cardinality && oneDrainKind && candidate.lastPrime < candidate.firstDrain &&
            findBoundaryBodyMap(candidate, records) && validateBoundaryTransfer(candidate)) {
            for (Operation* bodyOp : candidate.group.bodyOperations) {
                ++bodyClaims[bodyOp];
            }
            candidates.push_back(std::move(candidate.group));
        }
    }
    llvm::SmallVector<SlotBoundaryGroup> groups;
    for (auto& group : candidates) {
        const bool exclusive = llvm::all_of(group.bodyOperations, [&](Operation* bodyOp) {
            return bodyClaims.lookup(bodyOp) == 1;
        });
        if (exclusive) {
            groups.push_back(std::move(group));
        }
    }
    return groups;
}

llvm::SmallVector<oracle::SlotBoundaryGroup> mlir::pto::oracle::collectUnprimedSlotFamilies(
    llvm::ArrayRef<IRSyncRecord> records, llvm::ArrayRef<SlotBoundaryGroup> boundaries)
{
    llvm::SmallVector<SlotBoundaryGroup> families;
    llvm::SmallPtrSet<Operation*, kValue8> consumed;
    for (const auto& record : records) {
        const bool producer = record.op && record.opName == "pto.set_flag_dyn" &&
                              !belongsToBoundaryFamily(record.op, boundaries);
        if (!producer) {
            continue;
        }
        auto carrier = record.op->getParentOfType<LoopLikeOpInterface>();
        auto loop = carrier ? dyn_cast<scf::ForOp>(carrier.getOperation()) : scf::ForOp();
        auto selector = decodeBodySelector(record.op);
        if (!loop || !selector) {
            continue;
        }
        auto* wait = findUnprimedConsumer(record, *selector, records, consumed, loop);
        if (!wait || belongsToBoundaryFamily(wait->op, boundaries)) {
            continue;
        }
        SlotBoundaryGroup family;
        family.bodyOperations = {record.op, wait->op};
        family.eventIds = selector->eventIds;
        family.carrier = loop.getOperation();
        family.srcPipe = record.srcPipeType;
        family.dstPipe = record.dstPipeType;
        setCarrierSpan(family, records);
        consumed.insert(wait->op);
        families.push_back(std::move(family));
    }
    return families;
}

void mlir::pto::oracle::emitReport(llvm::function_ref<void(llvm::raw_ostream &)> body) {
  std::string buffer;
  {
    llvm::raw_string_ostream os(buffer);
    body(os);
  }
  // stderr, NOT stdout: stdout carries ptoas's product (the emitted CCEC C++).
  // Reports written there are spliced into the kernel source, which then
  // stops compiling.
  static llvm::sys::SmartMutex<true> mutex;
  llvm::sys::SmartScopedLock<true> lock(mutex);
  llvm::errs() << buffer;
  llvm::errs().flush();
}

llvm::StringRef mlir::pto::oracle::pipelineTypeName(PipelineType pipe) {
  switch (pipe) {
  case PipelineType::PIPE_S:
    return "S";
  case PipelineType::PIPE_V:
    return "V";
  case PipelineType::PIPE_M:
    return "M";
  case PipelineType::PIPE_MTE1:
    return "MTE1";
  case PipelineType::PIPE_MTE2:
    return "MTE2";
  case PipelineType::PIPE_MTE3:
    return "MTE3";
  case PipelineType::PIPE_ALL:
    return "ALL";
  default:
    return "?";
  }
}

/// IR pipe enum -> the InsertSync PipelineType the gates reason about. Written
/// as an explicit switch rather than a numeric cast: the two enums happen to
/// agree today, and nothing enforces that they keep agreeing.
static PipelineType toPipelineType(pto::PIPE pipe) {
  switch (pipe) {
  case pto::PIPE::PIPE_S:
    return PipelineType::PIPE_S;
  case pto::PIPE::PIPE_V:
    return PipelineType::PIPE_V;
  case pto::PIPE::PIPE_M:
    return PipelineType::PIPE_M;
  case pto::PIPE::PIPE_MTE1:
    return PipelineType::PIPE_MTE1;
  case pto::PIPE::PIPE_MTE2:
    return PipelineType::PIPE_MTE2;
  case pto::PIPE::PIPE_MTE3:
    return PipelineType::PIPE_MTE3;
  case pto::PIPE::PIPE_ALL:
    return PipelineType::PIPE_ALL;
  case pto::PIPE::PIPE_MTE4:
    return PipelineType::PIPE_MTE4;
  case pto::PIPE::PIPE_MTE5:
    return PipelineType::PIPE_MTE5;
  case pto::PIPE::PIPE_V2:
    return PipelineType::PIPE_V2;
  case pto::PIPE::PIPE_FIX:
    return PipelineType::PIPE_FIX;
  case pto::PIPE::VIRTUAL_PIPE_MTE2_L1A:
    return PipelineType::VIRTUAL_PIPE_MTE2_L1A;
  case pto::PIPE::VIRTUAL_PIPE_MTE2_L1B:
    return PipelineType::VIRTUAL_PIPE_MTE2_L1B;
  case pto::PIPE::PIPE_NUM:
  case pto::PIPE::PIPE_UNASSIGNED:
    return PipelineType::PIPE_UNASSIGNED;
  }
  return PipelineType::PIPE_UNASSIGNED;
}

/// Mirrors `verifyBufSyncOp` (PTO.cpp): the attribute may be a plain PipeAttr, or a
/// pipe_event_type/sync_op_type that must be mapped. Declared in the header because
/// G1's coverage walk decodes the same attribute and must agree with this.
pto::PIPE mlir::pto::oracle::bufSyncPipe(mlir::Attribute opTypeAttr) {
  if (!opTypeAttr) {
    return pto::PIPE::PIPE_UNASSIGNED;
  }
  if (auto pipeAttr = dyn_cast<pto::PipeAttr>(opTypeAttr)) {
    return pipeAttr.getPipe();
  }
  auto opTypeOr = parseSyncOpTypeLikeAttr(opTypeAttr);
  if (succeeded(opTypeOr)) {
    return mapSyncOpTypeToPipe(*opTypeOr);
  }
  return pto::PIPE::PIPE_UNASSIGNED;
}

static void setRecordPipes(oracle::IRSyncRecord &rec, pto::PIPE src, pto::PIPE dst) {
  rec.srcPipe = stringifyPIPE(src).str();
  rec.dstPipe = stringifyPIPE(dst).str();
  rec.srcPipeType = toPipelineType(src);
  rec.dstPipeType = toPipelineType(dst);
}

llvm::SmallVector<oracle::IRSyncRecord> mlir::pto::oracle::extractFromIR(func::FuncOp func) {
  llvm::SmallVector<IRSyncRecord> records;

  func.walk([&](Operation *op) {
    IRSyncRecord rec;

    if (auto setFlag = dyn_cast<pto::SetFlagOp>(op)) {
      rec.opName = "pto.set_flag";
      setRecordPipes(rec, setFlag.getSrcPipeAttr().getPipe(), setFlag.getDstPipeAttr().getPipe());
      rec.eventId = static_cast<int64_t>(setFlag.getEventIdAttr().getEvent());
    } else if (auto waitFlag = dyn_cast<pto::WaitFlagOp>(op)) {
      rec.opName = "pto.wait_flag";
      setRecordPipes(rec, waitFlag.getSrcPipeAttr().getPipe(), waitFlag.getDstPipeAttr().getPipe());
      rec.eventId = static_cast<int64_t>(waitFlag.getEventIdAttr().getEvent());
    } else if (auto getBuf = dyn_cast<pto::GetBufOp>(op)) {
      rec.opName = "pto.get_buf";
      rec.bufId = static_cast<int64_t>(getBuf.getBufId());
      rec.mode = static_cast<int64_t>(getBuf.getMode());
      rec.block = op->getBlock();
      pto::PIPE pipe = bufSyncPipe(getBuf.getOpTypeAttr());
      setRecordPipes(rec, pipe, pipe);
    } else if (auto rlsBuf = dyn_cast<pto::RlsBufOp>(op)) {
      rec.opName = "pto.rls_buf";
      rec.bufId = static_cast<int64_t>(rlsBuf.getBufId());
      rec.mode = static_cast<int64_t>(rlsBuf.getMode());
      rec.block = op->getBlock();
      pto::PIPE pipe = bufSyncPipe(rlsBuf.getOpTypeAttr());
      setRecordPipes(rec, pipe, pipe);
    } else if (auto setDyn = dyn_cast<pto::SetFlagDynOp>(op)) {
      // Rotating hazards emit these. They must be recorded, or a gate reading the
      // emitted ops sees fewer sync ops than the kernel has.
      //
      // `eventId` stays -1 because the id is a RUNTIME value chosen by the selector
      // chain rather than an attribute. Canonical select maps are decoded by ID
      // legality and planned-boundary ownership checks; arbitrary runtime values
      // retain the existing unknown-ID representation.
      rec.opName = "pto.set_flag_dyn";
      setRecordPipes(rec, setDyn.getSrcPipeAttr().getPipe(), setDyn.getDstPipeAttr().getPipe());
    } else if (auto waitDyn = dyn_cast<pto::WaitFlagDynOp>(op)) {
      rec.opName = "pto.wait_flag_dyn";
      setRecordPipes(rec, waitDyn.getSrcPipeAttr().getPipe(), waitDyn.getDstPipeAttr().getPipe());
    } else if (auto barrier = dyn_cast<pto::BarrierOp>(op)) {
      rec.opName = "pto.barrier";
      pto::PIPE pipe = barrier.getPipeAttr().getPipe();
      setRecordPipes(rec, pipe, pipe);
    } else {
      return WalkResult::advance();
    }

    rec.op = op;
    rec.order = records.size();
    records.push_back(std::move(rec));
    return WalkResult::advance();
  });

  return records;
}

namespace {
llvm::DenseMap<const SyncOperation*, size_t> collectSyncPlacementOrder(const SyncIRs* syncIR)
{
    llvm::DenseMap<const SyncOperation*, size_t> order;
    if (!syncIR) {
        return order;
    }
    size_t index = 0;
    for (const auto& element : *syncIR) {
        for (const auto* sync : element->pipeBefore) {
            order.try_emplace(sync, index++);
        }
        for (const auto* sync : element->pipeAfter) {
            order.try_emplace(sync, index++);
        }
    }
    return order;
}

void populateCarrierBounds(const SyncOperation& sync, const SyncIRs* syncIR, oracle::SyncOpRecord& rec)
{
    const bool hasLoopLifetime = syncIR && sync.usesLoopEventLifetime() && sync.GetForEndIndex();
    if (!hasLoopLifetime) {
        return;
    }
    const int carrier = *sync.GetForEndIndex();
    const bool inRange = carrier >= 0 && static_cast<size_t>(carrier) < syncIR->size();
    const auto* loopEl = inRange ? dyn_cast<LoopInstanceElement>((*syncIR)[carrier].get()) : nullptr;
    if (loopEl) {
        rec.carrierBeginId = loopEl->beginId;
        rec.carrierEndId = loopEl->endId;
    }
}

oracle::SyncOpRecord buildSyncOpRecord(
    const SyncOperation& sync, const SyncIRs* syncIR, const llvm::DenseMap<const SyncOperation*, size_t>& order)
{
    oracle::SyncOpRecord rec;
    rec.type = SyncOperation::TypeName(sync.GetType());
    rec.typeCode = static_cast<int>(sync.GetType());
    rec.mechanism = SyncOperation::MechanismName(sync.GetMechanism());
    rec.srcPipe = static_cast<int>(sync.GetActualSrcPipe());
    rec.dstPipe = static_cast<int>(sync.GetActualDstPipe());
    rec.eventIds.assign(sync.eventIds.begin(), sync.eventIds.end());
    rec.syncIndex = sync.GetSyncIndex();
    rec.irIndex = sync.GetSyncIRIndex();
    rec.compensationOf = sync.compensationOf;
    // DERIVED, not copied from `SyncOperation::isCompensation`: that flag also
    // steers codegen placement and is deliberately left unset (see
    // synthesizeLoopCompensation). `compensationOf >= 0` is the oracle-only marker.
    rec.isCompensation = sync.compensationOf >= 0;
    rec.hasExplicitSlotProtocol = sync.hasExplicitSlotProtocol;
    populateCarrierBounds(sync, syncIR, rec);
    auto placed = order.find(&sync);
    if (placed != order.end()) {
        rec.placementOrder = placed->second;
    }
    return rec;
}
} // namespace

llvm::SmallVector<oracle::SyncOpRecord> mlir::pto::oracle::extractFromSyncOps(
    const SyncOperations& ops, const SyncIRs* syncIR)
{
    llvm::SmallVector<SyncOpRecord> records;
    auto order = collectSyncPlacementOrder(syncIR);
    for (const auto& group : ops) {
        for (const auto& owned : group) {
            if (owned) {
                records.push_back(buildSyncOpRecord(*owned, syncIR, order));
            }
        }
    }
    return records;
}

void mlir::pto::oracle::printIRRecords(llvm::raw_ostream &os, llvm::StringRef funcName,
                                       llvm::ArrayRef<IRSyncRecord> records) {
  os << "[sync-extract:ir] func=" << funcName << " records=" << records.size() << "\n";
  for (const IRSyncRecord &rec : records) {
    os << "  #" << rec.order << " " << rec.opName << " src=" << (rec.srcPipe.empty() ? "-" : rec.srcPipe)
       << " dst=" << (rec.dstPipe.empty() ? "-" : rec.dstPipe);
    if (rec.eventId >= 0) {
      os << " event_id=" << rec.eventId;
    }
    if (rec.bufId >= 0) {
      os << " buf_id=" << rec.bufId;
    }
    os << "\n";
  }
}

void mlir::pto::oracle::printSyncOpRecords(llvm::raw_ostream &os, llvm::StringRef funcName,
                                           llvm::ArrayRef<SyncOpRecord> records) {
  os << "[sync-extract:syncops] func=" << funcName << " records=" << records.size() << "\n";
  for (const SyncOpRecord &rec : records) {
    os << "  #" << rec.syncIndex << " " << rec.type << " mech=" << rec.mechanism
       << " src=" << pipelineTypeName(static_cast<PipelineType>(rec.srcPipe))
       << " dst=" << pipelineTypeName(static_cast<PipelineType>(rec.dstPipe)) << " irIdx=" << rec.irIndex
       << " event_ids=[";
    for (size_t i = 0; i < rec.eventIds.size(); ++i) {
      if (i != 0) {
        os << ",";
      }
      os << rec.eventIds[i];
    }
    os << "]\n";
  }
}

namespace {

/// Renders the IR view of a function's emitted sync ops. Read-only.
struct PTODumpSyncExtractPass : public mlir::pto::impl::PTODumpSyncExtractBase<PTODumpSyncExtractPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (func.isDeclaration()) {
      return;
    }
    auto records = oracle::extractFromIR(func);
    oracle::emitReport([&](llvm::raw_ostream &os) { oracle::printIRRecords(os, func.getSymName(), records); });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createPTODumpSyncExtractPass() { return std::make_unique<PTODumpSyncExtractPass>(); }
