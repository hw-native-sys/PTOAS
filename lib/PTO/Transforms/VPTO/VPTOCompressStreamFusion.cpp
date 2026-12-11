// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Stateful compress store streams at the VPTO level. The VMI compress_store
// lowering expands every store mechanically and records the position it leaves
// behind as a pto.align_next pseudo op. This pass resolves those pseudo ops: a
// position consumed as the next store base links the stores into one stream
// sharing a base and an alignment state, and any other consumer materializes the
// position as pto.addptr from the stream base after one flush.

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Transforms/VPTOStatefulStreamFusion.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
using namespace mlir::pto;

namespace {

/// Signed integer constant of \p value, when it is one.
static std::optional<int64_t> getConstantInt64(Value value)
{
    APInt constant;
    bool isConstant = matchPattern(value, m_ConstantInt(&constant)) && constant.isSignedIntN(64);
    if (!isConstant) {
        return std::nullopt;
    }
    return constant.getSExtValue();
}

/// Stream base and alignment state carried through one scf.for.
struct StreamLoopState {
    scf::ForOp loop;
    SmallVector<BlockArgument> arguments;
};

/// Appends the stream base and alignment state as loop-carried values.
static FailureOr<StreamLoopState> addLoopCarriedStreamState(
    scf::ForOp loop, IRRewriter& rewriter, Value initialBase, Value initialAlign, Value finalBase, Value finalAlign)
{
    SmallVector<BlockArgument> newArguments;
    NewYieldValuesFn yields = [&newArguments, finalBase, finalAlign](
                                  OpBuilder&, Location, ArrayRef<BlockArgument> arguments) -> SmallVector<Value> {
        newArguments.assign(arguments.begin(), arguments.end());
        return {finalBase, finalAlign};
    };
    auto replacement = loop.replaceWithAdditionalYields(rewriter, ValueRange{initialBase, initialAlign}, false, yields);
    if (failed(replacement)) {
        return failure();
    }
    return StreamLoopState{cast<scf::ForOp>(replacement->getOperation()), std::move(newArguments)};
}

/// True when something observes the operation: it either has side effects or one of its
/// results is used. A store with no result is observable because of its effects.
static bool isObservableOp(Operation* op)
{
    if (!isMemoryEffectFree(op)) {
        return true;
    }
    return llvm::any_of(op->getResults(), [](Value result) { return !result.use_empty(); });
}

/// True for operations that read or write the store alignment state. At the
/// VPTO level the whole unaligned access family shares that state.
bool writesStoreAlignmentState(Operation* op)
{
    return isa<SprclrOp, InitAlignOp, VsqzOp, VsturOp, VstarOp, VstusOp, VstasOp, PstuOp, VldasOp, VldusOp>(op);
}

/// True when the operation or anything nested in its regions touches the store
/// alignment state.
bool mayWriteStoreAlignmentState(Operation* op)
{
    if (writesStoreAlignmentState(op)) {
        return true;
    }
    bool found = false;
    op->walk([&found](Operation* nested) {
        if (!writesStoreAlignmentState(nested)) {
            return WalkResult::advance();
        }
        found = true;
        return WalkResult::interrupt();
    });
    return found;
}

static bool isZeroConstantValue(Value value) { return getConstantInt64(value) == 0; }

static Value stripZeroOffsetAddPtr(Value value)
{
    auto addPtr = value.getDefiningOp<AddPtrOp>();
    if (addPtr && isZeroConstantValue(addPtr.getOffset())) {
        return addPtr.getPtr();
    }
    return value;
}

/// Fixed mask patterns carry the number of active lanes they select.
static std::optional<int64_t> parseFixedMaskPattern(StringRef text, int64_t lanes)
{
    if (text == "PAT_ALL") {
        return lanes;
    }
    if (text == "PAT_ALLF") {
        return 0;
    }
    if (!text.consume_front("PAT_VL")) {
        return std::nullopt;
    }
    int64_t active = 0;
    if (text.getAsInteger(mlir::pto::kValue10, active)) {
        return std::nullopt;
    }
    return std::clamp<int64_t>(active, 0, lanes);
}

/// Active lanes of one physical mask part, or nothing when the mask is dynamic.
static std::optional<int64_t> getMaskActiveLaneCount(Value mask)
{
    while (auto cast = mask.getDefiningOp<UnrealizedConversionCastOp>()) {
        if (cast->getNumOperands() != 1) {
            return std::nullopt;
        }
        mask = cast->getOperand(0);
    }
    auto maskType = dyn_cast_or_null<MaskType>(mask.getType());
    Operation* definition = mask.getDefiningOp();
    if (!maskType || !definition) {
        return std::nullopt;
    }
    bool isFixedPattern = isa<PsetB8Op, PsetB16Op, PsetB32Op, PgeB8Op, PgeB16Op, PgeB32Op>(definition);
    auto pattern = definition->getAttrOfType<StringAttr>("pattern");
    if (!isFixedPattern || !pattern) {
        return std::nullopt;
    }
    FailureOr<int64_t> partLanes = getMaskLanesPerPart(maskType.getGranularity());
    if (failed(partLanes) || *partLanes <= 0) {
        return std::nullopt;
    }
    return parseFixedMaskPattern(pattern.getValue(), *partLanes);
}

/// One compress store stream member: the store's own alignment chain.
struct StreamMember {
    InitAlignOp init;
    SmallVector<VsturOp> parts;
    SmallVector<VsqzOp> squeezes;
    AlignNextOp position;
    VstarOp flush;
    Value base;
    unsigned headIndex = 0;
    int64_t chainTotal = 0;
    bool hasChainTotal = false;
    bool isContinuation = false;
};

/// Parses the store rooted at p init. The store base delimits the group: every
/// part of one store shares it, and a linked continuation keeps its own base.
/// Collects the vstur parts of one store, walking the alignment chain forward.
static bool collectStoreParts(Value base, VsturOp firstPart, StreamMember& member)
{
    VsturOp current = firstPart;
    while (current) {
        if (current.getBase() != base) {
            return false;
        }
        auto squeeze = current.getValue().getDefiningOp<VsqzOp>();
        if (!squeeze) {
            return false;
        }
        member.parts.push_back(current);
        member.squeezes.push_back(squeeze);
        VsturOp nextPart;
        for (Operation* user : current.getAlignOut().getUsers()) {
            auto store = dyn_cast<VsturOp>(user);
            if (!store) {
                continue;
            }
            if (nextPart) {
                return false;
            }
            nextPart = store;
        }
        current = nextPart;
    }
    return true;
}

/// Records the position or the flush that follows the last store part.
static bool collectStoreTail(StreamMember& member)
{
    for (Operation* user : member.parts.back().getAlignOut().getUsers()) {
        if (auto position = dyn_cast<AlignNextOp>(user)) {
            if (member.position) {
                return false;
            }
            member.position = position;
            continue;
        }
        auto flush = dyn_cast<VstarOp>(user);
        if (!flush || member.flush) {
            return false;
        }
        member.flush = flush;
    }
    return true;
}

/// Parses the store rooted at \p init. The store base delimits the group: every
/// part of one store shares it, and a linked continuation keeps its own base.
static bool parseStore(InitAlignOp init, StreamMember& member)
{
    VsturOp firstPart;
    for (Operation* user : init.getResult().getUsers()) {
        auto store = dyn_cast<VsturOp>(user);
        if (!store || firstPart) {
            return false;
        }
        firstPart = store;
    }
    if (!firstPart) {
        return false;
    }
    Value base = firstPart.getBase();
    if (!collectStoreParts(base, firstPart, member) || !collectStoreTail(member)) {
        return false;
    }
    member.base = base;
    return true;
}

static std::optional<int64_t> getMemberActiveLaneCount(const StreamMember& member)
{
    int64_t total = 0;
    for (VsqzOp squeeze : member.squeezes) {
        std::optional<int64_t> active = getMaskActiveLaneCount(squeeze.getMask());
        if (!active) {
            return std::nullopt;
        }
        total += *active;
    }
    return total;
}

/// Erases \p op and clears the handle when nothing uses it any more.
template <typename OpTy>
static void eraseAndClear(OpTy& op)
{
    if (!op) {
        return;
    }
    if (op->getBlock() && op->use_empty()) {
        op.erase();
    }
    op = {};
}

/// Erases the dead normalizations that still reference a resolved position, so
/// the position itself can be erased.
static void eraseDeadPositionUsers(Operation* op)
{
    SmallVector<Operation*> users;
    for (Operation* user : op->getUsers()) {
        if (isObservableOp(user)) {
            return;
        }
        users.push_back(user);
    }
    for (Operation* user : users) {
        user->erase();
    }
}

static void eraseLeadingSprclr(InitAlignOp init)
{
    auto sprclr = init ? dyn_cast_or_null<SprclrOp>(init->getPrevNode()) : nullptr;
    if (sprclr && sprclr.getSpr() == "AR") {
        sprclr.erase();
    }
}

/// True when the stream start either already clears AR or is preceded by the
/// stream setup sequence. The lowering emits the clear before the first vsqz,
/// so the scan has to look past the squeeze and its view ops.
static bool hasStreamStartClear(InitAlignOp init)
{
    for (Operation* op = init->getPrevNode(); op; op = op->getPrevNode()) {
        if (auto sprclr = dyn_cast<SprclrOp>(op)) {
            if (sprclr.getSpr() == "AR") {
                return true;
            }
            continue;
        }
        if (isa<VsqzOp, VsturOp, VstarOp, VldasOp, VldusOp>(op)) {
            continue;
        }
        if (op->hasTrait<OpTrait::ConstantLike>() || isa<AddPtrOp>(op)) {
            continue;
        }
        return false;
    }
    return false;
}

static void insertSprclrBefore(InitAlignOp init, IRRewriter& rewriter)
{
    if (hasStreamStartClear(init)) {
        return;
    }
    rewriter.setInsertionPoint(init);
    rewriter.create<SprclrOp>(init.getLoc(), rewriter.getStringAttr("AR"));
}

/// A stream whose last vstur alignment has no user ends without a flush. The
/// position pseudo op is pure, so a dead store loses it to DCE; the queue still
/// has to be drained, therefore every dangling tail gets its vstar here.
static void flushDanglingStreamTails(Operation* scope, IRRewriter& rewriter)
{
    SmallVector<VsturOp> tails;
    scope->walk([&](VsturOp store) {
        if (store.getAlignOut().use_empty()) {
            tails.push_back(store);
        }
    });
    for (VsturOp store : tails) {
        rewriter.setInsertionPointAfter(store);
        rewriter.create<VstarOp>(store.getLoc(), store.getAlignOut(), store.getBase());
    }
}

/// True when the carried position only feeds the stream base.
static bool hasOnlyStreamUses(BlockArgument carried, Value chainBase)
{
    Operation* baseDefinition = chainBase.getDefiningOp();
    for (Operation* user : carried.getUsers()) {
        if (user == baseDefinition) {
            continue;
        }
        auto addPtr = dyn_cast<AddPtrOp>(user);
        bool feedsBase = addPtr && addPtr->hasOneUse() && *addPtr->getUsers().begin() == baseDefinition;
        bool isDeadNormalization = addPtr && addPtr->use_empty();
        bool isNormalization = addPtr && isZeroConstantValue(addPtr.getOffset()) && (feedsBase || isDeadNormalization);
        if (!isNormalization) {
            return false;
        }
    }
    return true;
}

/// True when \p candidate is before \p reference in the same block. Operations
/// from different blocks (for example the two arms of an scf.if) never order.
static bool isBeforeInSameBlock(Operation* candidate, Operation* reference)
{
    if (!candidate || !reference || candidate->getBlock() != reference->getBlock()) {
        return false;
    }
    return candidate->isBeforeInBlock(reference);
}

/// Clears emitted by the mechanical lowering in front of a loop-carried
/// stream. Such a stream keeps AR live across iterations, so these clears must
/// not stay in the loop body.
static SmallVector<SprclrOp> collectLoopCarriedClears(Operation* scope)
{
    SmallVector<SprclrOp> clears;
    scope->walk([&](scf::ForOp loop) {
        for (Operation& op : loop.getBody()->getOperations()) {
            auto store = dyn_cast<VsturOp>(&op);
            if (!store) {
                continue;
            }
            Operation* prev = store->getPrevNode();
            while (prev && (isa<VsqzOp, AddPtrOp>(prev) || prev->hasTrait<OpTrait::ConstantLike>())) {
                prev = prev->getPrevNode();
            }
            auto sprclr = dyn_cast_or_null<SprclrOp>(prev);
            if (sprclr && sprclr.getSpr() == "AR" && isa<BlockArgument>(store.getAlignIn())) {
                clears.push_back(sprclr);
            }
            return;
        }
    });
    return clears;
}

/// Clears AR in front of every stream start. A finished stream does not zero
/// AR (pto.vstar only clears the UST flag bit), so a stream that starts without
/// this would offset its first vstur by the previous stream's residue.
static void ensureStreamStartSprclr(Operation* scope, IRRewriter& rewriter)
{
    SmallVector<InitAlignOp> starts;
    scope->walk([&](InitAlignOp init) {
        for (Operation* user : init.getResult().getUsers()) {
            if (isa<VsturOp>(user)) {
                starts.push_back(init);
                break;
            }
        }
    });
    for (InitAlignOp init : starts) {
        insertSprclrBefore(init, rewriter);
    }
    // A loop-carried stream keeps AR live across iterations: drop the
    // per-iteration start clear that the mechanical lowering emits.
    for (SprclrOp clear : collectLoopCarriedClears(scope)) {
        rewriter.eraseOp(clear);
    }
    flushDanglingStreamTails(scope, rewriter);
}

/// The consumer store that uses p position as its base, directly or through a
/// zero-offset normalization.
static VsturOp getLinkConsumer(AlignNextOp position, Value& consumerBase)
{
    VsturOp earliest;
    for (Operation* user : position.getNext().getUsers()) {
        if (isa<AlignNextOp, VstarOp>(user)) {
            continue;
        }
        Value base = position.getNext();
        VsturOp candidate = dyn_cast<VsturOp>(user);
        if (auto addPtr = dyn_cast<AddPtrOp>(user)) {
            if (!isZeroConstantValue(addPtr.getOffset())) {
                return {};
            }
            base = addPtr.getResult();
            candidate = {};
            for (Operation* baseUser : base.getUsers()) {
                auto store = dyn_cast<VsturOp>(baseUser);
                if (store && (!candidate || isBeforeInSameBlock(store, candidate))) {
                    candidate = store;
                }
            }
        }
        if (!candidate) {
            if (!isObservableOp(user)) {
                continue;
            }
            return {};
        }
        // A position consumed from another block than the store cannot be
        // linked: the chain must stay linear inside one block.
        if (candidate->getBlock() != position->getBlock()) {
            return {};
        }
        if (!earliest || isBeforeInSameBlock(candidate, earliest)) {
            earliest = candidate;
            consumerBase = base;
        }
    }
    return earliest;
}

/// True when nothing between the two members touches the alignment state.
static bool hasNoInterveningWriter(const StreamMember& head, const StreamMember& consumer)
{
    VsturOp tail = head.parts.back();
    VsturOp first = consumer.parts.front();
    if (tail->getBlock() != first->getBlock() || !tail->isBeforeInBlock(first)) {
        return false;
    }
    for (Operation* op = tail->getNextNode(); op && op != first.getOperation(); op = op->getNextNode()) {
        bool isOwnStreamOp = op == head.position || op == head.flush || op == consumer.init;
        bool isConsumerOp =
            llvm::is_contained(consumer.squeezes, op) || op == consumer.position || op == consumer.flush;
        // A start-clear in front of the consumer belongs to its stream start; a
        // link removes it again because the chain keeps the head's AR state.
        bool isConsumerStartClear = isa<SprclrOp>(op) && !consumer.parts.empty() &&
                                    op->isBeforeInBlock(consumer.parts.front());
        if (isOwnStreamOp || isConsumerOp || isConsumerStartClear) {
            continue;
        }
        if (mayWriteStoreAlignmentState(op)) {
            return false;
        }
    }
    return true;
}

class VPTOCompressStreamFusion {
public:
    explicit VPTOCompressStreamFusion(IRRewriter& rewriter) : rewriter(rewriter) {}

    LogicalResult run(Operation* scope);

private:
    void foldZeroOffsetAddPtrs(Operation* scope);
    void collect(Operation* scope);
    LogicalResult eraseUnresolvedPositions(Operation* scope);
    void linkChains();
    bool tryLink(unsigned index);
    void applyLink(unsigned headIndex, unsigned consumerIndex);
    bool isLoopCarriedCandidate(unsigned index, scf::ForOp& loop, unsigned& iterArgIndex);
    bool hasOnlyStreamWriters(scf::ForOp loop, unsigned chainHead);
    LogicalResult fuseLoopCarried(unsigned index, scf::ForOp loop, unsigned iterArgIndex);
    LogicalResult rewireLoopCarried(scf::ForOp newLoop, unsigned iterArgIndex);
    LogicalResult materialize(unsigned index);

    IRRewriter& rewriter;
    SmallVector<StreamMember> members;
    DenseMap<Value, unsigned> baseToMember;
};

void VPTOCompressStreamFusion::collect(Operation* scope)
{
    scope->walk([&](InitAlignOp init) {
        StreamMember member;
        member.init = init;
        if (!parseStore(init, member)) {
            return;
        }
        member.headIndex = members.size();
        std::optional<int64_t> active = getMemberActiveLaneCount(member);
        member.hasChainTotal = active.has_value();
        member.chainTotal = active.value_or(0);
        baseToMember.try_emplace(member.base, members.size());
        members.push_back(std::move(member));
    });
}

bool VPTOCompressStreamFusion::tryLink(unsigned index)
{
    StreamMember& member = members[index];
    if (!member.position || !member.position->getBlock()) {
        return false;
    }
    Value consumerBase;
    VsturOp firstPart = getLinkConsumer(member.position, consumerBase);
    if (!firstPart) {
        return false;
    }
    auto it = baseToMember.find(consumerBase);
    if (it == baseToMember.end() || it->second == index) {
        return false;
    }
    unsigned consumerIndex = it->second;
    StreamMember& consumer = members[consumerIndex];
    // Every real consumer of the position must belong to that one store.
    for (Operation* user : member.position.getNext().getUsers()) {
        bool isInternal = isa<AlignNextOp, VstarOp>(user) || !isObservableOp(user) || isa<AddPtrOp>(user);
        if (!isInternal && !llvm::is_contained(consumer.parts, user)) {
            return false;
        }
    }
    bool canLink = !consumer.isContinuation && consumer.init && consumer.parts.front() == firstPart &&
                   hasNoInterveningWriter(member, consumer);
    if (!canLink) {
        return false;
    }
    applyLink(index, consumerIndex);
    return true;
}

void VPTOCompressStreamFusion::applyLink(unsigned headIndex, unsigned consumerIndex)
{
    StreamMember& head = members[headIndex];
    StreamMember& consumer = members[consumerIndex];
    Value chainBase = head.parts.front().getBase();
    if (!head.isContinuation) {
        insertSprclrBefore(head.init, rewriter);
    }
    consumer.headIndex = head.headIndex;
    consumer.parts.front().getAlignInMutable().set(head.parts.back().getAlignOut());
    Value consumerBase = consumer.parts.front().getBase();
    for (VsturOp part : consumer.parts) {
        part.getBaseMutable().set(chainBase);
    }
    if (consumer.flush && consumer.flush.getDestination() == consumerBase) {
        consumer.flush.getDestinationMutable().set(chainBase);
    }
    if (consumer.position && consumer.position.getBase() == consumerBase) {
        consumer.position.getBaseMutable().set(chainBase);
    }
    consumer.isContinuation = true;
    // The chain continues the head's AR state, so the consumer's own start
    // clear must go away with its init.
    for (Operation* op = consumer.init ? consumer.init->getPrevNode() : nullptr; op; op = op->getPrevNode()) {
        if (auto sprclr = dyn_cast<SprclrOp>(op)) {
            if (sprclr.getSpr() == "AR") {
                rewriter.eraseOp(sprclr);
                break;
            }
            continue;
        }
        if (isa<VsqzOp, VsturOp, AddPtrOp>(op) || op->hasTrait<OpTrait::ConstantLike>()) {
            continue;
        }
        break;
    }
    consumer.chainTotal = head.chainTotal + consumer.chainTotal;
    consumer.hasChainTotal = head.hasChainTotal && consumer.hasChainTotal;
    eraseAndClear(consumer.init);
    eraseAndClear(head.flush);
    eraseDeadPositionUsers(head.position.getOperation());
    eraseAndClear(head.position);
}

void VPTOCompressStreamFusion::linkChains()
{
    for (unsigned index = 0; index < members.size(); ++index) {
        (void)tryLink(index);
    }
}

bool VPTOCompressStreamFusion::hasOnlyStreamWriters(scf::ForOp loop, unsigned chainHead)
{
    DenseSet<Operation*> allowed;
    for (StreamMember& member : members) {
        if (member.headIndex != chainHead) {
            continue;
        }
        allowed.insert(member.init);
        allowed.insert(member.flush);
        allowed.insert(member.position);
        for (VsturOp part : member.parts) {
            allowed.insert(part);
        }
        for (VsqzOp squeeze : member.squeezes) {
            allowed.insert(squeeze);
        }
    }
    bool found = false;
    loop.walk([&](Operation* op) {
        bool isOtherWriter = !allowed.contains(op) && writesStoreAlignmentState(op) && !isa<SprclrOp>(op);
        if (!isOtherWriter) {
            return WalkResult::advance();
        }
        found = true;
        return WalkResult::interrupt();
    });
    return !found;
}

bool VPTOCompressStreamFusion::isLoopCarriedCandidate(unsigned index, scf::ForOp& loop, unsigned& iterArgIndex)
{
    StreamMember& member = members[index];
    if (!member.position || !member.position->getBlock() || !member.position.getNext().hasOneUse()) {
        return false;
    }
    Operation* positionUser = *member.position->getUsers().begin();
    if (auto addPtr = dyn_cast<AddPtrOp>(positionUser)) {
        bool isNormalization = isZeroConstantValue(addPtr.getOffset()) && addPtr->hasOneUse();
        if (!isNormalization) {
            return false;
        }
        positionUser = *addPtr->getUsers().begin();
    }
    auto yield = dyn_cast<scf::YieldOp>(positionUser);
    if (!yield) {
        return false;
    }
    auto parentLoop = dyn_cast<scf::ForOp>(yield->getParentOp());
    if (!parentLoop || parentLoop.getBody()->getTerminator() != yield.getOperation()) {
        return false;
    }
    std::optional<unsigned> carriedIndex;
    for (unsigned argument = 0; argument < parentLoop.getNumRegionIterArgs(); ++argument) {
        Value yielded = stripZeroOffsetAddPtr(yield.getOperand(argument));
        if (yielded == member.position.getNext()) {
            carriedIndex = argument;
            break;
        }
    }
    if (!carriedIndex || !parentLoop.getResult(*carriedIndex).use_empty()) {
        return false;
    }
    BlockArgument carried = parentLoop.getBody()->getArgument(*carriedIndex + 1);
    Value chainBase = member.parts.front().getBase();
    auto baseAddPtr = chainBase.getDefiningOp<AddPtrOp>();
    Value basePointer = baseAddPtr ? stripZeroOffsetAddPtr(baseAddPtr.getPtr()) : chainBase;
    bool validBase =
        basePointer == carried && (!baseAddPtr || parentLoop.isDefinedOutsideOfLoop(baseAddPtr.getOffset()));
    if (!validBase || !hasOnlyStreamUses(carried, chainBase)) {
        return false;
    }
    if (!hasOnlyStreamWriters(parentLoop, member.headIndex)) {
        return false;
    }
    loop = parentLoop;
    iterArgIndex = *carriedIndex;
    return true;
}

/// Materializes the stream base at the loop entry: the store base is
/// loop-invariant, so only its carried position has to be replaced by the loop
/// init value.
static Value computeLoopEntryBase(StreamMember& tail, scf::ForOp loop, unsigned iterArgIndex, IRRewriter& rewriter)
{
    Value chainBase = tail.parts.front().getBase();
    auto baseAddPtr = chainBase.getDefiningOp<AddPtrOp>();
    rewriter.setInsertionPoint(loop);
    if (!baseAddPtr) {
        return {};
    }
    return rewriter
        .create<AddPtrOp>(
            loop.getLoc(), baseAddPtr.getResult().getType(), loop.getInitArgs()[iterArgIndex], baseAddPtr.getOffset())
        .getResult();
}

LogicalResult VPTOCompressStreamFusion::fuseLoopCarried(unsigned index, scf::ForOp loop, unsigned iterArgIndex)
{
    StreamMember& tail = members[index];
    StreamMember& head = members[tail.headIndex];
    Value initialBase = computeLoopEntryBase(tail, loop, iterArgIndex, rewriter);
    if (!initialBase) {
        return failure();
    }
    eraseLeadingSprclr(head.init);
    rewriter.setInsertionPoint(loop);
    rewriter.create<SprclrOp>(loop.getLoc(), rewriter.getStringAttr("AR"));
    Value initialAlign = rewriter.create<InitAlignOp>(loop.getLoc(), AlignType::get(rewriter.getContext()));
    unsigned originalResults = loop.getNumResults();
    if (tail.flush) {
        tail.flush.erase();
        tail.flush = {};
    }
    auto state = addLoopCarriedStreamState(
        loop, rewriter, initialBase, initialAlign, initialBase, tail.parts.back().getAlignOut());
    if (failed(state)) {
        return failure();
    }
    if (failed(rewireLoopCarried(state->loop, iterArgIndex))) {
        return failure();
    }
    rewriter.setInsertionPointAfter(state->loop);
    rewriter.create<VstarOp>(loop.getLoc(), state->loop.getResult(originalResults + 1), initialBase);
    // The loop already carries the flush; a second one for the dead position
    // would drain the UST twice.
    if (tail.position) {
        tail.position.erase();
        tail.position = {};
    }
    return success();
}

/// Rewires the in-loop parts of the fused stream onto the new loop arguments.
LogicalResult VPTOCompressStreamFusion::rewireLoopCarried(scf::ForOp newLoop, unsigned iterArgIndex)
{
    auto iterArgs = newLoop.getRegionIterArgs();
    if (iterArgs.size() < 2) {
        return failure();
    }
    Value baseArgument = iterArgs[iterArgs.size() - 2];
    Value alignArgument = iterArgs[iterArgs.size() - 1];
    if (!isa<PtrType>(baseArgument.getType()) || !isa<AlignType>(alignArgument.getType())) {
        return failure();
    }
    SmallVector<VsturOp> loopParts;
    newLoop.getBody()->walk([&](VsturOp part) { loopParts.push_back(part); });
    if (loopParts.empty()) {
        return failure();
    }
    // The loop-carried stream keeps AR live across iterations, so the
    // per-iteration start clear of the mechanical lowering has to go away.
    for (Operation* op = loopParts.front()->getPrevNode(); op; op = op->getPrevNode()) {
        if (auto sprclr = dyn_cast<SprclrOp>(op)) {
            if (sprclr.getSpr() == "AR") {
                rewriter.eraseOp(sprclr);
                break;
            }
            continue;
        }
        if (isa<VsqzOp, AddPtrOp>(op) || op->hasTrait<OpTrait::ConstantLike>()) {
            continue;
        }
        break;
    }
    loopParts.front().getAlignInMutable().set(alignArgument);
    for (VsturOp part : loopParts) {
        part.getBaseMutable().set(baseArgument);
    }
    if (auto yield = dyn_cast<scf::YieldOp>(newLoop.getBody()->getTerminator())) {
        rewriter.modifyOpInPlace(yield, [&]() { yield->setOperand(iterArgIndex, baseArgument); });
    }
    return success();
}

LogicalResult VPTOCompressStreamFusion::materialize(unsigned index)
{
    StreamMember& member = members[index];
    if (!member.position) {
        return success();
    }
    if (!member.position->getBlock() || member.position.use_empty()) {
        // A dead position still ends a stream: flush it, otherwise the stored
        // data stays in the unaligned store queue.
        if (member.position->getBlock() && !member.flush) {
            rewriter.setInsertionPoint(member.position);
            rewriter.create<VstarOp>(
                member.position.getLoc(), member.parts.back().getAlignOut(), member.parts.front().getBase());
        }
        eraseAndClear(member.position);
        return success();
    }
    if (!member.hasChainTotal) {
        return member.position.emitError()
               << "requires a statically known active-lane count to materialize the write "
                  "position of a non-store consumer; chain the store or compute the running "
                  "position in the caller";
    }
    Location loc = member.position.getLoc();
    Value base = member.parts.front().getBase();
    rewriter.setInsertionPoint(member.position);
    if (!member.flush) {
        rewriter.create<VstarOp>(loc, member.parts.back().getAlignOut(), base);
    }
    Value offset = rewriter.create<arith::ConstantIndexOp>(loc, member.chainTotal);
    Value next = rewriter.create<AddPtrOp>(loc, base.getType(), base, offset);
    rewriter.replaceOp(member.position, next);
    member.position = {};
    return success();
}

/// True when \p value traces back to a stream position through zero-offset
/// normalizations only.
static bool isStreamPositionNormalization(Value value)
{
    for (unsigned depth = 0; depth < mlir::pto::kValue8; ++depth) {
        auto addPtr = value.getDefiningOp<AddPtrOp>();
        if (!addPtr || !isZeroConstantValue(addPtr.getOffset())) {
            return false;
        }
        value = addPtr.getPtr();
        if (value.getDefiningOp<AlignNextOp>()) {
            return true;
        }
    }
    return false;
}

void VPTOCompressStreamFusion::foldZeroOffsetAddPtrs(Operation* scope)
{
    SmallVector<AddPtrOp> normalizations;
    scope->walk([&](AddPtrOp addPtr) {
        if (isZeroConstantValue(addPtr.getOffset()) && isStreamPositionNormalization(addPtr.getResult())) {
            normalizations.push_back(addPtr);
        }
    });
    for (AddPtrOp addPtr : normalizations) {
        rewriter.replaceOp(addPtr, addPtr.getPtr());
    }
}

LogicalResult VPTOCompressStreamFusion::eraseUnresolvedPositions(Operation* scope)
{
    SmallVector<AlignNextOp> leftovers;
    scope->walk([&](AlignNextOp position) { leftovers.push_back(position); });
    for (AlignNextOp position : leftovers) {
        if (!position.use_empty()) {
            return position.emitError() << "cannot resolve the write position of this store stream";
        }
        // A dead position still ends a stream: flush it so the stored data is
        // committed instead of staying in the unaligned store queue.
        if (auto lastPart = position.getAlign().getDefiningOp<VsturOp>()) {
            rewriter.setInsertionPoint(position);
            rewriter.create<VstarOp>(position.getLoc(), position.getAlign(), position.getBase());
            (void)lastPart;
        }
        position.erase();
    }
    SmallVector<InitAlignOp> deadInits;
    scope->walk([&](InitAlignOp init) {
        if (init->use_empty()) {
            deadInits.push_back(init);
        }
    });
    for (InitAlignOp init : deadInits) {
        init.erase();
    }
    return success();
}

LogicalResult VPTOCompressStreamFusion::run(Operation* scope)
{
    foldZeroOffsetAddPtrs(scope);
    collect(scope);
    linkChains();
    for (unsigned index = 0; index < members.size(); ++index) {
        scf::ForOp loop;
        unsigned iterArgIndex = 0;
        if (!isLoopCarriedCandidate(index, loop, iterArgIndex)) {
            continue;
        }
        if (failed(fuseLoopCarried(index, loop, iterArgIndex))) {
            return failure();
        }
    }
    for (unsigned index = 0; index < members.size(); ++index) {
        if (failed(materialize(index))) {
            return failure();
        }
    }
    if (failed(eraseUnresolvedPositions(scope))) {
        return failure();
    }
    ensureStreamStartSprclr(scope, rewriter);
    return success();
}

} // namespace

namespace mlir::pto {

LogicalResult runVPTOCompressStreamFusion(Operation* scope)
{
    IRRewriter rewriter(scope->getContext());
    VPTOCompressStreamFusion fusion(rewriter);
    return fusion.run(scope);
}

} // namespace mlir::pto