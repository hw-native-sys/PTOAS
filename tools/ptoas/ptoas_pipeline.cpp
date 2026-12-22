// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
//===--- ptoas_pipeline.cpp ---------------------------------------------------------===//
// PTOAS pipeline construction: arch resolution, build-level validation,
// auto-sync/frontend passes, VPTO/EmitC backend pipelines, and the
// compilePTOASModule entry.
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/CVVF.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/JSON.h"
#include "PTO/Support/CodeConstants.h"
#include "ptoas_internal.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/IR/Ccu.h"
#include "llvm/ADT/DenseSet.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "PTO/Transforms/VPTOBridgeTokens.h"
#include "PTO/Transforms/VMIFastmathState.h"
#include "PTO/Transforms/VMILayoutPlanner.h"
#include "PTO/Transforms/VMILoadSafety.h"

#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"

using namespace mlir;
using namespace pto;

namespace {
static Attribute cvCANNIdentity(MLIRContext* ctx, const pto::CANNVersion& version)
{
    return Builder(ctx).getI64ArrayAttr({version.major, version.minor, version.patch, version.beta});
}

static llvm::cl::opt<bool> applySingleCorePipeline(
    "apply-single-core-pipeline", llvm::cl::desc("Materialize a bounded pure Cube/Vector multibuffer plan"),
    llvm::cl::init(false));

static llvm::cl::opt<bool> cvPrepareVF(
    "cv-prepare-vf", llvm::cl::desc("Prepare address-parameterized VF before CV scheduling and memory planning"),
    llvm::cl::init(false));
static llvm::cl::opt<bool> cvApplyVF(
    "cv-apply-vf", llvm::cl::desc("Apply a prepared CV candidate with native memory planning and synchronization"),
    llvm::cl::init(false));
static llvm::cl::opt<bool> cvAnalyzeSchedule(
    "cv-analyze-schedule", llvm::cl::desc("Analyze candidate order and minimum slots without physical binding"),
    llvm::cl::init(false));
static llvm::cl::opt<bool> cvTestWithoutVecScopeMemBar(
    "cv-test-without-vecscope-mem-bar", llvm::cl::Hidden,
    llvm::cl::desc("Allow a CV apply experiment without automatic intra-VF memory barriers"), llvm::cl::init(false));
static llvm::cl::opt<std::string> cvFeedbackPath(
    "cv-feedback", llvm::cl::desc("Write same-compilation CV memory and validation feedback"), llvm::cl::init(""));
static llvm::cl::opt<bool> cvDrainBeforeFree(
    "cv-drain-before-free",
    llvm::cl::desc("Drain outer core pipes before borrowed-entry release and return (bounded CV validation)"),
    llvm::cl::init(false));
static llvm::cl::opt<bool> cvDrainVFCalls(
    "cv-drain-vf-calls",
    llvm::cl::desc(
        "Retain conservative PIPE_ALL drains after each prepared VF call; "
        "false is an opt-in static-CV experiment requiring final access validation"),
    llvm::cl::init(true));

static std::string cvPreparedContentDigest(ModuleOp module)
{
    OwningOpRef<ModuleOp> copy = cast<ModuleOp>(module->clone());
    (*copy)->removeAttr("pto.cv.prepared_digest");
    copy->walk([](Operation* op) {
        // Only optimization controls may change between prepare and apply. Buffer
        // identities, types, VF bodies, loops and target information stay bound.
        for (StringRef name :
             {"pto.cv_preload_count", "pto.pipeline.multi_buffer_count", "pto.costmodel.plan_id",
              "pto.costmodel.status"})
            op->removeAttr(name);
    });
    std::string text;
    llvm::raw_string_ostream os(text);
    copy->print(os);
    os.flush();
    return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)), true);
}

/// Materialize the implicit no-inline semantics of `pto.simt_entry` using the
/// standard Func dialect attribute understood by MLIR's public inliner
/// extension and by later LLVM lowering.
struct ApplySIMTEntryNoInlinePass final : public PassWrapper<ApplySIMTEntryNoInlinePass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ApplySIMTEntryNoInlinePass)

    void runOnOperation() final
    {
        for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
            if (func->hasAttr(pto::kPTOSimtEntryAttrName)) {
                func->setAttr("no_inline", UnitAttr::get(func.getContext()));
            }
        }
    }
};

/// LLVM 21 runs the EmitC expression patterns without the greedy driver's
/// generic operation folding. LLVM 19 cannot disable that folding, which can
/// erase an expression while the EmitC pattern is rewriting it. Apply the
/// same EmitC rewrite directly so PTOAS retains LLVM 21 expression semantics.
///
/// LLVM 19's C++ emitter also loses the enclosing precedence after it adds
/// parentheses around a nested expression. Keep conditional expressions as
/// explicit temporaries when another C expression consumes them so a ternary
/// can never be flattened into an arithmetic expression with changed meaning.
struct FormEmitCExpressionsCompatPass final
    : public PassWrapper<FormEmitCExpressionsCompatPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormEmitCExpressionsCompatPass)

    static bool containsConditionalOperator(emitc::ExpressionOp expression)
    {
        for (Operation& op : expression.getBody()->without_terminator()) {
            if (isa<emitc::ConditionalOp>(op)) {
                return true;
            }
        }
        return false;
    }

    /// Precedence of an EmitC comparison. Equality binds looser than the
    /// relational predicates in C++, so the predicate decides the level.
    static std::optional<int> cmpOperatorPrecedence(emitc::CmpPredicate predicate)
    {
        switch (predicate) {
            case emitc::CmpPredicate::eq:
            case emitc::CmpPredicate::ne:
                return mlir::pto::kValue8;
            case emitc::CmpPredicate::lt:
            case emitc::CmpPredicate::le:
            case emitc::CmpPredicate::gt:
            case emitc::CmpPredicate::ge:
                return mlir::pto::kValue9;
            case emitc::CmpPredicate::three_way:
                return mlir::pto::kValue10;
        }
        return std::nullopt;
    }

    /// C++ operator precedence of the operator an EmitC op prints, mirroring
    /// `getOperatorPrecedence` in
    /// llvm-project/mlir/lib/Target/Cpp/TranslateToCpp.cpp (LLVM 19). Only the
    /// relative order matters: a monotone renumbering keeps every comparison
    /// below valid. `std::nullopt` means "unknown to this table"; callers must
    /// then take the conservative path.
    static std::optional<int> cppOperatorPrecedence(Operation* op)
    {
        if (!op) {
            return std::nullopt;
        }
        if (isa<emitc::ConditionalOp>(op)) {
            return mlir::pto::kValue2;
        }
        if (isa<emitc::LogicalOrOp>(op)) {
            return mlir::pto::kValue3;
        }
        if (isa<emitc::LogicalAndOp>(op)) {
            return mlir::pto::kValue4;
        }
        if (isa<emitc::BitwiseOrOp>(op)) {
            return mlir::pto::kValue5;
        }
        if (isa<emitc::BitwiseXorOp>(op)) {
            return mlir::pto::kValue6;
        }
        if (isa<emitc::BitwiseAndOp>(op)) {
            return mlir::pto::kValue7;
        }
        if (auto cmp = dyn_cast<emitc::CmpOp>(op)) {
            return cmpOperatorPrecedence(cmp.getPredicate());
        }
        if (isa<emitc::BitwiseLeftShiftOp, emitc::BitwiseRightShiftOp>(op)) {
            return mlir::pto::kValue11;
        }
        if (isa<emitc::AddOp, emitc::SubOp>(op)) {
            return mlir::pto::kValue12;
        }
        if (isa<emitc::MulOp, emitc::DivOp, emitc::RemOp>(op)) {
            return mlir::pto::kValue13;
        }
        if (isa<emitc::UnaryMinusOp, emitc::UnaryPlusOp, emitc::LogicalNotOp, emitc::BitwiseNotOp, emitc::CastOp,
                emitc::ApplyOp>(op)) {
            return mlir::pto::kValue15;
        }
        if (isa<emitc::CallOp, emitc::CallOpaqueOp>(op)) {
            return mlir::pto::kValue16;
        }
        return std::nullopt;
    }

    // Whether inlining `producer` as an operand of `consumer` would hand the
    // LLVM 19 C++ emitter an expression it groups incorrectly.
    // `CppEmitter::emitOperand` parenthesizes a sub-expression whose precedence
    // is <= the enclosing context (TranslateToCpp.cpp:1334), but then pushes the
    // *lowest* possible precedence for it (:1337) instead of its own. Everything
    // printed inside those parentheses therefore believes it binds tighter than
    // its parent and can silently regroup the emitted C++ expression.
    // LLVM 21 fixed the emitter by pushing the operand's own precedence
    // unconditionally (:1536). We cannot patch the external LLVM build, so keep
    // such producers out of the merged expression body instead: a named value
    // needs no parentheses and the broken precedence path is never taken. The
    // temporaries are plain SSA values (not volatile), so the downstream C++
    // compiler still optimizes them.
    static bool wouldLoseParentheses(emitc::ExpressionOp producer, Operation& consumer)
    {
        // Pre-existing guard for ternaries; also covers the case where the ternary
        // is nested rather than being the producer root.
        if (containsConditionalOperator(producer)) {
            return true;
        }

        // Call operands are comma-delimited, not operator operands: the emitter
        // pushes the lowest precedence for them in both versions, which is correct
        // there, so nothing can be lost.
        if (isa<emitc::CallOp, emitc::CallOpaqueOp>(&consumer)) {
            return false;
        }

        std::optional<int> rootPrecedence = cppOperatorPrecedence(producer.getRootOp());
        std::optional<int> consumerPrecedence = cppOperatorPrecedence(&consumer);
        if (!rootPrecedence || !consumerPrecedence) {
            // Unknown operator: keep the merge from happening rather than guess.
            return true;
        }

        // The emitter only parenthesizes the producer when its precedence does not
        // exceed the consumer's; otherwise the precedence stack stays correct and
        // the tree is printed faithfully.
        if (*rootPrecedence > *consumerPrecedence) {
            return false;
        }

        // Inside those parentheses the context degenerates to 0, so every direct
        // operand of the producer root is printed without parentheses. If any of
        // them is a body node that would have needed them, the merge must not
        // happen. Deeper nodes are unaffected (their own context is the precedence
        // of the node that consumes them) and were already checked when they were
        // inlined one level down.
        //
        // An operand with *equal* precedence only needs parentheses when it is not
        // the leftmost one: C++ is left-associative, so `(a + b) - c` prints as
        // `a + b - c` with the same grouping, while `a - (b - c)` does not. Keeping
        // left operands inline is what keeps ordinary `+`/`&` chains unchanged.
        for (auto [index, operand] : llvm::enumerate(producer.getRootOp()->getOperands())) {
            Operation* definition = operand.getDefiningOp();
            if (!definition) {
                continue; // block argument or constant
            }
            emitc::ExpressionOp parent = definition->getParentOfType<emitc::ExpressionOp>();
            if (!parent || parent.getOperation() != producer.getOperation()) {
                continue; // lives in a different expression
            }
            std::optional<int> operandPrecedence = cppOperatorPrecedence(definition);
            if (!operandPrecedence) {
                return true; // unknown operator inside the body
            }
            if (*operandPrecedence < *rootPrecedence || (*operandPrecedence == *rootPrecedence && index != 0)) {
                return true;
            }
        }
        return false;
    }

    static LogicalResult foldExpression(emitc::ExpressionOp expression, IRRewriter& rewriter, bool& changed)
    {
        for (Operation& op : llvm::make_early_inc_range(expression.getBody()->without_terminator())) {
            auto apply = dyn_cast<emitc::ApplyOp>(op);
            const bool isAddressOf = apply && apply.getApplicableOperator() == "&";
            if (isAddressOf) {
                continue;
            }

            for (OpOperand& operand : llvm::make_early_inc_range(op.getOpOperands())) {
                auto producer = operand.get().getDefiningOp<emitc::ExpressionOp>();
                if (!producer || !producer.getResult().hasOneUse() || producer.hasSideEffects()) {
                    continue;
                }

                if (producer.getDoNotInline()) {
                    continue;
                }

                if (wouldLoseParentheses(producer, op)) {
                    producer.setDoNotInline(true);
                    changed = true;
                    continue;
                }

                rewriter.setInsertionPoint(&op);
                IRMapping mapper;
                for (Operation& toClone : producer.getBody()->without_terminator()) {
                    Operation* clone = rewriter.clone(toClone, mapper);
                    mapper.map(&toClone, clone);
                }

                Operation* clonedRoot = mapper.lookup(producer.getRootOp());
                if (!clonedRoot || clonedRoot->getNumResults() != 1) {
                    return producer.emitError("expected a cloned single-result EmitC expression root");
                }
                rewriter.replaceOp(producer, clonedRoot->getResults());
                changed = true;
            }
        }
        return success();
    }

    void runOnOperation() final
    {
        ModuleOp module = getOperation();
        OpBuilder builder(&getContext());
        module.walk([&builder](Operation* op) {
            const bool isTopLevelSingleResultExpression = op->hasTrait<OpTrait::emitc::CExpression>() &&
                                                          !op->getParentOfType<emitc::ExpressionOp>() &&
                                                          op->getNumResults() == 1;
            if (isTopLevelSingleResultExpression) {
                emitc::createExpression(op, builder);
            }
        });

        IRRewriter rewriter(&getContext());
        bool changed;
        do {
            changed = false;
            auto foldExpressionBody = [&changed, &rewriter](emitc::ExpressionOp expression) {
                return failed(foldExpression(expression, rewriter, changed)) ? WalkResult::interrupt() :
                                                                               WalkResult::advance();
            };
            WalkResult result = module.walk<WalkOrder::PostOrder>(foldExpressionBody);
            if (result.wasInterrupted()) {
                signalPassFailure();
                return;
            }
        } while (changed);
    }
};

static std::string normalizeArch(llvm::StringRef arch)
{
    std::string normalized = arch.str();
    for (char& c : normalized) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return normalized;
}

static bool isA2A3Arch(llvm::StringRef arch)
{
    std::string normalized = normalizeArch(arch);
    return normalized == "a2" || normalized == "a3";
}

static bool isSupportedPTOASTargetArch(llvm::StringRef arch)
{
    std::string normalized = normalizeArch(arch);
    return normalized == "a2" || normalized == "a3" || normalized == "a5";
}

static std::optional<std::string> getModuleTargetArchAttr(ModuleOp module)
{
    auto attr = module->getAttrOfType<mlir::StringAttr>("pto.target_arch");
    if (!attr) {
        return std::nullopt;
    }
    std::string arch = normalizeArch(attr.getValue());
    if (!isSupportedPTOASTargetArch(arch)) {
        return std::nullopt;
    }
    return arch;
}

static std::string resolveEffectiveTargetArch(ModuleOp module, llvm::StringRef fallbackArch)
{
    if (std::optional<std::string> arch = getModuleTargetArchAttr(module)) {
        return *arch;
    }

    std::optional<std::string> childArch;
    for (ModuleOp child : module.getOps<ModuleOp>()) {
        std::optional<std::string> arch = getModuleTargetArchAttr(child);
        if (!arch) {
            continue;
        }
        if (!childArch) {
            childArch = std::move(arch);
            continue;
        }
        if (*childArch != *arch) {
            return normalizeArch(fallbackArch);
        }
    }
    if (childArch) {
        return *childArch;
    }

    std::string fallback = normalizeArch(fallbackArch);
    if (!isSupportedPTOASTargetArch(fallback)) {
        return "a3";
    }
    return fallback;
}
} // namespace

static LogicalResult applyConfiguredPassManagerCLOptions(
    PassManager& pm, llvm::StringRef pipelineName, llvm::raw_ostream& diagOS = llvm::errs())
{
    if (succeeded(mlir::applyPassManagerCLOptions(pm))) {
        return success();
    }
    diagOS << "Error: failed to apply MLIR pass manager command-line options for " << pipelineName << ".\n";
    return failure();
}

struct EmitCFunctionOrder {
    SmallVector<emitc::FuncOp> declarations;
    SmallVector<emitc::FuncOp> definitions;
    llvm::DenseMap<StringAttr, emitc::FuncOp> definitionsByName;
    llvm::DenseMap<Operation*, unsigned> indegree;
    llvm::DenseMap<Operation*, SmallVector<Operation*>> outgoing;
};

static void collectEmitCFunctions(ModuleOp module, EmitCFunctionOrder& order)
{
    for (auto func : module.getOps<emitc::FuncOp>()) {
        if (func.isDeclaration()) {
            order.declarations.push_back(func);
            continue;
        }
        order.definitions.push_back(func);
        order.definitionsByName[func.getSymNameAttr()] = func;
        order.indegree[func.getOperation()] = 0;
    }
}

static LogicalResult buildEmitCFunctionCallGraph(EmitCFunctionOrder& order)
{
    for (auto caller : order.definitions) {
        Operation* callerOp = caller.getOperation();
        llvm::SmallPtrSet<Operation*, kSeenCalleeInlineCapacity> seenCallees;
        bool hasCycle = false;
        caller.walk([&callerOp, &order, &seenCallees, &hasCycle](emitc::CallOp call) {
            auto calleeAttr = call.getCalleeAttr();
            if (!calleeAttr) {
                return;
            }
            auto it = order.definitionsByName.find(calleeAttr.getLeafReference());
            if (it == order.definitionsByName.end()) {
                return;
            }
            Operation* calleeOp = it->second.getOperation();
            if (calleeOp == callerOp) {
                hasCycle = true;
                return;
            }
            if (!seenCallees.insert(calleeOp).second) {
                return;
            }
            order.outgoing[calleeOp].push_back(callerOp);
            ++order.indegree[callerOp];
        });
        if (hasCycle) {
            return caller.emitOpError() << "recursive function calls are not supported for EmitC C++ "
                                           "emission";
        }
    }
    return success();
}

static LogicalResult sortEmitCFunctionDefinitions(
    ModuleOp module, const EmitCFunctionOrder& order, SmallVectorImpl<emitc::FuncOp>& sortedDefinitions)
{
    llvm::DenseMap<Operation*, unsigned> remaining = order.indegree;
    SmallVector<Operation*> ready;
    for (auto func : order.definitions) {
        if (remaining[func.getOperation()] == 0) {
            ready.push_back(func.getOperation());
        }
    }

    while (!ready.empty()) {
        Operation* next = ready.front();
        ready.erase(ready.begin());
        sortedDefinitions.push_back(cast<emitc::FuncOp>(next));
        auto outgoingIt = order.outgoing.find(next);
        if (outgoingIt == order.outgoing.end()) {
            continue;
        }
        for (Operation* user : outgoingIt->second) {
            unsigned& userIndegree = remaining[user];
            if (--userIndegree == 0) {
                ready.push_back(user);
            }
        }
    }

    const bool hasSortedAllDefinitions = sortedDefinitions.size() == order.definitions.size();
    if (hasSortedAllDefinitions) {
        return success();
    }
    return module.emitError() << "cyclic function call graph is not supported for EmitC C++ emission";
}

static void moveEmitCFunctionsToOrder(ModuleOp module, ArrayRef<emitc::FuncOp> desiredOrder)
{
    Block& body = module.getBodyRegion().front();
    Operation* anchor = nullptr;
    for (Operation& op : body.getOperations()) {
        if (isa<emitc::FuncOp>(op)) {
            anchor = &op;
            break;
        }
    }
    if (!anchor) {
        return;
    }

    auto advanceAnchor = [&anchor]() {
        while (anchor) {
            anchor = anchor->getNextNode();
            if (!anchor || isa<emitc::FuncOp>(anchor)) {
                break;
            }
        }
    };
    for (emitc::FuncOp func : desiredOrder) {
        if (func.getOperation() == anchor) {
            advanceAnchor();
            continue;
        }
        if (anchor) {
            func->moveBefore(anchor);
        } else {
            func->moveBefore(&body, body.end());
        }
    }
}

static LogicalResult reorderEmitCFunctions(ModuleOp module)
{
    EmitCFunctionOrder order;
    collectEmitCFunctions(module, order);
    if (failed(buildEmitCFunctionCallGraph(order))) {
        return failure();
    }
    SmallVector<emitc::FuncOp> sortedDefinitions;
    if (failed(sortEmitCFunctionDefinitions(module, order, sortedDefinitions))) {
        return failure();
    }
    const bool onlyOneDefinition = order.definitions.size() <= 1;
    const bool noReorderingNeeded = order.declarations.empty() && onlyOneDefinition;
    if (noReorderingNeeded) {
        return success();
    }

    SmallVector<emitc::FuncOp> desiredOrder;
    desiredOrder.append(order.declarations.begin(), order.declarations.end());
    desiredOrder.append(sortedDefinitions.begin(), sortedDefinitions.end());
    moveEmitCFunctionsToOrder(module, desiredOrder);
    return success();
}

// --------------------------------------------------------------------------
// Command Line Options

enum class PTOBuildLevel {
    Level1,
    Level2,
    Level3,
};

static PTOBuildLevel defaultBuildLevel() { return PTOBuildLevel::Level2; }

static bool parseBuildLevel(llvm::StringRef levelStr, PTOBuildLevel& out)
{
    std::string s = levelStr.str();
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "level1") {
        out = PTOBuildLevel::Level1;
        return true;
    }
    if (s == "level2") {
        out = PTOBuildLevel::Level2;
        return true;
    }
    if (s == "level3") {
        out = PTOBuildLevel::Level3;
        return true;
    }
    return false;
}

struct ReserveBufferMemSpec {
    uint64_t capacityBytes = 0;
    uint64_t alignmentBytes = 1;
};

static ReserveBufferMemSpec getReserveBufferMemSpec(PTOArch arch, AddressSpace space)
{
    switch (space) {
        case AddressSpace::VEC:
            return {arch == PTOArch::A5 ? 253952uLL : 196608uLL, 256};
        case AddressSpace::MAT:
            return {524288uLL, 256};
        case AddressSpace::LEFT:
        case AddressSpace::RIGHT:
        case AddressSpace::ACC:
        case AddressSpace::BIAS:
        case AddressSpace::SCALING:
        case AddressSpace::GM:
        case AddressSpace::Zero:
            break;
    }
    return {};
}

static LogicalResult validateReserveBufferBase(pto::ReserveBufferOp op, PTOArch arch)
{
    auto baseAttr = op.getBaseAttr();
    if (!baseAttr) {
        return op.emitError("expects explicit 'base'");
    }

    int64_t signedBase = baseAttr.getInt();
    if (signedBase < 0) {
        return op.emitError("expects 'base' to be non-negative when present");
    }

    ReserveBufferMemSpec spec = getReserveBufferMemSpec(arch, op.getLocation().getAddressSpace());
    uint64_t base = static_cast<uint64_t>(signedBase);
    if (base % spec.alignmentBytes != 0) {
        return op.emitError("expects 'base' to be aligned to ")
               << spec.alignmentBytes << " bytes for " << stringifyEnum(op.getLocation().getAddressSpace());
    }

    uint64_t size = static_cast<uint64_t>(op.getSize());
    if (base > spec.capacityBytes || size > spec.capacityBytes - base) {
        return op.emitError("reserved range exceeds ")
               << stringifyEnum(op.getLocation().getAddressSpace()) << " capacity: base " << base << " + size " << size
               << " > " << spec.capacityBytes << " bytes";
    }

    return success();
}

static bool validateReserveBufferLevelRules(ModuleOp module, PTOBuildLevel level)
{
    bool failed = false;
    PTOArch arch = getTargetArch(module);
    module.walk([&arch, level, &failed](pto::ReserveBufferOp op) {
        if (level != PTOBuildLevel::Level3) {
            if (op.getAutoAlloc()) {
                if (op.getBaseAttr()) {
                    op.emitError(
                        "unexpected 'base' on auto reserve_buffer: "
                        "level1/level2 assign it in pto-plan-memory");
                    failed = true;
                }
                return;
            }

            if (op.getBaseAttr()) {
                (void)validateReserveBufferBase(op, arch);
            }
            op.emitError(
                "pto.reserve_buffer with explicit 'base' (auto = false) is "
                "not supported when --pto-level=level1 or level2; use "
                "--pto-level=level3 or set auto = true");
            failed = true;
            return;
        }

        if (op.getAutoAlloc() || !op.getBaseAttr()) {
            op.emitError(
                "pto.reserve_buffer requires 'auto = false' and explicit "
                "'base' when --pto-level=level3");
            failed = true;
            return;
        }

        if (mlir::failed(validateReserveBufferBase(op, arch))) {
            failed = true;
        }
    });
    return !failed;
}

static constexpr llvm::StringLiteral kAutoSyncTailPolicyBarrierAll = "barrier_all";
static constexpr llvm::StringLiteral kAutoSyncTailPolicyMte3ToSEvent0 = "setwait_mte3_to_s_event0";

static bool parseAutoSyncTailHint(llvm::StringRef hintStr, std::string& normalized)
{
    std::string s = hintStr.str();
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "barrier-all" || s == "barrier_all" || s == "default") {
        normalized = kAutoSyncTailPolicyBarrierAll.str();
        return true;
    }
    if (s == "mte3-to-s-event0" || s == "mte3_to_s_event0" || s == "setwait-mte3-to-s-event0" ||
        s == "setwait_mte3_to_s_event0") {
        normalized = kAutoSyncTailPolicyMte3ToSEvent0.str();
        return true;
    }
    return false;
}

static LogicalResult emitSharedPreBackendSeamIR(ModuleOp module, llvm::StringRef outputPath)
{
    if (outputPath.empty()) {
        return success();
    }

    if (outputPath == "-") {
        module->print(llvm::outs());
        llvm::outs() << "\n";
        llvm::outs().flush();
        return success();
    }

    std::error_code ec;
    llvm::ToolOutputFile outputFile(outputPath, ec, llvm::sys::fs::OF_None);
    if (ec) {
        llvm::errs() << "Error: failed to open seam IR file '" << outputPath << "': " << ec.message() << "\n";
        return failure();
    }

    module->print(outputFile.os());
    outputFile.os() << "\n";
    outputFile.keep();
    return success();
}

static void printSharedPreBackendSeamIR(ModuleOp module)
{
    module->print(llvm::errs());
    llvm::errs() << "\n";
}

static bool hasUnexpandedTileOps(ModuleOp module)
{
    bool found = false;
    module.walk([&found](Operation* op) {
        if (found) {
            return;
        }
        if (isa<pto::OpPipeInterface>(op)) {
            found = true;
            return;
        }

        // A pure PTODSL tileop can contain only low-level compute plus a SIMT
        // launch, so it has no high-level TileOp interface to trigger this path.
        // It still needs tile-handle materialization, backend-helper inlining, and
        // tile_buf_addr folding before VPTO emission.
        if (auto func = dyn_cast<func::FuncOp>(op); func && func->hasAttr("pto.tileop.helper")) {
            found = true;
        }
    });
    return found;
}

namespace {
struct NarrowUnusedMultiResultProvenancePass
    : public PassWrapper<NarrowUnusedMultiResultProvenancePass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NarrowUnusedMultiResultProvenancePass)

    void runOnOperation() override { narrowUnusedMultiResultProvenanceLocs(getOperation()); }
};
} // namespace

static std::unique_ptr<Pass> createNarrowUnusedMultiResultProvenancePass()
{
    return std::make_unique<NarrowUnusedMultiResultProvenancePass>();
}

namespace {
static SmallVector<func::FuncOp> collectSharedPipelineFunctions(ModuleOp module)
{
    SmallVector<func::FuncOp> functions;
    // Object compilation promotes backend children to top-level compile units.
    // Preserve recursive traversal only for user-visible IR modes, which retain
    // the authored container shape for debugging.
    if (emitMlirIR) {
        module.walk([&functions](func::FuncOp funcOp) { functions.push_back(funcOp); });
    } else {
        llvm::append_range(functions, module.getOps<func::FuncOp>());
    }
    return functions;
}

struct SerialAutoSyncPass : public PassWrapper<SerialAutoSyncPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SerialAutoSyncPass)

    explicit SerialAutoSyncPass(std::unique_ptr<Pass> syncPass)
        : functionPM(func::FuncOp::getOperationName())
    {
        functionPM.addPass(std::move(syncPass));
    }

    void runOnOperation() override
    {
        for (func::FuncOp funcOp : collectSharedPipelineFunctions(getOperation())) {
            if (failed(runPipeline(functionPM, funcOp))) {
                signalPassFailure();
                return;
            }
        }
    }

private:
    OpPassManager functionPM;
};

} // namespace

namespace {
struct SerialFrontendPipeLoweringPass : public PassWrapper<SerialFrontendPipeLoweringPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SerialFrontendPipeLoweringPass)

    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<func::FuncDialect, pto::PTODialect>();
    }

    void runOnOperation() override
    {
        OpPassManager functionPM(func::FuncOp::getOperationName());
        functionPM.addPass(pto::createPTOAssignDefaultFrontendPipeIdPass());
        functionPM.addPass(pto::createPTOLowerFrontendPipeOpsPass());

        // Lower peer-connected frontend pipe operations in a stable order. Cross-
        // function contracts were checked at module scope before normalization;
        // function-local verification must not traverse sibling function bodies.
        for (func::FuncOp funcOp : collectSharedPipelineFunctions(getOperation())) {
            if (failed(runPipeline(functionPM, funcOp))) {
                signalPassFailure();
                return;
            }
        }
    }
};
} // namespace

static std::unique_ptr<Pass> createSerialFrontendPipeLoweringPass()
{
    return std::make_unique<SerialFrontendPipeLoweringPass>();
}

static bool shouldDeclareVariablesAtTop(ModuleOp module)
{
    auto hasMultiBlockFunc = [](auto func) { return func.getBlocks().size() > 1; };
    return llvm::any_of(module.getOps<func::FuncOp>(), hasMultiBlockFunc) ||
           llvm::any_of(module.getOps<emitc::FuncOp>(), hasMultiBlockFunc);
}

static void appendVMISemanticPipeline(OpPassManager& pm, pto::VMILoadSafetyPolicy loadSafety);

static FailureOr<pto::VMILoadSafetyPolicy> getConfiguredVmiLoadSafetyPolicy()
{
    std::optional<pto::VMILoadSafetyPolicy> policy = pto::parseVMILoadSafetyPolicy(vmiLoadSafety);
    if (!policy) {
        llvm::errs() << "Error: invalid --vmi-load-safety value \"" << vmiLoadSafety
                     << "\"; expected \"policy\", \"warn\" or \"error\".\n";
        return failure();
    }
    return *policy;
}

static VPTOSchedulerCLIMode getEffectiveVPTOSchedulerMode(llvm::StringRef arch)
{
    if (vptoSchedulerMode.getNumOccurrences() == 0) {
        return arch == "a5" ? VPTOSchedulerCLIMode::On : VPTOSchedulerCLIMode::Off;
    }
    return vptoSchedulerMode;
}

static bool getEffectiveVPTOSchedulerRematerialization(llvm::StringRef arch, VPTOSchedulerCLIMode schedulerMode)
{
    if (vptoSchedulerRemat.getNumOccurrences() == 0) {
        return arch == "a5" && schedulerMode == VPTOSchedulerCLIMode::On;
    }
    return vptoSchedulerRemat;
}

static void addPersistentFragmentLowering(OpPassManager& kernelModulePM)
{
    // Persistent fragment loops must be fully unrolled before fragment
    // analysis/materialization; promote them ahead of the unroll pass.
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOPromotePersistentFragmentLoopsPass());
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOUnrollLoopsPass());
    kernelModulePM.addPass(createSCCPPass());
    kernelModulePM.addPass(createCanonicalizerPass());
    kernelModulePM.addPass(createCSEPass());
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOAnalyzeSIMTPersistentFragmentPass());
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOMaterializeSIMTPersistentFragmentPass());
    kernelModulePM.addPass(pto::createPTOOutlineSIMTSectionsPass());
}

static void prepareVPTOForEmission(PassManager& pm, VPTOSchedulerCLIMode schedulerMode, bool rematerialize)
{
    auto& kernelModulePM = pm.nest<ModuleOp>();
    // VPTO LLVM emission lowers pto.barrier to the backend barrier intrinsic.
    // A5 does not support a standalone PIPE_V barrier; vector barriers are either
    // unnecessary or must be removed before LLVM emission. Upper-level
    // programming frameworks may still produce pto.barrier(PIPE_V) from generic
    // storage-sync constructs, so run sync-to-pipe legalization here and let the
    // backend checks catch any illegal barrier that still leaks through.
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createLoweringSyncToPipePass());
    addPersistentFragmentLowering(kernelModulePM);
    // VMIPAT fragments can introduce generic PTO scalar address arithmetic.
    // Normalize it before address analysis and post-update optimization, which
    // consume arith operations just as the former C++ VMI lowering produced.
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOLowerGenericOpsPass());
    kernelModulePM.addPass(pto::createVPTOPtrNormalizePass());
    kernelModulePM.addPass(pto::createVPTOPtrCastCleanupPass());
    kernelModulePM.addPass(pto::createVPTOOptimizeVcvtPass());
    kernelModulePM.addPass(pto::createVPTOMaskSimplifyPass());
    kernelModulePM.addPass(createReconcileUnrealizedCastsPass());
    kernelModulePM.addNestedPass<func::FuncOp>(createVPTOExpandWrapperOpsPass());
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOInferVPTOVecScopePass());
    // Insert after vecscope inference and before scheduling.
    if (enableVecScopeMemBar) {
        if (cvApplyVF)
            kernelModulePM.addPass(pto::createCVInsertVecScopeMemBarPass());
        else
            kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOInsertVecScopeMemBarPass());
    }
    if (enableVecScopeMemBarAll) {
        kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOInsertVecScopeMemBarAllPass());
    }
    if (enableSoftPostUpdate) {
        kernelModulePM.addPass(pto::createVPTOSoftPostUpdatePass());
    }
    // Hoist loop-invariant guarded address chains out of scf.if regions before
    // the generic LICM (which only inspects top-level loop-body operations).
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createVPTOGuardedLICMPass());
    kernelModulePM.addPass(createLoopInvariantCodeMotionPass());
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTONarrowVPTOLoopCountersPass());
    kernelModulePM.addPass(createCanonicalizerPass());
    kernelModulePM.addPass(createCSEPass());
    // SoftOps are materialized only after all VPTO optimization and layout
    // decisions.  The materializer creates a temporary func.call; inline it
    // immediately so the final legality check sees the actual VPTO sequence.
    kernelModulePM.addPass(pto::createPTOExpandSoftLibPass());
    kernelModulePM.addPass(pto::createPTOInlineLibCallPass());
    kernelModulePM.addPass(createCanonicalizerPass());
    kernelModulePM.addPass(createCSEPass());
    // Tile and soft-library expansion may introduce generic scalar PTO ops.
    // Lower them before final VPTO scheduling and legality validation.
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createPTOLowerGenericOpsPass());
    auto& expandedChildModulePM = kernelModulePM.nest<ModuleOp>();
    expandedChildModulePM.addNestedPass<func::FuncOp>(pto::createPTOLowerGenericOpsPass());
    // Reconstruct the optimized reduction tree before scheduling so the
    // scheduler sees the final MI instruction set and dependencies.
    kernelModulePM.addPass(pto::createVPTOCombineReductionsPass());
    kernelModulePM.addPass(createCSEPass());
    // Materialize the minimal CTRL accesses before scheduling: a surviving
    // ctrl_state_guard is region-bearing and would make every guarded raw MAD
    // a scheduling boundary, splitting cube loop bodies and blocking the
    // MTE/MAD interleave the scheduler exists to find.
    kernelModulePM.addNestedPass<func::FuncOp>(pto::createVPTOOptimizeCtrlStatePass());
    if (schedulerMode != VPTOSchedulerCLIMode::Off) {
        pto::VPTOSchedulerOptions schedulerOptions;
        schedulerOptions.mode = schedulerMode == VPTOSchedulerCLIMode::Analyze ? "analyze" : "on";
        schedulerOptions.trace = vptoSchedulerTrace;
        schedulerOptions.rematerialize = rematerialize;
        kernelModulePM.addPass(pto::createVPTOSchedulerPass(schedulerOptions));
    }
    kernelModulePM.addPass(pto::createPTOValidateVPTOEmissionIRPass());
}

static void appendA5VPTOPostLoweringFusionPipeline(OpPassManager& kernelModulePM)
{
    kernelModulePM.addPass(pto::createPTOLowLevelLoopFusionPass());
    kernelModulePM.addPass(mlir::createCanonicalizerPass());
    kernelModulePM.addPass(mlir::createCSEPass());
    kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createPTOFusionPredicateElisionPass());
    kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createPTOFusionLoadStoreElisionPass());
    if (enableVexpdifFusion) {
        kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createPTOVexpdifFusionPass());
    }
    if (enableUnrollAfterLoopFusion) {
        kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createPTOUnrollAfterLoopFusionPass());
        kernelModulePM.addPass(mlir::createCanonicalizerPass());
        kernelModulePM.addPass(mlir::createCSEPass());
        kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createPTOFusionLoadStoreElisionPass());
        // Unrolling and cleanup can expose new vsub + vexp patterns, so run
        // vexpdif fusion again before flattening the regions.
        if (enableVexpdifFusion) {
            kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createPTOVexpdifFusionPass());
        }
    }
    kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createPTOFlattenFusionRegionPass());
    kernelModulePM.addPass(mlir::createCSEPass());
}

static void lowerPTOToVPTOBackend(PassManager& pm, ModuleOp module)
{
    auto& kernelModulePM = pm.nest<ModuleOp>();
    auto moduleArchAttr = module->getAttrOfType<mlir::StringAttr>("pto.target_arch");
    const bool isA2A3 = moduleArchAttr && isA2A3Arch(moduleArchAttr.getValue());
    const bool opFusionEnabled = enableOpFusion == llvm::cl::BOU_TRUE;
    const bool enableA5VPTOPostLoweringFusionLifecycle =
        opFusionEnabled && moduleArchAttr && moduleArchAttr.getValue() == "a5";

    kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createLowerPTOTensorDumpPass());
    kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createLowerPTOToUBufOpsPass());
    if (isA2A3) {
        kernelModulePM.addNestedPass<mlir::func::FuncOp>(memref::createExpandStridedMetadataPass());
        kernelModulePM.addPass(mlir::createCanonicalizerPass());
        return;
    }

    kernelModulePM.addPass(pto::createExpandTileOpPass());

    kernelModulePM.addPass(pto::createPTOInlineLibCallPass());
    kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createFoldTileBufIntrinsicsPass("shape-only"));
    kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createPTOLowerGenericOpsPass());
    if (enableA5VPTOPostLoweringFusionLifecycle) {
        appendA5VPTOPostLoweringFusionPipeline(kernelModulePM);
    }
    kernelModulePM.addNestedPass<mlir::func::FuncOp>(pto::createFoldTileBufIntrinsicsPass("addr-only"));
    kernelModulePM.addPass(mlir::createSCCPPass());
    kernelModulePM.addPass(mlir::createCanonicalizerPass());
}

// The toolchain-detected version, unless --cann-output-version overrides it.
// The override exists so a test can pin the version the VPTO backend lowers for
// without a matching CANN install, which is the only way to exercise the
// pre-beta.2 rejection path on a host that ships a newer toolchain.
static pto::CANNVersion resolveEffectiveCANNVersion(const pto::CANNVersion& detected)
{
    if (cannOutputVersion.empty()) {
        return detected;
    }
    std::optional<pto::CANNVersion> parsed = pto::parseCANNVersion(cannOutputVersion);
    if (!parsed) {
        llvm::errs() << "Warning: unable to parse --cann-output-version=" << cannOutputVersion
                     << "; using the detected version.\n";
        return detected;
    }
    return *parsed;
}

static pto::VPTOEmissionOptions buildVPTOEmissionOptions(
    const pto::CANNVersion& cannVersion, llvm::StringRef targetArch)
{
    pto::VPTOEmissionOptions options;
    options.dumpVPTOIR = false;
    options.targetTriple = "hiipu64-hisilicon-cce";
    options.cannVersion = cannVersion;
    std::string arch = normalizeArch(targetArch);
    if (isA2A3Arch(arch)) {
        options.march = "dav-c220-vec";
    }
    return options;
}

// Moves the wrapper translation units rendered by VPTOBridgeWrapperGen off the
// module and into the compile result, mapping each unit's core to its device
// target. A core-independent unit keeps no target and is compiled for every
// device module present.
static std::vector<pto::BridgeWrapperTU> takeBridgeWrapperTUs(ModuleOp module)
{
    std::vector<pto::BridgeWrapperTU> wrappers;
    auto units = module->getAttrOfType<ArrayAttr>(pto::kBridgeWrapperSourceAttrName);
    if (!units) {
        return wrappers;
    }
    for (Attribute unit : units) {
        auto fields = cast<DictionaryAttr>(unit);
        auto source = fields.getAs<StringAttr>("source");
        auto core = fields.getAs<pto::BridgeCoreKindAttr>("core");
        auto renderer = fields.getAs<StringAttr>("renderer");
        pto::BridgeWrapperTU wrapper;
        wrapper.source = source.getValue().str();
        wrapper.needsPrintSupport = renderer.getValue() == "print";
        switch (core.getValue()) {
            case pto::BridgeCoreKind::Cube:
                wrapper.core = pto::ObjectEmissionDeviceTarget::Cube;
                break;
            case pto::BridgeCoreKind::Vector:
                wrapper.core = pto::ObjectEmissionDeviceTarget::Vector;
                break;
            case pto::BridgeCoreKind::Any:
                break;
        }
        wrappers.push_back(std::move(wrapper));
    }
    module->removeAttr(pto::kBridgeWrapperSourceAttrName);
    return wrappers;
}

// Moves the wrapper units off the module and records whether this compilation
// prints, together with the delivery convention the CLI selected.
static void takeBridgeArtifacts(ModuleOp module, PTOASCompileResult& result)
{
    // The wrapper units are a compilation artifact, not part of the emitted IR.
    result.vptoBridgeWrappers = takeBridgeWrapperTUs(module);
    const bool printsAnywhere = llvm::any_of(
        result.vptoBridgeWrappers, [](const pto::BridgeWrapperTU& wrapper) { return wrapper.needsPrintSupport; });
    if (!printsAnywhere) {
        return;
    }
    result.vptoPrintMode =
        vptoPrintDTData == "explicit" ? pto::PrintDTDataMode::Explicit : pto::PrintDTDataMode::Implicit;
}

static int emitVPTOTextResult(ModuleOp module, PTOASCompileResult& result, const pto::CANNVersion& cannVersion)
{
    result.kind = PTOASCompileResultKind::Text;
    if (emitVPTO) {
        llvm::raw_string_ostream os(result.textOutput);
        module.print(os);
        os << "\n";
        os.flush();
        return 0;
    }
    pto::VPTOEmissionOptions options =
        buildVPTOEmissionOptions(cannVersion, resolveEffectiveTargetArch(module, ptoTargetArch));
    if (failed(pto::lowerVPTOModuleToLLVMIRText(module, options, result.textOutput, llvm::errs()))) {
        llvm::errs() << "Error: Failed to lower VPTO to LLVM IR.\n";
        return 1;
    }
    return 0;
}

static int emitVPTOBackendResult(
    ModuleOp module, PTOASCompileResult& result, bool emitHostStub, const pto::CANNVersion& cannVersion)
{
    if (emitVPTO || emitVPTOLLVMDialect) {
        return emitVPTOTextResult(module, result, cannVersion);
    }

    pto::VPTOEmissionOptions options =
        buildVPTOEmissionOptions(cannVersion, resolveEffectiveTargetArch(module, ptoTargetArch));
    takeBridgeArtifacts(module, result);

    std::string stubSource;
    if (emitHostStub) {
        if (failed(pto::emitVPTOHostStubSource(module, stubSource, llvm::errs()))) {
            llvm::errs() << "Error: Failed to emit VPTO host stub source.\n";
            return 1;
        }
    }

    LogicalResult loweringResult = pto::lowerVPTOModuleToLLVMModules(
        module, options, result.vptoCubeModule, result.vptoVectorModule, llvm::errs());
    if (failed(loweringResult)) {
        llvm::errs() << "Error: Failed to lower VPTO to LLVM modules.\n";
        return 1;
    }

    result.vptoStubSource = std::move(stubSource);
    result.kind = PTOASCompileResultKind::VPTOObject;
    return 0;
}

/// CV keeps paired functions together through scheduling and memory planning.
/// Partition only at the backend boundary, after cross-core reserved buffers
/// have been resolved. Prepared helpers travel with their owning core.
struct PartitionPreparedCVPass final : PassWrapper<PartitionPreparedCVPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PartitionPreparedCVPass)
    void runOnOperation() final
    {
        ModuleOp module = getOperation();
        if (module->hasAttr(FunctionKernelKindAttr::name))
            return;
        if (!module.getOps<ModuleOp>().empty()) {
            module.emitError("UNSUPPORTED: prepared CV backend expects one flat paired module");
            return signalPassFailure();
        }
        bool cube = false, vector = false;
        for (auto function : module.getOps<func::FuncOp>()) {
            if (function.isPrivate())
                continue;
            auto kind = function->getAttrOfType<FunctionKernelKindAttr>(FunctionKernelKindAttr::name);
            if (!kind) {
                function.emitError("prepared CV entry requires an explicit kernel kind");
                return signalPassFailure();
            }
            cube |= kind.getKernelKind() == FunctionKernelKind::Cube;
            vector |= kind.getKernelKind() == FunctionKernelKind::Vector;
        }
        if (!cube && !vector) {
            module.emitError("prepared CV has no kernel entry");
            return signalPassFailure();
        }
        OwningOpRef<ModuleOp> outer = ModuleOp::create(module.getLoc());
        for (auto kind : {FunctionKernelKind::Vector, FunctionKernelKind::Cube}) {
            if ((kind == FunctionKernelKind::Cube && !cube) || (kind == FunctionKernelKind::Vector && !vector))
                continue;
            auto child = cast<ModuleOp>(module->clone());
            child->removeAttr(SymbolTable::getSymbolAttrName());
            child->removeAttr(kBridgeWrapperSourceAttrName);
            child->setAttr(FunctionKernelKindAttr::name, FunctionKernelKindAttr::get(module.getContext(), kind));
            for (auto function : llvm::make_early_inc_range(child.getOps<func::FuncOp>())) {
                auto owner = function->getAttrOfType<FunctionKernelKindAttr>(FunctionKernelKindAttr::name);
                if (owner && owner.getKernelKind() != kind)
                    function.erase();
            }
            outer->getBody()->push_back(child);
        }
        module.getBodyRegion().takeBody(outer->getBodyRegion());
    }
};

static LogicalResult runVPTOBackendPipeline(OwningOpRef<ModuleOp>& module, bool hasTileOpsToExpand)
{
    FailureOr<pto::VMILoadSafetyPolicy> loadSafety = getConfiguredVmiLoadSafetyPolicy();
    if (failed(loadSafety)) {
        return failure();
    }
    PassManager pm(module->getContext());
    pm.enableVerifier();
    if (cvApplyVF) {
        pm.addPass(std::make_unique<PartitionPreparedCVPass>());
    }
    if (!hasTileOpsToExpand) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOCanonicalizeIRPass());
    }
    // Range-driven arith rewrites before the module is split into vector/cube
    // units: hardware SIMT ID queries are still present here, so their
    // non-negative InferIntRangeInterface ranges let the upstream arith passes
    // prove signed-vs-unsigned equivalence (e.g. floordivsi/remsi by pow2 on
    // get_tid_x results).
    pm.addPass(pto::createPTOArithRangeOptimizePass());
    pm.addPass(pto::createVPTOSplitCVModulePass());
    pm.addPass(pto::createVPTONormalizeContainerPass());
    if (hasTileOpsToExpand) {
        lowerPTOToVPTOBackend(pm, module.get());
    }
    auto& kernelModulePM = pm.nest<ModuleOp>();
    // Inline legal direct calls before VMI layout assignment so private helper
    // bodies participate in one caller-local layout decision. The Func
    // inliner honors `no_inline` on either the callee or call site. Materialize
    // the implicit no-inline semantics of `pto.simt_entry` first so the rest of
    // the pipeline can use MLIR's standard Func inliner implementation.
    kernelModulePM.addPass(std::make_unique<ApplySIMTEntryNoInlinePass>());
    kernelModulePM.addPass(createInlinerPass());
    appendVMISemanticPipeline(kernelModulePM, *loadSafety);
    std::string arch = resolveEffectiveTargetArch(*module, ptoTargetArch);
    VPTOSchedulerCLIMode schedulerMode = getEffectiveVPTOSchedulerMode(arch);
    bool rematerialize = getEffectiveVPTOSchedulerRematerialization(arch, schedulerMode);
    prepareVPTOForEmission(pm, schedulerMode, rematerialize);
    if (failed(applyConfiguredPassManagerCLOptions(pm, "VPTO unified emission pipeline"))) {
        return failure();
    }
    // Record the VMI conversion state once, before any VMI pass runs.  It is the
    // single source of truth: vmi-layout-assignment and vmi-to-vpto both read it
    // back from the module (see VMIFastmathState.h), so they cannot disagree about
    // which lowering the pipeline is allowed to emit.  The state is removed again
    // after the pipeline so it does not leak into emitted IR.
    pto::setVMIFastmathState(*module, enableVmiFastmath);
    bool pipelineFailed = failed(pm.run(module.get()));
    pto::clearVMIFastmathState(*module);
    if (pipelineFailed) {
        llvm::errs() << "Error: VPTO emission pipeline failed.\n";
        return failure();
    }
    return success();
}

static void appendVMISemanticPipeline(OpPassManager& pm, pto::VMILoadSafetyPolicy loadSafety)
{
    const std::string loadSafetyOption = pto::stringifyVMILoadSafetyPolicy(loadSafety).str();
    // Materialize unsigned carriers for sign-sensitive VMI ops before any
    // verifier, layout, or lowering pass sees signless integer element types.
    pm.addNestedPass<func::FuncOp>(pto::createVMINormalizeSignlessIntToUnsignedPass());
    pm.addPass(pto::createVMIPromoteByteGatherToVselrPass());
    // Expand unified VMI ops before layout assignment so grouped vci becomes
    // the contiguous-only legacy group_iota producer. Layout assignment can
    // then materialize any consumer-requested non-contiguous use explicitly.
    pm.addPass(pto::createVMILowerUnifiedToLegacyPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(pto::createVMILegalizeArithSelectPass());
    pm.addPass(pto::createPTOValidateVMIIRPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(pto::createVMIPreAssignmentCombinePass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(pto::createVMILegalizeArithSelectPass());
    // A function-local vreg array is a pre-lowering construct: the target has no
    // 2048-bit access at a dynamic address, so it is promoted to individual SSA
    // values here. Every later pass then sees ordinary vreg values instead of an
    // array whose element layout would have to be reconciled. An array indexed by
    // a loop variable is promotable only once that loop folds, which the pass does
    // itself for loops with a small constant trip count.
    pm.addNestedPass<func::FuncOp>(pto::createVMIVRegArraySROAPass());
    pm.addPass(pto::createVMIMaskGranularityAssignmentPass());
    pm.addPass(pto::createVMILayoutRematerializeWeakProducersPass());
    pto::VMILayoutAssignmentOptions layoutOptions;
    layoutOptions.loadSafety = loadSafetyOption;
    layoutOptions.maxFrontierEntries = vmiLayoutMaxFrontierEntries;
    layoutOptions.maxTransitions = vmiLayoutMaxTransitions;
    pm.addPass(pto::createVMILayoutAssignmentPass(layoutOptions));
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(pto::createVMILegalizeArithSelectPass());
    pm.addPass(pto::createPTOValidateVMILayoutIRPass());
    // Keep the stream fusion pass adjacent to VMIToVPTO: compress_store
    // positions are Pure pto.align_next pseudo ops that the fusion resolves, so
    // a canonicalize/DCE in between would drop or merge unresolved instances.
    pto::VMIToVPTOOptions vmiToVPTOOptions;
    vmiToVPTOOptions.loadSafety = loadSafetyOption;
    pm.addPass(pto::createVMIToVPTOPass(vmiToVPTOOptions));
    // `vmi-to-vpto` is the last consumer of the alignment facts: the generated
    // VMIPAT patterns are where VMI memory ops consult PTOAddressAnalysis, so the
    // value-only `pto.assume_divisible` ops can be erased once lowering is done.
    // VPTO-side analyses (scheduler, soft post update) only see VPTO pointers
    // afterwards and must not see the fact op. Emission must not see it either.
    pm.addPass(pto::createPTOEraseAssumeDivisiblePass());
    pm.addPass(pto::createVPTOPack4StoreMaskNormalizePass());

    pm.addPass(pto::createVPTOStatefulStreamFusionPass());
}

/// Reject statically invalid scf.for steps at the PTOAS input boundary.
/// LLVM 19 intentionally does not follow SSA values from scf.for verifiers,
/// so the generic MLIR verifier cannot enforce this semantic constraint.
static LogicalResult validateSCFForConstantSteps(ModuleOp module)
{
    WalkResult result = module.walk([](scf::ForOp forOp) -> WalkResult {
        std::optional<int64_t> step = getConstantIntValue(forOp.getStep());
        if (!step || *step > 0) {
            return WalkResult::advance();
        }

        forOp.emitOpError("constant step operand must be positive");
        return WalkResult::interrupt();
    });
    return result.wasInterrupted() ? failure() : success();
}

/// Only VF bodies enter the low-level preparation pipeline. Cube TileOps and
/// outer loops remain available to CV, the allocator and the sync analysis.
struct PrepareCVVFPass final : PassWrapper<PrepareCVVFPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareCVVFPass)
    StringRef getArgument() const final { return "pto-cv-prepare-vf"; }
    static void populate(OpPassManager& pm)
    {
        pm.addPass(pto::createExpandTileOpPass());
        pm.addPass(pto::createPTOInlineLibCallPass());
        pm.addNestedPass<func::FuncOp>(pto::createFoldTileBufIntrinsicsPass("shape-only"));
        pm.addNestedPass<func::FuncOp>(pto::createPTOLowerGenericOpsPass());
        appendA5VPTOPostLoweringFusionPipeline(pm);
        appendVMISemanticPipeline(pm, *getConfiguredVmiLoadSafetyPolicy());
        pm.addNestedPass<func::FuncOp>(pto::createFoldTileBufIntrinsicsPass("shape-only"));
        pm.addPass(pto::createCVValidateVFPass());
    }
    void getDependentDialects(DialectRegistry& registry) const final
    {
        OpPassManager pm(ModuleOp::getOperationName());
        populate(pm);
        pm.getDependentDialects(registry);
    }
    void runOnOperation() final
    {
        ModuleOp source = getOperation();
        SmallVector<func::FuncOp> helpers;
        source.walk([&](func::FuncOp f) {
            if (f->hasAttr("pto.cv.prepared_vf"))
                helpers.push_back(f);
        });
        if (helpers.empty()) {
            source.emitError("no vector region available for CV VF preparation");
            return signalPassFailure();
        }
        for (func::FuncOp helper : helpers) {
            OwningOpRef<ModuleOp> isolated = ModuleOp::create(helper.getLoc());
            Builder b(source.getContext());
            (*isolated)->setAttr("pto.target_arch", b.getStringAttr("a5"));
            pto::setVMIFastmathState(*isolated, enableVmiFastmath);
            (*isolated)->setAttr("pto.backend", b.getStringAttr("vpto"));
            isolated->getBody()->push_back(helper->clone());
            source.getBody()->push_back(isolated->getOperation());
            OpPassManager pm(ModuleOp::getOperationName());
            populate(pm);
            if (failed(runPipeline(pm, isolated->getOperation())))
                return signalPassFailure();
            auto prepared = isolated->lookupSymbol<func::FuncOp>(helper.getSymName());
            if (!prepared)
                return signalPassFailure();
            for (unsigned i = prepared.getNumArguments(); i > 0; --i) {
                unsigned index = i - 1;
                if (!prepared.getArgument(index).use_empty())
                    continue;
                source.walk([&](func::CallOp call) {
                    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
                    if (callee == helper)
                        call->eraseOperand(index);
                });
                prepared.eraseArgument(index);
            }
            auto effects = pto::getCVVFEffects(prepared);
            if (failed(effects))
                return signalPassFailure();
            SmallVector<Attribute> summary;
            for (unsigned i = 0; i < effects->reads.size(); ++i)
                summary.push_back(b.getStringAttr(
                    effects->reads[i] ? (effects->writes[i] ? "readwrite" : "read") :
                                        (effects->writes[i] ? "write" : "none")));
            prepared->setAttr("pto.tileop.effects", b.getArrayAttr(summary));
            helper.getBody().takeBody(prepared.getBody());
            helper->setAttrs(prepared->getAttrs());
        }
        // The helper pipelines already canonicalize their bodies. Erase only
        // unused outer address handles; a module canonicalizer could fold N=1
        // loops and erase the model's optimization interface.
        bool changed;
        do {
            changed = false;
            source.walk<WalkOrder::PostOrder>([&](Operation* op) {
                if (op->getNumResults() && op->use_empty() && !isa<pto::AllocTileOp>(op) && isMemoryEffectFree(op)) {
                    op->erase();
                    changed = true;
                }
            });
        } while (changed);
        SmallVector<pto::AllocTileOp> dead;
        SmallVector<Attribute> eliminated;
        source.walk([&](pto::AllocTileOp alloc) {
            if (!alloc->use_empty() || alloc->hasAttr("pto.cv.borrowed"))
                return;
            dead.push_back(alloc);
            if (auto identity = alloc->getAttr("pto.costmodel.buffer_id"))
                eliminated.push_back(identity);
        });
        for (pto::AllocTileOp alloc : dead)
            alloc.erase();
        source->setAttr("pto.cv.eliminated_buffers", ArrayAttr::get(source.getContext(), eliminated));
        source.walk([&](func::FuncOp function) {
            unsigned ordinal = 0;
            function.walk<WalkOrder::PreOrder>([&](Operation* op) {
                op->setAttr(
                    "pto.costmodel.operation_id",
                    StringAttr::get(source.getContext(), (function.getSymName() + ":op" + Twine(ordinal++)).str()));
            });
        });
        source->setAttr("pto.cv.prepared", StringAttr::get(source.getContext(), "1.0"));
    }
};

struct CaptureCVFeedbackPass final : PassWrapper<CaptureCVFeedbackPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CaptureCVFeedbackPass)
    std::string* output;
    explicit CaptureCVFeedbackPass(std::string* output) : output(output) {}
    static llvm::json::Value jsonAttribute(Attribute attribute)
    {
        if (auto integer = dyn_cast<IntegerAttr>(attribute))
            return integer.getInt();
        if (auto string = dyn_cast<StringAttr>(attribute))
            return string.getValue();
        if (auto array = dyn_cast<ArrayAttr>(attribute)) {
            llvm::json::Array result;
            for (Attribute item : array)
                result.push_back(jsonAttribute(item));
            return result;
        }
        if (auto dictionary = dyn_cast<DictionaryAttr>(attribute)) {
            llvm::json::Object result;
            for (NamedAttribute item : dictionary)
                result[item.getName().strref()] = jsonAttribute(item.getValue());
            return result;
        }
        return nullptr;
    }
    void runOnOperation() final
    {
        ModuleOp module = getOperation();
        auto invoked = module->getAttrOfType<BoolAttr>("pto.cv.memory_planner_invoked");
        if (!invoked || !invoked.getValue()) {
            module.emitError("CV feedback requires an actual native PlanMemory invocation");
            return signalPassFailure();
        }
        llvm::json::Array functions;
        llvm::json::Array schedules;
        module.walk([&](ModuleOp owner) {
            if (auto array = owner->getAttrOfType<ArrayAttr>("pto.cv.schedules"))
                for (Attribute schedule : array)
                    schedules.push_back(jsonAttribute(schedule));
        });
        module.walk([&](func::FuncOp function) {
            if (auto plan = function->getAttrOfType<ArrayAttr>("pto.cv.memory_plan")) {
                llvm::json::Array allocations;
                llvm::json::Object highWater, budgets;
                for (Attribute attr : plan) {
                    auto entry = cast<DictionaryAttr>(attr);
                    llvm::json::Array addresses;
                    auto space = cast<StringAttr>(entry.get("space")).getValue();
                    int64_t slotBytes = cast<IntegerAttr>(entry.get("slot_bytes")).getInt();
                    for (int64_t address : cast<DenseI64ArrayAttr>(entry.get("addresses")).asArrayRef()) {
                        addresses.push_back(address);
                        int64_t old = highWater.getInteger(space).value_or(0);
                        highWater[space] = std::max(old, address + slotBytes);
                    }
                    budgets[space] = cast<IntegerAttr>(entry.get("compiler_budget_bytes")).getInt();
                    allocations.push_back(
                        llvm::json::Object{
                            {"buffer_id", cast<StringAttr>(entry.get("buffer_id")).getValue()},
                            {"space", cast<StringAttr>(entry.get("space")).getValue()},
                            {"ownership", "local"},
                            {"addresses", std::move(addresses)},
                            {"slot_bytes", cast<IntegerAttr>(entry.get("slot_bytes")).getInt()},
                            {"alignment", cast<IntegerAttr>(entry.get("alignment")).getInt()}});
                }
                llvm::json::Array reservations;
                if (auto reserves = function->getAttrOfType<ArrayAttr>("pto.cv.reservations")) {
                    for (Attribute attr : reserves) {
                        auto reserve = cast<DictionaryAttr>(attr);
                        auto space = cast<StringAttr>(reserve.get("space")).getValue();
                        int64_t address = cast<IntegerAttr>(reserve.get("address")).getInt();
                        int64_t size = cast<IntegerAttr>(reserve.get("allocated_bytes")).getInt();
                        highWater[space] = std::max(highWater.getInteger(space).value_or(0), address + size);
                        budgets[space] = cast<IntegerAttr>(reserve.get("compiler_budget_bytes")).getInt();
                        reservations.push_back(
                            llvm::json::Object{
                                {"name", cast<StringAttr>(reserve.get("name")).getValue()},
                                {"ownership", "pipe_backing"},
                                {"space", space},
                                {"address", address},
                                {"allocated_bytes", size}});
                    }
                }
                auto kind = function->getAttrOfType<FunctionKernelKindAttr>("pto.kernel_kind");
                functions.push_back(
                    llvm::json::Object{
                        {"function", function.getSymName()},
                        {"physical_replicas", kind && kind.getKernelKind() == FunctionKernelKind::Vector ? 2 : 1},
                        {"disjoint_allocation_policy", function->hasAttr("pto.cv.no_address_reuse")},
                        {"stage_completion_policy",
                         function->hasAttr("pto.cv.drain_stage_events") ?
                             (cvDrainVFCalls ? "drain_vf_and_before_crosscore_signal.v1" :
                                               "drain_before_crosscore_signal_and_return.v1") :
                             "inferred_sync"},
                        {"allocations", std::move(allocations)},
                        {"reservations", std::move(reservations)},
                        {"address_high_water_bytes", std::move(highWater)},
                        {"compiler_budget_bytes", std::move(budgets)}});
            }
        });
        std::string ir;
        llvm::raw_string_ostream stream(ir);
        module.print(stream);
        stream.flush();
        llvm::json::Object feedback{
            {"schema", "pto.cv.compiler_feedback.v1"},
            {"native_plan_memory_invoked", true},
            {"memory_basis", "compiler_layout"},
            {"schedule_semantics", "pto.cv.prefix_suffix.iteration_distance.v1"},
            {"schedules", std::move(schedules)},
            {"liveness_basis", "operation_order; asynchronous completion is checked separately"},
            {"prediction_reusable_without_final_evaluation", false},
            {"functions", std::move(functions)},
            {"planned_ir_sha256", llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(ir)), true)},
            {"planned_ir", ir},
            {"completion_policy", cvDrainBeforeFree ? "drain_before_free_and_return.v1" : "inferred_sync"},
            {"g2_status", "evidence_incomplete"},
            {"unverified", llvm::json::Array{"final asynchronous completion coverage", "paired C/V FIFO progress"}}};
        llvm::raw_string_ostream os(*output);
        os << llvm::formatv("{0:2}", llvm::json::Value(std::move(feedback)));
    }
};

// The bounded validation path closes borrowed-entry lifetimes explicitly.
// This is deliberately outside prepared VFs: it does not serialize the fused
// vector instructions. Local RAW/WAR/WAW hazards still require the sync oracle.
struct CVDrainBeforeFreePass final : PassWrapper<CVDrainBeforeFreePass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CVDrainBeforeFreePass)
    void runOnOperation() final
    {
        SmallVector<Operation*> points;
        getOperation().walk([&](func::FuncOp function) {
            if (function->hasAttr("pto.cv.prepared_vf"))
                return;
            function.walk([&](Operation* op) {
                if (isa<pto::TFreeOp, func::ReturnOp>(op))
                    points.push_back(op);
            });
        });
        OpBuilder builder(&getContext());
        for (Operation* op : points) {
            builder.setInsertionPoint(op);
            builder.create<pto::BarrierOp>(op->getLoc(), pto::PipeAttr::get(&getContext(), pto::PIPE::PIPE_ALL));
        }
    }
};

struct CompilePipelineState {
    std::string arch;
    PTOBuildLevel level = PTOBuildLevel::Level2;
    bool isA2A3 = false;
    bool opFusionEnabled = false;
    bool enableA5EmitCFusionPath = false;
    bool enableA5VPTOFusionPath = false;
    bool hasTileOpsToExpand = false;
    bool syncInBackendChildren = false;
    FunctionBlockArgHintMap functionBlockArgHints;
};

static LogicalResult validateCompileBackendFlags(PTOBackend backend, llvm::StringRef arch)
{
    VPTOSchedulerCLIMode schedulerMode = getEffectiveVPTOSchedulerMode(arch);
    if (backend != PTOBackend::VPTO &&
        (emitVPTO || emitVPTOLLVMDialect || ptoPrintSeamIR || !ptoSeamIRFile.empty() || vptoSchedulerRemat)) {
        llvm::errs() << "Error: VPTO-specific flags require "
                        "--pto-backend=vpto or pto.backend = \"vpto\".\n";
        return failure();
    }
    if (enableBufidSync && arch != "a5") {
        llvm::errs() << "Error: --enable-bufid_sync requires --pto-arch=a5.\n";
        return failure();
    }
    if (schedulerMode != VPTOSchedulerCLIMode::Off && arch != "a5") {
        llvm::errs() << "Error: --vpto-scheduler requires --pto-arch=a5.\n";
        return failure();
    }
    if (vptoSchedulerTrace && schedulerMode != VPTOSchedulerCLIMode::On) {
        llvm::errs() << "Error: --vpto-scheduler-trace requires "
                        "--vpto-scheduler=on.\n";
        return failure();
    }
    if (vptoSchedulerRemat && schedulerMode != VPTOSchedulerCLIMode::On) {
        llvm::errs() << "Error: --vpto-scheduler-remat requires "
                        "--vpto-scheduler=on.\n";
        return failure();
    }
    return success();
}

static LogicalResult initializeCompilePipelineState(
    OwningOpRef<ModuleOp>& module, PTOASContext& context, PTOBackend backend, CompilePipelineState& state)
{
    const bool invalidScfStep = failed(validateSCFForConstantSteps(*module));
    const bool invalidStructProvenance = failed(pto::validateStructProvenance(*module));
    if (invalidScfStep || invalidStructProvenance) {
        return failure();
    }
    state.arch = resolveEffectiveTargetArch(*module, context.getArch());
    state.functionBlockArgHints = collectFunctionBlockArgNameHints(*module);
    if (failed(validateCompileBackendFlags(backend, state.arch))) {
        return failure();
    }
    state.level = defaultBuildLevel();
    if (!parseBuildLevel(ptoBuildLevel, state.level)) {
        llvm::errs() << "Error: invalid --pto-level='" << ptoBuildLevel
                     << "'. Expected 'level1', 'level2', or 'level3'.\n";
        return failure();
    }
    state.isA2A3 = isA2A3Arch(state.arch);
    module->getOperation()->setAttr("pto.target_arch", mlir::StringAttr::get(module->getContext(), state.arch));
    if (failed(mlir::verify(module.get()))) {
        llvm::errs() << "Error: input module verification failed.\n";
        return failure();
    }
    state.opFusionEnabled = enableOpFusion == llvm::cl::BOU_TRUE;
    return success();
}

static LogicalResult validateFusionConfiguration(const CompilePipelineState& state, PTOBackend backend)
{
    if (state.opFusionEnabled && state.arch != "a5") {
        llvm::errs() << "Error: --enable-op-fusion=true requires --pto-arch=a5.\n";
        return failure();
    }
    if (state.opFusionEnabled && state.level == PTOBuildLevel::Level1) {
        llvm::errs() << "Warning: --enable-op-fusion=true is ignored because "
                        "--pto-level=level2 or level3 is required.\n";
    }
    if (enableUnrollAfterLoopFusion && !(state.opFusionEnabled && state.arch == "a5")) {
        llvm::errs() << "Error: --enable-unroll-after-loop-fusion requires "
                        "--pto-arch=a5 and --enable-op-fusion.\n";
        return failure();
    }
    if (enableUnrollAfterLoopFusion && backend != PTOBackend::VPTO) {
        llvm::errs() << "Error: --enable-unroll-after-loop-fusion requires "
                        "--pto-backend=vpto; the pass is VPTO-only and is not "
                        "inserted under other backends.\n";
        return failure();
    }
    if (enableUnrollAfterLoopFusion && !enableVfSimCostmodelOptimization) {
        llvm::errs() << "Warning: --enable-unroll-after-loop-fusion consumes "
                        "pto.fusion.row/col_unroll_factor, which is produced by "
                        "--enable-vfsim-costmodel-optimization.\n";
    }
    return success();
}

static void setFusionPipelineFlags(CompilePipelineState& state, PTOBackend backend)
{
    const bool enabled = state.opFusionEnabled && state.arch == "a5" && state.level != PTOBuildLevel::Level1;
    state.enableA5EmitCFusionPath = enabled && backend == PTOBackend::EmitC;
    state.enableA5VPTOFusionPath = enabled && backend == PTOBackend::VPTO;
    if (enableVfSimCostmodelOptimization && !(state.enableA5EmitCFusionPath || state.enableA5VPTOFusionPath)) {
        llvm::errs() << "Warning: --enable-vfsim-costmodel-optimization is ignored "
                        "because the A5 tile-fusion pipeline is not enabled; "
                        "requires --pto-arch=a5, --pto-level=level2 or level3, "
                        "and op fusion enabled.\n";
    }
    if (enableVfSimCostmodelOptimization && state.enableA5EmitCFusionPath) {
        llvm::errs() << "Warning: --enable-vfsim-costmodel-optimization may "
                        "annotate costmodel attributes on the EmitC fusion path, "
                        "but current VfSim unroll attributes are consumed only by "
                        "the VPTO backend; use --pto-backend=vpto for unroll "
                        "consumption.\n";
    }
    if (enableVfSimCostmodelOptimization && state.enableA5VPTOFusionPath && !enableUnrollAfterLoopFusion) {
        llvm::errs() << "Warning: --enable-vfsim-costmodel-optimization may "
                        "annotate pto.fusion.row/col_unroll_factor, but "
                        "--enable-unroll-after-loop-fusion is not enabled; unroll "
                        "attributes will not be consumed by the VPTO backend.\n";
    }
}

static LogicalResult validateAutoSyncTailHints(ModuleOp module)
{
    bool invalid = false;
    module.walk([&invalid, &module](mlir::func::FuncOp func) {
        auto hintAttr = func->getAttrOfType<mlir::StringAttr>("pto.auto_sync_tail_hint");
        if (!hintAttr) {
            return;
        }
        std::string normalizedHint;
        if (!parseAutoSyncTailHint(hintAttr.getValue(), normalizedHint)) {
            func.emitError("invalid pto.auto_sync_tail_hint '") << hintAttr.getValue()
                                                                << "'. Expected 'barrier-all' (or 'default') or "
                                                                   "'mte3-to-s-event0'.";
            invalid = true;
            return;
        }
        func->setAttr("pto.auto_sync_tail_hint", mlir::StringAttr::get(module.getContext(), normalizedHint));
    });
    return invalid ? failure() : success();
}

static bool moduleHasTAssign(ModuleOp module)
{
    bool hasTAssign = false;
    module.walk([&hasTAssign](pto::TAssignOp) { hasTAssign = true; });
    return hasTAssign;
}

static LogicalResult validateTAssignConfiguration(ModuleOp module, PTOBuildLevel level)
{
    const bool hasTAssign = moduleHasTAssign(module);
    if (hasTAssign && level != PTOBuildLevel::Level3) {
        llvm::errs() << "Error: pto.tassign is only supported when "
                        "--pto-level=level3.\n";
        return failure();
    }
    if (hasTAssign && enableInsertSync) {
        llvm::errs() << "Error: pto.tassign requires --enable-insert-sync to be "
                        "disabled.\n";
        return failure();
    }
    const int enabledAutoSyncModes = (enableInsertSync ? 1 : 0) + (enableUnifiedSync ? 1 : 0) +
                                     (enableBufidSync ? 1 : 0) + (enableInjectBarrierAllSync ? 1 : 0);
    if (enabledAutoSyncModes > 1) {
        llvm::errs() << "Error: --enable-insert-sync, --enable-bufid_sync, "
                        "--enable-unified-sync, and --enable-inject-barrier-all-sync are mutually "
                        "exclusive.\n";
        return failure();
    }
    if (hasTAssign && enableInjectBarrierAllSync) {
        llvm::errs() << "Error: pto.tassign requires "
                        "--enable-inject-barrier-all-sync to be disabled.\n";
        return failure();
    }
    if (hasTAssign && enableUnifiedSync) {
        llvm::errs() << "Error: pto.tassign requires --enable-unified-sync to be disabled.\n";
        return failure();
    }
    if (hasTAssign && enableBufidSync) {
        llvm::errs() << "Error: pto.tassign requires --enable-bufid_sync to be "
                        "disabled.\n";
        return failure();
    }
    return success();
}

static LogicalResult validateBufidSyncConfiguration(ModuleOp module)
{
    if (!enableBufidSync) {
        return success();
    }
    // Check source ops before LoweringSyncToPipe rewrites or erases them.
    if (Operation* syncOp = pto::findExplicitIntraCoreSyncOp(module)) {
        auto func = syncOp->getParentOfType<func::FuncOp>();
        auto diag = syncOp->emitError()
                    << "--enable-bufid_sync cannot be combined with manual "
                       "intra-core synchronization op '"
                    << syncOp->getName() << "'";
        if (func) {
            diag << " in function '@" << func.getSymName() << "'";
        }
        diag << "; mixing manual and automatic synchronization is not supported "
                "(remove manual intra-core sync to use --enable-bufid_sync, or "
                "disable --enable-bufid_sync for manual synchronization)";
        return failure();
    }
    return success();
}

static LogicalResult validateAllocationConfiguration(ModuleOp module, PTOBuildLevel level)
{
    bool hasUserPlannedMultiAddrs = false;
    module.walk([&hasUserPlannedMultiAddrs](pto::AllocMultiTileOp op) {
        if (op->hasAttr(pto::kPtoMultiBufferAddrsAttrName)) {
            op.emitError() << "attribute '" << pto::kPtoMultiBufferAddrsAttrName << "' is reserved for pto-plan-memory";
            hasUserPlannedMultiAddrs = true;
        }
    });
    if (hasUserPlannedMultiAddrs) {
        return failure();
    }

    bool invalidAddress = false;
    if (level == PTOBuildLevel::Level3) {
        module.walk([&invalidAddress](pto::AllocTileOp op) {
            if (!op.getAddr()) {
                op.emitError("requires 'addr' operand when --pto-level=level3");
                invalidAddress = true;
            }
        });
        module.walk([&invalidAddress](pto::AllocMultiTileOp op) {
            if (!op.getAddr()) {
                op.emitError(
                    "pto.alloc_multi_tile requires a base 'addr' operand when "
                    "--pto-level=level3");
                invalidAddress = true;
            }
        });
    } else {
        module.walk([&invalidAddress](pto::AllocTileOp op) {
            auto function = op->getParentOfType<func::FuncOp>();
            Value root = (cvApplyVF || cvPrepareVF) && op.getAddr() && op->hasAttr("pto.cv.borrowed") ?
                             pto::getCVStorageRoot(op.getResult()) :
                             Value();
            // Borrowed views must point to a real allocation or an outlined
            // helper argument. A user-provided literal is never a valid root.
            auto argument = dyn_cast_if_present<BlockArgument>(root);
            bool borrowedVF =
                function && root &&
                (root.getDefiningOp<pto::AllocTileOp>() || (function->hasAttr("pto.cv.prepared_vf") && argument &&
                                                            argument.getOwner() == &function.getBody().front()));
            if (op.getAddr() && !borrowedVF) {
                op.emitError(
                    "unexpected 'addr' operand: only supported when "
                    "--pto-level=level3");
                invalidAddress = true;
            }
        });
        module.walk([&invalidAddress](pto::AllocMultiTileOp op) {
            if (op.getAddr()) {
                op.emitError(
                    "unexpected 'addr' operand on pto.alloc_multi_tile: only "
                    "supported when --pto-level=level3");
                invalidAddress = true;
            }
        });
    }
    return invalidAddress ? failure() : success();
}

static LogicalResult validateCompileOptions(ModuleOp module, PTOBuildLevel level)
{
    return failed(validateAutoSyncTailHints(module)) || failed(validateTAssignConfiguration(module, level)) ||
                   failed(validateBufidSyncConfiguration(module)) ||
                   failed(validateAllocationConfiguration(module, level)) ||
                   !validateReserveBufferLevelRules(module, level) ?
               failure() :
               success();
}

static bool isSelectedTileDescriptor(Value source)
{
    SmallVector<Value> pending{source};
    llvm::DenseSet<Value> visited;
    while (!pending.empty()) {
        Value current = pending.pop_back_val();
        if (!visited.insert(current).second) {
            continue;
        }
        if (isa_and_nonnull<scf::IfOp, arith::SelectOp>(current.getDefiningOp())) {
            return true;
        }
        for (const auto& edge : pto::getTileSources(current).edges) {
            pending.push_back(edge.source);
        }
    }
    return false;
}

static LogicalResult validateTileIfDescriptorBackend(ModuleOp module, PTOBackend backend)
{
    if (backend != PTOBackend::VPTO) {
        return success();
    }
    WalkResult result = module.walk([](pto::SetValidShapeOp update) {
        if (!isSelectedTileDescriptor(update.getSource())) {
            return WalkResult::advance();
        }
        update.emitOpError(
            "native Tile selection descriptor mutation currently "
            "requires --pto-backend=emitc");
        return WalkResult::interrupt();
    });
    return failure(result.wasInterrupted());
}

static LogicalResult runPreBackendNormalization(ModuleOp module, PTOBackend backend)
{
    if (failed(validateTileIfDescriptorBackend(module, backend))) {
        return failure();
    }
    // This entry also serves embedded compilation, outside the CLI job driver.
    if (failed(pto::verifyFrontendPeerContracts(module))) {
        return failure();
    }
    PassManager preBackendPM(module.getContext());
    preBackendPM.enableVerifier();
    if (backend == PTOBackend::EmitC) {
        preBackendPM.addPass(pto::createPTOMaterializeTileIfResultsPass());
    }
    preBackendPM.addPass(pto::createPTOMaterializeTileOpSectionsPass());
    preBackendPM.addPass(pto::createPTONormalizeUncoveredTileSectionsPass());
    preBackendPM.addPass(pto::createPTOValidatePhysicalSectionBoundariesPass());
    // Shared frontend analyses consume standard arith/index producer chains.
    // Lower execution-domain-independent PTO scalar ops before those analyses.
    preBackendPM.addNestedPass<func::FuncOp>(pto::createPTOLowerGenericOpsPass());
    auto& preBackendChildModulePM = preBackendPM.nest<ModuleOp>();
    preBackendChildModulePM.addNestedPass<func::FuncOp>(pto::createPTOLowerGenericOpsPass());
    if (failed(preBackendPM.run(module))) {
        llvm::errs() << "Error: failed to normalize uncovered PTO tile sections.\n";
        return failure();
    }
    return success();
}

/// Build and run the shared mainline lowering pipeline (everything between the
/// VPTO fast path and backend-specific emission). On success the caller checks
/// `handled`: when true the pipeline fully answered the request (`--emit-mlir-ir`
/// text or a VPTO backend result) and `exitCode` carries the process exit code;
/// when false the caller continues with EmitC emission. Failure means the caller
/// must propagate the error.
/// Keep frontend fusion on tile-native PTO IR and annotate last_use directly
/// on scheduled block-local spans before the shared mainline lowers tiles.
/// The shape-inference switch drives FusionPlan only: that is where the
/// iteration-domain decisions (static vs ShapeConstraintSolver) are made.
/// FusionRegionGen consumes only the shared pre-fusion dataflow graph (cached
/// by the analysis manager and built once by FusionPlan) plus the resulting
/// pto.fusion.group_id/order metadata; it never consults the domain classes,
/// so it takes no option here.
static void appendFusionFrontendPassesForBackend(PassManager& pm, const pto::FusionPlanOptions& fusionPlanOpts)
{
    pm.addNestedPass<mlir::func::FuncOp>(pto::createFusionPlanPass(fusionPlanOpts));
    pm.addNestedPass<mlir::func::FuncOp>(pto::createOpSchedulingPass());
}

static LogicalResult appendFusionFrontendPasses(
    PassManager& pm, bool isA2A3, bool enableA5EmitCFusionPath, bool enableA5VPTOFusionPath)
{
    if (isA2A3) {
        return success();
    }
    pto::FusionPlanOptions fusionPlanOpts;
    fusionPlanOpts.enableShapeInference = enableShapeInference;
    fusionPlanOpts.enableVfSimCostmodelOptimization = enableVfSimCostmodelOptimization;
    fusionPlanOpts.dumpVfSimUnrollTest = dumpVfSimUnrollTest;
    if (enableA5EmitCFusionPath) {
        appendFusionFrontendPassesForBackend(pm, fusionPlanOpts);
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOMarkLastUsePass());
        return success();
    }
    if (enableA5VPTOFusionPath) {
        appendFusionFrontendPassesForBackend(pm, fusionPlanOpts);
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOFusionRegionGenPass());
    }
    return success();
}

static LogicalResult appendPlanMemoryPasses(PassManager& pm, PTOBuildLevel effectiveLevel, bool enablePlanMemory)
{
    // At level3 every address is supplied by the user, so this mode neither runs
    // planning nor checks for unplanned alloc_tile: implicit tmp buffers may stay
    // address-less placeholders and are handled by the backend.
    if (effectiveLevel == PTOBuildLevel::Level3) {
        return success();
    }
    pto::PlanMemoryOptions planMemoryOptions;
    planMemoryOptions.memMode = "local";
    planMemoryOptions.orderBySize = planMemoryOrderBySize;
    // Whether addresses are assigned is controlled by --enable-plan-memory
    // (on by default). When planning is off the pass is still added so that it
    // verifies no live pto.alloc_tile is left without an address.
    planMemoryOptions.enabled = enablePlanMemory;
    pm.addPass(pto::createPlanMemoryModernPass(planMemoryOptions));
    return success();
}

/// Conditionally add one automatic synchronization mode. Barrier-all is a
/// conservative standalone pass; InsertSync is a set/wait solver, while
/// BufidSync is A5-only get_buf/rls_buf synchronization. Sync
/// runs BEFORE PTOResolveBufferSelect so it sees per-use `pto.multi_tile_get`
/// operations and keeps their slot identity for alias and event-id analysis.
static void appendAutoSyncPasses(OpPassManager& pm, StringRef arch)
{
    const bool a5 = arch == "a5";
    // Only a module-level serial driver may let a function pass inspect a
    // helper body while other functions are eligible for sync insertion.
    auto addSync = [&pm](std::unique_ptr<Pass> pass, bool serial) {
        if (serial) {
            pm.addPass(std::make_unique<SerialAutoSyncPass>(std::move(pass)));
        } else {
            pm.addNestedPass<func::FuncOp>(std::move(pass));
        }
    };
    if (enableUnifiedSync) {
        addSync(pto::createPTOUnifiedSyncPass(
            a5 ? 32u : 0u, enableUnifiedSyncDebug, unifiedSyncForceMechanism, checkAddrReuseWar, a5), a5);
    } else if (enableInsertSync) {
        addSync(pto::createPTOInsertSyncPass(deduplicateSlotEvents, a5), a5 || emitMlirIR);
    } else if (enableBufidSync) {
        PTOBufidSyncOptions options;
        options.enableBufidSyncDebug = enableBufidSyncDebug;
        addSync(pto::createPTOBufidSyncPass(options, a5), a5 || emitMlirIR);
    } else if (enableInjectBarrierAllSync) {
        addSync(pto::createPTOInjectBarrierAllSyncPass(), emitMlirIR);
    }
}

// Appends read-only synchronization gates and optional reports.
static void appendSyncOraclePasses(OpPassManager& pm, const CompilePipelineState& state)
{
    if (checkSyncIds) {
        pm.addNestedPass<mlir::func::FuncOp>(
            pto::createPTOCheckSyncIdsPass(state.arch == "a5" ? 32u : 0u, checkSyncIdsInjectFault));
    }
    if (checkSyncInterference) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOCheckSyncInterferencePass(checkSyncInterferenceInjectFault));
    }
    if (checkSyncSelfCoverage) {
        const bool inspectHelperBodies = state.arch == "a5";
        if (inspectHelperBodies) {
            pm.addPass(std::make_unique<SerialAutoSyncPass>(
                pto::createPTOCheckSyncSelfCoveragePass(mlir::pto::kValue8, inspectHelperBodies)));
        } else {
            pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOCheckSyncSelfCoveragePass());
        }
    }
    if (dumpSyncExtract) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTODumpSyncExtractPass());
    }
    if (dumpSyncCoverage) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTODumpSyncCoveragePass());
    }
    if (!checkSyncCoverage.empty()) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOCheckSyncCoveragePass(checkSyncCoverage));
    }
    if (dumpSyncCounts) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTODumpSyncCountsPass());
    }
    if (!checkSyncCountFloor.empty()) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOCheckSyncCountFloorPass(checkSyncCountFloor));
    }
}

// Populates the shared mainline lowering pass sequence (both backends).
// Route, resolve and render the C++ bridge. Both VPTO entry paths append
// this, and both do so before the CV split: the split clones the instances
// each core still references, and the print DTData wiring has to reach both
// core modules.
static void appendVPTOBridgePasses(OpPassManager& pm)
{
    pm.addPass(pto::createPTOLowerBridgeOpsPass(vptoBridgePolicy));
    // DTData wiring precedes instance resolution so the lifecycle calls get
    // their instances like any other bridge call.
    pm.addPass(pto::createVPTOPrintDTDataABIPass(vptoPrintDTData));
    pm.addPass(pto::createVPTOResolveBridgeInstancesPass());
    pm.addPass(pto::createVPTOBridgeWrapperGenPass());
}

static LogicalResult appendLateStorageAndSyncPasses(
    PassManager& pm, PTOBackend effectiveBackend, const CompilePipelineState& state)
{
    if (cvApplyVF) {
        pm.addPass(pto::createCVBindSharedStoragePass());
    }
    if (failed(appendPlanMemoryPasses(pm, state.level, enablePlanMemory))) {
        return failure();
    }
    pm.addPass(pto::createPTOResolveReservedBuffersPass());
    pm.addNestedPass<mlir::func::FuncOp>(pto::createPTORemoveIdentityTMovPass());

    OpPassManager& syncPM = state.syncInBackendChildren ? pm.nest<ModuleOp>() : pm;
    if (state.arch == "a5") {
        syncPM.addNestedPass<func::FuncOp>(pto::createPTOVerifyA5MxScaleContractPass());
    }
    appendAutoSyncPasses(syncPM, state.arch);

    // Oracle gates. Read-only apart from diagnostics, and each fails the pipeline on
    // a violation rather than reporting and continuing.
    appendSyncOraclePasses(syncPM, state);

    // Materialize each `pto.multi_tile_get` as an addressed `pto.alloc_tile`;
    // dynamic selections use an `arith.select` chain over planned addresses.
    pm.addPass(pto::createPTOResolveBufferSelectPass());
    if (effectiveBackend == PTOBackend::VPTO) {
        appendVPTOBridgePasses(pm);
    }
    if (effectiveBackend == PTOBackend::EmitC) {
        pm.addPass(createNarrowUnusedMultiResultProvenancePass());
    }
    return success();
}

static LogicalResult populateMainLoweringPasses(
    PassManager& pm, PTOBackend effectiveBackend, const CompilePipelineState& state)
{
    const bool isA2A3 = state.isA2A3;
    const bool hasTileOpsToExpand = state.hasTileOpsToExpand;
    const PTOBuildLevel effectiveLevel = state.level;

    if (applySingleCorePipeline) {
        pm.addPass(pto::createCVApplySchedulePass(false, false));
    }

    // Prepared IR is the model's input. Do not repeat frontend normalization,
    // fusion or scratch materialization after its semantic digest was checked.
    if (cvApplyVF) {
        pm.addPass(pto::createCVValidateVFPass());
        pm.addPass(pto::createCVApplySchedulePass(cvAnalyzeSchedule, cvDrainVFCalls));
        if (cvAnalyzeSchedule)
            return success();
        if (cvDrainBeforeFree)
            pm.addPass(std::make_unique<CVDrainBeforeFreePass>());
        pm.addNestedPass<func::FuncOp>(pto::createPTOVerifyTFreePass());
        return appendLateStorageAndSyncPasses(pm, effectiveBackend, state);
    }

    // Rank-2 → rank-5 view canonicalization is currently gated on the VPTO
    // backend to limit blast radius.  A3/A5 EmitC codegen already pads strides
    // to rank-5 via InferPTOLayout and buildGlobalTensorShapeAndStride, so it
    // does not need the canonicalization pass at the IR level.  When VPTO
    // validation is complete and the pass is proven stable, the gate can be
    // lifted to make it unconditional for all backends.
    if (effectiveBackend == PTOBackend::VPTO) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOCanonicalizeIRPass());
    }
    pm.addPass(createSerialFrontendPipeLoweringPass());
    pm.addPass(pto::createPTOInferValidatePipeInitPass());
    OpPassManager& pipePM = state.syncInBackendChildren ? pm.nest<ModuleOp>() : pm;
    pipePM.addNestedPass<mlir::func::FuncOp>(pto::createLoweringSyncToPipePass());
    if (!disableInferLayout) {
        pm.addPass(pto::createInferPTOLayoutPass());
    }
    // PTOViewToMemref is generic view lowering required by both backends; keep it
    // outside the local-memory planning gate so default A2/A3 EmitC still lowers
    // pto.make_tensor_view before backend legalization.
    if (!isA2A3) {
        pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOA5NormalizeTMovPass());
    }
    // PTODSL legality discovery happens on tile-native PTO IR before fusion.
    // Fusion may later filter the ordered `candidates` array; ExpandTileOp
    // consumes the first candidate that remains.
    if (!isA2A3 && effectiveBackend == PTOBackend::VPTO && hasTileOpsToExpand) {
        pm.addPass(pto::createInsertTemplateAttributesPass());
    }

    if (failed(appendFusionFrontendPasses(pm, isA2A3, state.enableA5EmitCFusionPath, state.enableA5VPTOFusionPath))) {
        return failure();
    }

    pm.addNestedPass<mlir::func::FuncOp>(pto::createPTOMaterializeImplicitTmpPass(
        effectiveLevel == PTOBuildLevel::Level3, effectiveBackend == PTOBackend::EmitC));
    pm.addNestedPass<mlir::func::FuncOp>(pto::createPTORematerializeFixpipeVectorQuantPass());

    if (cvPrepareVF) {
        pm.addPass(pto::createCVOutlineVFPass());
        pm.addPass(std::make_unique<PrepareCVVFPass>());
        return success();
    }
    return appendLateStorageAndSyncPasses(pm, effectiveBackend, state);
}

// Backend-agnostic cleanup after the shared lowering. --emit-pto-ir stops
// before this segment: the IR dump reflects the shared lowering only.
static LogicalResult appendMainLoweringTailPasses(PassManager& pm, PTOBackend effectiveBackend)
{
    pm.addPass(createCSEPass());
    // PTODSL backend helpers already use the tile-native ABI.
    pm.addPass(pto::createPTOInlineBackendHelpersPass());
    if (effectiveBackend == PTOBackend::EmitC) {
        pm.addPass(createNarrowUnusedMultiResultProvenancePass());
        // The EmitC path has no address-analysis consumer, so erase the
        // value-only `pto.assume_divisible` fact ops before the seam dump and the
        // EmitC conversion. The VPTO path erases them after `vmi-to-vpto`.
        pm.addPass(pto::createPTOEraseAssumeDivisiblePass());
    }
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    return applyConfiguredPassManagerCLOptions(pm, "main PTOAS pipeline");
}

// Runs the populated mainline pipeline for the VPTO backend, emits the seam
// IR dumps, hands off to the VPTO backend pipeline, and produces the result.
static LogicalResult finishVPTOMainPipeline(
    OwningOpRef<ModuleOp>& module, PassManager& pm, PTOASCompileResult& result, PTOASContext& context,
    bool emitVPTOHostStub, bool hasTileOpsToExpand, bool& handled, int& exitCode)
{
    if (failed(pm.run(*module))) {
        llvm::errs() << "Error: Pass execution failed.\n";
        return failure();
    }

    if (ptoPrintSeamIR) {
        printSharedPreBackendSeamIR(*module);
    }
    if (ptoPrintSeamIR) {
        module->print(llvm::errs());
        llvm::errs() << "\n";
    }
    if (failed(emitSharedPreBackendSeamIR(*module, ptoSeamIRFile))) {
        return failure();
    }

    if (failed(runVPTOBackendPipeline(module, hasTileOpsToExpand))) {
        return failure();
    }
    // Preserve the final physical instruction program from this compilation.
    // Models must not substitute a second compilation's VF/synchronization.
    if (!result.cvFeedbackText.empty()) {
        auto feedback = llvm::json::parse(result.cvFeedbackText);
        if (!feedback || !feedback->getAsObject())
            return failure();
        std::string text;
        llvm::raw_string_ostream out(text);
        module->print(out, OpPrintingFlags().printGenericOpForm());
        out.flush();
        (*feedback->getAsObject())["final_vpto_ir"] = text;
        (*feedback->getAsObject())["final_vpto_ir_sha256"] =
            llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)), true);
        result.cvFeedbackText.clear();
        llvm::raw_string_ostream encoded(result.cvFeedbackText);
        encoded << llvm::formatv("{0:2}", *feedback);
        encoded.flush();
    }
    handled = true;
    exitCode = emitVPTOBackendResult(
        *module, result, emitVPTOHostStub, resolveEffectiveCANNVersion(context.getCANNVersionOrDefault()));
    return success();
}

static LogicalResult runMainLoweringPipeline(
    OwningOpRef<ModuleOp>& module, PTOASContext& context, PTOBackend effectiveBackend,
    const CompilePipelineState& state, PTOASCompileResult& result, bool emitVPTOHostStub, bool& handled, int& exitCode)
{
    handled = false;
    exitCode = 0;
    const bool hasTileOpsToExpand = state.hasTileOpsToExpand;

    // Main PassManager
    PassManager pm(module->getContext());
    if (failed(applyPassManagerCLOptions(pm))) {
        return failure();
    }
    if (failed(populateMainLoweringPasses(pm, effectiveBackend, state))) {
        return failure();
    }
    if (cvApplyVF && !cvFeedbackPath.empty()) {
        result.cvFeedbackPath = cvFeedbackPath;
        pm.addPass(std::make_unique<CaptureCVFeedbackPass>(&result.cvFeedbackText));
    }

    // --emit-pto-ir dumps the module after the shared lowering segment only;
    // the backend tail (CSE / helper inlining) is intentionally not run.
    if (emitMlirIR) {
        if (failed(pm.run(*module))) {
            llvm::errs() << "Error: Pass execution failed.\n";
            return failure();
        }
        if (cvAnalyzeSchedule)
            (*module)->setAttr("pto.cv.analysis_only", UnitAttr::get(module->getContext()));
        if (cvPrepareVF) {
            (*module)->setAttr(
                "pto.cv.prepared_cann",
                cvCANNIdentity(module->getContext(), resolveEffectiveCANNVersion(context.getCANNVersionOrDefault())));
            (*module)->setAttr(
                "pto.cv.prepared_digest", StringAttr::get(module->getContext(), cvPreparedContentDigest(*module)));
        }
        result.kind = PTOASCompileResultKind::Text;
        llvm::raw_string_ostream os(result.textOutput);
        // Pipe flag bases are assigned later by PlanMemory. Generic assembly is
        // required for a lossless checkpoint while these optional fields are absent.
        if (cvPrepareVF || cvAnalyzeSchedule)
            module->print(os, OpPrintingFlags().printGenericOpForm());
        else
            module->print(os);
        os.flush();
        handled = true;
        exitCode = 0;
        return success();
    }

    if (failed(appendMainLoweringTailPasses(pm, effectiveBackend))) {
        return failure();
    }

    if (effectiveBackend == PTOBackend::VPTO) {
        return finishVPTOMainPipeline(
            module, pm, result, context, emitVPTOHostStub, hasTileOpsToExpand, handled, exitCode);
    }

    if (failed(pm.run(*module))) {
        llvm::errs() << "Error: Pass execution failed.\n";
        return failure();
    }
    return success();
}

// A direct launch or a SIMD adapter can write GM using only low-level
// operations such as pto.stg. Neither requires TileOp expansion.
static bool needsVPTOCallSync(ModuleOp module, StringRef arch)
{
    if (arch != "a5" || (!enableInsertSync && !enableUnifiedSync)) {
        return false;
    }
    WalkResult result = module.walk([](Operation* op) {
        if (auto call = dyn_cast<func::CallOp>(op)) {
            return pto::lookupVectorSyncHelper(call) ? WalkResult::interrupt() : WalkResult::advance();
        }
        auto launch = dyn_cast<pto::SimtLaunchOp>(op);
        // The serial module walk can inspect the SIMT callee's body.
        const bool needsSync = launch && pto::needsVectorLaunchSync(launch, true);
        return needsSync ? WalkResult::interrupt() : WalkResult::advance();
    });
    return result.wasInterrupted();
}

// The VPTO fast path skips both TileOp expansion and automatic synchronization.
static int runVPTOSkipMainlinePipeline(
    OwningOpRef<ModuleOp>& module, PTOASContext& context, const CompilePipelineState& state, PTOASCompileResult& result,
    bool emitVPTOHostStub)
{
    if (ptoPrintSeamIR || !ptoSeamIRFile.empty()) {
        llvm::errs() << "Error: shared pre-backend seam IR is unavailable when "
                        "skipping the shared PTO-to-VPTO lowering pipeline.\n";
        return 1;
    }
    // The mainline pipeline is skipped here, so the bridge runs on its own.
    PassManager bridgePM(module->getContext());
    bridgePM.enableVerifier();
    appendVPTOBridgePasses(bridgePM);
    if (failed(applyConfiguredPassManagerCLOptions(bridgePM, "VPTO bridge pipeline"))) {
        return 1;
    }
    if (failed(bridgePM.run(*module))) {
        llvm::errs() << "Error: VPTO bridge pipeline failed.\n";
        return 1;
    }
    if (failed(runVPTOBackendPipeline(module, state.hasTileOpsToExpand))) {
        return 1;
    }
    return emitVPTOBackendResult(
        *module, result, emitVPTOHostStub, resolveEffectiveCANNVersion(context.getCANNVersionOrDefault()));
}

static LogicalResult runEmitCPreparationPipeline(OwningOpRef<ModuleOp>& module, llvm::StringRef arch)
{
    PassManager emitcPM(module->getContext());
    emitcPM.enableVerifier();
    if (isA2A3Arch(arch)) {
        emitcPM.addPass(pto::createEmitPTOManualPass(pto::PTOArch::A3));
    } else {
        emitcPM.addPass(pto::createEmitPTOManualPass(pto::PTOArch::A5));
    }
    emitcPM.addPass(std::make_unique<FormEmitCExpressionsCompatPass>());
    emitcPM.addPass(mlir::createCSEPass());
    if (failed(applyConfiguredPassManagerCLOptions(emitcPM, "EmitC backend pipeline"))) {
        return failure();
    }
    if (failed(emitcPM.run(*module))) {
        llvm::errs() << "Error: Pass execution failed.\n";
        return failure();
    }
    return success();
}

// Post-process the emitted C++ text. Markers, provenance comments, and scalar
// constant hoisting must run in this fixed order.
static void runCppPostRewrites(std::string& cppOutput)
{
    rewriteTileGetSetValueMarkers(cppOutput);
    rewriteAsyncEventMarkers(cppOutput);
    rewritePtrScalarMarkers(cppOutput);
    rewriteScalarGMStoreFlushMarkers(cppOutput);
    rewriteEventIdArrayMarkers(cppOutput);
    rewriteGlobalTensorMetadataMarkers(cppOutput);
    pto::rewriteLastUseMarkersInCpp(cppOutput);
    rewriteAddPtrTraceMarkers(cppOutput, emitAddPtrTrace);
    rewriteMalformedVerbatimSemicolons(cppOutput);
    rewriteScalarConstantDecls(cppOutput);
    rewriteHoistedGlobalTensorDecls(cppOutput);
    rewriteNameHintMarkers(cppOutput);
}

static int runEmitCTextEmission(
    OwningOpRef<ModuleOp>& module, const CompilePipelineState& state, PTOASCompileResult& result)
{
    if (ptoPrintSeamIR) {
        printSharedPreBackendSeamIR(*module);
    }
    if (failed(emitSharedPreBackendSeamIR(*module, ptoSeamIRFile))) {
        return 1;
    }

    narrowUnusedMultiResultProvenanceLocs(module.get());
    splitDerivedSingleResultProvenanceLocs(module.get());

    if (failed(runEmitCPreparationPipeline(module, state.arch))) {
        return 1;
    }

    applyFunctionBlockArgNameHintsToEmitC(*module, state.functionBlockArgHints);
    splitDerivedSingleResultProvenanceLocs(module.get());
    dropEmptyEmitCExpressions(module.get());
    materializeControlFlowOperands(module.get());
    normalizeEmitCIntegerAttrsForCppEmission(module.get());
    if (failed(reorderEmitCFunctions(module.get()))) {
        llvm::errs() << "Error: Failed to order emitted functions for C++ emission.\n";
        return 1;
    }
    annotateEmitCProvenanceHints(*module);

    // Emit C++ to string, then post-process, then hand the text to the caller.
    std::string cppOutput;
    llvm::raw_string_ostream cppOS(cppOutput);
    // CFG-style lowering (e.g. scf.while -> cf.br/cf.cond_br) may introduce
    // multiple blocks, requiring variables to be declared at the top for valid
    // C++ emission.
    const bool declareVariablesAtTop = shouldDeclareVariablesAtTop(*module);
    if (failed(emitc::translateToCpp(*module, cppOS, declareVariablesAtTop))) {
        llvm::errs() << "Error: Failed to emit C++.\n";
        return 1;
    }
    cppOS.flush();
    runCppPostRewrites(cppOutput);

    result.kind = PTOASCompileResultKind::Text;
    result.textOutput = std::move(cppOutput);
    return 0;
}

static LogicalResult validateCVOptions(
    ModuleOp module, PTOASContext& context, PTOBackend effectiveBackend, const CompilePipelineState& state)
{
    // These helpers bypass standalone memory planning and synchronization.
    // Accept them only when the whole paired checkpoint is validated.
    if (!cvApplyVF && module
                          .walk([](func::FuncOp function) {
                              return function->hasAttr("pto.cv.prepared_vf") ? WalkResult::interrupt() :
                                                                               WalkResult::advance();
                          })
                          .wasInterrupted()) {
        module.emitError("prepared VF helper requires --cv-apply-vf with its complete checkpoint");
        return failure();
    }
    if (applySingleCorePipeline) {
        if (cvApplyVF || cvPrepareVF || cvAnalyzeSchedule || !enableInsertSync) {
            module.emitError("single-core pipeline requires insert-sync and cannot use CV preparation/application");
            return failure();
        }
        if (!module
                 .walk([](scf::ForOp loop) {
                     return loop->hasAttr("pto.pipeline.single_core") ? WalkResult::interrupt() : WalkResult::advance();
                 })
                 .wasInterrupted()) {
            module.emitError("single-core pipeline requires an annotated single-core loop");
            return failure();
        }
    }
    if (cvTestWithoutVecScopeMemBar &&
        (!cvApplyVF || cvAnalyzeSchedule || enableVecScopeMemBar || enableVecScopeMemBarAll)) {
        module->emitError("CV membar experiment requires CV apply with both vecscope membar insertion passes disabled");
        return failure();
    }
    if (cvPrepareVF || cvApplyVF) {
        if (cvPrepareVF == cvApplyVF || state.arch != "a5" || effectiveBackend != PTOBackend::VPTO ||
            state.level != PTOBuildLevel::Level2 || failed(getConfiguredVmiLoadSafetyPolicy()) ||
            !state.opFusionEnabled || (cvPrepareVF && !emitMlirIR) ||
            (cvApplyVF && (!enableInsertSync || (!enableVecScopeMemBar && !cvTestWithoutVecScopeMemBar)))) {
            module->emitError(
                "CV VF integration requires separate A5 level2 VMI VPTO phases; "
                "prepare requires emit-pto-ir; apply requires InsertSync and vecscope membar");
            return failure();
        }
        if (cvPrepareVF && module->hasAttr("pto.cv.prepared")) {
            module->emitError("input VF is already prepared");
            return failure();
        }
        if (cvApplyVF &&
            module->getAttrOfType<StringAttr>("pto.cv.prepared") != StringAttr::get(module->getContext(), "1.0")) {
            module->emitError("CV apply requires a prepared VF input");
            return failure();
        }
        if (cvApplyVF) {
            auto digest = module->getAttrOfType<StringAttr>("pto.cv.prepared_digest");
            if (!digest || digest.getValue() != cvPreparedContentDigest(module) ||
                module->getAttr("pto.cv.prepared_cann") !=
                    cvCANNIdentity(
                        module->getContext(), resolveEffectiveCANNVersion(context.getCANNVersionOrDefault()))) {
                module->emitError("prepared VF program, target or CANN identity does not match");
                return failure();
            }
        }
    } else if (module->hasAttr("pto.cv.prepared")) {
        module->emitError("prepared CV input requires --cv-apply-vf");
        return failure();
    }
    if (!cvDrainVFCalls && !cvApplyVF) {
        module->emitError("cv-drain-vf-calls=false requires --cv-apply-vf");
        return failure();
    }
    if (cvAnalyzeSchedule && (!cvApplyVF || !emitMlirIR || !cvFeedbackPath.empty())) {
        module->emitError("cv-analyze-schedule requires cv-apply-vf and emit-pto-ir without feedback");
        return failure();
    }
    if (!cvFeedbackPath.empty() && !cvApplyVF) {
        module->emitError("cv-feedback requires cv-apply-vf");
        return failure();
    }
    if (cvDrainBeforeFree && (!cvApplyVF || cvAnalyzeSchedule)) {
        module->emitError("cv-drain-before-free requires candidate compilation with cv-apply-vf");
        return failure();
    }

    if (!cvFeedbackPath.empty() && (cvFeedbackPath == "-" || cvFeedbackPath == context.getOutputPath())) {
        module->emitError("cv-feedback requires a distinct output file");
        return failure();
    }
    return success();
}

int mlir::pto::compilePTOASModule(
    OwningOpRef<ModuleOp>& module, PTOASContext& context, PTOBackend effectiveBackend, PTOASCompileResult& result,
    bool emitVPTOHostStub)
{
    result.reset();
    CompilePipelineState state;
    const bool hasInvalidPipelineState =
        failed(initializeCompilePipelineState(module, context, effectiveBackend, state)) ||
        failed(validateFusionConfiguration(state, effectiveBackend));
    if (hasInvalidPipelineState) {
        return 1;
    }
    setFusionPipelineFlags(state, effectiveBackend);
    if (failed(validateCVOptions(*module, context, effectiveBackend, state))) {
        return 1;
    }
    if (failed(validateCompileOptions(*module, state.level))) {
        return 1;
    }
    if (failed(prepareCcuFusion(*module, state.arch == "a5" && effectiveBackend == PTOBackend::EmitC,
                                state.level != PTOBuildLevel::Level3))) {
        return 1;
    }
    if (emitMlirIR && llvm::any_of(module->getOps<func::FuncOp>(),
                                   [](func::FuncOp fn) { return fn->hasAttr("pto.ccu_decl"); })) {
        module->emitError("CCU fusion emits a single C++ source. Use pto-test-opt for an IR round trip");
        return 1;
    }
    if (!cvApplyVF && failed(runPreBackendNormalization(*module, effectiveBackend))) {
        return 1;
    }
    state.hasTileOpsToExpand = hasUnexpandedTileOps(*module);

    if (effectiveBackend == PTOBackend::VPTO) {
        // IR output can preserve a PTODSL container. Run sync and its oracles
        // on the children that own the symbols, just as object compilation does.
        const bool container = module->getOps<func::FuncOp>().empty();
        const bool syncCalls = (!state.hasTileOpsToExpand || container) && needsVPTOCallSync(*module, state.arch);
        if (!state.hasTileOpsToExpand && !syncCalls && !cvPrepareVF && !cvApplyVF && !applySingleCorePipeline) {
            return runVPTOSkipMainlinePipeline(module, context, state, result, emitVPTOHostStub);
        }
        state.syncInBackendChildren = container && syncCalls;
    }

    bool mainPipelineHandled = false;
    int mainPipelineExitCode = 0;
    LogicalResult mainPipelineResult = runMainLoweringPipeline(
        module, context, effectiveBackend, state, result, emitVPTOHostStub, mainPipelineHandled, mainPipelineExitCode);
    if (failed(mainPipelineResult)) {
        return 1;
    }
    if (mainPipelineHandled) {
        return mainPipelineExitCode;
    }
    if (effectiveBackend == PTOBackend::VPTO) {
        return 0;
    }
    return runEmitCTextEmission(module, state, result);
}
