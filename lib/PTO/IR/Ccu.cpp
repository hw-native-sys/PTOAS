// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/IR/Ccu.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include <cstdint>

using namespace mlir;
using namespace mlir::pto;

bool mlir::pto::inCcuFunction(Operation* op)
{
    auto func = op->getParentOfType<func::FuncOp>();
    return func && func->hasAttr("pto.ccu");
}

namespace {
bool isCollective(Operation* op) { return isa<TReduceOp, TBroadcastOp, CommTGatherOp, CommTScatterOp>(op); }

bool isTransfer(Operation* op) { return isa<TGetOp, TPutOp, TGetAsyncOp, TPutAsyncOp, TPutAsyncNotifyOp>(op); }

bool isSignal(Type type)
{
    auto ptr = dyn_cast<PtrType>(type);
    return ptr && ptr.getMemorySpace().getAddressSpace() == AddressSpace::GM &&
           ptr.getElementType().isSignlessInteger(32);
}

struct View {
    Type element;
    ArrayRef<int64_t> shape;
    Attribute layout;

    static View of(Type type)
    {
        if (auto view = dyn_cast<TensorViewType>(type)) {
            return {view.getElementType(), view.getShape(), view.getLayout()};
        }
        if (auto view = dyn_cast<PartitionTensorViewType>(type)) {
            return {view.getElementType(), view.getShape(), view.getLayout()};
        }
        return {};
    }

    bool supportedElement() const
    {
        return element.isInteger(8) || element.isInteger(16) || element.isInteger(32) || element.isInteger(64) ||
               element.isF16() || element.isBF16() || element.isF32() || element.isF64() ||
               isPTOFloat8E4M3LikeType(element) || isPTOFloat8E5M2LikeType(element);
    }

    bool valid() const
    {
        if (!element || shape.empty() || shape.size() > 5 || !supportedElement()) {
            return false;
        }
        if (layout && (!isa<LayoutAttr>(layout) || cast<LayoutAttr>(layout).getLayout() != Layout::ND)) {
            return false;
        }
        uint64_t size = 1;
        for (int64_t extent : shape) {
            if (!ShapedType::isDynamic(extent)) {
                if (extent <= 0 || uint64_t(extent) > UINT32_MAX / size) {
                    return false;
                }
                size *= extent;
            }
        }
        return true;
    }

    std::optional<uint64_t> bytes() const
    {
        uint64_t size = element.getIntOrFloatBitWidth() / 8;
        for (int64_t extent : shape) {
            if (ShapedType::isDynamic(extent)) {
                return std::nullopt;
            }
            size *= extent;
        }
        return size;
    }
};

std::optional<int64_t> constant(Value value)
{
    if (!value) {
        return std::nullopt;
    }
    // arith.constant uses signless integers. PTO commonly reinterprets i32
    // constants as ui32 rank/peer arguments without changing their bits.
    auto type = dyn_cast<IntegerType>(value.getType());
    while (auto castOp = value.getDefiningOp<UnrealizedConversionCastOp>()) {
        if (!type || castOp->getNumOperands() != 1 || castOp->getNumResults() != 1 ||
            !castOp->getOperand(0).getType().isInteger(type.getWidth())) {
            return std::nullopt;
        }
        value = castOp->getOperand(0);
    }
    llvm::APInt integer;
    if (matchPattern(value, m_ConstantInt(&integer)) && integer.getBitWidth() <= 64) {
        if (type && type.isUnsigned() && integer.getBitWidth() < 64) {
            return integer.getZExtValue();
        }
        return integer.getSExtValue();
    }
    return std::nullopt;
}

// A dynamically typed GM view may still have constant extents at its use.
SmallVector<int64_t> effectiveShape(Value value)
{
    SmallVector<int64_t> shape(View::of(value.getType()).shape);
    ValueRange sizes;
    if (auto part = value.getDefiningOp<PartitionViewOp>()) {
        sizes = part.getSizes();
    } else if (auto make = value.getDefiningOp<MakeTensorViewOp>()) {
        sizes = make.getShape();
    }
    for (auto [extent, size] : llvm::zip(shape, sizes)) {
        if (auto known = constant(size)) {
            extent = *known;
        }
    }
    return shape;
}

std::optional<uint64_t> effectiveBytes(Value value)
{
    auto view = View::of(value.getType());
    auto shape = effectiveShape(value);
    view.shape = shape;
    return view.valid() ? view.bytes() : std::nullopt;
}

SmallVector<int64_t> normalizedShape(CommGroupType group)
{
    auto shape = View::of(group.getView()).shape;
    SmallVector<int64_t> shape5D(5 - shape.size(), 1);
    shape5D.append(shape.begin(), shape.end());
    return shape5D;
}

// Both layout and alias checks need the values on every incoming path.
// A loop may execute zero times, or carry a new view through its yield.
void appendIncoming(Value value, SmallVectorImpl<Value>& pending)
{
    auto appendYield = [&](Region& region, unsigned index) {
        if (region.empty() || region.front().empty()) {
            return;
        }
        auto yield = dyn_cast<scf::YieldOp>(region.front().back());
        if (yield && index < yield.getNumOperands()) {
            pending.push_back(yield.getOperand(index));
        }
    };
    if (auto select = value.getDefiningOp<arith::SelectOp>()) {
        pending.push_back(select.getTrueValue());
        pending.push_back(select.getFalseValue());
    } else if (auto branch = value.getDefiningOp<scf::IfOp>()) {
        unsigned index = cast<OpResult>(value).getResultNumber();
        appendYield(branch.getThenRegion(), index);
        appendYield(branch.getElseRegion(), index);
    } else if (auto loop = value.getDefiningOp<scf::ForOp>()) {
        unsigned index = cast<OpResult>(value).getResultNumber();
        if (!loop.getRegion().empty() && index < loop.getRegionIterArgs().size()) {
            pending.push_back(loop.getRegionIterArgs()[index]);
        }
    } else if (auto arg = dyn_cast<BlockArgument>(value)) {
        auto loop = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
        if (loop && arg.getArgNumber() > 0 && arg.getArgNumber() <= loop.getInitArgs().size()) {
            unsigned index = arg.getArgNumber() - 1;
            pending.push_back(loop.getInitArgs()[index]);
            appendYield(loop.getRegion(), index);
        }
    }
}

// PartitionView preserves the parent's physical strides. Only dimensions
// participating in the slice contribute to the expected dense stride.
LogicalResult verifyViewSource(Operation* op, MakeTensorViewOp make, View slice)
{
    if (make.getPtr().getType().getMemorySpace().getAddressSpace() != AddressSpace::GM) {
        return op->emitOpError("CCU requires GM storage");
    }
    if (make.getLayoutAttr() && make.getLayoutAttr().getLayout() != Layout::ND) {
        return op->emitOpError("requires ND layout on the source view");
    }
    if (make.getStrides().size() != slice.shape.size()) {
        return op->emitOpError("requires one stride per CCU view dimension");
    }
    int64_t stride = 1;
    for (int dim = int(slice.shape.size()) - 1; dim >= 0; --dim) {
        auto actual = constant(make.getStrides()[dim]);
        int64_t extent = slice.shape[dim];
        if (ShapedType::isDynamic(extent)) {
            break;
        }
        if (extent != 1 && actual && *actual != stride) {
            return op->emitOpError("requires a contiguous ND slice");
        }
        stride *= extent;
    }
    return success();
}

LogicalResult verifyViewOrigin(Operation* op, Value value)
{
    View slice = View::of(value.getType());
    if (!slice.valid()) {
        return op->emitOpError("requires a 1-5D ND GM view with 1..UINT32_MAX elements");
    }
    auto shape = effectiveShape(value);
    slice.shape = shape;
    if (!slice.valid()) {
        return op->emitOpError("requires 1..UINT32_MAX elements in the CCU slice");
    }
    // A partition can itself slice a selected parent. Keep the shape of
    // the outermost slice while checking every parent's physical strides.
    SmallVector<Value> pending{value};
    llvm::DenseSet<Value> visited;
    while (!pending.empty()) {
        Value next = pending.pop_back_val();
        if (!visited.insert(next).second) {
            continue;
        }
        if (auto part = next.getDefiningOp<PartitionViewOp>()) {
            auto layout = View::of(part.getSource().getType()).layout;
            if (layout && (!isa<LayoutAttr>(layout) || cast<LayoutAttr>(layout).getLayout() != Layout::ND)) {
                return op->emitOpError("requires an ND parent view");
            }
            pending.push_back(part.getSource());
        } else if (auto make = next.getDefiningOp<MakeTensorViewOp>()) {
            if (failed(verifyViewSource(op, make, slice))) {
                return failure();
            }
        } else {
            appendIncoming(next, pending);
        }
    }
    return success();
}

LogicalResult verifyView(Operation* op, Value value)
{
    SmallVector<Value> pending{value};
    llvm::DenseSet<Value> visited;
    while (!pending.empty()) {
        Value next = pending.pop_back_val();
        if (!visited.insert(next).second) {
            continue;
        }
        auto before = pending.size();
        appendIncoming(next, pending);
        if (pending.size() == before && failed(verifyViewOrigin(op, next))) {
            return failure();
        }
    }
    return success();
}

LogicalResult verifyTransfer(Operation* op)
{
    if (op->getNumOperands() < 3) {
        return op->emitOpError("requires CCU destination, source and peer");
    }
    View dst = View::of(op->getOperand(0).getType());
    View src = View::of(op->getOperand(1).getType());
    if (!dst.valid() || !src.valid() || dst.element != src.element) {
        return op->emitOpError("requires ND GM views with the same element type");
    }
    if (auto bytes = src.bytes()) {
        if (*bytes % 8) {
            return op->emitOpError("CCU transfer size must be a multiple of 8 bytes");
        }
        if (auto capacity = dst.bytes(); capacity && *capacity < *bytes) {
            return op->emitOpError("CCU destination is smaller than source");
        }
    }
    return success();
}

template <typename Op>
LogicalResult checkAsync(Op op)
{
    if (!op.getDst() || !op.getSrc() || !op.getPeer() || op.getSession() ||
        !isa<CcuEventType>(op.getEvent().getType())) {
        return op.emitOpError("requires two views, peer, no session and a CCU event");
    }
    return verifyTransfer(op);
}

template <typename Op>
LogicalResult checkSync(Op op)
{
    if (!op.getPeer() || op.getPing() || op.getPong()) {
        return op.emitOpError("requires peer instead of staging buffers in pto.ccu");
    }
    return verifyTransfer(op);
}

template <typename Op>
LogicalResult checkCollective(Op op)
{
    Value src = op.getInputGroup();
    Value dst = op.getOutputGroup();
    if (!src || !dst || !op.getEvent() || op->getNumOperands() != 2 + op.getDeps().size()) {
        return op.emitOpError("requires two CCU groups, optional dependencies and a CCU event");
    }
    if (src == dst || src.getType() != dst.getType()) {
        return op.emitOpError("requires distinct input/output groups of the same type");
    }
    auto group = cast<CommGroupType>(src.getType());
    if (op.getRoot() && *op.getRoot() >= group.getRanks()) {
        return op.emitOpError("CCU root outside group");
    }
    return success();
}

LogicalResult verifySignalStage(Operation* op)
{
    unsigned first = isa<TPutAsyncNotifyOp>(op) ? 2 : 0;
    if (!isSignal(op->getOperand(first).getType()) || !op->getOperand(first + 1).getType().isSignlessInteger(32)) {
        return op->emitOpError("CCU signal requires a GM i32 pointer and an i32 value");
    }
    if (auto notify = dyn_cast<TNotifyOp>(op)) {
        if (!notify.getPeer() || notify.getNotifyOp() != NotifyOp::Set) {
            return op->emitOpError("CCU notification requires peer and Set");
        }
    } else if (auto put = dyn_cast<TPutAsyncNotifyOp>(op)) {
        if (put.getNotifyOp() != NotifyOp::Set) {
            return op->emitOpError("CCU PutNotify requires Set");
        }
        return verifyTransfer(op);
    } else {
        auto cmp = isa<TWaitOp>(op) ? cast<TWaitOp>(op).getCmp() : cast<TTestOp>(op).getCmp();
        if (cmp != WaitCmp::EQ && cmp != WaitCmp::NE) {
            return op->emitOpError("CCU signal comparison requires EQ or NE");
        }
    }
    return success();
}
} // namespace

LogicalResult CommGroupType::verify(function_ref<InFlightDiagnostic()> emitError, int64_t ranks, Type type)
{
    if (ranks < 1 || ranks > 16) {
        return emitError() << "CCU group requires 1..16 ranks";
    }
    auto view = View::of(type);
    if (!view.valid() || !view.element.isF16()) {
        return emitError() << "CCU group requires an ND FP16 GM view with 1..UINT32_MAX elements";
    }
    return success();
}

LogicalResult MakeGroupOp::verify()
{
    auto group = getGroup().getType();
    if (inCcuFunction(*this) || getMembers().size() != size_t(group.getRanks())) {
        return emitOpError("requires one AIV member per rank");
    }
    if (auto root = constant(getRoot()); root && (*root < 0 || *root >= group.getRanks())) {
        return emitOpError("CCU root outside group");
    }
    for (Value member : getMembers()) {
        if (member.getType() != group.getView()) {
            return emitOpError("member type must match the CCU group view type");
        }
        if (failed(verifyView(*this, member))) {
            return failure();
        }
    }
    return success();
}

LogicalResult ScratchLikeOp::verify()
{
    if (!inCcuFunction(*this) || !isa<BlockArgument>(getGroup())) {
        return emitOpError("requires an external group parameter of pto.ccu");
    }
    return success();
}

LogicalResult GroupAtOp::verify()
{
    auto group = getGroup().getType();
    if (!inCcuFunction(*this) || !isa<BlockArgument>(getGroup()) || getView().getType() != group.getView()) {
        return emitOpError("requires an external CCU group and matching member type");
    }
    if (getView().use_empty()) {
        return emitOpError("unused CCU group index");
    }
    if (auto index = constant(getRank()); index && (*index < 0 || *index >= group.getRanks())) {
        return emitOpError("rank index outside CCU group");
    }
    return success();
}

void TPutAsyncNotifyOp::getEffects(SmallVectorImpl<MemoryEffects::EffectInstance>& effects)
{
    effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable());
    effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable());
    effects.emplace_back(MemoryEffects::Write::get(), &getSignalMutable());
}

LogicalResult TPutAsyncNotifyOp::verify() { return verifyCcuStage(*this); }

LogicalResult mlir::pto::verifyCcuStage(Operation* op)
{
    if (!inCcuFunction(op)) {
        return op->emitOpError("CCU form requires an enclosing pto.ccu function");
    }
    if (auto get = dyn_cast<TGetAsyncOp>(op)) {
        if (get.getScratch() || get.getCqePolicyAttr() || get.getSubmitModeAttr() || get.getBatchSizeAttr() ||
            get.getPostOk()) {
            return op->emitOpError("CCU does not accept URMA controls, scratch or post status");
        }
        return checkAsync(get);
    }
    if (auto put = dyn_cast<TPutAsyncOp>(op)) {
        return checkAsync(put);
    }
    if (auto get = dyn_cast<TGetOp>(op)) {
        return checkSync(get);
    }
    if (auto put = dyn_cast<TPutOp>(op)) {
        if (put.getAtomicType() != AtomicType::AtomicNone) {
            return op->emitOpError("CCU does not support atomic put");
        }
        return checkSync(put);
    }
    if (auto reduce = dyn_cast<TReduceOp>(op)) {
        return checkCollective(reduce);
    }
    if (auto broadcast = dyn_cast<TBroadcastOp>(op)) {
        return checkCollective(broadcast);
    }
    if (auto gather = dyn_cast<CommTGatherOp>(op)) {
        return checkCollective(gather);
    }
    if (auto scatter = dyn_cast<CommTScatterOp>(op)) {
        return checkCollective(scatter);
    }
    return verifySignalStage(op);
}

namespace {
bool isReservedCcuName(StringRef name)
{
    // PTO-ISA recognizes unqualified calls lexically, including device
    // intrinsics. A collision here could turn a barrier into a submission.
    static constexpr StringLiteral intrinsics =
        " defined set_mask_norm set_vector_mask ptoas_auto_sync_tail set_flag wait_flag set_ffts_base_addr "
        "get_ctrl set_ctrl sbitset0 sbitset1 "
        "get_block_idx get_block_num get_subblockid get_subblockdim get_l2_cache_offset ";
    return name.starts_with("PTOAS__") || intrinsics.contains((" " + name + " ").str());
}

bool validName(StringRef name)
{
    static constexpr StringLiteral reserved =
        " alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t "
        "class compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield "
        "decltype default delete do double dynamic_cast else enum explicit export extern false float for friend "
        "goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private "
        "protected public register reinterpret_cast requires return short signed sizeof static static_assert "
        "static_cast struct switch template this thread_local throw true try typedef typeid typename union "
        "unsigned using virtual void volatile wchar_t while xor xor_eq pipe_barrier dcci dsb trap Signal "
        "ParallelGroup GlobalTensor CcuEvent PtoCcuRoot PtoCcuRequire ";
    return !reserved.contains((" " + name + " ").str()) && !name.empty() &&
           (llvm::isAlpha(name.front()) || name.front() == '_') && !name.starts_with("ptoCcuContext_") &&
           llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; });
}

// A program's groups share one submission type. Track ownership, roots and
// scratch writes across the entire straight-line stage sequence.
struct ProgramGroups {
    SmallVector<Value> values;
    llvm::DenseSet<Value> used;
    llvm::DenseMap<Value, IntegerAttr> roots;
    llvm::DenseMap<Value, std::pair<bool, IntegerAttr>> owners;
    llvm::DenseMap<Value, Operation*> writers;
    SmallVector<int64_t> collectiveShape;

    LogicalResult collectArguments(func::FuncOp fn)
    {
        int64_t ranks = 0;
        for (auto arg : fn.getArguments()) {
            Type type = arg.getType();
            if (auto group = dyn_cast<CommGroupType>(type)) {
                if (ranks && ranks != group.getRanks()) {
                    return fn.emitOpError("all CCU groups must have the same rank count");
                }
                ranks = group.getRanks();
                values.push_back(arg);
            } else if (
                !View::of(type).valid() && !isSignal(type) && !type.isSignlessInteger(32) &&
                !type.isUnsignedInteger(32)) {
                return fn.emitOpError("unsupported CCU argument, expected group, GM view, signal, i32 or ui32");
            }
        }
        if (values.size() > 8) {
            return fn.emitOpError("at most 8 external CCU groups are supported");
        }
        return success();
    }

    LogicalResult verifySource(Operation& op, Value src, IntegerAttr root)
    {
        if (!src.getDefiningOp<ScratchLikeOp>()) {
            return success();
        }
        Operation* prev = writers.lookup(src);
        if (!prev) {
            return op.emitOpError("uninitialized CCU scratch group");
        }
        if (isa<TReduceOp>(prev) && prev->hasAttr("root") &&
            (!isa<TBroadcastOp>(op) || prev->getAttr("root") != root)) {
            return op.emitOpError("fixed-root scratch reduction requires broadcast from the same root");
        }
        return success();
    }

    LogicalResult recordCollective(Operation& op)
    {
        if (op.getNumOperands() < 2) {
            return op.emitOpError("expected two CCU groups");
        }
        Value src = op.getOperand(0);
        Value dst = op.getOperand(1);
        // SubmitCcuProgramViews binds all stages with a single Gm template
        // type, including stages connected only by an event dependency.
        if (auto group = dyn_cast<CommGroupType>(src.getType())) {
            auto shape = normalizedShape(group);
            if (!collectiveShape.empty() && collectiveShape != shape) {
                return op.emitOpError("CCU collectives require the same normalized GM shape across stages");
            }
            collectiveShape = std::move(shape);
        }
        bool reverse = isa<TBroadcastOp, CommTScatterOp>(op);
        Value bound = reverse ? dst : src;
        auto root = op.getAttrOfType<IntegerAttr>("root");
        if (!roots.try_emplace(bound, root).second && roots.lookup(bound) != root) {
            return op.emitOpError("incompatible roots for the same CCU group");
        }
        for (Value group : {src, dst}) {
            bool rootOwned = group == src ? isa<CommTScatterOp>(op) : isa<CommTGatherOp>(op);
            auto owner = std::make_pair(rootOwned, rootOwned ? root : IntegerAttr());
            if (!owners.try_emplace(group, owner).second && owners.lookup(group) != owner) {
                return op.emitOpError("incompatible rank ownership for CCU group");
            }
            used.insert(group);
        }
        if (failed(verifySource(op, src, root))) {
            return failure();
        }
        writers[dst] = &op;
        return success();
    }
};

struct StageSequence {
    ProgramGroups groups;
    llvm::DenseSet<Value> events;
    Operation* last = nullptr;
    unsigned count = 0;
    bool waited = false;

    LogicalResult verifyDependencies(Operation& op, bool routed)
    {
        unsigned deps = 0;
        for (Value value : op.getOperands()) {
            if (isa<CcuEventType>(value.getType())) {
                if (!events.contains(value)) {
                    return op.emitOpError("CCU dependency must refer to an earlier stage");
                }
                ++deps;
            }
        }
        if (!routed &&
            (deps != unsigned(last != nullptr) || (deps && op.getOperands().back().getDefiningOp() != last))) {
            return op.emitOpError("collective must consume exactly the immediately preceding CCU event");
        }
        return success();
    }

    LogicalResult visit(Operation& op, bool routed)
    {
        if (isa<ScratchLikeOp>(op) && op.getNumResults() == 1) {
            groups.values.push_back(op.getResult(0));
            return success();
        }
        if (isa<GroupAtOp>(op) && op.getNumOperands() == 2) {
            groups.used.insert(op.getOperand(0));
            return success();
        }
        if (!isCollective(&op) && !isTransfer(&op) && !isa<TNotifyOp, TWaitOp, TTestOp>(op)) {
            return op.emitOpError("only straight-line CCU communication is allowed inside pto.ccu");
        }
        if (count >= 4) {
            return op.emitOpError("at most 4 CCU stages are supported");
        }
        if (last && isa<TTestOp>(last)) {
            return op.emitOpError("CCU test must be the final stage");
        }
        if (isCollective(&op)) {
            if (waited) {
                return op.emitOpError("collective cannot follow a bounded CCU wait");
            }
            if (failed(groups.recordCollective(op))) {
                return failure();
            }
        }
        if (failed(verifyDependencies(op, routed))) {
            return failure();
        }
        for (Value result : op.getResults()) {
            events.insert(result);
        }
        waited |= isa<TWaitOp>(op);
        last = &op;
        ++count;
        return success();
    }

    LogicalResult verifyResult(func::FuncOp fn)
    {
        if (!last) {
            return fn.emitOpError("expected 1..4 CCU stages");
        }
        for (Value group : groups.values) {
            if (!groups.used.contains(group)) {
                return fn.emitOpError("unused CCU group or scratch");
            }
        }
        auto& block = fn.getBody().front();
        auto ret = block.back().getOperands();
        bool isVoid = isa<TGetOp, TPutOp, TNotifyOp, TWaitOp>(last);
        if (isVoid ? !ret.empty() : (ret.size() != 1 || ret[0].getDefiningOp() != last)) {
            return block.back().emitOpError("must return exactly the final CCU stage result");
        }
        return success();
    }
};

// This runs before nested op verification. Inspect the flat SSA sequence only,
// without assuming that the ODS operand segments have already been checked.
LogicalResult verifyProgram(func::FuncOp fn)
{
    if (isReservedCcuName(fn.getName())) {
        return fn.emitOpError("reserved CCU function name conflicts with generated AIV code");
    }
    if (!fn.isPrivate() || !llvm::hasSingleElement(fn.getBody()) || hasExplicitPTOEntryAttr(fn) ||
        fn->hasAttr(kPTOSimtEntryAttrName) || !validName(fn.getName())) {
        return fn.emitOpError("pto.ccu requires a private single-block definition with a C++ name, not an entry");
    }
    StageSequence sequence;
    if (failed(sequence.groups.collectArguments(fn))) {
        return failure();
    }
    auto& block = fn.getBody().front();
    if (block.empty() || !isa<func::ReturnOp>(block.back())) {
        return fn.emitOpError("pto.ccu must end in func.return");
    }
    bool routed =
        llvm::any_of(block, [](Operation& op) { return isTransfer(&op) || isa<TWaitOp, TTestOp, TNotifyOp>(op); });
    bool hasScalarParameters = sequence.groups.values.size() != fn.getNumArguments();
    for (auto& op : block.without_terminator()) {
        if (failed(sequence.visit(op, routed))) {
            return failure();
        }
    }
    if (!routed && hasScalarParameters) {
        return fn.emitOpError("pure collectives accept only CCU group parameters");
    }
    return sequence.verifyResult(fn);
}
} // namespace

LogicalResult PTODialect::verifyOperationAttribute(Operation* op, NamedAttribute attr)
{
    if (attr.getName() != "pto.ccu") {
        return success();
    }
    auto fn = dyn_cast<func::FuncOp>(op);
    if (!fn || !isa<UnitAttr>(attr.getValue())) {
        return op->emitOpError("pto.ccu must be a unit attribute on func.func");
    }
    return verifyProgram(fn);
}

namespace {
// Keep the originating GM base even when the byte displacement is dynamic.
// Never infer alignment from an integer-to-pointer cast alone.
struct Address {
    Value base;
    std::optional<int64_t> offset = 0;
    uint64_t absoluteBase = 0;
    // A pointer argument carries no implicit alignment. Relative offsets can
    // establish overlap, but only an absolute address or a divisibility fact
    // can establish misalignment.
    std::optional<int64_t> residue = std::nullopt;
    uint64_t alignment = 1;

    bool misaligned(llvm::Align required) const
    {
        if (!base && offset) {
            return !llvm::isAligned(required, absoluteBase + uint64_t(*offset));
        }
        return residue && llvm::isAligned(required, alignment) && !llvm::isAligned(required, uint64_t(*residue));
    }

    void addOffset(int64_t index, int64_t stride, int64_t elementBytes)
    {
        int64_t elements;
        int64_t bytes;
        if (!offset || llvm::MulOverflow(index, stride, elements) || llvm::MulOverflow(elements, elementBytes, bytes) ||
            llvm::AddOverflow(*offset, bytes, *offset)) {
            offset.reset();
        }
    }

    void addSlices(ArrayRef<PartitionViewOp> slices, MakeTensorViewOp make)
    {
        for (auto part : slices) {
            if (part.getOffsets().size() != make.getStrides().size()) {
                offset.reset();
                return;
            }
            for (auto [index, stride] : llvm::zip(part.getOffsets(), make.getStrides())) {
                auto i = constant(index);
                auto s = constant(stride);
                if (i && *i == 0) {
                    continue;
                }
                if (!offset || !i || !s) {
                    offset.reset();
                    return;
                }
                auto elem = make.getPtr().getType().getElementType();
                addOffset(*i, *s, elem.getIntOrFloatBitWidth() / 8);
            }
        }
    }
};

Address addressOf(Value value)
{
    Address addr{value};
    SmallVector<PartitionViewOp> slices;
    while (Operation* def = addr.base.getDefiningOp()) {
        if (auto part = dyn_cast<PartitionViewOp>(def)) {
            slices.push_back(part);
            addr.base = part.getSource();
        } else if (auto make = dyn_cast<MakeTensorViewOp>(def)) {
            addr.addSlices(slices, make);
            addr.base = make.getPtr();
        } else if (auto add = dyn_cast<AddPtrOp>(def)) {
            auto offset = constant(add.getOffset());
            Type elem = add.getPtr().getType().getElementType();
            if (addr.offset && offset && elem.isIntOrFloat()) {
                addr.addOffset(*offset, 1, elem.getIntOrFloatBitWidth() / 8);
            } else {
                addr.offset.reset();
            }
            addr.base = add.getPtr();
        } else if (auto assume = dyn_cast<AssumeDivisibleOp>(def)) {
            if (addr.offset && assume.getDivisor() % 2 == 0 && (!addr.residue || assume.getDivisor() % 8 == 0)) {
                addr.residue = addr.offset;
                addr.alignment = assume.getDivisor();
            }
            addr.base = assume.getValue();
        } else if (isa<CastPtrOp>(def)) {
            addr.base = def->getOperand(0);
            if (auto absolute = constant(addr.base); addr.offset && absolute) {
                addr.absoluteBase = uint64_t(*absolute);
                addr.base = {};
                break;
            }
        } else {
            break;
        }
    }
    return addr;
}

// Follow both sides of a data-dependent choice. A view introduced between
// submit and wait does not make the underlying GM storage independent.
void collectBases(Value value, llvm::DenseSet<Value>& bases)
{
    SmallVector<Value> pending{value};
    while (!pending.empty()) {
        Value next = pending.pop_back_val();
        if (auto make = next.getDefiningOp<MakeGroupOp>()) {
            llvm::append_range(pending, make.getMembers());
            continue;
        }
        if (!isa<PtrType, TensorViewType, PartitionTensorViewType>(next.getType())) {
            continue;
        }
        Value base = addressOf(next).base;
        if (bases.insert(base).second && base) {
            appendIncoming(base, pending);
        }
    }
}

Value resolveArgument(func::CallOp call, Value formal)
{
    if (auto arg = dyn_cast<BlockArgument>(formal)) {
        return call.getOperand(arg.getArgNumber());
    }
    return formal;
}

Value resolveData(func::CallOp call, Value formal)
{
    if (auto at = formal.getDefiningOp<GroupAtOp>()) {
        auto group = resolveArgument(call, at.getGroup()).getDefiningOp<MakeGroupOp>();
        auto rank = constant(resolveArgument(call, at.getRank()));
        if (!group || !rank || *rank < 0 || *rank >= int64_t(group.getMembers().size())) {
            return {};
        }
        return group.getMembers()[*rank];
    }
    return resolveArgument(call, formal);
}

LogicalResult verifyArguments(func::CallOp call, int64_t& ranks)
{
    for (Value value : call.getOperands()) {
        if (auto group = dyn_cast<CommGroupType>(value.getType())) {
            auto make = value.getDefiningOp<MakeGroupOp>();
            if (!make) {
                return call.emitOpError("CCU group argument must come directly from make_group");
            }
            for (Value member : make.getMembers()) {
                auto addr = addressOf(member);
                if (addr.misaligned(llvm::Align(2))) {
                    return call.emitOpError("CCU group member requires 2-byte alignment");
                }
            }
            ranks = group.getRanks();
        } else if (isSignal(value.getType())) {
            auto address = addressOf(value);
            if (address.misaligned(llvm::Align(8))) {
                return call.emitOpError("CCU signal slot requires 8-byte alignment");
            }
        } else if (isa<TensorViewType, PartitionTensorViewType>(value.getType()) && failed(verifyView(call, value))) {
            return failure();
        }
    }
    return success();
}

LogicalResult verifyCollectiveBindings(
    func::CallOp call, Operation& op, std::optional<uint64_t>& commonBytes, std::optional<int64_t>& self)
{
    Value first = resolveArgument(call, op.getOperand(0));
    Value second = resolveArgument(call, op.getOperand(1));
    auto input = first.getDefiningOp<MakeGroupOp>();
    auto output = second.getDefiningOp<MakeGroupOp>();
    if (first == second || (input && output && llvm::equal(input.getMembers(), output.getMembers()))) {
        return call.emitOpError("CCU input and output bind the same group");
    }
    for (Value group : {first, second}) {
        auto make = group.getDefiningOp<MakeGroupOp>();
        if (!make) {
            continue;
        }
        for (Value member : make.getMembers()) {
            auto bytes = effectiveBytes(member);
            if (!bytes) {
                continue;
            }
            if (commonBytes && *commonBytes != *bytes) {
                return call.emitOpError("CCU collective slots must share the same byte count");
            }
            commonBytes = bytes;
        }
    }
    Value bound = isa<TBroadcastOp, CommTScatterOp>(op) ? second : first;
    auto group = bound.getDefiningOp<MakeGroupOp>();
    auto root = op.getAttrOfType<IntegerAttr>("root");
    if (group) {
        auto actual = constant(group.getRoot());
        if (actual && root && *actual != root.getInt()) {
            return call.emitOpError("make_group root does not match fixed CCU root");
        }
        // PTO-ISA binds an unrooted collective's first C++ group to
        // state.rankId. A group_at index alone is just a slot, not a rank ID.
        if (actual && !root) {
            if (self && *self != *actual) {
                return call.emitOpError("inconsistent local CCU roots");
            }
            self = actual;
        }
    }
    return success();
}

LogicalResult verifySignalRange(func::CallOp call, Value dst, Value signalArg, std::optional<uint64_t> bytes)
{
    auto payload = addressOf(dst);
    auto signal = addressOf(resolveArgument(call, signalArg));
    if (payload.base == signal.base && payload.offset && signal.offset && bytes) {
        // Order relative offsets as signed values, then subtract as unsigned
        // to retain the full distance even across the signed zero boundary.
        auto overlaps = [&](auto d, auto s) {
            return s >= d ? uint64_t(s) - uint64_t(d) < *bytes : uint64_t(d) - uint64_t(s) < 8;
        };
        bool overlap = payload.base ? overlaps(*payload.offset, *signal.offset) :
                                      overlaps(payload.absoluteBase + uint64_t(*payload.offset),
                                               signal.absoluteBase + uint64_t(*signal.offset));
        if (overlap) {
            return call.emitOpError("PutNotify data overlaps the 8-byte signal slot");
        }
    }
    return success();
}

LogicalResult verifyTransferBindings(func::CallOp call, Operation& op)
{
    Value dst = resolveData(call, op.getOperand(0));
    Value src = resolveData(call, op.getOperand(1));
    for (Value value : {dst, src}) {
        if (value) {
            auto addr = addressOf(value);
            if (addr.misaligned(llvm::Align(8))) {
                return call.emitOpError("CCU data address requires 8-byte alignment");
            }
        }
    }
    auto bytes = effectiveBytes(src ? src : op.getOperand(1));
    if (bytes && *bytes % 8) {
        return call.emitOpError("CCU transfer size must be a multiple of 8 bytes");
    }
    auto capacity = effectiveBytes(dst ? dst : op.getOperand(0));
    if (bytes && capacity && *capacity < *bytes) {
        return call.emitOpError("CCU destination is smaller than source");
    }
    if (isa<TPutAsyncNotifyOp>(op) && dst) {
        return verifySignalRange(call, dst, op.getOperand(2), bytes);
    }
    return success();
}

LogicalResult verifyPeerBindings(func::CallOp call, Operation& op, int64_t ranks, std::optional<int64_t> self)
{
    unsigned peerIndex = isa<TPutAsyncNotifyOp>(op) ? 4 : 2;
    auto peer = constant(resolveArgument(call, op.getOperand(peerIndex)));
    if (peer && (*peer < 0 || *peer >= (ranks ? ranks : 16))) {
        return call.emitOpError("CCU peer outside rank range");
    }
    if (!isTransfer(&op)) {
        return success();
    }
    if (ranks == 1 || (peer && self && *peer == *self)) {
        return call.emitOpError("CCU data transfer requires a peer distinct from self");
    }
    return verifyTransferBindings(call, op);
}

LogicalResult verifyBindings(func::CallOp call, func::FuncOp fn)
{
    int64_t ranks = 0;
    if (failed(verifyArguments(call, ranks))) {
        return failure();
    }
    std::optional<uint64_t> commonBytes;
    std::optional<int64_t> self;
    for (Operation& op : fn.getBody().front()) {
        if (auto at = dyn_cast<GroupAtOp>(op)) {
            auto rank = constant(resolveArgument(call, at.getRank()));
            if (rank && (*rank < 0 || *rank >= ranks)) {
                return call.emitOpError("rank index outside CCU group");
            }
        } else if (isCollective(&op)) {
            if (failed(verifyCollectiveBindings(call, op, commonBytes, self))) {
                return failure();
            }
        }
    }
    // A transfer can precede the collective that establishes the local rank.
    for (Operation& op : fn.getBody().front()) {
        if ((isTransfer(&op) || isa<TNotifyOp>(op)) && failed(verifyPeerBindings(call, op, ranks, self))) {
            return failure();
        }
    }
    return success();
}

LogicalResult verifyWait(func::CallOp call)
{
    if (!call.getNumResults() || !isa<CcuEventType>(call.getResult(0).getType())) {
        return success();
    }
    Value event = call.getResult(0);
    if (!event.hasOneUse() || !isa<WaitAsyncEventOp>(*event.user_begin()) ||
        (*event.user_begin())->getBlock() != call->getBlock()) {
        return call.emitOpError("CCU event must be waited exactly once in the submitting block");
    }
    Operation* wait = *event.user_begin();
    llvm::DenseSet<Value> bases;
    for (Value arg : call.getOperands()) {
        collectBases(arg, bases);
    }
    for (auto* next = call->getNextNode(); next && next != wait; next = next->getNextNode()) {
        WalkResult status = next->walk([&](Operation* op) {
            if (auto other = dyn_cast<func::CallOp>(op); other && other.getCallee() == call.getCallee()) {
                return WalkResult::interrupt();
            }
            if (!isMemoryEffectFree(op)) {
                llvm::DenseSet<Value> touched;
                for (Value arg : op->getOperands()) {
                    collectBases(arg, touched);
                }
                if (llvm::any_of(touched, [&](Value base) { return bases.contains(base); })) {
                    return WalkResult::interrupt();
                }
            }
            return WalkResult::advance();
        });
        if (status.wasInterrupted()) {
            return next->emitOpError("CCU buffer access or resubmission before wait");
        }
    }
    return success();
}
} // namespace

LogicalResult mlir::pto::verifyCcuCall(func::CallOp call, func::FuncOp fn)
{
    auto entry = call->getParentOfType<func::FuncOp>();
    auto kind = entry ? entry->getAttrOfType<FunctionKernelKindAttr>("pto.kernel_kind") : FunctionKernelKindAttr();
    if (!isPTOEntryFunction(entry) || entry.getNumResults() != 0 || !kind ||
        kind.getKernelKind() != FunctionKernelKind::Vector || entry->hasAttr(kPTOSimtEntryAttrName) ||
        call->getParentOfType<SectionSimtOp>() || call->getParentOfType<SectionCubeOp>() ||
        !validName(entry.getName())) {
        return call.emitOpError("CCU calls require a direct vector AIV entry outside Cube and SIMT");
    }
    if (failed(verifyBindings(call, fn))) {
        return failure();
    }
    return verifyWait(call);
}
