// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/IR/PTO.h"
#include "PTO/Transforms/Passes.h"
#include "Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_PTORESOLVERESERVEDBUFFERS
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr int32_t kMaxHardwareFlagIds = 16;
constexpr size_t kPeerPipeInitOpCount = 2;
constexpr size_t kPeerPipeParticipantCount = 2;
constexpr int32_t kFlagAlignment = 2;
constexpr int8_t kC2VDirMask = 1;
constexpr int8_t kV2CDirMask = 2;
constexpr int8_t kBidirectionalDirMask = 3;
constexpr unsigned kSingleDirectionFlagWidth = 2;
constexpr unsigned kBidirectionalFlagWidth = 4;
constexpr unsigned kVisitedInitReserveSize = 16;
constexpr llvm::StringLiteral kFrontendPipeIdAttrName = "__pto.frontend_id";

// PipePeerKey and buildPipeInitAdjacency are shared with the pipe-init
// infer/validate pass through Utils.h.

using FuncId = size_t;
using ModuleId = size_t;
using FuncIdSet = std::set<FuncId>;
using FuncOrderKey = std::pair<std::string, FuncId>;

struct PipeResources {
    SmallVector<func::FuncOp> funcs;
    llvm::DenseMap<Operation*, FuncId> funcIds;
    llvm::DenseMap<Operation*, ModuleId> moduleIds;
    SmallVector<FuncIdSet> callers;
    SmallVector<FuncIdSet> callees;
    std::map<FuncId, uint32_t> nextBase;

    std::optional<FuncId> findFuncId(func::FuncOp func) const
    {
        if (!func) {
            return std::nullopt;
        }
        auto it = funcIds.find(func.getOperation());
        if (it == funcIds.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    func::FuncOp getFunc(FuncId id) const
    {
        return funcs[id];
    }

    std::optional<ModuleId> findModuleId(ModuleOp module) const
    {
        if (!module) {
            return std::nullopt;
        }
        auto it = moduleIds.find(module.getOperation());
        if (it == moduleIds.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    FuncOrderKey getFuncOrderKey(FuncId id) const
    {
        return {getFunc(id).getSymName().str(), id};
    }
};

struct PipeInitInfo {
  Operation *op = nullptr;
  func::FuncOp funcOp;
  int8_t dirMask = 0;
  int32_t slotSize = 0;
  int32_t slotNum = 0;
  std::optional<int32_t> localSlotNum;
  bool globalOnly = false;
};

struct PipeComponent {
  SmallVector<Operation *> ops;
  FuncIdSet participants;
  int8_t dirMask = 0;
  int32_t slotSize = 0;
  int32_t slotNum = 0;
  std::optional<int32_t> localSlotNum;
  bool globalOnly = false;
  unsigned flagWidth = 0;
  std::optional<int32_t> explicitFlagBase;
  std::optional<int32_t> frontendId;
  size_t creationOrder = 0;
};

struct FlagInterval {
  int32_t begin = 0;
  int32_t end = 0;
};

using PipeFlagUsage = std::map<FuncId, SmallVector<FlagInterval>>;

template <typename InitOpT> static Value getLocalAddrOperand(InitOpT op) {
  // Hide the concrete init-op type and expose the local address operand
  // through one helper used by the shared peer-grouping logic.
  return op.getLocalAddr();
}

template <typename InitOpT> static IntegerAttr getFlagBaseAttr(InitOpT op) {
  return op.getFlagBaseAttr();
}

template <typename InitOpT>
static void setFlagBaseAttr(InitOpT op, IntegerAttr attr) {
  op->setAttr("flag_base", attr);
}

static std::string makeFuncPeerOwnerKey(func::FuncOp funcOp, const PipeResources& resources)
{
    if (auto funcId = resources.findFuncId(funcOp)) {
        return "func#" + std::to_string(*funcId);
    }
    return funcOp.getSymName().str();
}

static std::optional<PipePeerKey> getPipePeerKey(
    Value localAddr, func::FuncOp currentFunc, const PipeResources& resources)
{
    // reserve_buffer identifies the local owner directly, while
    // import_reserved_buffer points back to the owner through peer_func.
    // Normalize both cases so peer pipe inits can be matched on the same logical
    // pipe key without colliding across same-named functions in sibling modules.
    if (auto reserveOp = localAddr.getDefiningOp<ReserveBufferOp>()) {
        return PipePeerKey{makeFuncPeerOwnerKey(currentFunc, resources), reserveOp.getName().str(), 0};
    }

    if (auto importOp = localAddr.getDefiningOp<ImportReservedBufferOp>()) {
        auto peerFunc = lookupPeerFuncAcrossContainer(importOp.getOperation(), importOp.getPeerFuncAttr());
        if (!peerFunc) {
            return std::nullopt;
        }
        return PipePeerKey{makeFuncPeerOwnerKey(peerFunc, resources), importOp.getName().str(), 0};
    }

    return std::nullopt;
}

template <typename InitOpT>
static PipeInitInfo buildPipeInitInfo(InitOpT initOp) {
  PipeInitInfo info;
  info.op = initOp.getOperation();
  info.funcOp = initOp->template getParentOfType<func::FuncOp>();
  info.dirMask = initOp.getDirMask();
  info.slotSize = initOp.getSlotSize();
  info.slotNum = initOp.getSlotNum();
  if constexpr (std::is_same_v<InitOpT, InitializeL2G2LPipeOp>) {
    if (auto attr = initOp.getLocalSlotNumAttr()) {
      info.localSlotNum = attr.getInt();
    }
    info.globalOnly = !initOp.getLocalAddr();
  }
  return info;
}

static PipePeerKey getGlobalTensorPipeKey(const PipeInitInfo& info, const PipeResources& resources)
{
    std::string id = "unknown";
    if (auto idAttr = info.op->getAttrOfType<IntegerAttr>(kFrontendPipeIdAttrName)) {
        id = std::to_string(idAttr.getInt());
    } else {
        llvm::raw_string_ostream stream(id);
        stream << info.op;
        stream.flush();
    }
    std::string ownerKey = "__pto_globaltensor_pipe";
    if (info.funcOp) {
        if (auto moduleId = resources.findModuleId(info.funcOp->getParentOfType<ModuleOp>())) {
            ownerKey += "#" + std::to_string(*moduleId);
        }
    }
    return PipePeerKey{ownerKey, "id_" + id, info.dirMask};
}

template <typename InitOpT>
static LogicalResult collectPeerAwareInit(
    InitOpT initOp, SmallVectorImpl<PipeInitInfo>& initInfos, PipeInitGroups& keyedInits,
    const PipeResources& resources)
{
    PipeInitInfo info = buildPipeInitInfo(initOp);
    if (info.globalOnly) {
        keyedInits[getGlobalTensorPipeKey(info, resources)].push_back(info.op);
        initInfos.push_back(info);
        return success();
    }

    auto recordAddr = [&info, &keyedInits, &resources](Value addr, int8_t effectiveDirMask) {
        if (!addr) {
            return false;
        }
        auto key = getPipePeerKey(addr, info.funcOp, resources);
        if (!key) {
            return false;
        }
        key->dirMask = effectiveDirMask;
        keyedInits[*key].push_back(info.op);
        return true;
    };

    bool recorded = false;
    if (info.dirMask == kBidirectionalDirMask) {
        Value peerAddr = initOp.getPeerLocalAddr();
        recorded = recordAddr(getLocalAddrOperand(initOp), kC2VDirMask);
        recorded = (peerAddr && recordAddr(peerAddr, kV2CDirMask)) || recorded;
    } else {
        recorded = recordAddr(getLocalAddrOperand(initOp), info.dirMask);
    }

    if (recorded) {
        initInfos.push_back(info);
    }
    if (recorded || getFlagBaseAttr(initOp)) {
        return success();
    }

    return initOp.emitOpError(
        "requires local_addr to come from pto.reserve_buffer or "
        "pto.import_reserved_buffer when 'flag_base' is not explicit");
}

static IntegerAttr getFlagBaseAttr(Operation *op) {
  if (auto initOp = dyn_cast<InitializeL2LPipeOp>(op)) {
    return initOp.getFlagBaseAttr();
  }
  return cast<InitializeL2G2LPipeOp>(op).getFlagBaseAttr();
}

static void setFlagBaseAttr(Operation *op, IntegerAttr attr) {
  if (auto initOp = dyn_cast<InitializeL2LPipeOp>(op)) {
    if (!initOp.getFlagBaseAttr()) {
      setFlagBaseAttr(initOp, attr);
    }
    return;
  }
  auto initOp = cast<InitializeL2G2LPipeOp>(op);
  if (!initOp.getFlagBaseAttr()) {
    setFlagBaseAttr(initOp, attr);
  }
}

static std::optional<int32_t> getFrontendPipeId(Operation *op) {
  if (auto attr = op->getAttrOfType<IntegerAttr>(kFrontendPipeIdAttrName)) {
    return attr.getInt();
  }
  return std::nullopt;
}

static bool samePipeInitSignature(const PipeInitInfo &lhs,
                                  const PipeInitInfo &rhs) {
  return std::tie(lhs.dirMask, lhs.slotSize, lhs.slotNum, lhs.localSlotNum,
                  lhs.globalOnly) ==
         std::tie(rhs.dirMask, rhs.slotSize, rhs.slotNum, rhs.localSlotNum,
                  rhs.globalOnly);
}

// Gathers the connected component reachable from `rootInfo.op` into
// `component.ops`, marking members in `visited`.
static void collectComponent(
    const PipeInitInfo &rootInfo,
    const llvm::DenseMap<Operation *, SmallVector<Operation *>> &adjacency,
    llvm::SmallPtrSet<Operation *, kVisitedInitReserveSize> &visited,
    PipeComponent &component) {
  SmallVector<Operation *> stack{rootInfo.op};
  while (!stack.empty()) {
    Operation *current = stack.pop_back_val();
    component.ops.push_back(current);
    for (Operation *neighbor : adjacency.lookup(current)) {
      if (visited.insert(neighbor).second) {
        stack.push_back(neighbor);
      }
    }
  }
}

static LogicalResult populateComponentParticipants(
    const llvm::DenseMap<Operation*, const PipeInitInfo*>& infoByOp, const PipeResources& resources,
    PipeComponent& component)
{
    for (Operation* op : component.ops) {
        const PipeInitInfo& info = *infoByOp.lookup(op);
        auto funcId = resources.findFuncId(info.funcOp);
        if (!funcId) {
            return op->emitOpError("requires pipe init inside a defined function");
        }
        component.participants.insert(*funcId);
        if (auto flagBaseAttr = getFlagBaseAttr(op)) {
            if (component.explicitFlagBase && *component.explicitFlagBase != flagBaseAttr.getInt()) {
                return op->emitOpError("conflicting explicit flag_base across peer pipe inits");
            }
            component.explicitFlagBase = flagBaseAttr.getInt();
        }
        if (auto frontendId = getFrontendPipeId(op)) {
            // Peer logical pipes may use different local frontend ids in the
            // producer/consumer functions. Keep the smallest observed id only as a
            // stable component sort key; cross-function pairing is determined by
            // the peer buffer contract instead of frontend id equality.
            component.frontendId = component.frontendId ? std::min(*component.frontendId, *frontendId) : *frontendId;
        }
    }
    if (!component.globalOnly && component.participants.size() != kPeerPipeParticipantCount) {
        return component.ops.front()->emitOpError(
            "requires a complete compatible peer init pair when local_addr comes "
            "from pto.reserve_buffer or pto.import_reserved_buffer");
    }
    return success();
}

// Validates the pairing constraints of one component and fills its signature
// fields from the first member.
static LogicalResult checkComponentAgreement(
    const PipeInitInfo& rootInfo, const llvm::DenseMap<Operation*, const PipeInitInfo*>& infoByOp,
    const PipeResources& resources, PipeComponent& component)
{
    if (!rootInfo.globalOnly && component.ops.size() != kPeerPipeInitOpCount) {
        return rootInfo.op->emitOpError(
            "requires a complete compatible peer init pair when local_addr comes "
            "from pto.reserve_buffer or pto.import_reserved_buffer");
    }

    const PipeInitInfo& lhs = *infoByOp.lookup(component.ops[0]);
    for (Operation* op : ArrayRef<Operation*>(component.ops).drop_front()) {
        const PipeInitInfo& rhs = *infoByOp.lookup(op);
        if (!samePipeInitSignature(lhs, rhs)) {
            return component.ops.front()->emitOpError(
                "requires peer pipe init ops to agree on direction and pipe shape");
        }
    }

    component.dirMask = lhs.dirMask;
    component.slotSize = lhs.slotSize;
    component.slotNum = lhs.slotNum;
    component.localSlotNum = lhs.localSlotNum;
    component.globalOnly = lhs.globalOnly;
    component.flagWidth =
        component.dirMask == kBidirectionalDirMask ? kBidirectionalFlagWidth : kSingleDirectionFlagWidth;

    return populateComponentParticipants(infoByOp, resources, component);
}

// Sorts components by frontend id, direction and creation order.
static void sortPipeComponents(SmallVectorImpl<PipeComponent> &components) {
  llvm::stable_sort(components, [](const PipeComponent &lhs,
                                   const PipeComponent &rhs) {
    auto sortKey = [](const PipeComponent &component) {
      if (component.frontendId) {
        return std::tuple(0, *component.frontendId, component.dirMask,
                          component.creationOrder);
      }
      return std::tuple(1, 0, int8_t{0}, component.creationOrder);
    };
    return sortKey(lhs) < sortKey(rhs);
  });
}

static FailureOr<SmallVector<PipeComponent>> buildPeerAwareComponents(
    const SmallVectorImpl<PipeInitInfo>& initInfos, const PipeInitGroups& keyedInits, const PipeResources& resources)
{
    llvm::DenseMap<Operation*, SmallVector<Operation*>> adjacency;
    llvm::DenseMap<Operation*, const PipeInitInfo*> infoByOp;
    for (const PipeInitInfo& info : initInfos) {
        adjacency[info.op];
        infoByOp[info.op] = &info;
    }
    constexpr size_t kMinPipeGroupSize = 1;
    buildPipeInitAdjacency(keyedInits, adjacency, kMinPipeGroupSize);

    SmallVector<PipeComponent> components;
    llvm::SmallPtrSet<Operation*, kVisitedInitReserveSize> visited;
    for (const PipeInitInfo& rootInfo : initInfos) {
        if (!visited.insert(rootInfo.op).second) {
            continue;
        }

        PipeComponent component;
        collectComponent(rootInfo, adjacency, visited, component);
        component.creationOrder = components.size();

        if (failed(checkComponentAgreement(rootInfo, infoByOp, resources, component))) {
            return failure();
        }

        components.push_back(std::move(component));
    }

    sortPipeComponents(components);
    return components;
}

static bool overlaps(const FlagInterval &lhs, const FlagInterval &rhs) {
  return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

static int32_t alignToEven(int32_t value) {
  return value % kFlagAlignment == 0 ? value : value + (kFlagAlignment - 1);
}

static LogicalResult reserveComponentFlagBase(
    const PipeComponent& component, int32_t base, const PipeResources& resources, PipeFlagUsage& usedByFunc)
{
    FlagInterval interval{base, base + static_cast<int32_t>(component.flagWidth)};
    if (interval.end > kMaxHardwareFlagIds) {
        return component.ops.front()->emitOpError()
            << "requires all pipe components in a function to fit within " << kMaxHardwareFlagIds
            << " hardware flag ids";
    }
    for (FuncId funcId : component.participants) {
        auto it = usedByFunc.find(funcId);
        if (it == usedByFunc.end()) {
            continue;
        }
        for (const FlagInterval& used : it->second) {
            if (!overlaps(interval, used)) {
                continue;
            }
            return component.ops.front()->emitOpError(
                "conflicting flag_base across peer pipe init components in the same function");
        }
    }

    // Check the whole execution scope, but charge only the pipe endpoints.
    // A shared helper without a pipe must not carry flags to another kernel.
    for (Operation* op : component.ops) {
        if (auto funcId = resources.findFuncId(op->getParentOfType<func::FuncOp>())) {
            usedByFunc[*funcId].push_back(interval);
        }
    }
    return success();
}

static FailureOr<int32_t> chooseFlagBaseForComponent(
    const PipeComponent& component, const PipeResources& resources, PipeFlagUsage& usedByFunc)
{
    if (component.explicitFlagBase) {
        if (failed(reserveComponentFlagBase(component, *component.explicitFlagBase, resources, usedByFunc))) {
            return failure();
        }
        return *component.explicitFlagBase;
    }

    int32_t candidateBase = 0;
    while (true) {
        candidateBase = alignToEven(candidateBase);
        FlagInterval candidate{candidateBase, candidateBase + static_cast<int32_t>(component.flagWidth)};
        bool conflict = false;
        int32_t nextCandidate = candidateBase + kFlagAlignment;
        for (FuncId funcId : component.participants) {
            auto it = usedByFunc.find(funcId);
            if (it == usedByFunc.end()) {
                continue;
            }
            for (const FlagInterval& used : it->second) {
                if (!overlaps(candidate, used)) {
                    continue;
                }
                conflict = true;
                nextCandidate = std::max(nextCandidate, alignToEven(used.end));
            }
        }
        if (!conflict) {
            break;
        }
        candidateBase = nextCandidate;
    }

    if (failed(reserveComponentFlagBase(component, candidateBase, resources, usedByFunc))) {
        return failure();
    }
    return candidateBase;
}

// Reserve the word-aligned range exercised by the A5 tpushpop_ctrl kernels.
// This is the compiler allocation window, not a claim about total device capacity.
constexpr uint32_t kCtrlStart = 0x100;
constexpr uint32_t kCtrlEnd = 0x1c8;

static std::optional<FlagInterval> getDataPipeFlags(Operation* op)
{
    if (!isa<InitializeL2LPipeOp, InitializeL2G2LPipeOp>(op)) {
        return std::nullopt;
    }
    auto flag = getFlagBaseAttr(op);
    if (!flag) {
        return std::nullopt;
    }
    const auto base = static_cast<int32_t>(flag.getInt());
    const auto dir = op->getAttrOfType<IntegerAttr>("dir_mask").getInt();
    const int32_t width = dir == kBidirectionalDirMask ? kBidirectionalFlagWidth : kSingleDirectionFlagWidth;
    return FlagInterval{base, base + width};
}

// A5 SyncAll.hpp uses intra-block flags 12/13 for the AIV arrival and AIC
// release. The second AIV uses the same logical pair in its own flag lane.
constexpr int32_t kA5HardMixFlagBegin = 12;
constexpr int32_t kA5HardMixFlagEnd = 14;
constexpr FlagInterval kA5HardMixFlags{kA5HardMixFlagBegin, kA5HardMixFlagEnd};

// During hard Mix planning, grouped pipes will reserve their flags through
// the component allocator. Direct-address pipes and static events cannot move.
static LogicalResult collectManualEvents(
    FuncId funcId, func::FuncOp func, PipeFlagUsage& used,
    const llvm::SmallPtrSetImpl<Operation*>* mixGroup = nullptr)
{
    auto result = func.walk([&used, funcId, mixGroup](Operation* op) {
        if (auto interval = getDataPipeFlags(op)) {
            if (mixGroup && overlaps(*interval, kA5HardMixFlags)) {
                op->emitOpError("flag_base range overlaps the pair 12/13 reserved for A5 hard SYNCALL<Mix>");
                return WalkResult::interrupt();
            }
            if (!mixGroup || !mixGroup->contains(op)) {
                used[funcId].push_back(*interval);
            }
            return WalkResult::advance();
        }
        if (!isa<SetIntraBlockOp, WaitIntraBlockOp, SyncSetOp, SyncWaitOp>(op)) {
            return WalkResult::advance();
        }
        constexpr int64_t kIntraBlockMode = 2;
        auto mode = op->getAttrOfType<IntegerAttr>("ffts_mode");
        const bool otherMode = mode && mode.getInt() != kIntraBlockMode;
        if (otherMode) {
            return WalkResult::advance();
        }
        auto event = op->getAttrOfType<IntegerAttr>("event_id");
        if (!event) {
            // The dynamic-event restriction applies only to control pipes.
            if (mixGroup) {
                return WalkResult::advance();
            }
            op->emitOpError("cannot allocate control flags alongside a dynamic intra-block event");
            return WalkResult::interrupt();
        }
        int32_t id = event.getInt() % kMaxHardwareFlagIds;
        used[funcId].push_back({id, id + 1});
        return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
}

// A popped scalar survives tfree. Track outstanding messages, not SSA uses.
// Nested branches and loop bodies must return the credits they consumed.
static LogicalResult verifyCtrlCredits(Block& block, InitializeCtrlPipeOp init, unsigned incoming = 0)
{
    unsigned outstanding = incoming;
    for (auto& op : block) {
        if (auto pop = dyn_cast<TPopCtrlOp>(op); pop && pop.getPipeHandle() == init.getPipe()) {
            ++outstanding;
            if (outstanding > init.getSlotNum()) {
                return pop.emitOpError("outstanding control messages exceed slot_num before tfree");
            }
        } else if (auto free = dyn_cast<TFreeOp>(op); free && free.getPipeHandle() == init.getPipe()) {
            if (outstanding == incoming) {
                return free.emitOpError("expected a matching control pop before tfree in this block");
            }
            --outstanding;
        }
        for (auto& region : op.getRegions()) {
            for (auto& nested : region) {
                if (failed(verifyCtrlCredits(nested, init, outstanding))) {
                    return failure();
                }
            }
        }
    }
    if (outstanding != incoming) {
        return init.emitOpError("each control pop requires a matching tfree in the same block");
    }
    return success();
}

static LogicalResult verifyCtrlEndpointCredits(InitializeCtrlPipeOp endpoint)
{
    if (!endpoint.getCtrl().backwardEnabled()) {
        return success();
    }
    for (auto& block : *endpoint->getParentRegion()) {
        if (failed(verifyCtrlCredits(block, endpoint))) {
            return failure();
        }
    }
    return success();
}

using CtrlKey = std::tuple<FuncOrderKey, FuncOrderKey, std::string, uint8_t>;
using CtrlEndpoints = SmallVector<InitializeCtrlPipeOp, kPeerPipeInitOpCount>;
using CtrlChannels = std::map<CtrlKey, CtrlEndpoints>;

// Order by channel, independent of function traversal or local frontend IDs,
// while isolating same-named functions from distinct nested modules.
static CtrlChannels collectCtrlChannels(ModuleOp module, const PipeResources& resources)
{
    CtrlChannels channels;
    module.walk([&channels, &resources](InitializeCtrlPipeOp init) {
        auto func = init->getParentOfType<func::FuncOp>();
        auto peer = lookupPeerFuncAcrossContainer(init, init.getPeerFuncAttr());
        auto funcId = resources.findFuncId(func);
        auto peerId = resources.findFuncId(peer);
        if (!funcId || !peerId) {
            return;
        }
        FuncOrderKey first = resources.getFuncOrderKey(*funcId);
        FuncOrderKey second = resources.getFuncOrderKey(*peerId);
        if (first > second) {
            std::swap(first, second);
        }
        channels[{std::move(first), std::move(second), init.getChannel().str(), init.getDirMask()}].push_back(init);
    });
    return channels;
}

static PipeResources collectPipeCallGraph(ModuleOp module)
{
    PipeResources resources;
    module.walk([&resources](ModuleOp nestedModule) {
        const ModuleId id = resources.moduleIds.size();
        resources.moduleIds.try_emplace(nestedModule.getOperation(), id);
    });
    module.walk([&resources](func::FuncOp func) {
        if (!func.isDeclaration()) {
            const FuncId id = resources.funcs.size();
            resources.funcs.push_back(func);
            resources.funcIds.try_emplace(func.getOperation(), id);
        }
    });
    resources.callers.resize(resources.funcs.size());
    resources.callees.resize(resources.funcs.size());
    module.walk([&resources](func::CallOp call) {
        auto caller = call->getParentOfType<func::FuncOp>();
        auto callee = lookupPeerFuncAcrossContainer(call, call.getCalleeAttr());
        auto callerId = resources.findFuncId(caller);
        auto calleeId = resources.findFuncId(callee);
        if (callerId && calleeId) {
            resources.callees[*callerId].insert(*calleeId);
            resources.callers[*calleeId].insert(*callerId);
        }
    });
    return resources;
}

static FuncIdSet reachableFunctions(SmallVector<FuncId> pending, ArrayRef<FuncIdSet> edges)
{
    FuncIdSet visited;
    while (!pending.empty()) {
        const FuncId id = pending.pop_back_val();
        if (!visited.insert(id).second) {
            continue;
        }
        llvm::append_range(pending, edges[id]);
    }
    return visited;
}

// Include callers and their callees, but do not cross a shared leaf helper
// into another kernel that never invokes the barrier or pipe.
static FuncIdSet getPipeScope(SmallVector<FuncId> roots, const PipeResources& resources)
{
    auto callers = reachableFunctions(std::move(roots), resources.callers);
    return reachableFunctions(llvm::to_vector(callers), resources.callees);
}

static bool isEmitCBackend(Operation* op)
{
    for (Operation* parent = op; parent; parent = parent->getParentOp()) {
        if (!isa<ModuleOp>(parent)) {
            continue;
        }
        if (auto backend = parent->getAttrOfType<StringAttr>("pto.backend")) {
            return backend.getValue().equals_insensitive("emitc");
        }
    }
    return true;
}

static bool usesA5HardMixFlags(SyncAllOp sync)
{
    const bool hardMix =
        sync.getMode().getValue() == SyncAllMode::Hard && sync.getCoreType().getValue() == SyncCoreType::Mix;
    const auto arch = getTargetArch(sync.getOperation());
    if (!hardMix || arch != PTOArch::A5) {
        return false;
    }
    return isEmitCBackend(sync.getOperation());
}

static LogicalResult verifyHardMixExplicitPipe(const PipeComponent& pipe)
{
    if (!pipe.explicitFlagBase) {
        return success();
    }
    const FlagInterval interval{
        *pipe.explicitFlagBase, *pipe.explicitFlagBase + static_cast<int32_t>(pipe.flagWidth)};
    if (!overlaps(interval, kA5HardMixFlags)) {
        return success();
    }
    Operation* diagOp = pipe.ops.front();
    for (Operation* op : pipe.ops) {
        if (getFlagBaseAttr(op)) {
            diagOp = op;
            break;
        }
    }
    return diagOp->emitOpError("flag_base range overlaps the pair 12/13 reserved for A5 hard SYNCALL<Mix>");
}

static LogicalResult reserveHardMixFlags(
    ModuleOp module, const PipeResources& resources, MutableArrayRef<PipeComponent> pipes, PipeFlagUsage& used)
{
    FuncIdSet barriers;
    module.walk([&barriers, &resources](SyncAllOp sync) {
        auto func = sync->getParentOfType<func::FuncOp>();
        auto funcId = resources.findFuncId(func);
        if (funcId && usesA5HardMixFlags(sync)) {
            barriers.insert(*funcId);
        }
    });
    if (barriers.empty()) {
        return success();
    }
    const auto scope = getPipeScope(llvm::to_vector(barriers), resources);
    for (FuncId funcId : barriers) {
        used[funcId].push_back(kA5HardMixFlags);
    }
    llvm::SmallPtrSet<Operation*, kVisitedInitReserveSize> grouped;
    for (auto& pipe : pipes) {
        const bool inHardMixScope =
            llvm::any_of(pipe.participants, [&scope](FuncId funcId) { return scope.count(funcId); });
        if (!inHardMixScope) {
            continue;
        }
        if (failed(verifyHardMixExplicitPipe(pipe))) {
            return failure();
        }
        pipe.participants = getPipeScope(llvm::to_vector(pipe.participants), resources);
        grouped.insert(pipe.ops.begin(), pipe.ops.end());
    }
    for (FuncId funcId : scope) {
        if (failed(collectManualEvents(funcId, resources.getFunc(funcId), used, &grouped))) {
            return failure();
        }
    }
    return success();
}

static FailureOr<uint32_t> prepareCtrlComponent(
    const CtrlChannels::value_type& group, PipeResources& resources, PipeFlagUsage& used, PipeComponent& component)
{
    const auto& [first, second, channel, dir] = group.first;
    component.flagWidth = kSingleDirectionFlagWidth;
    component.participants = getPipeScope({first.second, second.second}, resources);
    uint32_t base = kCtrlStart;
    for (FuncId funcId : component.participants) {
        auto [it, inserted] = resources.nextBase.emplace(funcId, kCtrlStart);
        if (inserted && failed(collectManualEvents(funcId, resources.getFunc(funcId), used))) {
            return failure();
        }
        base = std::max(base, it->second);
    }
    for (auto endpoint : group.second) {
        if (failed(verifyCtrlEndpointCredits(endpoint))) {
            return failure();
        }
        component.ops.push_back(endpoint);
    }
    return base;
}

static LogicalResult planCtrlPipes(ModuleOp module, PipeResources& resources, PipeFlagUsage& used)
{
    if (failed(verifyCtrlPipePairs(module))) {
        return failure();
    }
    auto channels = collectCtrlChannels(module, resources);
    if (channels.empty()) {
        return success();
    }
    OpBuilder builder(module.getContext());
    for (const auto& group : channels) {
        const auto& endpoints = group.second;
        const auto endpointCount = endpoints.size();
        if (endpointCount != kPeerPipeInitOpCount) {
            return module.emitError("requires exactly two control pipe endpoints");
        }
        PipeComponent component;
        auto plannedBase = prepareCtrlComponent(group, resources, used, component);
        if (failed(plannedBase)) {
            return failure();
        }
        const uint32_t base = *plannedBase;
        auto init = endpoints.front();
        const uint32_t width = init.getCtrl().slotBytes(init.getDirMask());
        const auto depth = init.getSlotNum();
        const bool fits = width != 0 && base <= kCtrlEnd && depth <= ((kCtrlEnd - base) / width);
        if (!fits) {
            return init.emitOpError("control channels exceed the A5 SSBuffer allocation window");
        }
        auto flag = chooseFlagBaseForComponent(component, resources, used);
        if (failed(flag)) {
            return failure();
        }
        for (auto endpoint : endpoints) {
            endpoint.setFlagBaseAttr(builder.getI32IntegerAttr(*flag));
            endpoint.setSsbufBaseAttr(builder.getI32IntegerAttr(base));
        }
        for (auto endpoint : endpoints) {
            if (auto funcId = resources.findFuncId(endpoint->getParentOfType<func::FuncOp>())) {
                resources.nextBase[*funcId] = base + (width * depth);
            }
        }
    }
    return success();
}

struct PTOResolveReservedBuffersPass
    : public mlir::pto::impl::PTOResolveReservedBuffersBase<
          PTOResolveReservedBuffersPass> {
    LogicalResult assignPeerAwareFlagBases(ModuleOp moduleOp) const
    {
        // Build peer-connected pipe-init components, assign one consistent
        // flag_base per component, and reserve non-overlapping flag ranges per
        // function so multiple frontend pipes can coexist safely.
        auto resources = collectPipeCallGraph(moduleOp);
        SmallVector<PipeInitInfo> initInfos;
        PipeInitGroups keyedInits;
        LogicalResult status = success();

        auto collectInit = [&initInfos, &keyedInits, &resources, &status](auto initOp) {
            if (failed(status)) {
                return;
            }
            status = collectPeerAwareInit(initOp, initInfos, keyedInits, resources);
        };

        moduleOp.walk([&](InitializeL2LPipeOp initOp) { collectInit(initOp); });
        moduleOp.walk([&](InitializeL2G2LPipeOp initOp) { collectInit(initOp); });
        if (failed(status)) {
            return failure();
        }

        auto componentsOr = buildPeerAwareComponents(initInfos, keyedInits, resources);
        if (failed(componentsOr)) {
            return failure();
        }

        OpBuilder builder(moduleOp.getContext());
        PipeFlagUsage usedByFunc;
        if (failed(reserveHardMixFlags(moduleOp, resources, *componentsOr, usedByFunc))) {
            return failure();
        }
        for (const PipeComponent& component : *componentsOr) {
            auto chosenBaseOr = chooseFlagBaseForComponent(component, resources, usedByFunc);
            if (failed(chosenBaseOr)) {
                return failure();
            }
            auto flagBaseAttr = builder.getI32IntegerAttr(*chosenBaseOr);
            for (Operation* op : component.ops) {
                setFlagBaseAttr(op, flagBaseAttr);
            }
        }

        return planCtrlPipes(moduleOp, resources, usedByFunc);
    }

  // Replaces one func's reserve_buffer markers with their resolved constant
  // base addresses, recording the ops for deferred erasure.
  LogicalResult materializeReserveOpsInFunc(
      func::FuncOp funcOp, SmallVectorImpl<Operation *> &eraseOps) const {
    OpBuilder builder(funcOp.getContext());

    SmallVector<ReserveBufferOp> reserveOps;
    funcOp.walk(
        [&](ReserveBufferOp reserveOp) { reserveOps.push_back(reserveOp); });
    for (ReserveBufferOp reserveOp : reserveOps) {
      auto baseAttr = reserveOp.getBaseAttr();
      if (!baseAttr) {
        return reserveOp.emitOpError(
            "expects 'base' to be resolved before address materialization");
      }
      // After PlanMemory, reserve_buffer is only a frontend marker. Replace
      // its SSA result with the resolved constant base so later passes only
      // see plain local addresses.
      builder.setInsertionPoint(reserveOp);
      Value cst = builder.create<arith::ConstantIntOp>(reserveOp.getLoc(),
                                                       baseAttr.getInt(), 32);
      reserveOp.getAddr().replaceAllUsesWith(cst);
      eraseOps.push_back(reserveOp.getOperation());
    }
    return success();
  }

  // Replaces one func's import_reserved_buffer references with the peer
  // reserve_buffer's resolved constant base address.
  LogicalResult materializeImportOpsInFunc(
      func::FuncOp funcOp, SmallVectorImpl<Operation *> &eraseOps) const {
    OpBuilder builder(funcOp.getContext());

    SmallVector<ImportReservedBufferOp> importOps;
    funcOp.walk([&](ImportReservedBufferOp importOp) {
      importOps.push_back(importOp);
    });
    for (ImportReservedBufferOp importOp : importOps) {
      auto peerFunc =
          lookupPeerFuncAcrossContainer(importOp.getOperation(),
                                        importOp.getPeerFuncAttr());
      if (!peerFunc) {
        return importOp.emitOpError(
            "expects 'peer_func' to reference an existing func.func");
      }

      auto peerReserve =
          findReserveBufferByName(peerFunc, importOp.getName());
      if (!peerReserve) {
        return importOp.emitOpError(
            "expects matching peer reserve_buffer to exist");
      }

      auto baseAttr = peerReserve.getBaseAttr();
      if (!baseAttr) {
        return importOp.emitOpError(
            "expects peer reserve_buffer base to be resolved");
      }

      // import_reserved_buffer never allocates memory locally. It is just a
      // symbolic reference to the peer reserve_buffer and is materialized to
      // the same resolved constant base here.
      builder.setInsertionPoint(importOp);
      Value cst = builder.create<arith::ConstantIntOp>(importOp.getLoc(),
                                                       baseAttr.getInt(), 32);
      importOp.getAddr().replaceAllUsesWith(cst);
      eraseOps.push_back(importOp.getOperation());
    }
    return success();
  }

  LogicalResult materializeResolvedAddresses(ModuleOp moduleOp) const {
    // Resolve frontend reserve/import ops to plain constant local addresses so
    // downstream lowering only sees ordinary SSA values.
    SmallVector<Operation *> eraseOps;

    SmallVector<func::FuncOp> funcs;
    moduleOp.walk([&](func::FuncOp funcOp) { funcs.push_back(funcOp); });
    for (func::FuncOp funcOp : funcs) {
      if (failed(materializeReserveOpsInFunc(funcOp, eraseOps)) ||
          failed(materializeImportOpsInFunc(funcOp, eraseOps))) {
        return failure();
      }
    }

    for (Operation *op : eraseOps) {
      op->erase();
    }

    return success();
  }

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    if (failed(assignPeerAwareFlagBases(moduleOp)) ||
        failed(materializeResolvedAddresses(moduleOp))) {
      signalPassFailure();
      return;
    }

    LogicalResult noAliasStatus = success();
    moduleOp.walk([&](func::FuncOp func) {
      if (succeeded(noAliasStatus) && failed(verifySemanticNoAliasRanges(func))) {
        noAliasStatus = failure();
      }
    });
    if (failed(noAliasStatus)) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createPTOResolveReservedBuffersPass() {
  return std::make_unique<PTOResolveReservedBuffersPass>();
}
