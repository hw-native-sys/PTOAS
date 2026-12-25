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

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>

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
  std::set<std::string> participants;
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

using PipeFlagUsage = std::map<std::string, SmallVector<FlagInterval>>;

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

static std::string getFuncSymbol(func::FuncOp funcOp) {
  return funcOp.getSymName().str();
}

static std::optional<PipePeerKey> getPipePeerKey(Value localAddr,
                                                 func::FuncOp currentFunc) {
  // reserve_buffer identifies the local owner directly, while
  // import_reserved_buffer points back to the owner through peer_func.
  // Normalize both cases so peer pipe inits can be matched on the same logical
  // pipe key.
  if (auto reserveOp = localAddr.getDefiningOp<ReserveBufferOp>()) {
    return PipePeerKey{getFuncSymbol(currentFunc), reserveOp.getName().str(),
                       0};
  }

  if (auto importOp = localAddr.getDefiningOp<ImportReservedBufferOp>()) {
    auto peerFunc =
        lookupPeerFuncAcrossContainer(importOp.getOperation(),
                                      importOp.getPeerFuncAttr());
    if (!peerFunc) {
      return std::nullopt;
    }
    return PipePeerKey{getFuncSymbol(peerFunc), importOp.getName().str(), 0};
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

static PipePeerKey getGlobalTensorPipeKey(const PipeInitInfo &info) {
  std::string id = "unknown";
  if (auto idAttr =
          info.op->getAttrOfType<IntegerAttr>(kFrontendPipeIdAttrName)) {
    id = std::to_string(idAttr.getInt());
  } else {
    llvm::raw_string_ostream stream(id);
    stream << info.op;
    stream.flush();
  }
  return PipePeerKey{"__pto_globaltensor_pipe", "id_" + id, info.dirMask};
}

template <typename InitOpT>
static LogicalResult collectPeerAwareInit(InitOpT initOp,
                                          SmallVectorImpl<PipeInitInfo> &initInfos,
                                          PipeInitGroups &keyedInits) {
  PipeInitInfo info = buildPipeInitInfo(initOp);
  if (info.globalOnly) {
    keyedInits[getGlobalTensorPipeKey(info)].push_back(info.op);
    initInfos.push_back(info);
    return success();
  }

  auto recordAddr = [&info, &keyedInits](Value addr,
                                         int8_t effectiveDirMask) {
    if (!addr) {
      return false;
    }
    auto key = getPipePeerKey(addr, info.funcOp);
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

// Validates the pairing constraints of one component and fills its signature
// fields from the first member.
static LogicalResult
checkComponentAgreement(const PipeInitInfo &rootInfo,
                        const llvm::DenseMap<Operation *, const PipeInitInfo *>
                            &infoByOp,
                        PipeComponent &component) {
  if (!rootInfo.globalOnly && component.ops.size() != kPeerPipeInitOpCount) {
    return rootInfo.op->emitOpError(
        "requires a complete compatible peer init pair when local_addr comes "
        "from pto.reserve_buffer or pto.import_reserved_buffer");
  }

  const PipeInitInfo &lhs = *infoByOp.lookup(component.ops[0]);
  for (Operation *op : ArrayRef<Operation *>(component.ops).drop_front()) {
    const PipeInitInfo &rhs = *infoByOp.lookup(op);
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
  component.flagWidth = component.dirMask == kBidirectionalDirMask
                            ? kBidirectionalFlagWidth
                            : kSingleDirectionFlagWidth;

  for (Operation *op : component.ops) {
    const PipeInitInfo &info = *infoByOp.lookup(op);
    component.participants.insert(getFuncSymbol(info.funcOp));
    if (auto flagBaseAttr = getFlagBaseAttr(op)) {
      if (component.explicitFlagBase &&
          *component.explicitFlagBase != flagBaseAttr.getInt()) {
        return op->emitOpError(
            "conflicting explicit flag_base across peer pipe inits");
      }
      component.explicitFlagBase = flagBaseAttr.getInt();
    }
  }
  if (!component.globalOnly &&
      component.participants.size() != kPeerPipeParticipantCount) {
    return component.ops.front()->emitOpError(
        "requires a complete compatible peer init pair when local_addr comes "
        "from pto.reserve_buffer or pto.import_reserved_buffer");
  }

  for (Operation *op : component.ops) {
    if (auto frontendId = getFrontendPipeId(op)) {
      // Peer logical pipes may use different local frontend ids in the
      // producer/consumer functions. Keep the smallest observed id only as a
      // stable component sort key; cross-function pairing is determined by
      // the peer buffer contract instead of frontend id equality.
      if (component.frontendId) {
        component.frontendId = std::min(*component.frontendId, *frontendId);
      } else {
        component.frontendId = *frontendId;
      }
    }
  }
  return success();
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

static FailureOr<SmallVector<PipeComponent>>
buildPeerAwareComponents(const SmallVectorImpl<PipeInitInfo> &initInfos,
                         const PipeInitGroups &keyedInits) {
  llvm::DenseMap<Operation *, SmallVector<Operation *>> adjacency;
  llvm::DenseMap<Operation *, const PipeInitInfo *> infoByOp;
  for (const PipeInitInfo &info : initInfos) {
    adjacency[info.op];
    infoByOp[info.op] = &info;
  }
  buildPipeInitAdjacency(keyedInits, adjacency, /*minGroupSize=*/1);

  SmallVector<PipeComponent> components;
  llvm::SmallPtrSet<Operation *, kVisitedInitReserveSize> visited;
  for (const PipeInitInfo &rootInfo : initInfos) {
    if (!visited.insert(rootInfo.op).second) {
      continue;
    }

    PipeComponent component;
    collectComponent(rootInfo, adjacency, visited, component);
    component.creationOrder = components.size();

    if (failed(checkComponentAgreement(rootInfo, infoByOp, component))) {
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

static LogicalResult reserveComponentFlagBase(const PipeComponent &component,
                                              int32_t base,
                                              PipeFlagUsage &usedByFunc) {
  FlagInterval interval{base, base + static_cast<int32_t>(component.flagWidth)};
  if (interval.end > kMaxHardwareFlagIds) {
    return component.ops.front()->emitOpError()
           << "requires all pipe components in a function to fit within "
           << kMaxHardwareFlagIds << " hardware flag ids";
  }
  for (const std::string &funcName : component.participants) {
    for (const FlagInterval &used : usedByFunc[funcName]) {
      if (!overlaps(interval, used)) {
        continue;
      }
      return component.ops.front()->emitOpError(
          "conflicting flag_base across peer pipe init components in the same function");
    }
  }

  for (const std::string &funcName : component.participants) {
    usedByFunc[funcName].push_back(interval);
  }
  return success();
}

static FailureOr<int32_t> chooseFlagBaseForComponent(const PipeComponent &component,
                                                     PipeFlagUsage &usedByFunc) {
  if (component.explicitFlagBase) {
    if (failed(reserveComponentFlagBase(component, *component.explicitFlagBase,
                                        usedByFunc))) {
      return failure();
    }
    return *component.explicitFlagBase;
  }

  int32_t candidateBase = 0;
  while (true) {
    candidateBase = alignToEven(candidateBase);
    FlagInterval candidate{candidateBase,
                           candidateBase +
                               static_cast<int32_t>(component.flagWidth)};
    bool conflict = false;
    int32_t nextCandidate = candidateBase + 2;
    for (const std::string &funcName : component.participants) {
      for (const FlagInterval &used : usedByFunc[funcName]) {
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

  if (failed(reserveComponentFlagBase(component, candidateBase, usedByFunc))) {
    return failure();
  }
  return candidateBase;
}

struct PTOResolveReservedBuffersPass
    : public mlir::pto::impl::PTOResolveReservedBuffersBase<
          PTOResolveReservedBuffersPass> {
  LogicalResult assignPeerAwareFlagBases(ModuleOp moduleOp) const {
    // Build peer-connected pipe-init components, assign one consistent
    // flag_base per component, and reserve non-overlapping flag ranges per
    // function so multiple frontend pipes can coexist safely.
    SmallVector<PipeInitInfo> initInfos;
    PipeInitGroups keyedInits;
    LogicalResult status = success();

    auto collectInit = [&initInfos, &keyedInits, &status](auto initOp) {
      if (failed(status)) {
        return;
      }
      status = collectPeerAwareInit(initOp, initInfos, keyedInits);
    };

    moduleOp.walk([&](InitializeL2LPipeOp initOp) { collectInit(initOp); });
    moduleOp.walk([&](InitializeL2G2LPipeOp initOp) { collectInit(initOp); });
    if (failed(status)) {
      return failure();
    }

    auto componentsOr = buildPeerAwareComponents(initInfos, keyedInits);
    if (failed(componentsOr)) {
      return failure();
    }

    OpBuilder builder(moduleOp.getContext());
    PipeFlagUsage usedByFunc;
    // Reserve explicit SSBUF control events before assigning data pipe flags.
    // Dual-producer V2C stores two words per slot. Broadcast stores just one.
    std::map<std::string, SmallVector<std::pair<int64_t, int64_t>>> ssbuf;
    WalkResult ctrl = moduleOp.walk([&](InitializeCtrlPipeOp init) {
      auto func = init->getParentOfType<func::FuncOp>();
      std::string name = func.getSymName().str();
      int64_t base = init.getSsbufBase();
      int64_t stride = init.getDirMask() == 4 && init.getAivMask() == 3 ? 8 : 4;
      int64_t end = base + stride * init.getSlotNum();
      for (auto [begin, limit] : ssbuf[name]) {
        if (base < limit && begin < end) {
          init.emitOpError("overlapping SSBUF control FIFOs in one function");
          return WalkResult::interrupt();
        }
      }
      ssbuf[name].emplace_back(base, end);
      PipeComponent component;
      component.ops.push_back(init);
      component.participants.insert(name);
      component.flagWidth = kSingleDirectionFlagWidth;
      return failed(reserveComponentFlagBase(component, init.getFlagBase(),
                                             usedByFunc))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (ctrl.wasInterrupted())
      return failure();
    // Explicit data pipes with raw local addresses have no reserve/import
    // peer key, so they never enter the component allocator below.
    if (!usedByFunc.empty()) {
      auto checkExplicit = [&](auto init) {
        auto base = init.getFlagBaseAttr();
        if (!base)
          return WalkResult::advance();
        auto func = init->template getParentOfType<func::FuncOp>();
        auto it = usedByFunc.find(func.getSymName().str());
        if (it == usedByFunc.end())
          return WalkResult::advance();
        int32_t start = base.getInt();
        int32_t width = init.getDirMask() == kBidirectionalDirMask
                            ? kBidirectionalFlagWidth
                            : kSingleDirectionFlagWidth;
        for (const FlagInterval &used : it->second) {
          if (overlaps({start, start + width}, used)) {
            init.emitOpError("data pipe flag_base overlaps SSBUF control events");
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      };
      if (moduleOp.walk([&](InitializeL2LPipeOp op) { return checkExplicit(op); })
              .wasInterrupted() ||
          moduleOp.walk([&](InitializeL2G2LPipeOp op) { return checkExplicit(op); })
              .wasInterrupted())
        return failure();
    }
    for (const PipeComponent &component : *componentsOr) {
      auto chosenBaseOr = chooseFlagBaseForComponent(component, usedByFunc);
      if (failed(chosenBaseOr)) {
        return failure();
      }
      auto flagBaseAttr = builder.getI32IntegerAttr(*chosenBaseOr);
      for (Operation *op : component.ops) {
        setFlagBaseAttr(op, flagBaseAttr);
      }
    }

    return success();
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
