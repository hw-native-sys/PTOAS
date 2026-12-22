// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTOPlanMemoryModern.cpp - modern static local memory planner -------===//

#include <limits>
#include <tuple>
#include "PTOPlanMxScale.h"
#include "PTO/IR/PTOMultiBuffer.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/PTOTileStorage.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/Passes.h"
#include "Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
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
    Operation *defOp = nullptr;
    AddressSpace space = AddressSpace::Zero;
    std::optional<MxScaleBank> mxBank;
    uint64_t rawSlotBytes = 0;
    uint64_t slotBytes = 0;
    uint64_t totalBytes = 0;
    uint64_t alignmentBytes = 1;
    uint64_t slotCount = 1;
    unsigned allocIndex = 0;
    unsigned freeIndex = 0;
    unsigned stableOrder = 0;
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
  Operation *op = nullptr;
  PIPE pipe = PIPE::PIPE_ALL;
  unsigned opIndex = 0;
  bool inLoop = false;
  RootList reads;
  RootList writes;
};

struct ConflictFacts {
  DenseMap<Value, RootList> forbidAlias;
  DenseSet<Value> loadDerivedRoots;
  DenseSet<Value> tpopConsumerRoots;
  DenseMap<Value, SmallVector<unsigned>> tpopConsumerWriteIndices;
  DenseMap<Value, RootList> branchExclusiveRoots;
  DenseSet<Value> loopCarriedRoots;
  SmallVector<OpAccess> opAccesses;
  bool targetHazardEnabled = false;
};

struct InplacePolicy {
  bool notInplaceSafe = false;
  SmallVector<unsigned> forbidOutputAliasOperands;
};

struct ReuseGroup {
  AddressSpace space = AddressSpace::Zero;
  uint64_t sizeBytes = 0;
  uint64_t alignmentBytes = 1;
  uint64_t offsetBytes = 0;
  SmallVector<RootInfo *> members;
};

static uint64_t alignUp(uint64_t value, uint64_t align) {
  if (align == 0) {
    return value;
  }
  return ((value + align - 1) / align) * align;
}

static std::optional<AddressSpace> getBufferAddressSpace(Type type) {
  if (auto tileType = dyn_cast<TileBufType>(type)) {
    if (auto attr =
            dyn_cast_or_null<AddressSpaceAttr>(tileType.getMemorySpace())) {
      return attr.getAddressSpace();
    }
    return std::nullopt;
  }

  if (auto convType = dyn_cast<ConvTileBufType>(type)) {
    if (auto attr =
            dyn_cast_or_null<AddressSpaceAttr>(convType.getMemorySpace())) {
      return attr.getAddressSpace();
    }
    return std::nullopt;
  }

  if (auto multiType = dyn_cast<MultiTileBufType>(type)) {
    return getBufferAddressSpace(multiType.getSlotType());
  }

  return std::nullopt;
}

static bool isPlannableLocalSpace(std::optional<AddressSpace> space) {
  return space && *space != AddressSpace::GM && *space != AddressSpace::Zero;
}

static bool isCubeLocalSpace(AddressSpace space) {
  return space == AddressSpace::MAT || space == AddressSpace::LEFT ||
         space == AddressSpace::RIGHT || space == AddressSpace::ACC;
}

static bool isNameIn(StringRef name, ArrayRef<StringRef> names) {
  return llvm::is_contained(names, name);
}

static bool isIgnoredA5TmpOperandUse(OpOperand &use) {
  Operation *owner = use.getOwner();
  unsigned operandNo = use.getOperandNumber();
  StringRef name = owner->getName().getStringRef();

  if (auto dpsOp = dyn_cast<pto::PTO_DpsInitOpInterface>(owner)) {
    if (llvm::is_contained(dpsOp.getDpsInits(), use.get())) {
      return false;
    }
  } else if (auto dpsOp = dyn_cast<DestinationStyleOpInterface>(owner)) {
    if (llvm::is_contained(dpsOp.getDpsInits(), use.get())) {
      return false;
    }
  }

  if (isNameIn(name, {"pto.trowargmax", "pto.trowargmin", "pto.trowmax",
                     "pto.trowmin", "pto.trowsum", "pto.trowprod",
                     "pto.tcolargmax", "pto.tcolargmin"})) {
    return operandNo == 1;
  }

  if (name == "pto.txors") {
    return operandNo == mlir::pto::kValue2;
  }

  if (isNameIn(name, {"pto.tprelu", "pto.txor", "pto.tsels",
                      "pto.trowexpand", "pto.tcolexpand",
                      "pto.trowexpandadd", "pto.trowexpanddiv",
                      "pto.trowexpandexpdif", "pto.trowexpandmax",
                      "pto.trowexpandmin", "pto.trowexpandmul",
                      "pto.trowexpandsub", "pto.tcolexpandadd",
                      "pto.tcolexpanddiv", "pto.tcolexpandexpdif",
                      "pto.tcolexpandmax", "pto.tcolexpandmin",
                      "pto.tcolexpandmul", "pto.tcolexpandsub"})) {
    return operandNo == mlir::pto::kValue2;
  }

  if (name == "pto.tsel") {
    return operandNo == mlir::pto::kValue3;
  }

  return false;
}

static bool isA5IgnoredTmpAlloc(pto::AllocTileOp allocTile) {
  if (getTargetArch(allocTile.getOperation()) != PTOArch::A5) {
    return false;
  }

  Value value = allocTile.getResult();
  if (value.use_empty()) {
    return false;
  }

  for (OpOperand &use : value.getUses()) {
    if (!isIgnoredA5TmpOperandUse(use)) {
      return false;
    }
  }
  return true;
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

static FailureOr<uint64_t> computeConvTileBytes(ConvTileBufType type) {
  uint64_t elemBytes = getPTOStorageElemByteSize(type.getElementType());
  const bool invalidCapacity =
      elemBytes == 0 || type.getBufferSizeValue() <= 0;
  if (invalidCapacity) {
    return failure();
  }
  uint64_t bufferSize = static_cast<uint64_t>(type.getBufferSizeValue());
  const bool overflows =
      bufferSize > std::numeric_limits<uint64_t>::max() / elemBytes;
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

static void appendUniqueRoot(RootList &roots, Value root) {
  if (llvm::is_contained(roots, root)) {
    return;
  }
  roots.push_back(root);
}

static RootList unionRoots(const RootList &lhs, const RootList &rhs) {
  RootList result = lhs;
  for (Value root : rhs) {
    appendUniqueRoot(result, root);
  }
  return result;
}

static bool isOneOf(StringRef name, ArrayRef<StringRef> names) {
  return llvm::is_contained(names, name);
}

static InplacePolicy getInplacePolicy(Operation *op) {
  StringRef name = op->getName().getStringRef();
  InplacePolicy policy;

  policy.notInplaceSafe = isOneOf(
      name, {
                "pto.tands",      "pto.tconcat",
                "pto.tconcatidx", "pto.tdequant",        "pto.tfmod",
                "pto.tfmods",     "pto.tgather",         "pto.tmrgsort",
                "pto.tors",       "pto.trecip",          "pto.trsqrt",
                "pto.tsort32",    "pto.ttrans",          "pto.trowargmax",
                "pto.trowargmin", "pto.trowmax",         "pto.trowmin",
                "pto.trowprod",   "pto.trowsum",         "pto.tcolargmax",
                "pto.tcolargmin", "pto.tcvt",            "pto.txors",
            });

  if (auto fillPad = dyn_cast<TFillPadOp>(op)) {
    auto expanded = hasTFillPadExpandedPhysicalShape(fillPad);
    policy.notInplaceSafe = policy.notInplaceSafe ||
                            (failed(expanded) || *expanded);
  }

  if (name == "pto.tsel") {
    policy.forbidOutputAliasOperands.push_back(0); // mask
    policy.forbidOutputAliasOperands.push_back(mlir::pto::kValue3); // tmp
  }

  if (isOneOf(name, {
                        "pto.trowexpand",
                        "pto.tcolexpand",
                    })) {
    policy.forbidOutputAliasOperands.push_back(0);
  }

  if (isOneOf(name, {
                        "pto.trowexpandadd",
                        "pto.trowexpanddiv",
                        "pto.trowexpandexpdif",
                        "pto.trowexpandmax",
                        "pto.trowexpandmin",
                        "pto.trowexpandmul",
                        "pto.trowexpandsub",
                        "pto.tcolexpandadd",
                        "pto.tcolexpanddiv",
                        "pto.tcolexpandexpdif",
                        "pto.tcolexpandmax",
                        "pto.tcolexpandmin",
                        "pto.tcolexpandmul",
                        "pto.tcolexpandsub",
                    })) {
    policy.forbidOutputAliasOperands.push_back(1);
  }

  return policy;
}

static SmallVector<Value> getWrittenNonDpsOperands(Operation *op,
                                                   ValueRange dpsInits) {
  SmallVector<Value> scratchOperands;
  auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffect) {
    return scratchOperands;
  }

  SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, mlir::pto::kValue8> effects;
  memEffect.getEffects(effects);
  for (const auto &effect : effects) {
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

static bool hasReadEffectOnValue(Operation *op, Value value) {
  auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffect) {
    return false;
  }

  SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, mlir::pto::kValue8> effects;
  memEffect.getEffects(effects);
  for (const auto &effect : effects) {
    if (!isa<MemoryEffects::Read>(effect.getEffect())) {
      continue;
    }
    if (effect.getValue() == value) {
      return true;
    }
  }
  return false;
}

static bool isInsideLoop(Operation *op) {
  return op->getParentOfType<scf::ForOp>() != nullptr ||
         op->getParentOfType<scf::WhileOp>() != nullptr;
}

static ValueRange getDpsInits(Operation *op) {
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
  SmallVector<Operation *> linearOps;
  DenseMap<Operation *, unsigned> opToIndex;
  SmallVector<RootInfo> roots;
  DenseMap<Value, unsigned> rootIndexByValue;
  ConflictFacts facts;
  bool failed = false;
  bool cvPreparedMode = false;

  explicit PlannerAnalysis(func::FuncOp func) : func(func) {
    facts.targetHazardEnabled =
        getTargetArch(func.getOperation()) == PTOArch::A3;
    for (Operation* parent = func->getParentOp(); parent; parent = parent->getParentOp())
        cvPreparedMode |= parent->hasAttr("pto.cv.prepared");
  }

  RootList getRoots(Value value) const {
    auto it = valueToRoots.find(value);
    if (it == valueToRoots.end()) {
      return {};
    }
    return it->second;
  }

  void setRoots(Value value, const RootList &roots) {
    if (roots.empty()) {
      return;
    }
    valueToRoots[value] = roots;
  }

  void mergeRoots(Value value, const RootList &roots) {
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
            defOp->emitError("requires a static local buffer shape and known element "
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
        info.stableOrder = roots.size();
        roots.push_back(info);
        rootIndexByValue[value] = roots.size() - 1;
        valueToRoots[value] = RootList{value};
    }

  void markUse(Value value, unsigned index) {
    for (Value root : getRoots(value)) {
      auto found = rootIndexByValue.find(root);
      if (found == rootIndexByValue.end()) {
        continue;
      }
      RootInfo &info = roots[found->second];
      if (!info.hasWriter) {
        info.hasUseBeforeFirstWrite = true;
      }
      if (index < info.allocIndex) {
        info.allocIndex = index;
      }
      info.freeIndex = std::max(info.freeIndex, index);
    }
  }

  void markWrite(Value value, unsigned index, bool pureOverwrite) {
    for (Value root : getRoots(value)) {
      auto found = rootIndexByValue.find(root);
      if (found == rootIndexByValue.end()) {
        continue;
      }
      RootInfo &info = roots[found->second];
      if (!info.hasWriter) {
        if (pureOverwrite && !info.hasUseBeforeFirstWrite) {
          info.allocIndex = index;
        }
        info.hasWriter = true;
      }
      info.freeIndex = std::max(info.freeIndex, index);
    }
  }

  void addForbidAlias(Value a, Value b) {
    if (a == b) {
      return;
    }
    if (!rootIndexByValue.contains(a) || !rootIndexByValue.contains(b)) {
      return;
    }
    appendUniqueRoot(facts.forbidAlias[a], b);
    appendUniqueRoot(facts.forbidAlias[b], a);
  }

  bool hasForbidAlias(Value a, Value b) const {
    if (a == b) {
      return false;
    }
    auto it = facts.forbidAlias.find(a);
    if (it == facts.forbidAlias.end()) {
      return false;
    }
    return llvm::is_contained(it->second, b);
  }

  void addForbidAliasBetweenRoots(const RootList &lhsRoots,
                                  const RootList &rhsRoots) {
    for (Value lhs : lhsRoots) {
      for (Value rhs : rhsRoots) {
        addForbidAlias(lhs, rhs);
      }
    }
  }

  void markRoots(DenseSet<Value> &set, const RootList &roots) const {
    for (Value root : roots) {
      set.insert(root);
    }
  }

  bool rootsContain(const DenseSet<Value> &set, const RootList &roots) const {
    return llvm::any_of(roots, [&set](Value root) { return set.contains(root); });
  }

  bool isSplitTpopDerived(Value value) const {
    return splitTpopDerivedValues.contains(value);
  }

  bool operandsContainSplitTpopDerived(Operation *op) const {
    return llvm::any_of(op->getOperands(), [this](Value operand) {
      return isSplitTpopDerived(operand);
    });
  }

  bool operandsContainLoadDerivedRoot(Operation *op) const {
    return llvm::any_of(op->getOperands(), [this](Value operand) {
      return rootsContain(facts.loadDerivedRoots, getRoots(operand));
    });
  }

  void propagateSplitTpopDerived(Value result, ValueRange sources) {
    if (!result) {
      return;
    }
    if (llvm::any_of(sources, [this](Value source) {
          return isSplitTpopDerived(source);
        })) {
      splitTpopDerivedValues.insert(result);
    }
  }

  void propagateSplitTpopDerivedFromRoots(Value result, Value source) {
    if (!result || !source) {
      return;
    }
    if (isSplitTpopDerived(source)) {
      splitTpopDerivedValues.insert(result);
    }
  }

  void propagateSplitTpopDerivedFromOperands(Operation *op) {
    if (!operandsContainSplitTpopDerived(op)) {
      return;
    }
    for (Value result : op->getResults()) {
      splitTpopDerivedValues.insert(result);
    }
  }

  bool isRootDefinedInRegion(Value root, const Region &region) const {
    auto it = rootIndexByValue.find(root);
    if (it == rootIndexByValue.end()) {
      return false;
    }

    Operation *defOp = roots[it->second].defOp;
    for (Operation *cur = defOp; cur; cur = cur->getParentOp()) {
      if (cur->getParentRegion() == &region) {
        return true;
      }
    }
    return false;
  }

  void addBranchExclusivePair(Value lhs, Value rhs) {
    if (lhs == rhs) {
      return;
    }
    if (!rootIndexByValue.contains(lhs) || !rootIndexByValue.contains(rhs)) {
      return;
    }
    appendUniqueRoot(facts.branchExclusiveRoots[lhs], rhs);
    appendUniqueRoot(facts.branchExclusiveRoots[rhs], lhs);
  }

  void recordIfBranchExclusivity(scf::IfOp ifOp) {
    if (ifOp.getNumResults() == 0) {
      return;
    }

    auto thenYield = cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
    auto elseYield = cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator());
    for (auto [thenVal, elseVal] :
         llvm::zip(thenYield.getResults(), elseYield.getResults())) {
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

  void recordDpsScratchConflicts(Operation *op, ValueRange dpsInits) {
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

  void recordInplacePolicyConflicts(Operation *op, ValueRange dpsInits) {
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
  }

    void recordDpsInplaceConflicts(Operation* op, ValueRange dpsInits)
    {
        const bool hasPayloadDpsInits = isa<pto::PTO_DpsInitOpInterface>(op) && !dpsInits.empty();
        if (!hasPayloadDpsInits) {
            return;
        }

        recordDpsScratchConflicts(op, dpsInits);
        recordInplacePolicyConflicts(op, dpsInits);
    }

  void recordSemanticNoAliasConflicts(Operation *op) {
    for (const auto &[lhs, rhs] : getSemanticNoAliasPairs(op))
      addForbidAliasBetweenRoots(getRoots(lhs), getRoots(rhs));
  }

  void recordLoadDerivedRoots(Operation *op, ValueRange dpsInits) {
    if (!isa<pto::TLoadOp, pto::TPrefetchOp>(op)) {
      return;
    }

    for (Value init : dpsInits) {
      markRoots(facts.loadDerivedRoots, getRoots(init));
    }
  }

  void recordTpopConsumerRoots(Operation *op, ValueRange dpsInits,
                               unsigned opIndex) {
    if (!facts.targetHazardEnabled) {
      return;
    }
    if (!operandsContainSplitTpopDerived(op) || !operandsContainLoadDerivedRoot(op)) {
      return;
    }

    RootList outputRoots;
    for (Value init : dpsInits) {
      outputRoots = unionRoots(outputRoots, getRoots(init));
    }
    markRoots(facts.tpopConsumerRoots, outputRoots);
    for (Value root : outputRoots) {
      SmallVector<unsigned> &indices = facts.tpopConsumerWriteIndices[root];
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

  void appendAccessRoots(RootList &dst, Value value) const {
    for (Value root : getRoots(value)) {
      appendUniqueRoot(dst, root);
    }
  }

  void recordRootAccessStats(ArrayRef<Value> accessRoots, PIPE pipe,
                             bool isWrite, bool inLoop) {
    for (Value root : accessRoots) {
      auto found = rootIndexByValue.find(root);
      if (found == rootIndexByValue.end()) {
        continue;
      }
      RootInfo &info = roots[found->second];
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

  void recordOpAccess(Operation *op, ValueRange dpsInits) {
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
    for (const auto &effect : effects) {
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

    if (!access.reads.empty() || !access.writes.empty()) {
      recordRootAccessStats(access.reads, access.pipe, /*isWrite=*/false,
                            access.inLoop);
      recordRootAccessStats(access.writes, access.pipe, /*isWrite=*/true,
                            access.inLoop);
      facts.opAccesses.push_back(std::move(access));
    }
  }

  void recordSplitTpopDerivedValue(Operation *op) {
    if (!facts.targetHazardEnabled) {
      return;
    }

    if (auto pop = dyn_cast<pto::TPopFromAicOp>(op)) {
      if (pop.getSplit() != 0) {
        splitTpopDerivedValues.insert(pop.getTile());
      }
      return;
    }

    if (auto pop = dyn_cast<pto::TPopOp>(op)) {
      if (pop.getSplit() != 0) {
        splitTpopDerivedValues.insert(pop.getTile());
      }
      return;
    }

    propagateSplitTpopDerivedFromOperands(op);
  }

  void seedForIterArgAliases(scf::ForOp forOp) {
    if (forOp.getRegion().empty()) {
      return;
    }
    Block &body = forOp.getRegion().front();
    for (auto [iterArg, initArg] :
         llvm::zip(body.getArguments().drop_front(1), forOp.getInitArgs())) {
      setRoots(iterArg, getRoots(initArg));
    }
  }

  void mapRegionBranchValues(ValueRange sources, ValueRange destinations) {
    for (auto [source, destination] : llvm::zip(sources, destinations)) {
      mergeRoots(destination, getRoots(source));
      propagateSplitTpopDerivedFromRoots(destination, source);
    }
  }

  void seedRegionBranchEntryAliases(RegionBranchOpInterface branchOp) {
    SmallVector<RegionSuccessor> successors;
    branchOp.getSuccessorRegions(RegionBranchPoint::parent(), successors);
    for (RegionSuccessor successor : successors) {
      if (successor.isParent()) {
        continue;
      }
      mapRegionBranchValues(branchOp.getEntrySuccessorOperands(successor),
                            successor.getSuccessorInputs());
    }
  }

  void finalizeRegionBranchAliasesFromRegion(RegionBranchOpInterface branchOp,
                                             Region &region) {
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

      for (Block &block : region) {
        auto terminator =
            dyn_cast<RegionBranchTerminatorOpInterface>(block.getTerminator());
        if (!terminator) {
          continue;
        }
        mapRegionBranchValues(terminator.getSuccessorOperands(successor),
                              destinations);
      }
    }
  }

  void finalizeRegionBranchAliases(RegionBranchOpInterface branchOp) {
    for (Region &region : branchOp->getRegions()) {
      finalizeRegionBranchAliasesFromRegion(branchOp, region);
    }
  }

  /// Keep every root carried across a loop-region back-edge live for the whole
  /// loop, ignoring branch-exclusivity from a single iteration.
  void markLoopCarriedRootsLive(const RootList &loopCarriedRoots,
                                unsigned loopStartIndex, unsigned loopEndIndex) {
    for (Value root : loopCarriedRoots) {
      auto found = rootIndexByValue.find(root);
      if (found == rootIndexByValue.end()) {
        continue;
      }
      facts.loopCarriedRoots.insert(root);
      RootInfo &info = roots[found->second];
      info.allocIndex = std::min(info.allocIndex, loopStartIndex);
      info.freeIndex = std::max(info.freeIndex, loopEndIndex);
    }
  }

  void finalizeForLoopLiveness(scf::ForOp forOp, unsigned loopStartIndex,
                               unsigned loopEndIndex) {
    // A root defined outside the loop and touched in the body remains live
    // across the back-edge, even if its last use appears before a loop-local
    // allocation in the linear walk.
    for (RootInfo &info : roots) {
      if (isRootDefinedInRegion(info.root, forOp.getRegion())) {
        continue;
      }
      if (info.freeIndex >= loopStartIndex) {
        info.freeIndex = std::max(info.freeIndex, loopEndIndex);
      }
    }

    auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    for (auto [iterArg, result, initArg, yielded] :
         llvm::zip(forOp.getRegionIterArgs(), forOp.getResults(),
                   forOp.getInitArgs(), yieldOp.getResults())) {
      RootList loopCarriedRoots =
          unionRoots(getRoots(initArg), getRoots(yielded));
      setRoots(iterArg, loopCarriedRoots);
      setRoots(result, loopCarriedRoots);

      // Every possible root of an iter arg may be consumed on a later
      // iteration. Conservatively keep the family live for the whole loop and
      // do not apply branch-exclusivity from one iteration across the back-edge.
      markLoopCarriedRootsLive(loopCarriedRoots, loopStartIndex, loopEndIndex);
    }
  }

  void finalizeWhileLoopLiveness(scf::WhileOp whileOp, unsigned loopStartIndex,
                                 unsigned loopEndIndex) {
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
    for (Region &region : whileOp->getRegions()) {
      for (Block &block : region) {
        for (BlockArgument arg : block.getArguments()) {
          loopCarriedRoots = unionRoots(loopCarriedRoots, getRoots(arg));
        }
        if (auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(
                block.getTerminator())) {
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
  void registerRootAlloc(Operation *op, Value result, unsigned index) {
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
  void recordRootAliases(Operation *op) {
      if (cvPreparedMode) {
          if (auto address = dyn_cast<pto::TileBufAddrOp>(op))
              setRoots(address.getDst(), getRoots(address.getSrc()));
          else if (auto cast = dyn_cast<pto::CastPtrOp>(op))
              setRoots(cast.getResult(), getRoots(cast.getInput()));
          else if (auto add = dyn_cast<pto::AddPtrOp>(op))
              setRoots(add.getResult(), getRoots(add.getPtr()));
          else if (auto tile = dyn_cast<pto::AllocTileOp>(op)) {
              if (tile->hasAttr("pto.cv.borrowed") && tile.getAddr())
                  setRoots(tile.getResult(), getRoots(tile.getAddr()));
          }
      }
    if (op->getNumResults() == 1 && getTileViewSource(op->getResult(0))) {
      Value result = op->getResult(0);
      Value source = getTileViewSource(result);
      setRoots(result, getRoots(source));
      propagateSplitTpopDerived(result, ValueRange{source});
    } else if (auto multiGet = dyn_cast<pto::MultiTileGetOp>(op)) {
      setRoots(multiGet.getResult(), getRoots(multiGet.getSource()));
      propagateSplitTpopDerived(multiGet.getResult(),
                                ValueRange{multiGet.getSource()});
    } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
      setRoots(select.getResult(),
               unionRoots(getRoots(select.getTrueValue()),
                          getRoots(select.getFalseValue())));
      propagateSplitTpopDerived(select.getResult(),
                                ValueRange{select.getTrueValue(),
                                           select.getFalseValue()});
    } else if (auto branchOp = dyn_cast<RegionBranchOpInterface>(op)) {
      seedRegionBranchEntryAliases(branchOp);
    }
  }

  void recordCVVFCall(func::CallOp call, unsigned index)
  {
      auto effects = getCVVFEffects(call);
      if (mlir::failed(effects)) {
          call.emitError("cannot derive prepared VF memory effects");
          failed = true;
          return;
      }
      OpAccess access;
      access.op = call;
      access.pipe = PIPE::PIPE_V;
      access.opIndex = facts.opAccesses.size();
      access.inLoop = isInsideLoop(call);
      for (auto [i, operand] : llvm::enumerate(call.getOperands())) {
          if (effects->reads[i]) {
              markUse(operand, index);
              appendAccessRoots(access.reads, operand);
          }
          if (effects->writes[i]) {
              // A VF may update only a row. Preserve earlier outstanding uses.
              markWrite(operand, index, /*pureOverwrite=*/false);
              appendAccessRoots(access.writes, operand);
          }
      }
      addForbidAliasBetweenRoots(access.writes, access.reads);
      addForbidAliasBetweenRoots(access.writes, access.writes);
      recordRootAccessStats(access.reads, access.pipe, /*isWrite=*/false, access.inLoop);
      recordRootAccessStats(access.writes, access.pipe, /*isWrite=*/true, access.inLoop);
      facts.opAccesses.push_back(std::move(access));
  }

  // Reads/writes: mark every non-DPS-init operand as a use; DPS inits are
  // marked read when the op has a read effect and always marked written.
  void recordAccesses(Operation *op, unsigned index, ValueRange dpsInits) {
      if (cvPreparedMode) {
          // Forming a pointer is not itself a read of the pointed-to data.
          if (isa<pto::TileBufAddrOp, pto::CastPtrOp, pto::AddPtrOp>(op))
              return;
          if (auto call = dyn_cast<func::CallOp>(op)) {
              auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
              if (callee && callee->hasAttr("pto.cv.prepared_vf"))
                  return recordCVVFCall(call, index);
          }
      }
    for (Value operand : op->getOperands()) {
      if (llvm::is_contained(dpsInits, operand)) {
        continue;
      }
      markUse(operand, index);
    }
    for (Value init : dpsInits) {
      bool readsOldValue = hasReadEffectOnValue(op, init);
      if (readsOldValue) {
        markUse(init, index);
      }
      markWrite(init, index, /*pureOverwrite=*/!readsOldValue);
    }
  }

  // Recurse into nested regions, keeping region-branch alias bookkeeping in
  // sync.
  void walkNestedRegions(Operation *op) {
    if (auto branchOp = dyn_cast<RegionBranchOpInterface>(op)) {
      for (Region &nested : op->getRegions()) {
        walkRegion(nested);
        if (failed) {
          return;
        }
        finalizeRegionBranchAliasesFromRegion(branchOp, nested);
      }
    } else {
      for (Region &nested : op->getRegions()) {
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

  void walkRegion(Region &region) {
    for (Block &block : region) {
      for (Operation &opRef : block) {
        Operation *op = &opRef;
        unsigned index = linearOps.size();
        linearOps.push_back(op);
        opToIndex[op] = index;

        if (auto allocTile = dyn_cast<pto::AllocTileOp>(op)) {
          if (!allocTile.getAddr()) {
            bool isIgnoredTmp = isA5IgnoredTmpAlloc(allocTile);
            if (isIgnoredTmp) {
              continue;
            }
            registerRootAlloc(op, allocTile.getResult(), index);
          }
        } else if (auto allocMulti = dyn_cast<pto::AllocMultiTileOp>(op)) {
          if (!allocMulti.getAddr()) {
            registerRootAlloc(op, allocMulti.getResult(), index);
          }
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

static bool lifetimesStrictlyOverlap(const RootInfo &lhs, const RootInfo &rhs) {
  return !(lhs.freeIndex <= rhs.allocIndex || rhs.freeIndex <= lhs.allocIndex);
}

static bool areBranchExclusive(Value lhs, Value rhs, const ConflictFacts &facts) {
  if (facts.loopCarriedRoots.contains(lhs) ||
      facts.loopCarriedRoots.contains(rhs)) {
    return false;
  }
  auto it = facts.branchExclusiveRoots.find(lhs);
  if (it == facts.branchExclusiveRoots.end()) {
    return false;
  }
  return llvm::is_contained(it->second, rhs);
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

static bool hasTargetHazard(const RootInfo &input, const RootInfo &writer,
                            const ConflictFacts &facts) {
  if (!facts.targetHazardEnabled) {
    return false;
  }

  if (!facts.loadDerivedRoots.contains(input.root) ||
      !facts.tpopConsumerRoots.contains(writer.root)) {
    return false;
  }

  auto found = facts.tpopConsumerWriteIndices.find(writer.root);
  if (found == facts.tpopConsumerWriteIndices.end()) {
    return false;
  }

  return llvm::is_contained(found->second, input.freeIndex);
}

static bool gateTargetHazard(const RootInfo &lhs, const RootInfo &rhs,
                             const ConflictFacts &facts) {
  return !hasTargetHazard(lhs, rhs, facts) && !hasTargetHazard(rhs, lhs, facts);
}

static bool gateSemanticNoAlias(const RootInfo &lhs, const RootInfo &rhs,
                                const PlannerAnalysis &analysis) {
  return !analysis.hasForbidAlias(lhs.root, rhs.root);
}

static bool canShare(const RootInfo &lhs, const RootInfo &rhs,
                     const PlannerAnalysis &analysis) {
  const ConflictFacts &facts = analysis.facts;
  return gateLifetimeAndPhi(lhs, rhs, facts) &&
         gateTargetHazard(lhs, rhs, facts) &&
         gateSemanticNoAlias(lhs, rhs, analysis);
}

static bool canJoinReuseGroup(const RootInfo &info, const ReuseGroup &group,
                              const PlannerAnalysis &analysis) {
  if (info.space != group.space) {
    return false;
  }
  for (const RootInfo *member : group.members) {
    if (!canShare(info, *member, analysis)) {
      return false;
    }
  }
  return true;
}

static bool containsRoot(ArrayRef<Value> roots, Value root) {
  return llvm::is_contained(roots, root);
}

static bool accessesRoot(const OpAccess &access, Value root) {
  return containsRoot(access.reads, root) || containsRoot(access.writes, root);
}

static bool accessPairHasMemoryDependency(const OpAccess &lhs,
                                          const OpAccess &rhs, Value lhsRoot,
                                          Value rhsRoot) {
  auto depends = [&lhs, &rhs](Value writtenRoot, Value otherRoot) {
    return containsRoot(lhs.writes, writtenRoot) &&
           (containsRoot(rhs.reads, otherRoot) ||
            containsRoot(rhs.writes, otherRoot));
  };
  auto reverseDepends = [&lhs, &rhs](Value readRoot, Value writtenRoot) {
    return containsRoot(lhs.reads, readRoot) &&
           containsRoot(rhs.writes, writtenRoot);
  };

  return depends(lhsRoot, rhsRoot) || depends(rhsRoot, lhsRoot) ||
         reverseDepends(lhsRoot, rhsRoot) ||
         reverseDepends(rhsRoot, lhsRoot);
}

static bool isNearNeighbor(const OpAccess &lhs, const OpAccess &rhs,
                           unsigned lookahead) {
  unsigned lhsIndex = lhs.opIndex;
  unsigned rhsIndex = rhs.opIndex;
  unsigned distance = lhsIndex > rhsIndex ? lhsIndex - rhsIndex
                                          : rhsIndex - lhsIndex;
  return distance > 0 && distance <= lookahead;
}

static uint64_t loopWeightedPenalty(uint64_t penalty, const OpAccess &lhs,
                                    const OpAccess &rhs) {
  constexpr uint64_t kLoopWeight = 4;
  return (lhs.inLoop || rhs.inLoop) ? penalty * kLoopWeight : penalty;
}

static uint64_t getRootPairReuseCost(Value lhsRoot, Value rhsRoot,
                                     const ConflictFacts &facts) {
  if (lhsRoot == rhsRoot) {
    return 0;
  }

  constexpr unsigned kPipeVLookahead = 1;
  constexpr unsigned kMteLookahead = 1;
  constexpr uint64_t kPipeVOverlapPenalty = 10;
  constexpr uint64_t kMte3ToMte2Penalty = 20;

  uint64_t cost = 0;
  for (const OpAccess &lhs : facts.opAccesses) {
    if (!accessesRoot(lhs, lhsRoot) && !accessesRoot(lhs, rhsRoot)) {
      continue;
    }

    for (const OpAccess &rhs : facts.opAccesses) {
      if (lhs.opIndex >= rhs.opIndex) {
        continue;
      }
      if (!accessesRoot(rhs, lhsRoot) && !accessesRoot(rhs, rhsRoot)) {
        continue;
      }

      if (lhs.pipe == PIPE::PIPE_V && rhs.pipe == PIPE::PIPE_V &&
          isNearNeighbor(lhs, rhs, kPipeVLookahead) &&
          accessPairHasMemoryDependency(lhs, rhs, lhsRoot, rhsRoot)) {
        cost += loopWeightedPenalty(kPipeVOverlapPenalty, lhs, rhs);
      }

      if (lhs.pipe == PIPE::PIPE_MTE3 && rhs.pipe == PIPE::PIPE_MTE2 &&
          isNearNeighbor(lhs, rhs, kMteLookahead)) {
        bool storeSourceThenLoadDst =
            (containsRoot(lhs.reads, lhsRoot) &&
             containsRoot(rhs.writes, rhsRoot)) ||
            (containsRoot(lhs.reads, rhsRoot) &&
             containsRoot(rhs.writes, lhsRoot));
        if (storeSourceThenLoadDst) {
          cost += loopWeightedPenalty(kMte3ToMte2Penalty, lhs, rhs);
        }
      }
    }
  }
  return cost;
}

static uint64_t getGroupReuseCost(const RootInfo &info,
                                  const ReuseGroup &group,
                                  const ConflictFacts &facts) {
  uint64_t cost = 0;
  for (const RootInfo *member : group.members) {
    cost += getRootPairReuseCost(info.root, member->root, facts);
  }
  return cost;
}

static bool isHotRoot(const RootInfo &info) {
  if (info.loopAccessCount > 0 &&
      (info.accessCount >= mlir::pto::kValue2 || info.pipeVAccessCount > 0 ||
       info.mteAccessCount > 0)) {
    return true;
  }

  // Some PTODSL kernels express repeated work through task/block parallelism
  // rather than an explicit scf.for in PTO IR. Repeated local accesses on
  // PIPE_V/MTE are still hot enough that over-clustering can hurt scheduling.
  return info.accessCount >= mlir::pto::kValue2 &&
         (info.pipeVAccessCount > 0 || info.mteAccessCount > 0);
}

static uint64_t getRootHotness(const RootInfo &info) {
  uint64_t hotness = info.accessCount;
  hotness += static_cast<uint64_t>(info.loopAccessCount) * mlir::pto::kValue2;
  hotness += static_cast<uint64_t>(info.writeAccessCount);
  hotness += static_cast<uint64_t>(info.pipeVAccessCount) * mlir::pto::kValue2;
  hotness += static_cast<uint64_t>(info.mteAccessCount) * mlir::pto::kValue2;
  return hotness;
}

static uint64_t getHotClusterReuseCost(const RootInfo &info,
                                       const ReuseGroup &group) {
  if (!isHotRoot(info)) {
    return 0;
  }

  constexpr uint64_t kHotClusterPenalty = 6;
  constexpr uint64_t kLoopHotClusterPenalty = 12;
  constexpr uint64_t kBankConflictPenalty = 4;
  constexpr uint64_t kBankConflictModuloBytes = 8192;

  uint64_t cost = 0;
  uint64_t infoHotness = getRootHotness(info);
  for (const RootInfo *member : group.members) {
    if (!isHotRoot(*member)) {
      continue;
    }

    uint64_t pairHotness =
        std::min<uint64_t>(infoHotness, getRootHotness(*member));
    cost += kHotClusterPenalty + pairHotness;
    if (info.loopAccessCount > 0 && member->loopAccessCount > 0) {
      cost += kLoopHotClusterPenalty;
    }

    // Exact co-location is the strongest possible same-bank signal. The
    // planner does not materialize final byte intervals yet, so only model the
    // bank pattern that is known for a reuse candidate: the new root would
    // start at the same offset as every member in this group.
    if (info.alignmentBytes <= kBankConflictModuloBytes &&
        member->alignmentBytes <= kBankConflictModuloBytes) {
      cost += kBankConflictPenalty;
    }
  }
  return cost;
}

using ByteRange = std::pair<uint64_t, uint64_t>;

static FailureOr<uint64_t> placeInFreeRange(uint64_t size, const MemSpec& spec, SmallVectorImpl<ByteRange>& occupied)
{
    llvm::sort(occupied);
    uint64_t cursor = 0;
    for (const auto& [begin, end] : occupied) {
        cursor = alignUp(cursor, spec.alignmentBytes);
        if (cursor <= begin && size <= begin - cursor) {
            break;
        }
        cursor = std::max(cursor, end);
    }
    cursor = alignUp(cursor, spec.alignmentBytes);
    if (cursor > spec.capacityBytes || size > spec.capacityBytes - cursor) {
        return failure();
    }
    occupied.emplace_back(cursor, cursor + size);
    return cursor;
}

static uint64_t getProjectedPackedBytes(
    ArrayRef<ReuseGroup> groups, const RootInfo& info, std::optional<unsigned> joinGroup, uint64_t capacity,
    ArrayRef<ByteRange> reserved)
{
    SmallVector<ByteRange> occupied(reserved);
    uint64_t required = 0;
    auto placeGroup = [&](uint64_t size, uint64_t alignment) {
        if (reserved.empty()) {
            const uint64_t aligned = alignUp(required, alignment);
            required = aligned + std::min(size, capacity + 1);
        } else {
            const auto base = placeInFreeRange(size, {capacity, alignment}, occupied);
            required = succeeded(base) ? std::max(required, *base + size) : capacity + 1;
        }
    };
    for (auto [index, group] : llvm::enumerate(groups)) {
        const bool joins = joinGroup && *joinGroup == index;
        const uint64_t size = joins ? std::max(group.sizeBytes, info.totalBytes) : group.sizeBytes;
        const uint64_t alignment = joins ? std::max(group.alignmentBytes, info.alignmentBytes) : group.alignmentBytes;
        placeGroup(size, alignment);
        if (required > capacity) {
            return required;
        }
    }
    if (!joinGroup) {
        placeGroup(info.totalBytes, info.alignmentBytes);
    }
    return required;
}

// Whether the best reuse group should be preferred over a fresh group.
static bool preferReuseOverFresh(
    RootInfo& info, const MemSpec& spec, SmallVectorImpl<ReuseGroup>& groups, bool bestFits, uint64_t bestCost,
    uint64_t bestProjectedBytes, unsigned bestOrder, ArrayRef<ByteRange> reserved)
{
    uint64_t freshProjectedBytes = getProjectedPackedBytes(groups, info, std::nullopt, spec.capacityBytes, reserved);
    bool freshFits = freshProjectedBytes <= spec.capacityBytes;
    uint64_t freshSlack = freshFits ? spec.capacityBytes - freshProjectedBytes : 0;
    uint64_t pressureReserve = std::max(info.totalBytes, info.alignmentBytes);
    // The cost model is a performance hint, not a correctness gate. When local
    // memory is already tight, do not let a fresh address outrank a legal reuse
    // group; future roots may still need the remaining tail bytes.
    if (bestFits && freshFits && freshSlack < pressureReserve) {
        return true;
    }

    // Fresh groups are not free: cost 1 lets true zero-cost reuse keep the old
    // compact layout, while still avoiding positive-cost PIPE/MTE co-location
    // when local capacity is available.
    uint64_t freshCost = groups.empty() ? 0 : 1;
    unsigned freshOrder = groups.size();

    auto isBetter = [](bool lhsFits, uint64_t lhsCost, uint64_t lhsBytes, unsigned lhsOrder, bool rhsFits,
                       uint64_t rhsCost, uint64_t rhsBytes, unsigned rhsOrder) {
        if (lhsFits != rhsFits) {
            return lhsFits;
        }
        return std::tie(lhsCost, lhsBytes, lhsOrder) < std::tie(rhsCost, rhsBytes, rhsOrder);
    };
    return !isBetter(
        freshFits, freshCost, freshProjectedBytes, freshOrder, bestFits, bestCost, bestProjectedBytes, bestOrder);
}

static ReuseGroup* chooseReuseGroupByCost(
    RootInfo& info, SmallVectorImpl<ReuseGroup>& groups, const PlannerAnalysis& analysis, const MemSpec& spec,
    ArrayRef<ByteRange> reserved)
{
    ReuseGroup* bestGroup = nullptr;
    uint64_t bestCost = std::numeric_limits<uint64_t>::max();
    uint64_t bestProjectedBytes = std::numeric_limits<uint64_t>::max();
    unsigned bestOrder = std::numeric_limits<unsigned>::max();
    bool bestFits = false;

    for (auto [index, group] : llvm::enumerate(groups)) {
        if (!canJoinReuseGroup(info, group, analysis)) {
            continue;
        }

        uint64_t projectedBytes =
            getProjectedPackedBytes(groups, info, static_cast<unsigned>(index), spec.capacityBytes, reserved);
        bool fits = projectedBytes <= spec.capacityBytes;
        uint64_t cost = getGroupReuseCost(info, group, analysis.facts) + getHotClusterReuseCost(info, group);
        const bool preferred = (!bestGroup && !bestFits) || (fits != bestFits && fits) ||
            (fits == bestFits &&
             std::tie(cost, projectedBytes, index) < std::tie(bestCost, bestProjectedBytes, bestOrder));
        if (preferred) {
            bestGroup = &group;
            bestCost = cost;
            bestProjectedBytes = projectedBytes;
            bestOrder = static_cast<unsigned>(index);
            bestFits = fits;
        }
    }

    if (!bestGroup) {
        return nullptr;
    }
    if (preferReuseOverFresh(info, spec, groups, bestFits, bestCost, bestProjectedBytes, bestOrder, reserved)) {
        return bestGroup;
    }
    return nullptr;
}

static SmallVector<uint64_t> buildSlotOffsets(uint64_t base, uint64_t slotBytes,
                                              uint64_t slotCount) {
  SmallVector<uint64_t> offsets;
  offsets.reserve(slotCount);
  for (uint64_t slot = 0; slot < slotCount; ++slot) {
    offsets.push_back(base + slot * slotBytes);
  }
  return offsets;
}

static FailureOr<uint64_t> planReserveBufferBase(
    pto::ReserveBufferOp reserveOp, const MemSpec &spec, SmallVectorImpl<ByteRange> &occupied)
{
    const auto size = static_cast<uint64_t>(reserveOp.getSize());
    if (size > spec.capacityBytes) {
        return failure();
    }
    return placeInFreeRange(alignUp(size, spec.alignmentBytes), spec, occupied);
}

static LogicalResult
validateManualReserveBufferBase(pto::ReserveBufferOp reserveOp,
                                const MemSpec &spec) {
  auto baseAttr = reserveOp.getBaseAttr();
  if (!baseAttr) {
    return reserveOp.emitError("expects 'base' when 'auto' is false");
  }

  int64_t signedBase = baseAttr.getInt();
  if (signedBase < 0) {
    return reserveOp.emitError(
        "expects 'base' to be non-negative when present");
  }

  uint64_t base = static_cast<uint64_t>(signedBase);
  if (base % spec.alignmentBytes != 0) {
    return reserveOp.emitError("expects 'base' to be aligned to ")
           << spec.alignmentBytes << " bytes for "
           << stringifyEnum(reserveOp.getLocation().getAddressSpace());
  }

  uint64_t size = static_cast<uint64_t>(reserveOp.getSize());
  if (base > spec.capacityBytes || size > spec.capacityBytes - base) {
    return reserveOp.emitError("reserved range exceeds ")
           << stringifyEnum(reserveOp.getLocation().getAddressSpace())
           << " capacity: base " << base << " + size " << size << " > "
           << spec.capacityBytes << " bytes";
  }

  return success();
}

static LogicalResult
validateReserveBufferForPlanMemory(pto::ReserveBufferOp reserveOp,
                                   PTOArch arch) {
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

class AllocTileOpAddPlannedAddressPattern
    : public OpRewritePattern<pto::AllocTileOp> {
public:
  explicit AllocTileOpAddPlannedAddressPattern(
      MLIRContext *context,
      DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets)
      : OpRewritePattern<pto::AllocTileOp>(context),
        buffer2Offsets(std::move(buffer2Offsets)) {}

  LogicalResult matchAndRewrite(pto::AllocTileOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getAddr()) {
      return failure();
    }

    Type tileType = op.getResult().getType();
    if (!isa<TileBufType, ConvTileBufType>(tileType)) {
      return failure();
    }

    auto it = buffer2Offsets.find(op.getResult());
    if (it == buffer2Offsets.end() || it->second.empty()) {
      return failure();
    }

    if (it->second.size() != 1) {
      return rewriter.notifyMatchFailure(
          op, "single alloc_tile root expects exactly one planned address");
    }

    Value addr = rewriter.create<arith::ConstantIntOp>(op.getLoc(),
                                                       it->second.front(), 64);
    auto planned = rewriter.create<pto::AllocTileOp>(
        op.getLoc(), tileType, addr,
        op.getValidRow() ? op.getValidRow() : Value(),
        op.getValidCol() ? op.getValidCol() : Value(),
        pto::ConvTileConfigAttr());
    for (NamedAttribute attr : op->getAttrs()) {
      if (attr.getName().getValue() == "operandSegmentSizes") {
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

class AllocMultiTileOpAddPlannedAddressesPattern
    : public OpRewritePattern<pto::AllocMultiTileOp> {
public:
  explicit AllocMultiTileOpAddPlannedAddressesPattern(
      MLIRContext *context,
      DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets)
      : OpRewritePattern<pto::AllocMultiTileOp>(context),
        buffer2Offsets(std::move(buffer2Offsets)) {}

  LogicalResult matchAndRewrite(pto::AllocMultiTileOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getAddr() || op->hasAttr(pto::kPtoMultiBufferAddrsAttrName)) {
      return failure();
    }

    auto it = buffer2Offsets.find(op.getResult());
    if (it == buffer2Offsets.end() || it->second.empty()) {
      return failure();
    }
    if (it->second.size() != op.getResult().getType().getCount()) {
      return rewriter.notifyMatchFailure(
          op, "planned address count does not match multi_tile_buf count");
    }

    SmallVector<int64_t> addrs;
    addrs.reserve(it->second.size());
    for (uint64_t offset : it->second) {
      addrs.push_back(static_cast<int64_t>(offset));
    }
    rewriter.modifyOpInPlace(op, [&op, &rewriter, &addrs] {
      op->setAttr(pto::kPtoMultiBufferAddrsAttrName,
                  rewriter.getDenseI64ArrayAttr(addrs));
    });
    return success();
  }

private:
  DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets;
};

static LogicalResult materializePlannedOffsets(
    func::FuncOp func, DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets) {
  RewritePatternSet patterns(func.getContext());
  patterns.add<AllocTileOpAddPlannedAddressPattern>(patterns.getContext(),
                                                    buffer2Offsets);
  patterns.add<AllocMultiTileOpAddPlannedAddressesPattern>(
      patterns.getContext(), buffer2Offsets);
  if (mlir::failed(applyPatternsAndFoldGreedily(func, std::move(patterns))))
    return failure();
  return success();
}

} // namespace

// Assign every root in `roots` to a reuse group (creating fresh groups as
// needed) and lay the groups out consecutively. Returns the total bytes
// required for the space.
static uint64_t assignReuseGroupsAndLayout(
    SmallVectorImpl<RootInfo*>& roots, AddressSpace space, const PlannerAnalysis& analysis, const MemSpec& spec,
    SmallVectorImpl<ReuseGroup>& groups, ArrayRef<ByteRange> reserved)
{
    for (RootInfo* info : roots) {
        ReuseGroup* chosen = chooseReuseGroupByCost(*info, groups, analysis, spec, reserved);
        if (!chosen) {
            ReuseGroup group;
            group.space = space;
            group.alignmentBytes = info->alignmentBytes;
            groups.push_back(std::move(group));
            chosen = &groups.back();
        }

        chosen->members.push_back(info);
        chosen->sizeBytes = std::max(chosen->sizeBytes, info->totalBytes);
        chosen->alignmentBytes = std::max(chosen->alignmentBytes, info->alignmentBytes);
    }

    uint64_t scopeRequiredBytes = 0;
    uint64_t cursor = 0;
    SmallVector<ByteRange> occupied(reserved);
    for (ReuseGroup& group : groups) {
        if (reserved.empty()) {
            cursor = alignUp(cursor, group.alignmentBytes);
        } else {
            auto base = placeInFreeRange(group.sizeBytes, {spec.capacityBytes, group.alignmentBytes}, occupied);
            if (failed(base)) {
                return spec.capacityBytes + 1;
            }
            cursor = *base;
        }
        group.offsetBytes = cursor;
        if (cursor > spec.capacityBytes || group.sizeBytes > spec.capacityBytes - cursor) {
            const uint64_t maxBytes = std::numeric_limits<uint64_t>::max() / kValue8;
            return cursor + std::min(group.sizeBytes, maxBytes - cursor);
        }

        for (RootInfo* member : group.members) {
            member->offsets = buildSlotOffsets(group.offsetBytes, member->slotBytes, member->slotCount);
        }
        scopeRequiredBytes = std::max(scopeRequiredBytes, group.offsetBytes + group.sizeBytes);
        cursor = group.offsetBytes + group.sizeBytes;
    }
    return scopeRequiredBytes;
}

// Plan all roots of one address space into `buffer2Offsets`. Fails (with a
// diagnostic) when the space overflows its capacity.
static LogicalResult planOneAddressSpace(
    func::FuncOp func, AddressSpace space, SmallVectorImpl<RootInfo*>& roots, const PlannerAnalysis& analysis,
    bool orderBySize, DenseMap<Value, SmallVector<uint64_t>>& buffer2Offsets, const MemSpec& spec, StringRef poolName,
    ArrayRef<ByteRange> reserved = {})
{
    bool sizeFirstForSpace = orderBySize && !isCubeLocalSpace(space);
    llvm::stable_sort(roots, [sizeFirstForSpace](const RootInfo* lhs, const RootInfo* rhs) {
        if (sizeFirstForSpace && lhs->totalBytes != rhs->totalBytes) {
            return lhs->totalBytes > rhs->totalBytes;
        }
        if (lhs->allocIndex != rhs->allocIndex) {
            return lhs->allocIndex < rhs->allocIndex;
        }
        return lhs->stableOrder < rhs->stableOrder;
    });

    SmallVector<ReuseGroup> groups;
    uint64_t scopeRequiredBytes = assignReuseGroupsAndLayout(roots, space, analysis, spec, groups, reserved);
    if (scopeRequiredBytes > spec.capacityBytes) {
        func.emitError() << poolName << " overflow, requires " << (scopeRequiredBytes * mlir::pto::kValue8)
                         << " bits while " << (spec.capacityBytes * mlir::pto::kValue8) << " bits available";
        return failure();
    }

    for (RootInfo* info : roots) {
        buffer2Offsets[info->root] = info->offsets;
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
        return scale.defOp->emitError("MX scale and payload rings must select the same slot "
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
        const bool hasShadowConstraint = shadows.contains(root) ||
            llvm::any_of(neighbors, [&](Value neighbor) { return shadows.contains(neighbor); });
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
            return info.defOp->emitError("cannot plan local MX scale storage in a bank used by an external "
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
            return getPlannedRoot(analysis, link.payload).defOp->emitError(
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
    auto getRoots = [&](Value value) { return analysis.getRoots(value); };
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
    const bool hasLocalScale = llvm::any_of(analysis.roots, [](const RootInfo& info) {
        return info.mxBank.has_value();
    });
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

static void deriveScaleAddresses(PlannerAnalysis& analysis, ArrayRef<MxScaleAllocationLink> links,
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
    SmallVectorImpl<ByteRange>& ranges)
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
    PlannerAnalysis& analysis, const MxScalePlan& plan, bool orderBySize,
    DenseMap<Value, SmallVector<uint64_t>>& buffer2Offsets)
{
    for (auto [bank, payloadSpace, name] : {std::tuple{MxScaleBank::Left, AddressSpace::LEFT, "L0A_MX"},
                                          std::tuple{MxScaleBank::Right, AddressSpace::RIGHT, "L0B_MX"}}) {
        SmallVector<ByteRange> shadows;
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
        if (failed(planOneAddressSpace(
            analysis.func, AddressSpace::SCALING, unpaired, analysis, orderBySize, buffer2Offsets, spec, name,
            shadows))) {
            return failure();
        }
    }
    return success();
}

// Reserve base addresses for every reserve_buffer, placing them in free
// holes left by the planned roots. Sets `failedFlag` when a reserve cannot
// be satisfied.
static void planReserveBuffers(func::FuncOp func, const SmallVectorImpl<RootInfo>& roots, bool& failedFlag)
{
    DenseMap<AddressSpace, SmallVector<std::pair<uint64_t, uint64_t>>> occupiedBySpace;
    for (const RootInfo& info : roots) {
        if (info.mxBank || info.offsets.empty()) {
            continue;
        }
        occupiedBySpace[info.space].push_back({info.offsets.front(), info.offsets.front() + info.totalBytes});
    }

    MLIRContext* ctx = func.getContext();
    PTOArch arch = getTargetArch(func);
    func.walk([&failedFlag, &occupiedBySpace, ctx, arch](pto::ReserveBufferOp reserveOp) -> WalkResult {
        if (mlir::failed(validateReserveBufferForPlanMemory(reserveOp, arch))) {
            failedFlag = true;
            return WalkResult::interrupt();
        }

        AddressSpace space = reserveOp.getLocation().getAddressSpace();
        MemSpec spec = getMemSpec(arch, space);
        auto baseOr = planReserveBufferBase(reserveOp, spec, occupiedBySpace[space]);
        if (mlir::failed(baseOr)) {
            reserveOp.emitError("failed to reserve a local memory hole for "
                                "reserve_buffer");
            failedFlag = true;
            return WalkResult::interrupt();
        }

        reserveOp->setAttr(
            "base", IntegerAttr::get(IntegerType::get(ctx, mlir::pto::kValue32), static_cast<int32_t>(*baseOr)));
        return WalkResult::advance();
    });
}

// Reject any live alloc_tile that still has no planned address.
static LogicalResult verifyNoUnplannedAllocTile(func::FuncOp func) {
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

// Capture the actual plan before materialization replaces logical root ops.
static void recordCVMemoryPlan(func::FuncOp func, const PlannerAnalysis& analysis)
{
    Builder b(func.getContext());
    SmallVector<Attribute> allocations;
    for (const RootInfo& root : analysis.roots) {
        auto identity = root.defOp->getAttrOfType<StringAttr>("pto.costmodel.buffer_id");
        std::string fallback = (func.getSymName() + ":compiler:" + Twine(root.stableOrder)).str();
        SmallVector<int64_t> offsets(root.offsets.begin(), root.offsets.end());
        allocations.push_back(b.getDictionaryAttr(
            {b.getNamedAttr("buffer_id", identity ? identity : b.getStringAttr(fallback)),
             b.getNamedAttr("ownership", b.getStringAttr("local")),
             b.getNamedAttr("space", b.getStringAttr(stringifyEnum(root.space))),
             b.getNamedAttr("slot_bytes", b.getI64IntegerAttr(root.slotBytes)),
             b.getNamedAttr("alignment", b.getI64IntegerAttr(root.alignmentBytes)),
             b.getNamedAttr(
                 "compiler_budget_bytes",
                 b.getI64IntegerAttr(getMemSpec(getTargetArch(func), root.space).capacityBytes)),
             b.getNamedAttr("addresses", b.getDenseI64ArrayAttr(offsets)),
             b.getNamedAttr("first_access", b.getI64IntegerAttr(root.allocIndex)),
             b.getNamedAttr("last_access", b.getI64IntegerAttr(root.freeIndex))}));
    }
    func->setAttr("pto.cv.memory_plan", b.getArrayAttr(allocations));
    SmallVector<Attribute> reservations;
    func.walk([&](pto::ReserveBufferOp reserve) {
        reservations.push_back(b.getDictionaryAttr(
            {b.getNamedAttr("name", reserve.getNameAttr()),
             b.getNamedAttr("space", b.getStringAttr(stringifyEnum(reserve.getLocation().getAddressSpace()))),
             b.getNamedAttr("address", reserve.getBaseAttr()),
             b.getNamedAttr(
                 "allocated_bytes",
                 b.getI64IntegerAttr(alignUp(
                     reserve.getSize(),
                     getMemSpec(getTargetArch(func), reserve.getLocation().getAddressSpace()).alignmentBytes))),
             b.getNamedAttr(
                 "compiler_budget_bytes",
                 b.getI64IntegerAttr(
                     getMemSpec(getTargetArch(func), reserve.getLocation().getAddressSpace()).capacityBytes)),
             b.getNamedAttr("bytes", b.getI64IntegerAttr(reserve.getSize()))}));
    });
    func->setAttr("pto.cv.reservations", b.getArrayAttr(reservations));
}

static LogicalResult runModernPlanMemory(func::FuncOp func, llvm::StringRef memMode, bool orderBySize)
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

    // Restrict address reuse to configurations covered by the completion
    // proof. The ordinary allocator still places all objects.
    if (analysis.cvPreparedMode && func->hasAttr("pto.cv.no_address_reuse")) {
        for (const RootInfo& a : analysis.roots)
            for (const RootInfo& b : analysis.roots)
                if (a.stableOrder < b.stableOrder && a.space == b.space)
                    analysis.addForbidAlias(a.root, b.root);
    }

    DenseMap<Value, SmallVector<uint64_t>> buffer2Offsets;
    const auto arch = getTargetArch(func);
    auto scalePlan = prepareMxScalePlan(analysis, arch);
    if (failed(scalePlan)) {
        return failure();
    }

    llvm::MapVector<AddressSpace, SmallVector<RootInfo*>> rootsBySpace;
    for (RootInfo& info : analysis.roots) {
        if (!info.mxBank) {
            rootsBySpace[info.space].push_back(&info);
        }
    }

    for (auto& entry : rootsBySpace) {
        const auto spec = getMemSpec(arch, entry.first);
        const auto name = entry.first == AddressSpace::SCALING ? StringRef("FBUF") : stringifyEnum(entry.first);
        const auto planned =
            planOneAddressSpace(func, entry.first, entry.second, analysis, orderBySize, buffer2Offsets, spec, name);
        if (failed(planned)) {
            return failure();
        }
    }

    deriveScaleAddresses(analysis, scalePlan->links, buffer2Offsets);
    if (arch == PTOArch::A5 && failed(planMxScaleBanks(analysis, *scalePlan, orderBySize, buffer2Offsets))) {
        return failure();
    }
    planReserveBuffers(func, analysis.roots, analysis.failed);

    if (analysis.failed) {
        return failure();
    }
    if (analysis.cvPreparedMode) {
        recordCVMemoryPlan(func, analysis);
    }
    if (mlir::failed(materializePlannedOffsets(func, buffer2Offsets))) {
        return failure();
    }
    if (failed(verifySemanticNoAliasRanges(func))) {
        return failure();
    }

    return verifyNoUnplannedAllocTile(func);
}

namespace {
struct PlanMemoryModernPass
    : public PassWrapper<PlanMemoryModernPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanMemoryModernPass)

  PlanMemoryModernPass() = default;
  explicit PlanMemoryModernPass(const PlanMemoryOptions &options)
      : memMode(options.memMode), orderBySize(options.orderBySize),
        enabled(options.enabled) {}

  StringRef getArgument() const final { return "pto-plan-memory"; }
  StringRef getDescription() const final {
    return "Plan local memory using the modern PTO planner";
  }
  StringRef getName() const final { return "PlanMemoryModern"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<mlir::pto::PTODialect>();
    registry.insert<mlir::arith::ArithDialect>();
    registry.insert<mlir::func::FuncDialect>();
    registry.insert<mlir::scf::SCFDialect>();
  }

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("pto.cv.prepared"))
        moduleOp->setAttr("pto.cv.memory_planner_invoked", BoolAttr::get(&getContext(), enabled));
    SmallVector<func::FuncOp> funcs;
    moduleOp.walk([&funcs](func::FuncOp funcOp) {
      // `pto.tileop.helper` identifies compute-only helpers, not whether a
      // child module needs memory planning.  Skip those helpers themselves,
      // while planning every ordinary function in nested backend modules.
      if (!funcOp->hasAttr("pto.tileop.helper") && !funcOp->hasAttr("pto.cv.prepared_vf")) {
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
      if (failed(
              runModernPlanMemory(funcOp, memMode, orderBySize))) {
        signalPassFailure();
        return;
      }
    }
  }

private:
  std::string memMode = "local";
  bool orderBySize = false;
  bool enabled = true;
};
} // namespace

std::unique_ptr<Pass>
mlir::pto::createPlanMemoryModernPass(const PlanMemoryOptions &options) {
  return std::make_unique<PlanMemoryModernPass>(options);
}

// Anchor the generated pass base registration used by pto-test-opt and the
// textual pass pipeline (`-pass-pipeline=...`), replacing the removed legacy
// planner under the same `pto-plan-memory` argument.
namespace mlir {
namespace pto {
#define GEN_PASS_DEF_PLANMEMORY
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir
