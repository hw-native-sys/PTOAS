// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTOPlanMemoryPolicy.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTileStorage.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/Support/CodeConstants.h"
#include "TileSubviewAddress.h"
#include "Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include <cstdint>
#include <limits>
#include <optional>

using namespace mlir;
using namespace mlir::pto;

namespace {
constexpr unsigned kDimRow = 0;
constexpr unsigned kDimCol = 1;
constexpr int32_t kSlayoutNoneBox = static_cast<int32_t>(pto::SLayout::NoneBox);

struct ResolvedStaticView {
    uint64_t byteOffset = 0;
    TileBufType physicalType;
    TileBufType logicalType;
};

static bool isOneOf(StringRef name, ArrayRef<StringRef> names)
{
    return llvm::is_contained(names, name);
}

static bool isTableNotInplaceSafe(StringRef name)
{
    // An entry here means the destination must not share storage with any
    // source. The planner treats an op that is absent from this table as
    // in-place safe, so a missing entry is a silent wrong-result bug rather
    // than a compile error. Prefer adding an op conservatively over leaving it
    // out: the only cost of a false entry is a lost reuse opportunity.
    //
    // Grouped by rationale:
    // - General non-inplace ops: tands..txors
    // - Forbidden by PTO ISA manual & PyPTO registry (TXOR/TPRELU stay
    //   unconditional until an A5 measurement justifies relaxing them):
    //   txor, tprelu, tscatter
    // - TREM/TREMS: PyPTO forbids reuse outright until narrower dst==src0
    //   rule is covered by a numeric test
    // - Forbidden by PyPTO registry / internal index or gather-insert offset
    //   (`pto.tmov` is deliberately absent; only its X-to-ZZ form forbids
    //   aliasing via getSemanticNoAliasPairs()):
    //   tgatherb, textract, tinsert, mgather, thistogram, tquant
    // - Observed wrong numeric results under in-place reuse: tpart*
    // - Documented in pto-isa TDiv implementation comment: tdiv
    static constexpr StringRef kNotInplaceSafeOps[] = {
        "pto.tands",    "pto.tconcat",    "pto.tconcatidx",  "pto.tdequant",    "pto.tfmod",    "pto.tfmods",
        "pto.tgather",  "pto.tmrgsort",   "pto.tors",        "pto.trecip",      "pto.trsqrt",   "pto.tsort32",
        "pto.ttrans",   "pto.trowargmax", "pto.trowargmin",  "pto.trowmax",     "pto.trowmin",  "pto.trowprod",
        "pto.trowsum",  "pto.tcolargmax", "pto.tcolargmin",  "pto.tcvt",        "pto.txors",    "pto.txor",
        "pto.tprelu",   "pto.tscatter",   "pto.trem",        "pto.trems",       "pto.tgatherb", "pto.textract",
        "pto.tinsert",  "pto.mgather",    "pto.thistogram",  "pto.tquant",      "pto.tpartadd", "pto.tpartmul",
        "pto.tpartmax", "pto.tpartmin",   "pto.tpartargmax", "pto.tpartargmin", "pto.tpartsel", "pto.tdiv",
    };
    return isOneOf(name, kNotInplaceSafeOps);
}

static void recordExpandOutputAliasForbids(StringRef name, InplacePolicy& policy)
{
    const bool isExpand = isOneOf(name, {"pto.trowexpand", "pto.tcolexpand"});
    if (isExpand) {
        policy.forbidOutputAliasOperands.push_back(0);
    }
    static constexpr StringRef kExpandBinOps[] = {
        "pto.trowexpandadd", "pto.trowexpanddiv", "pto.trowexpandexpdif", "pto.trowexpandmax", "pto.trowexpandmin",
        "pto.trowexpandmul", "pto.trowexpandsub", "pto.tcolexpandadd",    "pto.tcolexpanddiv", "pto.tcolexpandexpdif",
        "pto.tcolexpandmax", "pto.tcolexpandmin", "pto.tcolexpandmul",    "pto.tcolexpandsub",
    };
    const bool isExpandBinOp = isOneOf(name, kExpandBinOps);
    if (isExpandBinOp) {
        policy.forbidOutputAliasOperands.push_back(1);
    }
}

static void recordTypedOpOutputAliasForbids(Operation* op, StringRef name, InplacePolicy& policy)
{
    if (auto tsel = dyn_cast<TSelOp>(op)) {
        policy.forbidOutputAliasValues.push_back(tsel.getMask());
        if (Value tmp = tsel.getTmp()) {
            policy.forbidOutputAliasValues.push_back(tmp);
        }
    }
    if (auto tsels = dyn_cast<TSelSOp>(op)) {
        policy.forbidOutputAliasValues.push_back(tsels.getMask());
        if (Value tmp = tsels.getTmp()) {
            policy.forbidOutputAliasValues.push_back(tmp);
        }
    }
    // TADDC and friends lower to a two-step add that reads the carry again
    // after the destination has been written.
    const bool readsCarryAfterWrite = isOneOf(name, {"pto.taddc", "pto.tsubc", "pto.taddsc", "pto.tsubsc"});
    if (readsCarryAfterWrite) {
        policy.forbidOutputAliasOperands.push_back(mlir::pto::kValue2);
    }
    if (auto tci = dyn_cast<TCIOp>(op)) {
        if (Value tmp = tci.getTmp()) {
            policy.forbidOutputAliasValues.push_back(tmp);
        }
    }
}

static bool collectStaticViewChain(Value value, Value expectedRoot, SmallVectorImpl<Value>& chain)
{
    Value current = value;
    while (current != expectedRoot) {
        if (!current) {
            return false;
        }
        chain.push_back(current);
        if (auto subview = current.getDefiningOp<pto::SubViewOp>()) {
            current = subview.getSource();
            continue;
        }
        if (Value viewSrc = getTileViewSource(current)) {
            current = viewSrc;
            continue;
        }
        return false;
    }
    return true;
}

static bool resolveMultiTileRootStep(
    MultiTileBufType multi, Value expectedRoot, uint64_t slotBytes, SmallVectorImpl<Value>& chain,
    uint64_t& totalOffset, TileBufType& physicalType)
{
    if (chain.empty()) {
        return false;
    }
    auto get = chain.pop_back_val().getDefiningOp<MultiTileGetOp>();
    const bool matchesSource = static_cast<bool>(get) && get.getSource() == expectedRoot;
    if (!matchesSource) {
        return false;
    }
    auto slot = getConstantIntValue(get.getSlot());
    const bool validSlot = slot.has_value() && *slot >= 0 && static_cast<uint64_t>(*slot) < multi.getCount();
    if (!validSlot) {
        return false;
    }
    // Use the same aligned stride as buildSlotOffsets. The planner has
    // already checked that slotBytes * count fits in uint64_t.
    totalOffset = static_cast<uint64_t>(*slot) * slotBytes;
    physicalType = multi.getSlotType();
    return true;
}

// Compute the exact static byte offset and inherited physical layout from a
// planned root to `value`, when statically known. Propagate physical layout
// top-down from `expectedRoot` via `getTileSubviewPhysicalType` so nested
// subviews inherit the parent physical strides instead of using intermediate
// logical shapes.
static std::optional<ResolvedStaticView> resolveStaticRootView(Value value, Value expectedRoot, uint64_t slotBytes)
{
    SmallVector<Value> chain;
    if (!collectStaticViewChain(value, expectedRoot, chain)) {
        return std::nullopt;
    }

    auto physicalType = dyn_cast<TileBufType>(expectedRoot.getType());
    uint64_t totalOffset = 0;
    if (auto multi = dyn_cast<MultiTileBufType>(expectedRoot.getType())) {
        if (!resolveMultiTileRootStep(multi, expectedRoot, slotBytes, chain, totalOffset, physicalType)) {
            return std::nullopt;
        }
    }
    auto logicalType = dyn_cast<TileBufType>(value.getType());
    const bool missingTileType = !static_cast<bool>(physicalType) || !static_cast<bool>(logicalType);
    if (missingTileType) {
        return std::nullopt;
    }
    for (Value stepValue : llvm::reverse(chain)) {
        if (auto subview = stepValue.getDefiningOp<pto::SubViewOp>()) {
            const bool hasPhysicalType = static_cast<bool>(physicalType);
            if (!hasPhysicalType) {
                return std::nullopt;
            }
            auto step = getStaticTileSubviewByteOffset(subview, physicalType);
            const bool invalidStep = !step.has_value() || *step > (std::numeric_limits<uint64_t>::max() - totalOffset);
            if (invalidStep) {
                return std::nullopt;
            }
            totalOffset += *step;
            physicalType = getTileSubviewPhysicalType(subview, physicalType);
            continue;
        }
        if (isa_and_nonnull<pto::CopyTileDescriptorOp>(stepValue.getDefiningOp())) {
            continue;
        }
        // Zero-offset reinterpret views (bitcast / treshape) replace the tile
        // layout for any subsequent subviews.
        physicalType = dyn_cast<TileBufType>(stepValue.getType());
    }
    const bool resolvedPhysical = static_cast<bool>(physicalType);
    if (!resolvedPhysical) {
        return std::nullopt;
    }
    return ResolvedStaticView{totalOffset, physicalType, logicalType};
}

static bool strideMatchesForWindow(
    int64_t lhsStride, int64_t rhsStride, int64_t lhsExtent, int64_t rhsExtent, bool plainLayout)
{
    if (lhsStride == rhsStride) {
        return true;
    }
    return plainLayout && lhsExtent == 1 && rhsExtent == 1;
}

static bool resolvedViewsMatchLayout(const ResolvedStaticView& lhs, const ResolvedStaticView& rhs)
{
    if (lhs.byteOffset != rhs.byteOffset) {
        return false;
    }
    const TileBufType lhsPhys = lhs.physicalType;
    const TileBufType rhsPhys = rhs.physicalType;
    const unsigned lhsElemBits = getPTOTilePhysicalElemBitWidth(lhsPhys);
    const unsigned rhsElemBits = getPTOTilePhysicalElemBitWidth(rhsPhys);
    const bool incompatibleConfig = lhsElemBits == 0 || lhsElemBits != rhsElemBits ||
                                    lhsPhys.getBLayoutValueI32() != rhsPhys.getBLayoutValueI32() ||
                                    lhsPhys.getSLayoutValueI32() != rhsPhys.getSLayoutValueI32() ||
                                    lhsPhys.getSFractalSizeI32() != rhsPhys.getSFractalSizeI32();
    if (incompatibleConfig) {
        return false;
    }
    int64_t lhsRowStride = 0;
    int64_t lhsColStride = 0;
    int64_t rhsRowStride = 0;
    int64_t rhsColStride = 0;
    const bool gotStrides = getTilePointerStrides(lhsPhys, lhsRowStride, lhsColStride) &&
                            getTilePointerStrides(rhsPhys, rhsRowStride, rhsColStride);
    if (!gotStrides) {
        return false;
    }
    ArrayRef<int64_t> lhsShape = lhs.logicalType.getShape();
    ArrayRef<int64_t> rhsShape = rhs.logicalType.getShape();
    const bool rank2 = lhsShape.size() == mlir::pto::kValue2 && rhsShape.size() == mlir::pto::kValue2;
    if (!rank2) {
        return false;
    }
    const bool plainLayout = lhsPhys.getSLayoutValueI32() == kSlayoutNoneBox;
    const bool rowMatches =
        strideMatchesForWindow(lhsRowStride, rhsRowStride, lhsShape[kDimRow], rhsShape[kDimRow], plainLayout);
    const bool colMatches =
        strideMatchesForWindow(lhsColStride, rhsColStride, lhsShape[kDimCol], rhsShape[kDimCol], plainLayout);
    return rowMatches && colMatches;
}
} // namespace

DestinationAccess mlir::pto::classifyDestinationAccess(Operation* op, Value value)
{
    auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memEffect) {
        return DestinationAccess::Unknown;
    }

    SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, mlir::pto::kValue8> effects;
    memEffect.getEffects(effects);
    bool writesTarget = false;
    for (const auto& effect : effects) {
        Value target = effect.getValue();
        if (target && target != value) {
            continue;
        }
        if (!target) {
            return DestinationAccess::Unknown;
        }
        if (isa<MemoryEffects::Read>(effect.getEffect())) {
            return DestinationAccess::ReadOrReadWrite;
        }
        if (!isa<MemoryEffects::Write>(effect.getEffect())) {
            return DestinationAccess::Unknown;
        }
        writesTarget = true;
    }
    return writesTarget ? DestinationAccess::WriteOnly : DestinationAccess::Unknown;
}

bool mlir::pto::isRootProjectionOp(Operation* op)
{
    const bool hasTileViewSource = op->getNumResults() == 1 && static_cast<bool>(getTileViewSource(op->getResult(0)));
    if (hasTileViewSource) {
        return true;
    }
    return isa<pto::MultiTileGetOp, arith::SelectOp>(op);
}

bool mlir::pto::operandsCanSafelyCoPlace(
    Value lhs, Value lhsRoot, uint64_t lhsSlotBytes, Value rhs, Value rhsRoot, uint64_t rhsSlotBytes)
{
    auto lhsView = resolveStaticRootView(lhs, lhsRoot, lhsSlotBytes);
    auto rhsView = resolveStaticRootView(rhs, rhsRoot, rhsSlotBytes);
    const bool bothResolved = lhsView.has_value() && rhsView.has_value();
    if (!bothResolved) {
        return false;
    }
    return resolvedViewsMatchLayout(*lhsView, *rhsView);
}

InplacePolicy mlir::pto::getInplacePolicy(Operation* op)
{
    StringRef name = op->getName().getStringRef();
    InplacePolicy policy;
    policy.notInplaceSafe = isTableNotInplaceSafe(name);

    if (auto fillPad = dyn_cast<TFillPadOp>(op)) {
        auto expanded = hasTFillPadExpandedPhysicalShape(fillPad);
        const bool expandOrUnknown = failed(expanded) || *expanded;
        policy.notInplaceSafe = policy.notInplaceSafe || expandOrUnknown;
    }

    recordTypedOpOutputAliasForbids(op, name, policy);
    recordExpandOutputAliasForbids(name, policy);
    return policy;
}

static bool hasStaticFullTileShape(Type type, ArrayRef<int64_t>& shapeOut)
{
    auto tileType = dyn_cast<TileBufType>(type);
    const bool invalidTile = !static_cast<bool>(tileType) || tileType.hasDynamicValid();
    if (invalidTile) {
        return false;
    }
    ArrayRef<int64_t> shape = tileType.getShape();
    const bool hasStaticRank2 = shape.size() == mlir::pto::kValue2 && shape[kDimRow] > 0 && shape[kDimCol] > 0;
    if (!hasStaticRank2) {
        return false;
    }
    ArrayRef<int64_t> valid = tileType.getValidShape();
    const bool hasPartialValid = !valid.empty() && valid != shape;
    if (hasPartialValid) {
        return false;
    }
    shapeOut = shape;
    return true;
}

static bool hasMatchingStaticFullSourceShape(Value src, ArrayRef<int64_t> dstShape)
{
    ArrayRef<int64_t> srcShape;
    if (hasStaticFullTileShape(src.getType(), srcShape)) {
        return srcShape == dstShape;
    }
    if (auto pvType = dyn_cast<PartitionTensorViewType>(src.getType())) {
        ArrayRef<int64_t> pvShape = pvType.getShape();
        int64_t dstElems = dstShape[kDimRow] * dstShape[kDimCol];
        int64_t pvElems = 1;
        for (int64_t dim : pvShape) {
            if (dim <= 0) {
                return false;
            }
            pvElems *= dim;
        }
        return pvElems == dstElems;
    }
    return false;
}

static bool isFullOverwriteElementwiseOp(StringRef name)
{
    static constexpr StringRef kElementwiseOps[] = {
        "pto.tabs",  "pto.tadd",   "pto.taddrelu", "pto.taddc", "pto.tadds",  "pto.taddsc", "pto.tand",  "pto.tands",
        "pto.tcvt",  "pto.tdiv",   "pto.tdivs",    "pto.texp",  "pto.tfmod",  "pto.tfmods", "pto.tlog",  "pto.tlrelu",
        "pto.tmax",  "pto.tmaxs",  "pto.tmin",     "pto.tmins", "pto.tmul",   "pto.tmuls",  "pto.tneg",  "pto.tnot",
        "pto.tor",   "pto.tors",   "pto.tpow",     "pto.tpows", "pto.tprelu", "pto.trecip", "pto.trelu", "pto.trem",
        "pto.trems", "pto.trsqrt", "pto.tsel",     "pto.tsels", "pto.tshl",   "pto.tshls",  "pto.tshr",  "pto.tshrs",
        "pto.tsqrt", "pto.tsub",   "pto.tsubc",    "pto.tsubs", "pto.tsubsc", "pto.txor",   "pto.txors",
    };
    return isOneOf(name, kElementwiseOps);
}

static bool isFullOverwriteBroadcastOp(StringRef name)
{
    return isOneOf(name, {"pto.texpands", "pto.tci", "pto.trandom"});
}

static bool isFullOverwriteExpandOp(Operation* op, StringRef name, ArrayRef<int64_t> dstShape)
{
    static constexpr StringRef kRowExpandOps[] = {
        "pto.trowexpand",    "pto.trowexpandadd", "pto.trowexpanddiv", "pto.trowexpandexpdif",
        "pto.trowexpandmax", "pto.trowexpandmin", "pto.trowexpandmul", "pto.trowexpandsub",
    };
    if (isOneOf(name, kRowExpandOps)) {
        ArrayRef<int64_t> srcShape;
        const bool validSrc =
            op->getNumOperands() >= 1 && hasStaticFullTileShape(op->getOperand(0).getType(), srcShape);
        return validSrc && srcShape[kDimRow] == dstShape[kDimRow];
    }
    static constexpr StringRef kColExpandOps[] = {
        "pto.tcolexpand",    "pto.tcolexpandadd", "pto.tcolexpanddiv", "pto.tcolexpandexpdif",
        "pto.tcolexpandmax", "pto.tcolexpandmin", "pto.tcolexpandmul", "pto.tcolexpandsub",
    };
    if (isOneOf(name, kColExpandOps)) {
        ArrayRef<int64_t> srcShape;
        const bool validSrc =
            op->getNumOperands() >= 1 && hasStaticFullTileShape(op->getOperand(0).getType(), srcShape);
        return validSrc && srcShape[kDimCol] == dstShape[kDimCol];
    }
    return false;
}

static bool isSpecialFullOverwriteOp(Operation* op, ArrayRef<int64_t> dstShape)
{
    if (auto loadOp = dyn_cast<pto::TLoadOp>(op)) {
        const bool noCond = !static_cast<bool>(loadOp.getInitCondition()) && !loadOp.getInitOutBuffer();
        const bool noPad = !loadOp.getPadModeAttr() && !static_cast<bool>(loadOp.getLeftPaddingNum()) &&
            !static_cast<bool>(loadOp.getRightPaddingNum());
        return noCond && noPad && hasMatchingStaticFullSourceShape(loadOp.getSrc(), dstShape);
    }
    if (auto movOp = dyn_cast<pto::TMovOp>(op)) {
        return hasMatchingStaticFullSourceShape(movOp.getSrc(), dstShape);
    }
    StringRef name = op->getName().getStringRef();
    const bool isColReduce = isOneOf(name, {"pto.tcolmax", "pto.tcolmin", "pto.tcolsum", "pto.tcolprod"});
    if (isColReduce) {
        // Column reductions only write row 0 (`dst[0, j]`), so they cover the
        // entire destination only when `dst` has a single physical row and the
        // source column extent matches `dstShape[1]`.
        ArrayRef<int64_t> srcShape;
        const bool validSrc =
            op->getNumOperands() >= 1 && hasStaticFullTileShape(op->getOperand(0).getType(), srcShape);
        return dstShape[kDimRow] == 1 && validSrc && srcShape[kDimCol] == dstShape[kDimCol];
    }
    const bool isRowReduce = isOneOf(name, {"pto.trowmax", "pto.trowmin", "pto.trowsum", "pto.trowprod"});
    if (isRowReduce) {
        // Row reductions only write column 0 (`dst[i, 0]`), so they cover the
        // entire destination only when `dst` has a single physical column and
        // the source row extent matches `dstShape[0]`.
        ArrayRef<int64_t> srcShape;
        const bool validSrc =
            op->getNumOperands() >= 1 && hasStaticFullTileShape(op->getOperand(0).getType(), srcShape);
        return dstShape[kDimCol] == 1 && validSrc && srcShape[kDimRow] == dstShape[kDimRow];
    }
    // Reductions with multi-row/col dst, packed-mask compares (tcmp/tcmps),
    // partial writes (tsetval/tinsert/tscatter/tpart*), and unmodelled ops
    // default to false.
    return false;
}

static bool initCoversFullTileRoot(Value init, Value root, uint64_t rootRawSlotBytes, ArrayRef<int64_t>& dstShapeOut)
{
    ArrayRef<int64_t> rootShape;
    const bool hasFullShapes =
        hasStaticFullTileShape(root.getType(), rootShape) && hasStaticFullTileShape(init.getType(), dstShapeOut);
    if (!hasFullShapes) {
        return false;
    }
    auto initTileType = cast<TileBufType>(init.getType());
    auto initBytes = getPTOTileStorageBytes(initTileType);
    const bool coversFullBytes = succeeded(initBytes) && *initBytes == rootRawSlotBytes;
    if (!coversFullBytes) {
        return false;
    }
    Value current = init;
    while (current != root) {
        if (!current) {
            return false;
        }
        if (auto subview = current.getDefiningOp<pto::SubViewOp>()) {
            return false;
        }
        Value src = getTileViewSource(current);
        if (!src) {
            return false;
        }
        current = src;
    }
    return true;
}

bool mlir::pto::opMustFullyOverwriteRoot(Operation* op, Value init, Value root, uint64_t rootRawSlotBytes)
{
    const bool validArgs = op != nullptr && static_cast<bool>(init) && static_cast<bool>(root);
    if (!validArgs) {
        return false;
    }
    ArrayRef<int64_t> dstShape;
    if (!initCoversFullTileRoot(init, root, rootRawSlotBytes, dstShape)) {
        return false;
    }
    StringRef name = op->getName().getStringRef();
    if (isFullOverwriteElementwiseOp(name)) {
        return op->getNumOperands() >= 1 && hasMatchingStaticFullSourceShape(op->getOperand(0), dstShape);
    }
    if (isFullOverwriteBroadcastOp(name)) {
        return true;
    }
    if (isFullOverwriteExpandOp(op, name, dstShape)) {
        return true;
    }
    return isSpecialFullOverwriteOp(op, dstShape);
}

static bool isIgnoredA5TmpOperandUse(OpOperand& use)
{
    Operation* owner = use.getOwner();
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

    static constexpr StringRef kReductionTmpOps[] = {
        "pto.trowargmax", "pto.trowargmin", "pto.trowmax",    "pto.trowmin",
        "pto.trowsum",    "pto.trowprod",   "pto.tcolargmax", "pto.tcolargmin",
    };
    const bool isReductionTmp = isOneOf(name, kReductionTmpOps);
    if (isReductionTmp) {
        return operandNo == 1;
    }

    if (name == "pto.txors") {
        return operandNo == mlir::pto::kValue2;
    }

    static constexpr StringRef kOperand2TmpOps[] = {
        "pto.tprelu",       "pto.txor",            "pto.tsels",         "pto.trowexpand",   "pto.tcolexpand",
        "pto.trowexpandadd", "pto.trowexpanddiv",   "pto.trowexpandexpdif", "pto.trowexpandmax", "pto.trowexpandmin",
        "pto.trowexpandmul", "pto.trowexpandsub",   "pto.tcolexpandadd", "pto.tcolexpanddiv", "pto.tcolexpandexpdif",
        "pto.tcolexpandmax", "pto.tcolexpandmin",   "pto.tcolexpandmul", "pto.tcolexpandsub",
    };
    const bool isOperand2Tmp = isOneOf(name, kOperand2TmpOps);
    if (isOperand2Tmp) {
        return operandNo == mlir::pto::kValue2;
    }

    if (name == "pto.tsel") {
        return operandNo == mlir::pto::kValue3;
    }

    return false;
}

bool mlir::pto::isA5IgnoredTmpAlloc(AllocTileOp allocTile)
{
    const bool isA5Target = getTargetArch(allocTile.getOperation()) == PTOArch::A5;
    if (!isA5Target) {
        return false;
    }

    Value value = allocTile.getResult();
    if (value.use_empty()) {
        return false;
    }

    for (OpOperand& use : value.getUses()) {
        if (!isIgnoredA5TmpOperandUse(use)) {
            return false;
        }
    }
    return true;
}
