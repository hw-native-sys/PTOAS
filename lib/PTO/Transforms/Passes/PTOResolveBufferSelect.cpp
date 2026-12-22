// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTOResolveBufferSelect.cpp -----------------------------------------===//
//
// Lowering for tile-native buffer views and multi-buffer slot selection.
//
// Consumes tile-native `pto.subview` and `pto.multi_tile_get` operations after
// memory planning. Subviews rooted at `pto.alloc_tile` reuse the planned
// address, while subviews rooted at `pto.declare_tile` materialize the runtime
// address assigned by a preceding pipe operation. Constant multi-buffer slots
// become addressed `pto.alloc_tile` handles directly; dynamic slots select an
// address through an N-way `arith.select` chain. The user SSA remains the slot
// selector; this pass does not synthesize `iv mod N`.
//
//===----------------------------------------------------------------------===//

#include "../Support/TileSubviewAddress.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOMultiBuffer.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/PTOTileStorage.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/Transforms/Passes.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_PTORESOLVEBUFFERSELECT
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

#define DEBUG_TYPE "pto-resolve-buffer-select"

using namespace mlir;

namespace {

constexpr int64_t kSFractal1024 = 1024;
constexpr int64_t kSFractal512 = 512;
constexpr int64_t kSFractal32 = 32;
constexpr int64_t kFractalInnerDimension = 16;
constexpr int64_t kSFractal32ShortDimension = 2;
constexpr int32_t kBLayoutColMajor = static_cast<int32_t>(pto::BLayout::ColMajor);
constexpr int32_t kBLayoutRowMajor =
    static_cast<int32_t>(pto::BLayout::RowMajor);
constexpr int32_t kSlayoutNoneBox = static_cast<int32_t>(pto::SLayout::NoneBox);
constexpr int32_t kSlayoutRowMajor = static_cast<int32_t>(pto::SLayout::RowMajor);
constexpr int32_t kSlayoutColMajor = static_cast<int32_t>(pto::SLayout::ColMajor);
// Tile shape / valid-shape dimension indices: dim0 = row, dim1 = col.
constexpr unsigned kDim0 = 0;
constexpr unsigned kDim1 = 1;
constexpr unsigned kI64BitWidth = 64;

static Value ensureI64(Value value, OpBuilder &rewriter, Location loc) {
  if (!value) {
    return {};
  }
  if (value.getType().isInteger(kI64BitWidth)) {
    return value;
  }
  if (value.getType().isIndex()) {
    return rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), value);
  }
  if (isa<IntegerType>(value.getType())) {
    return rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), value);
  }
  return {};
}

static bool getTileOuterStride(pto::TileBufType type, int64_t& outerStride)
{
    auto shape = type.getShape();
    const bool rank2 = shape.size() == pto::kValue2;
    if (!rank2) {
        return false;
    }
    const bool colMajor = type.getBLayoutValueI32() == kBLayoutColMajor;
    const bool rowPlusOne = type.getCompactModeI32() == static_cast<int32_t>(pto::CompactMode::RowPlusOne);
    const int64_t padding = rowPlusOne ? 1 : 0;
    return !llvm::AddOverflow(shape[colMajor ? kDim0 : kDim1], padding, outerStride);
}

// Fractal inner-matrix dimensions by fractal size and sub-layout. Returns
// false for combinations the pointer arithmetic below does not model, or a
// zero element size.
static bool getFractalInnerDims(
    pto::TileBufConfigAttr config, int32_t sl, unsigned elementBits, int64_t& innerRows, int64_t& innerCols)
{
    if (elementBits == 0) {
        return false;
    }
    int32_t fractal = config.getSFractalSize().getInt();
    if (fractal == kSFractal1024) {
        innerRows = kFractalInnerDimension;
        innerCols = kFractalInnerDimension;
    } else if (fractal == kSFractal32) {
        const bool colMajor = sl == kSlayoutColMajor;
        innerRows = colMajor ? kSFractal32ShortDimension : kFractalInnerDimension;
        innerCols = colMajor ? kFractalInnerDimension : kSFractal32ShortDimension;
    } else if (fractal == kSFractal512 && sl == kSlayoutRowMajor) {
        innerRows = kFractalInnerDimension;
        innerCols = (kSFractal32 * pto::kValue8) / elementBits;
    } else if (fractal == kSFractal512 && sl == kSlayoutColMajor) {
        innerRows = (kSFractal32 * pto::kValue8) / elementBits;
        innerCols = kFractalInnerDimension;
    } else {
        return false;
    }
    return innerRows > 0 && innerCols > 0;
}

// Strides for the boxed (fractal) layout family: the stride across fractal
// blocks spans the full matrix row/column; the in-block stride follows the
// fractal sub-layout.
static bool getBoxedPointerStrides(
    pto::TileBufType type, int64_t outerStride, int32_t bl, int32_t sl, int64_t& rowStride, int64_t& colStride)
{
    const unsigned elementBits = pto::getPTOTilePhysicalElemBitWidth(type);
    int64_t innerRows = 1;
    int64_t innerCols = 1;
    if (!getFractalInnerDims(type.getConfigAttr(), sl, elementBits, innerRows, innerCols)) {
        return false;
    }

    if (bl == kBLayoutColMajor) {
        const bool colMajorScaleFractal = sl == kSlayoutColMajor && type.getSFractalSizeI32() == kSFractal32;
        if (sl != kSlayoutRowMajor && !colMajorScaleFractal) {
            return false;
        }
        rowStride = innerCols;
        colStride = outerStride;
    } else {
        rowStride = outerStride;
        colStride = innerRows;
    }
    return true;
}

static bool getTilePointerStrides(pto::TileBufType type, int64_t& rowStride, int64_t& colStride)
{
    int64_t outerStride = 0;
    const bool dynamicShape = llvm::is_contained(type.getShape(), ShapedType::kDynamic);
    if (dynamicShape || !getTileOuterStride(type, outerStride)) {
        return false;
    }

    const int32_t bl = type.getBLayoutValueI32();
    const int32_t sl = type.getSLayoutValueI32();
    if (sl == kSlayoutNoneBox) {
        const bool colMajor = bl == kBLayoutColMajor;
        rowStride = colMajor ? 1 : outerStride;
        colStride = colMajor ? outerStride : 1;
        return true;
    }
    return getBoxedPointerStrides(type, outerStride, bl, sl, rowStride, colStride);
}

struct AddressedTile {
    Value address;
    pto::TileBufType physicalType;
};

static FailureOr<AddressedTile> computeTileAddress(Value value, IRRewriter& rewriter, Location loc)
{
    if (auto subview = value.getDefiningOp<pto::SubViewOp>()) {
        auto parent = computeTileAddress(subview.getSource(), rewriter, loc);
        if (failed(parent)) {
            return failure();
        }
        if (!parent->physicalType) {
            return AddressedTile{};
        }
        int64_t outerStride = 0;
        if (!getTileOuterStride(parent->physicalType, outerStride)) {
            return subview.emitOpError("physical tile stride exceeds the signed 64-bit range");
        }
        if (pto::hasPartialA5SubviewStride(subview, parent->physicalType)) {
            return subview.emitOpError("A5 fractal=32 subview offsets require complete source row or column groups");
        }
        auto physicalType = pto::getTileSubviewPhysicalType(subview, parent->physicalType);
        if (!parent->address) {
            // Even a symbolic parent can determine the strides of later views.
            return AddressedTile{{}, physicalType};
        }
        // Carry the physical strides through any source subview that remains
        // tile-native.
        Value address = pto::buildTileSubviewAddress(subview, parent->address, parent->physicalType, rewriter, loc);
        return AddressedTile{address, physicalType};
    }

    auto tileType = dyn_cast<pto::TileBufType>(value.getType());
    if (!tileType) {
        return AddressedTile{};
    }
    if (auto alloc = value.getDefiningOp<pto::AllocTileOp>()) {
        return AddressedTile{ensureI64(alloc.getAddr(), rewriter, loc), tileType};
    }
    // Read the selected descriptor's address to preserve branch correlation.
    const bool locallyBound = pto::isLocallyBoundTile(value);
    auto memorySpace = dyn_cast_or_null<pto::AddressSpaceAttr>(tileType.getMemorySpace());
    if (!locallyBound || !memorySpace) {
        return AddressedTile{{}, tileType};
    }
    auto ptrType = pto::PtrType::get(rewriter.getContext(), tileType.getElementType(), memorySpace);
    Value ptr = rewriter.create<pto::TileBufAddrOp>(loc, ptrType, value).getDst();
    Value address = rewriter.create<pto::CastPtrOp>(loc, rewriter.getI64Type(), ptr).getResult();
    return AddressedTile{address, tileType};
}

// A stride difference along a dimension the child window does not span is
// immaterial: with a unit extent no element address ever uses that stride, so
// a single-row (or single-column) window keeps contiguous addressing. This
// only holds for the plain none_box layout family, whose element addresses
// are base + row * rowStride + col * colStride; boxed layouts interleave
// fractal blocks, so their block strides stay load-bearing in both dims.
static bool windowStrideMatches(int64_t inheritedStride, int64_t childStride, int64_t childExtent,
                                bool plainLayout)
{
    return inheritedStride == childStride || (plainLayout && childExtent == 1);
}

static bool isNoneBoxLayout(pto::TileBufType type)
{
    return static_cast<int32_t>(type.getConfigAttr().getSLayout().getValue()) == kSlayoutNoneBox;
}

} // namespace

pto::TileBufType mlir::pto::getTileSubviewPhysicalType(SubViewOp subview,
                                                      TileBufType parentType) {
  pto::TileBufType resultType = subview.getResult().getType();
  ArrayRef<int64_t> physicalShape = parentType.getShape();

  int64_t inheritedRowStride = 0;
  int64_t inheritedColStride = 0;
  int64_t childRowStride = 0;
  int64_t childColStride = 0;
  auto compactChildType = pto::TileBufType::get(
      subview.getContext(), resultType.getShape(), resultType.getElementType(),
      resultType.getMemorySpace(), resultType.getValidShape(),
      resultType.getConfigAttr());
  bool plainLayout = isNoneBoxLayout(parentType);
  // If the child tile's compact layout keeps the inherited addressing, the
  // addressed handle can use the child physical shape. Otherwise keep the
  // parent shape and express the logical slice via valid.
  if (getTilePointerStrides(parentType, inheritedRowStride,
                            inheritedColStride) &&
      getTilePointerStrides(compactChildType, childRowStride, childColStride) &&
      windowStrideMatches(inheritedRowStride, childRowStride,
                          resultType.getShape()[kDim0], plainLayout) &&
      windowStrideMatches(inheritedColStride, childColStride,
                          resultType.getShape()[kDim1], plainLayout)) {
    physicalShape = resultType.getShape();
  }

  return pto::TileBufType::get(
      subview.getContext(), physicalShape, resultType.getElementType(),
      resultType.getMemorySpace(), resultType.getValidShape(),
      resultType.getConfigAttr());
}

namespace {

static Value getSubviewValidOperand(pto::SubViewOp op,
                                    pto::TileBufType physicalType,
                                    unsigned dim, IRRewriter &rewriter) {
  Value operand = dim == kDim0 ? op.getValidRow() : op.getValidCol();
  ArrayRef<int64_t> validShape = physicalType.getValidShape();
  if (validShape.size() <= dim || validShape[dim] >= 0) {
    return {};
  }
  if (operand) {
    return operand;
  }
  ArrayRef<int64_t> shape = physicalType.getShape();
  if (shape.size() > dim && shape[dim] != ShapedType::kDynamic) {
    return rewriter.create<arith::ConstantIndexOp>(op.getLoc(), shape[dim]);
  }
  return {};
}

static std::optional<pto::AddressSpace> getTileBufSpace(Type type) {
  auto tileType = dyn_cast<pto::TileBufType>(type);
  if (!tileType) {
    return std::nullopt;
  }
  auto spaceAttr =
      dyn_cast_or_null<pto::AddressSpaceAttr>(tileType.getMemorySpace());
  if (!spaceAttr) {
    return std::nullopt;
  }
  return spaceAttr.getAddressSpace();
}

// A parent-shaped subview keeps the parent's physical strides, so a
// mat-source tmov from it can no longer pair with a compact left/right
// destination: the tmov verifier compares physical shapes and fails. Such a
// move is a window transfer, which TEXTRACT_M2LR expresses directly from the
// parent tile. Mirror the textract verifier's layout and element tables so
// only rewrites that verify are made; anything else keeps the tmov and its
// existing diagnostic.
static bool isTMovExtractCompatible(pto::TMovOp mov, bool isA5) {
  auto srcTb = dyn_cast<pto::TileBufType>(mov.getSrc().getType());
  auto dstTb = dyn_cast<pto::TileBufType>(mov.getDst().getType());
  if (!srcTb || !dstTb) {
    return false;
  }
  Type elem = srcTb.getElementType();
  const bool elemPairOk =
      elem == dstTb.getElementType() &&
      (elem.isF16() || elem.isBF16() || elem.isF32() ||
       elem.isInteger(static_cast<unsigned>(mlir::pto::kValue8)));
  if (!elemPairOk) {
    return false;
  }
  auto dstSpace = getTileBufSpace(mov.getDst().getType());
  if (!dstSpace || (*dstSpace != pto::AddressSpace::LEFT &&
                   *dstSpace != pto::AddressSpace::RIGHT)) {
    return false;
  }
  int32_t srcBl = srcTb.getBLayoutValueI32();
  int32_t srcSl = srcTb.getSLayoutValueI32();
  int32_t dstBl = dstTb.getBLayoutValueI32();
  int32_t dstSl = dstTb.getSLayoutValueI32();
  const bool dstIsRight = *dstSpace == pto::AddressSpace::RIGHT;
  const bool dstLayoutOk =
      dstIsRight
          ? (dstBl == kBLayoutRowMajor && dstSl == kSlayoutColMajor)
          : (isA5 ? (dstBl == kBLayoutColMajor && dstSl == kSlayoutRowMajor)
                  : (dstBl == kBLayoutRowMajor && dstSl == kSlayoutRowMajor));
  if (!dstLayoutOk) {
    return false;
  }
  if (isA5) {
    return (srcBl == kBLayoutRowMajor && srcSl == kSlayoutColMajor) ||
           (srcBl != kBLayoutRowMajor && srcSl == kSlayoutRowMajor) ||
           (!dstIsRight && srcBl == kBLayoutRowMajor);
  }
  return srcBl == kBLayoutRowMajor || srcSl == kSlayoutRowMajor;
}

// pto-isa TExtractToA/TExtractToB assert window-origin alignment only in
// debug builds; release kernels silently truncate sub-aligned offsets, and
// PTOAS's own alignment verification covers conv-tile sources only. Accept
// statically known, branch-aligned offsets so a misaligned or dynamic window
// keeps the original tmov and its compile-time diagnostic instead of turning
// into a silent wrong-window device read. Runtime branches
// (textract_common.hpp): the transpose variants run when the src/dst
// slayouts differ; c0 is 32 / element bytes and the fractal span is 16
// (32 for one-byte elements).
//   dst right, non-transpose: row % c0 == 0, col % 16 == 0;
//   dst right, transpose:     row % fractal == 0, col % fractal == 0;
//   dst left,  non-transpose: row % 16 == 0, col % c0 == 0;
//   dst left,  transpose:     row % fractal == 0, col % fractal == 0.
static bool isSubviewWindowExtractAligned(pto::SubViewOp op, pto::TMovOp mov) {
  APInt row;
  APInt col;
  const bool rowIsConstant =
      matchPattern(op.getOffsets()[kDim0], m_ConstantInt(&row));
  const bool colIsConstant =
      matchPattern(op.getOffsets()[kDim1], m_ConstantInt(&col));
  if (!rowIsConstant || !colIsConstant) {
    return false;
  }
  auto srcTb = dyn_cast<pto::TileBufType>(op.getSource().getType());
  auto dstTb = dyn_cast<pto::TileBufType>(mov.getDst().getType());
  if (!srcTb || !dstTb) {
    return false;
  }
  // The Compact dst variants take their own valid-shape-aware paths and a
  // single-row row-major source uses the vector extract path; neither is
  // modeled by the alignment rules above.
  const bool compactDst =
      dstTb.getCompactModeI32() != static_cast<int32_t>(pto::CompactMode::Null);
  if (compactDst) {
    return false;
  }
  auto dstSpace = getTileBufSpace(mov.getDst().getType());
  if (!dstSpace) {
    return false;
  }
  const bool dstIsLeftOrRight =
      *dstSpace == pto::AddressSpace::LEFT ||
      *dstSpace == pto::AddressSpace::RIGHT;
  ArrayRef<int64_t> srcShape = srcTb.getShape();
  const bool rank2Source = srcShape.size() > kDim0;
  if (!rank2Source || !dstIsLeftOrRight || srcShape[kDim0] == 1) {
    return false;
  }
  const int64_t elemBytes = static_cast<int64_t>(
      pto::getPTOStorageElemByteSize(srcTb.getElementType()));
  if (elemBytes == 0) {
    return false;
  }
  const int64_t c0Size = kSFractal32 / elemBytes;
  const int64_t fractalSize =
      elemBytes == 1 ? kSFractal32 : kFractalInnerDimension;
  const bool transpose =
      srcTb.getSLayoutValueI32() != dstTb.getSLayoutValueI32();
  const bool dstIsRight = *dstSpace == pto::AddressSpace::RIGHT;
  const int64_t rowModulus =
      transpose ? fractalSize : (dstIsRight ? c0Size : kFractalInnerDimension);
  const int64_t colModulus =
      transpose ? fractalSize : (dstIsRight ? kFractalInnerDimension : c0Size);
  return row.getSExtValue() % rowModulus == 0 &&
         col.getSExtValue() % colModulus == 0;
}

// Rewrite mat-source tmov users of a parent-shaped subview into textract
// windows from the subview's source at the subview offsets.
static void rewriteParentShapedTMovUsers(pto::SubViewOp op, MLIRContext *ctx) {
  const bool rank2Offsets = op.getOffsets().size() == mlir::pto::kValue2;
  auto srcSpace = getTileBufSpace(op.getResult().getType());
  if (!rank2Offsets || !srcSpace || *srcSpace != pto::AddressSpace::MAT) {
    return;
  }
  const bool isA5 = pto::isTargetArchA5(op.getOperation());
  IRRewriter rewriter(ctx);
  for (OpOperand &use : llvm::make_early_inc_range(op.getResult().getUses())) {
    auto mov = dyn_cast<pto::TMovOp>(use.getOwner());
    if (!mov) {
      continue;
    }
    const bool isMoveSource = mov.getSrc() == op.getResult();
    if (!isMoveSource) {
      continue;
    }
    const bool plainMove =
        !mov.getFp() && !mov.getPreQuantScalar() &&
        !mov.getAccToVecModeAttr() && !mov.getGrpAxisAttr() &&
        mov.getReluPreMode() == pto::ReluPreMode::NoRelu;
    if (!plainMove) {
      continue;
    }
    if (!isTMovExtractCompatible(mov, isA5)) {
      continue;
    }
    if (!isSubviewWindowExtractAligned(op, mov)) {
      continue;
    }
    rewriter.setInsertionPoint(mov);
    rewriter.create<pto::TExtractOp>(
        mov.getLoc(), op.getSource(), op.getOffsets()[kDim0],
        op.getOffsets()[kDim1], mov.getDst(), Value(), Value(),
        pto::AccToVecModeAttr(), pto::ReluPreMode::NoRelu);
    rewriter.eraseOp(mov);
  }
}

static LogicalResult resolveTileNativeSubview(pto::SubViewOp op, IRRewriter& rewriter)
{
    rewriter.setInsertionPoint(op);
    auto tile = computeTileAddress(op.getResult(), rewriter, op.getLoc());
    if (failed(tile)) {
        return failure();
    }
    auto [addr, physicalType] = *tile;
    // Keep symbolic subviews tile-native when the parent has no local address.
    if (!addr) {
        return success();
    }
    const bool retainsParentShape = physicalType.getShape() != op.getResult().getType().getShape();
    if (retainsParentShape) {
        // A mat-source move compares the physical parent shape with its compact
        // destination. Express it as an extract before replacing the subview.
        rewriteParentShapedTMovUsers(op, rewriter.getContext());
    }
    auto alloc = rewriter.create<pto::AllocTileOp>(
        op.getLoc(), physicalType, addr,
        getSubviewValidOperand(op, physicalType, kDim0, rewriter),
        getSubviewValidOperand(op, physicalType, kDim1, rewriter),
        pto::ConvTileConfigAttr());
    alloc->setAttr("pto.view_semantics", rewriter.getStringAttr("subview"));
    const bool stridedPlainWindow = isNoneBoxLayout(physicalType) && pto::hasStridedTileSubview(op.getResult());
    const bool hasStridedWindow = retainsParentShape || stridedPlainWindow;
    if (hasStridedWindow) {
        alloc->setAttr(pto::kStridedTileSubviewAttrName, rewriter.getUnitAttr());
    }
    rewriter.replaceOp(op, alloc.getResult());
    return success();
}

static LogicalResult propagateSelectedTileType(OpResult result, Value lhs,
                                              Value rhs) {
  if (!isa<pto::TileBufType>(result.getType())) {
    return success();
  }
  if (lhs.getType() != rhs.getType()) {
    return result.getOwner()->emitOpError()
           << "cannot select tile descriptors with different physical types: "
           << lhs.getType() << " and " << rhs.getType();
  }
  result.setType(lhs.getType());
  return success();
}

static LogicalResult propagateIfTileTypes(scf::IfOp selection) {
  for (OpResult result : selection.getResults()) {
    unsigned index = result.getResultNumber();
    if (failed(propagateSelectedTileType(
            result, selection.thenYield().getOperand(index),
            selection.elseYield().getOperand(index)))) {
      return failure();
    }
  }
  return success();
}

static void collectSubviewRewrites(Operation* op, SmallVectorImpl<Operation*>& rewrites)
{
    // Process SSA definitions before uses across CFG blocks, and process yields
    // before propagating their types to the enclosing scf.if results.
    for (Region& region : op->getRegions()) {
        for (Block* block : getBlocksSortedByDominance(region)) {
            for (Operation& nested : *block) {
                collectSubviewRewrites(&nested, rewrites);
            }
        }
    }
    if (isa<pto::SubViewOp, pto::CopyTileDescriptorOp, scf::IfOp, arith::SelectOp>(op)) {
        rewrites.push_back(op);
    }
}

static LogicalResult resolveTileNativeSubviews(ModuleOp module, MLIRContext* ctx)
{
    IRRewriter rewriter(ctx);
    SmallVector<Operation*> rewrites;
    collectSubviewRewrites(module, rewrites);
    // A subview rewrite can erase TMOV users in other blocks. Only the ops
    // needing type or address updates were collected above.
    for (Operation* op : rewrites) {
        if (auto subview = dyn_cast<pto::SubViewOp>(op)) {
            if (failed(resolveTileNativeSubview(subview, rewriter))) {
                return failure();
            }
        } else if (auto copy = dyn_cast<pto::CopyTileDescriptorOp>(op)) {
            copy.getResult().setType(copy.getSource().getType());
        } else if (auto selection = dyn_cast<scf::IfOp>(op)) {
            if (failed(propagateIfTileTypes(selection))) {
                return failure();
            }
        } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
            const auto propagated = propagateSelectedTileType(
                select->getResult(0), select.getTrueValue(), select.getFalseValue());
            if (failed(propagated)) {
                return failure();
            }
        }
    }
    return success();
}

static LogicalResult getMultiTileAddresses(
    pto::AllocMultiTileOp alloc, IRRewriter& rewriter, SmallVectorImpl<Value>& addrs)
{
    const auto type = alloc.getResult().getType();
    if (auto planned = alloc->getAttrOfType<DenseI64ArrayAttr>(pto::kPtoMultiBufferAddrsAttrName)) {
        const bool hasAllSlots = planned.size() == type.getCount();
        if (!hasAllSlots) {
            return alloc.emitError("planned address count does not match slot count");
        }
        for (int64_t address : planned.asArrayRef()) {
            addrs.push_back(rewriter.create<arith::ConstantIntOp>(alloc.getLoc(), address, kI64BitWidth));
        }
        return success();
    }

    Value base = alloc.getAddr();
    if (!base) {
        return alloc.emitError("has neither a level3 base address nor planner-assigned slot addresses");
    }
    auto offsets = getExplicitMultiTileSlotOffsets(type, getTargetArch(alloc));
    if (failed(offsets)) {
        return alloc.emitError("requires a static slot shape and representable slot offsets");
    }

    addrs.push_back(base);
    for (int64_t offset : llvm::drop_begin(*offsets)) {
        Value offsetValue = rewriter.create<arith::ConstantIntOp>(alloc.getLoc(), offset, kI64BitWidth);
        addrs.push_back(rewriter.create<arith::AddIOp>(alloc.getLoc(), base, offsetValue));
    }
    return success();
}

static LogicalResult resolveTileNativeMultiGets(ModuleOp module,
                                                MLIRContext *ctx) {
  SmallVector<pto::MultiTileGetOp, mlir::pto::kValue8> getOps;
  module.walk([&getOps](pto::MultiTileGetOp op) { getOps.push_back(op); });

  for (pto::MultiTileGetOp op : getOps) {
    auto alloc = op.getSource().getDefiningOp<pto::AllocMultiTileOp>();
    if (!alloc) {
      return op.emitError(
          "currently requires a direct pto.alloc_multi_tile source");
    }

    IRRewriter rewriter(ctx);
    rewriter.setInsertionPoint(op);
    SmallVector<Value, mlir::pto::kValue8> addrs;
    if (failed(getMultiTileAddresses(alloc, rewriter, addrs))) {
      return failure();
    }

    Value selectedAddr;
    IntegerAttr constSlotAttr;
    if (matchPattern(op.getSlot(), m_Constant(&constSlotAttr))) {
      int64_t slot = constSlotAttr.getValue().getSExtValue();
      if (slot < 0 || slot >= static_cast<int64_t>(addrs.size())) {
        return op.emitError("constant slot is outside planned address range");
      }
      selectedAddr = addrs[static_cast<size_t>(slot)];
    } else {
      selectedAddr = addrs.front();
      for (uint32_t slot = 1; slot < addrs.size(); ++slot) {
        Value slotValue = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), slot);
        Value matches = rewriter.create<arith::CmpIOp>(
            op.getLoc(), arith::CmpIPredicate::eq, op.getSlot(), slotValue);
        selectedAddr = rewriter.create<arith::SelectOp>(
            op.getLoc(), matches, addrs[slot], selectedAddr);
      }
    }

    auto slotHandle = rewriter.create<pto::AllocTileOp>(
        op.getLoc(), op.getResult().getType(), selectedAddr,
        alloc.getValidRow() ? alloc.getValidRow() : Value(),
        alloc.getValidCol() ? alloc.getValidCol() : Value(),
        pto::ConvTileConfigAttr());
    // Keep provenance for CV materialization without changing ordinary
    // alloc_multi_tile users or inferring an identity from addresses.
    if (auto id = alloc->getAttr("pto.costmodel.buffer_id")) {
        slotHandle->setAttr("pto.costmodel.buffer_id", id);
        if (constSlotAttr) {
            auto slot = rewriter.getI64IntegerAttr(constSlotAttr.getInt());
            slotHandle->setAttr("pto.cv.slot", slot);
            slotHandle->setAttr("pto.costmodel.slot", slot);
        }
    }
    for (StringRef key : {"pto.cv.iteration", "pto.cv.version"})
        if (auto attr = op->getAttr(key))
            slotHandle->setAttr(key, attr);
    rewriter.replaceOp(op, slotHandle.getResult());
  }

  SmallVector<pto::AllocMultiTileOp, mlir::pto::kValue8> allocs;
  module.walk([&allocs](pto::AllocMultiTileOp op) { allocs.push_back(op); });
  for (pto::AllocMultiTileOp alloc : allocs) {
    if (!alloc.getResult().use_empty()) {
      return alloc.emitError(
          "has unsupported uses after resolving pto.multi_tile_get");
    }
    alloc.erase();
  }
  return success();
}

struct PTOResolveBufferSelectPass
    : public mlir::pto::impl::PTOResolveBufferSelectBase<
          PTOResolveBufferSelectPass> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PTOResolveBufferSelectPass)

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = &getContext();

    if (failed(resolveTileNativeMultiGets(mod, ctx))) {
      signalPassFailure();
      return;
    }
    if (failed(resolveTileNativeSubviews(mod, ctx))) {
      signalPassFailure();
      return;
    }
  }
};
} // namespace

std::optional<uint64_t> mlir::pto::getStaticTileSubviewByteOffset(SubViewOp subview, TileBufType parentType)
{
    int64_t rowStride = 0;
    int64_t colStride = 0;
    const bool hasLayout = parentType && getTilePointerStrides(parentType, rowStride, colStride);
    const bool hasOffsets = subview.getOffsets().size() == kValue2;
    if (!hasLayout || !hasOffsets || hasPartialA5SubviewStride(subview, parentType)) {
        return std::nullopt;
    }
    auto row = getConstantIntValue(subview.getOffsets()[0]);
    auto col = getConstantIntValue(subview.getOffsets()[1]);
    const unsigned elementBits = getPTOTilePhysicalElemBitWidth(parentType);
    if (!row || !col || *row < 0 || *col < 0 || elementBits == 0) {
        return std::nullopt;
    }
    int64_t rowElements = 0;
    int64_t colElements = 0;
    int64_t elements = 0;
    int64_t bytes = 0;
    const bool elementOverflow = llvm::MulOverflow(*row, rowStride, rowElements) ||
        llvm::MulOverflow(*col, colStride, colElements) ||
        llvm::AddOverflow(rowElements, colElements, elements);
    if (elementOverflow) {
        return std::nullopt;
    }
    if (elementBits == kValue4) {
        return elements % kValue2 == 0 ? std::optional<uint64_t>(elements / kValue2) : std::nullopt;
    }
    const auto elementBytes = static_cast<int64_t>(elementBits / kValue8);
    const bool byteOverflow = llvm::MulOverflow(elements, elementBytes, bytes);
    return byteOverflow ? std::nullopt : std::optional<uint64_t>(bytes);
}

Value mlir::pto::buildTileSubviewAddress(
    SubViewOp subview, Value base, TileBufType parentType, OpBuilder& builder, Location loc)
{
    int64_t rowStride = 0;
    int64_t colStride = 0;
    const bool hasLayout = base && parentType && getTilePointerStrides(parentType, rowStride, colStride) &&
        subview.getOffsets().size() == mlir::pto::kValue2;
    if (!hasLayout || hasPartialA5SubviewStride(subview, parentType)) {
        return {};
    }
    const unsigned elementBits = pto::getPTOTilePhysicalElemBitWidth(parentType);
    const bool packedFp4 = elementBits == pto::kValue4;
    const bool oddStride = rowStride % pto::kValue2 != 0 || colStride % pto::kValue2 != 0;
    const bool unprovenAlignment = packedFp4 && oddStride && !getStaticTileSubviewByteOffset(subview, parentType);
    if (elementBits == 0 || unprovenAlignment) {
        return {};
    }
    Value row = ensureI64(subview.getOffsets()[0], builder, loc);
    Value col = ensureI64(subview.getOffsets()[1], builder, loc);
    if (!row || !col) {
        return {};
    }
    Value rowScale = builder.create<arith::ConstantIntOp>(loc, rowStride, kI64BitWidth);
    Value colScale = builder.create<arith::ConstantIntOp>(loc, colStride, kI64BitWidth);
    row = builder.create<arith::MulIOp>(loc, row, rowScale);
    col = builder.create<arith::MulIOp>(loc, col, colScale);
    Value elements = builder.create<arith::AddIOp>(loc, row, col);
    Value byteScale =
        builder.create<arith::ConstantIntOp>(loc, packedFp4 ? 1 : elementBits / pto::kValue8, kI64BitWidth);
    Value bytes = packedFp4 ? builder.create<arith::ShRUIOp>(loc, elements, byteScale).getResult() :
                              builder.create<arith::MulIOp>(loc, elements, byteScale).getResult();
    return builder.create<arith::AddIOp>(loc, base, bytes);
}

std::unique_ptr<Pass> mlir::pto::createPTOResolveBufferSelectPass() {
  return std::make_unique<PTOResolveBufferSelectPass>();
}
