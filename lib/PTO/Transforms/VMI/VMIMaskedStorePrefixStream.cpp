//===- VMIMaskedStorePrefixStream.cpp - unaligned prefix masked store ------===//
//
//===----------------------------------------------------------------------===//

#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/IR/PTO.h"
#include "PTO/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_VMIMASKEDSTOREPREFIXSTREAM
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr int64_t kStoreAlignmentBytes = 32;

// A `create_mask` predicate activates lanes [0, k). A masked store with such a
// mask therefore writes a contiguous low-bit prefix.
static bool hasConstantPrefixMask(Value mask, VMIVRegType valueType)
{
    auto createMask = mask.getDefiningOp<VMICreateMaskOp>();
    if (!createMask) {
        return false;
    }
    auto active = createMask.getActiveLanes().getDefiningOp<arith::ConstantOp>();
    if (!active) {
        return false;
    }
    auto activeAttr = dyn_cast<IntegerAttr>(active.getValue());
    if (!activeAttr) {
        return false;
    }
    int64_t activeLanes = activeAttr.getInt();
    if (activeLanes <= 0) {
        return false;
    }
    return activeLanes <= static_cast<int64_t>(valueType.getElementCount());
}

// `compress_store` writes the active lanes contiguously through the alignment
// state, so an unaligned destination has an exact form and no scalar popcount is
// needed. The aligned case keeps the cheaper aligned store.
static void lowerUnalignedPrefixMaskedStores(ModuleOp module)
{
    SmallVector<VMIMaskedStoreOp> stores;
    module.walk([&](VMIMaskedStoreOp op) { stores.push_back(op); });
    for (VMIMaskedStoreOp op : stores) {
        auto valueType = dyn_cast<VMIVRegType>(op.getValue().getType());
        if (!valueType || !hasConstantPrefixMask(op.getMask(), valueType)) {
            continue;
        }
        bool aligned = isKnownAddressAligned(
            op.getDestination(), op.getOffset(), valueType.getElementType(),
            kStoreAlignmentBytes);
        if (aligned) {
            continue;
        }
        OpBuilder builder(op);
        builder.create<VMICompressStoreOp>(
            op.getLoc(), op.getValue(), op.getDestination(), op.getOffset(), op.getMask());
        op.erase();
    }
}

struct VMIMaskedStorePrefixStreamPass
    : pto::impl::VMIMaskedStorePrefixStreamBase<VMIMaskedStorePrefixStreamPass> {
    void runOnOperation() override
    {
        lowerUnalignedPrefixMaskedStores(getOperation());
    }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createVMIMaskedStorePrefixStreamPass()
{
    return std::make_unique<VMIMaskedStorePrefixStreamPass>();
}
