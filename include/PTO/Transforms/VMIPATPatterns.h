// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_VMIPATPATTERNS_H
#define PTO_TRANSFORMS_VMIPATPATTERNS_H

// Public consumer contract; matching and decoding implementations live in
// lib/PTO/Transforms/VMI/VMIPATPatterns.cpp.

#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/IR/PTO.h"
#include "PTO/Transforms/VMILoadSafety.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <cstdint>
#include <string>

namespace mlir::pto {

inline constexpr llvm::StringLiteral kVMIPATSelectionAttr = "pto.vmipat.selected";

/// One concrete candidate expanded from a Python @pattern: matching conditions,
/// costs and a generated lowering builder, consumed by layout selection and lowering.
///
/// Keep this complete declaration and its field documentation handwritten here
/// so C++ developers can read and navigate the consumer contract directly in
/// the source tree, without first generating an .inc file. This is an
/// intentional readability boundary, not duplicate pattern authoring to
/// eliminate.
///
/// Python CatalogRecord carries generation inputs. Native writers assign this
/// consumer structure by field name; executable predicates and builders are
/// generated separately. Pattern authoring remains exclusively in Python.
// Generated predicate-set number; no encoded condition text is retained.
struct NativeConditionSet {
    uint32_t index = 0;
    bool empty() const { return index == 0; }
};
llvm::StringRef getVMIPATRejectedOperandCondition(
    Operation* op, NativeConditionSet conditions, llvm::function_ref<bool(Value)> knownAllActive = nullptr);
bool hasNativeReadEnvelope(NativeConditionSet conditions);
bool hasNativeMaskedRead(NativeConditionSet conditions);

struct VMIPATPattern {
    llvm::StringRef opName;
    // Compilation-local row identity. Not stable across catalogs or IR reloads.
    uint32_t id = UINT32_MAX;
    // Generated descriptor IDs in ODS port order; no type spelling is retained.
    llvm::ArrayRef<uint32_t> sourceTypes;
    llvm::ArrayRef<uint32_t> resultTypes;
    unsigned resultCount;
    NativeConditionSet rounding;
    NativeConditionSet saturate;
    NativeConditionSet pmode;
    int64_t instructionTotal;
    int64_t semantic;
    int64_t predicateSetup;
    int64_t interleave;
    int64_t deinterleave;
    int64_t unpack;
    int64_t pack;
    int64_t merge;
    NativeConditionSet predicate = {};
    NativeConditionSet operandConditions = {};
    int64_t memoryReads = 0;
    int64_t memoryWrites = 0;
    int64_t numGroups = -1;
    int64_t memorySetups = 0;
    NativeConditionSet order = {};
    int64_t group = -1;
    // Generated exact ODS attribute predicates.
    NativeConditionSet attributeConstraints = {};
    // Generated semantic root-attribute predicates.  `dense_splat` requires a true DenseElementsAttr::isSplat(); an
    // absent, non-dense, or per-element dense payload is rejected.
    // `dense_non_splat` selects the complementary dense payloads;
    // `dense_bool_splat:true/false` additionally requires an i1 value.
    NativeConditionSet attributeConditions = {};
    // Generated compilation-wide module-state predicates.
    // The state belongs to the outermost enclosing module, not to the nearest
    // kernel module.  Unknown state names fail closed; a candidate is selectable
    // only while the owning module records that value.
    NativeConditionSet stateConditions = {};
    // Generated solver-domain membership, independent of direct lowering legality.
    // Zero keeps an explicitly assigned graph executable without offering it to
    // layout assignment. Python pattern families own this policy, not op dispatch.
    int64_t assignmentEligible = 1;
};

/// Whether \p op itself declares a generated memory read or write effect.  This
/// is the operation-side half of the memory-boundary classification below; a
/// pure or structural op can never opt into the relaxation just because a
/// malformed catalog row claims a memory access.  Every current VMI memory root
/// implements MemoryEffectsOpInterface; a future root that does not simply
/// stays on the exact-layout path (an under-approximation, never a bypass).
bool hasVMIPATReadOrWriteMemoryEffect(Operation* op);

/// Whether a generated \p pattern row for \p op may be matched without
/// requiring every explicit operand layout to equal the row's port layout.
/// A memory row's port layouts are its physical access contract: they select
/// the lanes that are read or written, and the row's generated read envelope is
/// proven against the pointer/offset/stride operands, not against the value
/// representation.  A differing explicit value or mask operand layout is a
/// producer representation, so the layout solver can materialize an independent
/// `ensure_layout` / `ensure_mask_layout` in front of the memory op and price
/// that materialization with the generated conversion cost.  This is the same
/// use-conflict conversion the solver already applies to every other consumer.
/// Results are not all pinned.  `relationRespectsExplicitResults` treats only a
/// result whose type spells out a layout as a hard boundary and leaves an
/// unannotated result to the solver, so an unannotated load may still choose
/// the result layout of its selected row.  This helper only relaxes operand
/// matching; it never rewrites an explicitly spelled memory result.
/// Pure rows, structural transport and explicit conversion roots do not
/// qualify.
bool isVMIPATMemoryBoundaryComposition(Operation* op, const VMIPATPattern& pattern);

// Exact masked indexed reads name a runtime mask instead of a static byte
// interval. The generator rejects hidden reads and verifies either direct
// physical root-mask use or an exact live-lane bound. Only the exact contract
// promises no padding reads; root-mask reads preserve the caller's mask bits.
// Neither contract proves base/index address equivalence.
bool hasVMIPATMaskedReadContract(const VMIPATPattern& pattern);

// Catalog identity for operand-preserving unified spellings. This query does
// not rewrite IR or bypass normalization; assignment and cost use the same
// semantic rows that lowering consumes after normalization.
StringRef getVMIPATSemanticRoot(Operation* op);

ArrayRef<const VMIPATPattern*> getVMIPATPatternsForRoot(StringRef root);
// Narrow by known logical N/T, retaining catalog order and every legal layout.
SmallVector<const VMIPATPattern*> getVMIPATCandidates(Operation* op, StringRef root);
SmallVector<const VMIPATPattern*> getVMIPATCandidates(Operation* op);
SmallVector<const VMIPATPattern*> getVMIPATPatternsForSignature(OperationName root, ArrayRef<uint32_t> signature);
llvm::ArrayRef<llvm::StringRef> getVMIPATRootNames();

// `matchLayouts = false` compares only the logical element type/count (and
// mask granularity).  Generated cast fact enumeration uses it to match the
// operator's attribute signature while querying a layout pair other than the
// one currently attached to the op (rematerialization through ensure_layout).
bool matchesVMIPATType(VMIVRegType actual, VMIVRegType expected, bool matchLayouts = true);

bool matchesVMIPATType(VMIMaskType actual, VMIMaskType expected, bool matchLayouts = true);

bool matchesVMIPATType(Type actual, Type expected, bool matchLayouts = true);

// Read safety is evaluated while enumerating candidates and again when a
// recorded selection is validated.  The caller supplies the same
// VMILoadSafetyPolicy to both stages; see VMILoadSafety.h for the shared
// eligibility predicate.  Candidate enumeration preserves the descriptor and
// emits no diagnostics.  A legacy five-field affine envelope keeps the
// signed/index stride reading; only a six-field descriptor with an explicit
// `unsigned` token changes it.
// Recipe policy conditions are checked here as well, so enumeration and
// emission cannot disagree on an exact-read versus permitted-overread recipe.
PTOReadEnvelopeProof getVMIPATReadSafety(Operation* op, NativeConditionSet conditions, VMILoadSafetyPolicy policy);

// Prove a logical value fact, never a claim about physical predicate padding.
// Only the two explicit logical producers and up to 32 invariant-preserving
// ensure-mask conversions are understood. Unknown provenance stays unknown.
bool isVMIPATAllActiveMask(Value mask);

/// True when the mask is a compile-time `create_mask` prefix, i.e. lanes [0, k)
/// are active. A masked store with such a mask writes a contiguous low-bit
/// prefix, which has an exact form even at an unaligned destination.
bool isVMIPATStaticPrefixMask(Value mask, int64_t activeLanes);

// Validate the complete structured port signature before indexing.
bool getVMIPATPortTypes(
    Operation* op, const VMIPATPattern& pattern, SmallVectorImpl<uint32_t>& sourceTypes,
    SmallVectorImpl<uint32_t>& resultTypes);

bool matchesVMIPATOperandConditions(
    Operation* op, NativeConditionSet conditions, llvm::function_ref<bool(Value)> knownAllActive = nullptr);

VMILayoutAttr getVMIPatternPortLayout(Type type);

std::optional<uint32_t> identifyVMIPATPort(Type type);
Type getVMIPATPortType(uint32_t port, MLIRContext* context);
VMILayoutAttr getVMIPATPortLayout(uint32_t port, MLIRContext* context);
bool isVMIPATMemRefPort(uint32_t port);
bool isVMIPATContiguousMemRefPort(uint32_t port);
bool matchesVMIPATSourceType(Type actual, uint32_t specification, bool matchLayouts = true);

// Match compilation-wide module-state predicates.  The state is read from
// the outermost enclosing module through getVMIFastmathState, so a nested
// module attribute cannot shadow the driver and an absent attribute keeps the
// historical enabled default.  Unknown predicates fail closed; this function
// has no per-root or per-cast branch.

bool matchesVMIPATPattern(
    Operation* op, const VMIPATPattern& pattern, llvm::function_ref<bool(Value)> knownAllActive = nullptr,
    bool matchLayouts = true);

const VMIPATPattern* findVMIPATPattern(uint32_t id);

// Ownership follows the catalog root index; there are no separate admission
// tables.
bool isVMIPATOwnedRoot(llvm::StringRef opName);

// Preserves the previous lexical tie order using generated numeric ranks.
uint32_t getVMIPATPatternOrder(uint32_t id);
bool useVMIPATPatterns(Operation* op);

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMIPATPATTERNS_H
