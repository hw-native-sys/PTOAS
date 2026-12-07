// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTOAddressAnalysis.h - Typed VPTO address analysis ------*- C++ -*-===//
//
// Address analysis composes PTOValueEvolutionAnalysis with op-provided current
// access semantics.  It preserves pointer provenance but deliberately makes no
// alias, disjointness, or memory-dependence claims.
//
//===----------------------------------------------------------------------===//

#ifndef PTO_ANALYSIS_PTOADDRESSANALYSIS_H
#define PTO_ANALYSIS_PTOADDRESSANALYSIS_H

#include "PTO/Analysis/PTOValueEvolutionAnalysis.h"
#include "PTO/IR/VPTOAddressSemantics.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/AnalysisManager.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <string>

namespace mlir {

namespace pto {

struct PTOTypedAddressOffset {
  Value sourceValue;
  PTOTypedExprRef value;
  VPTOAddressUnit unit = VPTOAddressUnit::Element;
  std::optional<int64_t> unitBytes;
};

struct PTOAddressExpr {
  Value currentBase;
  Value rootOrBase;
  PTOTypedExprRef elementOffset;
  std::optional<PTOTypedAddressOffset> offset;
  int64_t elementBytes = 0;
};

/// Prove that a pointer plus an element offset is aligned to the requested
/// byte boundary. Pointer block arguments are assumed to satisfy their
/// address-space ABI alignment; derived addptr/cast expressions are accepted
/// only when their byte remainder can be proven. A memref denotes its first
/// element (including the descriptor offset); castptr(memref) denotes its
/// aligned base. Memref view bases are traced through descriptor-preserving
/// operations, with the ABI assumption applied only to function arguments.
/// Disable the ABI assumption when introducing stricter access alignment.
bool isKnownAddressAligned(Value pointer, Value elementOffset,
                           Type elementType, int64_t alignmentBytes,
                           bool assumeAlignedBlockArguments = true);

/// Return the proven byte remainder of a pointer plus an element offset for
/// the requested byte boundary. Unknown remainders return std::nullopt.
std::optional<int64_t>
getKnownAddressRemainderBytes(Value pointer, Value elementOffset,
                              Type elementType, int64_t alignmentBytes,
                              bool assumeAlignedBlockArguments = true);

/// Return the proven byte difference `to - from` for pointers with the same
/// element type and root pointer. Unknown or non-affine differences return
/// std::nullopt.
std::optional<int64_t> getKnownAddressDifferenceBytes(Value from, Value to);

enum class PTOReadEnvelopeStatus { Proven, Unknown, Disproven };

struct PTOReadEnvelopeProof {
    PTOReadEnvelopeStatus status = PTOReadEnvelopeStatus::Unknown;
    std::string reason;
};

/// Interpretation of the affine row-stride operand named by a generated read
/// envelope.  `Signed` is the historical behaviour and the default: a signless
/// integer constant is read with `getSExtValue()`, so an i16 field `0xffff`
/// is -1.  `Unsigned` is an explicit pattern declaration that the physical
/// graph zero-extends the raw field.  It selects `getZExtValue()` for a
/// constant and requires a dynamic range that is already proven nonnegative;
/// a signed range that reaches below zero is conservatively Unknown rather
/// than silently reinterpreted.  The declaration changes only the proof, not
/// the graph or the operand type.
enum class PTOReadEnvelopeStrideInterpretation { Signed, Unsigned };

/// Check a generated physical byte footprint, without interpreting VMI layouts.
/// blockBytes=32 includes the alignment buffer prefix and rounded suffix.
/// `strideInterpretation` defaults to the legacy signed/index behaviour so
/// existing five-field descriptors keep their meaning.
PTOReadEnvelopeProof proveReadEnvelope(
    Value source, Value offset, int64_t readBytes, int64_t logicalBytes, int64_t blockBytes, Value stride = {},
    int64_t strideMultiplier = 0,
    PTOReadEnvelopeStrideInterpretation strideInterpretation = PTOReadEnvelopeStrideInterpretation::Signed,
    int64_t unsignedStrideMultiplier = 0);

/// Function-scoped AnalysisManager analysis that builds typed AddressExprs and
/// provides exact byte/unit deltas without materializing IR.
class PTOAddressAnalysis {
public:
  PTOAddressAnalysis(Operation *operation,
                     AnalysisManager &analysisManager);
  PTOAddressAnalysis(func::FuncOp func, AnalysisManager &analysisManager);
  PTOAddressAnalysis(func::FuncOp func,
                     PTOValueEvolutionAnalysis &valueEvolution);

  PTOAnalysisResult<SmallVector<PTOAddressExpr>>
  getAddresses(Operation *operation);

  PTOAnalysisResult<PTOTypedExprRef>
  getDeltaBytes(const PTOAddressExpr &address, scf::ForOp loop);

  PTOAnalysisResult<PTOTypedExprRef>
  convertDeltaToUnit(const PTOTypedExprRef &deltaBytes,
                     int64_t targetUnitBytes) const;

  PTOAnalysisResult<PTOTypedExprRef>
  getDeltaInUnit(const PTOAddressExpr &address, scf::ForOp loop,
                 int64_t targetUnitBytes);

  /// Returns the point-value byte difference between two addresses. This
  /// query has no loop domain, so source-backed finite-width arithmetic is
  /// reassociated only when ValueEvolution finds an operation-local no-wrap or
  /// value-preservation proof. Unproven source operations stay opaque.
  PTOAnalysisResult<PTOTypedExprRef>
  getDifferenceBytes(const PTOAddressExpr &from,
                     const PTOAddressExpr &to, bool retainCastBoundaries = false);

  PTOValueEvolutionAnalysis &getValueEvolution() { return valueEvolution; }

private:
  PTOAnalysisResult<PTOTypedExprRef> getPointerDelta(Value pointer,
                                                     scf::ForOp loop);
  PTOAnalysisResult<PTOTypedExprRef>
  getPointerDifference(const PTOAddressExpr &from,
                       const PTOAddressExpr &to, bool retainCastBoundaries = false);
  // Byte delta contributed by an address's post-update offset across `loop`;
  // returns constant zero when the address has no offset.
  PTOAnalysisResult<PTOTypedExprRef>
  getOffsetEvolutionDeltaBytes(const PTOAddressExpr &address, scf::ForOp loop);
  // Byte value of a post-update offset as a domain-free point expression;
  // returns constant zero when `offset` is absent.
  PTOAnalysisResult<PTOTypedExprRef>
  getOffsetPointBytes(const std::optional<PTOTypedAddressOffset> &offset, bool retainCastBoundaries);

  func::FuncOp func;
  PTOValueEvolutionAnalysis &valueEvolution;
};

} // namespace pto
} // namespace mlir

#endif // PTO_ANALYSIS_PTOADDRESSANALYSIS_H
