// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_VMIPATATTRIBUTEPREDICATES_H
#define PTO_TRANSFORMS_VMIPATATTRIBUTEPREDICATES_H

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include <string>

namespace mlir::pto {

// Match one semantic root-attribute predicate.  Unknown predicates fail
// closed; this function has no per-root branches.
inline bool matchesVMIPATAttributeCondition(Attribute actual, llvm::StringRef condition);

namespace vmipat_detail {

// PTO enum mnemonics and cases are lowercase C++ identifiers.  Checking the
// syntax here keeps this parser in exact agreement with the Python serializer
// and prevents malformed tokens from reaching the MLIR attribute parser.
inline bool isLowercaseEnumIdentifier(llvm::StringRef name)
{
    const bool validFirstCharacter = !name.empty() && name.front() >= 'a' && name.front() <= 'z';
    if (!validFirstCharacter) {
        return false;
    }
    for (char character : name) {
        const bool valid =
            (character >= 'a' && character <= 'z') || (character >= '0' && character <= '9') || character == '_';
        if (!valid) {
            return false;
        }
    }
    return true;
}

} // namespace vmipat_detail

// Parse exactly ``enum_equals:<mnemonic>:<case>[|<alias>...]:<default>``.
// Every split uses KeepEmpty=true so a malformed empty field cannot silently
// disappear.  The whole predicate is rejected when any colon field is empty,
// when any pipe-separated case or alias is empty, or when the default is not a
// single canonical case.  Callers can therefore fail closed without a
// per-root table.
inline bool parseVMIPATEnumPredicate(
    llvm::StringRef condition, llvm::StringRef& mnemonic, llvm::SmallVectorImpl<llvm::StringRef>& acceptedCases,
    llvm::StringRef& defaultCase)
{
    acceptedCases.clear();
    llvm::SmallVector<llvm::StringRef, 4> fields;
    condition.split(fields, ':', -1, true); // KeepEmpty = true
    const bool validShape = fields.size() == 4 && fields[0] == "enum_equals";
    if (!validShape) {
        return false;
    }
    mnemonic = fields[1];
    llvm::StringRef encodedCases = fields[2];
    defaultCase = fields[3];
    const bool validScalarFields = vmipat_detail::isLowercaseEnumIdentifier(mnemonic) && !encodedCases.empty() &&
                                   vmipat_detail::isLowercaseEnumIdentifier(defaultCase) && !defaultCase.contains('|');
    if (!validScalarFields) {
        return false;
    }
    llvm::SmallVector<llvm::StringRef, 4> cases;
    encodedCases.split(cases, '|', -1, true); // KeepEmpty = true
    if (cases.empty()) {
        return false;
    }
    for (llvm::StringRef caseName : cases) {
        if (!vmipat_detail::isLowercaseEnumIdentifier(caseName)) {
            return false;
        }
    }
    acceptedCases.assign(cases.begin(), cases.end());
    return true;
}

// Match one generated typed enum attribute against the strict predicate.
// The expected attribute is parsed through MLIR and compared as a typed
// Attribute.  This rejects a wrong attribute class, a wrong mnemonic, and a
// wrong value without reflecting the generated enum storage.  An absent
// attribute denotes ``defaultCase`` and matches only when that spelling is in
// the accepted set; a non-default selector can never match an absent value.
inline bool matchesVMIPATEnumAttribute(Attribute actual, llvm::StringRef condition)
{
    llvm::StringRef mnemonic;
    llvm::StringRef defaultCase;
    llvm::SmallVector<llvm::StringRef, 4> acceptedCases;
    if (!parseVMIPATEnumPredicate(condition, mnemonic, acceptedCases, defaultCase)) {
        return false;
    }
    if (!actual) {
        for (llvm::StringRef caseName : acceptedCases) {
            if (caseName == defaultCase) {
                return true;
            }
        }
        return false;
    }
    MLIRContext* context = actual.getContext();
    for (llvm::StringRef caseName : acceptedCases) {
        std::string literal = ("#pto<" + mnemonic + " " + caseName + ">").str();
        Attribute expected = mlir::parseAttribute(literal, context);
        if (expected && expected == actual) {
            return true;
        }
    }
    return false;
}

inline bool matchesVMIPATAttributeCondition(Attribute actual, llvm::StringRef condition)
{
    if (condition.starts_with("enum_equals:")) {
        return matchesVMIPATEnumAttribute(actual, condition);
    }
    if (!actual) {
        return false;
    }
    if (condition == "dense_splat" || condition == "dense_non_splat") {
        auto dense = dyn_cast<DenseElementsAttr>(actual);
        return dense && dense.isSplat() == (condition == "dense_splat");
    }
    if (condition == "dense_bool_splat:true" || condition == "dense_bool_splat:false") {
        auto dense = dyn_cast<DenseIntElementsAttr>(actual);
        if (!dense || !dense.getElementType().isInteger(1) || !dense.isSplat()) {
            return false;
        }
        return dense.getSplatValue<APInt>().isOne() == (condition == "dense_bool_splat:true");
    }
    return false;
}

inline bool matchesVMIPATAttributeConditions(Operation* op, llvm::StringRef conditions)
{
    if (!op) {
        return false;
    }
    // An empty condition list means "no additional attribute requirement"; it
    // is the only accepted empty form.
    if (conditions.empty()) {
        return true;
    }
    llvm::SmallVector<llvm::StringRef, 4> items;
    conditions.split(items, ';', -1, true); // KeepEmpty = true
    for (llvm::StringRef item : items) {
        // KeepEmpty=true above turns a leading, trailing, or doubled semicolon
        // into an explicit empty item, which must be rejected.  Each item must
        // contain exactly one separator and both sides must be non-empty.
        const bool invalidItem = item.empty() || item.count('=') != 1;
        if (invalidItem) {
            return false;
        }
        auto [name, condition] = item.split('=');
        const bool emptyField = name.empty() || condition.empty();
        if (emptyField) {
            return false;
        }
        if (!matchesVMIPATAttributeCondition(op->getAttr(name), condition)) {
            return false;
        }
    }
    return true;
}

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMIPATATTRIBUTEPREDICATES_H
