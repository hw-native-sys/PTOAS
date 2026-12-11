// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// Build-time signature checking only. No transforms or VMIPAT catalog dependency.
// Input: constraint, TAB, MLIR spelling; @attr: checks attributes.
// @enum: takes ODS dialect.mnemonic, TAB, case and constructs the attribute.
// Output: one acceptance flag per request.
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "mlir/AsmParser/AsmParser.h"
#include "llvm/Support/raw_ostream.h"
#include <iostream>
#include <string>
#include "VMIPATTypeConstraints.gen.inc"

using namespace mlir;
using namespace mlir::pto;

int main()
{
    MLIRContext context;
    context.getOrLoadDialect<PTODialect>();
    std::string line;
    while (std::getline(std::cin, line)) {
        auto split = line.find('\t');
        if (split == std::string::npos) {
            llvm::errs() << "expected constraint and type separated by tab\n";
            return 1;
        }
        auto constraint = llvm::StringRef(line).take_front(split);
        auto spelling = llvm::StringRef(line).drop_front(split + 1);
        bool accepted = false;
        if (constraint.consume_front("@enum:")) {
            auto parts = spelling.split('\t');
            Attribute attribute = buildEnumAttribute(parts.first, parts.second, &context);
            accepted = attribute && acceptsAttribute(constraint, attribute);
        } else if (constraint.consume_front("@attr:")) {
            Attribute attribute = parseAttribute(spelling, &context);
            if (!attribute) {
                return 1;
            }
            accepted = acceptsAttribute(constraint, attribute);
        } else {
            Type type = parseType(spelling, &context);
            if (!type) {
                return 1;
            }
            accepted = accepts(constraint, type);
        }
        llvm::outs() << (accepted ? "1" : "0") << "\n";
    }
    return std::cin.bad() ? 1 : 0;
}
