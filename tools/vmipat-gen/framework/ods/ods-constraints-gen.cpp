// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// Compile ODS predicates with MLIR TableGen; never interpret C++ in Python.
#include "mlir/TableGen/Operator.h"
#include "mlir/TableGen/AttrOrTypeDef.h"
#include "mlir/TableGen/Dialect.h"
#include "mlir/TableGen/Format.h"
#include "llvm/TableGen/Main.h"
#include "llvm/TableGen/Record.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include <set>

static llvm::cl::opt<bool> emitIdentities("emit-op-identities",
                                        llvm::cl::desc("Export MLIR operation C++ identities"));

static llvm::cl::opt<bool> emitStorage("emit-storage-metadata",
    llvm::cl::desc("Generate storage and packing queries from TypeDef records"));

static void emitStorageMetadata(llvm::raw_ostream &os, llvm::RecordKeeper &records)
{
    os << "struct ODSStorageMetadata { unsigned bits; unsigned packed; std::optional<mlir::Type> element; };\n";
    os << "static std::optional<ODSStorageMetadata> getODSStorageMetadata(mlir::Type type) {\n";
    for (auto *record : records.getAllDerivedDefinitions("TypeDef")) {
        if (!record->getValue("storageBits")) {
            continue;
        }
        mlir::tblgen::TypeDef definition(record);
        os << "    if (llvm::isa<" << definition.getDialect().getCppNamespace() << "::"
           << definition.getCppClassName() << ">(type)) {\n";
        os << "        return ODSStorageMetadata{" << record->getValueAsInt("storageBits")
           << ", " << record->getValueAsInt("packedElements") << ", ";
        if (auto *element = llvm::dyn_cast<llvm::DefInit>(record->getValueInit("packedElementType"))) {
            mlir::tblgen::FmtContext context;
            context.withBuilder("mlir::Builder(type.getContext())");
            os << mlir::tblgen::tgfmt(element->getDef()->getValueAsString("builderCall"), &context);
        } else {
            os << "std::nullopt";
        }
        os << "};\n    }\n";
    }
    os << "    return std::nullopt;\n}\n";
}

static void emitAttributeConstraints(llvm::raw_ostream &os, llvm::RecordKeeper &records)
{
    std::set<std::string> emitted;
    os << "static bool acceptsAttribute(llvm::StringRef constraint, mlir::Attribute attribute) {\n";
    os << "    using namespace mlir;\n    using namespace mlir::pto;\n";
    for (auto *record : records.getAllDerivedDefinitions("Op")) {
        mlir::tblgen::Operator op(record);
        for (const auto &field : op.getAttributes()) {
            auto name = field.attr.getDef().getName().str();
            if (!emitted.insert(name).second) {
                continue;
            }
            mlir::tblgen::FmtContext context;
            context.withSelf("attribute");
            auto condition = field.attr.getConditionTemplate();
            os << "    if (constraint == \"" << name << "\") { return "
               << mlir::tblgen::tgfmt(condition.empty() ? "true" : condition, &context) << "; }\n";
        }
    }
    os << "    return false;\n}\n";
}

// Enum attributes are constructed from ODS, independent of custom assembly syntax.
static const llvm::Record *findEnum(const mlir::tblgen::AttrDef &definition, llvm::RecordKeeper &records)
{
    auto parameters = definition.getParameters();
    if (parameters.size() != 1) {
        return nullptr;
    }
    for (auto *record : records.getAllDerivedDefinitions("EnumAttrInfo")) {
        if (record->getValueAsString("cppType") == parameters.front().getCppType()) {
            return record;
        }
    }
    return nullptr;
}

static void emitEnumConstructors(llvm::raw_ostream &os, llvm::RecordKeeper &records)
{
    os << "static mlir::Attribute buildEnumAttribute(llvm::StringRef identity, llvm::StringRef value, "
          "mlir::MLIRContext *context) {\n";
    for (auto *record : records.getAllDerivedDefinitions("AttrDef")) {
        mlir::tblgen::AttrDef definition(record);
        const auto *enumRecord = findEnum(definition, records);
        if (!enumRecord || !definition.getMnemonic()) {
            continue;
        }
        mlir::tblgen::EnumAttr enumeration(enumRecord);
        os << "    if (identity == "
           << llvm::json::Value((definition.getDialect().getName() + "." + *definition.getMnemonic()).str())
           << ") {\n";
        for (const auto &item : enumeration.getAllCases()) {
            os << "        if (value == " << llvm::json::Value(item.getStr()) << ") { return "
               << definition.getDialect().getCppNamespace() << "::" << definition.getCppClassName()
               << "::get(context, " << enumeration.getCppNamespace() << "::" << enumeration.getEnumClassName()
               << "::" << item.getSymbol() << "); }\n";
        }
        os << "        return {};\n    }\n";
    }
    os << "    return {};\n}\n";
}

static bool emit(llvm::raw_ostream &os, llvm::RecordKeeper &records)
{
    if (emitStorage) {
        emitStorageMetadata(os, records);
        return false;
    }
    if (emitIdentities) {
        llvm::json::Object identities;
        for (auto *record : records.getAllDerivedDefinitions("Op")) {
            mlir::tblgen::Operator op(record);
            identities[op.getOperationName()] = op.getQualCppClassName();
        }
        os << llvm::json::Value(std::move(identities)) << "\n";
        return false;
    }
    std::set<std::string> emitted;
    os << "static bool accepts(llvm::StringRef constraint, mlir::Type type) {\n";
    os << "    using namespace mlir;\n    using namespace mlir::pto;\n";
    for (auto *record : records.getAllDerivedDefinitions("Op")) {
        mlir::tblgen::Operator op(record);
        auto emitPort = [&](const mlir::tblgen::NamedTypeConstraint &port) {
            auto name = port.constraint.getDef().getName().str();
            if (!emitted.insert(name).second) {
                return;
            }
            mlir::tblgen::FmtContext context;
            context.withSelf("type");
            auto condition = port.constraint.getConditionTemplate();
            os << "    if (constraint == \"" << name << "\") { return "
               << mlir::tblgen::tgfmt(condition.empty() ? "true" : condition, &context)
               << "; }\n";
        };
        for (const auto &port : op.getOperands()) {
            emitPort(port);
        }
        for (const auto &port : op.getResults()) {
            emitPort(port);
        }
    }
    os << "    return false;\n}\n";
    emitAttributeConstraints(os, records);
    emitEnumConstructors(os, records);
    return false;
}

int main(int argc, char **argv)
{
    llvm::InitLLVM init(argc, argv);
    llvm::cl::ParseCommandLineOptions(argc, argv);
    return llvm::TableGenMain(argv[0], emit);
}
