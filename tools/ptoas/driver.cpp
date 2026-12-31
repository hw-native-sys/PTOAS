// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "ObjectEmission.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/TCore/TCoreDialect.h"
#include "PTO/Analysis/TCore/TCoreTileRoleAnalysis.h"
#include "PTO/Conversion/TCore/TCoreToEmitC.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/Passes.h"
#include "VPTOHostStubEmission.h"
#include "ptoas.h"
#include "ptobc/ptobc_decode.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/AsmParser/AsmParserState.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/PrettyStackTrace.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include <mutex>

using namespace mlir;
using mlir::pto::PTOASContext;

#ifndef PTOAS_RELEASE_VERSION
constexpr char kPTOASReleaseVersion[] = "unknown";
#else
constexpr char kPTOASReleaseVersion[] = PTOAS_RELEASE_VERSION;
#endif

static llvm::cl::opt<std::string> inputFilename(
    llvm::cl::Positional, llvm::cl::desc("<input file>"), llvm::cl::init("-"));

static llvm::cl::opt<std::string> outputFilename(
    "o", llvm::cl::desc("Output filename"), llvm::cl::value_desc("filename"), llvm::cl::init("-"));

static void printPTOASVersion(llvm::raw_ostream& os) { os << "ptoas " << kPTOASReleaseVersion << "\n"; }

// Bridges a string-vector command line to the char** form the LLVM
// command-line parser consumes. The backing strings outlive the bridge
// because the caller owns the vector.
static std::vector<const char*> toCommandLineViews(const std::vector<std::string>& args)
{
    std::vector<const char*> views;
    views.reserve(args.size());
    for (const std::string& arg : args) {
        views.push_back(arg.c_str());
    }
    return views;
}

static std::string normalizePTOASArch(llvm::StringRef archValue)
{
    std::string normalized = archValue.str();
    for (char& c : normalized) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return normalized;
}

static bool isSupportedPTOASArch(llvm::StringRef archValue)
{
    return archValue == "a2" || archValue == "a3" || archValue == "a5";
}

constexpr size_t kArchRegexCaptureGroupCount = 3;
constexpr size_t kPTOBCMagicSize = 6;

static std::optional<std::string> detectPTOASTextualModuleArch(llvm::StringRef text)
{
    llvm::SmallVector<llvm::StringRef, mlir::pto::kValue4> matches;
    llvm::Regex archRegex(R"ptoarch("?(pto\.target_arch)"?[[:space:]]*=[[:space:]]*"([[:alpha:][:digit:]_]+)")ptoarch");
    if (!archRegex.match(text, &matches) || matches.size() < kArchRegexCaptureGroupCount) {
        return std::nullopt;
    }
    return normalizePTOASArch(matches[mlir::pto::kValue2]);
}

static bool isPTOBCBuffer(llvm::StringRef buffer)
{
    return buffer.size() >= kPTOBCMagicSize && std::memcmp(buffer.data(), "PTOBC\0", kPTOBCMagicSize) == 0;
}

static std::unique_ptr<llvm::MemoryBuffer> readInputBuffer()
{
    auto fileOrErr = llvm::MemoryBuffer::getFileOrSTDIN(inputFilename);
    if (!fileOrErr) {
        llvm::errs() << "Error: Could not open input file: " << fileOrErr.getError().message() << "\n";
        return nullptr;
    }
    return std::move(*fileOrErr);
}

static bool resolveTextInputArch(llvm::StringRef buffer, bool cliArchSpecified, std::string& arch)
{
    arch = normalizePTOASArch(mlir::pto::ptoTargetArch);
    if (cliArchSpecified) {
        if (!isSupportedPTOASArch(arch)) {
            llvm::errs() << "Error: invalid --pto-arch='" << mlir::pto::ptoTargetArch
                         << "'. Expected 'a2', 'a3', or 'a5'.\n";
            return false;
        }
        return true;
    }

    if (auto detectedArch = detectPTOASTextualModuleArch(buffer)) {
        arch = *detectedArch;
    }
    if (!isSupportedPTOASArch(arch)) {
        arch = "a3";
    }
    return true;
}

static OwningOpRef<ModuleOp> decodePTOBCModule(llvm::StringRef buffer, MLIRContext& context)
{
    const void* rawBytes = buffer.data();
    llvm::ArrayRef<uint8_t> bytes(static_cast<const uint8_t*>(rawBytes), buffer.size());
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
    try {
        return ptobc::decodePTOBCToModule(bytes, context);
    } catch (...) {
        llvm::errs() << "Error: Failed to decode PTOBC.\n";
        return {};
    }
#else
    OwningOpRef<ModuleOp> module = ptobc::decodePTOBCToModule(bytes, context);
    if (!module) {
        llvm::errs() << "Error: Failed to decode PTOBC.\n";
    }
    return module;
#endif
}

static OwningOpRef<ModuleOp> parseTextualModule(
    std::unique_ptr<llvm::MemoryBuffer> inputBuffer, MLIRContext& context, llvm::StringRef arch, bool cliArchSpecified)
{
    llvm::SourceMgr sourceMgr;
    sourceMgr.AddNewSourceBuffer(std::move(inputBuffer), llvm::SMLoc());
    mlir::pto::ScopedPTOParserTargetArch scopedParserArch(
        &context, arch == "a5" ? mlir::pto::PTOParserTargetArch::A5 : mlir::pto::PTOParserTargetArch::A3);
    // An explicit CLI architecture is attached before loadInputModule verifies the IR.
    const bool verifyAfterParse = !cliArchSpecified;
    ParserConfig parserConfig(&context, verifyAfterParse);
    Block parsedBlock;
    LocationAttr sourceFileLoc = UnknownLoc::get(&context);
    if (const auto* sourceBuf = sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID())) {
        sourceFileLoc = FileLineColLoc::get(&context, sourceBuf->getBufferIdentifier(), 0, 0);
    }
    AsmParserState parserState;
    if (failed(parseAsmSourceFile(sourceMgr, &parsedBlock, parserConfig, &parserState))) {
        llvm::errs() << "Error: Failed to parse MLIR.\n";
        return OwningOpRef<ModuleOp>();
    }
    // `parseSourceFile<ModuleOp>` internally uses the same helper to wrap the
    // parsed top-level block. We spell it out here because the public wrapper
    // does not expose `AsmParserState`, which we need for textual SSA-name
    // recovery.
    OwningOpRef<ModuleOp> module =
        mlir::detail::constructContainerOpForParserIfNecessary<ModuleOp>(&parsedBlock, &context, sourceFileLoc);
    if (!module) {
        llvm::errs() << "Error: Failed to build parsed module.\n";
        return module;
    }
    mlir::pto::applyTextualNameHintsToModule(*module, parserState);

    // Compiler-private marks may not arrive from textual input (including the
    // generic form, whose parse bypasses the PTO custom parsers): strip the
    // async-row-gather mark so only a sync pass running in this compilation can
    // set it.
    module->walk([](mlir::pto::MGatherOp op) { op->removeAttr(mlir::pto::kMGatherAsyncRowAttrName); });
    return module;
}

static OwningOpRef<ModuleOp> loadInputModule(
    std::unique_ptr<llvm::MemoryBuffer> inputBuffer, MLIRContext& context, bool cliArchSpecified, std::string& arch)
{
    llvm::StringRef buffer = inputBuffer->getBuffer();

    OwningOpRef<ModuleOp> module;
    if (isPTOBCBuffer(buffer)) {
        arch = normalizePTOASArch(mlir::pto::ptoTargetArch);
        if (cliArchSpecified && !isSupportedPTOASArch(arch)) {
            llvm::errs() << "Error: invalid --pto-arch='" << mlir::pto::ptoTargetArch
                         << "'. Expected 'a2', 'a3', or 'a5'.\n";
            return {};
        }
        module = decodePTOBCModule(buffer, context);
    } else {
        if (!resolveTextInputArch(buffer, cliArchSpecified, arch)) {
            return {};
        }
        module = parseTextualModule(std::move(inputBuffer), context, arch, cliArchSpecified);
    }
    if (!module) {
        return {};
    }

    Operation* moduleOp = module.get().getOperation();
    if (cliArchSpecified) {
        moduleOp->setAttr("pto.target_arch", mlir::StringAttr::get(moduleOp->getContext(), arch));
    } else if (auto archAttr = moduleOp->getAttrOfType<StringAttr>("pto.target_arch")) {
        std::string moduleArch = normalizePTOASArch(archAttr.getValue());
        if (isSupportedPTOASArch(moduleArch)) {
            arch = std::move(moduleArch);
        } else {
            if (!isSupportedPTOASArch(arch)) {
                arch = "a3";
            }
            moduleOp->setAttr("pto.target_arch", mlir::StringAttr::get(moduleOp->getContext(), arch));
        }
    } else {
        // Preserve device-spec inference before adding a target_arch attribute.
        if (mlir::pto::isTargetArchA5(*module)) {
            arch = "a5";
        } else if (!isSupportedPTOASArch(arch)) {
            arch = "a3";
        }
        moduleOp->setAttr("pto.target_arch", mlir::StringAttr::get(moduleOp->getContext(), arch));
    }

    if (failed(mlir::verify(*module))) {
        llvm::errs() << "Error: input module verification failed.\n";
        return {};
    }
    return module;
}

static bool parseDriverBackend(llvm::StringRef backendStr, mlir::pto::PTOBackend& out)
{
    std::string s = backendStr.str();
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "emitc") {
        out = mlir::pto::PTOBackend::EmitC;
        return true;
    }
    if (s == "vpto") {
        out = mlir::pto::PTOBackend::VPTO;
        return true;
    }
    return false;
}

static LogicalResult parseDriverBackendAttr(Operation* op, std::optional<mlir::pto::PTOBackend>& backend)
{
    backend = std::nullopt;
    Attribute rawBackendAttr = op->getAttr("pto.backend");
    if (!rawBackendAttr) {
        return success();
    }

    auto backendAttr = dyn_cast<StringAttr>(rawBackendAttr);
    if (!backendAttr) {
        return op->emitError(
            "invalid pto.backend attribute. Expected string "
            "value 'emitc' or 'vpto'.");
    }

    mlir::pto::PTOBackend attrBackend = mlir::pto::PTOBackend::EmitC;
    if (!parseDriverBackend(backendAttr.getValue(), attrBackend)) {
        return op->emitError("invalid pto.backend '") << backendAttr.getValue() << "'. Expected 'emitc' or 'vpto'.";
    }

    backend = attrBackend;
    return success();
}

static bool isBackendPartitionedContainer(ModuleOp module)
{
    Block* body = module.getBody();
    if (!body) {
        return false;
    }
    return llvm::all_of(body->getOperations(), [](Operation& op) { return isa<ModuleOp>(op); });
}

static bool isUserVisibleIROutputRequested()
{
    return mlir::pto::emitMlirIR || mlir::pto::emitVPTO || mlir::pto::emitVPTOLLVMDialect ||
           mlir::pto::ptoPrintSeamIR || !mlir::pto::ptoSeamIRFile.empty();
}

static SmallVector<StringRef> collectImportedPeerNames(ModuleOp module)
{
    SmallVector<StringRef> names;
    module.walk(
        [&names](pto::ImportReservedBufferOp importOp) { names.push_back(importOp.getPeerFuncAttr().getValue()); });
    llvm::sort(names);
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

static SmallVector<StringRef> collectDirectCalleeNames(ModuleOp module)
{
    SmallVector<StringRef> names;
    module.walk([&names](func::CallOp callOp) { names.push_back(callOp.getCalleeAttr().getLeafReference()); });
    llvm::sort(names);
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

static SmallVector<StringRef> collectDirectCalleeNames(func::FuncOp funcOp)
{
    SmallVector<StringRef> names;
    if (!funcOp || funcOp.isDeclaration()) {
        return names;
    }
    funcOp.walk([&names, &funcOp](func::CallOp callOp) {
        if (callOp->getParentOfType<func::FuncOp>() != funcOp) {
            return;
        }
        names.push_back(callOp.getCalleeAttr().getLeafReference());
    });
    llvm::sort(names);
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

static void copyModuleAttrsToJobModule(ModuleOp source, ModuleOp jobModule)
{
    for (NamedAttribute attr : source->getAttrs()) {
        StringRef attrName = attr.getName().getValue();
        if (attrName == SymbolTable::getSymbolAttrName() || attrName == "pto.backend") {
            continue;
        }
        jobModule->setAttr(attr.getName(), attr.getValue());
    }
}

static func::FuncOp findFunctionByLogicalName(ModuleOp module, StringRef logicalName)
{
    for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
        if (funcOp.getSymName() == logicalName) {
            return funcOp;
        }
    }
    return {};
}

static func::FuncOp findFunctionBySymbolName(ModuleOp module, StringRef symbolName)
{
    return dyn_cast_or_null<func::FuncOp>(SymbolTable::lookupSymbolIn(module, symbolName));
}

static func::FuncOp findFunctionForPeerReference(ModuleOp module, StringRef peerRef)
{
    if (func::FuncOp exact = findFunctionBySymbolName(module, peerRef)) {
        return exact;
    }

    func::FuncOp privateMatch;
    for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
        if (mlir::pto::getPTODSLLogicalNameOrSymbolName(funcOp) != peerRef) {
            continue;
        }

        auto visibility = funcOp->getAttrOfType<StringAttr>("sym_visibility");
        if (!visibility || visibility.getValue() != "private") {
            return funcOp;
        }
        if (!privateMatch) {
            privateMatch = funcOp;
        }
    }
    return privateMatch;
}

static FailureOr<func::FuncOp> findSiblingSourceFunction(
    ModuleOp outer, ModuleOp targetChild, StringRef symbolName, bool allowLogicalNameMatch, StringRef referenceKind)
{
    SmallVector<func::FuncOp> exactMatches;
    SmallVector<func::FuncOp> logicalMatches;
    for (ModuleOp child : outer.getOps<ModuleOp>()) {
        if (child == targetChild) {
            continue;
        }
        for (func::FuncOp funcOp : child.getOps<func::FuncOp>()) {
            auto visibility = funcOp->getAttrOfType<StringAttr>("sym_visibility");
            if (visibility && visibility.getValue() == "private") {
                continue;
            }
            if (funcOp.getSymName() == symbolName) {
                exactMatches.push_back(funcOp);
                continue;
            }
            if (allowLogicalNameMatch && mlir::pto::getPTODSLLogicalNameOrSymbolName(funcOp) == symbolName) {
                logicalMatches.push_back(funcOp);
            }
        }
    }

    if (exactMatches.size() > 1) {
        targetChild.emitError("mixed-backend child assembly does not yet support ambiguous cross-child ")
            << referenceKind << " '@" << symbolName << "'; found multiple sibling public func.func definitions";
        return failure();
    }
    if (!exactMatches.empty()) {
        return exactMatches.front();
    }

    if (logicalMatches.size() > 1) {
        targetChild.emitError("mixed-backend child assembly does not yet support ambiguous cross-child logical ")
            << referenceKind << " '@" << symbolName << "'; found multiple sibling public func.func definitions";
        return failure();
    }
    if (!logicalMatches.empty()) {
        return logicalMatches.front();
    }
    return func::FuncOp();
}

static LogicalResult verifyImportedPeerCloneContract(func::FuncOp peerSource, StringRef logicalName)
{
    SmallVector<StringRef> directCalleeNames = collectDirectCalleeNames(peerSource);
    if (directCalleeNames.empty()) {
        return success();
    }

    peerSource.emitError(
        "mixed-backend child assembly does not yet support transitive cross-child function closure for imported peer '")
        << logicalName << "'; cloned peer body @" << peerSource.getSymName() << " directly calls @"
        << directCalleeNames.front() << ". Keep peer_func targets leaf-only for now.";
    return failure();
}

static func::FuncOp cloneFunctionIntoModule(
    ModuleOp jobModule, func::FuncOp sourceFunc, StringRef newName, StringRef visibility)
{
    OpBuilder builder(jobModule.getContext());
    builder.setInsertionPointToEnd(&jobModule.getBodyRegion().front());
    auto cloned = cast<func::FuncOp>(sourceFunc->clone());
    cloned.setSymName(newName);
    cloned->setAttr("sym_visibility", StringAttr::get(jobModule.getContext(), visibility));
    mlir::pto::setExternalArtifactVisibility(
        cloned, visibility != "private" && mlir::pto::hasExternalArtifactVisibility(sourceFunc));
    builder.insert(cloned);
    return cloned;
}

static func::FuncOp cloneFunctionDeclarationIntoModule(
    ModuleOp jobModule, func::FuncOp sourceFunc, StringRef newName, StringRef visibility)
{
    func::FuncOp cloned = cloneFunctionIntoModule(jobModule, sourceFunc, newName, visibility);
    while (!cloned.getBody().empty()) {
        cloned.getBody().front().erase();
    }
    return cloned;
}

static void rewriteExportedFunctionToLogicalWrapper(func::FuncOp exportedFunc, StringRef logicalName)
{
    if (logicalName == exportedFunc.getSymName()) {
        return;
    }

    while (!exportedFunc.getBody().empty()) {
        exportedFunc.getBody().front().erase();
    }
    Block* entry = exportedFunc.addEntryBlock();
    OpBuilder builder(entry, entry->begin());

    auto call = builder.create<func::CallOp>(
        exportedFunc.getLoc(), logicalName, exportedFunc.getResultTypes(), entry->getArguments());
    builder.create<func::ReturnOp>(exportedFunc.getLoc(), call.getResults());
}

static LogicalResult verifyInChildLogicalWrapperAmbiguity(ModuleOp targetChild, ArrayRef<func::FuncOp> exportedFuncs)
{
    llvm::SmallDenseMap<StringRef, SmallVector<func::FuncOp, mlir::pto::kValue2>> grouped;
    for (func::FuncOp exportedFunc : exportedFuncs) {
        auto kernelKindAttr =
            exportedFunc->getAttrOfType<mlir::pto::FunctionKernelKindAttr>(mlir::pto::FunctionKernelKindAttr::name);
        if (kernelKindAttr) {
            continue;
        }
        StringRef logicalName = mlir::pto::getPTODSLLogicalNameOrSymbolName(exportedFunc);
        grouped[logicalName].push_back(exportedFunc);
    }

    for (const auto& entry : grouped) {
        if (entry.second.size() <= 1) {
            continue;
        }
        targetChild.emitError(
            "mixed-backend child assembly does not yet support "
            "ambiguous in-child logical reference '@")
            << entry.first << "'; found multiple ABI-specialized public func.func definitions";
        return failure();
    }
    return success();
}

static LogicalResult addCrossChildCalleeDeclarations(ModuleOp outer, ModuleOp targetChild, ModuleOp jobModule)
{
    for (StringRef calleeName : collectDirectCalleeNames(targetChild)) {
        if (findFunctionByLogicalName(jobModule, calleeName)) {
            continue;
        }
        const bool allowLogicalNameMatch = false;
        FailureOr<func::FuncOp> siblingSource =
            findSiblingSourceFunction(outer, targetChild, calleeName, allowLogicalNameMatch, "function reference");
        if (failed(siblingSource)) {
            return failure();
        }
        if (!*siblingSource) {
            targetChild.emitError(
                "mixed-backend child assembly does not yet support unresolved "
                "cross-child function reference '@")
                << calleeName
                << "'; each cross-child func.call must resolve to one sibling "
                   "public func.func";
            return failure();
        }
        cloneFunctionDeclarationIntoModule(jobModule, *siblingSource, calleeName, "private");
    }
    return success();
}

static SmallVector<func::FuncOp> collectExportedFunctions(ModuleOp jobModule)
{
    SmallVector<func::FuncOp> exportedFuncs;
    for (func::FuncOp funcOp : jobModule.getOps<func::FuncOp>()) {
        auto visibility = funcOp->getAttrOfType<StringAttr>("sym_visibility");
        const bool isExported = (!visibility || visibility.getValue() != "private") && !funcOp.isExternal();
        if (isExported) {
            exportedFuncs.push_back(funcOp);
        }
    }
    return exportedFuncs;
}

static LogicalResult addLogicalFunctionWrappers(ModuleOp targetChild, ModuleOp jobModule)
{
    SmallVector<func::FuncOp> exportedFuncs = collectExportedFunctions(jobModule);
    if (failed(verifyInChildLogicalWrapperAmbiguity(targetChild, exportedFuncs))) {
        return failure();
    }
    for (func::FuncOp exportedFunc : exportedFuncs) {
        auto kernelKind =
            exportedFunc->getAttrOfType<mlir::pto::FunctionKernelKindAttr>(mlir::pto::FunctionKernelKindAttr::name);
        if (kernelKind) {
            continue;
        }
        StringRef logicalName = mlir::pto::getPTODSLLogicalNameOrSymbolName(exportedFunc);
        if (!findFunctionByLogicalName(jobModule, logicalName)) {
            cloneFunctionIntoModule(jobModule, exportedFunc, logicalName, "private");
        }
        rewriteExportedFunctionToLogicalWrapper(exportedFunc, logicalName);
    }
    return success();
}

static void rewritePeerReferences(ModuleOp jobModule, StringRef logicalName, StringRef peerSymbolName)
{
    jobModule.walk([&jobModule, &logicalName, &peerSymbolName](pto::ImportReservedBufferOp importOp) {
        const bool matchesLogicalName = importOp.getPeerFuncAttr().getValue() == logicalName;
        if (matchesLogicalName) {
            importOp.setPeerFuncAttr(FlatSymbolRefAttr::get(jobModule.getContext(), peerSymbolName));
        }
    });
}

static LogicalResult importCrossChildPeerFunctions(ModuleOp outer, ModuleOp targetChild, ModuleOp jobModule)
{
    for (StringRef logicalName : collectImportedPeerNames(targetChild)) {
        const bool allowLogicalNameMatch = true;
        FailureOr<func::FuncOp> peerSource =
            findSiblingSourceFunction(outer, targetChild, logicalName, allowLogicalNameMatch, "peer_func reference");
        if (failed(peerSource)) {
            return failure();
        }
        if (!*peerSource) {
            targetChild.emitError(
                "mixed-backend child assembly does not yet support unresolved "
                "cross-child peer_func reference '@")
                << logicalName
                << "'; each import_reserved_buffer peer_func must resolve to one "
                   "sibling public func.func";
            return failure();
        }
        if (failed(verifyImportedPeerCloneContract(*peerSource, logicalName))) {
            return failure();
        }
        StringRef peerSymbolName = peerSource->getSymName();
        if (!findFunctionBySymbolName(jobModule, peerSymbolName)) {
            cloneFunctionIntoModule(jobModule, *peerSource, peerSymbolName, "private");
        }
        rewritePeerReferences(jobModule, logicalName, peerSymbolName);
    }
    return success();
}

static bool isControlEndpoint(Operation* op)
{
    return isa<pto::InitializeCtrlPipeOp>(op) ||
           (isa<pto::AicInitializePipeOp, pto::AivInitializePipeOp>(op) && op->hasAttr("ctrl"));
}

static void normalizeLocalPeerReferences(ModuleOp jobModule)
{
    jobModule.walk([&jobModule](Operation* op) {
        const bool usesPeer = isa<pto::ImportReservedBufferOp>(op) || isControlEndpoint(op);
        if (!usesPeer) {
            return;
        }
        auto peer = op->getAttrOfType<FlatSymbolRefAttr>("peer_func");
        if (!peer) {
            return;
        }
        StringRef peerRef = peer.getValue();
        func::FuncOp localPeer = findFunctionForPeerReference(jobModule, peerRef);
        const bool needsPeerRename = localPeer && localPeer.getSymName() != peerRef;
        if (needsPeerRename) {
            op->setAttr("peer_func", FlatSymbolRefAttr::get(jobModule.getContext(), localPeer.getSymName()));
        }
    });
}

static FailureOr<OwningOpRef<ModuleOp>> buildBackendChildCompileUnit(ModuleOp outer, ModuleOp targetChild)
{
    ModuleOp jobModule = ModuleOp::create(outer.getLoc());
    copyModuleAttrsToJobModule(outer, jobModule);
    copyModuleAttrsToJobModule(targetChild, jobModule);

    for (Operation& op : targetChild.getBodyRegion().front().getOperations()) {
        jobModule.push_back(op.clone());
    }
    if (failed(addCrossChildCalleeDeclarations(outer, targetChild, jobModule))) {
        return failure();
    }
    if (failed(addLogicalFunctionWrappers(targetChild, jobModule))) {
        return failure();
    }
    if (failed(importCrossChildPeerFunctions(outer, targetChild, jobModule))) {
        return failure();
    }
    normalizeLocalPeerReferences(jobModule);
    return OwningOpRef<ModuleOp>(jobModule);
}

static constexpr llvm::StringLiteral kEmptyHostStubSource = "#ifndef __global__\n#define __global__\n#endif\n\n"
                                                            "#ifndef __gm__\n#define __gm__\n#endif\n\n";

static std::string summarizeMixedChildModule(ModuleOp module)
{
    std::string summary;
    llvm::raw_string_ostream os(summary);

    if (auto backendAttr = module->getAttrOfType<StringAttr>("pto.backend")) {
        os << "backend=" << backendAttr.getValue() << " ";
    }
    if (auto kindAttr = module->getAttrOfType<StringAttr>("pto.kernel_kind")) {
        os << "kernel_kind=" << kindAttr.getValue() << " ";
    }

    SmallVector<std::string, mlir::pto::kValue4> exportedNames;
    for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
        auto visibility = funcOp->getAttrOfType<StringAttr>("sym_visibility");
        if (visibility && visibility.getValue() == "private") {
            continue;
        }
        if (funcOp.isExternal()) {
            continue;
        }
        exportedNames.push_back(funcOp.getSymName().str());
    }

    if (!exportedNames.empty()) {
        os << "exports=[";
        for (size_t i = 0; i < exportedNames.size(); ++i) {
            if (i != 0) {
                os << ", ";
            }
            os << exportedNames[i];
        }
        os << "]";
    } else {
        os << "exports=[]";
    }

    os.flush();
    return summary;
}

static void dumpFailedMixedChildCompileUnit(llvm::StringRef backendName, llvm::StringRef summary, ModuleOp module)
{
    llvm::errs() << "Error: mixed-backend child module compilation failed"
                 << " [" << backendName << "]";
    if (!summary.empty()) {
        llvm::errs() << " {" << summary << "}";
    }
    llvm::errs() << "\n";
    llvm::errs() << "// ----- failed mixed-backend child compile unit ----- //\n";
    module.print(llvm::errs());
    llvm::errs() << "\n";
}

static LogicalResult emitVPTOLLVMFatobj(
    const mlir::pto::PTOASCompileResult& jobResult, mlir::pto::PTOASContext& context, llvm::StringRef moduleId,
    llvm::StringRef outputPath);

// Device-object output mode (issue #1726): reuses the fatobj device
// pipeline but stops after the relocatable merge, skipping host-stub
// compilation and fatobj packaging.
static LogicalResult emitVPTOLLVMDeviceObject(
    const mlir::pto::PTOASCompileResult& jobResult, mlir::pto::PTOASContext& context, llvm::StringRef outputPath);

mlir::pto::PTOASContext::PTOASContext(DialectRegistry& registry, llvm::StringRef outputPath)
    : ownedMlirContext(std::make_unique<MLIRContext>(registry)),
      mlirContext(ownedMlirContext.get()),
      outputPath(outputPath.str())
{}

mlir::pto::PTOASContext::PTOASContext(MLIRContext* borrowedContext, llvm::StringRef outputPath)
    : mlirContext(borrowedContext), outputPath(outputPath.str())
{}

mlir::pto::PTOASContext::~PTOASContext() = default;

LogicalResult mlir::pto::PTOASContext::initializeEnvironment(bool requiresToolchain, llvm::raw_ostream& diagOS)
{
    if (requiresToolchain) {
        return initializeToolchain(diagOS);
    }
    return success();
}

void mlir::pto::PTOASContext::initializeMLIRContext() const
{
    // Be tolerant: ptobc decode may materialize ops from dialects that aren't
    // explicitly registered/loaded in this tool yet.
    mlirContext->allowUnregisteredDialects(true);
    mlir::pto::loadPTOASDialects(*mlirContext);
}

MLIRContext& mlir::pto::PTOASContext::getMLIRContext() const { return *mlirContext; }

void mlir::pto::PTOASContext::setArch(std::string value) { arch = std::move(value); }

llvm::StringRef mlir::pto::PTOASContext::getArch() const { return arch; }

void mlir::pto::PTOASContext::setBackendInfo(BackendInfo value) { backendInfo = std::move(value); }

const mlir::pto::BackendInfo& mlir::pto::PTOASContext::getBackendInfo() const { return backendInfo; }

void mlir::pto::PTOASContext::setVFSIMTSizeFixMode(VFSIMTSizeFixMode value) { vfsimtSizeFixMode = value; }

mlir::pto::VFSIMTSizeFixMode mlir::pto::PTOASContext::getVFSIMTSizeFixMode() const { return vfsimtSizeFixMode; }

void mlir::pto::PTOASContext::setBishengSchedulerMode(BishengSchedulerMode value) { schedulerMode = value; }

mlir::pto::BishengSchedulerMode mlir::pto::PTOASContext::getBishengSchedulerMode() const { return schedulerMode; }

llvm::StringRef mlir::pto::PTOASContext::getOutputPath() const { return outputPath; }

std::string mlir::pto::PTOASContext::allocModuleId() const
{
    static size_t nextModuleId = 0;
    return "ptoas_module_" + std::to_string(nextModuleId++);
}

LogicalResult mlir::pto::PTOASContext::initializeToolchain(llvm::raw_ostream& diagOS)
{
    if (toolchain) {
        return success();
    }
    std::optional<mlir::pto::CANNToolchain> discovered = mlir::pto::CANNToolchain::create(diagOS);
    if (!discovered) {
        return failure();
    }
    std::optional<CANNVersion> parsedVersion = parseCANNVersion(discovered->cannVersionString);
    if (!parsedVersion) {
        diagOS << "Warning: unable to parse CANN version: " << discovered->cannVersionString
               << "; defaulting detected version to 9.0.0.\n";
        parsedVersion = kDefaultCANNVersion;
    }
    discovered->cannVersion = *parsedVersion;
    cannVersion = *parsedVersion;
    toolchain = std::move(*discovered);
    return success();
}

const mlir::pto::CANNToolchain* mlir::pto::PTOASContext::getToolchain(llvm::raw_ostream& diagOS) const
{
    if (!toolchain) {
        diagOS << "Error: CANN toolchain is required but was not initialized.\n";
        return nullptr;
    }
    return &*toolchain;
}

mlir::pto::CANNVersion mlir::pto::PTOASContext::getCANNVersionOrDefault() const { return cannVersion; }

mlir::pto::TempFileRegistry& mlir::pto::PTOASContext::getTempFiles() { return tempFiles; }

LogicalResult mlir::pto::PTOASContext::createTempPath(llvm::StringRef prefix, llvm::StringRef suffix, std::string& path)
{
    return tempFiles.create(prefix, suffix, path, llvm::errs());
}

static bool hasPTOEntry(ModuleOp module)
{
    bool found = false;
    module.walk([&found](func::FuncOp func) {
        if (mlir::pto::isPTOEntryFunction(func)) {
            found = true;
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return found;
}

class EmitCBackendJob {
public:
    EmitCBackendJob(OwningOpRef<ModuleOp>& module, mlir::pto::PTOASCompileResult& result)
        : module(module), result(result)
    {}

    LogicalResult run(PTOASContext& context);

private:
    OwningOpRef<ModuleOp>& module;
    mlir::pto::PTOASCompileResult& result;
};

class VPTOBackendJob {
public:
    VPTOBackendJob(OwningOpRef<ModuleOp>& module, mlir::pto::PTOASCompileResult& result)
        : module(module), result(result)
    {}

    LogicalResult run(PTOASContext& context);

private:
    OwningOpRef<ModuleOp>& module;
    mlir::pto::PTOASCompileResult& result;
};

class BackendChildJob {
public:
    virtual ~BackendChildJob() = default;
    virtual LogicalResult run(PTOASContext& context) = 0;
};

class EmitCBackendChildJob final : public BackendChildJob {
public:
    EmitCBackendChildJob(OwningOpRef<ModuleOp>&& module, std::string summary, SmallVectorImpl<std::string>& fatobjPaths)
        : module(std::move(module)), summary(std::move(summary)), fatobjPaths(fatobjPaths)
    {}

    LogicalResult run(PTOASContext& context) override
    {
        ModuleOp op = module.get();
        op->setAttr("pto.backend", StringAttr::get(op.getContext(), "emitc"));

        mlir::pto::PTOASCompileResult jobResult;
        const bool emitVPTOHostStub = false;
        int compileResult =
            mlir::pto::compilePTOASModule(module, context, mlir::pto::PTOBackend::EmitC, jobResult, emitVPTOHostStub);
        if (compileResult != 0) {
            dumpFailedMixedChildCompileUnit("emitc", summary, op);
            return failure();
        }
        if (jobResult.kind != mlir::pto::PTOASCompileResultKind::Text) {
            llvm::errs() << "Error: EmitC backend child job produced non-text "
                            "output.\n";
            dumpFailedMixedChildCompileUnit("emitc", summary, op);
            return failure();
        }

        std::string fatobjPath;
        if (failed(context.createTempPath("ptoas-emitc-fatobj", ".o", fatobjPath))) {
            return failure();
        }
        const mlir::pto::CANNToolchain* toolchain = context.getToolchain(llvm::errs());
        if (!toolchain) {
            return failure();
        }
        LogicalResult emitResult = mlir::pto::emitFatobjCCE(
            jobResult.textOutput, fatobjPath, *toolchain, context.getTempFiles(), llvm::errs());
        if (failed(emitResult)) {
            dumpFailedMixedChildCompileUnit("emitc", summary, op);
            return failure();
        }

        fatobjPaths.push_back(std::move(fatobjPath));
        return success();
    }

private:
    OwningOpRef<ModuleOp> module;
    std::string summary;
    SmallVectorImpl<std::string>& fatobjPaths;
};

class VPTOBackendChildJob final : public BackendChildJob {
public:
    VPTOBackendChildJob(
        OwningOpRef<ModuleOp>&& module, std::string summary, std::string moduleId,
        SmallVectorImpl<std::string>& fatobjPaths)
        : module(std::move(module)),
          summary(std::move(summary)),
          moduleId(std::move(moduleId)),
          fatobjPaths(fatobjPaths)
    {}

    LogicalResult run(PTOASContext& context) override
    {
        ModuleOp op = module.get();
        op->setAttr("pto.backend", StringAttr::get(op.getContext(), "vpto"));

        bool emitHostStub = hasPTOEntry(op);
        mlir::pto::PTOASCompileResult jobResult;
        if (mlir::pto::compilePTOASModule(module, context, mlir::pto::PTOBackend::VPTO, jobResult, emitHostStub) != 0) {
            dumpFailedMixedChildCompileUnit("vpto", summary, op);
            return failure();
        }
        if (jobResult.kind != mlir::pto::PTOASCompileResultKind::VPTOObject) {
            llvm::errs() << "Error: VPTO backend child job produced non-object "
                            "output.\n";
            dumpFailedMixedChildCompileUnit("vpto", summary, op);
            return failure();
        }

        std::string fatobjPath;
        if (failed(context.createTempPath("ptoas-vpto-fatobj", ".o", fatobjPath))) {
            return failure();
        }

        if (failed(emitVPTOLLVMFatobj(jobResult, context, moduleId, fatobjPath))) {
            dumpFailedMixedChildCompileUnit("vpto", summary, op);
            return failure();
        }

        fatobjPaths.push_back(std::move(fatobjPath));
        return success();
    }

private:
    OwningOpRef<ModuleOp> module;
    std::string summary;
    std::string moduleId;
    SmallVectorImpl<std::string>& fatobjPaths;
};

class FatobjLinkJob {
public:
    explicit FatobjLinkJob(ArrayRef<std::string> fatobjPaths) : fatobjPaths(fatobjPaths) {}

    LogicalResult run(PTOASContext& context)
    {
        if (fatobjPaths.size() < mlir::pto::kValue2) {
            llvm::errs() << "Error: mixed backend link requires at least two fatobjs.\n";
            return failure();
        }

        std::string stderrPath;
        if (failed(context.createTempPath("ptoas-fatobj", ".log", stderrPath))) {
            return failure();
        }
        const mlir::pto::CANNToolchain* toolchain = context.getToolchain(llvm::errs());
        if (!toolchain) {
            return failure();
        }
        return mlir::pto::linkFatobjs(fatobjPaths, context.getOutputPath(), *toolchain, stderrPath, llvm::errs());
    }

private:
    ArrayRef<std::string> fatobjPaths;
};

// PTODSL emits a backend-partitioned outer container even when there is only
// one child module.  For object compilation, the actual compile unit is the
// normalized child job module with outer attributes/imports folded in.
// Keep user-visible IR output modes on the original container so dump flags
// still reflect the input module structure the user asked to inspect.
// On success returns the compile unit (either the original module or the
// folded child stored in singleChildJobModule), tagged with `backendName`.
static FailureOr<OwningOpRef<ModuleOp>*> resolveBackendCompileUnit(
    OwningOpRef<ModuleOp>& module, OwningOpRef<ModuleOp>& singleChildJobModule, llvm::StringRef backendName)
{
    OwningOpRef<ModuleOp>* compileUnit = &module;
    ModuleOp op = module.get();
    op->setAttr("pto.backend", StringAttr::get(op.getContext(), backendName));

    SmallVector<ModuleOp, mlir::pto::kValue4> children(op.getOps<ModuleOp>());
    if (!isUserVisibleIROutputRequested() && children.size() == 1 && isBackendPartitionedContainer(op)) {
        FailureOr<OwningOpRef<ModuleOp>> jobModuleOr = buildBackendChildCompileUnit(op, children.front());
        if (failed(jobModuleOr)) {
            return failure();
        }
        singleChildJobModule = std::move(*jobModuleOr);
        singleChildJobModule.get()->setAttr(
            "pto.backend", StringAttr::get(singleChildJobModule.get()->getContext(), backendName));
        compileUnit = &singleChildJobModule;
    }
    return compileUnit;
}

LogicalResult EmitCBackendJob::run(PTOASContext& context)
{
    OwningOpRef<ModuleOp> singleChildJobModule;
    FailureOr<OwningOpRef<ModuleOp>*> compileUnitOr = resolveBackendCompileUnit(module, singleChildJobModule, "emitc");
    if (failed(compileUnitOr)) {
        return failure();
    }
    OwningOpRef<ModuleOp>* compileUnit = *compileUnitOr;

    const bool emitVPTOHostStub = false;
    int compileResult =
        mlir::pto::compilePTOASModule(*compileUnit, context, mlir::pto::PTOBackend::EmitC, result, emitVPTOHostStub);
    if (compileResult != 0) {
        return failure();
    }
    if (result.kind != mlir::pto::PTOASCompileResultKind::Text) {
        llvm::errs() << "Error: EmitC backend job produced non-text output.\n";
        return failure();
    }
    return success();
}

// Emits the VPTO object output for a finished compile result: the merged
// relocatable device object when --emit-vpto-device-object is requested,
// the default host fatobj otherwise.
static LogicalResult emitVPTOObjectOutput(const mlir::pto::PTOASCompileResult& jobResult, PTOASContext& context)
{
    const std::string moduleId = context.allocModuleId();
    if (mlir::pto::emitVPTODeviceObject) {
        return emitVPTOLLVMDeviceObject(jobResult, context, context.getOutputPath());
    }
    return emitVPTOLLVMFatobj(jobResult, context, moduleId, context.getOutputPath());
}

LogicalResult VPTOBackendJob::run(PTOASContext& context)
{
    OwningOpRef<ModuleOp> singleChildJobModule;
    FailureOr<OwningOpRef<ModuleOp>*> compileUnitOr = resolveBackendCompileUnit(module, singleChildJobModule, "vpto");
    if (failed(compileUnitOr)) {
        return failure();
    }
    OwningOpRef<ModuleOp>* compileUnit = *compileUnitOr;
    ModuleOp op = compileUnit->get();

    // Device-object mode never packages a host stub (issue #1726), so the stub
    // source is not collected either.
    bool emitHostStub = hasPTOEntry(op) && !mlir::pto::emitVPTODeviceObject;
    if (mlir::pto::compilePTOASModule(*compileUnit, context, mlir::pto::PTOBackend::VPTO, result, emitHostStub) != 0) {
        return failure();
    }
    if (result.kind == mlir::pto::PTOASCompileResultKind::Text) {
        return success();
    }
    if (result.kind != mlir::pto::PTOASCompileResultKind::VPTOObject) {
        llvm::errs() << "Error: VPTO backend job produced non-VPTO output.\n";
        return failure();
    }

    if (context.getOutputPath().empty() || context.getOutputPath() == "-") {
        llvm::errs() << "Error: object output requires an explicit file path "
                        "passed with -o.\n";
        return failure();
    }

    if (failed(emitVPTOObjectOutput(result, context))) {
        return failure();
    }

    result.reset();
    result.kind = mlir::pto::PTOASCompileResultKind::MixedObject;
    return success();
}

static LogicalResult emitVPTOLLVMFatobj(
    const mlir::pto::PTOASCompileResult& jobResult, PTOASContext& context, llvm::StringRef moduleId,
    llvm::StringRef outputPath)
{
    llvm::StringRef stubSource = kEmptyHostStubSource;
    if (!jobResult.vptoStubSource.empty()) {
        stubSource = jobResult.vptoStubSource;
    }

    const mlir::pto::CANNToolchain* toolchain = context.getToolchain(llvm::errs());
    if (!toolchain) {
        return failure();
    }
    LogicalResult emitResult = mlir::pto::emitFatobjLLVM(
        jobResult.vptoCubeModule.module.get(), jobResult.vptoVectorModule.module.get(), stubSource, outputPath,
        moduleId, *toolchain, context.getTempFiles(), context.getVFSIMTSizeFixMode(), llvm::errs(),
        context.getBishengSchedulerMode(), jobResult.vptoBridgeWrappers, jobResult.vptoPrintMode);
    if (failed(emitResult)) {
        return failure();
    }
    return success();
}

static LogicalResult emitVPTOLLVMDeviceObject(
    const mlir::pto::PTOASCompileResult& jobResult, PTOASContext& context, llvm::StringRef outputPath)
{
    const mlir::pto::CANNToolchain* toolchain = context.getToolchain(llvm::errs());
    if (!toolchain) {
        return failure();
    }
    LogicalResult emitResult = mlir::pto::emitVPTODeviceObjectsLLVM(
        jobResult.vptoCubeModule.module.get(), jobResult.vptoVectorModule.module.get(), outputPath, *toolchain,
        context.getTempFiles(), context.getVFSIMTSizeFixMode(), llvm::errs(), context.getBishengSchedulerMode(),
        jobResult.vptoBridgeWrappers, jobResult.vptoPrintMode);
    if (failed(emitResult)) {
        return failure();
    }
    return success();
}

static LogicalResult appendBackendChildJob(
    ModuleOp module, ModuleOp child, mlir::pto::PTOBackend defaultBackend, bool cliBackendOverride,
    PTOASContext& context, SmallVectorImpl<std::string>& fatobjPaths,
    SmallVectorImpl<std::unique_ptr<BackendChildJob>>& backendJobs)
{
    std::optional<mlir::pto::PTOBackend> childBackend;
    if (failed(parseDriverBackendAttr(child.getOperation(), childBackend))) {
        return failure();
    }

    FailureOr<OwningOpRef<ModuleOp>> jobModuleOr = buildBackendChildCompileUnit(module, child);
    if (failed(jobModuleOr)) {
        return failure();
    }
    OwningOpRef<ModuleOp> jobModule = std::move(*jobModuleOr);
    if (llvm::sys::Process::GetEnv("PTOAS_DEBUG_CHILD_UNIT")) {
        llvm::errs() << "// ----- child compile unit ----- //\n";
        jobModule->print(llvm::errs());
        llvm::errs() << "\n";
    }

    std::string summary = summarizeMixedChildModule(jobModule.get());
    mlir::pto::PTOBackend effectiveBackend =
        cliBackendOverride ? defaultBackend : childBackend.value_or(defaultBackend);
    if (effectiveBackend == mlir::pto::PTOBackend::VPTO) {
        backendJobs.push_back(
            std::make_unique<VPTOBackendChildJob>(
                std::move(jobModule), std::move(summary), context.allocModuleId(), fatobjPaths));
    } else {
        backendJobs.push_back(
            std::make_unique<EmitCBackendChildJob>(std::move(jobModule), std::move(summary), fatobjPaths));
    }
    return success();
}

// PTOAS driver job topology: one .pto input feeds EmitC and VPTO jobs, plus
// per-child backend jobs in mixed assemblies; child jobs produce fatobj pieces
// that the fatobj link job merges into the final artifact.
// +----------------------------------------------------------+
// |                        .pto                              |
// +----------------------------------------------------------+
// +-------------+ +------------+ +------------+ +------------+
// | EmitC job   | | VPTO job   | | EmitC      | | VPTO       |
// |             | |            | | child job  | | child job  |
// |             | |            | +------------+ +------------+
// |             | |            | +---------------------------+
// |             | |            | | Fatobj link job           |
// +-------------+ +------------+ +---------------------------+
// +-------------+ +------------------------------------------+
// | C++ source  | |                fatobj                    |
// +-------------+ +------------------------------------------+
static LogicalResult collectChildJobs(
    ModuleOp module, mlir::pto::PTOBackend defaultBackend, bool cliBackendOverride, PTOASContext& context,
    SmallVectorImpl<std::string>& fatobjPaths, SmallVectorImpl<std::unique_ptr<BackendChildJob>>& backendJobs)
{
    SmallVector<ModuleOp, mlir::pto::kValue4> children(module.getOps<ModuleOp>());
    for (ModuleOp child : children) {
        LogicalResult appendResult =
            appendBackendChildJob(module, child, defaultBackend, cliBackendOverride, context, fatobjPaths, backendJobs);
        if (failed(appendResult)) {
            return failure();
        }
    }
    return success();
}

static LogicalResult resolveSingleBackend(
    bool cliBackendSpecified, std::optional<mlir::pto::PTOBackend> moduleBackend, mlir::pto::PTOBackend defaultBackend,
    ModuleOp module, std::optional<mlir::pto::PTOBackend>& singleBackend)
{
    singleBackend = std::nullopt;
    if (cliBackendSpecified) {
        SmallVector<ModuleOp, mlir::pto::kValue4> children(module.getOps<ModuleOp>());
        if (!isUserVisibleIROutputRequested() && children.size() > 1 && isBackendPartitionedContainer(module)) {
            return success();
        }
        singleBackend = defaultBackend;
        return success();
    }
    if (moduleBackend) {
        singleBackend = *moduleBackend;
        return success();
    }

    SmallVector<ModuleOp, mlir::pto::kValue4> children(module.getOps<ModuleOp>());
    if (!isUserVisibleIROutputRequested() && children.size() > 1) {
        if (!isBackendPartitionedContainer(module)) {
            llvm::errs() << "Error: mixed pto.backend fatobj mode expects either a "
                            "single module or an outer module containing only child "
                            "modules; found non-module top-level ops alongside child "
                            "modules.\n";
            return failure();
        }
        return success();
    }

    std::optional<mlir::pto::PTOBackend> firstChildBackend;
    for (ModuleOp child : children) {
        std::optional<mlir::pto::PTOBackend> childBackend;
        if (failed(parseDriverBackendAttr(child.getOperation(), childBackend))) {
            return failure();
        }

        mlir::pto::PTOBackend effectiveChildBackend = childBackend.value_or(defaultBackend);
        if (!firstChildBackend) {
            firstChildBackend = effectiveChildBackend;
            continue;
        }
        if (*firstChildBackend != effectiveChildBackend) {
            return success();
        }
    }

    if (firstChildBackend) {
        singleBackend = *firstChildBackend;
    } else {
        singleBackend = defaultBackend;
    }
    return success();
}

// Validates the --emit-vpto-device-object output mode before any toolchain
// work or lowering runs: the mode rejects mixed pto.backend assemblies and
// non-VPTO backends, cannot be combined with the IR output flags, and needs
// an explicit output path. The job-side path check stays as a backstop for
// the default fatobj output.
static LogicalResult validateDeviceObjectMode(const mlir::pto::BackendInfo& backendInfo)
{
    if (!mlir::pto::emitVPTODeviceObject) {
        return success();
    }
    if (!backendInfo.singleBackend) {
        llvm::errs() << "Error: --emit-vpto-device-object does not support mixed "
                        "pto.backend assemblies; split the input or drop the "
                        "flag to get the default fatobj output.\n";
        return failure();
    }
    if (*backendInfo.singleBackend != mlir::pto::PTOBackend::VPTO) {
        llvm::errs() << "Error: --emit-vpto-device-object requires the VPTO "
                        "backend; pass --pto-backend=vpto (or mark the module "
                        "with the vpto backend attribute).\n";
        return failure();
    }
    if (mlir::pto::emitMlirIR || mlir::pto::emitVPTO || mlir::pto::emitVPTOLLVMDialect) {
        llvm::errs() << "Error: --emit-vpto-device-object cannot be combined with "
                        "the IR output flags --emit-pto-ir, --emit-vpto, or "
                        "--emit-vpto-llvm-ir.\n";
        return failure();
    }
    if (outputFilename.empty() || outputFilename == "-") {
        llvm::errs() << "Error: object output requires an explicit file path "
                        "passed with -o.\n";
        return failure();
    }
    return success();
}

// Mixed pto.backend fatobj mode: debug IR dumps are not supported and the
// fatobj link requires an explicit output path.
static LogicalResult validateMixedBackendOutput(llvm::StringRef outputFilename)
{
    if (mlir::pto::emitMlirIR || mlir::pto::emitVPTO || mlir::pto::emitVPTOLLVMDialect || mlir::pto::ptoPrintSeamIR ||
        !mlir::pto::ptoSeamIRFile.empty()) {
        llvm::errs() << "Error: mixed pto.backend fatobj mode does not support "
                        "debug IR output flags.\n";
        return failure();
    }
    if (outputFilename.empty() || outputFilename == "-") {
        llvm::errs() << "Error: mixed pto.backend fatobj mode requires an "
                        "explicit file path passed with -o.\n";
        return failure();
    }
    return success();
}

static LogicalResult validateControlPipeBackend(ModuleOp module, const mlir::pto::BackendInfo& backendInfo)
{
    if (backendInfo.singleBackend == mlir::pto::PTOBackend::EmitC) {
        return success();
    }
    // Separate jobs cannot share the event and SSBuffer plan, even with the same backend.
    auto control = module.walk([&backendInfo](Operation* op) {
        if (!isControlEndpoint(op)) {
            return WalkResult::advance();
        }
        if (backendInfo.singleBackend) {
            op->emitOpError("scalar control pipes require --pto-backend=emitc");
        } else {
            op->emitOpError("control pipes require one jointly planned compilation unit; "
                            "put both kernels in the same backend module");
        }
        return WalkResult::interrupt();
    });
    return failure(control.wasInterrupted());
}

static LogicalResult buildBackendInfo(ModuleOp module, bool cliBackendSpecified, mlir::pto::BackendInfo& backendInfo)
{
    backendInfo = mlir::pto::BackendInfo();
    backendInfo.cliBackendOverride = cliBackendSpecified;
    if (!parseDriverBackend(mlir::pto::ptoBackend, backendInfo.defaultBackend)) {
        llvm::errs() << "Error: invalid --pto-backend='" << mlir::pto::ptoBackend << "'. Expected 'emitc' or 'vpto'.\n";
        return failure();
    }

    std::optional<mlir::pto::PTOBackend> moduleBackend;
    if (!cliBackendSpecified) {
        if (failed(parseDriverBackendAttr(module.getOperation(), moduleBackend))) {
            return failure();
        }
    }

    LogicalResult resolveResult = resolveSingleBackend(
        cliBackendSpecified, moduleBackend, backendInfo.defaultBackend, module, backendInfo.singleBackend);
    if (failed(resolveResult)) {
        return failure();
    }

    if (failed(validateControlPipeBackend(module, backendInfo))) {
        return failure();
    }
    if (failed(validateDeviceObjectMode(backendInfo))) {
        return failure();
    }

    if (backendInfo.singleBackend) {
        backendInfo.requiresToolchain = *backendInfo.singleBackend == mlir::pto::PTOBackend::VPTO &&
                                        !mlir::pto::emitMlirIR && !mlir::pto::emitVPTO &&
                                        !mlir::pto::emitVPTOLLVMDialect;
        return success();
    }

    if (failed(validateMixedBackendOutput(outputFilename))) {
        return failure();
    }

    backendInfo.requiresToolchain = true;
    return success();
}

static LogicalResult runPTOASJobs(
    OwningOpRef<ModuleOp>& module, PTOASContext& context, mlir::pto::PTOASCompileResult& result)
{
    const mlir::pto::BackendInfo& backendInfo = context.getBackendInfo();
    if (backendInfo.singleBackend) {
        if (*backendInfo.singleBackend == mlir::pto::PTOBackend::EmitC) {
            EmitCBackendJob singleJob(module, result);
            return singleJob.run(context);
        }
        VPTOBackendJob singleJob(module, result);
        return singleJob.run(context);
    }

    SmallVector<std::unique_ptr<BackendChildJob>, mlir::pto::kValue4> backendJobs;
    SmallVector<std::string, mlir::pto::kValue4> fatobjPaths;
    LogicalResult collectResult = collectChildJobs(
        module.get(), backendInfo.defaultBackend, backendInfo.cliBackendOverride, context, fatobjPaths, backendJobs);
    if (failed(collectResult)) {
        return failure();
    }

    result.reset();
    result.kind = mlir::pto::PTOASCompileResultKind::MixedObject;

    for (size_t i = 0, e = backendJobs.size(); i < e; ++i) {
        if (failed(backendJobs[i]->run(context))) {
            return failure();
        }
    }

    FatobjLinkJob linkJob(fatobjPaths);
    if (failed(linkJob.run(context))) {
        return failure();
    }

    return success();
}

static LogicalResult writeTextOutput(llvm::StringRef output, llvm::StringRef outputPath)
{
    std::error_code ec;
    llvm::ToolOutputFile outputFile(outputPath, ec, llvm::sys::fs::OF_None);
    if (ec) {
        llvm::errs() << ec.message() << "\n";
        return failure();
    }
    outputFile.os() << output;
    outputFile.os().flush();
    outputFile.keep();
    return success();
}

struct DriverInvocationOptions {
    bool cliArchSpecified = false;
    bool cliBackendSpecified = false;
};

static FailureOr<DriverInvocationOptions> parseDriverInvocation(
    const std::vector<std::string>& args, DialectRegistry& registry, MLIRContext* borrowedContext)
{
    mlir::pto::registerPTOASPassesAndCLOptions();
    llvm::cl::SetVersionPrinter(printPTOASVersion);

    // The Python entry point may invoke the driver repeatedly in one process.
    // Restore every registered LLVM option to its declared default before
    // parsing the next invocation.
    llvm::cl::ResetAllOptionOccurrences();

    DriverInvocationOptions options;
    std::vector<const char*> argViews = toCommandLineViews(args);
    llvm::cl::ParseCommandLineOptions(static_cast<int>(argViews.size()), argViews.data(), "PTO Assembler (ptoas)\n");
    // Ask the parser what it actually consumed. A paired -mllvm/-Xbisheng steals
    // the following token even when that token looks like a ptoas option, so a raw
    // text scan would report "--pto-arch was given" while the value went to
    // bisheng -- and the driver would then force the default arch or backend.
    options.cliArchSpecified = mlir::pto::ptoTargetArch.getNumOccurrences() != 0;
    options.cliBackendSpecified = mlir::pto::ptoBackend.getNumOccurrences() != 0;
    bool newSchedulerOption = mlir::pto::bishengSchedulerMode.getNumOccurrences() != 0;
    bool oldSchedulerOption = mlir::pto::enableBishengVecMISched.getNumOccurrences() != 0;
    if (newSchedulerOption && oldSchedulerOption) {
        llvm::errs() << "Error: --bisheng-vec-misched and "
                        "--enable-bisheng-vec-misched cannot be combined.\n";
        return failure();
    }
    if (mlir::pto::ptoTargetArch != "tcore") {
        mlir::pto::registerPTOASDialects(registry);
        if (borrowedContext) {
            borrowedContext->appendDialectRegistry(registry);
        }
    }
    return options;
}

static std::unique_ptr<PTOASContext> createDriverContext(
    DialectRegistry& registry, MLIRContext* borrowedContext, const DriverInvocationOptions&)
{
    std::unique_ptr<PTOASContext> context;
    if (borrowedContext) {
        context = std::make_unique<PTOASContext>(borrowedContext, outputFilename);
    } else {
        context = std::make_unique<PTOASContext>(registry, outputFilename);
    }
    auto mode = mlir::pto::bishengSchedulerMode.getValue();
    bool explicitLegacy = mlir::pto::enableBishengVecMISched.getNumOccurrences() != 0;
    if (explicitLegacy) {
        mode = mlir::pto::enableBishengVecMISched ? mlir::pto::BishengSchedulerMode::On :
                                                    mlir::pto::BishengSchedulerMode::Off;
    }
    context->setBishengSchedulerMode(mode);
    context->setVFSIMTSizeFixMode(mlir::pto::vptoFixVFSIMTSize);
    context->initializeMLIRContext();
    return context;
}

static OwningOpRef<ModuleOp> loadDriverModule(PTOASContext& context, bool cliArchSpecified)
{
    std::unique_ptr<llvm::MemoryBuffer> inputBuffer = readInputBuffer();
    if (!inputBuffer) {
        return {};
    }
    std::string arch;
    OwningOpRef<ModuleOp> module =
        loadInputModule(std::move(inputBuffer), context.getMLIRContext(), cliArchSpecified, arch);
    if (!module) {
        return {};
    }
    // Validate the complete peer container before backend option diagnostics
    // or child-job extraction, while all peer function bodies are stable.
    if (failed(mlir::pto::verifyFrontendPeerContracts(*module))) {
        return {};
    }
    context.setArch(std::move(arch));
    return module;
}

// Extra Bisheng arguments have four sources and one canonical form: the authored
// pto.bisheng_args attribute and the three command-line spellings. They are
// merged -- attribute first, CLI spellings in command-line order -- rendered back
// into the pto.bisheng_args attribute as the single representation, and handed to
// object emission as the one list every device argv appends. The tokens are
// forwarded verbatim: the only rejection is an empty one, applied to the merged
// list, so no source is told apart by its diagnostic.
//
// -mllvm and -Xbisheng are paired: the operand is the next token, as with
// clang's -Xclang. -mllvm forwards the pair, because bisheng (like clang)
// spells its LLVM codegen options that way and ptoas already emits that pairing
// internally; -Xbisheng forwards the operand alone.
static llvm::cl::list<std::string> mllvmBishengArgs(
    "mllvm",
    llvm::cl::desc(
        "Forward the next token to the LLVM codegen option parser of the "
        "Bisheng device compile, as bisheng's own -mllvm pairing (most common "
        "spelling); repeatable and mixable with -Xbisheng and --bisheng-arg. "
        "Use -Xbisheng for bisheng driver options, which -mllvm rejects"),
    llvm::cl::value_desc("codegen-option"), llvm::cl::ZeroOrMore);

static llvm::cl::list<std::string> xBishengArgs(
    "Xbisheng",
    llvm::cl::desc(
        "Forward the next bisheng driver option to the device compile, "
        "following clang's -Xclang convention; repeatable and mixable with "
        "-mllvm and --bisheng-arg. Use -mllvm for LLVM codegen options"),
    llvm::cl::value_desc("driver-option"), llvm::cl::ZeroOrMore);

static llvm::cl::list<std::string> bishengArgAlias(
    "bisheng-arg",
    llvm::cl::desc(
        "Explicit long alias of -mllvm/-Xbisheng: forward one Bisheng argument "
        "per occurrence, e.g. --bisheng-arg=--cce-disable-vf-stack-reserved-ubuf"),
    llvm::cl::value_desc("bisheng-arg"), llvm::cl::ZeroOrMore);

namespace {
// One source, already rendered into the canonical token list, with the argv
// index cl recorded for it so sources can be merged in command-line order.
struct BishengArgSource {
    unsigned position = 0;
    std::vector<std::string> tokens;
};

static FailureOr<std::vector<std::string>> getModuleBishengArgs(ModuleOp module, StringRef attrName)
{
    std::vector<std::string> tokens;
    Attribute attribute = module->getAttr(attrName);
    if (!attribute) {
        return tokens;
    }
    auto values = dyn_cast<ArrayAttr>(attribute);
    if (!values) {
        llvm::errs() << "Error: " << attrName
                     << " must be an array of strings, for example "
                        "[\"--cce-disable-vf-stack-reserved-ubuf\"] or "
                        "[\"-mllvm\", \"-cce-vf-stack-size=0\"].\n";
        return failure();
    }
    tokens.reserve(values.size());
    for (unsigned index = 0; index < values.size(); ++index) {
        auto text = dyn_cast<StringAttr>(values[index]);
        if (!text) {
            llvm::errs() << "Error: " << attrName << " element " << index
                         << " is not a string; every entry must be a string.\n";
            return failure();
        }
        tokens.push_back(text.getValue().str());
    }
    return tokens;
}

static void appendCommandLineBishengArgs(std::vector<std::string>& merged)
{
    std::vector<BishengArgSource> sources;
    auto collect = [&sources](llvm::cl::list<std::string>& list, bool forwardPair) {
        for (unsigned index = 0; index < list.size(); ++index) {
            BishengArgSource source;
            source.position = list.getPosition(index);
            if (forwardPair) {
                source.tokens.emplace_back("-mllvm");
            }
            source.tokens.push_back(list[index]);
            sources.push_back(std::move(source));
        }
    };
    collect(mllvmBishengArgs, true);
    collect(xBishengArgs, false);
    collect(bishengArgAlias, false);
    llvm::sort(
        sources, [](const BishengArgSource& lhs, const BishengArgSource& rhs) { return lhs.position < rhs.position; });
    for (const BishengArgSource& source : sources) {
        merged.insert(merged.end(), source.tokens.begin(), source.tokens.end());
    }
}

static LogicalResult validateBishengArgs(ArrayRef<std::string> tokens)
{
    if (llvm::any_of(tokens, [](const std::string& token) { return token.empty(); })) {
        llvm::errs() << "Error: a forwarded Bisheng argument is empty; drop the "
                        "occurrence or pass a non-empty token.\n";
        return failure();
    }
    return success();
}

static void printBishengArgs(StringRef attrName, ArrayRef<std::string> merged)
{
    llvm::errs() << "// ----- " << attrName << " ----- //\n" << attrName << " = [";
    for (size_t index = 0; index < merged.size(); ++index) {
        if (index != 0) {
            llvm::errs() << ", ";
        }
        llvm::errs() << "\"";
        for (char value : merged[index]) {
            if (value == '"' || value == '\\') {
                llvm::errs() << '\\' << value;
            } else if (static_cast<unsigned char>(value) < 0x20) {
                llvm::errs() << llvm::format_hex_no_prefix(static_cast<unsigned char>(value), mlir::pto::kValue2);
            } else {
                llvm::errs() << value;
            }
        }
        llvm::errs() << "\"";
    }
    llvm::errs() << "]\n";
}

static void setCanonicalBishengArgs(ModuleOp module, StringRef attrName, ArrayRef<std::string> merged)
{
    if (merged.empty()) {
        return;
    }
    MLIRContext* context = module->getContext();
    llvm::SmallVector<Attribute, mlir::pto::kValue8> tokens;
    for (const std::string& token : merged) {
        tokens.push_back(StringAttr::get(context, token));
    }
    module->setAttr(attrName, ArrayAttr::get(context, tokens));
    if (llvm::sys::Process::GetEnv("PTOAS_DEBUG_BISHENG_ARGS")) {
        printBishengArgs(attrName, merged);
    }
}
} // namespace

static FailureOr<std::vector<std::string>> mergeBishengArgs(ModuleOp module)
{
    constexpr llvm::StringLiteral kAttrName = "pto.bisheng_args";
    std::vector<std::string> merged;
    // Clear first: a failing early return must not leave the previous invocation's
    // list installed for a direct library compile to pick up.
    mlir::pto::setBishengArgs({});

    // An authored attribute on a nested module would land on a compile unit no
    // device argv is built from, so that is an error rather than a silent no-op.
    bool nestedDeclaration = false;
    module->walk([&](ModuleOp nested) {
        if (nested != module && nested->hasAttr(kAttrName)) {
            nestedDeclaration = true;
        }
    });
    if (nestedDeclaration) {
        llvm::errs() << "Error: " << kAttrName
                     << " is only honored on the top-level module; move it to the "
                        "outer module.\n";
        return failure();
    }

    auto moduleArgs = getModuleBishengArgs(module, kAttrName);
    if (failed(moduleArgs)) {
        return failure();
    }
    merged = std::move(*moduleArgs);

    appendCommandLineBishengArgs(merged);

    // An empty token forwards nothing, so it is a quoting accident rather than a
    // request; that is the only thing rejected here. Everything else is passed to
    // bisheng verbatim, including options PTOAS also sets: those lose to ours
    // because our value comes later. What PTOAS controls is POSITION and its own
    // fixed tail, not the shape of the forwarded tokens: a repeated option loses to
    // ours, while a BARE operand-taking token consumes the next token of that tail,
    // which is the user's own doing (ObjectEmission.cpp spells out both cases).
    if (failed(validateBishengArgs(merged))) {
        return failure();
    }

    // 3. Canonical form: the merged list becomes pto.bisheng_args, so the state is
    //    one representation whether the user authored it or not.
    setCanonicalBishengArgs(module, kAttrName, merged);

    // 4. One consumer: object emission appends exactly this list, through one
    //    helper, at four call sites (three live device translation units plus the
    //    untested public emitc device-object helper).
    mlir::pto::setBishengArgs(merged);

    // 5. A compilation input, not part of the emitted IR: removed before any
    //    backend runs, so no artifact (LLVM IR, translated C++, fatobj) can carry
    //    it. The canonical list above is what every emitter uses.
    module->removeAttr(kAttrName);
    return merged;
}

static LogicalResult configureDriverBackend(PTOASContext& context, ModuleOp module, bool cliBackendSpecified)
{
    mlir::pto::BackendInfo backendInfo;
    if (failed(buildBackendInfo(module, cliBackendSpecified, backendInfo))) {
        return failure();
    }
    context.setBackendInfo(std::move(backendInfo));
    (void)context.initializeEnvironment(context.getBackendInfo().requiresToolchain, llvm::errs());
    return success();
}

static int finishDriverResult(const mlir::pto::PTOASCompileResult& result, llvm::StringRef outputPath)
{
    if (result.kind == mlir::pto::PTOASCompileResultKind::Text) {
        return failed(writeTextOutput(result.textOutput, outputPath));
    }
    if (result.kind == mlir::pto::PTOASCompileResultKind::MixedObject) {
        return 0;
    }

    llvm::errs() << "Error: unsupported ptoas compile result.\n";
    return 1;
}

// Install LLVM's crash backtrace handler once per process. ptoas ships as a
// library loaded from Python (the `ptoas` CLI is a wrapper around the `_core`
// extension), so a fatal signal otherwise surfaces as a bare "signal 11 (no
// diagnostic output)" with no native backtrace -- see issue #1640, an
// intermittent segfault in A5 cube/vector lowering with unreadable cores and
// no reproducer. Printing a symbolized backtrace plus the pretty stack trace
// (the pass/operation in flight) before the process dies turns such a crash
// into a capturable one. The handler only prints ahead of an already-fatal
// signal and re-raises, so it does not alter successful compiles. Embedders
// that manage their own signal handling can opt out with
// PTOAS_DISABLE_CRASH_HANDLER set to a non-empty value other than "0".
static void installCrashBacktraceHandlerOnce()
{
    static std::once_flag flag;
    std::call_once(flag, [] {
        if (std::optional<std::string> disabled = llvm::sys::Process::GetEnv("PTOAS_DISABLE_CRASH_HANDLER");
            disabled && !disabled->empty() && *disabled != "0") {
            return;
        }
        llvm::EnablePrettyStackTrace();
        // The real argv0 is the Python interpreter; pass a stable tool label and
        // let LLVM fall back to /proc/self/exe and the loaded modules in
        // /proc/self/maps for symbolization.
        llvm::sys::PrintStackTraceOnErrorSignal("ptoas");
    });
}

// MLIR drops warnings when no diagnostic handler is installed. Keep pass
// warnings visible to CLI users while leaving error formatting unchanged.
static LogicalResult printPTOASWarningDiagnostic(Diagnostic& diagnostic)
{
    if (diagnostic.getSeverity() != DiagnosticSeverity::Warning) {
        return failure();
    }
    llvm::raw_ostream& os = llvm::errs();
    Location location = diagnostic.getLocation();
    if (!isa<UnknownLoc>(location)) {
        os << location << ": ";
    }
    os << "warning: " << diagnostic << '\n';
    os.flush();
    return success();
}

// TCore text compilation owns a separate context even when the CLI supplies a
// Python-owned context. No TCore bindings are installed into that context.
static int runTCoreDriver()
{
    if (mlir::pto::ptoBackend != "emitc" || mlir::pto::emitVPTO ||
        mlir::pto::emitVPTOLLVMDialect || mlir::pto::emitVPTODeviceObject) {
        llvm::errs() << "TCore requires --pto-backend=emitc\n";
        return 1;
    }
    DialectRegistry registry;
    registry.insert<mlir::pto::tcore::PTODialect, func::FuncDialect, arith::ArithDialect>();
    MLIRContext context(registry);
    auto buffer = readInputBuffer();
    if (!buffer) {
        return 1;
    }
    if (isPTOBCBuffer(buffer->getBuffer()) || buffer->getBuffer().starts_with("ML\xefR")) {
        llvm::errs() << "TCore currently accepts textual .pto input only; bytecode is unsupported\n";
        return 1;
    }
    llvm::SourceMgr source;
    source.AddNewSourceBuffer(std::move(buffer), llvm::SMLoc());
    auto module = parseSourceFile<ModuleOp>(source, &context);
    if (!module) {
        return 1;
    }
    std::string text;
    llvm::raw_string_ostream output(text);
    if (mlir::pto::emitMlirIR) {
        mlir::pto::tcore::TCoreTileRoleAnalysis roles;
        if (failed(roles.verify(*module))) {
            return 1;
        }
        module->print(output);
        output << "\n";
    } else if (failed(mlir::pto::tcore::emitCpp(*module, output))) {
        return 1;
    }
    output.flush();
    std::error_code ec;
    llvm::ToolOutputFile file(outputFilename, ec, llvm::sys::fs::OF_None);
    if (ec) {
        llvm::errs() << ec.message() << "\n";
        return 1;
    }
    file.os() << text;
    file.keep();
    return 0;
}

static int runPTOASDriver(const std::vector<std::string>& args, MLIRContext* borrowedContext = nullptr)
{
    installCrashBacktraceHandlerOnce();
    DialectRegistry registry;
    FailureOr<DriverInvocationOptions> options = parseDriverInvocation(args, registry, borrowedContext);
    if (failed(options)) {
        return 1;
    }
    if (mlir::pto::ptoTargetArch == "tcore") {
        return runTCoreDriver();
    }
    std::unique_ptr<PTOASContext> context = createDriverContext(registry, borrowedContext, *options);
    ScopedDiagnosticHandler warningHandler(&context->getMLIRContext(), printPTOASWarningDiagnostic);
    OwningOpRef<ModuleOp> module = loadDriverModule(*context, options->cliArchSpecified);
    if (!module) {
        return 1;
    }
    FailureOr<std::vector<std::string>> bishengArgs = mergeBishengArgs(module.get());
    if (failed(bishengArgs) || failed(configureDriverBackend(*context, module.get(), options->cliBackendSpecified))) {
        return 1;
    }
    mlir::pto::PTOASCompileResult result;
    if (failed(runPTOASJobs(module, *context, result))) {
        return 1;
    }
    // Requested device flags that never got used are worse than a complaint: text
    // modes emit source or IR for the user to compile, so no Bisheng device
    // compile ran. Worded for the effective arguments, not for one source, so it
    // is correct for a CLI spelling too.
    if (result.kind == mlir::pto::PTOASCompileResultKind::Text && !bishengArgs->empty()) {
        llvm::errs() << "Warning: the requested Bisheng pass-through arguments "
                        "(-mllvm / -Xbisheng / --bisheng-arg / pto.bisheng_args) "
                        "were not used: this invocation emitted text, not an "
                        "object, so no Bisheng device compile ran. They apply only "
                        "when ptoas runs that compile itself (--pto-backend=vpto, "
                        "or a mixed fatobj with -o <file>.o); otherwise pass the "
                        "same options to Bisheng directly.\n";
    }
    return finishDriverResult(result, context->getOutputPath());
}

int mlir::pto::runPTOAS(int argc, char** argv) { return runPTOASDriver(std::vector<std::string>(argv, argv + argc)); }

int mlir::pto::runPTOAS(int argc, char** argv, MLIRContext& borrowedContext)
{
    return runPTOASDriver(std::vector<std::string>(argv, argv + argc), &borrowedContext);
}

int mlir::pto::runPTOAS(const std::vector<std::string>& args, MLIRContext& borrowedContext)
{
    return runPTOASDriver(args, &borrowedContext);
}
