// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTOToEmitCEmitters.h"
#include "PTO/IR/Ccu.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::pto;

namespace {
// The extractor consumes a restricted C++ grammar. Emit the verified straight-
// line body before the generic inliner, CSE and synchronization passes can
// erase a stage boundary or turn the terminal call into a return of a variable.
class CcuFusion {
    PTOToEmitCTypeConverter converter;
    llvm::DenseMap<Value, std::string> names;
    llvm::raw_ostream& out;

    std::string parameter(Type type)
    {
        if (isa<PtrType>(type)) {
            return "Signal&";
        }
        if (type.isInteger(32)) {
            return type.isUnsignedInteger() ? "uint32_t" : "int32_t";
        }
        auto converted = cast<emitc::OpaqueType>(converter.convertType(type));
        return (converted.getValue() + "&").str();
    }

    void emitStage(Operation& op, unsigned index, bool last)
    {
        out << "  ";
        if (op.getNumResults()) {
            if (last) {
                out << "return ";
            } else {
                std::string event = "stage" + std::to_string(index);
                names[op.getResult(0)] = event;
                out << "auto " << event << " = ";
            }
        }
        out << op.getName().getStringRef().drop_front(StringRef("pto.comm.").size()).upper() << "<CollEngine::CCU>(";
        SmallVector<std::string> args;
        unsigned payload = isa<TPutAsyncNotifyOp>(op) ? 4 : 2;
        bool reverse = isa<TBroadcastOp, CommTScatterOp>(op);
        for (unsigned i = 0; i < payload; ++i) {
            args.push_back(names.lookup(op.getOperand(reverse ? 1 - i : i)));
        }
        if (auto root = op.getAttrOfType<IntegerAttr>("root")) {
            args.front() = "ccu::WithRoot<" + std::to_string(root.getInt()) + ">(" + args.front() + ")";
        }
        if (auto reduce = dyn_cast<TReduceOp>(op)) {
            args.push_back(reduceOpTok(reduce.getReduceOp()));
        } else if (isa<TPutAsyncNotifyOp, TNotifyOp>(op)) {
            args.push_back("NotifyOp::Set");
        } else if (auto wait = dyn_cast<TWaitOp>(op)) {
            args.push_back(waitCmpTok(wait.getCmp()));
        } else if (auto test = dyn_cast<TTestOp>(op)) {
            args.push_back(waitCmpTok(test.getCmp()));
        }
        args.push_back("ctx" + std::to_string(index));
        for (auto value : op.getOperands().drop_front(payload)) {
            args.push_back(names.lookup(value));
        }
        llvm::interleaveComma(args, out);
        out << ");\n";
    }

public:
    CcuFusion(MLIRContext* ctx, llvm::raw_ostream& os) : converter(ctx, PTOArch::A5), out(os) {}

    void emit(func::FuncOp fn)
    {
        names.clear();
        StringRef result = fn.getNumResults() == 0                  ? "void" :
                           fn.getResultTypes().front().isInteger(1) ? "bool" :
                                                                      "CcuEvent";
        out << "__ccu__ " << result << " " << fn.getName() << "(";
        llvm::interleaveComma(fn.getArguments(), out, [&](BlockArgument arg) {
            std::string name = "arg" + std::to_string(arg.getArgNumber());
            names[arg] = name;
            out << parameter(arg.getType()) << " " << name;
        });
        out << ") {\n";
        SmallVector<Operation*> stages;
        unsigned scratchId = 0;
        for (auto& op : fn.getBody().front().without_terminator()) {
            if (auto scratch = dyn_cast<ScratchLikeOp>(op)) {
                auto name = "tmp" + std::to_string(scratchId++);
                names[scratch.getScratch()] = name;
                out << "  auto " << name << " = ccu::ScratchLike(" << names.lookup(scratch.getGroup()) << "[0]);\n";
            } else if (auto at = dyn_cast<GroupAtOp>(op)) {
                names[at.getView()] = names.lookup(at.getGroup()) + "[" + names.lookup(at.getRank()) + "]";
            } else {
                stages.push_back(&op);
            }
        }
        for (size_t i = 0; i < stages.size(); ++i) {
            out << "  auto ctx" << i << " = ccu::GetContext();\n";
        }
        for (auto [index, stage] : llvm::enumerate(stages)) {
            emitStage(*stage, index, stage == stages.back());
        }
        out << "}\n";
    }
};

constexpr StringLiteral prelude = R"cpp(
#include <pto/comm/comm_types.hpp>
    using namespace pto::comm;

    __aicore__ inline void PtoCcuRequire(bool success)
    {
        if (!success) {
            trap();
        }
    }

    template <int Ranks>
    __aicore__ inline int32_t PtoCcuRoot(int32_t root)
    {
        if (root < 0 || root >= Ranks) {
            trap();
        }
        return root;
    }
)cpp";

// Keep this in sync with cpp_function_name in the PTO-ISA extractor.
std::string registrationName(StringRef name)
{
    SmallVector<StringRef> parts;
    name.split(parts, '_', -1, false);
    std::string result;
    for (StringRef part : parts) {
        result += llvm::toUpper(part.front());
        result += part.drop_front().str();
    }
    return result.empty() ? "Discovered" : result;
}

bool isCcuType(Type type) { return isa<CommGroupType, CcuEventType>(type); }

// Neither groups nor events can escape via an ordinary helper, a control
// flow result or a cast. Validate the AIV side before the inliner runs.
LogicalResult verifyAivUse(Operation* op, ModuleOp module)
{
    if (auto fn = dyn_cast<func::FuncOp>(op)) {
        if (!fn->hasAttr("pto.ccu") &&
            (llvm::any_of(fn.getArgumentTypes(), isCcuType) || llvm::any_of(fn.getResultTypes(), isCcuType))) {
            return fn.emitOpError("CCU types allowed only in pto.ccu signatures");
        }
        return success();
    }
    if ((!llvm::any_of(op->getOperandTypes(), isCcuType) && !llvm::any_of(op->getResultTypes(), isCcuType)) ||
        inCcuFunction(op)) {
        return success();
    }
    if (auto make = dyn_cast<MakeGroupOp>(op)) {
        if (make.getGroup().use_empty()) {
            return op->emitOpError("unused CCU group");
        }
        return success();
    }
    if (auto call = dyn_cast<func::CallOp>(op)) {
        auto target = module.lookupSymbol<func::FuncOp>(call.getCallee());
        if (target && target->hasAttr("pto.ccu")) {
            return success();
        }
    } else if (auto wait = dyn_cast<WaitAsyncEventOp>(op)) {
        if (wait.getEvent().getDefiningOp<func::CallOp>()) {
            return success();
        }
    }
    return op->emitOpError("CCU group or event escaped its direct call and wait");
}

LogicalResult collectCcuPrograms(ModuleOp module, SmallVectorImpl<func::FuncOp>& programs)
{
    llvm::StringSet<> registrations;
    auto walk = module.walk([&](Operation* op) {
        if (op->hasAttr("pto.ccu_decl") || op->hasAttr("pto.ccu_call") || op->hasAttr("pto.ccu_sync")) {
            op->emitError("reserved CCU lowering attribute");
            return WalkResult::interrupt();
        }
        if (auto fn = dyn_cast<func::FuncOp>(op); fn && fn->hasAttr("pto.ccu")) {
            if (!registrations.insert(registrationName(fn.getName())).second) {
                fn.emitOpError("duplicate CCU registration name");
                return WalkResult::interrupt();
            }
            programs.push_back(fn);
        }
        if (failed(verifyAivUse(op, module))) {
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    if (walk.wasInterrupted()) {
        return failure();
    }
    return success();
}

LogicalResult collectCcuCalls(
    ModuleOp module, ArrayRef<func::FuncOp> programs, bool a5EmitC, SmallVectorImpl<func::CallOp>& calls)
{
    func::FuncOp entry;
    for (auto fn : programs) {
        if (!a5EmitC || fn->getParentOp() != module) {
            return fn.emitOpError("CCU fusion requires A5 EmitC and a single source module");
        }
        auto uses = SymbolTable::getSymbolUses(fn, module);
        if (!uses || uses->empty()) {
            return fn.emitOpError("CCU program requires a direct AIV call");
        }
        for (const auto& use : *uses) {
            auto call = dyn_cast<func::CallOp>(use.getUser());
            if (!call || call.getCallee() != fn.getName()) {
                return use.getUser()->emitOpError("indirect CCU function references are unsupported");
            }
            if (failed(verifyCcuCall(call, fn))) {
                return failure();
            }
            auto caller = call->getParentOfType<func::FuncOp>();
            if (entry && entry != caller) {
                return call.emitOpError("multiple AIV entries using CCU in one source");
            }
            entry = caller;
            calls.push_back(call);
        }
    }
    return success();
}
} // namespace

LogicalResult mlir::pto::prepareCcuFusion(ModuleOp module, bool a5EmitC, bool autoSync)
{
    SmallVector<func::FuncOp> programs;
    SmallVector<func::CallOp> calls;
    if (failed(collectCcuPrograms(module, programs))) {
        return failure();
    }
    if (programs.empty()) {
        return success();
    }
    if (failed(collectCcuCalls(module, programs, a5EmitC, calls))) {
        return failure();
    }

    // The signature remains available to symbol and type verification until
    // EmitC conversion. No communication stage can enter AIV tile scheduling.
    std::string source;
    llvm::raw_string_ostream os(source);
    os << prelude;
    CcuFusion emitter(module.getContext(), os);
    OpBuilder builder(module.getContext());
    for (auto fn : programs) {
        emitter.emit(fn);
        fn.eraseBody();
        fn->removeAttr("pto.ccu");
        fn->setAttr("pto.ccu_decl", builder.getUnitAttr());
    }
    for (auto call : calls) {
        call->setAttr("pto.ccu_call", builder.getUnitAttr());
        if (autoSync) {
            call->setAttr("pto.ccu_sync", builder.getUnitAttr());
            if (call.getNumResults() && isa<CcuEventType>(call.getResult(0).getType())) {
                (*call.getResult(0).user_begin())->setAttr("pto.ccu_sync", builder.getUnitAttr());
            }
        }
    }
    builder.setInsertionPointToStart(module.getBody());
    builder.create<emitc::VerbatimOp>(module.getLoc(), builder.getStringAttr(os.str()));
    return success();
}
