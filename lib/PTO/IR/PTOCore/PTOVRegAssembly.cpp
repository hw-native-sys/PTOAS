// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp before the dialect registers its operations.

#include "VMIInternal.h"

namespace mlir {
namespace {

ParseResult parseIndexedMemoryOperands(OpAsmParser &parser, bool gather,
                                       SmallVectorImpl<OpAsmParser::UnresolvedOperand> &operands, bool &bracketed)
{
    // Scatter has a value before the address. In both families, brackets
    // delimit an index in the legacy spelling and commas delimit flat operands.
    auto parseOperand = [&]() { return parser.parseOperand(operands.emplace_back()); };
    if (!gather && (parseOperand() || parser.parseComma())) {
        return failure();
    }
    if (parseOperand()) {
        return failure();
    }
    bracketed = succeeded(parser.parseOptionalLSquare());
    if (!bracketed && parser.parseComma()) {
        return failure();
    }
    if (parseOperand() || (bracketed && parser.parseRSquare())) {
        return failure();
    }
    if (parser.parseComma() || parseOperand()) {
        return failure();
    }
    if (gather) {
        if (succeeded(parser.parseOptionalComma())) {
            return parseOperand();
        }
        if (bracketed) {
            return parser.emitError(parser.getCurrentLocation(),
                                    "expected a passthrough operand after the gather mask");
        }
    }
    return success();
}

ParseResult parseOverloadedIndexedMemory(OpAsmParser &parser, OperationState &state, bool gather)
{
    SmallVector<OpAsmParser::UnresolvedOperand, 4> operands;
    auto operandLoc = parser.getCurrentLocation();
    bool bracketed = false;
    if (parseIndexedMemoryOperands(parser, gather, operands, bracketed)) {
        return failure();
    }

    StringRef target;
    if (gather) {
        target = operands.size() == 4 ? pto::VMIGatherOp::getOperationName() : pto::VMIVgatherOp::getOperationName();
    } else {
        target = bracketed ? pto::VMIScatterOp::getOperationName() : pto::VMIVscatterOp::getOperationName();
    }
    state.name = OperationName(target, state.getContext());

    auto attrLoc = parser.getCurrentLocation();
    auto attrError = [&]() { return parser.emitError(attrLoc) << "'" << target << "' op "; };
    if (parser.parseOptionalAttrDict(state.attributes) ||
        failed(state.name.verifyInherentAttrs(state.attributes, attrError))) {
        return failure();
    }
    SmallVector<Type, 4> types;
    if (parser.parseColonTypeList(types) || parser.resolveOperands(operands, types, operandLoc, state.operands)) {
        return failure();
    }
    if (gather) {
        Type result;
        if (parser.parseArrow() || parser.parseType(result)) {
            return failure();
        }
        state.addTypes(result);
    }
    return success();
}

std::optional<RegisteredOperationName> lookupVRegAlias(StringRef spelling, MLIRContext *ctx)
{
    if (!spelling.consume_front("pto.t") || spelling.empty()) {
        return std::nullopt;
    }

    // For overlapping mnemonics, start with the parser for the extended signature.
    if (auto vectorOp = RegisteredOperationName::lookup(("pto.vmi.v" + spelling).str(), ctx)) {
        return vectorOp;
    }
    if (spelling.starts_with("v")) {
        return std::nullopt;
    }
    return RegisteredOperationName::lookup(("pto.vmi." + spelling).str(), ctx);
}

// The unified load/store and not parsers accept a superset of the older
// signatures. Their custom parsers leave operands and attributes in the
// OperationState, so we can select the exact signature before op creation.
void selectExactVMIForm(StringRef spelling, OperationState &state, bool generic)
{
    if (spelling == "pto.tnot") {
        if (!state.operands.empty() && isa<pto::VMIVRegType>(state.operands.front().getType())) {
            state.name = OperationName(pto::VMINotOp::getOperationName(), state.getContext());
        }
        return;
    }

    bool load = spelling == "pto.tload";
    if (!load && spelling != "pto.tstore") {
        return;
    }
    if (state.operands.size() != (load ? 2u : 3u) ||
        !isUBBackedMemoryType(state.operands[load ? 0 : 1].getType()) ||
        state.attributes.get("group") || state.attributes.get("dist_mode") ||
        (load && state.attributes.get("pmode"))) {
        return;
    }
    // In generic assembly, explicit segment sizes/properties identify an
    // encoded unified op. In custom assembly the unified parser synthesized
    // the segment sizes itself; the fixed-arity legacy operation has none.
    if (generic && (state.propertiesAttr || state.attributes.get("operandSegmentSizes"))) {
        return;
    }
    state.attributes.erase("operandSegmentSizes");
    state.name = OperationName(load ? pto::VMILoadOp::getOperationName() : pto::VMIStoreOp::getOperationName(),
                               state.getContext());
}

ParseResult parseVRegAliasBody(OpAsmParser &parser, OperationState &state, bool explicitVReg)
{
    StringRef spelling = state.name.getStringRef();
    auto target = lookupVRegAlias(spelling, state.getContext());
    if (!target) {
        return parser.emitError(parser.getNameLoc(), "unknown VMI register alias");
    }
    state.name = *target;

    // Generic-only operations such as vmi.constant start with a parenthesized
    // operand list. Hand the remaining generic grammar back to MLIR.
    bool generic = succeeded(parser.parseOptionalLParen());
    if (generic) {
        SmallVector<OpAsmParser::UnresolvedOperand> operands;
        if (parser.parseOperandList(operands) || parser.parseRParen()) {
            return failure();
        }
        if (spelling == "pto.tgather" && operands.size() == 4) {
            state.name = OperationName(pto::VMIGatherOp::getOperationName(), state.getContext());
        }
        if (parser.parseGenericOperationAfterOpName(state, ArrayRef(operands))) {
            return failure();
        }
    } else if (spelling == "pto.tgather" || spelling == "pto.tscatter") {
        return parseOverloadedIndexedMemory(parser, state, spelling == "pto.tgather");
    } else if (target->getParseAssemblyFn()(parser, state)) {
        return failure();
    }

    if (!explicitVReg) {
        selectExactVMIForm(spelling, state, generic);
    }
    if (generic && !state.propertiesAttr) {
        return state.name.verifyInherentAttrs(state.attributes, [&]() {
            return parser.emitError(parser.getNameLoc()) << state.name << " ";
        });
    }
    return success();
}

ParseResult parseVRegAlias(OpAsmParser &parser, OperationState &state)
{
    return parseVRegAliasBody(parser, state, succeeded(parser.parseOptionalKeyword("vreg")));
}

template <typename TileOp>
ParseResult parseTileOrVReg(OpAsmParser &parser, OperationState &state)
{
    bool explicitVReg = succeeded(parser.parseOptionalKeyword("vreg"));
    if (!explicitVReg) {
        // All shared tile formats begin with 'ins'. Leave the token untouched for
        // the original parser, which also owns diagnostics for malformed tile IR.
        char first = *parser.getCurrentLocation().getPointer();
        if (first != '%' && first != '(') {
            return TileOp::parse(parser, state);
        }
    }
    return parseVRegAliasBody(parser, state, explicitVReg);
}

} // namespace

std::optional<Dialect::ParseOpHook> pto::PTODialect::getParseOperationHook(StringRef name) const
{
    if (lookupVRegAlias(name, getContext())) {
        return parseVRegAlias;
    }
    return Dialect::getParseOperationHook(name);
}

// A registered operation's assembly hook takes precedence over the dialect
// hook. Intercept just the tile mnemonics shared with VMI while keeping their
// generated parse functions available for the original tile assembly.
#define PTO_SHARED_VREG_MNEMONIC(TileOp)                                        \
    template <>                                                                 \
    OperationName::ParseAssemblyFn                                              \
    RegisteredOperationName::Model<pto::TileOp>::getParseAssemblyFn()           \
    {                                                                           \
        return parseTileOrVReg<pto::TileOp>;                                     \
    }

PTO_SHARED_VREG_MNEMONIC(TAbsOp)
PTO_SHARED_VREG_MNEMONIC(TAddOp)
PTO_SHARED_VREG_MNEMONIC(TAddCOp)
PTO_SHARED_VREG_MNEMONIC(TAddSOp)
PTO_SHARED_VREG_MNEMONIC(TAndOp)
PTO_SHARED_VREG_MNEMONIC(TAxpyOp)
PTO_SHARED_VREG_MNEMONIC(TCIOp)
PTO_SHARED_VREG_MNEMONIC(TCmpOp)
PTO_SHARED_VREG_MNEMONIC(TCmpSOp)
PTO_SHARED_VREG_MNEMONIC(TCvtOp)
PTO_SHARED_VREG_MNEMONIC(TDivOp)
PTO_SHARED_VREG_MNEMONIC(TExpOp)
PTO_SHARED_VREG_MNEMONIC(TGatherOp)
PTO_SHARED_VREG_MNEMONIC(TGatherBOp)
PTO_SHARED_VREG_MNEMONIC(TLoadOp)
PTO_SHARED_VREG_MNEMONIC(TLReluOp)
PTO_SHARED_VREG_MNEMONIC(TMaxOp)
PTO_SHARED_VREG_MNEMONIC(TMaxSOp)
PTO_SHARED_VREG_MNEMONIC(TMinOp)
PTO_SHARED_VREG_MNEMONIC(TMinSOp)
PTO_SHARED_VREG_MNEMONIC(TMulOp)
PTO_SHARED_VREG_MNEMONIC(TMulSOp)
PTO_SHARED_VREG_MNEMONIC(TNegOp)
PTO_SHARED_VREG_MNEMONIC(TNotOp)
PTO_SHARED_VREG_MNEMONIC(TOrOp)
PTO_SHARED_VREG_MNEMONIC(TPReluOp)
PTO_SHARED_VREG_MNEMONIC(TReluOp)
PTO_SHARED_VREG_MNEMONIC(TScatterOp)
PTO_SHARED_VREG_MNEMONIC(TSelOp)
PTO_SHARED_VREG_MNEMONIC(TShlOp)
PTO_SHARED_VREG_MNEMONIC(TShlSOp)
PTO_SHARED_VREG_MNEMONIC(TShrOp)
PTO_SHARED_VREG_MNEMONIC(TShrSOp)
PTO_SHARED_VREG_MNEMONIC(TSqrtOp)
PTO_SHARED_VREG_MNEMONIC(TStoreOp)
PTO_SHARED_VREG_MNEMONIC(TSubOp)
PTO_SHARED_VREG_MNEMONIC(TSubCOp)
PTO_SHARED_VREG_MNEMONIC(TXorOp)

#undef PTO_SHARED_VREG_MNEMONIC
} // namespace mlir
