# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Handwritten declarations of existing C++ analyses, not ODS-derived metadata.

NativeFunction is the only binding mechanism. Adding a function with supported
argument/result types requires no registration whitelist or codegen branch.
Semantic operand requirements belong to the declaration, not the emitter.
"""

from framework.model.native_calls import (
    BOOL, I64, VALUE, ATTRIBUTE, OPERATION, U32, Context, EnumType,
    NativeFunction, NativeType, Parameter, NativeCondition, CppPredicate,
)
from framework.model.pattern_model import (MaskSpec, VRegSpec)
from definitions.constraints.constraint_definitions import (StrideInterpretation)


KNOWN_ALL_ACTIVE = Context("knownAllActive", NativeType("llvm::function_ref<bool(Value)>"))
READ_PROOF = NativeType("PTOReadEnvelopeProof")
STRIDE_INTERPRETATION = EnumType("PTOReadEnvelopeStrideInterpretation", StrideInterpretation)

ZERO_SPLAT = NativeFunction("isZeroPassthru", BOOL, (Parameter("value", VALUE, VRegSpec),))
STATIC_PREFIX_MASK = NativeFunction("isVMIPATStaticPrefixMask", BOOL, (
    Parameter("mask", VALUE, MaskSpec),
))
ALL_ACTIVE = NativeFunction("nativeAllActive", BOOL, (
    Parameter("mask", VALUE, MaskSpec), Parameter("knownAllActive", KNOWN_ALL_ACTIVE.type),
))
READ_ENVELOPE = NativeFunction("proveReadEnvelope", READ_PROOF, (
    Parameter("source", VALUE), Parameter("offset", VALUE),
    Parameter("readBytes", I64), Parameter("logicalBytes", I64), Parameter("blockBytes", I64),
    Parameter("stride", VALUE), Parameter("strideMultiplier", I64),
    Parameter("strideInterpretation", STRIDE_INTERPRETATION), Parameter("unsignedStrideMultiplier", I64),
))


def is_read_proof(condition):
    return isinstance(condition, NativeCondition) and condition.native_call().function.result == READ_PROOF


# These are ordinary definitions in the constraint library, not emitter cases.
NON_CONSTANT = CppPredicate(parameters=(Parameter("value", VALUE),), body="""
    return !getScalarConstant(value);
""")
POSITIVE = CppPredicate(parameters=(Parameter("value", VALUE), Parameter("allowDynamic", BOOL)), body="""
    auto constant = getScalarConstant(value);
    return constant ? *constant > 0 : allowDynamic;
""")
CONSTANT_RANGE = CppPredicate(parameters=(
    Parameter("value", VALUE), Parameter("minimum", I64), Parameter("maximum", I64),
    Parameter("step", I64), Parameter("allowDynamic", BOOL),
), body="""
    auto constant = getScalarConstant(value);
    return constant ? (*constant >= minimum && *constant <= maximum && *constant % step == 0) : allowDynamic;
""")


FAST_MATH = CppPredicate(parameters=(Parameter("op", OPERATION), Parameter("expected", BOOL)), body="""
    return getVMIFastmathState(op) == expected;
""")
DENSE_SPLAT = NativeFunction("nativeDenseSplat", BOOL, (
    Parameter("actual", ATTRIBUTE), Parameter("expected", BOOL),
))
DENSE_BOOL_SPLAT = NativeFunction("nativeDenseBoolSplat", BOOL, (
    Parameter("actual", ATTRIBUTE), Parameter("expected", BOOL),
))


ADDRESS_ALIGNMENT = NativeFunction("nativeAddressAlignment", BOOL, (
    Parameter("op", OPERATION), Parameter("source", U32), Parameter("offset", U32),
    Parameter("alignment", U32), Parameter("negate", BOOL),
))
STATIC_READ_EXTENT = NativeFunction("nativeStaticReadExtent", BOOL, (
    Parameter("op", OPERATION), Parameter("source", U32), Parameter("offset", U32),
    Parameter("extent", I64),
))
