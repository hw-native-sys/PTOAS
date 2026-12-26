# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public pattern authoring API. Implementations live in responsibility-specific modules.

Patterns import this facade; framework internals import their owning modules.
Keep this file declarative: no registration, validation or code generation here.
"""

from framework.ods.ods_api import (
    Field,
    OpSchema,
    load_schemas,
    python_name,
    ods_signature,
    ODSOps,
)
from framework.model.graph_model import (
    Value,
    AttrElement,
    Node,
    DensePrefix,
    DenseCombine,
    Graph,
)
from framework.model.pattern_model import (
    current_rule_count,
    carrier_compute_role,
    VRegSpec,
    VReg,
    MaskSpec,
    Mask,
    ScalarSpec,
    IdentityMemRefSpec,
    IdentityMemRef,
    ContiguousMemRefSpec,
    ContiguousMemRef,
    Scalar,
    Rule,
    FamilyLayout,
    FamilySpec,
    FamilyContext,
    FamilyCase,
    Registry,
    N,
    COUNT_SYMBOL,
    PATTERN_TYPE_SPECS,
    active_rule_count,
    LAYOUT_REARRANGEMENT_ROLE,
    MERGE_ROLE,
)
from definitions.constraints.constraint_definitions import (
    ConstantRange,
    NonConstant,
    Positive,
    StrideInterpretation,
    AlignedAddress,
    LoadPolicy,
    StaticReadExtent,
    ReadEnvelope,
    AttributePredicate,
    ModuleState,
    FastMath,
    DenseSplat,
    DenseNonSplat,
    DenseBoolSplat,
    EnumAttributeEquals,
    ZeroSplat,
    NotProvenZeroSplat,
    AllActiveMask,
    NotProvenAllActiveMask,
    StaticPrefixMask,
    ExactMaskedRead,
    RootMaskedRead,
)
from framework.model.spec_types import MaskGranularity, ODSType, TypeRef

from framework.model.native_calls import (
    CppPredicate,
    NativeFunction,
    NativeType,
    Parameter,
    Operand,
    Context,
    BOOL,
    I64,
    VALUE,
)
from framework.model.native_calls import ATTRIBUTE, OPERATION, ROOT, ACTUAL_ATTRIBUTE
from framework.model.native_calls import OperandIndex, U32
