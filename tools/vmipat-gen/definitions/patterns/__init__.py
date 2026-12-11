# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Assemble the shipped pattern library in stable candidate order.

Every module exposes register(pattern, pto); types are ordinary imports.
The generic driver does not enumerate individual pattern implementations.
"""


def _pattern_modules():
    """Import lazily so one pattern can be loaded without the whole library."""
    from definitions.patterns import (
        binary as binary_patterns,
    )
    from definitions.patterns import (
        active_prefix_index, bitcast, bitwise, broadcast,
        carry, cast, cast_masked, channel_merge,
        channel_split, compare_select, constants, create_group_mask,
        create_mask, ensure_layout, ensure_masks, ensure_masks_residual,
        exp_difference, fp_to_int, fused_elementwise, group_broadcast,
        group_iota, histogram, int_to_fp, integer_extension,
        integer_narrowing, integer_vcvt, interleave, iota,
        masks, multiply_wide, reductions, shift,
        unary, vector_scalar_ops, vselr, zip_unzip,
        unspecified,
    )
    from definitions.patterns.memory import (
        expand_load_static, group_broadcast_load, group_broadcast_load_e2b, group_load,
        group_slot_load, group_store, memory_deinterleaved, memory_basic,
        indexed_memory,
    )

    return [
        iota, group_iota, create_mask, broadcast,
        bitcast, cast, cast_masked, fp_to_int,
        int_to_fp, integer_vcvt, integer_extension, integer_narrowing,
        channel_split, channel_merge, unary, fused_elementwise,
        binary_patterns, bitwise, shift, masks,
        ensure_masks, ensure_masks_residual, ensure_layout, carry,
        vector_scalar_ops, vselr, compare_select, group_load,
        group_slot_load, group_broadcast_load, group_broadcast_load_e2b, group_store,
        zip_unzip, multiply_wide, exp_difference, histogram,
        interleave, reductions, group_broadcast, create_group_mask,
        active_prefix_index, constants, unspecified, memory_basic,
        memory_deinterleaved, indexed_memory, expand_load_static,
    ]


def register_rules(schemas):
    """Register the shipped modules in stable candidate order."""
    from framework.validation.graph_building import active_graph
    from framework.ods.ods_api import ODSOps
    from framework.model.pattern_model import Registry
    from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS

    registry = Registry(LEGAL_ELEMENT_COUNTS)
    pto = ODSOps(lambda: active_graph.get(), schemas)
    for module in _pattern_modules():
        module.register(registry.pattern, pto)
    return registry.rules
