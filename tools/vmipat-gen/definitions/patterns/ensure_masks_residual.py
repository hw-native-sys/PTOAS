# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Complete typed recipes only inside the declared ensure-mask conversion domain."""
from itertools import product

from vmipat_framework import Mask as mask_type

from framework.model.spec_types import MaskGranularity


from definitions.representations.arity_contract import layout_fields
from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.patterns.ensure_masks import _GRANULARITY_ROWS, _GROUP_ROWS, _LAYOUT_ROWS
from definitions.patterns import residual_mask_graphs
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS


def _supported(root, count, source, result):
    left, right = layout_fields(source.layout), layout_fields(result.layout)
    if source.granularity == result.granularity:
        if left == right:
            return True
        return any(source.granularity == granularity and count in counts and
                   left == layout_fields(before) and right == layout_fields(after)
                   for granularity, counts, before, after in _LAYOUT_ROWS)
    if root == "pto.vmi.ensure_mask_layout":
        return False
    if any(source.granularity == before_bits and result.granularity == after_bits
           and left == layout_fields(before) and right == layout_fields(after)
           for before_bits, after_bits, before, after in _GRANULARITY_ROWS):
        return True
    for row in _GROUP_ROWS:
        before_bits, after_bits = row[:2]
        if len(row) == 4:
            slots, stride = row[2:]
            before = after = ("num_groups", count, stride, slots)
        else:
            before_slots, before_stride, after_slots, after_stride = row[2:]
            before = ("num_groups", count, before_stride, before_slots)
            after = ("num_groups", count, after_stride, after_slots)
        matching_granularity = source.granularity == before_bits and result.granularity == after_bits
        if matching_granularity and left == before and right == after:
            return True
    return False


def register(pattern, pto):
    roots = ('pto.vmi.ensure_mask_layout', 'pto.vmi.ensure_mask_granularity')

    def key(root, count, source, result):
        return (root, count, (source.granularity, layout_fields(source.layout)),
                (result.granularity, layout_fields(result.layout)))

    seen = {key(rule.op, rule.count, rule.sources[0], rule.results[0])
            for rule in pattern.registry.rules
            if rule.op in roots}

    def register_one(root, count, source, result):
        if not _supported(root, count, source, result):
            return
        signature = key(root, count, source, result)
        if signature in seen:
            return
        seen.add(signature)
        name = f'ensure_mask_complete_{len(seen)}'

        @pattern(root, N=(count,), name=name)
        def lower(parts: source) -> result:
            return residual_mask_graphs.ensure(
                parts, count, source.granularity, source.layout, result.granularity, result.layout, pto
            )

    for count in sorted(LEGAL_ELEMENT_COUNTS):
        domain = [layout for layout, _ in layouts_with_compact_groups(count)]
        specs = [mask_type[count, MaskGranularity(bits), layout]
                 for bits in (8, 16, 32)
                 for layout in domain]
        for source, result in product(specs, specs):
            register_one(roots[1], count, source, result)
            if source.granularity == result.granularity:
                register_one(roots[0], count, source, result)
