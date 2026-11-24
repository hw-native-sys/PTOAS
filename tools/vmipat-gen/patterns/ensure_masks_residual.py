# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Complete typed recipes only inside the declared ensure-mask conversion domain."""

from arity_contract import parse_layout, mask_carrier, mask_windows
from patterns.broadcast import layouts_with_compact_groups
from patterns.ensure_masks import (_all_false, _extract_lanes, _place_lane, _por,
                                   _LAYOUT_ROWS, _GRANULARITY_ROWS, _GROUP_ROWS)
from type_expansion import LEGAL_ELEMENT_COUNTS


def _supported(root, count, source, result):
    left, right = parse_layout(source.layout), parse_layout(result.layout)
    if source.granularity == result.granularity:
        if left == right:
            return True
        return any(source.granularity == granularity and count in counts and
                   left == parse_layout(before) and right == parse_layout(after)
                   for granularity, counts, before, after in _LAYOUT_ROWS)
    if root == "pto.vmi.ensure_mask_layout":
        return False
    if any(source.granularity == before_bits and result.granularity == after_bits
           and left == parse_layout(before) and right == parse_layout(after)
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
        if (source.granularity == before_bits and result.granularity == after_bits
                and left == before and right == after):
            return True
    return False


def register(pattern, Mask, N, pto):
    del N
    roots = ('pto.vmi.ensure_mask_layout', 'pto.vmi.ensure_mask_granularity')

    def key(root, count, source, result):
        return (root, count, source.granularity, parse_layout(source.layout),
                result.granularity, parse_layout(result.layout))

    seen = {key(rule.op, rule.count, rule.sources[0], rule.results[0])
            for rule in pattern.registry.rules if rule.op in roots}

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
            source_bits = mask_carrier(source.granularity, source.layout).bits
            result_bits = mask_carrier(result.granularity, result.layout).bits
            source_windows = mask_windows(count, source.granularity, source.layout)
            result_windows = mask_windows(count, result.granularity, result.layout)
            if source_bits == result_bits and source_windows == result_windows:
                return tuple(parts)
            source_type = f"!pto.mask<b{source_bits}>"
            result_type = f"!pto.mask<b{result_bits}>"
            if len(parts) != len(source_windows) or any(part.type != source_type for part in parts):
                raise ValueError("predicate transfer source shape mismatch")
            source_zero = _all_false(source_type, pto)
            target_zero = source_zero if source_bits == result_bits else None

            def get_target_zero():
                nonlocal target_zero
                if target_zero is None:
                    target_zero = _all_false(result_type, pto)
                return target_zero
            depth = (2048 // source_bits).bit_length() - 1
            leaves = {}
            for value, window in zip(parts, source_windows):
                extracted = _extract_lanes(value, [lane for _, lane in window], 0, depth,
                                           source_zero, source_type, pto)
                for logical, lane in window:
                    leaf = extracted[lane]
                    width = source_bits
                    while width != result_bits:
                        if width < result_bits:
                            width *= 2
                            leaf = pto.punpack(leaf, part="LOWER", result=f"!pto.mask<b{width}>", role="unpack")
                        else:
                            width //= 2
                            leaf = pto.ppack(leaf, part="LOWER", result=f"!pto.mask<b{width}>", role="pack")
                    if logical in leaves:
                        raise ValueError("duplicate logical predicate source")
                    leaves[logical] = leaf
            results = []
            cache = {}
            used = set()
            for window in result_windows:
                merged = None
                for logical, lane in window:
                    if logical not in leaves or logical in used:
                        raise ValueError("predicate transfer logical domain mismatch")
                    used.add(logical)
                    value = (_place_lane(leaves[logical], lane, get_target_zero(), result_type, pto)
                             if lane else leaves[logical])
                    merged = value if merged is None else _por(merged, value, result_type, pto, cache)
                results.append(get_target_zero() if merged is None else merged)
            if used != leaves.keys():
                raise ValueError("predicate transfer dropped logical lanes")
            return tuple(results)

    for count in sorted(LEGAL_ELEMENT_COUNTS):
        domain = [layout for layout, _ in layouts_with_compact_groups(count)]
        specs = [Mask[count, f'b{bits}', layout] for bits in (8, 16, 32) for layout in domain]
        for source in specs:
            for result in specs:
                register_one(roots[1], count, source, result)
                if source.granularity == result.granularity:
                    register_one(roots[0], count, source, result)
