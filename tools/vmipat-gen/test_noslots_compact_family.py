# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression for the opt-in no-slots num_groups compact alias.

The alias is not slots=1 and not slots=8: data stays compact at lane i while
the mask carrier still spells its residual stride.  The catalog test needs
real ODS metadata via VMIPAT_TEST_ODS_JSON because the no-slots rows are
registered only for roots that consume the expanded layout helper.
"""

import os
import unittest
from pathlib import Path

from arity_contract import (data_windows, mask_windows, physical_arity,
                           physical_parts_mask)
from patterns.broadcast import (compact_group_layouts, layouts,
                                layouts_with_compact_groups)
from patterns.predicate_alignment import windows as alignment_windows


class CompactGroupLayoutTest(unittest.TestCase):
    def test_helper_is_opt_in(self):
        self.assertNotIn(("num_groups = 4", "g4"), tuple(layouts(4)))
        expanded = tuple(layouts_with_compact_groups(4))
        self.assertEqual(len(expanded), len(tuple(layouts(4))) + 3)
        self.assertEqual(tuple(compact_group_layouts(4)), (
            ("num_groups = 4", "g4"),
            ("num_groups = 4, lane_stride = 2", "g4ls2"),
            ("num_groups = 4, lane_stride = 4", "g4ls4"),
        ))

    def test_compact_data_placement_is_not_slots_one_or_eight(self):
        for count in (1, 2, 4, 8):
            self.assertEqual(physical_arity(count, 64, "num_groups = %d" % count), 1)
            self.assertEqual(physical_arity(count, 64, "num_groups = %d, slots = 1" % count), count)
            self.assertEqual(physical_arity(count, 64, "num_groups = %d, slots = 8" % count), 1)
        # A no-slots b32 stride-4 mask keeps logical bit i at lane 4*i while
        # the data lane stays compact; the alignment must move every logical
        # bit onto the data lane instead of reusing the carrier position.
        layout = "num_groups = 4, lane_stride = 4"
        self.assertEqual(mask_windows(4, "b32", layout),
                         (tuple((i, 4 * i) for i in range(4)),))
        self.assertEqual(data_windows(4, 32, layout),
                         (tuple((i, i) for i in range(4)),))
        source_bits, source, target = alignment_windows(4, 32, layout)
        self.assertEqual((source_bits, source, target), (32, mask_windows(4, "b32", layout),
                                                         data_windows(4, 32, layout)))
        self.assertEqual(physical_parts_mask(4, "b32", layout), ("!pto.mask<b32>",))

    @unittest.skipUnless(os.environ.get("VMIPAT_TEST_ODS_JSON"),
                         "needs real ODS metadata")
    def test_catalog_rows(self):
        import vmipat_gen

        schemas = vmipat_gen.load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        rules = vmipat_gen.register_rules(schemas)
        vmipat_gen.validate_pattern_candidates(rules)
        self.assertEqual(len(rules), len({rule.pattern for rule in rules}))

        def rows(root):
            source, result, masked = set(), set(), set()
            for rule in rules:
                if rule.op != root:
                    continue
                has_mask = any(spec.type_name(rule.count).startswith("!pto.vmi.mask")
                               for spec in rule.sources)
                for role, ports in (("source", rule.sources),
                                    ("result", rule.results)):
                    for spec in ports:
                        if not hasattr(spec, "layout"):
                            continue
                        text = spec.layout
                        if not text.startswith("num_groups"):
                            continue
                        count = rule.count if spec.count is vmipat_gen.N else spec.count
                        if ", slots" in text:
                            continue
                        stride = 1
                        if ", lane_stride = " in text:
                            stride = int(text.rsplit(" = ", 1)[1])
                        (source if role == "source" else result).add((count, stride))
                        if has_mask:
                            masked.add((count, stride))
            return source, result, masked

        all_rows = {(count, stride) for count in (1, 2, 4, 8)
                    for stride in (1, 2, 4)}
        source, result, masked = rows("pto.vmi.vneg")
        self.assertEqual((source, result, masked), (all_rows, all_rows, all_rows))
        source, result, _ = rows("pto.vmi.group_broadcast")
        self.assertEqual(source, all_rows)
        self.assertEqual(result, set())
        source, result, _ = rows("pto.vmi.group_reduce_addi")
        self.assertEqual(source, set())
        self.assertEqual(result, all_rows)
        source, result, _ = rows("pto.vmi.reduce_addi")
        self.assertEqual(source, all_rows)
        self.assertEqual(result, {(1, 1), (1, 2), (1, 4)})
        source, result, _ = rows("pto.vmi.create_mask")
        self.assertEqual(result, all_rows)
        source, result, _ = rows("pto.vmi.ensure_mask_layout")
        self.assertEqual((source, result), (all_rows, all_rows))
        # Scalar constants are owned by the shared layouts_with_compact_groups
        # enumerator (native188), so they already expose every compact alias.
        # This patch must consume that same loop, not register a second one;
        # the unique-pattern assertion above is the duplicate guard.
        source, result, _ = rows("pto.vmi.constant")
        self.assertEqual(source, set())
        self.assertEqual(result, all_rows)


if __name__ == "__main__":
    unittest.main()
