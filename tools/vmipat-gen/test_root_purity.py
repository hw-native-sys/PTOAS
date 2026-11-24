# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check owned root effects or their generated physical dataflow contracts.

Conservative root traits preserve the mainline optimization boundary. Such
roots may lower when every node in their generated graph is memory-effect
free; cost roles alone do not prove that property.
"""

import json
import os
import unittest
from pathlib import Path
from registration_test_support import REGISTERED_ROOTS, production_rules
from vmipat_gen import build_rule_graph
from vmipat_framework import load_schemas


class OwnedRootPurityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("VMIPAT_TEST_ODS_JSON")
        if not path:
            raise unittest.SkipTest("VMIPAT_TEST_ODS_JSON is not set")
        cls.records = json.loads(Path(path).read_text(encoding="utf-8"))

    def _record_traits(self, record):
        return [trait if isinstance(trait, str) else trait.get("def", "")
                for trait in record.get("traits", ())]

    def _is_pure(self, record):
        traits = self._record_traits(record)
        return "Pure" in traits or "NoMemoryEffect" in traits

    def _implements_memory_effects(self, record):
        for trait in record.get("traits", ()):
            if not isinstance(trait, dict):
                continue
            implementation = self.records.get(trait.get("def"), {})
            if implementation.get("cppInterfaceName") == "MemoryEffectOpInterface":
                return True
            if "MemoryEffects" in implementation.get("trait", ""):
                return True
        return False

    def test_owned_roots_have_effect_contracts(self):
        broken = []
        seen = set()
        for record in self.records.values():
            if not isinstance(record, dict) or "Op" not in record.get(
                    "!superclasses", ()):
                continue
            dialect = self.records[record["opDialect"]["def"]]["name"]
            name = f"{dialect}.{record['opName']}"
            if name not in REGISTERED_ROOTS:
                continue
            seen.add(name)
            if not self._is_pure(record) and not self._implements_memory_effects(
                    record):
                broken.append(name)
        self.assertEqual(set(REGISTERED_ROOTS) - seen, set(),
                         "owned roots missing from the ODS dump")
        schemas = load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        for rule in production_rules():
            if rule.op not in broken:
                continue
            graph, _, _, _ = build_rule_graph(rule, schemas)
            self.assertTrue(all(schemas[node.op].is_pure for node in graph.nodes),
                            f"conservative root has an effectful graph: {rule.pattern}")


if __name__ == "__main__":
    unittest.main()
