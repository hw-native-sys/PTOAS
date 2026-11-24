# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Report actual VMIPAT registration and root gates, without emitting graphs.

This inventory describes integration state, not complete legal-domain coverage.
Normalized aliases can have no direct graph; their target path needs a separate
end-to-end check. Production registration supplies both consumers and root ownership.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import vmipat_gen as generator


def inventory(schemas):
    rules = generator.register_rules(schemas)
    counts = Counter(rule.op for rule in rules)
    roots = [
        {
            "root": root,
            "registered_signatures": counts[root],
            "default_root": root in counts,
            "default_relation_root": root in counts,
            "owned_root": root in counts,
        }
        for root in sorted(schemas) if root.startswith("pto.vmi.")
    ]
    return {
        "scope": (
            "Current production Python registration only; not full-domain "
            "or end-to-end completion evidence. All registered roots are "
            "owned by generated lowering."
        ),
        "root_count": len(roots),
        "registered_root_count": len(counts),
        "registered_signatures": len(rules),
        "roots": roots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ods-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = inventory(generator.load_schemas(args.ods_json))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"VMIPAT_INVENTORY roots={result['root_count']} "
          f"registered_roots={result['registered_root_count']} "
          f"signatures={result['registered_signatures']}")


if __name__ == "__main__":
    main()
