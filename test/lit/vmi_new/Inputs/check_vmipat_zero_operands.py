# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check zero-input graph registration and ODS rejection of missing operands."""

from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from vmipat_framework import Graph, Mask, ODSOps, Registry, load_schemas
from vmipat_gen import validate_root


def main():
    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = Registry((1,))
    graph = Graph(schemas, ())
    pto = ODSOps(graph, schemas)
    logical = Mask[1, "b32", "contiguous"]

    @registry.pattern("pto.vmi.constant_mask", N=(1,))
    def seed() -> logical:
        return (pto.pset_b32(pattern="PAT_ALL", result="!pto.mask<b32>",
                            role="predicateSetup"),)

    rule = registry.rules[0]
    if rule.sources:
        raise ValueError("zero-operand registration invented a source")
    graph.finish(rule.emit((), ()), ("!pto.mask<b32>",))
    if "() ->" not in graph.mlir(rule.pattern):
        raise ValueError("zero-operand fragment has no empty argument list")
    # Dense root-attribute binding is deliberately not implemented yet.
    try:
        validate_root(rule, schemas)
    except ValueError as error:
        if "unsupported root attributes" not in str(error):
            raise
    else:
        raise ValueError("missing required dense value was accepted")

    @registry.pattern("pto.vmi.create_mask", N=(1,))
    def missing_input() -> logical:
        return ()

    try:
        validate_root(registry.rules[-1], schemas)
    except ValueError as error:
        if "root operand groups disagree" not in str(error):
            raise
    else:
        raise ValueError("missing required input was accepted")
    print("zero operands: graph supported; missing ODS inputs/attributes rejected")


if __name__ == "__main__":
    main()
