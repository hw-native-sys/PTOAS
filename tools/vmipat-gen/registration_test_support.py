#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared production registration for integration tests; no graph emission."""

import os
import shutil
import sys
import unittest
from functools import lru_cache
from pathlib import Path

import vmipat_gen as generator


@lru_cache(maxsize=1)
def production_rules():
    path = os.environ.get("VMIPAT_TEST_ODS_JSON")
    if not path:
        for argument in sys.argv[1:]:
            tool = shutil.which(argument)
            if tool and Path(tool).name == "pto-test-opt":
                path = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
                break
    if not path:
        raise unittest.SkipTest("VMIPAT_TEST_ODS_JSON is required for production registration")
    return generator.register_rules(generator.load_schemas(Path(path)))


@lru_cache(maxsize=None)
def __getattr__(name):
    if name not in {"REGISTERED_ROOTS", "REGISTERED_IDS", "GROUP_LOAD_IDS"}:
        raise AttributeError(name)
    rules = production_rules()
    if name == "REGISTERED_ROOTS":
        return frozenset(rule.op for rule in rules)
    if name == "REGISTERED_IDS":
        return frozenset(rule.pattern for rule in rules)
    if name == "GROUP_LOAD_IDS":
        return frozenset(rule.pattern for rule in rules if rule.op == "pto.vmi.group_load")
    raise AttributeError(name)
