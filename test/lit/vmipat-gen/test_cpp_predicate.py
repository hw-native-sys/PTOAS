# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# RUN: %python %s > %t.cpp
# RUN: c++ -std=c++17 %t.cpp -o %t.exe
# RUN: %t.exe
"""Compile and execute a user-authored predicate through the public API."""

from vmipat_framework import CppPredicate, Parameter, I64

predicate = CppPredicate(parameters=(Parameter("value", I64),), body="return value > 0;")
print("#include <cstdint>\n#include <type_traits>")
print(predicate.definition())
print(predicate.signature_check())
print(f"int main() {{ return !{predicate.symbol}(7) || {predicate.symbol}(-2); }}")
