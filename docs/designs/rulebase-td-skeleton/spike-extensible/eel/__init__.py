# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A minimal, fixed interpreter for the Emission Data Language (EDL).

The package is the spike half of the design document
extensible-emission-architecture.md.  It is deliberately small: the
interpreter module contains no rule-specific and no leaf-specific branch.
Everything that varies per ISA op lives in the primitive registry (the
primitives module plus the EDL data files), and everything that varies per
type lives in the type table.
"""

from eel.data import load_primitives, load_rules, load_types
from eel.errors import EelError
from eel.interpreter import Interpreter
from eel.model import Binding, Graph

__all__ = [
    "Binding",
    "EelError",
    "Graph",
    "Interpreter",
    "load_primitives",
    "load_rules",
    "load_types",
]
