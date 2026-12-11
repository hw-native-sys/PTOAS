# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared signature fields and identifiers for exact grouped memory patterns."""

from dataclasses import dataclass
import re
from typing import ClassVar


@dataclass(frozen=True)
class GroupMemorySignature:
    """One count, layout, storage, memory, and group signature."""

    count: int
    element: str
    layout: str
    groups: int
    memref: bool
    prefix: ClassVar[str]

    @property
    def identifier(self):
        storage = re.sub(r"[^a-zA-Z0-9]+", "_", str(self.element)).strip("_")
        layout = str(self.layout).replace(" = ", "").replace(", ", "_")
        memory = "memref" if self.memref else "ptr"
        return f"{self.prefix}_{storage}_{layout}_g{self.groups}_{memory}"
