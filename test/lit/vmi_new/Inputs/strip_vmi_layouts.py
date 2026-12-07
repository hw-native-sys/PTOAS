#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Emit the surface projection of a VMI lit test for the ptoas CLI.

``pto-test-opt`` accepts deliberately laid-out VMI values so a test can pin an
exact recipe.  The public ``ptoas`` CLI instead accepts only surface VMI types
(no layout annotation); layout assignment owns the physical choice.  This
helper strips the explicit ``#pto.vmi.layout<...>`` annotations so the CLI RUN
lines exercise the same kernels through a legal surface entry without changing
the pinned ``pto-test-opt`` coverage in the source test.
"""

import re
import sys
from pathlib import Path

_LAYOUT = re.compile(r",\s*#pto\.vmi\.layout<[^>]*>")


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {Path(sys.argv[0]).name} <source.pto> <surface.pto>",
              file=sys.stderr)
        return 2
    source = Path(sys.argv[1])
    destination = Path(sys.argv[2])
    text = source.read_text(encoding="utf-8")
    destination.write_text(_LAYOUT.sub("", text), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
