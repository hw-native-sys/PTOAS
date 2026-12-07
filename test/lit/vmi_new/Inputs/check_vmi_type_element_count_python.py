# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check that Python VMI type builders enforce the logical lane domain."""

from ptoas.mlir.dialects import pto
from ptoas.mlir.ir import Context, F32Type


with Context() as context:
    pto.register_dialect(context, load=True)
    f32 = F32Type.get()
    for lanes in (1, 2, 4, 8, 64, 128, 256):
        assert pto.VMIVRegType.get(lanes, f32).element_count == lanes
        assert pto.VMIMaskType.get(lanes).element_count == lanes
    for lanes in (0, 16, 32, 130, 512):
        for type_name, build in (
            ("VMIVRegType", lambda: pto.VMIVRegType.get(lanes, f32)),
            ("VMIMaskType", lambda: pto.VMIMaskType.get(lanes)),
        ):
            try:
                build()
            except ValueError as error:
                assert type_name in str(error)
            else:
                raise AssertionError(f"{type_name} accepted invalid N={lanes}")

print("Python VMI type lane domain: PASS")
