# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Hand transcription of the legacy C++ parameter policies (the oracle).

Each function mirrors one anchored helper.  They are deliberately written as
the C++ control flow, not as the spike's data form, so the differential test in
run_experiment.py compares two independent implementations.

Anchors (authority tree HEAD 90615236b):
  kSupportedPatVLLanes            VMIToVPTOConversionInternals.cpp:22
  getStaticPrefixPattern         VMIToVPTOConversionInternals.cpp:1001-1009
  getPrefixPattern               VMIToVPTOConversionInternals.cpp:1011-1020
  getGroupSlotTruncPrefixToken   VMIRuleEmitter.cpp:271-273
"""

from __future__ import annotations


#: VMIToVPTOConversionInternals.cpp:22
SUPPORTED_PAT_VL_LANES = (1, 2, 3, 4, 8, 16, 32, 64, 128)


def get_static_prefix_pattern(active_lanes):
    """VMIToVPTOConversionInternals.cpp:1001.  None means std::nullopt."""
    if active_lanes <= 0:
        return "PAT_ALLF"
    if active_lanes in SUPPORTED_PAT_VL_LANES:
        return "PAT_VL" + str(active_lanes)
    return None


def get_prefix_pattern(active_lanes, lanes_per_part):
    """VMIToVPTOConversionInternals.cpp:1011."""
    if active_lanes <= 0:
        return "PAT_ALLF"
    if active_lanes >= lanes_per_part:
        return "PAT_ALL"
    return get_static_prefix_pattern(active_lanes)


def get_group_slot_trunc_prefix_token(slots):
    """VMIRuleEmitter.cpp:271 (extracted from the inline selection)."""
    return "PAT_VL1" if slots == 1 else "PAT_VL8"
