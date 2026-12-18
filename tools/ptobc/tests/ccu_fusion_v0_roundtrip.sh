#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

cases="$(cd "$(dirname "$0")"/../../../test/lit/pto && pwd)"
work="$PWD/ccu-roundtrip.$$"
mkdir -m 700 -- "$work"
trap 'rm -rf -- "$work"' EXIT

inputs=(
  ccu_collective ccu_mixed ccu_single_file ccu_p2p ccu_gemm_ar ccu_partition ccu_sync ccu_wait_policy
  comm_collective_emitc comm_p2p_emitc async_put_get_emitc urma_get_emitc
)
for name in "${inputs[@]}"; do
  # Some control-flow and scalar arithmetic ops require generic records.
  # The two CCU-only examples must also work without this opt-in.
  unset PTOBC_ALLOW_GENERIC
  case "$name" in
    ccu_collective|ccu_mixed) ;;
    *) export PTOBC_ALLOW_GENERIC=1 ;;
  esac
  "$PTOBC_BIN" encode "$cases/$name.pto" -o "$work/$name.ptobc"
  "$PTOBC_BIN" decode "$work/$name.ptobc" -o "$work/$name.pto"
  "$PTOBC_BIN" encode "$work/$name.pto" -o "$work/reencoded.ptobc"
  "$PTOBC_BIN" decode "$work/reencoded.ptobc" -o "$work/reencoded.pto"
  cmp "$work/$name.pto" "$work/reencoded.pto"
  if [[ $name == ccu_wait_policy ]]; then
    grep -Fq 'on_failure = "trap"' "$work/$name.pto"
    grep -Fq 'on_failure = "return"' "$work/$name.pto"
  fi
  if [[ $name == ccu_* ]]; then
    "$PTOAS_BIN" --pto-arch=a5 "$work/$name.pto" -o "$work/$name.cpp"
    grep -Fq '__ccu__ CcuEvent' "$work/$name.cpp"
    grep -Fq '.Wait()' "$work/$name.cpp"
  fi
done
