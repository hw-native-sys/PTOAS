#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

python_bin=$1
compiler=$2
source_file=$3
work="$4.cases.$$"
mkdir -m 700 -- "$work"
trap 'rm -rf -- "$work"' EXIT

"$python_bin" "$(dirname "$0")/check_ccu_calls.py" "$source_file" "$work"
for file in "$work"/valid*.pto; do
  "$compiler" --pto-arch=a5 "$file" -o /dev/null
done
for file in "$work"/bad*.pto; do
  status=0
  "$compiler" --pto-arch=a5 "$file" -o /dev/null 2>"$work/log" || status=$?
  expected=$(cat "${file%.pto}.txt")
  if ((status == 0 || status >= 126)) || ! grep -Fq -- "$expected" "$work/log"; then
    echo "$file returned $status, expected diagnostic '$expected'" >&2
    cat "$file" "$work/log" >&2
    exit 1
  fi
done
