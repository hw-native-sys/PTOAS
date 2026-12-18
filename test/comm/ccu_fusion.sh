#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

ptoas_bin=ptoas
isa=
compiler=bisheng
host_cxx=
args_file=
while (($#)); do
  case "$1" in
    --ptoas) ptoas_bin=$2 ;;
    --pto-isa) isa=$2 ;;
    --compiler) compiler=$2 ;;
    --host-cxx) host_cxx=$2 ;;
    --args-file) args_file=$2 ;;
    *) echo "Unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
if [[ -z "$isa" ]]; then
  echo "Expected --pto-isa <PTO-ISA source directory>" >&2
  exit 2
fi

base=$(cd "$(dirname "$0")" && pwd)
tool="$isa/tools/ccu/extract_ccu_fusion.py"
reference="$isa/kernels/manual/a5/ccu_gemm_ar/aiv_kernel.cpp"
work="${TMPDIR:-/tmp}/ccu-fusion.$$"
mkdir -m 700 -- "$work"
trap 'rm -rf -- "$work"' EXIT

extract() {
  local name=$1
  local input="$work/$name.cpp"
  local mode=(--preprocessed "$input")
  if [[ -n "$args_file" ]]; then
    mode=(--source "$input" --compiler "$compiler" --args-file "$args_file")
  fi
  python3 "$tool" --explicit-ccu "${mode[@]}" --aiv-source "$input" \
    --output "$work/$name.hpp" --aiv-output "$work/$name.out.cpp" > "$work/$name.log" 2>&1
}

expect_rejection() {
  local name=$1 message=$2 status=0
  extract "$name" || status=$?
  if ((status == 0 || status >= 126)) || ! grep -Fq -- "$message" "$work/$name.log"; then
    echo "$name returned $status, expected diagnostic '$message'" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
}

python3 "$tool" --self-test
# Compare the manual and generated schedules independently of the compiler environment.
python3 "$tool" --explicit-ccu --preprocessed "$reference" --aiv-source "$reference" \
  --output "$work/reference.hpp" --aiv-output "$work/reference.cpp"

for name in single_file collective p2p mixed partition sync gemm_ar; do
  input="$work/$name.cpp"
  "$ptoas_bin" --pto-arch=a5 "$base/../lit/pto/ccu_$name.pto" -o "$input"
  kind=$(python3 "$tool" --classify-ccu-sources "$input")
  if [[ "$kind" != "SINGLE:$input" ]]; then
    echo "Expected SINGLE:$input, got $kind" >&2
    exit 1
  fi
  extract "$name" || { cat "$work/$name.log" >&2; exit 1; }
  if [[ -n "$host_cxx" ]]; then
    "$host_cxx" -std=c++20 -D__CPU_SIM -D__DAV_VEC__ -I"$isa/include" \
      -include "$base/ccu_host_syntax.hpp" -fsyntax-only "$work/$name.out.cpp"
  fi
done

python3 "$base/ccu_fusion.py" "$work"
expect_rejection missing "missing previous stage event"
expect_rejection split "return"
kind=$(python3 "$tool" --classify-ccu-sources "$work/macro.cpp")
if [[ "$kind" == *SINGLE:* ]]; then
  echo "Unexpected classification of macro entry $kind" >&2
  exit 1
fi
