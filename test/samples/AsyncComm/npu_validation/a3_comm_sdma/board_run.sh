#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail
kernel_cpp="${1:?pass the generated C++ source}"
output_dir="${2:?pass the output directory}"
isa_root="${3:?pass the PTO-ISA checkout}"
stage="${4:?pass build or run}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "${output_dir}"
output_dir="$(cd "${output_dir}" && pwd)"
bisheng -std=c++17 -O2 -xcce --cce-aicore-arch=dav-c220-vec -DMEMORY_BASE -Xhost-start -Xhost-end \
    -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false \
    -I"${isa_root}/include" -I"${ASCEND_HOME_PATH}/include" -I"$(dirname "${kernel_cpp}")" \
    -c "${script_dir}/SdmaSmoke.cpp" -o "${output_dir}/SdmaSmoke.o"
binary="${output_dir}/a3_comm_sdma"
bisheng --cce-fatobj-link "${output_dir}/SdmaSmoke.o" -L"${ASCEND_HOME_PATH}/lib64" \
    -lascendcl -lnnopbase -ldl -lrt -lruntime -lstdc++ -o "${binary}"

if [[ "${stage}" != run ]]; then
    exit 0
fi
if [[ -n "${TASKQUEUE_INSIDE:-}" ]] || "${binary}" --has-nightly-devices; then
    exec timeout --kill-after=10s 120s "${binary}"
fi
if ! command -v task-submit >/dev/null 2>&1; then
    echo "A3 SDMA requires task-submit to reserve a device" >&2
    exit 1
fi
printf -v command 'cd %q && exec ./a3_comm_sdma' "${output_dir}"
task_env=(--env LD_LIBRARY_PATH)
for mask in ASCEND_VISIBLE_DEVICES ASCEND_RT_VISIBLE_DEVICES; do
    if [[ -n "${!mask:-}" ]]; then
        task_env+=(--env "${mask}")
    fi
done
task-submit --device auto --timeout 180 --max-time 120 "${task_env[@]}" --run "${command}" \
    2>&1 | tee "${output_dir}/task.log"
grep -Fxq "A3 SDMA TPUT_ASYNC/TGET_ASYNC verification passed" "${output_dir}/task.log"
