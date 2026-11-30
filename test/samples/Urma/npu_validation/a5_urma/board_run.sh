#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --reserved ]]; then
    # TaskQueue supplies physical IDs. ACL ranks 0 and 1 address the two
    # devices in this mask, even when the reservation is non-contiguous.
    if [[ -z "${TASKQUEUE_INSIDE:-}" || ! "${TASK_DEVICE:-}" =~ ^([0-9]+),([0-9]+)(,[0-9]+)*$ ]]; then
        echo "A5 URMA requires at least two TaskQueue devices (TASK_DEVICE=${TASK_DEVICE:-unset})" >&2
        exit 1
    fi
    first="${BASH_REMATCH[1]}"
    second="${BASH_REMATCH[2]}"
    [[ "${first}" != "${second}" ]] || { echo "A5 URMA requires distinct devices" >&2; exit 1; }
    export ASCEND_RT_VISIBLE_DEVICES="${first},${second}"
    # The nightly systemd service may already run as root. OpenMPI requires
    # an explicit opt-in from that user, including inside a reservation.
    if (( EUID == 0 )); then
        export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
    fi
    echo "Running A5 URMA on TaskQueue devices ${ASCEND_RT_VISIBLE_DEVICES}"
    exec timeout --kill-after=10s 120s mpirun -n 2 "${2:?pass the URMA executable}"
fi

kernel_cpp="${1:?pass the PTOAS-generated C++ source}"
output_dir="${2:?pass the output directory}"
isa_root="${3:?pass the PTO-ISA checkout}"
stage="${4:?pass build or run}"

cmake -S "${script_dir}" -B "${output_dir}" -DCMAKE_CXX_COMPILER="$(command -v bisheng)" \
    -DPTO_URMA_GENERATED_CPP="${kernel_cpp}" -DPTO_ISA_ROOT="${isa_root}" -DPTO_URMA_GATHER_PATH=scalar
cmake --build "${output_dir}" --target urma_gather
[[ "${stage}" == run ]] || exit 0

binary="$(cd "${output_dir}" && pwd)/urma_gather"
if [[ -n "${TASKQUEUE_INSIDE:-}" ]]; then
    bash "${script_dir}/board_run.sh" --reserved "${binary}" | tee "${output_dir}/urma-run.log"
else
    # The compound command keeps TaskQueue from appending a --device argument.
    printf -v cmd 'cd %q && exec bash %q --reserved %q' "${output_dir}" "${script_dir}/board_run.sh" "${binary}"
    task_env=(--env LD_LIBRARY_PATH --env PATH)
    for var in MPI_LIB_PATH ASCEND_VISIBLE_DEVICES; do
        [[ -z "${!var:-}" ]] || task_env+=(--env "${var}")
    done
    task-submit --device auto --device-num 2 --timeout 600 --max-time 150 "${task_env[@]}" --run "${cmd}" \
        2>&1 | tee "${output_dir}/urma-run.log"
fi
grep -Fxq 'A5 URMA Gather and Scatter verification passed' "${output_dir}/urma-run.log"
