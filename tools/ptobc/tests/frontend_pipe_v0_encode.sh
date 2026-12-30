#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

PTOBC_BIN=${PTOBC_BIN:-}
if [[ -z "${PTOBC_BIN}" ]]; then
  echo "error: PTOBC_BIN not set" >&2
  exit 2
fi

TESTDATA_DIR=${TESTDATA_DIR:-}
if [[ -z "${TESTDATA_DIR}" ]]; then
  echo "error: TESTDATA_DIR not set" >&2
  exit 2
fi

IN="${TESTDATA_DIR}/frontend_pipe_v0_roundtrip.pto"
OUT_DIR=${OUT_DIR:-"${PWD}/ptobc_frontend_pipe_out"}
mkdir -p "${OUT_DIR}"

BC="${OUT_DIR}/frontend_pipe_v0_roundtrip.ptobc"
ROUNDTRIP="${OUT_DIR}/frontend_pipe_v0_roundtrip.roundtrip.pto"

"${PTOBC_BIN}" encode "${IN}" -o "${BC}"
"${PTOBC_BIN}" decode "${BC}" -o "${ROUNDTRIP}"

grep -F "pto.reserve_buffer" "${ROUNDTRIP}" >/dev/null
grep -F "pto.import_reserved_buffer" "${ROUNDTRIP}" >/dev/null
grep -F "pto.aic_initialize_pipe" "${ROUNDTRIP}" >/dev/null
grep -F "pto.aiv_initialize_pipe" "${ROUNDTRIP}" >/dev/null
grep -F "pto.tpush_to_aiv" "${ROUNDTRIP}" >/dev/null
grep -F "pto.tpush_to_aic" "${ROUNDTRIP}" >/dev/null
grep -F "pto.tpop_from_aiv" "${ROUNDTRIP}" >/dev/null
grep -F "pto.tpop_from_aic" "${ROUNDTRIP}" >/dev/null
grep -F "pto.tfree_from_aiv(" "${ROUNDTRIP}" >/dev/null
grep -F "pto.tfree_from_aic(" "${ROUNDTRIP}" >/dev/null

# Scalar control messages use generic v0 records for control initialization.
CTRL_IN="${TESTDATA_DIR}/../../../test/lit/pto/ctrl_pipe_scope.pto"
"${PTOBC_BIN}" encode "${CTRL_IN}" -o "${OUT_DIR}/ctrl.ptobc"
"${PTOBC_BIN}" decode "${OUT_DIR}/ctrl.ptobc" -o "${OUT_DIR}/ctrl.pto"
grep -F "#pto.ctrl_pipe<" "${OUT_DIR}/ctrl.pto" >/dev/null
grep -F "pto.tpop_from_aiv" "${OUT_DIR}/ctrl.pto" | grep -F "i32" >/dev/null
"${PTOBC_BIN}" encode "${OUT_DIR}/ctrl.pto" -o "${OUT_DIR}/ctrl.again.ptobc"

INTERNAL_IN="${TESTDATA_DIR}/../../../test/lit/pto/ctrl_pipe_internal_a5.pto"
"${PTOBC_BIN}" encode "${INTERNAL_IN}" -o "${OUT_DIR}/internal.ptobc"
"${PTOBC_BIN}" decode "${OUT_DIR}/internal.ptobc" -o "${OUT_DIR}/internal.pto"
for token in pto.initialize_ctrl_pipe pto.tpush_ctrl pto.tpop_ctrl 'channel = "outer"' \
             'peer_func = @cube_outer' 'peer_func = @vec_outer'; do
  grep -F "${token}" "${OUT_DIR}/internal.pto" >/dev/null
done
"${PTOBC_BIN}" encode "${OUT_DIR}/internal.pto" -o "${OUT_DIR}/internal.again.ptobc"
