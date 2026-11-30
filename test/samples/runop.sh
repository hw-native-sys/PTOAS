#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -uo pipefail   # 注意：去掉 -e，避免失败直接退出整个脚本

BASE_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(cd -- "${BASE_DIR}/../.." && pwd)"

# build.sh persists this marker because its exported environment does not
# survive into the later PreSmoke sample step.
PTOAS_PRESMOKE_SKIP_RUNOP_MARKER="${PTOAS_PRESMOKE_SKIP_RUNOP_MARKER:-${REPO_ROOT}/build/.skip-presmoke-runop}"
if [[ -f "${PTOAS_PRESMOKE_SKIP_RUNOP_MARKER}" ]]; then
  echo "PreSmoke runop smoke skipped: ${PTOAS_PRESMOKE_SKIP_RUNOP_MARKER}"
  echo "========== SUMMARY =========="
  echo "OK=0  FAIL=0  SKIP=0"
  echo "============================="
  exit 0
fi

# Allow overriding tool/python explicitly:
#   PTOAS_BIN=/path/to/ptoas PYTHON_BIN=/path/to/python ./runop.sh all
PTOAS_BIN="${PTOAS_BIN:-}"
PTOBC_BIN="${PTOBC_BIN:-}"
PYTHON_BIN="${PYTHON_BIN:-}"
PTOAS_OUT_DIR="${PTOAS_OUT_DIR:-}"
PTO_BUILD_DIR="${PTO_BUILD_DIR:-}"
PTOAS_ENABLE_INSERT_SYNC="${PTOAS_ENABLE_INSERT_SYNC:-1}"
PTOAS_FLAGS="${PTOAS_FLAGS:-}"
PTOAS_SKIP_CASES="${PTOAS_SKIP_CASES:-}"
PTOAS_SAMPLE_JOBS="${PTOAS_SAMPLE_JOBS:-1}"
PTOAS_SKIP_CASES_NORM="$(printf '%s\n' "${PTOAS_SKIP_CASES}" | tr ',[:space:]' '\n' | awk 'NF')"
MODEL_PTO_DIRS=""
for model_path in "${BASE_DIR}"/Qwen* "${BASE_DIR}"/Deepseek*; do
  [[ -d "${model_path}" ]] || continue
  model_name="$(basename "${model_path}")"
  case "${model_name}" in
    *A3|*A5)
      if find "${model_path}" -type f -name '*.pto' -print -quit | grep -q .; then
        MODEL_PTO_DIRS+=" ${model_name}"
      fi
      ;;
  esac
done
PTO_PTO_DIRS="${PTO_PTO_DIRS:-Sync${MODEL_PTO_DIRS} CommSync AsyncComm Urma Img2col ConvPipeline \
Prelu Rem Rems Gemvmx MatmulMxLowPrecision MatmulMxScaleExtract TquantMx TquantMxDn Movfp \
Interleave DeInterleave PairReduceSum}"
ENABLE_BC=0

usage() {
  cat <<EOF
Usage:
  $0 [--enablebc] -t <name>   # e.g. -t Shls  -> run all .py in folder Shls
  $0 [--enablebc] all         # traverse every subfolder, run all .py under each
  $0 --enablebc               # alias for: $0 --enablebc all

Env:
  PTOAS_BIN   # path to ptoas executable (optional)
  PTOBC_BIN   # path to ptobc executable (optional)
  PYTHON_BIN  # python executable to run samples (optional)
  PTOAS_OUT_DIR  # where generated *.mlir/*.cpp go (optional; defaults to a temp dir)
  PTO_BUILD_DIR  # build directory root that contains tools/ptobc (optional)
  PTOAS_FLAGS  # extra flags passed to ptoas (e.g. --enable-insert-sync)
  PTOAS_ENABLE_INSERT_SYNC  # 1 to append --enable-insert-sync to PTOAS_FLAGS (default: 1)
  PTOAS_SKIP_CASES  # comma/space-separated testcase basenames to skip while generating outputs
  PTOAS_SAMPLE_JOBS  # number of sample directories to process concurrently (default: 1)
  PTO_PTO_DIRS  # space-separated dirs to run .pto directly (default: Sync, every Qwen*/Deepseek* A3/A5 model dir, and the legacy direct-PTO dirs)

Flags:
  --enablebc  # enable: python -> .pto -> ptobc -> .pto -> ptoas
EOF
  exit 1
}

ucfirst() {
  local s="$1"
  local first="${s:0:1}"
  local rest="${s:1}"
  printf '%s%s\n' "$(printf '%s' "$first" | tr '[:lower:]' '[:upper:]')" "$rest"
}

lcfirst() {
  local s="$1"
  local first="${s:0:1}"
  local rest="${s:1}"
  printf '%s%s\n' "$(printf '%s' "$first" | tr '[:upper:]' '[:lower:]')" "$rest"
}

# Declare directory-wide requirements here so `all` can filter before counting cases.
sample_dir_arch() {
  case "$1" in
    TPipe|TAxpy|TColArgMax|TColArgMin|TConcatIdx|\
      TRowArgMax|TRowArgMin|Qwen*A3|Deepseek*A3) printf 'a3\n' ;;
    Qwen*A5|Deepseek*A5|MatmulMxScaleExtract|Img2col|ConvPipeline|TquantMx|TquantMxDn|Interleave|DeInterleave|\
      PairReduceSum|Histogram|Random|Urma) printf 'a5\n' ;;
  esac
}

generation_case_is_skipped() {
  local testcase="${1%-pto}"
  local item

  while IFS= read -r item; do
    [[ -n "${item}" && "${item}" == "${testcase}" ]] && return 0
  done <<< "${PTOAS_SKIP_CASES_NORM}"
  return 1
}

resolve_ptoas_bin() {
  if [[ -n "${PTOAS_BIN}" ]]; then
    local override
    override="$(command -v "${PTOAS_BIN}" 2>/dev/null || true)"
    if [[ -n "${override}" && -x "${override}" ]]; then
      echo "${override}"
      return 0
    fi
    return 1
  fi

  local cand
  cand="$(command -v ptoas 2>/dev/null || true)"
  [[ -n "$cand" && -x "$cand" ]] && { echo "$cand"; return 0; }

  echo ""
  return 1
}

resolve_python_bin() {
  if [[ -n "${PYTHON_BIN}" ]]; then
    echo "${PYTHON_BIN}"
    return 0
  fi
  local cand
  cand="$(command -v python 2>/dev/null || true)"
  [[ -n "$cand" ]] && { echo "$cand"; return 0; }
  cand="$(command -v python3 2>/dev/null || true)"
  [[ -n "$cand" ]] && { echo "$cand"; return 0; }
  echo ""
  return 1
}

resolve_ptobc_bin() {
  if [[ -n "${PTOBC_BIN}" ]]; then
    echo "${PTOBC_BIN}"
    return 0
  fi

  local cand
  if [[ -n "${PTO_BUILD_DIR}" ]]; then
    cand="${PTO_BUILD_DIR}/tools/ptobc/ptobc"
    [[ -x "$cand" ]] && { echo "$cand"; return 0; }
    cand="${PTO_BUILD_DIR}/bin/ptobc"
    [[ -x "$cand" ]] && { echo "$cand"; return 0; }
  fi
  cand="${BASE_DIR}/../../build/tools/ptobc/ptobc"
  [[ -x "$cand" ]] && { echo "$cand"; return 0; }
  cand="${BASE_DIR}/../../build/bin/ptobc"
  [[ -x "$cand" ]] && { echo "$cand"; return 0; }
  cand="${BASE_DIR}/../../../../build/bin/ptobc"
  [[ -x "$cand" ]] && { echo "$cand"; return 0; }
  cand="$(command -v ptobc 2>/dev/null || true)"
  [[ -n "$cand" && -x "$cand" ]] && { echo "$cand"; return 0; }

  echo ""
  return 1
}

copy_validation_assets() {
  local sample_dir="$1"
  local out_root="$2"
  local out_sample_dir="$3"
  local asset rel

  if [[ -f "${BASE_DIR}/validation_runtime.py" ]]; then
    cp -f "${BASE_DIR}/validation_runtime.py" "${out_root}/validation_runtime.py"
  fi

  for asset in "${sample_dir}"/*_golden.py "${sample_dir}"/*_compare.py "${sample_dir}"/*_golden_*.py; do
    [[ -f "$asset" ]] || continue
    cp -f "$asset" "${out_sample_dir}/"
  done

  if [[ -d "${sample_dir}/npu_validation" ]]; then
    while IFS= read -r -d '' asset; do
      rel="${asset#${sample_dir}/}"
      mkdir -p "${out_sample_dir}/$(dirname "${rel}")"
      cp -f "$asset" "${out_sample_dir}/${rel}"
    done < <(find "${sample_dir}/npu_validation" -type f \( \
      -name 'golden.py' -o -name 'compare.py' -o -name 'board_run.sh' -o -name 'DeviceBuffer.cpp' -o -name 'SdmaSmoke.cpp' \
      \) -print0)
  fi
  if [[ "${sample_dir}" == "${BASE_DIR}/Urma" ]]; then
    cp "${BASE_DIR}/../comm/urma_gather/"{CMakeLists.txt,urma_gather.cpp} \
      "${out_sample_dir}/npu_validation/a5_urma/"
  fi
}

direct_pto_files() {
  local sample_dir="$1"
  find "${sample_dir}" -type f -name '*.pto' \
    ! -path '*/npu_validation/*' \
    ! -name '*-pto-ir.pto' -print0
}

process_one_dir() {
  local A="$1" # folder name (e.g. Abs)
  local out_dir="$2"
  local dir ptoas ptobc python out_subdir model_arch="" required_arch
  dir="${BASE_DIR}/${A}"
  out_subdir="${out_dir}/${A}"
  case "${A}" in
    Qwen*A3|Deepseek*A3) model_arch="a3" ;;
    Qwen*A5|Deepseek*A5) model_arch="a5" ;;
  esac
  required_arch="$(sample_dir_arch "${A}")"
  mkdir -p "${out_subdir}"
  copy_validation_assets "${dir}" "${out_dir}" "${out_subdir}"

  ptoas="$(resolve_ptoas_bin)"
  ptobc="$(resolve_ptobc_bin)"
  python="$(resolve_python_bin)"
  local use_ptobc_roundtrip=0
  if [[ "${ENABLE_BC}" == "1" ]]; then
    use_ptobc_roundtrip=1
  fi
  if [[ -n "${model_arch}" ]]; then
    use_ptobc_roundtrip=0
  fi
  local -a ptoas_flags=()
  if [[ -n "${PTOAS_FLAGS}" ]]; then
    # shellcheck disable=SC2206
    ptoas_flags=(${PTOAS_FLAGS})
  fi
  if [[ "${PTOAS_ENABLE_INSERT_SYNC}" == "1" ]]; then
    local has_insync=0
    if ((${#ptoas_flags[@]})); then
      for f in "${ptoas_flags[@]}"; do
        if [[ "$f" == "--enable-insert-sync" ]]; then
          has_insync=1
          break
        fi
      done
    fi
    [[ $has_insync -eq 1 ]] || ptoas_flags+=(--enable-insert-sync)
  fi

  local target_arch="a3"
  local has_pto_arch_override=0
  local has_pto_level_override=0
  if ((${#ptoas_flags[@]})); then
    for ((idx=0; idx<${#ptoas_flags[@]}; ++idx)); do
      if [[ "${ptoas_flags[idx]}" == "--pto-arch" && $((idx + 1)) -lt ${#ptoas_flags[@]} ]]; then
        target_arch="${ptoas_flags[idx + 1]}"
        has_pto_arch_override=1
      elif [[ "${ptoas_flags[idx]}" == --pto-arch=* ]]; then
        target_arch="${ptoas_flags[idx]#--pto-arch=}"
        has_pto_arch_override=1
      elif [[ "${ptoas_flags[idx]}" == "--pto-level" && $((idx + 1)) -lt ${#ptoas_flags[@]} ]]; then
        has_pto_level_override=1
      elif [[ "${ptoas_flags[idx]}" == --pto-level=* ]]; then
        has_pto_level_override=1
      fi
    done
  fi
  if [[ "${required_arch}" == "a5" ]]; then
    if [[ $has_pto_arch_override -eq 0 ]]; then
      ptoas_flags+=(--pto-arch a5)
      target_arch="a5"
    fi
    if [[ ( "${model_arch}" == "a5" || "${A}" == "MatmulMxScaleExtract" ) && $has_pto_level_override -eq 0 ]]; then
      ptoas_flags+=(--pto-level=level3)
    fi
  elif [[ "${required_arch}" == "a3" ]]; then
    if [[ -n "${model_arch}" && $has_pto_level_override -eq 0 ]]; then
      ptoas_flags+=(--pto-level=level3)
    fi
  fi

  local soc_lc="${SOC_VERSION:-}"
  soc_lc="$(printf '%s' "${soc_lc}" | tr '[:upper:]' '[:lower:]')"

  local target_arch_lc
  target_arch_lc="$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')"
  local expected_vec_barrier="pipe_barrier(PIPE_V)"
  local skip_vec_barrier=0
  if [[ "${target_arch_lc}" == "a5" ]]; then
    skip_vec_barrier=1
  fi

  local -a ptoas_cmd_base=("$ptoas")
  if (( ${#ptoas_flags[@]} )); then
    ptoas_cmd_base+=("${ptoas_flags[@]}")
  fi

  if [[ -z "$ptoas" || ! -x "$ptoas" ]]; then
    echo -e "${A}\tFAIL\tMissing ptoas command (install PTOAS or set PTOAS_BIN)"
    return 0
  fi
  if [[ -z "$python" || ! -x "$python" ]]; then
    echo -e "${A}\tFAIL\tMissing python: PYTHON_BIN (python/python3 not found)"
    return 0
  fi
  if [[ $use_ptobc_roundtrip -eq 1 ]] && [[ -z "$ptobc" || ! -x "$ptobc" ]]; then
    echo -e "${A}\tFAIL\tMissing executable: PTOBC_BIN (searched common paths)"
    return 0
  fi
  if [[ ! -d "$dir" ]]; then
    echo -e "${A}\tSKIP\tMissing dir: $dir"
    return 0
  fi
  if [[ "${required_arch}" == "a3" && "${target_arch_lc}" != "a3" ]]; then
    local direct_case
    while IFS= read -r -d '' direct_case; do
      echo -e "${A}($(basename "$direct_case"))\tSKIP\trequires --pto-arch=a3"
    done < <(direct_pto_files "$dir")
    return 0
  fi
  if [[ "${required_arch}" == "a3" && -n "${soc_lc}" && ( "${soc_lc}" == *"a5"* || "${soc_lc}" == *"950"* ) ]]; then
    local direct_case
    while IFS= read -r -d '' direct_case; do
      echo -e "${A}($(basename "$direct_case"))\tSKIP\trequires A3 target SOC"
    done < <(direct_pto_files "$dir")
    return 0
  fi
  if [[ "${required_arch}" == "a5" && "${target_arch_lc}" != "a5" ]]; then
    local direct_case
    while IFS= read -r -d '' direct_case; do
      echo -e "${A}($(basename "$direct_case"))\tSKIP\trequires --pto-arch=a5"
    done < <(direct_pto_files "$dir")
    return 0
  fi
  if [[ "${required_arch}" == "a5" && -n "${soc_lc}" && "${soc_lc}" != *"a5"* && "${soc_lc}" != *"950"* ]]; then
    local direct_case
    while IFS= read -r -d '' direct_case; do
      echo -e "${A}($(basename "$direct_case"))\tSKIP\trequires A5 target SOC"
    done < <(direct_pto_files "$dir")
    return 0
  fi

  # Run every .py file in this directory (no requirement that name matches folder).
  local f mlir ptobc_file decoded_pto cpp base overall=0
  for f in "$dir"/*.py; do
    [[ -f "$f" ]] || continue
    case "$(basename "$f")" in
      *_golden.py|*_compare.py|*_golden_*.py)
        continue
        ;;
    esac
    base="$(basename "$f" .py)"
    local sample_arch="$target_arch_lc"
    local -a sample_ptoas_cmd_base=("${ptoas_cmd_base[@]}")
    case "$base" in
      tpipe_identity|tpipe_v2c)
        if [[ -n "$soc_lc" && "$soc_lc" != *a5* && "$soc_lc" != *950* ]] ||
           [[ $has_pto_arch_override -eq 1 && "$sample_arch" != a5 ]]; then
          echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a5"
          continue
        fi
        if [[ $has_pto_arch_override -eq 0 ]]; then
          sample_arch=a5
          sample_ptoas_cmd_base+=(--pto-arch a5)
        fi
        ;;
    esac
    if generation_case_is_skipped "${base}"; then
      echo -e "${A}(${base}.py)\tSKIP\tlisted in PTOAS_SKIP_CASES"
      continue
    fi
    if [[ -f "${dir}/${base}-pto.pto" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\tprefer checked-in direct PTO sample: ${base}-pto.pto"
      continue
    fi
    local expect_fail=0
    case "$base" in
      *_invalid|*_xfail) expect_fail=1 ;;
    esac

    # A5-only sample: buffer-id synchronization ops lower to CCEC get_buf/rls_buf
    # intrinsics, which are not supported on older SoCs (e.g. Ascend910(A3)).
    # Skip this python sample unless SOC_VERSION indicates an A5 target.
    if [[ "$base" == "test_a5_buf_sync" ]]; then
      soc="${SOC_VERSION:-}"
      soc_lc="$(printf '%s' "${soc}" | tr '[:upper:]' '[:lower:]')"
      if [[ "$soc_lc" != *"a5"* && "$soc_lc" != *"950"* ]]; then
        echo -e "${A}(${base}.py)\tSKIP\trequires A5 (set SOC_VERSION to A5/950)"
        continue
      fi
    fi
    # Cases the A5 runop environment cannot handle yet. Random/Histogram declare
    # A5-only ops but carry no arch declaration, Sync/tpipe_* fail inside ptoas,
    # and the AsyncComm / TPrefetchAsync cases are timing sensitive on the A5
    # runner. Keep them visible as SKIP on A5 and run them unchanged elsewhere.
    if [[ ( "${soc_lc}" == *"a5"* || "${soc_lc}" == *"950"* ) ]]; then
      case "$base" in
        random|histogram|tpipe_identity|tpipe_v2c|async_comm|tget_async_kernel_impl_like|tput_async_kernel_impl_like|tprefetch_async_binding)
          echo -e "${A}(${base}.py)\tSKIP\tA5 target not supported yet"
          continue
          ;;
      esac
    fi
    # Inter-core sync regression samples are arch-specific.
    if [[ "$base" == "test_intercore_sync_a5" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a5" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a5"
      continue
    fi
    if [[ "$base" == "test_intercore_sync_a5_dyn" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a5" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a5"
      continue
    fi
    if [[ "$base" == "test_intercore_sync_a5_functional" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a5" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a5"
      continue
    fi
    if [[ "$base" == "test_intercore_sync_a5_ptoisa_vec" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a5" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a5"
      continue
    fi
    if [[ ( "$base" == "gemvmx" || "$base" == "matmul_mx_low_precision" ) && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a5" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a5"
      continue
    fi
    if [[ "$base" == "test_intercore_sync_a3" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a3" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a3"
      continue
    fi
    if [[ "$base" == "test_intercore_sync_a3_dyn" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a3" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a3"
      continue
    fi
    if [[ "$base" == "test_intercore_sync_a3_modes" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a3" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a3"
      continue
    fi
    if [[ "$base" == "test_intercore_sync_a3_missing_setffts" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" != "a3" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a3"
      continue
    fi
    if [[ ( "$base" == "test_tmov_col_major_16x1_align_a5" || \
            "$base" == "test_tmov_row_major_1x16_control_a5" || \
            "$base" == "decode_projection_incore_0" || \
            "$base" == "rmsnorm_incore_0" ) && \
          "${target_arch_lc}" != "a5" ]]; then
      echo -e "${A}(${base}.py)\tSKIP\trequires --pto-arch=a5"
      continue
    fi

    # Some samples are expected to fail depending on the selected ptoas flags.
    #
    # alloc_tile_addr.py uses `pto.alloc_tile addr=...`, which is only accepted
    # by the ptoas tool when assembling at Level-3.
    if [[ "$base" == "alloc_tile_addr" ]]; then
      local has_level3=0
      if ((${#ptoas_flags[@]})); then
        for ((i=0; i<${#ptoas_flags[@]}; i++)); do
          if [[ "${ptoas_flags[$i]}" == "--pto-level=level3" ]]; then
            has_level3=1
            break
          fi
          if [[ "${ptoas_flags[$i]}" == "--pto-level" ]]; then
            if (( i + 1 < ${#ptoas_flags[@]} )) && [[ "${ptoas_flags[$((i+1))]}" == "level3" ]]; then
              has_level3=1
              break
            fi
          fi
        done
      fi
      [[ $has_level3 -eq 1 ]] || expect_fail=1
    fi
    if [[ "$base" == "test_intercore_sync_a3_missing_setffts" && "$(printf '%s' "$target_arch" | tr '[:upper:]' '[:lower:]')" == "a3" ]]; then
      expect_fail=1
    fi
    mlir="${out_subdir}/${base}-pto-ir.pto"
    cpp="${out_subdir}/${base}-pto.cpp"

    if ! PTOAS_SAMPLE_ARCH="${sample_arch}" "$python" "$f" > "$mlir"; then
      if [[ $expect_fail -eq 1 ]]; then
        echo -e "${A}(${base}.py)\tXFAIL\tpython failed as expected"
        continue
      fi
      echo -e "${A}(${base}.py)\tFAIL\tpython failed: ${base}.py"
      overall=1
      continue
    fi

    local pto_input="$mlir"
    ptobc_file="${out_subdir}/${base}.ptobc"
    decoded_pto="${out_subdir}/${base}-roundtrip.pto"
    local sample_use_ptobc_roundtrip="$use_ptobc_roundtrip"
    # TODO(ptobc): alloc_tile addr operand is required by ptoas level3 for
    # these A5 repro/control samples, but ptobc v0 currently rejects this
    # form with "operand count mismatch for op: pto.alloc_tile".
    #
    # tcvt.py exercises explicit sat_mode coverage. Keep it in the generic
    # roundtrip path once ptobc v0 understands the current tcvt schema.
    if [[ "$base" == "test_tmov_col_major_16x1_align_a5" || \
          "$base" == "test_tmov_row_major_1x16_control_a5" || \
          "$base" == "decode_projection_incore_0" || \
          "$base" == "rmsnorm_incore_0" || \
          "$base" == "tprefetch_async_binding" || \
          "$base" == "syncall_binding" ]]; then
      sample_use_ptobc_roundtrip=0
    fi
    if [[ $sample_use_ptobc_roundtrip -eq 1 ]]; then
      # Allow generic escape for ops that are not yet in the compact v0 opcode table.
      if ! PTOBC_ALLOW_GENERIC=1 "$ptobc" encode "$mlir" -o "$ptobc_file" >/dev/null 2>&1; then
        if [[ $expect_fail -eq 1 ]]; then
          echo -e "${A}(${base}.py)\tXFAIL\tptobc encode failed as expected"
          continue
        fi
        echo -e "${A}(${base}.py)\tFAIL\tptobc encode failed: $(basename "$mlir")"
        overall=1
        continue
      fi
      if ! "$ptobc" decode "$ptobc_file" -o "$decoded_pto" >/dev/null 2>&1; then
        if [[ $expect_fail -eq 1 ]]; then
          echo -e "${A}(${base}.py)\tXFAIL\tptobc decode failed as expected"
          continue
        fi
        echo -e "${A}(${base}.py)\tFAIL\tptobc decode failed: $(basename "$ptobc_file")"
        overall=1
        continue
      fi
      pto_input="$decoded_pto"
    fi

    # Write output via -o to avoid mixing debug prints with generated C++.
    local -a ptoas_cmd=("${sample_ptoas_cmd_base[@]}" "$pto_input" -o "$cpp")
    if [[ "$base" == "syncall_binding" ]]; then
      local sample_has_level3=0
      for ((i=0; i<${#ptoas_cmd[@]}; i++)); do
        if [[ "${ptoas_cmd[$i]}" == "--pto-level=level3" ]]; then
          sample_has_level3=1
          break
        fi
        if [[ "${ptoas_cmd[$i]}" == "--pto-level" ]]; then
          if (( i + 1 < ${#ptoas_cmd[@]} )) && [[ "${ptoas_cmd[$((i+1))]}" == "level3" ]]; then
            sample_has_level3=1
            break
          fi
        fi
      done
      if [[ $sample_has_level3 -eq 0 ]]; then
        ptoas_cmd=("$ptoas")
        if (( ${#ptoas_flags[@]} )); then
          ptoas_cmd+=(--pto-level=level3 "${ptoas_flags[@]}")
        else
          ptoas_cmd+=(--pto-level=level3)
        fi
        ptoas_cmd+=("$pto_input" -o "$cpp")
      fi
    fi
    local ptoas_log="${out_subdir}/${base}-ptoas.log"
    if ! "${ptoas_cmd[@]}" >"${ptoas_log}" 2>&1; then
      if [[ $expect_fail -eq 1 ]]; then
        if [[ "$base" == "test_intercore_sync_a3_missing_setffts" ]]; then
          if ! grep -Eq "A3 inter-core sync requires explicit .*pto.set_ffts" "${ptoas_log}"; then
            echo -e "${A}(${base}.py)\tFAIL\texpected missing-set_ffts diagnostic not found"
            overall=1
            continue
          fi
        fi
        echo -e "${A}(${base}.py)\tXFAIL\tptoas failed as expected"
        continue
      fi
      echo -e "${A}(${base}.py)\tFAIL\tptoas failed: $(basename "$mlir")"
      overall=1
      continue
    fi

    if [[ $expect_fail -eq 1 ]]; then
      echo -e "${A}(${base}.py)\tFAIL\texpected failure but succeeded"
      overall=1
      continue
    fi

    # Regression guard: SubViewOp valid-shape inference must not produce 0.
    # This breaks downstream NPU compilation (e.g. vadd_pto_pingpong workspace ping/pong).
    if [[ "$base" == "vadd_pto_pingpong" ]]; then
      if grep -Fq ", 0, SLayout" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tgenerated tile has valid dim 0 (subview valid-shape bug)"
        overall=1
        continue
      fi
    fi

    # Regression guard for Issue #112:
    # `--enable-insert-sync` must not push PIPE_M -> PIPE_FIX into high event IDs
    # for the autosync tmatmulk sample, otherwise it may deadlock on Ascend NPU.
    if [[ "$base" == "tmatmulk_autosync" ]]; then
      if grep -Eq "set_flag\\(PIPE_M,[[:space:]]*PIPE_FIX,[[:space:]]*EVENT_ID[3-7]\\)" "$cpp" || \
         grep -Eq "wait_flag\\(PIPE_M,[[:space:]]*PIPE_FIX,[[:space:]]*EVENT_ID[3-7]\\)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tdeadlock signature: PIPE_M->PIPE_FIX uses EVENT_ID[3-7]"
        overall=1
        continue
      fi
    fi

    # Regression guard for per-function auto tail hint:
    # function attr `pto.auto_sync_tail_hint = "mte3-to-s-event0"` should
    # select the lightweight tail sequence instead of PIPE_ALL barrier.
    if [[ "$base" == "test_auto_sync_tail_hint" ]]; then
      if ! grep -Fq "set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing MTE3->S set_flag in tail helper"
        overall=1
        continue
      fi
      if ! grep -Fq "wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing MTE3->S wait_flag in tail helper"
        overall=1
        continue
      fi
      if ! grep -Fq "ptoas_auto_sync_tail(PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0);" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\ttail call did not select kSetWaitMte3ToSEvent0"
        overall=1
        continue
      fi

      tail_line=$(grep -n "ptoas_auto_sync_tail(PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0);" "$cpp" | tail -n1 | cut -d: -f1)
      next_return_line=$(awk -v l="$tail_line" 'NR>l && /^[[:space:]]*return;[[:space:]]*$/ {print NR; exit}' "$cpp")
      if [[ -z "${tail_line}" || -z "${next_return_line}" || $((next_return_line - tail_line)) -gt 6 ]]; then
        echo -e "${A}(${base}.py)\tFAIL\ttail call is not placed at function tail (before return)"
        overall=1
        continue
      fi
    fi

    # Regression guard: Python unified low-level sync API should dispatch to
    # both static and dynamic event-id forms.
    if [[ "$base" == "test_set_wait_unified_api" ]]; then
      if ! grep -Eq "set_flag\\(PIPE_MTE2,[[:space:]]*PIPE_MTE3,[[:space:]]*EVENT_ID2\\)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing static set_flag(..., EVENT_ID2) from unified API"
        overall=1
        continue
      fi
      if ! grep -Eq "wait_flag\\(PIPE_MTE2,[[:space:]]*PIPE_MTE3,[[:space:]]*EVENT_ID2\\)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing static wait_flag(..., EVENT_ID2) from unified API"
        overall=1
        continue
      fi
      if ! grep -Fq "static_cast<event_t>" "$cpp" && ! grep -Fq "(event_t)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing dynamic event-id cast from unified API"
        overall=1
        continue
      fi
      if ! grep -Eq "set_flag\\(PIPE_MTE2,[[:space:]]*PIPE_MTE3,[[:space:]]*v[0-9]+\\)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing dynamic set_flag(..., <var>) from unified API"
        overall=1
        continue
      fi
      if ! grep -Eq "wait_flag\\(PIPE_MTE2,[[:space:]]*PIPE_MTE3,[[:space:]]*v[0-9]+\\)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing dynamic wait_flag(..., <var>) from unified API"
        overall=1
        continue
      fi
    fi

    # Regression guard: intra-pipe dependencies must be serialized by a
    # per-pipe barrier (PyPTO expects `bar_v` / `bar_m` behavior).
    if [[ "$base" == "test_inject_sync_intra_pipe_barrier" ]]; then
      if [[ "${skip_vec_barrier}" == "1" ]]; then
        if grep -Fq "pipe_barrier(PIPE_V)" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tunexpected pipe_barrier(PIPE_V) on A5"
          overall=1
          continue
        fi
      else
        if ! grep -Fq "${expected_vec_barrier}" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing ${expected_vec_barrier} for intra-pipe dependency"
          overall=1
          continue
        fi
      fi
    fi

    # Inter-core sync regression: A3/A5 must lower pto.sync.set/wait to
    # architecture-specific ISA interfaces.
    if [[ "$base" == "test_intercore_sync_a3" ]]; then
      if ! grep -Fq "set_ffts_base_addr(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing set_ffts_base_addr() lowering"
        overall=1
        continue
      fi
      if ! grep -Fq "ffts_cross_core_sync(PIPE_MTE3" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A3 sync.set lowering to ffts_cross_core_sync"
        overall=1
        continue
      fi
      if ! grep -Fq "getFFTSMsg(FFTS_MODE_VAL," "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A3 getFFTSMsg(FFTS_MODE_VAL, ...) encoding"
        overall=1
        continue
      fi
      if ! grep -Fq "wait_flag_dev(3)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A3 sync.wait lowering to wait_flag_dev(event_id)"
        overall=1
        continue
      fi
      if grep -Fq "wait_flag_dev(PIPE_" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected wait_flag_dev(pipe, event_id) lowering on A3"
        overall=1
        continue
      fi
    fi
    if [[ "$base" == "test_intercore_sync_a5" ]]; then
      if ! grep -Fq "#if defined(__DAV_CUBE__)" "$cpp" || ! grep -Fq "#if defined(__DAV_VEC__)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing mixed __DAV_CUBE__/__DAV_VEC__ section guards"
        overall=1
        continue
      fi
      if ! grep -Fq "set_intra_block(PIPE_FIX, 0)" "$cpp" || ! grep -Fq "set_intra_block(PIPE_FIX, 16)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A5 cube-side explicit set_intra_block(PIPE_FIX, id/id+16)"
        overall=1
        continue
      fi
      if ! grep -Fq "wait_intra_block(PIPE_MTE3, 0)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A5 vec-side wait_intra_block(PIPE_MTE3, 0)"
        overall=1
        continue
      fi
      if grep -Fq "ffts_cross_core_sync(" "$cpp" || grep -Fq "wait_flag_dev(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected A3-style inter-core sync call in A5 output"
        overall=1
        continue
      fi
    fi
    if [[ "$base" == "test_intercore_sync_a5_functional" ]]; then
      if ! grep -Fq "#if defined(__DAV_CUBE__)" "$cpp" || ! grep -Fq "#if defined(__DAV_VEC__)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing mixed __DAV_CUBE__/__DAV_VEC__ section guards"
        overall=1
        continue
      fi
      if ! grep -Fq "set_intra_block(PIPE_FIX, 0)" "$cpp" || ! grep -Fq "set_intra_block(PIPE_FIX, 16)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A5 cube-side explicit set_intra_block(PIPE_FIX, id/id+16)"
        overall=1
        continue
      fi
      if ! grep -Fq "wait_intra_block(PIPE_MTE3, 0)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A5 vec-side wait_intra_block(PIPE_MTE3, 0)"
        overall=1
        continue
      fi
      if grep -Fq "ffts_cross_core_sync(" "$cpp" || grep -Fq "wait_flag_dev(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected A3-style inter-core sync call in A5 output"
        overall=1
        continue
      fi
    fi
    if [[ "$base" == "test_intercore_sync_a5_ptoisa_vec" ]]; then
      if ! grep -Fq "#if defined(__DAV_CUBE__)" "$cpp" || ! grep -Fq "#if defined(__DAV_VEC__)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing mixed __DAV_CUBE__/__DAV_VEC__ section guards"
        overall=1
        continue
      fi
      if ! grep -Fq "set_intra_block(PIPE_FIX, 0)" "$cpp" || ! grep -Fq "set_intra_block(PIPE_FIX, 16)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing PTO-ISA-style explicit set_intra_block(PIPE_FIX, id/id+16)"
        overall=1
        continue
      fi
      if ! grep -Fq "wait_intra_block(PIPE_MTE3, 0)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing PTO-ISA-style vec-side wait_intra_block(PIPE_MTE3, 0)"
        overall=1
        continue
      fi
      if grep -Fq "ffts_cross_core_sync(" "$cpp" || grep -Fq "wait_flag_dev(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected A3-style inter-core sync call in A5 output"
        overall=1
        continue
      fi
    fi
    if [[ "$base" == "test_intercore_sync_a3_dyn" ]]; then
      if ! grep -Fq "set_ffts_base_addr(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing set_ffts_base_addr() lowering"
        overall=1
        continue
      fi
      if ! grep -Fq "ffts_cross_core_sync(PIPE_MTE3" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A3 dynamic sync.set lowering to ffts_cross_core_sync"
        overall=1
        continue
      fi
      if ! grep -Fq "getFFTSMsg(FFTS_MODE_VAL," "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A3 dynamic getFFTSMsg(FFTS_MODE_VAL, ...)"
        overall=1
        continue
      fi
      if ! grep -Eq "wait_flag_dev\\([[:space:]]*v[0-9]+\\)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A3 dynamic sync.wait lowering to wait_flag_dev(<var>)"
        overall=1
        continue
      fi
      if grep -Fq "wait_flag_dev(3)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected static wait_flag_dev(3) in dynamic test"
        overall=1
        continue
      fi
    fi
    if [[ "$base" == "test_intercore_sync_a3_modes" ]]; then
      if ! grep -Fq "set_ffts_base_addr(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing set_ffts_base_addr() lowering"
        overall=1
        continue
      fi
      if ! grep -Fq "getFFTSMsg(0," "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A3 getFFTSMsg(0, ...) lowering"
        overall=1
        continue
      fi
      if ! grep -Fq "getFFTSMsg(1," "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A3 getFFTSMsg(1, ...) lowering"
        overall=1
        continue
      fi
    fi
    if [[ "$base" == "test_intercore_sync_a5_dyn" ]]; then
      set_count=$(grep -Ec "set_intra_block\\(PIPE_FIX,[[:space:]]*v[0-9]+\\)" "$cpp" || true)
      if ! grep -Eq "set_intra_block\\(PIPE_FIX,[[:space:]]*v[0-9]+\\)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A5 dynamic sync.set lowering to set_intra_block(PIPE_FIX, <var>)"
        overall=1
        continue
      fi
      if [[ "$set_count" -ne 2 ]]; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected number of PIPE_FIX dynamic sync.set calls (expect explicit id and id+16)"
        overall=1
        continue
      fi
      if ! grep -Eq "wait_intra_block\\(PIPE_MTE3,[[:space:]]*v[0-9]+\\)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing A5 dynamic sync.wait lowering to wait_intra_block(PIPE_MTE3, <var>)"
        overall=1
        continue
      fi
      if grep -Fq "set_intra_block(PIPE_FIX, 0)" "$cpp" || grep -Fq "set_intra_block(PIPE_FIX, 16)" "$cpp" || grep -Fq "wait_intra_block(PIPE_MTE3, 0)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected static literal event-id in dynamic A5 test"
        overall=1
        continue
      fi
      if grep -Fq "ffts_cross_core_sync(" "$cpp" || grep -Fq "wait_flag_dev(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected A3-style inter-core sync call in A5 dynamic output"
        overall=1
        continue
      fi
    fi

    # A5 TMOV alignment repro/control samples:
    # - col_major 16x1 should be normalized into TRESHAPE + TMOV(row_major)
    # - row_major 1x16 control should keep direct TMOV path without reshape
    if [[ "$base" == "test_tmov_col_major_16x1_align_a5" ]]; then
      if ! grep -Eq "\\bTMOV\\(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TMOV() in col_major repro sample"
        overall=1
        continue
      fi
      if ! grep -Fq "TRESHAPE(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TRESHAPE() normalization in col_major repro sample"
        overall=1
        continue
      fi
      if ! grep -Fq "Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing 1x16 RowMajor reinterpret tile in col_major repro sample"
        overall=1
        continue
      fi
    fi
    if [[ "$base" == "test_tmov_row_major_1x16_control_a5" ]]; then
      if ! grep -Eq "\\bTMOV\\(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TMOV() in row_major control sample"
        overall=1
        continue
      fi
      if ! grep -Fq "Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing 1x16 RowMajor tile in row_major control sample"
        overall=1
        continue
      fi
      if grep -Fq "TRESHAPE(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected TRESHAPE() in row_major control sample"
        overall=1
        continue
      fi
    fi
    # A5 regressions from real kernels (decode/rmsnorm):
    # dangerous vec->vec col_major TMOV should be normalized into TRESHAPE + TMOV(row_major).
    if [[ "$base" == "decode_projection_incore_0" || "$base" == "rmsnorm_incore_0" ]]; then
      if ! grep -Fq "TRESHAPE(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TRESHAPE() normalization for col_major vec TMOV"
        overall=1
        continue
      fi
      if ! grep -Fq "Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing 1x16 RowMajor reinterpret tile after TMOV normalization"
        overall=1
        continue
      fi
    fi

    # Regression guard for issue #185: barrier_sync must support op types
    # beyond TMATMUL/TVEC and lower to the expected per-pipe barrier.
    if [[ "$base" == "test_barrier_sync" ]]; then
      if ! grep -Fq "pipe_barrier(PIPE_MTE2)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing pipe_barrier(PIPE_MTE2) lowering for barrier_sync[TLOAD]"
        overall=1
        continue
      fi
      if ! grep -Fq "pipe_barrier(PIPE_MTE3)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing pipe_barrier(PIPE_MTE3) lowering for barrier_sync[TSTORE_VEC]"
        overall=1
        continue
      fi
      if [[ "${skip_vec_barrier}" == "1" ]]; then
        if grep -Fq "pipe_barrier(PIPE_V)" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tunexpected pipe_barrier(PIPE_V) lowering for barrier_sync[TVEC] on A5"
          overall=1
          continue
        fi
      else
        if ! grep -Fq "${expected_vec_barrier}" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing ${expected_vec_barrier} lowering for barrier_sync[TVEC]"
          overall=1
          continue
        fi
      fi
    fi

    # Regression guard for issue #117: vector mask must be reset for each
    # `pto.section.vector` region to avoid cross-kernel state leakage.
    # Use an existing sample (Complex/cv_region.py) that contains a vector section.
    if [[ "$base" == "cv_region" ]]; then
      if ! grep -Fq "#if defined(__DAV_VEC__)" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing __DAV_VEC__ guard"
        overall=1
        continue
      fi
      if ! grep -Fq "set_mask_norm();" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing set_mask_norm() reset"
        overall=1
        continue
      fi
      if ! grep -Fq "set_vector_mask(-1, -1);" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing set_vector_mask(-1, -1) reset"
        overall=1
        continue
      fi
    fi

    # Regression guard: bf16 tiles must lower to `bfloat16_t` in Tile<> / GlobalTensor<> templates.
    if [[ "$base" == "bf16_tile" ]]; then
      if ! grep -Fq "GlobalTensor<bfloat16_t" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tbf16 GlobalTensor element type is not bfloat16_t"
        overall=1
        continue
      fi
      if ! grep -Eq "Tile<[^>]*, bfloat16_t," "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tbf16 Tile element type is not bfloat16_t"
        overall=1
        continue
      fi
    fi

    # Regression guard for Issue #174:
    # Explicit layout on make_tensor_view must be preserved and reflected in the
    # emitted GlobalTensor layout parameter.
    if [[ "$base" == "tensor_view_layout_dn" ]]; then
      if ! grep -Fq "pto::Layout::DN" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing pto::Layout::DN in emitted GlobalTensor"
        overall=1
        continue
      fi
    fi

    # Regression guard for Issue #207:
    # SSA `pto.treshape` must lower to a single
    # `TRESHAPE(dst, src)` instead of an invalid Tile-to-pointer cast sequence.
    if [[ "$base" == "reshape" ]]; then
      if ! grep -Fq "TRESHAPE(" "$cpp"; then
        echo -e "${A}(${base}.py)	FAIL	missing TRESHAPE() lowering for SSA treshape"
        overall=1
        continue
      fi
      if grep -Eq "= \(__ubuf__ [^)]+\*\) v[0-9]+;" "$cpp"; then
        echo -e "${A}(${base}.py)	FAIL	found invalid Tile-to-__ubuf__ pointer cast (issue #207)"
        overall=1
        continue
      fi
    fi

    if [[ "$base" == "bitcast_dtype_alias" ]]; then
      if ! grep -Eq "Tile<[^>]*, int32_t," "$cpp"; then
        echo -e "${A}(${base}.py)	FAIL	missing int32_t Tile declaration for pto.bitcast"
        overall=1
        continue
      fi
      if [[ $(grep -c "TASSIGN(" "$cpp") -lt 3 ]]; then
        echo -e "${A}(${base}.py)	FAIL	expected TASSIGN()-based alias lowering for pto.bitcast"
        overall=1
        continue
      fi
      if [[ $(grep -c "TRESHAPE(" "$cpp") -ne 0 ]]; then
        echo -e "${A}(${base}.py)	FAIL	pto.bitcast should not lower via TRESHAPE()"
        overall=1
        continue
      fi
      if ! grep -Eq "(PTOAS__TILE_DATA|\.data\(\))" "$cpp"; then
        echo -e "${A}(${base}.py)	FAIL	missing tile-address alias lowering for pto.bitcast"
        overall=1
        continue
      fi
    fi

    # Regression guard for Issue #207 follow-up:
    # `pto.bitcast` must alias the original tile storage via
    # `TASSIGN(dst, reinterpret_cast<uint64_t>(src.data()))`.
    if [[ "$base" == "bitcast_inplace_cvt" ]]; then
      if ! "$python" - "$cpp" <<'PY'
import re
import sys

text = open(sys.argv[1], "r", encoding="utf-8").read()
ptr_vars = {
    match.group(1)
    for match in re.finditer(r"\b(\w+)\s*=\s*\w+\.data\(\);", text)
}
addr_vars = {
    match.group(1)
    for match in re.finditer(
        r"\b(\w+)\s*=\s*reinterpret_cast<uint64_t>\((\w+)\);", text
    )
    if match.group(2) in ptr_vars
}
ok = any(
    re.search(rf"TASSIGN\([^,]+,\s*{re.escape(addr_var)}\);", text)
    for addr_var in addr_vars
)
sys.exit(0 if ok else 1)
PY
      then
        echo -e "${A}(${base}.py)\tFAIL\tmissing aliasing TASSIGN() lowering for pto.bitcast"
        overall=1
        continue
      fi
    fi

    if [[ "$base" == "tinsert" ]]; then
      local golden_file="${dir}/tinsert.golden"
      local tinsert_ok=1
      if [[ ! -f "${golden_file}" ]]; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing golden ref: ${golden_file}"
        overall=1
        continue
      fi
      while IFS= read -r pat || [[ -n "$pat" ]]; do
        [[ -n "$pat" ]] || continue
        [[ "$pat" =~ ^# ]] && continue
        if ! grep -Eq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tgolden mismatch: missing pattern '$pat'"
          overall=1
          tinsert_ok=0
          break
        fi
      done < "${golden_file}"
      if [[ ${tinsert_ok} -eq 0 ]]; then
        continue
      fi
    fi

    if [[ "$base" == "fillpad" ]]; then
      if ! grep -Fq "TFILLPAD(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing compiler-inferred TFILLPAD lowering"
        overall=1
        continue
      fi
      if grep -Fq "TFILLPAD<pto::TFillPadMode::" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tplain fillpad selected a non-normal TFILLPAD mode"
        overall=1
        continue
      fi
    fi

    if [[ "$base" == "fillpad_expand" ]]; then
      if ! grep -Fq "TFILLPAD<pto::TFillPadMode::Expand>" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TFILLPAD<...Expand> lowering"
        overall=1
        continue
      fi
    fi

    if [[ "$base" == "tcvt" ]]; then
      if ! grep -Fq "TCVT(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TCVT() lowering for pto.tcvt"
        overall=1
        continue
      fi
      if ! grep -Fq "SaturationMode::ON" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing SaturationMode::ON lowering for pto.tcvt"
        overall=1
        continue
      fi
      if ! grep -Fq "RoundMode::CAST_TRUNC" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing CAST_TRUNC lowering for pto.tcvt"
        overall=1
        continue
      fi
    fi

    if [[ "$base" == "fillpad_inplace" ]]; then
      if ! grep -Fq "TFILLPAD<pto::TFillPadMode::InPlace>" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TFILLPAD<...InPlace> lowering"
        overall=1
        continue
      fi
    fi

    if [[ "$base" == "extract_fp" ]]; then
      if ! grep -Fq "TEXTRACT_FP(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TEXTRACT_FP() lowering for pto.textract fp form"
        overall=1
        continue
      fi
    fi

    if [[ "$base" == "tinsert_fp" ]]; then
      if ! grep -Fq "TINSERT_FP(" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing TINSERT_FP() lowering for pto.tinsert fp form"
        overall=1
        continue
      fi
    fi

    if [[ "$base" == "comm_p2p" || "$base" == "comm_p2p_binding_variants" || "$base" == "comm_multicard_all_ops" ]]; then
      for pat in \
        "pto::comm::TPUT(" \
        "pto::comm::TGET(" \
        "pto::comm::TNOTIFY(" \
        "pto::comm::TWAIT(" \
        "pto::comm::TTEST("; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
      if ! grep -Fq "pto::AtomicType::AtomicAdd" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tmissing atomic-add TPUT lowering"
        overall=1
        continue
      fi
      if [[ "$base" == "comm_p2p_binding_variants" || "$base" == "comm_multicard_all_ops" ]]; then
        for pat in \
          "pto::comm::NotifyOp::AtomicAdd" \
          "pto::comm::WaitCmp::GE"; do
          if ! grep -Fq "$pat" "$cpp"; then
            echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
            overall=1
            continue 2
          fi
        done
        if [[ "$base" != "twait_atomic_binding" ]]; then
          for pat in \
            "pto::comm::NotifyOp::Set" \
            "pto::comm::WaitCmp::LE" \
            "pto::comm::WaitCmp::EQ" \
            "pto::comm::WaitCmp::NE"; do
            if ! grep -Fq "$pat" "$cpp"; then
              echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
              overall=1
              continue 2
            fi
          done
        fi
      fi
    fi

    if [[ "$base" == "twait_atomic_binding" ]]; then
      for pat in \
        "__global__ AICORE void TWaitAtomicKernel(" \
        "pto::comm::TNOTIFY(" \
        "pto::comm::TWAIT("; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
    fi

    if [[ "$base" == "tnotify_atomic_add_binding" ]]; then
      for pat in \
        "__global__ AICORE void TNotifyAtomicAddKernel(" \
        "pto::comm::TNOTIFY("; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
    fi

    if [[ "$base" == "comm_collective" || "$base" == "comm_collective_binding_variants" || "$base" == "comm_multicard_all_ops" ]]; then
      for pat in \
        "pto::comm::ParallelGroup" \
        "pto::comm::TBROADCAST("; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
      if [[ "$base" != "tbroadcast_root_binding" && "$base" != "tgather_root_binding" && "$base" != "tscatter_root_binding" && "$base" != "treduce_root_binding" ]]; then
        for pat in \
          "pto::comm::TGATHER(" \
          "pto::comm::TSCATTER(" \
          "pto::comm::TREDUCE("; do
          if ! grep -Fq "$pat" "$cpp"; then
            echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
            overall=1
            continue 2
          fi
        done
      fi
      if [[ "$base" != "tbroadcast_root_binding" && "$base" != "tgather_root_binding" && "$base" != "tscatter_root_binding" && "$base" != "treduce_root_binding" ]] && (! grep -Fq "pto::comm::ReduceOp::Sum" "$cpp" || ! grep -Fq "pto::comm::ReduceOp::Max" "$cpp"); then
        echo -e "${A}(${base}.py)\tFAIL\tmissing reduce-op enum lowering"
        overall=1
        continue
      fi
      if [[ "$base" == "comm_collective_binding_variants" ]]; then
        if ! grep -Fq "pto::comm::ReduceOp::Min" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing reduce-op Min lowering"
          overall=1
          continue
        fi
      fi
    fi

    if [[ "$base" == "tbroadcast_root_binding" ]]; then
      for pat in \
        "__global__ AICORE void TBroadCastKernelImpl(" \
        "pto::comm::TBROADCAST(" \
        "pto::comm::ParallelGroup"; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
    fi

    if [[ "$base" == "tgather_root_binding" ]]; then
      for pat in \
        "__global__ AICORE void TGatherKernelImpl(" \
        "pto::comm::TGATHER(" \
        "pto::comm::ParallelGroup"; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
    fi

    if [[ "$base" == "tscatter_root_binding" ]]; then
      for pat in \
        "__global__ AICORE void TScatterKernelImpl(" \
        "pto::comm::TSCATTER(" \
        "pto::comm::ParallelGroup"; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
    fi

    if [[ "$base" == "treduce_root_binding" ]]; then
      for pat in \
        "__global__ AICORE void TReduceKernelImpl(" \
        "pto::comm::TREDUCE(" \
        "pto::comm::ParallelGroup" \
        "pto::comm::ReduceOp::Sum"; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
    fi

    if [[ "$base" == "a5_comm_st_sync_flows" ]]; then
      for pat in \
        "pto::comm::TPUT(" \
        "pto::comm::TGET(" \
        "pto::comm::TNOTIFY(" \
        "pto::comm::TWAIT(" \
        "pto::comm::TTEST(" \
        "pto::comm::ParallelGroup" \
        "pto::comm::TBROADCAST(" \
        "pto::comm::TGATHER(" \
        "pto::comm::TSCATTER(" \
        "pto::comm::TREDUCE(" \
        "pto::comm::ReduceOp::Sum"; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
    fi

    if [[ "$base" == "a5_comm_st_async_flows" ]]; then
      for pat in \
        "pto::comm::BuildAsyncSession<" \
        "pto::comm::TGET_ASYNC<" \
        "pto::comm::TPUT_ASYNC<" \
        "pto::comm::AsyncEvent" \
        "pto::comm::AsyncSession"; do
        if ! grep -Fq "$pat" "$cpp"; then
          echo -e "${A}(${base}.py)\tFAIL\tmissing $pat lowering"
          overall=1
          continue 2
        fi
      done
    fi

	    # Regression guard for Issue #190:
	    # Infer layout for a 2D column-vector view (16 x 1) should prefer DN.
	    if [[ "$base" == "tensor_view_infer_layout_dn" ]]; then
	      if ! grep -Eq "pto::Shape<1, 1, 1, 16, 1>.*pto::Layout::DN" "$cpp"; then
	        echo -e "${A}(${base}.py)\tFAIL\texpected pto::Layout::DN for shape (16 x 1) GlobalTensor"
	        overall=1
	        continue
	      fi
	    fi

    # Regression guard for row-reduction kernels:
    # (32 x 1) row-major outputs are minor-2D ambiguous; layout must align with
    # row-major tiles (ND), otherwise pto-isa can hit layout/tile static_assert.
    if [[ "$base" == "rowmin" || "$base" == "rowsum" || "$base" == "rowmax" || "$base" == "rowprod" ]]; then
      if ! grep -Eq "pto::Shape<1, 1, 1, 32, 1>.*pto::Layout::ND" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\texpected pto::Layout::ND for shape (32 x 1) GlobalTensor"
        overall=1
        continue
      fi
      if grep -Eq "pto::Shape<1, 1, 1, 32, 1>.*pto::Layout::DN" "$cpp"; then
        echo -e "${A}(${base}.py)\tFAIL\tunexpected pto::Layout::DN for shape (32 x 1) GlobalTensor"
        overall=1
        continue
      fi
    fi

	    # Sync regression: InjectSync samples use `make_tensor_view` for GM.
	    # They must not fall back to inferring a fractal (NZ) layout in C++.
	    if [[ "$base" == "test_inject_sync_if" || \
	          "$base" == "test_inject_sync_if_else" || \
	          "$base" == "test_inject_sync_loop" || \
	          "$base" == "test_inject_sync_loop_nest" || \
	          "$base" == "test_inject_sync_two_event_id" || \
	          "$base" == "test_mem_inject_sync_basic" ]]; then
	      if grep -Fq "pto::Layout::NZ" "$cpp"; then
	        echo -e "${A}(${base}.py)\tFAIL\tunexpected pto::Layout::NZ in emitted GlobalTensor"
	        overall=1
	        continue
	      fi
	    fi

    echo -e "${A}(${base}.py)\tOK\tgenerated: $(basename "$cpp")"
  done

  # Run .pto files only for allowed dirs (default: Sync) to avoid legacy IR.
  local allow_pto=0
  for d in ${PTO_PTO_DIRS}; do
    if [[ "$A" == "$d" ]]; then
      allow_pto=1
      break
    fi
  done

  if [[ $allow_pto -eq 1 ]]; then
    while IFS= read -r -d '' f; do
      base="$(basename "$f" .pto)"
      if generation_case_is_skipped "${base}"; then
        echo -e "${A}(${base}.pto)\tSKIP\tlisted in PTOAS_SKIP_CASES"
        continue
      fi
      local expect_fail=0
      local case_target_arch_lc="${target_arch_lc}"
      local -a case_ptoas_cmd_base=("${ptoas_cmd_base[@]}")
      case "$base" in
        *_invalid|*_xfail) expect_fail=1 ;;
      esac
      if [[ "$A" == "Movfp" && "$base" == "movfp_fixpipe_reuse-pto" && \
            $has_pto_arch_override -eq 0 && -n "${soc_lc}" && \
            ( "${soc_lc}" == *"a5"* || "${soc_lc}" == *"950"* ) ]]; then
        case_ptoas_cmd_base=("$ptoas")
        if (( ${#ptoas_flags[@]} )); then
          case_ptoas_cmd_base+=("${ptoas_flags[@]}")
        fi
        case_ptoas_cmd_base+=(--pto-arch a5)
        case_target_arch_lc="a5"
      fi
      if [[ ( "$base" == "test_tmov_col_major_16x1_align_a5" || \
              "$base" == "test_tmov_row_major_1x16_control_a5" || \
              "$base" == "movfp_fixpipe_reuse-pto" || \
              "$base" == "decode_projection_incore_0" || \
              "$base" == "rmsnorm_incore_0" ) && \
            "${case_target_arch_lc}" != "a5" ]]; then
        echo -e "${A}(${base}.pto)\tSKIP\trequires --pto-arch=a5"
        continue
      fi
      if [[ "$base" == "movfp_fixpipe_reuse_a3-pto" && "${case_target_arch_lc}" != "a3" ]]; then
        echo -e "${A}(${base}.pto)\tSKIP\trequires --pto-arch=a3"
        continue
      fi
      if [[ "$base" == "movfp_fixpipe_reuse_a3-pto" && -n "${soc_lc}" && \
            ( "${soc_lc}" == *"a5"* || "${soc_lc}" == *"950"* ) ]]; then
        echo -e "${A}(${base}.pto)\tSKIP\trequires A3 target SOC"
        continue
      fi
      local pto_input="$f"
      ptobc_file="${out_subdir}/${base}.ptobc"
      decoded_pto="${out_subdir}/${base}-roundtrip.pto"
      cpp="${out_subdir}/${base}.cpp"
      if [[ -n "${model_arch}" ]]; then
        cpp="${out_subdir}/${base}-pto.cpp"
      elif [[ "$base" == "tquant_mx" ]]; then
        # Board validation currently discovers generated sample kernels via
        # the historical `*-pto.cpp` naming convention.
        cpp="${out_subdir}/${base}-pto.cpp"
      fi
      local sample_use_ptobc_roundtrip="$use_ptobc_roundtrip"

      # TODO(ptobc): Keep ptoas regression coverage for patterns that are not
      # yet supported by ptobc roundtrip; re-enable once ptobc catches up.
      # URMA uses scf.for with loop-carried values outside the v0 encoding.
      if [[ "$base" == "a5_urma-pto" || "$base" == "prelu-pto" || \
            "$base" == "gemvmx-pto" || \
            "$base" == "matmul_mx_low_precision-pto" || \
            "$base" == "movfp_fixpipe_reuse-pto" || \
            "$base" == "movfp_fixpipe_reuse_a3-pto" || \
            "$base" == "test_if_else_tile_result" || \
            "$base" == "test_tmov_col_major_16x1_align_a5" || \
            "$base" == "test_tmov_row_major_1x16_control_a5" || \
            "$base" == "decode_projection_incore_0" || \
            "$base" == "rmsnorm_incore_0" || \
            "$base" == "test_frontend_pipe_flag_id_overflow_invalid" ]]; then
        sample_use_ptobc_roundtrip=0
      fi
      if [[ $sample_use_ptobc_roundtrip -eq 1 ]]; then
        # Allow generic escape for ops that are not yet in the compact v0 opcode table.
        if ! PTOBC_ALLOW_GENERIC=1 "$ptobc" encode "$f" -o "$ptobc_file" >/dev/null 2>&1; then
          if [[ $expect_fail -eq 1 ]]; then
            echo -e "${A}(${base}.pto)\tXFAIL\tptobc encode failed as expected"
            continue
          fi
          echo -e "${A}(${base}.pto)\tFAIL\tptobc encode failed: $(basename "$f")"
          overall=1
          continue
        fi
        if ! "$ptobc" decode "$ptobc_file" -o "$decoded_pto" >/dev/null 2>&1; then
          if [[ $expect_fail -eq 1 ]]; then
            echo -e "${A}(${base}.pto)\tXFAIL\tptobc decode failed as expected"
            continue
          fi
          echo -e "${A}(${base}.pto)\tFAIL\tptobc decode failed: $(basename "$ptobc_file")"
          overall=1
          continue
        fi
        pto_input="$decoded_pto"
      fi

      local -a ptoas_cmd=("${case_ptoas_cmd_base[@]}" "$pto_input" -o "$cpp")
      local ptoas_log="${out_subdir}/${base}-ptoas.log"
      local used_model_level2_fallback=0
      if ! "${ptoas_cmd[@]}" >"${ptoas_log}" 2>&1; then
        # PyPTO model exports are level-3 snapshots: alloc_tile addresses are
        # already assigned by the exporter. Newer PTOAS revisions require
        # explicit scratch operands for a few ops when PlanMemory is skipped.
        # Keep the checked-in snapshots byte-for-byte, but compile a derived
        # address-free level-2 copy so PTOAS can materialize those scratch
        # tiles and re-plan local memory.
        if [[ -n "${model_arch}" ]] &&
            grep -Fq "requires explicit tmp" "${ptoas_log}"; then
          local normalized_pto="${out_subdir}/${base}-level2-normalized.pto"
          sed -E 's/ addr = %[A-Za-z0-9_]+//g' "$f" >"${normalized_pto}"

          local -a level2_cmd_base=()
          for ((i=0; i<${#case_ptoas_cmd_base[@]}; ++i)); do
            case "${case_ptoas_cmd_base[i]}" in
              --pto-level=*)
                ;;
              --pto-level)
                ((i += 1))
                ;;
              *)
                level2_cmd_base+=("${case_ptoas_cmd_base[i]}")
                ;;
            esac
          done
          level2_cmd_base+=(--pto-level=level2)

          local -a level2_cmd=("${level2_cmd_base[@]}" "$normalized_pto" -o "$cpp")
          if "${level2_cmd[@]}" >"${ptoas_log}" 2>&1; then
            used_model_level2_fallback=1
          elif [[ "${model_arch}" == "a3" ]] &&
              grep -Fq "requires static tile_buf shapes to materialize implicit tcvt tmp" "${ptoas_log}"; then
            # Older A3 PyPTO snapshots encode constant valid_row/valid_col
            # operands with dynamic valid-shape type markers. The implicit
            # TCvt scratch calculation needs static upper bounds, so compile
            # the derived copy with its physical tile shape as that bound.
            sed -E \
              -e 's/ addr = %[A-Za-z0-9_]+//g' \
              -e 's/ valid_row = %[A-Za-z0-9_]+ valid_col = %[A-Za-z0-9_]+//g' \
              -e 's/rows=([0-9]+), cols=([0-9]+), v_row=\?, v_col=\?/rows=\1, cols=\2, v_row=\1, v_col=\2/g' \
              "$f" >"${normalized_pto}"
            if "${level2_cmd[@]}" >"${ptoas_log}" 2>&1; then
              used_model_level2_fallback=1
            fi
          fi
        fi

        if [[ $used_model_level2_fallback -eq 1 ]]; then
          echo -e "${A}(${base}.pto)\tOK\tgenerated with level2 implicit-tmp compatibility: $(basename "$cpp")"
          continue
        fi
        if [[ $expect_fail -eq 1 ]]; then
          if [[ "$base" == "test_frontend_pipe_flag_id_overflow_invalid" ]]; then
            if ! grep -Fq "fit within 16 hardware flag ids" "${ptoas_log}"; then
              echo -e "${A}(${base}.pto)\tFAIL\texpected hardware flag budget diagnostic not found"
              overall=1
              continue
            fi
          fi
          echo -e "${A}(${base}.pto)\tXFAIL\tptoas failed as expected"
          continue
        fi
        echo -e "${A}(${base}.pto)\tFAIL\tptoas failed: $(basename "$f")"
        overall=1
        continue
      fi
      if [[ $expect_fail -eq 1 ]]; then
        echo -e "${A}(${base}.pto)\tFAIL\texpected failure but succeeded"
        overall=1
        continue
      fi

      # Regression guard: dynamic valid_shape must be preserved through lowering.
      # If `valid_col` is dynamic, PTOToEmitC must construct the Tile with a
      # runtime argument (i.e. emit `= Tile<...>(...)` instead of `Tile<...>;`).
      if [[ "$base" == "test_dynamic_valid_shape" ]]; then
        if ! grep -Fq "= Tile<TileType::Vec, float" "$cpp"; then
          echo -e "${A}(${base}.pto)\tFAIL\tmissing dynamic Tile constructor (valid_col likely dropped)"
          overall=1
          continue
        fi
      fi

      # Regression guard: intra-pipe dependencies must be serialized by a
      # per-pipe barrier (PyPTO expects `bar_v` / `bar_m` behavior).
      if [[ "$base" == "test_inject_sync_intra_pipe_barrier" ]]; then
        if [[ "${skip_vec_barrier}" == "1" ]]; then
          if grep -Fq "pipe_barrier(PIPE_V)" "$cpp"; then
            echo -e "${A}(${base}.pto)\tFAIL\tunexpected pipe_barrier(PIPE_V) on A5"
            overall=1
            continue
          fi
        else
          if ! grep -Fq "${expected_vec_barrier}" "$cpp"; then
            echo -e "${A}(${base}.pto)\tFAIL\tmissing ${expected_vec_barrier} for intra-pipe dependency"
            overall=1
            continue
          fi
        fi
      fi

      # Smoke guard: A5 buffer-id sync ops must lower to get_buf/rls_buf calls.
      if [[ "$base" == "test_a5_buf_sync" ]]; then
        if ! grep -Fq "get_buf(" "$cpp" || ! grep -Fq "rls_buf(" "$cpp"; then
          echo -e "${A}(${base}.pto)\tFAIL\tmissing get_buf/rls_buf lowering"
          overall=1
          continue
        fi
      fi

      # Regression guard: scf.if yielding tile result in loop should lower
      # through memref + EmitC without type-mismatch failures.
      if [[ "$base" == "test_if_else_tile_result" ]]; then
        if ! grep -Fq "TADD(" "$cpp" || ! grep -Fq "TMUL(" "$cpp" || ! grep -Fq "TSTORE(" "$cpp"; then
          echo -e "${A}(${base}.pto)\tFAIL\tmissing expected if-else tile result lowering"
          overall=1
          continue
        fi
      fi

      echo -e "${A}(${base}.pto)\tOK\tgenerated: $(basename "$cpp")"
    done < <(direct_pto_files "$dir")
  fi

  return $overall
}

write_board_case_manifest() {
  local out_dir="$1"
  local manifest="${out_dir}/expected_npu_validation_cases.txt"
  local manifest_tmp="${manifest}.tmp"
  local soc_lc="${SOC_VERSION:-}"
  local model_suffix="A3"
  local cpp sample_name testcase source_file source_name model_dir

  soc_lc="$(printf '%s' "${soc_lc}" | tr '[:upper:]' '[:lower:]')"
  if [[ "${soc_lc}" == *"a5"* || "${soc_lc}" == *"950"* ]]; then
    model_suffix="A5"
  fi

  {
    # Preserve every generated non-model case that the board runner can see.
    while IFS= read -r -d '' cpp; do
      [[ "$(basename "${cpp}")" == ._* ]] && continue
      sample_name="$(basename "$(dirname "${cpp}")")"
      testcase="$(basename "${cpp}" .cpp)"
      testcase="${testcase%-pto}"
      testcase="${testcase%_pto}"
      printf '%s/%s\n' "${sample_name}" "${testcase}"
    done < <(find "${out_dir}" -type f -name '*-pto.cpp' -print0)

    # Model completeness must come from the source inventory, not only from
    # successfully generated payload files.  The board monitor marks filtered
    # sources as *.pto.monitor-skip; include those too so an incomplete model
    # alias cannot silently shrink a supposedly full Qwen/DeepSeek run.
    for model_dir in \
      "${BASE_DIR}"/Qwen*"${model_suffix}" \
      "${BASE_DIR}"/Deepseek*"${model_suffix}"; do
      [[ -d "${model_dir}" ]] || continue
      sample_name="$(basename "${model_dir}")"
      while IFS= read -r -d '' source_file; do
        source_name="$(basename "${source_file}")"
        source_name="${source_name%.monitor-skip}"
        testcase="${source_name%.pto}"
        printf '%s/%s\n' "${sample_name}" "${testcase}"
      done < <(
        find "${model_dir}" -type f \
          \( -name '*.pto' -o -name '*.pto.monitor-skip' \) \
          ! -path '*/npu_validation/*' \
          ! -name '*-pto-ir.pto' \
          ! -name '*-pto-ir.pto.monitor-skip' \
          -print0
      )
    done
  } | LC_ALL=C sort -u > "${manifest_tmp}"
  mv -f "${manifest_tmp}" "${manifest}"
  echo "BOARD_CASE_MANIFEST=${manifest} ($(wc -l < "${manifest}") cases)"
}

wait_for_sample_batch() {
  local summary_file="$1"
  shift

  local pid dir_name result_file worker_rc
  while [[ $# -ge 3 ]]; do
    pid="$1"
    dir_name="$2"
    result_file="$3"
    shift 3
    if wait "${pid}"; then
      worker_rc=0
    else
      worker_rc=$?
    fi
    cat "${result_file}" >>"${summary_file}"
    if [[ ${worker_rc} -ne 0 ]] && ! grep -q $'\tFAIL\t' "${result_file}"; then
      printf '%s\tFAIL\tprocess_one_dir exited with status %d\n' \
        "${dir_name}" "${worker_rc}" >>"${summary_file}"
    fi
  done
}

run_all() {
  local tmp out_dir result_dir result_file summary_rc soc_arch="" dir_name dir_arch
  local dir_index=0
  local -a batch=()

  if [[ ! "${PTOAS_SAMPLE_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "PTOAS_SAMPLE_JOBS must be a positive integer, got: ${PTOAS_SAMPLE_JOBS}" >&2
    return 2
  fi

  out_dir="${PTOAS_OUT_DIR}"
  if [[ -z "${out_dir}" ]]; then
    out_dir="$(mktemp -d -t ptoas.samples.XXXXXX)"
  else
    mkdir -p "${out_dir}"
  fi

  echo "PTOAS_OUT_DIR=${out_dir}"

  tmp="$(mktemp -t ptoas.runop.XXXXXX)"
  result_dir="$(mktemp -d -t ptoas.runop.results.XXXXXX)"
  if [[ -n "${SOC_VERSION:-}" ]]; then
    local soc_lc
    soc_lc="$(printf '%s' "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')"
    if [[ "${soc_lc}" == *"a5"* || "${soc_lc}" == *"950"* ]]; then
      soc_arch="a5"
    else
      soc_arch="a3"
    fi
  fi
  for d in "${BASE_DIR}"/*/; do
    [[ -d "$d" ]] || continue
    dir_name="$(basename "$d")"
    dir_arch="$(sample_dir_arch "${dir_name}")"
    if [[ -n "${soc_arch}" && -n "${dir_arch}" && "${dir_arch}" != "${soc_arch}" ]]; then
      continue
    fi
    result_file="${result_dir}/${dir_index}.log"
    process_one_dir "${dir_name}" "$out_dir" >"${result_file}" &
    batch+=("$!" "${dir_name}" "${result_file}")
    dir_index=$((dir_index + 1))
    if [[ ${#batch[@]} -ge $((PTOAS_SAMPLE_JOBS * 3)) ]]; then
      wait_for_sample_batch "${tmp}" "${batch[@]}"
      batch=()
    fi
  done
  if ((${#batch[@]})); then
    wait_for_sample_batch "${tmp}" "${batch[@]}"
  fi
  rm -rf -- "${result_dir}"

  echo "========== SUMMARY =========="
  sort "$tmp" | awk -F'\t' '
    BEGIN { ok=0; fail=0; skip=0; }
    {
      printf "%-12s %-4s %s\n", $1, $2, $3;
      if ($2=="OK") ok++;
      else if ($2=="FAIL") fail++;
      else if ($2=="SKIP") skip++;
    }
    END {
      print "-----------------------------";
      printf "OK=%d  FAIL=%d  SKIP=%d\n", ok, fail, skip;
      print "=============================";
      exit (fail==0 ? 0 : 1);
    }'
  summary_rc=$?
  write_board_case_manifest "${out_dir}"
  return "${summary_rc}"
}

# -----------------------------------------------------------------------------
# CLI flags
# -----------------------------------------------------------------------------
positional_args=()
for arg in "$@"; do
  case "$arg" in
    --enablebc) ENABLE_BC=1 ;;
    -h|--help) usage ;;
    *) positional_args+=("$arg") ;;
  esac
done
set -- "${positional_args[@]}"

if [[ "${ENABLE_BC}" == "1" ]] && [[ $# -eq 0 ]]; then
  set -- all
fi

if [[ $# -eq 1 && "$1" == "all" ]]; then
  run_all
elif [[ $# -eq 2 && "$1" == "-t" ]]; then
  target_rc=0
  A="$(ucfirst "$2")"
  out_dir="${PTOAS_OUT_DIR}"
  if [[ -z "${out_dir}" ]]; then
    out_dir="$(mktemp -d -t ptoas.samples.XXXXXX)"
  else
    mkdir -p "${out_dir}"
  fi
  echo "PTOAS_OUT_DIR=${out_dir}"
  echo "========== SUMMARY =========="
  process_one_dir "$A" "$out_dir" | awk -F'\t' '{ printf "%-12s %-4s %s\n", $1, $2, $3 }'
  target_rc=$?
  write_board_case_manifest "${out_dir}"
  exit "${target_rc}"
else
  usage
fi
