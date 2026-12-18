#!/usr/bin/env bash
# 阶段三：昇腾 910C 上板编译（Stage-0 Green Context 探针 + torch_npu 扩展安装）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 避免与外部环境已有 ASCEND_HOME_PATH（如 cann-8.5.2）发生多 CANN 路径冲突：
# 若 ASCEND_HOME_PATH 已指向有效目录则仅尝试加载其自身的环境变量脚本
if [[ -n "${ASCEND_HOME_PATH:-}" && -d "${ASCEND_HOME_PATH}" ]]; then
  for env_file in \
    "${ASCEND_HOME_PATH}/set_env.sh" \
    "${ASCEND_HOME_PATH}/bin/setenv.bash"; do
    if [[ -f "${env_file}" ]]; then
      # shellcheck disable=SC1090
      source "${env_file}"
      break
    fi
  done
else
  for env_file in \
    "/usr/local/Ascend/cann-8.5.2/set_env.sh" \
    "/usr/local/Ascend/cann/set_env.sh" \
    "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
    "${HOME}/Ascend/cann/set_env.sh" \
    "${HOME}/Ascend/ascend-toolkit/set_env.sh"; do
    if [[ -f "${env_file}" ]]; then
      # shellcheck disable=SC1090
      source "${env_file}"
      break
    fi
  done
fi

# 不在脚本顶层全局打开 ASCEND_SLOG_PRINT_TO_STDOUT，避免污染 cmake configure 阶段的 Python acl 探测输出

# 自动探测并加载 cann-shmem 的 set_env.sh（官方默认导出 SHMEM_HOME_PATH）
for shmem_env in \
  "${SHMEM_HOME:-}/set_env.sh" \
  "${SHMEM_HOME_PATH:-}/set_env.sh" \
  "/usr/local/Ascend/shmem/latest/set_env.sh" \
  "/usr/local/Ascend/shmem/set_env.sh" \
  "${HOME}/Ascend/shmem/latest/set_env.sh" \
  "${HOME}/Ascend/shmem/set_env.sh" \
  "${HOME}/shmem/install/set_env.sh" \
  "${HOME}/cann-shmem/install/set_env.sh" \
  "${ROOT}/../shmem/install/set_env.sh" \
  "${ROOT}/../cann-shmem/install/set_env.sh"; do
  if [[ -n "${shmem_env}" && -f "${shmem_env}" ]]; then
    # shellcheck disable=SC1090
    source "${shmem_env}"
    break
  fi
done

if [[ -z "${SHMEM_HOME:-}" && -n "${SHMEM_HOME_PATH:-}" ]]; then
  export SHMEM_HOME="${SHMEM_HOME_PATH}"
fi

# 限制并发构建度（默认 8），防止鲲鹏高核数服务器下 ExternalProject / recompile_binary 落盘竞态
BUILD_JOBS="${GC_MOE_BUILD_JOBS:-8}"
KERNEL_LIB_TYPE="${GC_MOE_KERNEL_LIB_TYPE:-SHARED}"

configure_and_build() {
  local lib_type="$1"
  local build_dir="${ROOT}/build_npu"
  if [[ "${KEEP_BUILD_NPU:-0}" != "1" ]]; then
    rm -rf "${build_dir}"
  fi
  mkdir -p "${build_dir}"
  cd "${build_dir}"

  local cmake_args=(-DRUN_MODE=npu "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-Release}" "-DGC_MOE_KERNEL_LIB_TYPE=${lib_type}")
  if [[ -n "${SOC_VERSION:-}" ]]; then
    cmake_args+=(-DSOC_VERSION="${SOC_VERSION}")
  fi
  if [[ -n "${SHMEM_HOME:-}" ]]; then
    cmake_args+=(-DSHMEM_HOME="${SHMEM_HOME}")
  fi

  cmake "${ROOT}" "${cmake_args[@]}"
  if ! cmake --build . -j"${BUILD_JOBS}"; then
    echo "=== [WARN] Build (${lib_type}, -j${BUILD_JOBS}) failed; inspecting *_merge_obj build.make and retrying clean --verbose -j1 ===" >&2
    for mk in CMakeFiles/*_merge_obj.dir/build.make; do
      if [[ -f "${mk}" ]]; then
        echo "--- ${mk} (lines 50-95) ---" >&2
        sed -n '50,95p' "${mk}" >&2
      fi
    done
    # 清理脏产物并重新 cmake，避免 merge_obj_text.sh 原地链接产物导致二次构建报 unknown file type
    rm -rf "${build_dir}"
    mkdir -p "${build_dir}"
    cd "${build_dir}"
    cmake "${ROOT}" "${cmake_args[@]}"
    ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3 ASCEND_GLOBAL_EVENT_ENABLE=0 \
      cmake --build . --verbose -j1
  fi
}

BUILD_DIR="${ROOT}/build_npu"
if ! configure_and_build "${KERNEL_LIB_TYPE}"; then
  if [[ "${KERNEL_LIB_TYPE}" == "SHARED" ]]; then
    echo "=== [WARN] SHARED kernel build failed; falling back to STATIC (-DGC_MOE_KERNEL_LIB_TYPE=STATIC) ===" >&2
    KEEP_BUILD_NPU=0 configure_and_build "STATIC"
  else
    exit 1
  fi
fi

cd "${BUILD_DIR}"
echo "=== [Step 1] Running Stage-0 Green Context Co-Residency Probe on Ascend 910C ==="
PROBE_BIN=""
if [[ -x "./probe_green_context_npu" ]]; then
  PROBE_BIN="./probe_green_context_npu"
elif [[ -x "./bin/probe_green_context_npu" ]]; then
  PROBE_BIN="./bin/probe_green_context_npu"
else
  echo "[ERROR] probe_green_context_npu binary not found in ${BUILD_DIR}" >&2
  exit 1
fi

set +e
"${PROBE_BIN}"
PROBE_RC=$?
set -e
if [[ "${PROBE_RC}" -eq 0 ]]; then
  echo "[Step 1 PASS] Mode A dual-stream co-residency verified!"
else
  echo "[WARN] Stage-0 probe exited with code ${PROBE_RC} (OverlapRatio <= 85%). Recommended fallback: export GC_MOE_ASCEND_MODE=B" >&2
fi

echo "=== [Step 2] Building ascend_gc_moe_ext torch_npu extension ==="
cd "${ROOT}"
export MAX_JOBS="${BUILD_JOBS}"
ASCEND_NPU=1 python3 -m pip install --no-build-isolation --no-deps -e .
