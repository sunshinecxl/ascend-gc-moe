#!/usr/bin/env bash
# 阶段三：昇腾 910C 上板编译（Stage-0 Green Context 探针 + torch_npu 扩展安装）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for env_file in \
  "${ASCEND_HOME_PATH:-}/set_env.sh" \
  "${ASCEND_HOME_PATH:-}/../set_env.sh" \
  "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
  "/usr/local/Ascend/cann/set_env.sh" \
  "${HOME}/Ascend/ascend-toolkit/set_env.sh"; do
  if [[ -n "${env_file}" && -f "${env_file}" ]]; then
    # shellcheck disable=SC1090
    source "${env_file}"
    break
  fi
done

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

BUILD_DIR="${ROOT}/build_npu"
# 默认清理旧的 build_npu，防止 ascendc.cmake ExternalProject 与 auto_gen 残留状态干扰增量构建
if [[ "${KEEP_BUILD_NPU:-0}" != "1" ]]; then
  rm -rf "${BUILD_DIR}"
fi
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

CMAKE_ARGS=(-DRUN_MODE=npu)
if [[ -n "${SOC_VERSION:-}" ]]; then
  CMAKE_ARGS+=(-DSOC_VERSION="${SOC_VERSION}")
fi
if [[ -n "${SHMEM_HOME:-}" ]]; then
  CMAKE_ARGS+=(-DSHMEM_HOME="${SHMEM_HOME}")
fi

cmake "${ROOT}" "${CMAKE_ARGS[@]}"
cmake --build . -j"$(nproc)"

echo "=== [Step 1] Running Stage-0 Green Context Co-Residency Probe on Ascend 910C ==="
if [[ -x "./probe_green_context_npu" ]]; then
  ./probe_green_context_npu
elif [[ -x "./bin/probe_green_context_npu" ]]; then
  ./bin/probe_green_context_npu
else
  echo "[ERROR] probe_green_context_npu binary not found in ${BUILD_DIR}" >&2
  exit 1
fi

echo "=== [Step 2] Building ascend_gc_moe_ext torch_npu extension ==="
cd "${ROOT}"
ASCEND_NPU=1 pip install --no-build-isolation -e .
