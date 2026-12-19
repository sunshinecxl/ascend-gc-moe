#!/usr/bin/env bash
# 阶段二：CANN 8.5.2 官方 CPU 孪生调试（tikicpulib）编译与测试脚本
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for env_file in \
  "${CONDA_PREFIX:-}/Ascend"/cann-*/set_env.sh \
  "${CONDA_PREFIX:-}/Ascend/cann/set_env.sh" \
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

BUILD_DIR="${ROOT}/build_cann_cpu"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

CMAKE_ARGS=(-DRUN_MODE=cpu "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-Release}")
if [[ -n "${SOC_VERSION:-}" ]]; then
  CMAKE_ARGS+=(-DSOC_VERSION="${SOC_VERSION}")
fi

cmake "${ROOT}" "${CMAKE_ARGS[@]}"
cmake --build . -j"$(nproc)"

echo "=== Running CANN 8.5.2 CPU Twin-Debug (tikicpulib) ==="
./probe_green_context_cpu
./test_cpu_twin_debug_cann
