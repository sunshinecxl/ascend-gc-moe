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

BUILD_DIR="${ROOT}/build_npu"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

CMAKE_ARGS=(-DRUN_MODE=npu)
if [[ -n "${SOC_VERSION:-}" ]]; then
  CMAKE_ARGS+=(-DSOC_VERSION="${SOC_VERSION}")
fi

cmake "${ROOT}" "${CMAKE_ARGS[@]}"
cmake --build . -j"$(nproc)"

echo "=== [Step 1] Running Stage-0 Green Context Co-Residency Probe on Ascend 910C ==="
./probe_green_context_npu

echo "=== [Step 2] Building ascend_gc_moe_ext torch_npu extension ==="
cd "${ROOT}"
ASCEND_NPU=1 pip install --no-build-isolation -e .
