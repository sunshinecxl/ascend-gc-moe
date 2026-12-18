#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASCEND_ENV="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/set_env.sh"
if [[ -f "${ASCEND_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${ASCEND_ENV}"
fi

BUILD_DIR="${ROOT}/build_cann_cpu"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${ROOT}" -DRUN_MODE=cpu
cmake --build . -j"$(nproc)"

echo "=== Running CANN 8.5.2 CPU Twin-Debug (tikicpulib) ==="
./probe_green_context_cpu
./test_cpu_twin_debug_cann
