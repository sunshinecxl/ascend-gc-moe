#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASCEND_ENV="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/set_env.sh"
if [[ -f "${ASCEND_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${ASCEND_ENV}"
fi

BUILD_DIR="${ROOT}/build_npu"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${ROOT}" -DRUN_MODE=npu
cmake --build . -j"$(nproc)"

echo "=== [Step 1] Running Stage-0 Green Context Co-Residency Probe on Ascend 910C ==="
./probe_green_context_npu

echo "=== [Step 2] Building ascend_gc_moe_ext torch_npu extension ==="
cd "${ROOT}"
ASCEND_NPU=1 pip install --no-build-isolation -e .
