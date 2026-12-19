#!/usr/bin/env bash
# 单台昇腾 910C 16-Die（EP16）统一启动脚本：自动净化 CANN/SHMEM 动态库环境并调用 torchrun。
# 用法：
#   bash scripts/run_npu_ep.sh tests/test_npu_ep16.py
#   bash scripts/run_npu_ep.sh benchmarks/bench_vs_mc2.py
#   NPROC=8 bash scripts/run_npu_ep.sh tests/test_npu_ep16.py
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/env_npu.sh
source "${ROOT}/scripts/env_npu.sh"

# 解析与当前 Python 环境匹配的 torchrun
TORCHRUN_CMD=()
if [[ -n "${GC_MOE_TORCHRUN:-}" ]]; then
  TORCHRUN_CMD=("${GC_MOE_TORCHRUN}")
elif [[ -n "${GC_MOE_PYTHON:-}" && -x "$(dirname "${GC_MOE_PYTHON}")/torchrun" ]]; then
  TORCHRUN_CMD=("$(dirname "${GC_MOE_PYTHON}")/torchrun")
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/torchrun" ]]; then
  TORCHRUN_CMD=("${CONDA_PREFIX}/bin/torchrun")
elif command -v torchrun >/dev/null 2>&1; then
  TORCHRUN_CMD=("$(command -v torchrun)")
else
  PY_FALLBACK="${GC_MOE_PYTHON:-$(command -v python3 || command -v python)}"
  TORCHRUN_CMD=("${PY_FALLBACK}" -m torch.distributed.run)
fi

NPROC="${NPROC:-16}"
if [[ "$#" -eq 0 ]]; then
  set -- "${ROOT}/tests/test_npu_ep16.py"
fi

FIRST_LD="${LD_LIBRARY_PATH%%:*}"
echo "=== [Env] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-unknown} ==="
echo "=== [Env] SHMEM_HOME=${SHMEM_HOME:-unknown} ==="
echo "=== [Env] LD_LIBRARY_PATH[0]=${FIRST_LD:-empty} ==="
echo "=== [Launch] ${TORCHRUN_CMD[*]} --nproc_per_node=${NPROC} $* ==="

exec "${TORCHRUN_CMD[@]}" --nproc_per_node="${NPROC}" "$@"
