#!/usr/bin/env bash
# 单台昇腾 910C 16-Die（EP16）统一启动脚本：自动净化 CANN/SHMEM 动态库环境并调用 torchrun。
# 用法：
#   bash scripts/run_npu_ep.sh tests/test_npu_ep16.py
#   bash scripts/run_npu_ep.sh benchmarks/bench_vs_mc2.py
#   NPROC=8 bash scripts/run_npu_ep.sh tests/test_npu_ep16.py
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 基于启动脚本自身 PID 分配本次任务专属的统一 HCCL 端口区间（60000..64999），
# 保证 16 个 Rank 继承完全一致的区间，同时规避共享服务器上默认 16666 端口冲突（EI0020）
if [[ -z "${HCCL_NPU_SOCKET_PORT_RANGE:-}" ]]; then
  _hccl_base=$(( 60000 + ($$ % 50) * 100 ))
  export HCCL_NPU_SOCKET_PORT_RANGE="${_hccl_base}-$((_hccl_base + 49))"
  export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-$((_hccl_base + 50))-$((_hccl_base + 99))}"
fi

# shellcheck source=scripts/env_npu.sh
source "${ROOT}/scripts/env_npu.sh"

# 解析与当前 Python 环境匹配的 torchrun 与解释器
PY_BIN=""
TORCHRUN_CMD=()
if [[ -n "${GC_MOE_TORCHRUN:-}" ]]; then
  TORCHRUN_CMD=("${GC_MOE_TORCHRUN}")
  _tr_dir="$(dirname "${GC_MOE_TORCHRUN}")"
  [[ -x "${_tr_dir}/python3" ]] && PY_BIN="${_tr_dir}/python3"
elif [[ -n "${GC_MOE_PYTHON:-}" && -x "$(dirname "${GC_MOE_PYTHON}")/torchrun" ]]; then
  TORCHRUN_CMD=("$(dirname "${GC_MOE_PYTHON}")/torchrun")
  PY_BIN="${GC_MOE_PYTHON}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/torchrun" ]]; then
  TORCHRUN_CMD=("${CONDA_PREFIX}/bin/torchrun")
  [[ -x "${CONDA_PREFIX}/bin/python3" ]] && PY_BIN="${CONDA_PREFIX}/bin/python3"
elif command -v torchrun >/dev/null 2>&1; then
  _tr_path="$(command -v torchrun)"
  TORCHRUN_CMD=("${_tr_path}")
  _tr_dir="$(dirname "${_tr_path}")"
  [[ -x "${_tr_dir}/python3" ]] && PY_BIN="${_tr_dir}/python3"
else
  PY_FALLBACK="${GC_MOE_PYTHON:-$(command -v python3 || command -v python)}"
  TORCHRUN_CMD=("${PY_FALLBACK}" -m torch.distributed.run)
  PY_BIN="${PY_FALLBACK}"
fi
if [[ -z "${PY_BIN}" ]]; then
  PY_BIN="$(command -v python3 || command -v python)"
fi

NPROC="${NPROC:-16}"
if [[ "$#" -eq 0 ]]; then
  set -- "${ROOT}/tests/test_npu_ep16.py"
fi

# 若调用参数未显式指定 master_port / rdzv_endpoint，则自动探测空闲本机 TCP 端口（优先 MASTER_PORT 或 29500）
_has_port_arg=0
for _arg in "$@"; do
  case "${_arg}" in
    --master_port|--master_port=*|--master-port|--master-port=*|--rdzv_endpoint|--rdzv_endpoint=*|--rdzv-endpoint|--rdzv-endpoint=*)
      _has_port_arg=1
      break
      ;;
  esac
done

EXTRA_TORCHRUN_ARGS=()
if [[ "${_has_port_arg}" -eq 0 ]]; then
  FREE_MASTER_PORT="$("${PY_BIN}" -c '
import os, socket
pref = int(os.environ.get("MASTER_PORT", "29500"))
for port in (pref, 0):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", port))
        print(s.getsockname()[1])
        break
    except OSError:
        continue
    finally:
        s.close()
')"
  EXTRA_TORCHRUN_ARGS+=("--master_port=${FREE_MASTER_PORT}")
fi

FIRST_LD="${LD_LIBRARY_PATH%%:*}"
echo "=== [Env] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-unknown} ==="
echo "=== [Env] SHMEM_HOME=${SHMEM_HOME:-unknown} ==="
echo "=== [Env] LD_LIBRARY_PATH[0]=${FIRST_LD:-empty} ==="
echo "=== [Env] HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-unset} ==="
echo "=== [Env] HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-unset} ==="
echo "=== [Launch] ${TORCHRUN_CMD[*]} --nproc_per_node=${NPROC} ${EXTRA_TORCHRUN_ARGS[*]:-} $* ==="

exec "${TORCHRUN_CMD[@]}" --nproc_per_node="${NPROC}" ${EXTRA_TORCHRUN_ARGS[@]+"${EXTRA_TORCHRUN_ARGS[@]}"} "$@"
