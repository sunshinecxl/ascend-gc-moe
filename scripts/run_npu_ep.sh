#!/usr/bin/env bash
# 单台昇腾 910C 16-Die（EP16）统一启动脚本：自动净化 CANN/SHMEM 环境、增量重编扩展、探测/抢占空闲 NPU 并调用 torchrun。
# 用法：
#   bash scripts/run_npu_ep.sh tests/test_npu_ep16.py                    # 默认打印空闲概要并直接运行
#   bash scripts/run_npu_ep.sh --wait-idle tests/test_npu_ep16.py        # 轮询等待 NPROC 个空闲 Die 就绪后立即抢占启动
#   bash scripts/run_npu_ep.sh --wait-idle --hold tests/test_npu_ep16.py # 轮询并对先空闲 Die 渐进占卡防被他人抢占
#   bash scripts/run_npu_ep.sh --grab-free tests/test_npu_ep16.py        # 立即使用当前空闲 Die 的最大 2 的幂子集运行
#   可选参数：--interval=2 --max-idle-mem=0 --timeout=0 --hold-mb=512
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 解析前置 NPU 探测与抢占参数（同时兼容对应环境变量）
PROBE_MODE="report"
[[ "${GC_MOE_GRAB_FREE:-0}" == "1" ]] && PROBE_MODE="grab-free"
[[ "${GC_MOE_WAIT_IDLE:-0}" == "1" ]] && PROBE_MODE="wait-idle"
PROBE_HOLD="${GC_MOE_HOLD_IDLE:-0}"
[[ "${PROBE_HOLD}" == "1" ]] && PROBE_MODE="wait-idle"
PROBE_INTERVAL="${GC_MOE_WAIT_INTERVAL:-2}"
PROBE_MAX_IDLE_MEM="${GC_MOE_IDLE_MAX_MEM_MB:-0}"
PROBE_TIMEOUT="${GC_MOE_WAIT_TIMEOUT:-0}"
PROBE_HOLD_MB="${GC_MOE_HOLD_MB:-512}"

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --wait-idle)
      PROBE_MODE="wait-idle"
      shift
      ;;
    --hold)
      PROBE_MODE="wait-idle"
      PROBE_HOLD=1
      shift
      ;;
    --grab-free)
      PROBE_MODE="grab-free"
      shift
      ;;
    --interval=*)
      PROBE_INTERVAL="${1#*=}"
      shift
      ;;
    --max-idle-mem=*)
      PROBE_MAX_IDLE_MEM="${1#*=}"
      shift
      ;;
    --timeout=*)
      PROBE_TIMEOUT="${1#*=}"
      shift
      ;;
    --hold-mb=*)
      PROBE_HOLD_MB="${1#*=}"
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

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

# 仅在 build_npu 已编译完成且检测到 Host 侧 C++ 源码更新时，自动增量重编 ascend_gc_moe_ext（约 5 秒，不重编 Ascend C 核）
_need_ext_rebuild() {
  [[ "${GC_MOE_SKIP_EXT_REBUILD:-0}" == "1" ]] && return 1
  if [[ ! -f "${ROOT}/build_npu/lib/libgc_moe_kernels.so" && ! -f "${ROOT}/build_npu/lib/libgc_moe_kernels.a" ]]; then
    return 1
  fi
  local ext_so=""
  local cand
  for cand in "${ROOT}"/ascend_gc_moe_ext*.so; do
    if [[ -f "${cand}" ]]; then
      if [[ -z "${ext_so}" || "${cand}" -nt "${ext_so}" ]]; then
        ext_so="${cand}"
      fi
    fi
  done
  if [[ -z "${ext_so}" ]]; then
    return 0
  fi
  local f
  for f in "${ROOT}/setup.py" "${ROOT}/csrc/runtime/"* "${ROOT}/csrc/kernels/weight_prepack."*; do
    if [[ -f "${f}" && "${f}" -nt "${ext_so}" ]]; then
      return 0
    fi
  done
  return 1
}

if _need_ext_rebuild; then
  echo "=== [Rebuild] Detected updated Host C++ runtime source; rebuilding ascend_gc_moe_ext ==="
  (
    cd "${ROOT}"
    export MAX_JOBS="${GC_MOE_BUILD_JOBS:-8}"
    ASCEND_NPU=1 "${PY_BIN}" -m pip install --no-build-isolation --no-deps -e .
  )
fi

# 执行 NPU 空闲探测 / 等待抢占逻辑
_probe_script="${ROOT}/scripts/wait_and_grab_npu.py"
if [[ -f "${_probe_script}" ]]; then
  _probe_env="$(mktemp "${TMPDIR:-/tmp}/gc_moe_npu_probe.XXXXXX")"
  trap 'rm -f "${_probe_env}"' EXIT
  _probe_args=(
    "--mode" "${PROBE_MODE}"
    "--nproc" "${NPROC}"
    "--interval" "${PROBE_INTERVAL}"
    "--max-idle-mem-mb" "${PROBE_MAX_IDLE_MEM}"
    "--timeout" "${PROBE_TIMEOUT}"
    "--hold-mb" "${PROBE_HOLD_MB}"
    "--python" "${PY_BIN}"
    "--out-env" "${_probe_env}"
  )
  if [[ "${PROBE_HOLD}" == "1" ]]; then
    _probe_args+=("--hold")
  fi
  "${PY_BIN}" "${_probe_script}" "${_probe_args[@]}"

  if [[ -s "${_probe_env}" ]]; then
    _sel_devs="$(grep -m1 '^SELECTED_DEVICES=' "${_probe_env}" | cut -d= -f2- || true)"
    _sel_nproc="$(grep -m1 '^SELECTED_NPROC=' "${_probe_env}" | cut -d= -f2- || true)"
    if [[ -n "${_sel_devs}" ]]; then
      export ASCEND_RT_VISIBLE_DEVICES="${_sel_devs}"
    fi
    if [[ -n "${_sel_nproc}" ]]; then
      NPROC="${_sel_nproc}"
    fi
  fi
  rm -f "${_probe_env}"
  trap - EXIT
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
echo "=== [Env] ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-all} (NPROC=${NPROC}) ==="
echo "=== [Launch] ${TORCHRUN_CMD[*]} --nproc_per_node=${NPROC} ${EXTRA_TORCHRUN_ARGS[*]:-} $* ==="

exec "${TORCHRUN_CMD[@]}" --nproc_per_node="${NPROC}" ${EXTRA_TORCHRUN_ARGS[@]+"${EXTRA_TORCHRUN_ARGS[@]}"} "$@"
