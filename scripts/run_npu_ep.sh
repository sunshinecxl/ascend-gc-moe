#!/usr/bin/env bash
# 单台昇腾 910C 16-Die（EP16）统一启动脚本：自动净化 CANN/SHMEM 环境、增量重编核与扩展、默认等待全部 NPU 空闲后立即抢占并调用 torchrun。
# 用法：
#   bash scripts/run_npu_ep.sh tests/test_npu_ep16.py                    # 默认等待 NPROC 个 Die 空闲后立即抢占启动
#   bash scripts/run_npu_ep.sh --hold tests/test_npu_ep16.py           # 等待期间对先空闲 Die 渐进占卡防被他人抢走
#   bash scripts/run_npu_ep.sh --grab-free tests/test_npu_ep16.py      # 不等待，立即使用当前空闲 Die 的最大 2 的幂子集运行
#   bash scripts/run_npu_ep.sh --no-wait tests/test_npu_ep16.py        # 仅打印空闲状态并直接启动（不等待）
#   可选参数：--interval=2 --max-idle-mem=0 --timeout=0 --hold-mb=512
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 解析前置 NPU 探测与抢占参数（默认 wait-idle；同时兼容对应环境变量）
PROBE_MODE="${GC_MOE_PROBE_MODE:-wait-idle}"
[[ "${GC_MOE_NO_WAIT:-0}" == "1" ]] && PROBE_MODE="report"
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
    --no-wait)
      PROBE_MODE="report"
      PROBE_HOLD=0
      shift
      ;;
    --hold)
      PROBE_MODE="wait-idle"
      PROBE_HOLD=1
      shift
      ;;
    --grab-free)
      PROBE_MODE="grab-free"
      PROBE_HOLD=0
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

# 基于启动脚本自身 PID 分配本次任务专属的统一 NPU HCCL 端口区间（100 个端口，60000..64999），
# Host 侧保持默认 auto（由操作系统动态分配临时端口，避免 16 进程共享单主机 IP 时端口不足）
if [[ -z "${HCCL_NPU_SOCKET_PORT_RANGE:-}" ]]; then
  _hccl_base=$(( 60000 + ($$ % 50) * 100 ))
  export HCCL_NPU_SOCKET_PORT_RANGE="${_hccl_base}-$((_hccl_base + 99))"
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

# 在进入 NPU 等待/抢占之前完成全部 CPU 侧增量构建，基于内容哈希 stamp + 时间戳双重校验，确保核/扩展与当前 git 源码严格一致
_force_ext_rebuild=0
_find_kernel_lib() {
  local cand
  for cand in \
    "${ROOT}/build_npu/lib/libgc_moe_kernels.so" \
    "${ROOT}/build_npu/lib/libgc_moe_kernels.a" \
    "${ROOT}/build_npu/lib64/libgc_moe_kernels.so" \
    "${ROOT}/build_npu/lib64/libgc_moe_kernels.a" \
    "${ROOT}/build_npu/libgc_moe_kernels.so" \
    "${ROOT}/build_npu/libgc_moe_kernels.a"; do
    if [[ -f "${cand}" ]]; then
      printf '%s\n' "${cand}"
      return 0
    fi
  done
  return 1
}

_compute_src_stamp() {
  local -a files=("$@")
  local git_rev="nogit"
  git_rev="$(git -C "${ROOT}" rev-parse HEAD 2>/dev/null || echo nogit)"
  local hasher=""
  if command -v sha256sum >/dev/null 2>&1; then
    hasher="sha256sum"
  elif command -v shasum >/dev/null 2>&1; then
    hasher="shasum -a 256"
  else
    hasher="cksum"
  fi
  {
    printf 'git=%s\n' "${git_rev}"
    local f
    for f in "${files[@]}"; do
      if [[ -f "${f}" ]]; then
        ${hasher} "${f}"
      fi
    done
  } | ${hasher} | awk '{print $1}'
}

_kernel_stamp_now="$(_compute_src_stamp "${ROOT}/CMakeLists.txt" "${ROOT}/csrc/include/"* "${ROOT}/csrc/kernels/"*)"
_kernel_stamp_file="${ROOT}/build_npu/.kernel_stamp"
_need_kernel_rebuild() {
  [[ "${GC_MOE_SKIP_KERNEL_REBUILD:-0}" == "1" ]] && return 1
  [[ -f "${ROOT}/build_npu/CMakeCache.txt" ]] || return 1
  local klib=""
  if ! klib="$(_find_kernel_lib)"; then
    return 0
  fi
  local saved_stamp=""
  if [[ -f "${_kernel_stamp_file}" ]]; then
    saved_stamp="$(cat "${_kernel_stamp_file}" 2>/dev/null || true)"
  fi
  if [[ "${saved_stamp}" != "${_kernel_stamp_now}" ]]; then
    return 0
  fi
  local f
  for f in "${ROOT}/CMakeLists.txt" "${ROOT}/csrc/include/"* "${ROOT}/csrc/kernels/"*; do
    if [[ -f "${f}" && "${f}" -nt "${klib}" ]]; then
      return 0
    fi
  done
  return 1
}

if _need_kernel_rebuild; then
  # ascendc.cmake 的 ExternalProject 外层时间戳无法可靠感知头文件变更，且 merge_obj_text.sh 会原地改写 .o，
  # 因此检测到核或头文件更新时先保存缓存配置并执行干净全量重编 gc_moe_kernels。
  _cached_soc="$(grep -m1 '^SOC_VERSION:STRING=' "${ROOT}/build_npu/CMakeCache.txt" | cut -d= -f2- || true)"
  _cached_klib="$(grep -m1 '^GC_MOE_KERNEL_LIB_TYPE:STRING=' "${ROOT}/build_npu/CMakeCache.txt" | cut -d= -f2- || true)"
  _klib_type="${_cached_klib:-${GC_MOE_KERNEL_LIB_TYPE:-SHARED}}"
  _cmake_args=(
    -S "${ROOT}"
    -B "${ROOT}/build_npu"
    -DRUN_MODE=npu
    "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-Release}"
    "-DGC_MOE_KERNEL_LIB_TYPE=${_klib_type}"
  )
  if [[ -n "${_cached_soc:-${SOC_VERSION:-}}" ]]; then
    _cmake_args+=("-DSOC_VERSION=${_cached_soc:-${SOC_VERSION:-}}")
  fi
  if [[ -n "${SHMEM_HOME:-}" ]]; then
    _cmake_args+=("-DSHMEM_HOME=${SHMEM_HOME}")
  fi
  echo "=== [Rebuild] Detected updated Ascend C kernel/header source; clean rebuilding gc_moe_kernels (${_klib_type}) ==="
  rm -rf "${ROOT}/build_npu" && mkdir -p "${ROOT}/build_npu"
  cmake "${_cmake_args[@]}"
  cmake --build "${ROOT}/build_npu" --target gc_moe_kernels -j"${GC_MOE_BUILD_JOBS:-8}"
  printf '%s\n' "${_kernel_stamp_now}" > "${_kernel_stamp_file}"
  _force_ext_rebuild=1
else
  echo "=== [Rebuild] gc_moe_kernels is up-to-date (git=$(git -C "${ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)) ==="
fi

# 仅在 build_npu 已编译完成且检测到 Host 侧 C++ 源码或核库更新（或 stamp 变化）时，自动增量重编 ascend_gc_moe_ext
_ext_stamp_file="${ROOT}/build_npu/.ext_stamp"
_ext_klib_sig() {
  local klib=""
  if klib="$(_find_kernel_lib)"; then
    printf '%s:%s\n' "$(wc -c < "${klib}")" "$(cksum "${klib}" | awk '{print $1}')"
  else
    printf 'missing\n'
  fi
}
_need_ext_rebuild() {
  [[ "${GC_MOE_SKIP_EXT_REBUILD:-0}" == "1" ]] && return 1
  if ! _find_kernel_lib >/dev/null 2>&1; then
    return 1
  fi
  [[ "${_force_ext_rebuild}" -eq 1 ]] && return 0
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
  local cur_ext_stamp=""
  cur_ext_stamp="$(_compute_src_stamp "${ROOT}/setup.py" "${ROOT}/csrc/include/"* "${ROOT}/csrc/runtime/"* "${ROOT}/csrc/kernels/weight_prepack."*)
klib=$(_ext_klib_sig)"
  local saved_ext_stamp=""
  if [[ -f "${_ext_stamp_file}" ]]; then
    saved_ext_stamp="$(cat "${_ext_stamp_file}" 2>/dev/null || true)"
  fi
  if [[ "${saved_ext_stamp}" != "${cur_ext_stamp}" ]]; then
    return 0
  fi
  local f
  for f in "${ROOT}/setup.py" "${ROOT}/csrc/include/"* "${ROOT}/csrc/runtime/"* "${ROOT}/csrc/kernels/weight_prepack."*; do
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
  {
    _compute_src_stamp "${ROOT}/setup.py" "${ROOT}/csrc/include/"* "${ROOT}/csrc/runtime/"* "${ROOT}/csrc/kernels/weight_prepack."*
    printf 'klib=%s\n' "$(_ext_klib_sig)"
  } > "${_ext_stamp_file}"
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

# 避免 torchrun 默认将 OMP_NUM_THREADS 压成 1 导致 CPU 权重预打包与 FP32 参考计算过慢
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
FIRST_LD="${LD_LIBRARY_PATH%%:*}"
echo "=== [Env] GIT_REV=$(git -C "${ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown) | OMP_NUM_THREADS=${OMP_NUM_THREADS} ==="
echo "=== [Env] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-unknown} ==="
echo "=== [Env] SHMEM_HOME=${SHMEM_HOME:-unknown} ==="
echo "=== [Env] LD_LIBRARY_PATH[0]=${FIRST_LD:-empty} ==="
echo "=== [Env] HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-unset} ==="
echo "=== [Env] HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-auto} ==="
echo "=== [Env] ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-all} (NPROC=${NPROC}) ==="
echo "=== [Launch] ${TORCHRUN_CMD[*]} --nproc_per_node=${NPROC} ${EXTRA_TORCHRUN_ARGS[*]:-} $* ==="

exec "${TORCHRUN_CMD[@]}" --nproc_per_node="${NPROC}" ${EXTRA_TORCHRUN_ARGS[@]+"${EXTRA_TORCHRUN_ARGS[@]}"} "$@"
