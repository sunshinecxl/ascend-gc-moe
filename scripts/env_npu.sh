#!/usr/bin/env bash
# 昇腾 910C 运行与编译环境净化脚本（兼容 bash / zsh `source` 引入，不污染调用方 shell 选项）。
# 功能：
#   1) 按优先级定位目标 CANN 版本（优先 GC_MOE_CANN_PATH -> Conda 环境内 CANN -> Python 前缀 -> CMakeCache -> 系统默认）
#   2) 主动清理 LD_LIBRARY_PATH / PATH / PYTHONPATH 中其他旧版 CANN（如 /usr/local/Ascend/cann-8.5.2）残留路径，
#      同时严格保留 /usr/local/Ascend/driver、/usr/local/Ascend/add-ons、cann-shmem 与 Conda 库路径
#   3) 加载目标 CANN 与 cann-shmem 的 set_env.sh，并将 build_npu/lib、shmem/lib、CANN lib64 置顶于 LD_LIBRARY_PATH

# 兼容 bash / zsh 获取脚本所在项目根目录
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
  _gc_moe_env_src="${BASH_SOURCE[0]}"
elif [[ -n "${ZSH_VERSION:-}" ]]; then
  # shellcheck disable=SC2296
  _gc_moe_env_src="${(%):-%x}"
else
  _gc_moe_env_src="$0"
fi
_gc_moe_root="$(cd "$(dirname "${_gc_moe_env_src}")/.." && pwd)"

# 检测 sort 是否支持 -V（版本号排序）
_gc_moe_sort_versions_desc() {
  if printf '1.0\n' | sort -V >/dev/null 2>&1; then
    sort -V -r
  else
    sort -r
  fi
}

# 给定 CANN 根目录或 set_env.sh 路径，查找匹配的 set_env.sh
_gc_moe_find_env_in_dir() {
  local dir="$1"
  [[ -n "${dir}" && -d "${dir}" ]] || return 1
  local cand
  for cand in "${dir}/set_env.sh" "${dir}/bin/setenv.bash"; do
    if [[ -f "${cand}" ]]; then
      printf '%s\n' "${cand}"
      return 0
    fi
  done
  return 1
}

# 在指定 Ascend 父目录（如 ${CONDA_PREFIX}/Ascend 或 /usr/local/Ascend）下优先选最高版本 cann-*
_gc_moe_pick_env_under_ascend() {
  local base_dir="$1"
  [[ -n "${base_dir}" && -d "${base_dir}" ]] || return 1

  local entry matched=""
  matched="$(
    ls -1 "${base_dir}" 2>/dev/null \
      | grep '^cann-' \
      | _gc_moe_sort_versions_desc \
      | while IFS= read -r entry; do
          if [[ -f "${base_dir}/${entry}/set_env.sh" ]]; then
            printf '%s\n' "${base_dir}/${entry}/set_env.sh"
            break
          fi
        done
  )"
  if [[ -n "${matched}" && -f "${matched}" ]]; then
    printf '%s\n' "${matched}"
    return 0
  fi

  local rel
  for rel in "cann/set_env.sh" "ascend-toolkit/latest/set_env.sh" "ascend-toolkit/set_env.sh" "set_env.sh"; do
    if [[ -f "${base_dir}/${rel}" ]]; then
      printf '%s\n' "${base_dir}/${rel}"
      return 0
    fi
  done
  return 1
}

# 推断当前激活 Python 环境前缀（用于未导出 CONDA_PREFIX 时兜底）
_gc_moe_infer_py_prefix() {
  local py_bin=""
  if [[ -n "${GC_MOE_PYTHON:-}" && -x "${GC_MOE_PYTHON}" && ! -d "${GC_MOE_PYTHON}" ]]; then
    py_bin="${GC_MOE_PYTHON}"
  else
    py_bin="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
  fi
  [[ -n "${py_bin}" ]] || return 1
  local bin_dir prefix
  bin_dir="$(cd "$(dirname "${py_bin}")" 2>/dev/null && pwd)" || return 1
  prefix="$(cd "${bin_dir}/.." 2>/dev/null && pwd)" || return 1
  printf '%s\n' "${prefix}"
}

# 过滤冒号分隔路径变量：删除指向其他 CANN 版本的条目，保留 keep_root 与驱动/SHMEM/系统路径
_gc_moe_filter_cann_paths() {
  local raw_list="$1"
  local keep_root="${2%/}"
  local out=""
  local rest="${raw_list}"
  local item norm is_other_cann

  # 若存在物理路径差异，同时记录 realpath 便于比对软链（如 latest -> cann-9.2.0）
  local keep_real="${keep_root}"
  if [[ -n "${keep_root}" && -d "${keep_root}" ]]; then
    keep_real="$(cd "${keep_root}" 2>/dev/null && pwd -P || printf '%s' "${keep_root}")"
    keep_real="${keep_real%/}"
  fi

  while [[ -n "${rest}" ]]; do
    case "${rest}" in
      *:*)
        item="${rest%%:*}"
        rest="${rest#*:}"
        ;;
      *)
        item="${rest}"
        rest=""
        ;;
    esac
    [[ -n "${item}" ]] || continue
    norm="${item%/}"

    # 显式保留驱动、add-ons 与 cann-shmem 相关路径
    case "${norm}" in
      */Ascend/driver|*/Ascend/driver/*|*/Ascend/add-ons|*/Ascend/add-ons/*|*shmem*)
        out="${out:+${out}:}${item}"
        continue
        ;;
    esac

    # 若属于目标 CANN 根目录（或其软链真实路径），保留
    if [[ -n "${keep_root}" ]]; then
      if [[ "${norm}" == "${keep_root}" || "${norm}" == "${keep_root}/"* || \
            "${norm}" == "${keep_real}" || "${norm}" == "${keep_real}/"* ]]; then
        out="${out:+${out}:}${item}"
        continue
      fi
    fi

    # 剔除其他版本的 CANN / toolkit / nnrt / nnae / latest 路径
    is_other_cann=0
    case "${norm}" in
      */Ascend/cann-*|*/Ascend/cann|*/Ascend/cann/*|\
      */Ascend/ascend-toolkit|*/Ascend/ascend-toolkit/*|\
      */Ascend/nnrt|*/Ascend/nnrt/*|*/Ascend/nnrt-*|\
      */Ascend/nnae|*/Ascend/nnae/*|*/Ascend/nnae-*|\
      */Ascend/latest|*/Ascend/latest/*)
        is_other_cann=1
        ;;
    esac
    if [[ "${is_other_cann}" -eq 0 ]]; then
      out="${out:+${out}:}${item}"
    fi
  done
  printf '%s' "${out}"
}

# 去重路径串并保持首次出现顺序
_gc_moe_dedup_paths() {
  local raw_list="$1"
  local out=""
  local rest="${raw_list}"
  local item
  while [[ -n "${rest}" ]]; do
    case "${rest}" in
      *:*)
        item="${rest%%:*}"
        rest="${rest#*:}"
        ;;
      *)
        item="${rest}"
        rest=""
        ;;
    esac
    [[ -n "${item}" ]] || continue
    case ":${out}:" in
      *":${item}:"*) ;;
      *) out="${out:+${out}:}${item}" ;;
    esac
  done
  printf '%s' "${out}"
}

# 1) 按优先级选择目标 CANN 环境文件
_gc_moe_chosen_env=""
_gc_moe_py_prefix="$(_gc_moe_infer_py_prefix || true)"

if [[ -n "${GC_MOE_CANN_PATH:-}" && -d "${GC_MOE_CANN_PATH}" ]]; then
  _gc_moe_chosen_env="$(_gc_moe_find_env_in_dir "${GC_MOE_CANN_PATH}" || _gc_moe_pick_env_under_ascend "${GC_MOE_CANN_PATH}" || true)"
fi

if [[ -z "${_gc_moe_chosen_env}" && -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/Ascend" ]]; then
  _gc_moe_chosen_env="$(_gc_moe_pick_env_under_ascend "${CONDA_PREFIX}/Ascend" || true)"
fi

if [[ -z "${_gc_moe_chosen_env}" && -z "${CONDA_PREFIX:-}" && -n "${_gc_moe_py_prefix}" && -d "${_gc_moe_py_prefix}/Ascend" ]]; then
  _gc_moe_chosen_env="$(_gc_moe_pick_env_under_ascend "${_gc_moe_py_prefix}/Ascend" || true)"
fi

if [[ -z "${_gc_moe_chosen_env}" && -f "${_gc_moe_root}/build_npu/CMakeCache.txt" ]]; then
  _gc_moe_cached_cann="$(grep -m1 '^ASCEND_HOME_PATH:PATH=' "${_gc_moe_root}/build_npu/CMakeCache.txt" 2>/dev/null | cut -d= -f2- || true)"
  if [[ -n "${_gc_moe_cached_cann}" && -d "${_gc_moe_cached_cann}" ]]; then
    _gc_moe_chosen_env="$(_gc_moe_find_env_in_dir "${_gc_moe_cached_cann}" || true)"
  fi
fi

if [[ -z "${_gc_moe_chosen_env}" && -n "${ASCEND_HOME_PATH:-}" && -d "${ASCEND_HOME_PATH}" ]]; then
  _gc_moe_chosen_env="$(_gc_moe_find_env_in_dir "${ASCEND_HOME_PATH}" || true)"
fi

if [[ -z "${_gc_moe_chosen_env}" ]]; then
  _gc_moe_chosen_env="$(_gc_moe_pick_env_under_ascend "/usr/local/Ascend" || _gc_moe_pick_env_under_ascend "${HOME}/Ascend" || true)"
fi

# 2) 解析目标 CANN 根目录并清洗旧版 CANN 环境变量（防混用旧版 libruntime.so）
_gc_moe_target_cann=""
if [[ -n "${_gc_moe_chosen_env}" ]]; then
  _gc_moe_env_dir="$(cd "$(dirname "${_gc_moe_chosen_env}")" 2>/dev/null && pwd)"
  if [[ "$(basename "${_gc_moe_env_dir}")" == "bin" ]]; then
    _gc_moe_target_cann="$(cd "${_gc_moe_env_dir}/.." 2>/dev/null && pwd)"
  else
    _gc_moe_target_cann="${_gc_moe_env_dir}"
  fi

  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$(_gc_moe_filter_cann_paths "${LD_LIBRARY_PATH}" "${_gc_moe_target_cann}")"
  fi
  if [[ -n "${PATH:-}" ]]; then
    export PATH="$(_gc_moe_filter_cann_paths "${PATH}" "${_gc_moe_target_cann}")"
  fi
  if [[ -n "${PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$(_gc_moe_filter_cann_paths "${PYTHONPATH}" "${_gc_moe_target_cann}")"
  fi

  unset ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_CANN_PACKAGE_PATH ASCEND_OPP_PATH ASCEND_AICPU_PATH TOOLCHAIN_HOME
  # shellcheck disable=SC1090
  source "${_gc_moe_chosen_env}"
  export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-${_gc_moe_target_cann}}}"
elif [[ -n "${ASCEND_HOME_PATH:-}" && -d "${ASCEND_HOME_PATH}" ]]; then
  _gc_moe_target_cann="${ASCEND_HOME_PATH}"
fi

# 3) 自动探测并加载 cann-shmem 的 set_env.sh（官方默认导出 SHMEM_HOME_PATH）
for _gc_moe_shmem_env in \
  "${SHMEM_HOME:-}/set_env.sh" \
  "${SHMEM_HOME_PATH:-}/set_env.sh" \
  "/usr/local/Ascend/shmem/latest/set_env.sh" \
  "/usr/local/Ascend/shmem/set_env.sh" \
  "${HOME}/Ascend/shmem/latest/set_env.sh" \
  "${HOME}/Ascend/shmem/set_env.sh" \
  "${HOME}/shmem/install/set_env.sh" \
  "${HOME}/cann-shmem/install/set_env.sh" \
  "${_gc_moe_root}/../shmem/install/set_env.sh" \
  "${_gc_moe_root}/../cann-shmem/install/set_env.sh"; do
  if [[ -n "${_gc_moe_shmem_env}" && -f "${_gc_moe_shmem_env}" ]]; then
    # shellcheck disable=SC1090
    source "${_gc_moe_shmem_env}"
    break
  fi
done

if [[ -z "${SHMEM_HOME:-}" && -n "${SHMEM_HOME_PATH:-}" ]]; then
  export SHMEM_HOME="${SHMEM_HOME_PATH}"
fi

# 4) 按严格优先级前置 LD_LIBRARY_PATH：build_npu/lib -> shmem/lib -> CANN lib64 -> Conda lib
_gc_moe_ld_prepend=""
_gc_moe_add_ld_front() {
  local d="$1"
  if [[ -n "${d}" && -d "${d}" ]]; then
    _gc_moe_ld_prepend="${_gc_moe_ld_prepend:+${_gc_moe_ld_prepend}:}${d}"
  fi
}

_gc_moe_add_ld_front "${_gc_moe_root}/build_npu/lib"
_gc_moe_add_ld_front "${_gc_moe_root}/build_npu"
_gc_moe_add_ld_front "${_gc_moe_root}/build_npu/lib64"
if [[ -n "${SHMEM_HOME:-}" ]]; then
  _gc_moe_add_ld_front "${SHMEM_HOME}/shmem/lib"
  _gc_moe_add_ld_front "${SHMEM_HOME}/lib"
  _gc_moe_add_ld_front "${SHMEM_HOME}/lib64"
fi
if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
  _gc_moe_add_ld_front "${ASCEND_HOME_PATH}/lib64"
  _gc_moe_add_ld_front "${ASCEND_HOME_PATH}/runtime/lib64"
  _gc_moe_add_ld_front "${ASCEND_HOME_PATH}/aarch64-linux/lib64"
fi
_gc_moe_active_prefix="${CONDA_PREFIX:-${_gc_moe_py_prefix:-}}"
if [[ -n "${_gc_moe_active_prefix}" && -d "${_gc_moe_active_prefix}/lib" ]]; then
  _gc_moe_add_ld_front "${_gc_moe_active_prefix}/lib"
fi

# 5) 末尾兜底追加驱动库目录（若存在且尚未包含）
_gc_moe_ld_tail="${LD_LIBRARY_PATH:-}"
for _gc_moe_drv in \
  "/usr/local/Ascend/driver/lib64/driver" \
  "/usr/local/Ascend/driver/lib64/common" \
  "/usr/local/Ascend/driver/lib64"; do
  if [[ -d "${_gc_moe_drv}" ]]; then
    _gc_moe_ld_tail="${_gc_moe_ld_tail:+${_gc_moe_ld_tail}:}${_gc_moe_drv}"
  fi
done

_gc_moe_ld_merged="${_gc_moe_ld_prepend}${_gc_moe_ld_tail:+:${_gc_moe_ld_tail}}"
export LD_LIBRARY_PATH="$(_gc_moe_dedup_paths "${_gc_moe_ld_merged}")"

# 规避多进程/共享服务器争抢 HCCL 默认固定端口 16666（报错 EI0020）
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-60000-60063}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60100-60163}"
# CANN 9.2.0 要求 HCCL_CONNECT_TIMEOUT 位于 [120, 7200]，若交互式环境残留小于 120 的旧值则清除以使用官方默认值
case "${HCCL_CONNECT_TIMEOUT:-}" in
  ''|*[!0-9]*) ;;
  *)
    if [[ "${HCCL_CONNECT_TIMEOUT}" -lt 120 ]]; then
      unset HCCL_CONNECT_TIMEOUT
    fi
    ;;
esac

# 清理临时变量，保持交互式 shell 整洁
unset _gc_moe_env_src _gc_moe_chosen_env _gc_moe_env_dir _gc_moe_target_cann _gc_moe_cached_cann
unset _gc_moe_shmem_env _gc_moe_ld_prepend _gc_moe_ld_tail _gc_moe_ld_merged _gc_moe_drv
unset _gc_moe_active_prefix _gc_moe_py_prefix
