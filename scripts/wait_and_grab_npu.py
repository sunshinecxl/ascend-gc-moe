#!/usr/bin/env python3
"""昇腾 910C NPU 空闲状态探测与立即抢占工具（仅依赖 Python 标准库）。

功能：
  1. 解析 `npu-smi info` 的设备拓扑与底部进程占用表，精确映射 (npu_id, chip_id) -> 逻辑 Die ID。
  2. 选卡策略优先选择同卡双 Die 配对 `(2*c, 2*c+1)`，最大化卡内 HCCS 带宽亲和性（匹配 `my_pe ^ 1`）。
  3. 支持三种模式：
     - report    : 快速打印当前空闲与占用 Die 概要（默认，不修改环境变量）
     - grab-free : 立即按当前空闲 Die 数向下取最大 2 的幂（16/8/4/2/1）并输出设备列表
     - wait-idle : 轮询等待直到至少有目标数量 `nproc` 个空闲 Die，可选 `--hold` 对先空闲的 Die 渐进占卡防抢占，
                   就绪后立即释放占位进程并写出选定设备列表供启动脚本无缝拉起 `torchrun`。
"""

from __future__ import annotations

import argparse
import atexit
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

_PROC_ROW_RE = re.compile(
    r"^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|"
)
_TOP_NPU_ROW_RE = re.compile(r"^\|\s*(\d+)\s+[^|]+\|\s*[^|]*\|")
_DAVINCI_RE = re.compile(r"^davinci(\d+)$")


@dataclass(frozen=True)
class ProcEntry:
    npu_id: int
    chip_id: int
    pid: int
    name: str
    mem_mb: int


def find_npu_smi() -> Optional[str]:
    """按优先级定位 npu-smi 可执行文件（支持通过 GC_MOE_NPU_SMI 注入测试替身）。"""
    override = os.environ.get("GC_MOE_NPU_SMI", "").strip()
    if override and os.path.isfile(override) and os.access(override, os.X_OK):
        return override
    found = shutil.which("npu-smi")
    if found:
        return found
    for cand in (
        "/usr/local/sbin/npu-smi",
        "/usr/sbin/npu-smi",
        "/usr/local/Ascend/driver/tools/npu-smi",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _enumerate_davinci_ids() -> List[int]:
    """扫描 /dev/davinci[0-9]* 获取物理/逻辑可见设备编号。"""
    dev_dir = Path("/dev")
    if not dev_dir.is_dir():
        return []
    ids: List[int] = []
    try:
        for entry in dev_dir.iterdir():
            m = _DAVINCI_RE.match(entry.name)
            if m:
                ids.append(int(m.group(1)))
    except OSError:
        return []
    return sorted(set(ids))


def parse_npu_smi_info(
    output: str,
    davinci_ids: Optional[Sequence[int]] = None,
) -> Tuple[List[int], Dict[int, List[ProcEntry]], int]:
    """解析 npu-smi info 输出，返回 (全部逻辑 Die 列表, 每个 Die 的占用进程列表, chips_per_npu)。"""
    lines = output.splitlines()
    in_proc_table = False
    top_npu_ids: Set[int] = set()
    procs: List[ProcEntry] = []

    for line in lines:
        if "Process id" in line and "Process memory" in line:
            in_proc_table = True
            continue
        if in_proc_table:
            m = _PROC_ROW_RE.match(line.strip())
            if m:
                procs.append(
                    ProcEntry(
                        npu_id=int(m.group(1)),
                        chip_id=int(m.group(2)),
                        pid=int(m.group(3)),
                        name=m.group(4).strip(),
                        mem_mb=int(m.group(5)),
                    )
                )
        else:
            # 顶部设备概要表中形如 "| 0   910C   | OK   | ..." 的行首数字为物理 NPU 卡号
            if line.strip().startswith("|") and "NPU" not in line and "Chip" not in line:
                if "OK" in line or "Alarm" in line or "Warn" in line or "Healthy" in line:
                    m_top = _TOP_NPU_ROW_RE.match(line.strip())
                    if m_top:
                        top_npu_ids.add(int(m_top.group(1)))

    dav_list = list(davinci_ids) if davinci_ids is not None else _enumerate_davinci_ids()

    max_npu_from_proc = max((p.npu_id for p in procs), default=-1)
    max_chip_from_proc = max((p.chip_id for p in procs), default=-1)
    num_npus_hint = max(
        (max(top_npu_ids) + 1) if top_npu_ids else 0,
        max_npu_from_proc + 1,
    )

    if dav_list and num_npus_hint > 0 and len(dav_list) >= num_npus_hint and len(dav_list) % num_npus_hint == 0:
        chips_per_npu = max(1, len(dav_list) // num_npus_hint)
    elif max_chip_from_proc >= 1:
        chips_per_npu = max_chip_from_proc + 1
    elif len(dav_list) == 16:
        chips_per_npu = 2
    else:
        chips_per_npu = 2 if (num_npus_hint == 8 and not dav_list) else 1

    # 若顶部有 8 张卡且未扫描到 /dev/davinci*，按双 Die 910C 默认推导 0..15
    if num_npus_hint > 0:
        total_dies = max(num_npus_hint * chips_per_npu, len(dav_list))
        all_dies = sorted(set(dav_list) | set(range(total_dies))) if not dav_list else sorted(dav_list)
        if dav_list and len(dav_list) < num_npus_hint * chips_per_npu:
            all_dies = list(range(num_npus_hint * chips_per_npu))
    elif dav_list:
        all_dies = sorted(dav_list)
    else:
        all_dies = []

    die_procs: Dict[int, List[ProcEntry]] = {d: [] for d in all_dies}
    for p in procs:
        logical_die = p.npu_id * chips_per_npu + p.chip_id
        die_procs.setdefault(logical_die, []).append(p)
    all_dies = sorted(die_procs.keys())
    return all_dies, die_procs, chips_per_npu


def parse_visible_devices_env(raw: str, all_dies: Sequence[int]) -> List[int]:
    """解析用户显式传入的 ASCEND_RT_VISIBLE_DEVICES，与探测结果取交集并保持顺序。"""
    raw = raw.strip()
    if not raw:
        return list(all_dies)
    allowed = set(all_dies)
    out: List[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok.isdigit():
            continue
        die = int(tok)
        if (not allowed or die in allowed) and die not in out:
            out.append(die)
    return out


def select_dies_hccs_affinity(
    candidate_dies: Sequence[int],
    count: int,
    chips_per_npu: int = 2,
) -> List[int]:
    """优先成对选取同物理卡双 Die（提升卡内 HCCS 带宽亲和性），再按升序补齐剩余数量。"""
    unique = sorted(set(candidate_dies))
    if count <= 0 or len(unique) <= count:
        return unique[: max(0, count)]

    chosen: List[int] = []
    chosen_set: Set[int] = set()

    if chips_per_npu > 1:
        by_card: Dict[int, List[int]] = {}
        for d in unique:
            by_card.setdefault(d // chips_per_npu, []).append(d)
        # 优先选择整卡完整空闲的双 Die / 多 Die 组合
        for card_id in sorted(by_card.keys()):
            group = by_card[card_id]
            if len(group) == chips_per_npu and len(chosen) + len(group) <= count:
                chosen.extend(group)
                chosen_set.update(group)

    for d in unique:
        if len(chosen) >= count:
            break
        if d not in chosen_set:
            chosen.append(d)
            chosen_set.add(d)

    return sorted(chosen)


def largest_pow2_le(n: int) -> int:
    """返回不超过 n 的最大 2 的幂（n <= 0 时返回 0）。"""
    if n <= 0:
        return 0
    p = 1
    while (p << 1) <= n:
        p <<= 1
    return p


def query_npu_state(
    npu_smi: str,
    max_idle_mem_mb: int = 0,
    ignore_visible_env: bool = False,
    own_holder_pids: Optional[Set[int]] = None,
) -> Tuple[List[int], List[int], Dict[int, List[ProcEntry]], int]:
    """执行一次 npu-smi info 并划分空闲与占用 Die。"""
    res = subprocess.run(
        [npu_smi, "info"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"npu-smi info 执行失败 (rc={res.returncode}): {res.stderr.strip()}")

    # 若设置了测试桩环境变量 GC_MOE_MOCK_DAVINCI_COUNT，则按指定数量生成逻辑 Die 列表
    mock_cnt = os.environ.get("GC_MOE_MOCK_DAVINCI_COUNT", "").strip()
    dav_override = list(range(int(mock_cnt))) if mock_cnt.isdigit() else None
    all_dies, die_procs, chips_per_npu = parse_npu_smi_info(res.stdout, davinci_ids=dav_override)

    if not ignore_visible_env:
        vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
        if vis:
            all_dies = parse_visible_devices_env(vis, all_dies)

    own_pids = own_holder_pids or set()
    idle_dies: List[int] = []
    busy_dies: List[int] = []
    for d in all_dies:
        external_procs = [p for p in die_procs.get(d, []) if p.pid not in own_pids]
        used_mb = sum(p.mem_mb for p in external_procs)
        if not external_procs or (max_idle_mem_mb > 0 and used_mb <= max_idle_mem_mb):
            idle_dies.append(d)
        else:
            busy_dies.append(d)

    return idle_dies, busy_dies, die_procs, chips_per_npu


def _format_busy_summary(busy_dies: Sequence[int], die_procs: Dict[int, List[ProcEntry]]) -> str:
    parts: List[str] = []
    for d in busy_dies:
        ps = die_procs.get(d, [])
        if ps:
            desc = ",".join(f"{p.name}:{p.mem_mb}MB" for p in ps)
            parts.append(f"{d}({desc})")
        else:
            parts.append(str(d))
    return ", ".join(parts)


class DieHolderManager:
    """在 --wait-idle --hold 模式下对先空闲的 Die 启动轻量占位进程，防止等待期间被其他任务抢走。"""

    def __init__(self, python_bin: str, hold_mb: int = 512) -> None:
        self._python_bin = python_bin
        self._hold_mb = max(64, hold_mb)
        self._holders: Dict[int, subprocess.Popen[str]] = {}
        self._atexit_done = False
        atexit.register(self.release_all)

    @property
    def held_dies(self) -> Set[int]:
        alive: Set[int] = set()
        for d, proc in list(self._holders.items()):
            if proc.poll() is None:
                alive.add(d)
            else:
                self._holders.pop(d, None)
        return alive

    @property
    def pids(self) -> Set[int]:
        return {proc.pid for proc in self._holders.values() if proc.poll() is None}

    def hold_die(self, die_id: int) -> None:
        if die_id in self._holders and self._holders[die_id].poll() is None:
            return
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(die_id)
        code = (
            "import signal, sys, time, torch, torch_npu\n"
            "torch.npu.set_device(0)\n"
            f"buf = torch.empty(({self._hold_mb} * 1024 * 1024,), dtype=torch.uint8, device='npu:0')\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "while True:\n"
            "    time.sleep(0.5)\n"
        )
        proc = subprocess.Popen(
            [self._python_bin, "-c", code],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._holders[die_id] = proc
        print(f"[NPU Probe] 已临时占位空闲 Die {die_id} (PID={proc.pid}, {self._hold_mb}MB)", file=sys.stderr, flush=True)

    def release_all(self) -> None:
        if self._atexit_done and not self._holders:
            return
        self._atexit_done = True
        procs = list(self._holders.values())
        self._holders.clear()
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + 5.0
        for proc in procs:
            if proc.poll() is None:
                remain = max(0.1, deadline - time.monotonic())
                try:
                    proc.wait(timeout=remain)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass


def _write_out_env(out_env: Optional[str], selected_dies: Sequence[int], selected_nproc: int) -> None:
    if not out_env:
        return
    csv = ",".join(str(d) for d in selected_dies)
    Path(out_env).write_text(
        f"SELECTED_DEVICES={csv}\nSELECTED_NPROC={selected_nproc}\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="昇腾 910C NPU 空闲探测与立即抢占工具")
    parser.add_argument("--mode", choices=("report", "grab-free", "wait-idle"), default="report")
    parser.add_argument("--nproc", type=int, default=16, help="目标逻辑 Die 数量（默认 16）")
    parser.add_argument("--interval", type=float, default=2.0, help="轮询间隔秒数（默认 2.0）")
    parser.add_argument("--max-idle-mem-mb", type=int, default=0, help="判定为空闲的显存阈值 MB（默认 0）")
    parser.add_argument("--timeout", type=float, default=0.0, help="最长等待秒数（0 表示无限等待）")
    parser.add_argument("--hold", action="store_true", help="等待期间对先空闲的 Die 渐进占卡防止被其他任务抢占")
    parser.add_argument("--hold-mb", type=int, default=512, help="占位进程申请显存大小 MB（默认 512）")
    parser.add_argument("--python", dest="python_bin", default=sys.executable, help="用于 --hold 的 Python 解释器")
    parser.add_argument("--out-env", default="", help="输出 SELECTED_DEVICES / SELECTED_NPROC 的文件路径")
    parser.add_argument("--ignore-visible-env", action="store_true", help="忽略当前 ASCEND_RT_VISIBLE_DEVICES")
    args = parser.parse_args()

    npu_smi = find_npu_smi()
    if npu_smi is None:
        print("[NPU Probe WARN] 未找到 npu-smi，跳过空闲检测。", file=sys.stderr, flush=True)
        return 0 if args.mode == "report" else 2

    if args.mode == "report":
        idle, busy, die_procs, _ = query_npu_state(
            npu_smi,
            max_idle_mem_mb=args.max_idle_mem_mb,
            ignore_visible_env=args.ignore_visible_env,
        )
        total = len(idle) + len(busy)
        print(f"[NPU Probe] 空闲 Die ({len(idle)}/{total}): {idle}", file=sys.stderr, flush=True)
        if busy:
            print(
                f"[NPU Probe] 占用 Die ({len(busy)}/{total}): {_format_busy_summary(busy, die_procs)}",
                file=sys.stderr,
                flush=True,
            )
            print(
                "[NPU Probe] 提示：如需等待空闲后自动抢占启动，可加 --wait-idle 或 --wait-idle --hold；"
                "如需仅用当前空闲卡立即运行，可加 --grab-free。",
                file=sys.stderr,
                flush=True,
            )
        return 0

    if args.mode == "grab-free":
        idle, busy, die_procs, chips_per_npu = query_npu_state(
            npu_smi,
            max_idle_mem_mb=args.max_idle_mem_mb,
            ignore_visible_env=args.ignore_visible_env,
        )
        ep = largest_pow2_le(min(args.nproc, len(idle)))
        if ep == 0:
            print(
                f"[NPU Probe ERROR] 当前无可用空闲 Die（占用: {_format_busy_summary(busy, die_procs)}）。",
                file=sys.stderr,
                flush=True,
            )
            return 2
        chosen = select_dies_hccs_affinity(idle, ep, chips_per_npu=chips_per_npu)
        print(
            f"[NPU Probe] --grab-free 立即选中 {len(chosen)} 个空闲 Die: {chosen} (EP{ep})",
            file=sys.stderr,
            flush=True,
        )
        _write_out_env(args.out_env, chosen, ep)
        return 0

    # wait-idle 模式（可选 --hold 渐进占位）
    holder = DieHolderManager(args.python_bin, hold_mb=args.hold_mb) if args.hold else None

    def _on_signal(signum: int, _frame: object) -> None:
        if holder is not None:
            holder.release_all()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    start_ts = time.monotonic()
    last_idle_snapshot: Optional[Tuple[int, ...]] = None
    last_log_ts = 0.0

    try:
        while True:
            own_pids = holder.pids if holder is not None else set()
            idle, busy, die_procs, chips_per_npu = query_npu_state(
                npu_smi,
                max_idle_mem_mb=args.max_idle_mem_mb,
                ignore_visible_env=args.ignore_visible_env,
                own_holder_pids=own_pids,
            )
            total = len(idle) + len(busy)
            now = time.monotonic()
            snap = tuple(idle)

            if len(idle) >= args.nproc:
                chosen = select_dies_hccs_affinity(idle, args.nproc, chips_per_npu=chips_per_npu)
                if holder is not None:
                    holder.release_all()
                print(
                    f"[NPU Probe] 空闲 NPU 已就绪 ({len(idle)}/{total} >= {args.nproc})，"
                    f"立即抢占启动 Die={chosen}!",
                    file=sys.stderr,
                    flush=True,
                )
                _write_out_env(args.out_env, chosen, args.nproc)
                return 0

            if holder is not None:
                # 对新释放的空闲 Die 渐进占卡，防止等待剩余卡释放期间被他人抢占
                for d in select_dies_hccs_affinity(idle, min(len(idle), args.nproc), chips_per_npu=chips_per_npu):
                    if d not in holder.held_dies:
                        holder.hold_die(d)

            if snap != last_idle_snapshot or (now - last_log_ts) >= 30.0:
                waited = int(now - start_ts)
                held_info = f", 已占位={sorted(holder.held_dies)}" if holder is not None else ""
                print(
                    f"[NPU Probe] 等待中 ({waited}s): 空闲 {len(idle)}/{args.nproc} (总 {total}) "
                    f"idle={idle}{held_info} | busy={_format_busy_summary(busy, die_procs)}",
                    file=sys.stderr,
                    flush=True,
                )
                last_idle_snapshot = snap
                last_log_ts = now

            if args.timeout > 0 and (now - start_ts) >= args.timeout:
                print(
                    f"[NPU Probe ERROR] 等待 {args.timeout:.1f}s 超时，仍仅空闲 {len(idle)}/{args.nproc} 个 Die。",
                    file=sys.stderr,
                    flush=True,
                )
                return 2

            time.sleep(max(0.2, args.interval))
    finally:
        if holder is not None:
            holder.release_all()


if __name__ == "__main__":
    raise SystemExit(main())
