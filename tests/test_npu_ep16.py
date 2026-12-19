"""单台昇腾 910C 16-Die（EP16）上板精度与 aclgraph 多 batch 重放验证脚本。"""

import os
import time
import torch
import torch.distributed as dist

# 必须先于 torch_npu 导入 ascend_gc_moe：在污染的 LD_LIBRARY_PATH 下优先以 RTLD_GLOBAL 预加载匹配的 CANN 动态库
import ascend_gc_moe
import torch_npu  # noqa: F401


def _check_output_or_dump(tag: str, y_tensor: torch.Tensor, symm_buf, rank: int, T: int, elapsed_ms: float) -> None:
    """校验输出有限且非全 0；失败时立刻回读对称堆与 L2 中间区状态，精准定位故障阶段。"""
    is_fin = bool(torch.isfinite(y_tensor).all().item())
    y_max = y_tensor.float().abs().max().item() if is_fin else float("nan")
    if not is_fin or y_max <= 0.0:
        diag = ascend_gc_moe.inspect_workspace_state(symm_buf, T)
        print(
            f"[DIAG rank={rank} {tag} T={T} elapsed_ms={elapsed_ms:.2f} finite={is_fin} max_abs={y_max}]\n{diag}",
            flush=True,
        )
        if not is_fin:
            raise AssertionError(f"Non-finite output on rank {rank}, {tag}, T={T}")
        raise AssertionError(f"All-zero output on rank {rank}, {tag}, T={T}")


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    E = 256
    e_local = E // world_size
    H = 4096
    I = 1536
    k = 8
    capacity = 128

    symm_buf = None
    task_ok = False
    try:
        with ascend_gc_moe.get_symm_buffer_for_gc_moe(
            group=dist.group.WORLD,
            num_experts=E,
            capacity=capacity,
            topk=k,
            hidden=H,
            intermediate=I,
            num_shared_experts=1,
        ) as symm_buf:
            # 路由专家权重按 rank 区分种子
            torch.manual_seed(42 + rank)
            w1_local = torch.randint(-40, 41, (e_local, 2 * I, H), dtype=torch.int8)
            w2_local = torch.randint(-40, 41, (e_local, H, I), dtype=torch.int8)
            w1_sc = torch.empty((e_local, 2 * I), dtype=torch.float32).uniform_(0.005, 0.02)
            w2_sc = torch.empty((e_local, H), dtype=torch.float32).uniform_(0.005, 0.02)

            w1_nz, w2_nz, w1_sc_inter, w2_sc_dev = ascend_gc_moe.transform_weights_for_gc_moe(
                w1_local, w2_local, w1_sc, w2_sc, target_device=device
            )

            # 共享专家权重在所有 rank 间保持完全一致
            torch.manual_seed(2026)
            sw1 = torch.randint(-40, 41, (1, 2 * I, H), dtype=torch.int8)
            sw2 = torch.randint(-40, 41, (1, H, I), dtype=torch.int8)
            sw1_sc = torch.empty((1, 2 * I), dtype=torch.float32).uniform_(0.005, 0.02)
            sw2_sc = torch.empty((1, H), dtype=torch.float32).uniform_(0.005, 0.02)
            sw1_nz, sw2_nz, sw1_sc_inter, sw2_sc_dev = ascend_gc_moe.transform_weights_for_gc_moe(
                sw1, sw2, sw1_sc, sw2_sc, target_device=device
            )

            for T in (1, 8, 32, 128):
                torch.manual_seed(1000 + T * 100 + rank)
                x_int8 = torch.randint(-60, 61, (T, H), dtype=torch.int8, device=device)
                x_scale = torch.empty((T,), dtype=torch.float32, device=device).uniform_(0.01, 0.05)
                # 每个 Token 采样互不重复的 top-k 专家编号
                topk_idx = torch.topk(torch.randn((T, E), device=device), k, dim=-1).indices.to(torch.int32)
                topk_w = torch.softmax(torch.randn((T, k), dtype=torch.float32, device=device), dim=-1)
                y = torch.empty((T, H), dtype=torch.bfloat16, device=device)

                # 对 T == 1 依次递进校验：Eager Mode B -> Eager Mode A -> aclgraph Mode A
                y_mode_b = None
                y_eager = None
                prev_mode = os.environ.get("GC_MOE_ASCEND_MODE")
                if T == 1:
                    try:
                        os.environ["GC_MOE_ASCEND_MODE"] = "B"
                        y_mode_b = torch.empty((T, H), dtype=torch.bfloat16, device=device)
                        t0 = time.perf_counter()
                        ascend_gc_moe.w8a8_gc_moe(
                            y_mode_b, x_int8, x_scale, topk_idx, topk_w,
                            w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, symm_buf,
                            shared_w1_nz=sw1_nz, shared_w2_nz=sw2_nz,
                            shared_w1_scale=sw1_sc_inter, shared_w2_scale=sw2_sc_dev,
                            use_aclgraph=False,
                        )
                        torch.npu.synchronize()
                        elapsed_b = (time.perf_counter() - t0) * 1000.0
                        _check_output_or_dump("modeB_eager", y_mode_b, symm_buf, rank, T, elapsed_b)
                        if rank == 0:
                            print(
                                f"[PASS] EP{world_size} T=1 Mode B eager: max_abs={y_mode_b.float().abs().max().item():.4f}, {elapsed_b:.2f} ms",
                                flush=True,
                            )
                    finally:
                        if prev_mode is None:
                            os.environ.pop("GC_MOE_ASCEND_MODE", None)
                        else:
                            os.environ["GC_MOE_ASCEND_MODE"] = prev_mode

                    y_eager = torch.empty((T, H), dtype=torch.bfloat16, device=device)
                    t0 = time.perf_counter()
                    ascend_gc_moe.w8a8_gc_moe(
                        y_eager, x_int8, x_scale, topk_idx, topk_w,
                        w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, symm_buf,
                        shared_w1_nz=sw1_nz, shared_w2_nz=sw2_nz,
                        shared_w1_scale=sw1_sc_inter, shared_w2_scale=sw2_sc_dev,
                        use_aclgraph=False,
                    )
                    torch.npu.synchronize()
                    elapsed_a = (time.perf_counter() - t0) * 1000.0
                    _check_output_or_dump("modeA_eager", y_eager, symm_buf, rank, T, elapsed_a)
                    assert torch.equal(y_mode_b, y_eager), (
                        f"Mode B vs Mode A eager mismatch on rank {rank}, T={T}"
                    )
                    if rank == 0:
                        print(
                            f"[PASS] EP{world_size} T=1 Mode A eager == Mode B: max_abs={y_eager.float().abs().max().item():.4f}, {elapsed_a:.2f} ms",
                            flush=True,
                        )

                # 对 T == 8 先执行 1 次 Eager 路径校验（对比 Eager 与 aclgraph 输出是否逐比特一致）
                if T == 8:
                    y_eager = torch.empty((T, H), dtype=torch.bfloat16, device=device)
                    t0 = time.perf_counter()
                    ascend_gc_moe.w8a8_gc_moe(
                        y_eager, x_int8, x_scale, topk_idx, topk_w,
                        w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, symm_buf,
                        shared_w1_nz=sw1_nz, shared_w2_nz=sw2_nz,
                        shared_w1_scale=sw1_sc_inter, shared_w2_scale=sw2_sc_dev,
                        use_aclgraph=False,
                    )
                    torch.npu.synchronize()
                    elapsed_e = (time.perf_counter() - t0) * 1000.0
                    _check_output_or_dump("modeA_eager", y_eager, symm_buf, rank, T, elapsed_e)

                # 连续执行 3 次（第 1 次捕获并执行，第 2/3 次跨 parity 双缓冲零 Host 重置重放 aclgraph）
                y_first = None
                for rep in range(3):
                    t0 = time.perf_counter()
                    ascend_gc_moe.w8a8_gc_moe(
                        y, x_int8, x_scale, topk_idx, topk_w,
                        w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, symm_buf,
                        shared_w1_nz=sw1_nz, shared_w2_nz=sw2_nz,
                        shared_w1_scale=sw1_sc_inter, shared_w2_scale=sw2_sc_dev,
                        use_aclgraph=True,
                    )
                    torch.npu.synchronize()
                    elapsed_g = (time.perf_counter() - t0) * 1000.0
                    _check_output_or_dump(f"aclgraph_rep{rep}", y, symm_buf, rank, T, elapsed_g)
                    if rep == 0:
                        y_first = y.clone()
                        if y_eager is not None:
                            assert torch.equal(y_eager, y), (
                                f"Eager vs aclgraph mismatch on rank {rank}, T={T}"
                            )
                    else:
                        assert torch.equal(y_first, y), (
                            f"Non-deterministic aclgraph replay on rank {rank}, T={T}, rep={rep}"
                        )

                if rank == 0:
                    print(
                        f"[PASS] EP{world_size} NPU replay T={T} (x3): finite, non-zero (max_abs={y.float().abs().max().item():.4f}) & bit-exact, shape={tuple(y.shape)}",
                        flush=True,
                    )

                # 对 T == 8 跨全部 Rank 仅汇总轻量的输入/元数据/输出（< 1MB），
                # 在 rank 0 CPU 上按相同随机种子确定性重建全量权重，节省每卡 ~4.8GB 临时 HBM 与 77GB HCCL 传输
                if T == 8:
                    gathered_x = [torch.empty_like(x_int8) for _ in range(world_size)]
                    gathered_x_sc = [torch.empty_like(x_scale) for _ in range(world_size)]
                    gathered_idx = [torch.empty_like(topk_idx) for _ in range(world_size)]
                    gathered_tw = [torch.empty_like(topk_w) for _ in range(world_size)]
                    gathered_y = [torch.empty_like(y) for _ in range(world_size)]

                    dist.all_gather(gathered_x, x_int8.contiguous())
                    dist.all_gather(gathered_x_sc, x_scale.contiguous())
                    dist.all_gather(gathered_idx, topk_idx.contiguous())
                    dist.all_gather(gathered_tw, topk_w.contiguous())
                    dist.all_gather(gathered_y, y.contiguous())

                    ok_flag = torch.tensor([1], dtype=torch.int32, device=device)
                    if rank == 0:
                        x_all_cpu = torch.stack([t.cpu() for t in gathered_x], dim=0)
                        x_sc_all_cpu = torch.stack([t.cpu() for t in gathered_x_sc], dim=0)
                        idx_all_cpu = torch.stack([t.cpu() for t in gathered_idx], dim=0)
                        tw_all_cpu = torch.stack([t.cpu() for t in gathered_tw], dim=0)
                        y_all_cpu = torch.stack([t.cpu() for t in gathered_y], dim=0).float()

                        w1_list, w2_list, w1_sc_list, w2_sc_list = [], [], [], []
                        for r in range(world_size):
                            torch.manual_seed(42 + r)
                            w1_r = torch.randint(-40, 41, (e_local, 2 * I, H), dtype=torch.int8)
                            w2_r = torch.randint(-40, 41, (e_local, H, I), dtype=torch.int8)
                            w1_sc_r = torch.empty((e_local, 2 * I), dtype=torch.float32).uniform_(0.005, 0.02)
                            w2_sc_r = torch.empty((e_local, H), dtype=torch.float32).uniform_(0.005, 0.02)
                            w1_list.append(w1_r)
                            w2_list.append(w2_r)
                            w1_sc_list.append(w1_sc_r)
                            w2_sc_list.append(w2_sc_r)
                        w1_all_cpu = torch.cat(w1_list, dim=0)
                        w2_all_cpu = torch.cat(w2_list, dim=0)
                        w1_sc_all_cpu = torch.cat(w1_sc_list, dim=0)
                        w2_sc_all_cpu = torch.cat(w2_sc_list, dim=0)
                        del w1_list, w2_list, w1_sc_list, w2_sc_list

                        # 校验 rank 0 重建分片与本地真实权重逐比特一致
                        assert torch.equal(w1_all_cpu[:e_local], w1_local), "Rank 0 w1 reconstruction mismatch"
                        assert torch.equal(w2_all_cpu[:e_local], w2_local), "Rank 0 w2 reconstruction mismatch"
                        assert torch.equal(w1_sc_all_cpu[:e_local], w1_sc), "Rank 0 w1_sc reconstruction mismatch"
                        assert torch.equal(w2_sc_all_cpu[:e_local], w2_sc), "Rank 0 w2_sc reconstruction mismatch"

                        y_ref = ascend_gc_moe.reference_w8a8_moe_forward(
                            x_all_cpu, x_sc_all_cpu, idx_all_cpu, tw_all_cpu,
                            w1_all_cpu, w2_all_cpu, w1_sc_all_cpu, w2_sc_all_cpu,
                            shared_w1_int8=sw1, shared_w2_int8=sw2,
                            shared_w1_scale=sw1_sc, shared_w2_scale=sw2_sc,
                        ).float()

                        flat_npu = y_all_cpu.reshape(-1)
                        flat_ref = y_ref.reshape(-1)
                        cos_sim = torch.nn.functional.cosine_similarity(
                            flat_npu.unsqueeze(0), flat_ref.unsqueeze(0), dim=-1
                        ).item()
                        rel_l2 = (
                            torch.linalg.norm(flat_npu - flat_ref)
                            / (torch.linalg.norm(flat_ref) + 1e-12)
                        ).item()
                        max_abs = (flat_npu - flat_ref).abs().max().item()
                        print(
                            f"[Check] EP{world_size} T={T} vs FP32 ref: "
                            f"cos_sim={cos_sim:.6f}, rel_l2={rel_l2:.6f}, max_abs={max_abs:.6f}",
                            flush=True,
                        )
                        if not (cos_sim > 0.98 and rel_l2 < 0.08):
                            print(
                                f"[DIAG rank=0 accuracy_fail T={T}]\n{ascend_gc_moe.inspect_workspace_state(symm_buf, T)}",
                                flush=True,
                            )
                            ok_flag.fill_(0)
                        del (
                            x_all_cpu, x_sc_all_cpu, idx_all_cpu, tw_all_cpu, y_all_cpu,
                            w1_all_cpu, w2_all_cpu, w1_sc_all_cpu, w2_sc_all_cpu, y_ref,
                        )

                    del gathered_x, gathered_x_sc, gathered_idx, gathered_tw, gathered_y
                    dist.broadcast(ok_flag, src=0)
                    assert int(ok_flag.item()) == 1, f"EP{world_size} T={T} accuracy check failed against FP32 ref"

                del x_int8, x_scale, topk_idx, topk_w, y, y_first, y_eager, y_mode_b

            del w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, sw1_nz, sw2_nz, sw1_sc_inter, sw2_sc_dev
        task_ok = True
    finally:
        ascend_gc_moe.release_resources(
            symm_buf,
            collective=task_ok,
            empty_cache=True,
            destroy_process_group=task_ok,
        )
        if rank == 0 and task_ok:
            print("[Cleanup] Released NPU streams, aclgraph, cann-shmem heap, HBM cache, and HCCL group.", flush=True)


if __name__ == "__main__":
    main()
