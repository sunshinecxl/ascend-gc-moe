"""单台昇腾 910C 16-Die（EP16）Decode 阶段多 batch 端到端时延分级 Sweep 基准脚本。"""

import os
import signal
import statistics
import sys
import torch
import torch.distributed as dist

# 必须先于 torch_npu 导入 ascend_gc_moe：在污染的 LD_LIBRARY_PATH 下优先以 RTLD_GLOBAL 预加载匹配的 CANN 动态库
import ascend_gc_moe
import torch_npu  # noqa: F401


def _handle_sigterm(signum, _frame):
    # 捕获 torchrun 发出的 SIGTERM，转为 SystemExit 以触发 finally 块释放 NPU / SHMEM 资源
    sys.exit(128 + signum)


def benchmark_gc_moe(T_list=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
    signal.signal(signal.SIGTERM, _handle_sigterm)
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    E = 256
    e_local = E // world_size
    H = 6144
    I = 2048
    k = 8
    capacity = 256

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
            w1_nz, w2_nz, w1_sc_inter, w2_sc_dev = ascend_gc_moe.transform_weights_for_gc_moe(
                torch.randint(-40, 41, (e_local, 2 * I, H), dtype=torch.int8),
                torch.randint(-40, 41, (e_local, H, I), dtype=torch.int8),
                torch.ones((e_local, 2 * I), dtype=torch.float32) * 0.01,
                torch.ones((e_local, H), dtype=torch.float32) * 0.01,
                target_device=device,
            )
            sw1_nz, sw2_nz, sw1_sc_inter, sw2_sc_dev = ascend_gc_moe.transform_weights_for_gc_moe(
                torch.randint(-40, 41, (1, 2 * I, H), dtype=torch.int8),
                torch.randint(-40, 41, (1, H, I), dtype=torch.int8),
                torch.ones((1, 2 * I), dtype=torch.float32) * 0.01,
                torch.ones((1, H), dtype=torch.float32) * 0.01,
                target_device=device,
            )

            if rank == 0:
                print(f"=== Ascend-GC-MoE EP{world_size} Decode Latency Sweep (H={H}, I={I}, E={E}, k={k}) ===")

            for T in T_list:
                x_int8 = torch.randint(-60, 61, (T, H), dtype=torch.int8, device=device)
                x_scale = torch.ones((T,), dtype=torch.float32, device=device) * 0.02
                topk_idx = torch.randint(0, E, (T, k), dtype=torch.int32, device=device)
                topk_w = torch.full((T, k), 1.0 / k, dtype=torch.float32, device=device)
                y = torch.empty((T, H), dtype=torch.bfloat16, device=device)

                # Warmup (triggers aclgraph capture on first invocation)
                for _ in range(10):
                    ascend_gc_moe.w8a8_gc_moe(
                        y, x_int8, x_scale, topk_idx, topk_w,
                        w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, symm_buf,
                        shared_w1_nz=sw1_nz, shared_w2_nz=sw2_nz,
                        shared_w1_scale=sw1_sc_inter, shared_w2_scale=sw2_sc_dev,
                        use_aclgraph=True,
                    )
                torch.npu.synchronize()

                window_us = []
                start_ev = torch.npu.Event(enable_timing=True)
                end_ev = torch.npu.Event(enable_timing=True)
                for _ in range(30):
                    dist.barrier()
                    start_ev.record()
                    for _ in range(100):
                        ascend_gc_moe.w8a8_gc_moe(
                            y, x_int8, x_scale, topk_idx, topk_w,
                            w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, symm_buf,
                            shared_w1_nz=sw1_nz, shared_w2_nz=sw2_nz,
                            shared_w1_scale=sw1_sc_inter, shared_w2_scale=sw2_sc_dev,
                            use_aclgraph=True,
                        )
                    end_ev.record()
                    torch.npu.synchronize()
                    window_us.append((start_ev.elapsed_time(end_ev) * 1000.0) / 100.0)

                med_us = torch.tensor([statistics.median(window_us)], dtype=torch.float32, device=device)
                dist.all_reduce(med_us, op=dist.ReduceOp.MAX)
                if rank == 0:
                    print(f"T={T:3d} tokens/rank (total={T*world_size:4d}): slowest-rank median = {med_us.item():.3f} us")
                del x_int8, x_scale, topk_idx, topk_w, y, start_ev, end_ev, med_us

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
            print("[Cleanup] Released NPU streams, aclgraph, cann-shmem heap, HBM cache, and HCCL group.")


if __name__ == "__main__":
    benchmark_gc_moe()
