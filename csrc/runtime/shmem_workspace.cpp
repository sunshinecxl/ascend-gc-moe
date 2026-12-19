// cann-shmem 对称内存初始化、全对等直接映射表构建与跨运行态生命周期管理实现
#if defined(ASCEND_NPU)
#include "acl/acl.h"
#if __has_include("aclshmem.h")
#include "aclshmem.h"
#elif __has_include("aclshmem/aclshmem.h")
#include "aclshmem/aclshmem.h"
#elif __has_include("shmem.h")
#include "shmem.h"
#else
#error "Could not locate aclshmem.h or shmem.h. Please source <cann-shmem>/set_env.sh or set SHMEM_HOME."
#endif
#elif defined(ASCENDC_CPU_DEBUG)
// 优先引入 tikicpulib.h，确保 __gm__ / GM_ADDR 等设备宏先于 gc_common.h 完成定义
#include "tikicpulib.h"
#endif

#include "shmem_workspace.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ascend_gc_moe {

#if defined(ASCEND_NPU)
// SFINAE 兼容 cann-shmem 不同版本的 aclshmemx_set_attr_uniqueid_args 签名（5 参新版与 4 参旧版）
template <typename Fn>
static auto CallSetAttrUniqueIdArgs(
    Fn fn, int rank, int world_size, int64_t heap_bytes,
    aclshmemx_uniqueid_t* uid, aclshmemx_init_attr_t* attr, int)
    -> decltype(fn(rank, world_size, heap_bytes, uid, attr)) {
    return fn(rank, world_size, heap_bytes, uid, attr);
}

template <typename Fn>
static auto CallSetAttrUniqueIdArgs(
    Fn fn, int rank, int world_size, int64_t heap_bytes,
    aclshmemx_uniqueid_t* uid, aclshmemx_init_attr_t* attr, long)
    -> decltype(fn(rank, world_size, uid, attr)) {
    int r = fn(rank, world_size, uid, attr);
    attr->local_mem_size = heap_bytes;
    return r;
}
#endif

void ShmemWorkspace::InitializeHeaderZero() const {
    if (!local_base || total_bytes < sizeof(AscendSymmHeader)) {
        return;
    }
    AscendSymmHeader host_hdr{};
    std::memset(&host_hdr, 0, sizeof(AscendSymmHeader));
    for (uint32_t r = 0; r < num_ranks && r < MAX_RANKS_910C; ++r) {
        host_hdr.peer_bases[r] = peer_bases[r];
    }
#if defined(ASCEND_NPU)
    aclError err = aclrtMemcpy(local_base, sizeof(AscendSymmHeader),
                               &host_hdr, sizeof(AscendSymmHeader),
                               ACL_MEMCPY_HOST_TO_DEVICE);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("aclrtMemcpy header init failed");
    }
    aclshmem_barrier_all();
#else
    std::memcpy(local_base, &host_hdr, sizeof(AscendSymmHeader));
#endif
}

void ShmemWorkspace::Destroy(bool collective) {
    if (!local_base && !priv_base && !owns_shmem) {
        total_bytes = 0;
        peer_bases.clear();
        return;
    }
#if defined(ASCEND_NPU)
    if (device_id >= 0) {
        aclrtSetDevice(device_id);
        aclrtSynchronizeDevice();
    }
    // 仅在全体 Rank 有序退出时执行跨卡 barrier，异常或中断路径跳过集合屏障防止单卡挂死拖累其余卡释放
    if (collective && local_base != nullptr) {
        aclshmem_barrier_all();
    }
    if (priv_base != nullptr) {
        aclrtFree(priv_base);
        priv_base = nullptr;
    }
    if (local_base != nullptr) {
        aclshmem_free(local_base);
        local_base = nullptr;
    }
    if (owns_shmem) {
        aclshmem_finalize();
        owns_shmem = false;
    }
#elif defined(ASCENDC_CPU_DEBUG)
    (void)collective;
    if (priv_base != nullptr) {
        AscendC::GmFree(priv_base);
        priv_base = nullptr;
    }
    if (local_base != nullptr) {
        AscendC::GmFree(local_base);
        local_base = nullptr;
    }
    owns_shmem = false;
#else
    (void)collective;
    if (priv_base != nullptr) {
        std::free(priv_base);
        priv_base = nullptr;
    }
    if (local_base != nullptr) {
        std::free(local_base);
        local_base = nullptr;
    }
    owns_shmem = false;
#endif
    total_bytes = 0;
    peer_bases.clear();
    device_id = -1;
}

std::vector<uint8_t> ShmemGenerateUniqueId() {
#if defined(ASCEND_NPU)
    aclshmemx_uniqueid_t uid{};
    int ret = aclshmemx_get_uniqueid(&uid);
    if (ret != 0) {
        throw std::runtime_error("aclshmemx_get_uniqueid failed: " + std::to_string(ret));
    }
    std::vector<uint8_t> out(sizeof(aclshmemx_uniqueid_t));
    std::memcpy(out.data(), &uid, sizeof(aclshmemx_uniqueid_t));
    return out;
#else
    return std::vector<uint8_t>(64, 0);
#endif
}

ShmemWorkspace CreateShmemWorkspace(
    int rank,
    int world_size,
    const std::vector<uint8_t>& unique_id_bytes,
    size_t symm_bytes) {
    ShmemWorkspace ws;
    ws.my_pe = static_cast<uint32_t>(rank);
    ws.num_ranks = static_cast<uint32_t>(world_size);
    ws.total_bytes = symm_bytes;
    ws.peer_bases.resize(static_cast<size_t>(world_size), 0);

#if defined(ASCEND_NPU)
    // 获取 UniqueId 引导参数并完成对称堆分配与全对等地址解析
    if (unique_id_bytes.size() != sizeof(aclshmemx_uniqueid_t)) {
        throw std::runtime_error("Invalid aclshmemx_uniqueid_t byte length");
    }
    aclshmemx_uniqueid_t uid{};
    std::memcpy(&uid, unique_id_bytes.data(), sizeof(aclshmemx_uniqueid_t));

    // 单机可信内网默认关闭 TLS 证书校验（避免无证书配置时初始化失败），显式设 GC_MOE_SHMEM_ENABLE_TLS=1 可启用
    const char* tls_env = std::getenv("GC_MOE_SHMEM_ENABLE_TLS");
    if (tls_env == nullptr || std::strcmp(tls_env, "1") != 0) {
        aclshmemx_set_conf_store_tls(false, nullptr, 0);
    }

    // 对称堆按 2MB 对齐并预留 16MB 内部元数据余量，确保 aclshmem_malloc 分配成功
    constexpr size_t kTwoMB = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kHeapHeadroom = 16ULL * 1024ULL * 1024ULL;
    int64_t heap_bytes = static_cast<int64_t>(AlignUpSize(symm_bytes + kHeapHeadroom, kTwoMB));

    aclshmemx_init_attr_t attr{};
    CallSetAttrUniqueIdArgs(aclshmemx_set_attr_uniqueid_args, rank, world_size, heap_bytes, &uid, &attr, 0);

    aclrtGetDevice(&ws.device_id);

    int ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
    if (ret != 0) {
        throw std::runtime_error("aclshmemx_init_attr failed: " + std::to_string(ret));
    }
    ws.owns_shmem = true;

    try {
        void* ptr = aclshmem_malloc(symm_bytes);
        if (!ptr) {
            throw std::runtime_error("aclshmem_malloc failed");
        }
        ws.local_base = static_cast<uint8_t*>(ptr);
        void* priv_ptr = nullptr;
        aclError priv_err = aclrtMalloc(&priv_ptr, symm_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (priv_err != ACL_SUCCESS || !priv_ptr) {
            throw std::runtime_error("aclrtMalloc priv_base failed (aclError=" + std::to_string(priv_err) + ")");
        }
        aclError clr_err = aclrtMemset(priv_ptr, symm_bytes, 0, symm_bytes);
        if (clr_err != ACL_SUCCESS) {
            aclrtFree(priv_ptr);
            throw std::runtime_error("aclrtMemset priv_base failed (aclError=" + std::to_string(clr_err) + ")");
        }
        ws.priv_base = static_cast<uint8_t*>(priv_ptr);
        aclshmem_barrier_all();

        for (int pe = 0; pe < world_size; ++pe) {
            void* p = aclshmem_ptr(ws.local_base, pe);
            if (!p) {
                throw std::runtime_error("aclshmem_ptr returned null (check single-910C HCCS/UB direct peer mapping)");
            }
            ws.peer_bases[pe] = reinterpret_cast<uint64_t>(p);
        }
        ws.InitializeHeaderZero();
    } catch (...) {
        // 初始化后续分配或映射失败时立即非集合回收 SHMEM 与显存，防止半初始化句柄泄露
        ws.Destroy(/*collective=*/false);
        throw;
    }
#else
    (void)unique_id_bytes;
#if defined(ASCENDC_CPU_DEBUG)
    ws.local_base = static_cast<uint8_t*>(AscendC::GmAlloc(symm_bytes));
    ws.priv_base = static_cast<uint8_t*>(AscendC::GmAlloc(symm_bytes));
#else
    void* mem = nullptr;
    if (posix_memalign(&mem, 512, symm_bytes) != 0 || !mem) {
        throw std::runtime_error("posix_memalign failed for symm workspace");
    }
    ws.local_base = static_cast<uint8_t*>(mem);
    void* priv_mem = nullptr;
    if (posix_memalign(&priv_mem, 512, symm_bytes) != 0 || !priv_mem) {
        std::free(ws.local_base);
        ws.local_base = nullptr;
        throw std::runtime_error("posix_memalign failed for priv workspace");
    }
    ws.priv_base = static_cast<uint8_t*>(priv_mem);
#endif
    std::memset(ws.local_base, 0, symm_bytes);
    std::memset(ws.priv_base, 0, symm_bytes);
    ws.peer_bases[rank] = reinterpret_cast<uint64_t>(ws.local_base);
#endif
    return ws;
}

} // namespace ascend_gc_moe
