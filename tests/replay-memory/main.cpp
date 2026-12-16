#include "context.hpp"
#include "kernel_replay.hpp"

#define AMD_INTERNAL_BUILD 1
#include <hsa/hsa_api_trace.h>
#undef AMD_INTERNAL_BUILD

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
unsigned char memory[16] = {};
bool fail_copy = false;
bool fail_free = false;
size_t copies = 0;

void check(bool condition)
{
    if(!condition)
    {
        fprintf(stderr, "replay-memory assertion failed\n");
        std::exit(1);
    }
}

hsa_status_t allocate(hsa_amd_memory_pool_t, size_t, uint32_t, void** ptr)
{
    *ptr = memory;
    return HSA_STATUS_SUCCESS;
}
hsa_status_t release(void*)
{
    return fail_free ? HSA_STATUS_ERROR : HSA_STATUS_SUCCESS;
}
hsa_status_t pool_info(hsa_amd_memory_pool_t, hsa_amd_memory_pool_info_t info, void* out)
{
    if(info == HSA_AMD_MEMORY_POOL_INFO_SEGMENT)
        *static_cast<hsa_amd_segment_t*>(out) = HSA_AMD_SEGMENT_GLOBAL;
    else if(info == HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS)
        *static_cast<uint32_t*>(out) = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED;
    else
        return HSA_STATUS_ERROR;
    return HSA_STATUS_SUCCESS;
}
hsa_status_t copy(void* dst, const void* src, size_t size)
{
    ++copies;
    if(fail_copy) return HSA_STATUS_ERROR;
    std::memcpy(dst, src, size);
    return HSA_STATUS_SUCCESS;
}
}  // namespace

namespace light_engine
{
const callback_service_t* find_active_callback_service(rocprofiler_callback_tracing_kind_t)
{
    static callback_service_t service{};
    return &service;
}
}  // namespace light_engine

int main()
{
    auto core = CoreApiTable{};
    auto amd = AmdExtTable{};
    auto root = HsaApiTable{};
    core.version.minor_id = sizeof(core);
    amd.version.minor_id = sizeof(amd);
    core.hsa_memory_copy_fn = &copy;
    amd.hsa_amd_memory_pool_allocate_fn = &allocate;
    amd.hsa_amd_memory_pool_free_fn = &release;
    amd.hsa_amd_memory_pool_get_info_fn = &pool_info;
    root.core_ = &core;
    root.amd_ext_ = &amd;
    light_engine::install_kernel_replay_wrappers(&root);

    void* ptr = nullptr;
    const auto pool = hsa_amd_memory_pool_t{1};
    check(amd.hsa_amd_memory_pool_allocate_fn(pool, sizeof(memory), 0, &ptr) == HSA_STATUS_SUCCESS);
    memory[0] = 7;
    const auto snapshot = light_engine::replay_snapshot();
    check(snapshot.ok && snapshot.blocks.size() == 1);
    memory[0] = 9;
    check(light_engine::replay_restore(snapshot) && memory[0] == 7);

    fail_free = true;
    check(amd.hsa_amd_memory_pool_free_fn(ptr) != HSA_STATUS_SUCCESS);
    memory[0] = 10;
    check(light_engine::replay_restore(snapshot) && memory[0] == 7);
    fail_free = false;

    check(amd.hsa_amd_memory_pool_free_fn(ptr) == HSA_STATUS_SUCCESS);
    copies = 0;
    check(!light_engine::replay_restore(snapshot) && copies == 0);
    check(amd.hsa_amd_memory_pool_allocate_fn(pool, sizeof(memory), 0, &ptr) == HSA_STATUS_SUCCESS);
    memory[0] = 42;
    copies = 0;
    check(!light_engine::replay_restore(snapshot) && copies == 0 && memory[0] == 42);

    fail_copy = true;
    check(!light_engine::replay_snapshot().ok);
    fail_copy = false;
    const auto fresh = light_engine::replay_snapshot();
    fail_copy = true;
    check(!light_engine::replay_restore(fresh));
    puts("replay-memory: passed");
}
