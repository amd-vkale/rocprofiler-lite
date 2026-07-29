// light rocprofiler-sdk ENGINE — Step 7b-2a: the aqlprofile PMC setup surface.
//
// This is the light analog of the real SDK's CounterAQLPacket construction
// (source/lib/rocprofiler-sdk/hsa/aql_packet.cpp) plus its agent/pool cache
// (counters/../hsa/agent_cache.cpp). Given a GPU agent and a set of catalog
// counter handles it:
//   1. maps each handle to a concrete aqlprofile hardware event (block + select);
//   2. validates the event on the live GPU (hsa_ven_amd_aqlprofile_validate_event);
//   3. sizes the two buffers aqlprofile requires — a PM4 command buffer and a PMC
//      output buffer — via hsa_ven_amd_aqlprofile_get_info;
//   4. allocates both from a GPU-accessible fine-grained HOST memory pool (the
//      SDK's cpu_pool path: hsa_amd_memory_pool_allocate + agents_allow_access);
//   5. populates the START / READ / STOP AQL packets that bracket a dispatch
//      (hsa_ven_amd_aqlprofile_start/read/stop).
//
// Step 7b-2a stops here (build + log + tear down): it proves the whole aqlprofile
// path works on the real GPU without touching the application's queue. Step 7b-2b
// keeps the session alive to inject the packets around the kernel and read the
// counters back via hsa_ven_amd_aqlprofile_iterate_data.
//
// Unlike the rest of the engine (which only swaps HSA table slots and never calls
// HSA itself), this TU calls HSA + aqlprofile entrypoints DIRECTLY, so the engine
// links libhsa-runtime64.so and libhsa-amd-aqlprofile64.so. Those are already
// resident in the traced process (HIP -> HSA), so this adds no new runtime deps of
// substance.

#include "counter_pmc.hpp"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_aqlprofile.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

namespace light_engine
{
namespace
{
// This ROCm's hsa_ext_amd.h predates HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG; the SDK
// (aql_packet.hpp) falls back to its bit value (1<<2). Command buffers hold PM4 the
// command processor executes, so the allocation is tagged executable.
constexpr uint32_t k_pool_exec_flag = (1u << 2);

// counters.cpp catalog handle -> gfx9 aqlprofile (block, counter select). Values
// come from the SDK's basic_counters.xml <gfx9> block: SQ_WAVES = SQ / event 4,
// GRBM_COUNT = GRBM / event 0. block_index 0 targets the block's first hardware
// instance, which is enough for a single-GPU demo.
struct event_map_t
{
    uint64_t                            handle;
    hsa_ven_amd_aqlprofile_block_name_t block;
    uint32_t                            counter_id;
};

constexpr event_map_t k_event_map[] = {
    {1, HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_SQ, 4},
    {2, HSA_VEN_AMD_AQLPROFILE_BLOCK_NAME_GRBM, 0},
};

const event_map_t*
map_counter(uint64_t handle)
{
    for(const auto& e : k_event_map)
        if(e.handle == handle) return &e;
    return nullptr;
}

// Reverse of map_counter: iterate_data hands back a hardware event, so turn it
// back into the catalog counter handle the tool asked for. 0 = not ours.
uint64_t
handle_for_event(const hsa_ven_amd_aqlprofile_event_t& ev)
{
    for(const auto& e : k_event_map)
        if(e.block == ev.block_name && e.counter_id == ev.counter_id) return e.handle;
    return 0;
}

// ---- one-time discovery of a GPU-accessible fine-grained host pool -----------

std::once_flag        g_pool_once   = {};
bool                  g_pool_ok     = false;
hsa_amd_memory_pool_t g_host_pool   = {};

hsa_status_t
find_cpu_agent_cb(hsa_agent_t agent, void* data)
{
    auto type = hsa_device_type_t{};
    if(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if(type == HSA_DEVICE_TYPE_CPU)
    {
        *static_cast<hsa_agent_t*>(data) = agent;
        return HSA_STATUS_INFO_BREAK;  // stop iterating: first CPU agent is enough
    }
    return HSA_STATUS_SUCCESS;
}

hsa_status_t
find_fine_grained_pool_cb(hsa_amd_memory_pool_t pool, void* data)
{
    auto seg = hsa_amd_segment_t{};
    if(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) !=
       HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if(seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

    auto flags = uint32_t{0};
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) != 0)
    {
        *static_cast<hsa_amd_memory_pool_t*>(data) = pool;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

void
discover_pool()
{
    auto cpu = hsa_agent_t{};
    hsa_iterate_agents(find_cpu_agent_cb, &cpu);
    if(cpu.handle == 0) return;
    hsa_amd_agent_iterate_memory_pools(cpu, find_fine_grained_pool_cb, &g_host_pool);
    g_pool_ok = (g_host_pool.handle != 0);
}

// Allocate `size` bytes of fine-grained host memory the GPU may also read/write.
void*
alloc_gpu_accessible(size_t size, hsa_agent_t gpu)
{
    if(size == 0) return nullptr;
    void* ptr = nullptr;
    if(hsa_amd_memory_pool_allocate(g_host_pool, size, k_pool_exec_flag, &ptr) != HSA_STATUS_SUCCESS)
        return nullptr;
    hsa_amd_memory_fill(ptr, 0u, size / sizeof(uint32_t));
    hsa_amd_agents_allow_access(1, &gpu, nullptr, ptr);
    return ptr;
}
}  // namespace

// The full session definition kept out of the header (see counter_pmc.hpp).
struct pmc_session_t
{
    hsa_agent_t                                 agent   = {};
    std::vector<hsa_ven_amd_aqlprofile_event_t> events  = {};
    hsa_ven_amd_aqlprofile_profile_t            profile = {};
    hsa_ext_amd_aql_pm4_packet_t                start   = {};
    hsa_ext_amd_aql_pm4_packet_t                read    = {};
    hsa_ext_amd_aql_pm4_packet_t                stop    = {};
};

pmc_session_t*
pmc_session_create(uint64_t gpu_agent_handle, const std::vector<uint64_t>& counter_handles)
{
    std::call_once(g_pool_once, discover_pool);
    if(!g_pool_ok)
    {
        fprintf(stderr, "[engine] pmc: no fine-grained host pool; counter collection off\n");
        return nullptr;
    }

    const auto gpu = hsa_agent_t{gpu_agent_handle};

    // 1+2) map catalog handles -> hardware events, keeping only GPU-valid ones.
    auto events = std::vector<hsa_ven_amd_aqlprofile_event_t>{};
    for(const auto h : counter_handles)
    {
        const auto* m = map_counter(h);
        if(m == nullptr) continue;

        auto ev        = hsa_ven_amd_aqlprofile_event_t{};
        ev.block_name  = m->block;
        ev.block_index = 0;
        ev.counter_id  = m->counter_id;

        auto valid = false;
        auto vst   = hsa_ven_amd_aqlprofile_validate_event(gpu, &ev, &valid);
        if(vst != HSA_STATUS_SUCCESS || !valid)
        {
            fprintf(stderr,
                    "[engine] pmc: event (block=%d id=%u) invalid on this gpu\n",
                    static_cast<int>(m->block),
                    m->counter_id);
            continue;
        }
        events.push_back(ev);
    }
    if(events.empty()) return nullptr;

    auto* s   = new pmc_session_t{};
    s->agent  = gpu;
    s->events = std::move(events);

    s->profile.agent       = gpu;
    s->profile.type        = HSA_VEN_AMD_AQLPROFILE_EVENT_TYPE_PMC;
    s->profile.events      = s->events.data();
    s->profile.event_count = static_cast<uint32_t>(s->events.size());

    // 3) size the two buffers from the event set.
    auto cmd_size = uint32_t{0};
    auto out_size = uint32_t{0};
    hsa_ven_amd_aqlprofile_get_info(
        &s->profile, HSA_VEN_AMD_AQLPROFILE_INFO_COMMAND_BUFFER_SIZE, &cmd_size);
    hsa_ven_amd_aqlprofile_get_info(
        &s->profile, HSA_VEN_AMD_AQLPROFILE_INFO_PMC_DATA_SIZE, &out_size);
    if(cmd_size == 0 || out_size == 0)
    {
        pmc_session_destroy(s);
        return nullptr;
    }

    // 4) allocate + wire the buffers into the profile.
    s->profile.command_buffer.ptr  = alloc_gpu_accessible(cmd_size, gpu);
    s->profile.command_buffer.size = cmd_size;
    s->profile.output_buffer.ptr   = alloc_gpu_accessible(out_size, gpu);
    s->profile.output_buffer.size  = out_size;
    if(s->profile.command_buffer.ptr == nullptr || s->profile.output_buffer.ptr == nullptr)
    {
        pmc_session_destroy(s);
        return nullptr;
    }

    // 5) populate the bracketing packets (aqlprofile fills only pm4_command[]).
    if(hsa_ven_amd_aqlprofile_start(&s->profile, &s->start) != HSA_STATUS_SUCCESS ||
       hsa_ven_amd_aqlprofile_read(&s->profile, &s->read) != HSA_STATUS_SUCCESS ||
       hsa_ven_amd_aqlprofile_stop(&s->profile, &s->stop) != HSA_STATUS_SUCCESS)
    {
        pmc_session_destroy(s);
        return nullptr;
    }

    // 6) stamp the packet headers aqlprofile leaves at 0 (it fills only
    // pm4_command[]). START is a plain vendor-specific packet; READ and STOP set
    // the barrier bit so the command processor waits for the kernel (and each
    // other) to retire before sampling (SDK aql_packet.cpp:144-146).
    constexpr auto vendor =
        static_cast<uint16_t>(HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE);
    constexpr auto barrier = static_cast<uint16_t>(1u << HSA_PACKET_HEADER_BARRIER);
    s->start.header        = vendor;
    s->read.header         = static_cast<uint16_t>(vendor | barrier);
    s->stop.header         = static_cast<uint16_t>(vendor | barrier);

    // The line the 7b-2a CTest matches: full aqlprofile setup succeeded on a real
    // GPU (events validated, buffers sized+allocated, packets populated).
    fprintf(stderr,
            "[engine] pmc ready: events=%u cmd=%u out=%u valid=1\n",
            s->profile.event_count,
            cmd_size,
            out_size);
    return s;
}

void
pmc_session_destroy(pmc_session_t* s)
{
    if(s == nullptr) return;
    if(s->profile.command_buffer.ptr != nullptr)
        hsa_amd_memory_pool_free(s->profile.command_buffer.ptr);
    if(s->profile.output_buffer.ptr != nullptr)
        hsa_amd_memory_pool_free(s->profile.output_buffer.ptr);
    delete s;
}

void
pmc_session_packets(const pmc_session_t* s,
                    const void**         start,
                    const void**         read,
                    const void**         stop)
{
    if(s == nullptr) return;
    if(start != nullptr) *start = &s->start;
    if(read != nullptr) *read = &s->read;
    if(stop != nullptr) *stop = &s->stop;
}

std::vector<pmc_value_t>
pmc_session_read(const pmc_session_t* s)
{
    auto out = std::vector<pmc_value_t>{};
    if(s == nullptr) return out;

    // aqlprofile walks its output buffer and calls us once per PMC sample. A
    // captureless lambda decays to the plain C callback the API expects; the
    // out-vector rides through the void* user-data slot.
    auto cb = [](hsa_ven_amd_aqlprofile_info_type_t  info_type,
                 hsa_ven_amd_aqlprofile_info_data_t* info,
                 void*                               data) -> hsa_status_t {
        if(info_type == HSA_VEN_AMD_AQLPROFILE_INFO_PMC_DATA && info != nullptr)
        {
            auto* vec = static_cast<std::vector<pmc_value_t>*>(data);
            vec->push_back(
                pmc_value_t{handle_for_event(info->pmc_data.event), info->pmc_data.result});
        }
        return HSA_STATUS_SUCCESS;
    };

    hsa_ven_amd_aqlprofile_iterate_data(&s->profile, cb, &out);
    return out;
}
}  // namespace light_engine
