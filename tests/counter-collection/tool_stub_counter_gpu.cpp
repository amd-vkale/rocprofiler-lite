// Step 7b-1 verification tool: same counter-collection SETUP as the 7a stub
// (tool_stub_counter.cpp), but this one runs against a REAL GPU dispatch and, in
// its per-dispatch config-selection callback, actually HANDS BACK the config it
// created. That makes the engine's kernel-dispatch intercept resolve the config
// to its counters and log the "counter-collection: dispatch ... ok=1" line the
// CTest matches. No records are consumed yet — record delivery is Step 7b-2.
//
// Built as a shared library and handed to the engine via ROCP_TOOL_LIBRARIES; the
// real HIP app (kernel-dispatch-vectoradd) supplies the actual kernel dispatch.

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/counter_config.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
int tool_data_value = 7702;

constexpr const char* k_wanted = "SQ_WAVES";

// The config created in tool_init; returned to the engine for every dispatch.
rocprofiler_counter_config_id_t g_config = {};

rocprofiler_status_t
query_agents_cb(rocprofiler_agent_version_t /*version*/,
                const void** agents,
                size_t       num_agents,
                void*        user_data)
{
    auto* out = static_cast<std::vector<rocprofiler_agent_id_t>*>(user_data);
    for(auto i = size_t{0}; i < num_agents; ++i)
    {
        const auto* agent = static_cast<const rocprofiler_agent_v0_t*>(agents[i]);
        if(agent->type == ROCPROFILER_AGENT_TYPE_GPU) out->push_back(agent->id);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
supported_counters_cb(rocprofiler_agent_id_t /*agent_id*/,
                      rocprofiler_counter_id_t* counters,
                      size_t                    num_counters,
                      void*                     user_data)
{
    auto* matched = static_cast<std::vector<rocprofiler_counter_id_t>*>(user_data);
    for(auto i = size_t{0}; i < num_counters; ++i)
    {
        auto info = rocprofiler_counter_info_v0_t{};
        auto st =
            rocprofiler_query_counter_info(counters[i], ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        if(st != ROCPROFILER_STATUS_SUCCESS || info.name == nullptr) continue;
        if(std::strcmp(info.name, k_wanted) == 0) matched->push_back(counters[i]);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

// Per-dispatch config selection: hand the engine the config we built. This is the
// one behavioral difference from the 7a setup-only stub.
void
dispatch_config_cb(rocprofiler_dispatch_counting_service_data_t /*dispatch_data*/,
                   rocprofiler_counter_config_id_t* config,
                   rocprofiler_user_data_t* /*user_data*/,
                   void* callback_data_args)
{
    if(config != nullptr && callback_data_args != nullptr)
        *config = *static_cast<rocprofiler_counter_config_id_t*>(callback_data_args);
}

// 7b-2b-2: consume the buffered counter records the engine now emits. For each
// VALUE record, decode its instance id back to a counter id, resolve the name, and
// print a tool-side line. This proves the full path (engine readback -> buffer ->
// tool delivery), independent of the engine's own stderr log.
void
counter_buffer_cb(rocprofiler_context_id_t /*context*/,
                  rocprofiler_buffer_id_t /*buffer_id*/,
                  rocprofiler_record_header_t** headers,
                  size_t                        num_headers,
                  void* /*user_data*/,
                  uint64_t /*drop_count*/)
{
    for(auto i = size_t{0}; i < num_headers; ++i)
    {
        auto* hdr = headers[i];
        if(hdr == nullptr) continue;
        if(hdr->category != ROCPROFILER_BUFFER_CATEGORY_COUNTERS) continue;
        if(hdr->kind != ROCPROFILER_COUNTER_RECORD_VALUE) continue;

        auto* rec        = static_cast<rocprofiler_counter_record_t*>(hdr->payload);
        auto  counter_id = rocprofiler_counter_id_t{};
        rocprofiler_query_record_counter_id(rec->id, &counter_id);

        auto info = rocprofiler_counter_info_v0_t{};
        auto st = rocprofiler_query_counter_info(counter_id, ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        const char* name = (st == ROCPROFILER_STATUS_SUCCESS && info.name != nullptr) ? info.name : "?";

        fprintf(stderr, "[tool-stub-cc-gpu] record %s = %.0f\n", name, rec->counter_value);
    }
}

int
tool_init(rocprofiler_client_finalize_t /*fini*/, void* /*tool_data*/)
{
    auto ctx = rocprofiler_context_id_t{0};
    if(rocprofiler_create_context(&ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;

    auto agents = std::vector<rocprofiler_agent_id_t>{};
    auto st     = rocprofiler_query_available_agents(
        ROCPROFILER_AGENT_INFO_VERSION_0, query_agents_cb, sizeof(rocprofiler_agent_v0_t), &agents);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    for(const auto& agent : agents)
    {
        auto matched = std::vector<rocprofiler_counter_id_t>{};
        rocprofiler_iterate_agent_supported_counters(agent, supported_counters_cb, &matched);
        if(matched.empty()) continue;

        st = rocprofiler_create_counter_config(agent, matched.data(), matched.size(), &g_config);
        if(st != ROCPROFILER_STATUS_SUCCESS) return -1;
    }
    if(g_config.handle == 0) return -1;  // no GPU agent offered the wanted counter

    auto buf = rocprofiler_buffer_id_t{0};
    st       = rocprofiler_create_buffer(
        ctx, 8192, 1, ROCPROFILER_BUFFER_POLICY_LOSSLESS, counter_buffer_cb, nullptr, &buf);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_configure_buffer_dispatch_counting_service(
        ctx, buf, dispatch_config_cb, &g_config);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    if(rocprofiler_start_context(ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;

    fprintf(stderr, "[tool-stub-cc-gpu] setup ok config=%lu\n", g_config.handle);
    return 0;
}

void
tool_fini(void* /*tool_data*/)
{}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t                 version,
                      const char*              runtime_version,
                      uint32_t                 priority,
                      rocprofiler_client_id_t* client_id)
{
    client_id->name = "tool-stub-counter-gpu";
    fprintf(stderr,
            "[tool-stub-cc-gpu] configure: v%u (%s) priority=%u\n",
            version,
            runtime_version,
            priority);

    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, &tool_data_value};
    return &cfg;
}
