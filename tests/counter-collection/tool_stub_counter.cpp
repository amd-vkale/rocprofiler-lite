// Step 7a verification tool: drives the engine's counter-catalog + config-object
// surface exactly the way the real Part-1 tool's setup_counter_collection does
// (source/lib/counter_collection.cpp), but with no GPU and no kernels. It proves
// the new engine symbols link and the whole setup sequence returns SUCCESS:
//   query_available_agents -> iterate_agent_supported_counters ->
//   query_counter_info -> create_counter_config ->
//   configure_buffer_dispatch_counting_service -> start_context.
//
// Step 7b adds the actual PMC injection + record delivery; here nothing fires at
// run time (there is no dispatch), so the CTest asserts on the single setup line
// "[tool-stub-cc] setup ok agents_configured=1".
//
// Built as a shared library and handed to the engine via ROCP_TOOL_LIBRARIES.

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
int tool_data_value = 7701;

// The one counter we ask for; the engine's catalog offers SQ_WAVES + GRBM_COUNT.
constexpr const char* k_wanted = "SQ_WAVES";

// Collect GPU agent ids (mirrors counter_collection.cpp:query_agents_callback).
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

// For one agent, keep the counter whose name matches k_wanted.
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

// Per-dispatch config selection (unused in 7a: no dispatch occurs).
void
dispatch_config_cb(rocprofiler_dispatch_counting_service_data_t /*dispatch_data*/,
                   rocprofiler_counter_config_id_t* /*config*/,
                   rocprofiler_user_data_t* /*user_data*/,
                   void* /*callback_data_args*/)
{}

// Async counter buffer sink (unused in 7a: nothing is collected).
void
counter_buffer_cb(rocprofiler_context_id_t /*context*/,
                  rocprofiler_buffer_id_t /*buffer_id*/,
                  rocprofiler_record_header_t** /*headers*/,
                  size_t /*num_headers*/,
                  void* /*user_data*/,
                  uint64_t /*drop_count*/)
{}

int
tool_init(rocprofiler_client_finalize_t /*fini*/, void* /*tool_data*/)
{
    auto ctx = rocprofiler_context_id_t{0};
    if(rocprofiler_create_context(&ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;

    // 1) enumerate GPU agents
    auto agents = std::vector<rocprofiler_agent_id_t>{};
    auto st     = rocprofiler_query_available_agents(
        ROCPROFILER_AGENT_INFO_VERSION_0, query_agents_cb, sizeof(rocprofiler_agent_v0_t), &agents);
    fprintf(stderr,
            "[tool-stub-cc] query_available_agents -> %s, gpu_agents=%zu\n",
            rocprofiler_get_status_string(st),
            agents.size());
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    // 2+3+4) per agent: match wanted counter names -> ids, then build a config
    auto agents_configured = size_t{0};
    for(const auto& agent : agents)
    {
        auto matched = std::vector<rocprofiler_counter_id_t>{};
        rocprofiler_iterate_agent_supported_counters(agent, supported_counters_cb, &matched);
        if(matched.empty()) continue;

        auto config = rocprofiler_counter_config_id_t{};
        st = rocprofiler_create_counter_config(agent, matched.data(), matched.size(), &config);
        fprintf(stderr,
                "[tool-stub-cc] create_counter_config(agent=%lu, n=%zu) -> %s, config=%lu\n",
                agent.handle,
                matched.size(),
                rocprofiler_get_status_string(st),
                config.handle);
        if(st != ROCPROFILER_STATUS_SUCCESS) return -1;
        ++agents_configured;
    }

    // 5) buffered dispatch counting service on its own buffer
    auto buf = rocprofiler_buffer_id_t{0};
    st       = rocprofiler_create_buffer(
        ctx, 8192, 1, ROCPROFILER_BUFFER_POLICY_LOSSLESS, counter_buffer_cb, nullptr, &buf);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_configure_buffer_dispatch_counting_service(
        ctx, buf, dispatch_config_cb, nullptr);
    fprintf(stderr,
            "[tool-stub-cc] configure_buffer_dispatch_counting_service -> %s\n",
            rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    if(rocprofiler_start_context(ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;

    // The line the CTest matches: setup completed and configured >=1 agent.
    fprintf(stderr, "[tool-stub-cc] setup ok agents_configured=%zu\n", agents_configured);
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
    client_id->name = "tool-stub-counter";
    fprintf(stderr,
            "[tool-stub-cc] configure: v%u (%s) priority=%u\n",
            version,
            runtime_version,
            priority);

    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, &tool_data_value};
    return &cfg;
}
