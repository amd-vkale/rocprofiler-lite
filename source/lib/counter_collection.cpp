#include "csv_writer.hpp"
#include "tool.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/counter_config.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>

#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

// One status helper; forward-declared to avoid the heavy rocprofiler.h (mirrors
// hip_trace.cpp / kernel_trace.cpp). Resolved from the SDK .so at link time.
extern "C" const char*
rocprofiler_get_status_string(rocprofiler_status_t status);

namespace rocprofiler_lite
{
namespace
{
// CSV column order for counter_collection.csv (long format: one row per counter
// value per dispatch)
constexpr const char* k_counter_header[] = {"Agent_Id",
                                            "Queue_Id",
                                            "Kernel_Id",
                                            "Kernel_Name",
                                            "Correlation_Id",
                                            "Dispatch_Id",
                                            "Counter_Name",
                                            "Counter_Value"};

// ------------------------------------------------------------------ setup-time

// SYNCHRONOUS code-object callback: build kernel_id -> name (same pattern as
// kernel-trace; small duplication is acceptable for a standalone mode).
void
code_object_callback(rocprofiler_callback_tracing_record_t record,
                     rocprofiler_user_data_t* /*user_data*/,
                     void* callback_data)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT) return;
    if(record.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER) return;
    if(record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD) return;

    auto* sym = static_cast<
        rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(record.payload);
    if(sym == nullptr || sym->kernel_name == nullptr) return;

    auto* data = static_cast<tool_data_t*>(callback_data);
    auto  lk   = std::lock_guard<std::mutex>{data->mutex};
    data->kernel_names[sym->kernel_id] = sym->kernel_name;
}

// Collect the GPU agent ids at setup time. user_data is a std::vector<agent_id>.
rocprofiler_status_t
query_agents_callback(rocprofiler_agent_version_t /*version*/,
                      const void** agents,
                      size_t       num_agents,
                      void*        user_data)
{
    auto* out = static_cast<std::vector<rocprofiler_agent_id_t>*>(user_data);
    for(auto i = size_t{0}; i < num_agents; ++i)
    {
        const auto* agent = static_cast<const rocprofiler_agent_v0_t*>(agents[i]);
        if(agent->type == ROCPROFILER_AGENT_TYPE_GPU) out->emplace_back(agent->id);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

// Context threaded through the supported-counter iteration for one agent.
struct counter_match_t
{
    tool_data_t*                          data;     // for requested names + counter_names map
    std::vector<rocprofiler_counter_id_t> matched;  // ids selected for this agent
};

// For one agent: keep counters whose name is in data->counters, and record the
// id -> name mapping (used later to label value records).
rocprofiler_status_t
available_counters_callback(rocprofiler_agent_id_t /*agent_id*/,
                            rocprofiler_counter_id_t* counters,
                            size_t                    num_counters,
                            void*                     user_data)
{
    auto* ctx = static_cast<counter_match_t*>(user_data);
    for(auto i = size_t{0}; i < num_counters; ++i)
    {
        auto info = rocprofiler_counter_info_v0_t{};
        auto status =
            rocprofiler_query_counter_info(counters[i], ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        if(status != ROCPROFILER_STATUS_SUCCESS || info.name == nullptr) continue;

        for(const auto& want : ctx->data->counters)
        {
            if(want == info.name)
            {
                ctx->matched.emplace_back(counters[i]);
                ctx->data->counter_names[counters[i].handle] = info.name;
                break;
            }
        }
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

// ------------------------------------------------------------------- run-time

// SYNCHRONOUS per-dispatch config selection: pick the pre-built config for the
// dispatch's agent, or leave handle==0 to collect nothing for this dispatch.
void
dispatch_config_callback(rocprofiler_dispatch_counting_service_data_t dispatch_data,
                         rocprofiler_counter_config_id_t*             config,
                         rocprofiler_user_data_t* /*user_data*/,
                         void* callback_data_args)
{
    auto* data = static_cast<tool_data_t*>(callback_data_args);
    auto  lk   = std::lock_guard<std::mutex>{data->mutex};

    auto it = data->agent_configs.find(dispatch_data.dispatch_info.agent_id.handle);
    if(it != data->agent_configs.end()) *config = it->second;
    // else: no config for this agent -> *config keeps handle 0 (skip)
}

// Per-dispatch metadata carried from a DISPATCH_HEADER record to the VALUE
// records that follow it in the same buffer flush (header precedes its values).
struct dispatch_meta_t
{
    uint64_t    agent_handle    = 0;
    uint64_t    queue_handle    = 0;
    uint64_t    kernel_id       = 0;
    uint64_t    correlation_id  = 0;
    std::string kernel_name     = {};
};

// ASYNC buffered counter records: DISPATCH_HEADER establishes dispatch context,
// each following VALUE record is one counter value for that dispatch.
void
counter_buffer_callback(rocprofiler_context_id_t /*context*/,
                        rocprofiler_buffer_id_t /*buffer_id*/,
                        rocprofiler_record_header_t** headers,
                        size_t                        num_headers,
                        void*                         user_data,
                        uint64_t                      drop_count)
{
    auto* data = static_cast<tool_data_t*>(user_data);
    if(drop_count != 0)
        fprintf(stderr, "[rocprofiler-lite] counter: dropped %lu records\n", drop_count);

    auto lk = std::lock_guard<std::mutex>{data->mutex};
    if(!data->output_file.is_open()) return;

    // dispatch_id -> dispatch metadata, valid within this flush
    auto meta = std::unordered_map<uint64_t, dispatch_meta_t>{};

    for(auto i = size_t{0}; i < num_headers; ++i)
    {
        auto* hdr = headers[i];
        if(hdr == nullptr) continue;
        if(hdr->category != ROCPROFILER_BUFFER_CATEGORY_COUNTERS) continue;

        if(hdr->kind == ROCPROFILER_COUNTER_RECORD_PROFILE_COUNTING_DISPATCH_HEADER)
        {
            auto* rec =
                static_cast<rocprofiler_dispatch_counting_service_record_t*>(hdr->payload);
            const auto& info = rec->dispatch_info;

            auto        name_it = data->kernel_names.find(info.kernel_id);
            std::string name    = (name_it != data->kernel_names.end()) ? name_it->second : "";

            meta[info.dispatch_id] = dispatch_meta_t{info.agent_id.handle,
                                                     info.queue_id.handle,
                                                     info.kernel_id,
                                                     rec->correlation_id.internal,
                                                     name};
        }
        else if(hdr->kind == ROCPROFILER_COUNTER_RECORD_VALUE)
        {
            auto* rec = static_cast<rocprofiler_counter_record_t*>(hdr->payload);

            // decode counter name from the instance id
            auto counter_id = rocprofiler_counter_id_t{};
            rocprofiler_query_record_counter_id(rec->id, &counter_id);
            auto        cn_it = data->counter_names.find(counter_id.handle);
            std::string cname = (cn_it != data->counter_names.end()) ? cn_it->second : "";

            const auto& m = meta[rec->dispatch_id];  // default if header missing

            auto row = std::vector<std::string>{std::to_string(m.agent_handle),
                                                std::to_string(m.queue_handle),
                                                std::to_string(m.kernel_id),
                                                m.kernel_name,
                                                std::to_string(m.correlation_id),
                                                std::to_string(rec->dispatch_id),
                                                cname,
                                                std::to_string(rec->counter_value)};
            write_csv_row(data->output_file, row);
        }
    }
}
}  // namespace

void
setup_counter_collection(tool_data_t& data)
{
    // ensure the output directory exists (ofstream won't create it)
    auto ec = std::error_code{};
    std::filesystem::create_directories(data.output_path, ec);

    // open the CSV sink + write the header row up front
    auto path = data.output_path + "/counter_collection.csv";
    data.output_file.open(path, std::ios::out | std::ios::trunc);
    if(!data.output_file.is_open())
    {
        fprintf(stderr, "[rocprofiler-lite] counter: cannot open %s\n", path.c_str());
        return;
    }
    write_csv_row(data.output_file,
                  std::vector<std::string>{std::begin(k_counter_header),
                                           std::end(k_counter_header)});

    // enumerate GPU agents
    auto agents = std::vector<rocprofiler_agent_id_t>{};
    auto status = rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
                                                     query_agents_callback,
                                                     sizeof(rocprofiler_agent_v0_t),
                                                     &agents);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] counter: query_available_agents failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    // per agent: resolve requested counter names -> ids, then build a config
    for(const auto& agent : agents)
    {
        auto match = counter_match_t{&data, {}};
        rocprofiler_iterate_agent_supported_counters(agent, available_counters_callback, &match);
        if(match.matched.empty()) continue;  // none of the requested counters on this agent

        auto config = rocprofiler_counter_config_id_t{};
        status      = rocprofiler_create_counter_config(
            agent, match.matched.data(), match.matched.size(), &config);
        if(status != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr,
                    "[rocprofiler-lite] counter: create_counter_config failed on agent %lu: %s\n",
                    agent.handle,
                    rocprofiler_get_status_string(status));
            continue;
        }
        data.agent_configs[agent.handle] = config;
    }

    if(data.agent_configs.empty())
        fprintf(stderr,
                "[rocprofiler-lite] counter: no requested counters matched any GPU agent\n");

    // buffered dispatch counting service: async counter records -> its own buffer
    constexpr auto k_buffer_size = size_t{64 * 1024};
    constexpr auto k_watermark   = size_t{32 * 1024};
    status                       = rocprofiler_create_buffer(data.context,
                                       k_buffer_size,
                                       k_watermark,
                                       ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                       counter_buffer_callback,
                                       &data,
                                       &data.counter_buffer);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] counter: create_buffer failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    status = rocprofiler_configure_buffer_dispatch_counting_service(
        data.context, data.counter_buffer, dispatch_config_callback, &data);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] counter: configure dispatch counting failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    // callback service (synchronous): code-object symbol registration for names.
    // Must be on the SAME context, configured before start_context.
    status = rocprofiler_configure_callback_tracing_service(
        data.context, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, nullptr, 0, code_object_callback, &data);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] counter: configure code-object service failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    printf("[rocprofiler-lite] mode=counter-collection: counter_buffer=%lu agents_configured=%zu -> %s\n",
           data.counter_buffer.handle,
           data.agent_configs.size(),
           path.c_str());
}

void
finalize_counter_collection(tool_data_t& data)
{
    // drain any records still in the counter buffer. Engine may already have
    // flushed/destroyed it during atexit finalization, so these are benign.
    if(data.counter_buffer.handle != 0)
    {
        auto status = rocprofiler_flush_buffer(data.counter_buffer);
        if(status != ROCPROFILER_STATUS_SUCCESS &&
           status != ROCPROFILER_STATUS_ERROR_BUFFER_BUSY &&
           status != ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND)
            fprintf(stderr,
                    "[rocprofiler-lite] counter: flush_buffer: %s\n",
                    rocprofiler_get_status_string(status));
    }

    auto lk = std::lock_guard<std::mutex>{data.mutex};

    // release the per-agent counter configs we created at setup
    for(const auto& kv : data.agent_configs)
        rocprofiler_destroy_counter_config(kv.second);
    data.agent_configs.clear();

    if(data.output_file.is_open())
    {
        data.output_file.flush();
        data.output_file.close();
        printf("[rocprofiler-lite] counter: wrote %s/counter_collection.csv\n",
               data.output_path.c_str());
    }
}
}  // namespace rocprofiler_lite
