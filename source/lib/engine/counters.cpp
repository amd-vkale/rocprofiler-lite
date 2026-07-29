// light rocprofiler-sdk ENGINE — Step 7a: the counter-catalog + config-object
// surface a counter-collection tool touches from its setup path, BEFORE any
// actual PMC packet injection (that is Step 7b, in kernel_dispatch.cpp).
//
// A tool building a counter-collection profile walks a fixed sequence:
//   query_available_agents           -> which GPUs exist
//   iterate_agent_supported_counters -> which counters each GPU offers
//   query_counter_info               -> name/description for a counter id
//   create_counter_config            -> bundle chosen counter ids into a handle
//   ... run kernels ...              -> (Step 7b) engine collects + emits records
//   query_record_counter_id          -> decode a value record back to a counter
//   destroy_counter_config           -> release the handle
// (see source/lib/counter_collection.cpp, the real Part-1 tool driving all this.)
//
// Here we back that sequence with a tiny, translation-unit-local catalog: ONE
// synthetic GPU agent and a hard-coded metric list. No HSA, no aqlprofile, no
// GPU required — enough for the tool to link and run setup to completion. The
// real engine enumerates agents from HSA and metrics from the counter YAML/AST.
//
// Exported because the engine is built with rocprofiler_EXPORTS, which flips the
// real headers' ROCPROFILER_API to visibility("default").

#include "counters.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/counter_config.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/fwd.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace
{
// ---------------------------------------------------------------- catalog

// One synthetic GPU agent. The tool only reads ->type and ->id; everything else
// stays zero. Static storage: agent.h promises the pointer stays valid until
// tool finalization, so a file-scope object is exactly right.
rocprofiler_agent_v0_t&
synthetic_agent()
{
    static auto _agent = [] {
        auto a = rocprofiler_agent_v0_t{};
        a.size = sizeof(rocprofiler_agent_v0_t);
        a.id   = rocprofiler_agent_id_t{light_engine::k_synthetic_agent_handle};  // 0 reserved
        a.type = ROCPROFILER_AGENT_TYPE_GPU;
        return a;
    }();
    return _agent;
}

// Hard-coded metric list for the synthetic agent. handle is the counter id the
// tool sees; the two names mirror the tool's default (SQ_WAVES) plus one more.
struct metric_t
{
    uint64_t    handle;
    const char* name;
};

constexpr metric_t k_metrics[] = {
    {1, "SQ_WAVES"},
    {2, "GRBM_COUNT"},
};

const metric_t*
find_metric(uint64_t handle)
{
    for(const auto& m : k_metrics)
        if(m.handle == handle) return &m;
    return nullptr;
}

// ---------------------------------------------------------------- config objects

// A created counter config: the agent it is bound to plus the chosen counter
// ids. Step 7b reads this list to know which PMCs to program for a dispatch.
struct config_entry_t
{
    uint64_t              agent_handle = 0;
    std::vector<uint64_t> counter_ids  = {};
};

std::mutex&
config_mutex()
{
    static auto _mutex = std::mutex{};
    return _mutex;
}

std::unordered_map<uint64_t, config_entry_t>&
config_registry()
{
    static auto _registry = std::unordered_map<uint64_t, config_entry_t>{};
    return _registry;
}
}  // namespace

extern "C" {

rocprofiler_status_t
rocprofiler_query_available_agents(rocprofiler_agent_version_t             version,
                                   rocprofiler_query_available_agents_cb_t callback,
                                   size_t /*agent_size*/,
                                   void* user_data)
{
    if(callback == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    // Hand back our single synthetic GPU agent as an array of const void*.
    const void* agents[] = {&synthetic_agent()};
    return callback(version, agents, 1, user_data);
}

rocprofiler_status_t
rocprofiler_iterate_agent_supported_counters(rocprofiler_agent_id_t              agent_id,
                                             rocprofiler_available_counters_cb_t cb,
                                             void*                               user_data)
{
    if(cb == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    // Only the synthetic agent has counters; anything else has an empty list.
    if(agent_id.handle != synthetic_agent().id.handle) return ROCPROFILER_STATUS_SUCCESS;

    constexpr auto n   = sizeof(k_metrics) / sizeof(k_metrics[0]);
    auto           ids = std::vector<rocprofiler_counter_id_t>(n);
    for(auto i = size_t{0}; i < n; ++i)
        ids[i] = rocprofiler_counter_id_t{k_metrics[i].handle};

    return cb(agent_id, ids.data(), n, user_data);
}

rocprofiler_status_t
rocprofiler_query_counter_info(rocprofiler_counter_id_t              counter_id,
                               rocprofiler_counter_info_version_id_t version,
                               void*                                 info)
{
    if(info == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    if(version != ROCPROFILER_COUNTER_INFO_VERSION_0)
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    const auto* m = find_metric(counter_id.handle);
    if(m == nullptr) return ROCPROFILER_STATUS_ERROR;

    auto* out        = static_cast<rocprofiler_counter_info_v0_t*>(info);
    *out             = rocprofiler_counter_info_v0_t{};
    out->id          = counter_id;
    out->name        = m->name;
    out->description = m->name;
    out->block       = "";
    out->expression  = nullptr;
    out->is_constant = 0;
    out->is_derived  = 0;
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_create_counter_config(rocprofiler_agent_id_t           agent_id,
                                  rocprofiler_counter_id_t*        counters_list,
                                  size_t                           counters_count,
                                  rocprofiler_counter_config_id_t* config_id)
{
    if(config_id == nullptr || counters_list == nullptr)
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    auto entry         = config_entry_t{};
    entry.agent_handle = agent_id.handle;
    entry.counter_ids.reserve(counters_count);
    for(auto i = size_t{0}; i < counters_count; ++i)
        entry.counter_ids.push_back(counters_list[i].handle);

    auto _lock  = std::lock_guard<std::mutex>{config_mutex()};
    auto handle = static_cast<uint64_t>(config_registry().size() + 1);  // 1-based
    config_registry().emplace(handle, std::move(entry));

    config_id->handle = handle;
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_destroy_counter_config(rocprofiler_counter_config_id_t config_id)
{
    auto _lock = std::lock_guard<std::mutex>{config_mutex()};
    return (config_registry().erase(config_id.handle) != 0) ? ROCPROFILER_STATUS_SUCCESS
                                                            : ROCPROFILER_STATUS_ERROR;
}

rocprofiler_status_t
rocprofiler_query_record_counter_id(rocprofiler_counter_instance_id_t id,
                                    rocprofiler_counter_id_t*         counter_id)
{
    if(counter_id == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    // The light engine encodes no dimensions: the instance id IS the counter
    // handle. Step 7b emits value records with id == counter handle to match.
    counter_id->handle = id;
    return ROCPROFILER_STATUS_SUCCESS;
}
}  // extern "C"

// ---------------------------------------------------------------- engine bridges
// Consumed by kernel_dispatch.cpp (Step 7b) via counters.hpp; not exported.

namespace light_engine
{
std::vector<uint64_t>
config_counter_ids(uint64_t config_handle)
{
    auto  _lock = std::lock_guard<std::mutex>{config_mutex()};
    auto  it    = config_registry().find(config_handle);
    if(it == config_registry().end()) return {};
    return it->second.counter_ids;  // copy under lock (see counters.hpp)
}

const char*
counter_name(uint64_t counter_handle)
{
    const auto* m = find_metric(counter_handle);
    return (m != nullptr) ? m->name : nullptr;
}
}  // namespace light_engine
