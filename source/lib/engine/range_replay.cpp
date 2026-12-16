#include "kernel_replay.hpp"

#include <rocprofiler-lite/range_replay.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace
{
std::atomic<uint64_t> configured_passes{1};

struct range_state_t
{
    bool active = false;
    bool collecting = false;
    uint64_t id = 0;
    uint64_t pass = 0;
    uint64_t ordinal = 0;
};
thread_local range_state_t current{};

struct host_snapshot_t
{
    void* address;
    std::vector<unsigned char> bytes;
};

rocprofiler_lite_range_status_t report(rocprofiler_lite_range_status_t status, const char* reason)
{
    fprintf(stderr, "[engine] range-replay: %s (status=%d)\n", reason, static_cast<int>(status));
    return status;
}

bool valid_regions(const rocprofiler_lite_range_options_t& options)
{
    if(options.host_region_count != 0 && options.host_regions == nullptr) return false;
    if(options.host_region_count > std::vector<host_snapshot_t>{}.max_size()) return false;
    for(size_t i = 0; i < options.host_region_count; ++i)
    {
        const auto& region = options.host_regions[i];
        const auto begin = reinterpret_cast<uintptr_t>(region.address);
        if(region.address == nullptr || region.size == 0 ||
           region.size > std::numeric_limits<uintptr_t>::max() - begin ||
           region.size > std::vector<unsigned char>{}.max_size())
            return false;
        for(size_t j = 0; j < i; ++j)
        {
            const auto& other = options.host_regions[j];
            const auto other_begin = reinterpret_cast<uintptr_t>(other.address);
            if(begin < other_begin + other.size && other_begin < begin + region.size)
                return false;
        }
    }
    return true;
}
}  // namespace

namespace light_engine
{
bool range_replay_active()
{
    return current.active;
}

void range_replay_note_dispatch()
{
    if(current.collecting) ++current.ordinal;
}
}  // namespace light_engine

extern "C" void
rocprofiler_lite_range_replay_set_pass_count(uint64_t passes)
{
    configured_passes.store(passes == 0 ? 1 : passes);
}

extern "C" int
rocprofiler_lite_range_replay_current(uint64_t* range_id, uint64_t* pass, uint64_t* ordinal)
{
    if(!current.collecting || range_id == nullptr || pass == nullptr || ordinal == nullptr)
        return 0;
    *range_id = current.id;
    *pass = current.pass;
    *ordinal = current.ordinal;
    return 1;
}

extern "C" rocprofiler_lite_range_status_t
rocprofiler_lite_range_replay_host_run(const rocprofiler_lite_range_options_t* options_ptr)
{
    if(options_ptr == nullptr || options_ptr->body == nullptr || options_ptr->fence == nullptr ||
       !valid_regions(*options_ptr))
        return report(ROCPROFILER_LITE_RANGE_INVALID_ARGUMENT, "invalid body, fence, or host regions");
    if(current.active || light_engine::replay_submission_active())
        return report(ROCPROFILER_LITE_RANGE_NESTED, "nested range or tool callback is unsupported");

    const auto options = *options_ptr;
    const auto passes = options.passes == 0 ? configured_passes.load() : options.passes;
    auto gate = std::lock_guard<std::mutex>{light_engine::replay_submission_mutex()};
    current = range_state_t{true, false, options.range_id, 0, 0};
    struct reset_t
    {
        ~reset_t() { current = {}; }
    } reset;

    if(options.fence(options.user_data) != 0)
        return report(ROCPROFILER_LITE_RANGE_FENCE_FAILED, "initial fence failed; body not executed");

    auto status = ROCPROFILER_LITE_RANGE_SUCCESS;
    auto snapshot = light_engine::device_snapshot_t{};
    auto host = std::vector<host_snapshot_t>{};
    if(passes > 1)
    {
        if(light_engine::replay_queue_count() > 1)
            status = report(ROCPROFILER_LITE_RANGE_MULTIPLE_QUEUES, "multiple queues; running once");
        else
        {
            snapshot = light_engine::replay_snapshot();
            if(!snapshot.ok)
                status = report(ROCPROFILER_LITE_RANGE_SNAPSHOT_FAILED, "snapshot unavailable; running once");
            else
            {
                try
                {
                    host.reserve(options.host_region_count);
                    for(size_t i = 0; i < options.host_region_count; ++i)
                    {
                        const auto& region = options.host_regions[i];
                        auto block = host_snapshot_t{region.address, std::vector<unsigned char>(region.size)};
                        std::memcpy(block.bytes.data(), region.address, region.size);
                        host.emplace_back(std::move(block));
                    }
                } catch(const std::bad_alloc&)
                {
                    status = report(ROCPROFILER_LITE_RANGE_SNAPSHOT_FAILED, "host snapshot allocation failed; running once");
                }
            }
        }
    }

    const auto total = status == ROCPROFILER_LITE_RANGE_SUCCESS ? passes : uint64_t{1};
    for(uint64_t pass = 0; pass < total; ++pass)
    {
        current.pass = pass;
        current.ordinal = 0;
        current.collecting = true;
        const auto body_result = options.body(pass, options.user_data);
        const auto fence_result = options.fence(options.user_data);
        current.collecting = false;
        if(fence_result != 0)
            return report(ROCPROFILER_LITE_RANGE_FENCE_FAILED, "pass fence failed; stopping without restore");
        if(body_result != 0)
            return report(ROCPROFILER_LITE_RANGE_BODY_FAILED, "body failed; stopping without restore");
        if(total > 1)
        {
            if(light_engine::replay_queue_count() > 1)
                return report(ROCPROFILER_LITE_RANGE_MULTIPLE_QUEUES, "second queue created inside range; stopping");
            if(!light_engine::replay_inventory_matches(snapshot))
                return report(ROCPROFILER_LITE_RANGE_ALLOCATION_CHANGED, "allocation changed inside range; stopping");
        }
        if(pass == total - 1) break;
        if(!light_engine::replay_restore(snapshot))
        {
            fprintf(stderr, "[engine] range-replay: restore failed; aborting\n");
            std::abort();
        }
        for(const auto& block : host)
            std::memcpy(block.address, block.bytes.data(), block.bytes.size());
    }
    return status;
}
