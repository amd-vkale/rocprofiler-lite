#include "csv_writer.hpp"
#include "tool.hpp"

#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

// One status helper; forward-declared to avoid the heavy rocprofiler.h (mirrors
// hip_trace.cpp). Resolved from the SDK .so at link time.
extern "C" const char*
rocprofiler_get_status_string(rocprofiler_status_t status);

namespace rocprofiler_lite
{
namespace
{
// CSV column order for kernel_trace.csv
constexpr const char* k_kernel_trace_header[] = {"Kind",
                                                 "Agent_Id",
                                                 "Queue_Id",
                                                 "Kernel_Id",
                                                 "Kernel_Name",
                                                 "Correlation_Id",
                                                 "Start_Timestamp",
                                                 "End_Timestamp",
                                                 "Duration_Ns",
                                                 "Private_Segment_Size",
                                                 "Group_Segment_Size",
                                                 "Workgroup_Size_X",
                                                 "Workgroup_Size_Y",
                                                 "Workgroup_Size_Z",
                                                 "Grid_Size_X",
                                                 "Grid_Size_Y",
                                                 "Grid_Size_Z"};

// SYNCHRONOUS callback on the loading thread at code-object load. Fires before
// any dispatch that uses these kernels, so the id->name map is always populated
// by the time the async dispatch callback looks a kernel up.
void
code_object_callback(rocprofiler_callback_tracing_record_t record,
                     rocprofiler_user_data_t* /*user_data*/,
                     void* callback_data)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT) return;
    if(record.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER) return;
    // only record names on load; deliberately keep them alive on unload so
    // late-flushed dispatches can still resolve (see Step 4 notes)
    if(record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD) return;

    auto* sym = static_cast<
        rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(record.payload);
    if(sym == nullptr || sym->kernel_name == nullptr) return;

    auto* data = static_cast<tool_data_t*>(callback_data);
    auto  lk   = std::lock_guard<std::mutex>{data->mutex};
    data->kernel_names[sym->kernel_id] = sym->kernel_name;  // copy; SDK owns the char*
}

// ASYNC buffer callback (background thread): stream one CSV row per completed
// kernel dispatch, resolving the name from the map under the tool mutex.
void
kernel_dispatch_buffer_callback(rocprofiler_context_id_t /*context*/,
                                rocprofiler_buffer_id_t /*buffer_id*/,
                                rocprofiler_record_header_t** headers,
                                size_t                        num_headers,
                                void*                         user_data,
                                uint64_t                      drop_count)
{
    auto* data = static_cast<tool_data_t*>(user_data);
    if(drop_count != 0)
        fprintf(stderr, "[rocprofiler-lite] kernel-trace: dropped %lu records\n", drop_count);

    auto lk = std::lock_guard<std::mutex>{data->mutex};
    if(!data->output_file.is_open()) return;

    for(auto i = size_t{0}; i < num_headers; ++i)
    {
        auto* hdr = headers[i];
        if(hdr == nullptr) continue;
        if(hdr->category != ROCPROFILER_BUFFER_CATEGORY_TRACING) continue;
        if(hdr->kind != ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH) continue;

        auto* rec =
            static_cast<rocprofiler_buffer_tracing_kernel_dispatch_record_t*>(hdr->payload);
        const auto& info = rec->dispatch_info;

        auto        name_it = data->kernel_names.find(info.kernel_id);
        std::string name    = (name_it != data->kernel_names.end()) ? name_it->second : "";

        auto row = std::vector<std::string>{
            "KERNEL_DISPATCH",
            std::to_string(info.agent_id.handle),
            std::to_string(info.queue_id.handle),
            std::to_string(info.kernel_id),
            name,
            std::to_string(rec->correlation_id.internal),
            std::to_string(rec->start_timestamp),
            std::to_string(rec->end_timestamp),
            std::to_string(rec->end_timestamp - rec->start_timestamp),
            std::to_string(info.private_segment_size),
            std::to_string(info.group_segment_size),
            std::to_string(info.workgroup_size.x),
            std::to_string(info.workgroup_size.y),
            std::to_string(info.workgroup_size.z),
            std::to_string(info.grid_size.x),
            std::to_string(info.grid_size.y),
            std::to_string(info.grid_size.z)};
        write_csv_row(data->output_file, row);
    }
}
}  // namespace

void
setup_kernel_trace(tool_data_t& data)
{
    // ensure the output directory exists (ofstream won't create it)
    auto ec = std::error_code{};
    std::filesystem::create_directories(data.output_path, ec);

    // open the CSV sink + write the header row up front
    auto path = data.output_path + "/kernel_trace.csv";
    data.output_file.open(path, std::ios::out | std::ios::trunc);
    if(!data.output_file.is_open())
    {
        fprintf(stderr, "[rocprofiler-lite] kernel-trace: cannot open %s\n", path.c_str());
        return;
    }
    write_csv_row(data.output_file,
                  std::vector<std::string>{std::begin(k_kernel_trace_header),
                                           std::end(k_kernel_trace_header)});

    // service 1 (buffered): async kernel-dispatch records -> its own buffer
    constexpr auto k_buffer_size = size_t{64 * 1024};
    constexpr auto k_watermark   = size_t{32 * 1024};
    auto           status        = rocprofiler_create_buffer(data.context,
                                             k_buffer_size,
                                             k_watermark,
                                             ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                             kernel_dispatch_buffer_callback,
                                             &data,
                                             &data.kernel_buffer);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] kernel-trace: create_buffer failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    status = rocprofiler_configure_buffer_tracing_service(
        data.context, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, data.kernel_buffer);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] kernel-trace: configure dispatch service failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    // service 2 (callback): synchronous code-object symbol registration, used
    // only to build the kernel_id -> name map. Must be on the SAME context and
    // configured before start_context (tool_init starts it after this returns).
    status = rocprofiler_configure_callback_tracing_service(
        data.context, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, nullptr, 0, code_object_callback, &data);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] kernel-trace: configure code-object service failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    printf("[rocprofiler-lite] mode=kernel-trace: kernel_buffer=%lu -> %s\n",
           data.kernel_buffer.handle,
           path.c_str());
}

void
finalize_kernel_trace(tool_data_t& data)
{
    // drain any records still in the dispatch buffer. Engine may already have
    // flushed/destroyed it during atexit finalization, so these are benign.
    if(data.kernel_buffer.handle != 0)
    {
        auto status = rocprofiler_flush_buffer(data.kernel_buffer);
        if(status != ROCPROFILER_STATUS_SUCCESS &&
           status != ROCPROFILER_STATUS_ERROR_BUFFER_BUSY &&
           status != ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND)
            fprintf(stderr,
                    "[rocprofiler-lite] kernel-trace: flush_buffer: %s\n",
                    rocprofiler_get_status_string(status));
    }

    auto lk = std::lock_guard<std::mutex>{data.mutex};
    if(data.output_file.is_open())
    {
        data.output_file.flush();
        data.output_file.close();
        printf("[rocprofiler-lite] kernel-trace: wrote %s/kernel_trace.csv\n",
               data.output_path.c_str());
    }
}
}  // namespace rocprofiler_lite
