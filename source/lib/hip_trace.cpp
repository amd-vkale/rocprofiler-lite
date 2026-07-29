#include "csv_writer.hpp"
#include "tool.hpp"

#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/buffer_tracing.h>

#include <unistd.h>  // getpid

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

// Only need this one status helper; forward-declare it rather than pulling in
// the heavy rocprofiler.h (mirrors tool.cpp). Resolved from the SDK .so.
extern "C" const char*
rocprofiler_get_status_string(rocprofiler_status_t status);

namespace rocprofiler_lite
{
namespace
{
// CSV column order for hip_api_trace.csv
constexpr const char* k_hip_trace_header[] = {"Domain",
                                              "Function",
                                              "Process_Id",
                                              "Thread_Id",
                                              "Correlation_Id",
                                              "Start_Timestamp",
                                              "End_Timestamp",
                                              "Duration_Ns"};

// Resolve an operation id -> API function name via the SDK. Falls back to the
// numeric id if the query fails or returns no literal.
std::string
op_name(rocprofiler_tracing_operation_t op)
{
    const char* name = nullptr;
    auto        len  = uint64_t{0};
    auto        st   = rocprofiler_query_buffer_tracing_kind_operation_name(
        ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API, op, &name, &len);
    if(st == ROCPROFILER_STATUS_SUCCESS && name != nullptr) return std::string{name};
    return std::string{"op_"} + std::to_string(op);
}

// The async buffer callback: invoked on a background thread with a batch of
// records once the watermark is hit or the buffer is flushed. We stream each
// HIP-API record straight to the open CSV under the tool mutex.
void
hip_trace_buffer_callback(rocprofiler_context_id_t /*context*/,
                          rocprofiler_buffer_id_t /*buffer_id*/,
                          rocprofiler_record_header_t** headers,
                          size_t                        num_headers,
                          void*                         user_data,
                          uint64_t                      drop_count)
{
    auto* data = static_cast<tool_data_t*>(user_data);
    if(drop_count != 0)
        fprintf(stderr, "[rocprofiler-lite] hip-trace: dropped %lu records\n", drop_count);

    auto lk = std::lock_guard<std::mutex>{data->mutex};
    if(!data->output_file.is_open()) return;

    const auto pid = std::to_string(getpid());
    for(auto i = size_t{0}; i < num_headers; ++i)
    {
        auto* hdr = headers[i];
        if(hdr == nullptr) continue;
        if(hdr->category != ROCPROFILER_BUFFER_CATEGORY_TRACING) continue;
        if(hdr->kind != ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API) continue;

        auto* rec = static_cast<rocprofiler_buffer_tracing_hip_api_record_t*>(hdr->payload);

        auto row = std::vector<std::string>{
            "HIP_RUNTIME_API",
            op_name(rec->operation),
            pid,
            std::to_string(rec->thread_id),
            std::to_string(rec->correlation_id.internal),
            std::to_string(rec->start_timestamp),
            std::to_string(rec->end_timestamp),
            std::to_string(rec->end_timestamp - rec->start_timestamp)};
        write_csv_row(data->output_file, row);
    }
}
}  // namespace

void
setup_hip_trace(tool_data_t& data)
{
    // ensure the output directory exists (ofstream won't create it)
    auto ec = std::error_code{};
    std::filesystem::create_directories(data.output_path, ec);

    // open the CSV sink + write the header row up front
    auto path = data.output_path + "/hip_api_trace.csv";
    data.output_file.open(path, std::ios::out | std::ios::trunc);
    if(!data.output_file.is_open())
    {
        fprintf(stderr, "[rocprofiler-lite] hip-trace: cannot open %s\n", path.c_str());
        return;
    }
    write_csv_row(data.output_file,
                  std::vector<std::string>{std::begin(k_hip_trace_header),
                                           std::end(k_hip_trace_header)});

    // async buffer: 64 KiB storage, flush callback at the 32 KiB watermark,
    // LOSSLESS so a full buffer blocks the producer rather than dropping records
    constexpr auto k_buffer_size = size_t{64 * 1024};
    constexpr auto k_watermark   = size_t{32 * 1024};
    auto           status        = rocprofiler_create_buffer(data.context,
                                             k_buffer_size,
                                             k_watermark,
                                             ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                             hip_trace_buffer_callback,
                                             &data,
                                             &data.buffer);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] hip-trace: create_buffer failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    // attach the whole HIP runtime API domain (nullptr ops => all operations)
    status = rocprofiler_configure_buffer_tracing_service(
        data.context, ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API, nullptr, 0, data.buffer);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] hip-trace: configure_buffer_tracing_service failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    printf("[rocprofiler-lite] mode=hip-trace: buffer=%lu -> %s\n",
           data.buffer.handle,
           path.c_str());
}

void
finalize_hip_trace(tool_data_t& data)
{
    // drain any records still sitting in the buffer. By finalize time the engine
    // may already have flushed/destroyed it, so BUFFER_NOT_FOUND/BUSY are benign.
    if(data.buffer.handle != 0)
    {
        auto status = rocprofiler_flush_buffer(data.buffer);
        if(status != ROCPROFILER_STATUS_SUCCESS &&
           status != ROCPROFILER_STATUS_ERROR_BUFFER_BUSY &&
           status != ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND)
            fprintf(stderr,
                    "[rocprofiler-lite] hip-trace: flush_buffer: %s\n",
                    rocprofiler_get_status_string(status));
    }

    auto lk = std::lock_guard<std::mutex>{data.mutex};
    if(data.output_file.is_open())
    {
        data.output_file.flush();
        data.output_file.close();
        printf("[rocprofiler-lite] hip-trace: wrote %s/hip_api_trace.csv\n",
               data.output_path.c_str());
    }
}
}  // namespace rocprofiler_lite
