// Step 6b verification tool: configures BOTH sinks for the KERNEL_DISPATCH domain
// — a buffered service and a synchronous callback service — so we exercise the two
// delivery paths the engine's async completion handler feeds
// (kernel_dispatch.cpp: on_dispatch_complete). Built as a shared library and given
// to the engine via ROCP_TOOL_LIBRARIES; the app is the real HIP vectoradd.
//
// The buffered line "kernel_dispatch op=2 ok=1" is what the CTest matches: op=2 is
// ROCPROFILER_KERNEL_DISPATCH_COMPLETE and ok=1 means the record had a sane
// start<=end window and the COMPLETE operation, i.e. the whole intercept ->
// completion-signal -> get_dispatch_time path fired for a real GPU kernel.

#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <cstdint>
#include <cstdio>

namespace
{
int tool_data_value = 8899;

void
my_cb(rocprofiler_callback_tracing_record_t record,
      rocprofiler_user_data_t* /*user_data*/,
      void* /*callback_data*/)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH) return;
    auto* data = static_cast<rocprofiler_callback_tracing_kernel_dispatch_data_t*>(record.payload);
    fprintf(stderr,
            "[tool-stub-kd] callback op=%d dur=%lu\n",
            static_cast<int>(record.operation),
            static_cast<unsigned long>(data->end_timestamp - data->start_timestamp));
}

void
my_buffer_cb(rocprofiler_context_id_t /*context*/,
             rocprofiler_buffer_id_t /*buffer_id*/,
             rocprofiler_record_header_t** headers,
             size_t                        num_headers,
             void* /*callback_data*/,
             uint64_t drop_count)
{
    fprintf(stderr,
            "[tool-stub-kd] buffer_cb num_headers=%zu drop=%lu\n",
            num_headers,
            static_cast<unsigned long>(drop_count));

    for(auto i = size_t{0}; i < num_headers; ++i)
    {
        auto* hdr = headers[i];
        if(hdr == nullptr) continue;
        if(hdr->category != ROCPROFILER_BUFFER_CATEGORY_TRACING ||
           hdr->kind != ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH)
        {
            fprintf(stderr, "[tool-stub-kd] unexpected header cat=%u kind=%u\n", hdr->category,
                    hdr->kind);
            continue;
        }

        auto* rec =
            static_cast<rocprofiler_buffer_tracing_kernel_dispatch_record_t*>(hdr->payload);
        const auto ok = (rec->operation == ROCPROFILER_KERNEL_DISPATCH_COMPLETE) &&
                        (rec->start_timestamp <= rec->end_timestamp);
        fprintf(stderr,
                "[tool-stub-kd] kernel_dispatch op=%d ok=%d dur=%lu grid=%ux%ux%u\n",
                static_cast<int>(rec->operation),
                ok ? 1 : 0,
                static_cast<unsigned long>(rec->end_timestamp - rec->start_timestamp),
                rec->dispatch_info.grid_size.x,
                rec->dispatch_info.grid_size.y,
                rec->dispatch_info.grid_size.z);
    }
}

int
tool_init(rocprofiler_client_finalize_t /*fini*/, void* tool_data)
{
    fprintf(stderr,
            "[tool-stub-kd] initialize: tool_data=%d\n",
            (tool_data != nullptr ? *static_cast<int*>(tool_data) : -1));

    auto ctx = rocprofiler_context_id_t{0};
    auto st  = rocprofiler_create_context(&ctx);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    // watermark=1 => the engine flushes as soon as the async handler appends the
    // record, so my_buffer_cb runs during kernel completion (no explicit flush).
    auto buf = rocprofiler_buffer_id_t{0};
    st       = rocprofiler_create_buffer(
        ctx, 8192, 1, ROCPROFILER_BUFFER_POLICY_DISCARD, my_buffer_cb, nullptr, &buf);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_configure_buffer_tracing_service(
        ctx, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, buf);
    fprintf(stderr,
            "[tool-stub-kd] configure_buffer_service(KERNEL_DISPATCH) -> %s\n",
            rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_configure_callback_tracing_service(
        ctx, ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH, nullptr, 0, my_cb, nullptr);
    fprintf(stderr,
            "[tool-stub-kd] configure_callback_service(KERNEL_DISPATCH) -> %s\n",
            rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_start_context(ctx);
    fprintf(stderr, "[tool-stub-kd] start_context -> %s\n", rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    return 0;
}

void
tool_fini(void* tool_data)
{
    fprintf(stderr,
            "[tool-stub-kd] finalize: tool_data=%d\n",
            (tool_data != nullptr ? *static_cast<int*>(tool_data) : -1));
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t                 version,
                      const char*              runtime_version,
                      uint32_t                 priority,
                      rocprofiler_client_id_t* client_id)
{
    client_id->name = "tool-stub-kernel-dispatch";
    fprintf(stderr,
            "[tool-stub-kd] configure: v%u (%s) priority=%u\n",
            version,
            runtime_version,
            priority);

    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, &tool_data_value};
    return &cfg;
}
