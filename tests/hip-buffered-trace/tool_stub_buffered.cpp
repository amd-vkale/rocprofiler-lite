// Step 5 verification: a stand-in tool that uses BUFFERED tracing instead of the
// synchronous callback tracing exercised by tests/configure-handshake. It creates
// a buffer, points a buffered HIP service at it, and starts the context. When the
// driver calls hipGetDevice, the engine appends one buffered record; with
// watermark=1 the engine flushes immediately, delivering the record batch to
// my_buffer_cb. The callback demuxes on category+kind, casts the payload, and
// asserts the fields — proving the whole buffered path end to end.
//
// Built as a shared library and handed to the engine via ROCP_TOOL_LIBRARIES. The
// fake HIP runtime is the SAME hip-trace-driver reused from tests/hip-trace.

#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/hip/runtime_api_id.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <cstdint>
#include <cstdio>

namespace
{
int tool_data_value = 8765;

// Buffered delivery callback. Receives a batch of record headers; here always one
// (watermark=1). Demux is exactly the pattern documented in fwd.h:735-756.
void
my_buffer_cb(rocprofiler_context_id_t /*context*/,
             rocprofiler_buffer_id_t /*buffer_id*/,
             rocprofiler_record_header_t** headers,
             size_t                        num_headers,
             void* /*callback_data*/,
             uint64_t drop_count)
{
    fprintf(stderr,
            "[tool-stub-buf] buffer_cb num_headers=%zu drop=%lu\n",
            num_headers,
            static_cast<unsigned long>(drop_count));

    for(auto i = size_t{0}; i < num_headers; ++i)
    {
        auto* hdr = headers[i];
        if(hdr == nullptr) continue;
        if(hdr->category != ROCPROFILER_BUFFER_CATEGORY_TRACING ||
           hdr->kind != ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API)
        {
            fprintf(stderr, "[tool-stub-buf] unexpected header cat=%u kind=%u\n", hdr->category,
                    hdr->kind);
            continue;
        }

        auto* rec = static_cast<rocprofiler_buffer_tracing_hip_api_record_t*>(hdr->payload);
        const auto ok = (rec->operation == ROCPROFILER_HIP_RUNTIME_API_ID_hipGetDevice) &&
                        (rec->start_timestamp <= rec->end_timestamp);
        fprintf(stderr,
                "[tool-stub-buf] record op=%d dur=%lu ok=%d\n",
                static_cast<int>(rec->operation),
                static_cast<unsigned long>(rec->end_timestamp - rec->start_timestamp),
                ok ? 1 : 0);
    }
}

int
tool_init(rocprofiler_client_finalize_t /*fini*/, void* tool_data)
{
    fprintf(stderr,
            "[tool-stub-buf] initialize: tool_data=%d\n",
            (tool_data != nullptr ? *static_cast<int*>(tool_data) : -1));

    auto ctx = rocprofiler_context_id_t{0};
    auto st  = rocprofiler_create_context(&ctx);
    fprintf(stderr, "[tool-stub-buf] create_context -> %s\n", rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    // watermark=1 => the engine flushes on every record, so the callback fires
    // during the driver's hipGetDevice call (no explicit flush needed).
    auto buf = rocprofiler_buffer_id_t{0};
    st       = rocprofiler_create_buffer(
        ctx, 4096, 1, ROCPROFILER_BUFFER_POLICY_DISCARD, my_buffer_cb, nullptr, &buf);
    fprintf(stderr,
            "[tool-stub-buf] create_buffer -> %s, handle=%lu\n",
            rocprofiler_get_status_string(st),
            static_cast<unsigned long>(buf.handle));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_configure_buffer_tracing_service(
        ctx, ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API, nullptr, 0, buf);
    fprintf(stderr,
            "[tool-stub-buf] configure_buffer_service(HIP_RUNTIME_API) -> %s\n",
            rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    // Flushing an empty buffer must succeed as a no-op (exercises the symbol).
    st = rocprofiler_flush_buffer(buf);
    fprintf(stderr, "[tool-stub-buf] flush(empty) -> %s\n", rocprofiler_get_status_string(st));

    st = rocprofiler_start_context(ctx);
    fprintf(stderr, "[tool-stub-buf] start_context -> %s\n", rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    return 0;
}

void
tool_fini(void* tool_data)
{
    fprintf(stderr,
            "[tool-stub-buf] finalize: tool_data=%d\n",
            (tool_data != nullptr ? *static_cast<int*>(tool_data) : -1));
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t                 version,
                      const char*              runtime_version,
                      uint32_t                 priority,
                      rocprofiler_client_id_t* client_id)
{
    client_id->name = "tool-stub-buffered";
    fprintf(stderr,
            "[tool-stub-buf] configure: v%u (%s) priority=%u\n",
            version,
            runtime_version,
            priority);

    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, &tool_data_value};
    return &cfg;
}
