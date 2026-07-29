// Step 2 verification: a stand-in "tool" — the smallest thing that looks like a
// rocprofiler-sdk client. It is NOT our real rocprofiler-lite tool; that tool's
// init path unconditionally wires up buffers/services/counters that the engine
// won't grow until Steps 5-7. This stub exercises exactly the engine <-> tool
// contract added in Step 2 and nothing more.
//
// It exports rocprofiler_configure (the entrypoint the engine's find_clients()
// looks for) and, from its initialize callback, calls the five public SDK
// symbols our engine now implements (context.cpp): create a context, ask whether
// it is valid, start it, and turn a status into a string. If any symbol failed
// to export from the engine, dlopen of this stub — or the link — would fail.
//
// Built as a shared library and handed to the engine via
// ROCP_TOOL_LIBRARIES=<path-to-this-.so>.

#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <cstdint>
#include <cstdio>

namespace
{
int tool_data_value = 4321;

// Tracing callback. In Step 3 the engine only STORED it; in Step 4 the engine
// actually invokes it from the HIP intercept path, once per phase (ENTER/EXIT).
void
my_cb(rocprofiler_callback_tracing_record_t record,
      rocprofiler_user_data_t* /*user_data*/,
      void* /*callback_data*/)
{
    const char* phase = (record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)   ? "ENTER"
                        : (record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT)  ? "EXIT"
                                                                             : "NONE";
    fprintf(stderr, "[tool-stub] my_cb op=%d phase=%s\n", static_cast<int>(record.operation), phase);
}

int
tool_init(rocprofiler_client_finalize_t /*fini*/, void* tool_data)
{
    fprintf(stderr,
            "[tool-stub] initialize: tool_data=%d\n",
            (tool_data != nullptr ? *static_cast<int*>(tool_data) : -1));

    auto ctx = rocprofiler_context_id_t{0};
    auto st  = rocprofiler_create_context(&ctx);
    fprintf(stderr,
            "[tool-stub] create_context -> %s, handle=%lu\n",
            rocprofiler_get_status_string(st),
            static_cast<unsigned long>(ctx.handle));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    auto valid = int{0};
    rocprofiler_context_is_valid(ctx, &valid);
    fprintf(stderr, "[tool-stub] context_is_valid -> %d\n", valid);
    if(valid != 1) return -1;

    // Register a HIP runtime-API callback service on the context (all ops), then
    // register the same kind again to prove the engine rejects duplicates. The
    // real "configure during initialize, then start" ordering is preserved.
    auto s1 = rocprofiler_configure_callback_tracing_service(
        ctx, ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API, nullptr, 0, my_cb, nullptr);
    fprintf(stderr,
            "[tool-stub] configure_cb(HIP_RUNTIME_API) -> %s\n",
            rocprofiler_get_status_string(s1));
    if(s1 != ROCPROFILER_STATUS_SUCCESS) return -1;

    auto s2 = rocprofiler_configure_callback_tracing_service(
        ctx, ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API, nullptr, 0, my_cb, nullptr);
    fprintf(stderr, "[tool-stub] configure_cb(dup) -> %s\n", rocprofiler_get_status_string(s2));

    st = rocprofiler_start_context(ctx);
    fprintf(stderr, "[tool-stub] start_context -> %s\n", rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    return 0;
}

void
tool_fini(void* tool_data)
{
    fprintf(stderr,
            "[tool-stub] finalize: tool_data=%d\n",
            (tool_data != nullptr ? *static_cast<int*>(tool_data) : -1));
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t                 version,
                      const char*              runtime_version,
                      uint32_t                 priority,
                      rocprofiler_client_id_t* client_id)
{
    client_id->name = "tool-stub";

    auto major = version / 10000;
    auto minor = (version % 10000) / 100;
    auto patch = version % 100;
    fprintf(stderr,
            "[tool-stub] configure: v%u.%u.%u (%s) priority=%u\n",
            major,
            minor,
            patch,
            runtime_version,
            priority);

    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, &tool_data_value};
    return &cfg;
}
