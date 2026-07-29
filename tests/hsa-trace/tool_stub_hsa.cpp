// Step 6a verification: a stand-in tool that configures an HSA_CORE_API callback
// service (the HSA sibling of tests/configure-handshake/tool_stub.cpp). When the
// driver calls hsa_iterate_agents, the engine's wrapper invokes my_cb once per
// phase (ENTER/EXIT). Matching the EXIT line proves the whole HSA intercept path
// fired.
//
// Built as a shared library and handed to the engine via ROCP_TOOL_LIBRARIES.

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <cstdint>
#include <cstdio>

namespace
{
int tool_data_value = 5566;

void
my_cb(rocprofiler_callback_tracing_record_t record,
      rocprofiler_user_data_t* /*user_data*/,
      void* /*callback_data*/)
{
    const char* phase = (record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)  ? "ENTER"
                        : (record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT) ? "EXIT"
                                                                            : "NONE";
    fprintf(stderr,
            "[tool-stub-hsa] my_cb op=%d phase=%s\n",
            static_cast<int>(record.operation),
            phase);
}

int
tool_init(rocprofiler_client_finalize_t /*fini*/, void* tool_data)
{
    fprintf(stderr,
            "[tool-stub-hsa] initialize: tool_data=%d\n",
            (tool_data != nullptr ? *static_cast<int*>(tool_data) : -1));

    auto ctx = rocprofiler_context_id_t{0};
    auto st  = rocprofiler_create_context(&ctx);
    fprintf(stderr,
            "[tool-stub-hsa] create_context -> %s, handle=%lu\n",
            rocprofiler_get_status_string(st),
            static_cast<unsigned long>(ctx.handle));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    auto s1 = rocprofiler_configure_callback_tracing_service(
        ctx, ROCPROFILER_CALLBACK_TRACING_HSA_CORE_API, nullptr, 0, my_cb, nullptr);
    fprintf(stderr,
            "[tool-stub-hsa] configure_cb(HSA_CORE_API) -> %s\n",
            rocprofiler_get_status_string(s1));
    if(s1 != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_start_context(ctx);
    fprintf(stderr, "[tool-stub-hsa] start_context -> %s\n", rocprofiler_get_status_string(st));
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    return 0;
}

void
tool_fini(void* tool_data)
{
    fprintf(stderr,
            "[tool-stub-hsa] finalize: tool_data=%d\n",
            (tool_data != nullptr ? *static_cast<int*>(tool_data) : -1));
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t                 version,
                      const char*              runtime_version,
                      uint32_t                 priority,
                      rocprofiler_client_id_t* client_id)
{
    client_id->name = "tool-stub-hsa";
    fprintf(stderr,
            "[tool-stub-hsa] configure: v%u (%s) priority=%u\n",
            version,
            runtime_version,
            priority);

    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, &tool_data_value};
    return &cfg;
}
