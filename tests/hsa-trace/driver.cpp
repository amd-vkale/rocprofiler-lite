// Step 6a verification driver: a stand-in HSA runtime that hands the engine a
// REAL HsaApiTable (root + core_ sub-table), registers it the way HSA does
// (name=="hsa"), then calls the one entry we intercept — hsa_iterate_agents — to
// prove the engine's wrapper fires ENTER/EXIT around our original. No GPU / HSA
// runtime required. This is the HSA sibling of tests/hip-trace/driver.cpp.
//
// Run with:
//   ROCPROFILER_REGISTER_FORCE_LOAD=1 \
//   ROCPROFILER_REGISTER_LIBRARY=/abs/path/librocprofiler-sdk.so \
//   ROCP_TOOL_LIBRARIES=/abs/path/libtool-stub-hsa.so \
//   ./hsa-trace-driver

#include <rocprofiler-register/rocprofiler-register.h>

// hsa_api_trace.h (CoreApiTable/HsaApiTable) needs AMD_INTERNAL_BUILD so its
// ext-header includes resolve to the flat names shipped under /opt/rocm/include/hsa
// (see hsa_trace.cpp for the full explanation).
#ifndef AMD_INTERNAL_BUILD
#    define AMD_INTERNAL_BUILD 1
#endif
#include <hsa/hsa_api_trace.h>

#include <cstdio>

namespace
{
// The "real" hsa_iterate_agents the engine will save and forward to. Invokes the
// caller's visitor once with a zeroed agent, then reports success.
hsa_status_t
fake_original_hsa_iterate_agents(hsa_status_t (*callback)(hsa_agent_t agent, void* data),
                                 void* data)
{
    if(callback != nullptr)
    {
        auto agent = hsa_agent_t{};  // handle 0 stands in for a device
        callback(agent, data);
    }
    return HSA_STATUS_SUCCESS;
}

// The visitor the driver passes to hsa_iterate_agents; a no-op that keeps going.
hsa_status_t
agent_visitor(hsa_agent_t /*agent*/, void* /*data*/)
{
    return HSA_STATUS_SUCCESS;
}
}  // namespace

int
main()
{
    // Build a real-shaped HSA table: a root holding a pointer to the core sub-table.
    // minor_id carries the sub-table size — the ABI-forward-compat field the engine
    // guards against (hsa.cpp:594).
    auto core                   = CoreApiTable{};
    core.version.minor_id       = sizeof(CoreApiTable);
    core.hsa_iterate_agents_fn  = &fake_original_hsa_iterate_agents;

    auto root             = HsaApiTable{};
    root.version.minor_id = sizeof(HsaApiTable);
    root.core_            = &core;

    void* tables[1] = {&root};
    auto  id        = rocprofiler_register_library_indentifier_t{};

    auto status = rocprofiler_register_library_api_table(
        "hsa", nullptr, ROCPROFILER_REGISTER_COMPUTE_VERSION_3(1, 0, 0), tables, 1, &id);
    fprintf(stderr,
            "[driver] register returned %d (%s)\n",
            static_cast<int>(status),
            rocprofiler_register_error_string(status));
    if(status != ROCP_REG_SUCCESS) return 1;

    // After registration the engine has swapped core.hsa_iterate_agents_fn for its
    // wrapper. Calling it now should drive the tool callback ENTER -> original
    // -> EXIT and still return HSA_STATUS_SUCCESS from our original.
    auto herr = root.core_->hsa_iterate_agents_fn(&agent_visitor, nullptr);
    fprintf(stderr, "[driver] hsa_iterate_agents -> %d\n", static_cast<int>(herr));

    return (herr == HSA_STATUS_SUCCESS) ? 0 : 1;
}
