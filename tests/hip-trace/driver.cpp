// Step 4 verification driver: a stand-in HIP runtime that hands the engine a
// REAL HipDispatchTable (not the dummy uint64_t of Steps 1-2), registers it the
// way HIP does (clr/hipamd hip_api_trace.cpp:1546), then calls the one entry we
// intercept — hipGetDevice — to prove the engine's wrapper fires ENTER/EXIT
// around our original function. No GPU / HIP runtime required.
//
// Run with:
//   ROCPROFILER_REGISTER_FORCE_LOAD=1 \
//   ROCPROFILER_REGISTER_LIBRARY=/abs/path/librocprofiler-sdk.so \
//   ROCP_TOOL_LIBRARIES=/abs/path/libtool-stub.so \
//   ./hip-trace-driver

#include <rocprofiler-register/rocprofiler-register.h>

// Same prerequisite ordering the engine needs (see hip_trace.cpp): the trace
// header names hip_deprecated + GL-interop types it doesn't include itself.
#include <hip/hip_runtime.h>
#include <hip/hip_deprecated.h>
#include <hip/amd_detail/amd_hip_gl_interop.h>
#include <hip/amd_detail/hip_api_trace.hpp>

#include <cstdio>

namespace
{
// The "real" hipGetDevice the engine will save and forward to. Sets device 0.
hipError_t
fake_original_hipGetDevice(int* deviceId)
{
    if(deviceId != nullptr) *deviceId = 0;
    return hipSuccess;
}
}  // namespace

int
main()
{
    // Build a real-shaped dispatch table: size guards which fields exist, and we
    // populate exactly the one slot we care about.
    auto table            = HipDispatchTable{};
    table.size            = sizeof(HipDispatchTable);
    table.hipGetDevice_fn = &fake_original_hipGetDevice;

    void* tables[1] = {&table};
    auto  id        = rocprofiler_register_library_indentifier_t{};

    auto status = rocprofiler_register_library_api_table(
        "hip", nullptr, ROCPROFILER_REGISTER_COMPUTE_VERSION_3(1, 0, 0), tables, 1, &id);
    fprintf(stderr,
            "[driver] register returned %d (%s)\n",
            static_cast<int>(status),
            rocprofiler_register_error_string(status));
    if(status != ROCP_REG_SUCCESS) return 1;

    // After registration the engine has swapped table.hipGetDevice_fn for its
    // wrapper. Calling it now should drive the tool callback ENTER -> original
    // -> EXIT and still return device 0 from our original.
    auto dev  = int{-1};
    auto herr = table.hipGetDevice_fn(&dev);
    fprintf(stderr, "[driver] hipGetDevice -> %d, dev=%d\n", static_cast<int>(herr), dev);

    return (dev == 0) ? 0 : 1;
}
