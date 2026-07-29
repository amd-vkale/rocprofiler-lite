// Step 1 verification driver: a stand-in "HIP runtime" that registers a dummy
// API table with the REAL rocprofiler-register library, exactly the way HIP does
// (clr/hipamd/src/hip_api_trace.cpp:1544-1548) but with a throwaway table.
//
// This forces register to locate our light engine (librocprofiler-sdk.so) and
// invoke its rocprofiler_set_api_table. No GPU / HIP / HSA runtime required.
//
// Point register at our engine when running:
//   ROCPROFILER_REGISTER_FORCE_LOAD=1 \
//   ROCPROFILER_REGISTER_LIBRARY=/abs/path/librocprofiler-sdk.so \
//   ./register-handshake-driver

#include <rocprofiler-register/rocprofiler-register.h>

#include <cstdint>
#include <cstdio>

int
main()
{
    // register only requires api_tables (arg 4) and register_id (arg 6) to be
    // non-null; import_func may be null. The table content is opaque to register.
    auto  fake_table = uint64_t{0xABCD};
    void* tables[1]  = {&fake_table};
    auto  id         = rocprofiler_register_library_indentifier_t{};

    auto status = rocprofiler_register_library_api_table(
        "hip",  // must be a supported name (rocprofiler_register.cpp:214)
        nullptr,
        ROCPROFILER_REGISTER_COMPUTE_VERSION_3(1, 0, 0),
        tables,
        1,
        &id);

    fprintf(stderr,
            "[driver] register returned %d (%s), id.handle=%lu\n",
            static_cast<int>(status),
            rocprofiler_register_error_string(status),
            static_cast<unsigned long>(id.handle));

    return (status == ROCP_REG_SUCCESS) ? 0 : 1;
}
