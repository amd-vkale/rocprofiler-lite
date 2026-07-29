# Step 5 verification: prove buffered tracing works end to end. Same intercept as
# Step 4, but the tool configures a BUFFERED HIP service (backed by a buffer)
# rather than a synchronous callback service. hipGetDevice then emits a buffered
# record which watermark=1 flushes immediately to the tool's buffer callback.
#
# We reuse the Step 4 hip-trace-driver (the fake HIP runtime) verbatim as the
# CTest command; only the tool library differs. This mirrors how
# configure-handshake reuses register-handshake-driver.

add_library(tool-stub-buffered SHARED tool_stub_buffered.cpp)

# SDK public headers + ROCm headers (rocprofiler.h umbrella pulls in hip/agent).
target_include_directories(
    tool-stub-buffered SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

# rocprofiler.h transitively pulls in hip/api_args.h, which needs the platform.
target_compile_definitions(tool-stub-buffered PRIVATE __HIP_PLATFORM_AMD__)

add_test(NAME hip-buffered-trace COMMAND hip-trace-driver)

set_tests_properties(
    hip-buffered-trace
    PROPERTIES
        ENVIRONMENT
        "ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub-buffered>"
        # Matching this single line proves exactly one record was delivered as a
        # batch with no drops -> the buffer appended, watermark-flushed, and the
        # tool's buffer callback ran over the header array.
        PASS_REGULAR_EXPRESSION "buffer_cb num_headers=1 drop=0")
