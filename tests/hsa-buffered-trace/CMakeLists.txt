# Step 6a verification (buffered variant): prove buffered tracing works for the
# HSA_CORE_API domain end to end. Same intercept as tests/hsa-trace, but the tool
# configures a BUFFERED HSA service rather than a synchronous callback service.
# hsa_iterate_agents then emits a buffered record which watermark=1 flushes
# immediately to the tool's buffer callback.
#
# We reuse the tests/hsa-trace hsa-trace-driver (the fake HSA runtime) verbatim as
# the CTest command; only the tool library differs. This mirrors how
# hip-buffered-trace reuses hip-trace-driver.

add_library(tool-stub-hsa-buffered SHARED tool_stub_hsa_buffered.cpp)

target_include_directories(
    tool-stub-hsa-buffered SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

# rocprofiler.h transitively pulls in hip/api_args.h, which needs the platform.
target_compile_definitions(tool-stub-hsa-buffered PRIVATE __HIP_PLATFORM_AMD__)

add_test(NAME hsa-buffered-trace COMMAND hsa-trace-driver)

set_tests_properties(
    hsa-buffered-trace
    PROPERTIES
        ENVIRONMENT
        "ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub-hsa-buffered>"
        # Matching this single line proves exactly one record was delivered as a
        # batch with no drops -> the buffer appended, watermark-flushed, and the
        # tool's buffer callback ran over the header array.
        PASS_REGULAR_EXPRESSION "buffer_cb num_headers=1 drop=0")
