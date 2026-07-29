# Step 6a verification: prove the engine swaps HSA's core-table slot and its
# wrapper fires the tool's callback (ENTER/EXIT) around the original function.
# The HSA sibling of tests/hip-trace.
#
# The driver is a fake HSA runtime that passes a real HsaApiTable (root + core_).
# The tool (tool-stub-hsa) configures an HSA_CORE_API callback service and starts
# its context; its my_cb logs the phase.

add_executable(hsa-trace-driver driver.cpp)

# hsa_api_trace.h resolves its ext-header includes via the flat names only when
# AMD_INTERNAL_BUILD is defined (see hsa_trace.cpp).
target_compile_definitions(hsa-trace-driver PRIVATE AMD_INTERNAL_BUILD=1)

# real register headers + ROCm headers (for the HSA api table).
target_include_directories(
    hsa-trace-driver SYSTEM
    PRIVATE ${ROCPROFILER_REGISTER_ROOT}/source/include
            ${ROCPROFILER_REGISTER_BUILD}/source/include
            ${ROCM_PATH}/include)

# link the real register .so by full path.
target_link_libraries(
    hsa-trace-driver PRIVATE ${ROCPROFILER_REGISTER_BUILD}/lib/librocprofiler-register.so)

# the HSA callback tool.
add_library(tool-stub-hsa SHARED tool_stub_hsa.cpp)

target_include_directories(
    tool-stub-hsa SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

# rocprofiler.h transitively pulls in hip/api_args.h, which needs the platform.
target_compile_definitions(tool-stub-hsa PRIVATE __HIP_PLATFORM_AMD__)

add_test(NAME hsa-trace COMMAND hsa-trace-driver)

set_tests_properties(
    hsa-trace
    PROPERTIES
        ENVIRONMENT
        "ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub-hsa>"
        # The EXIT line is only emitted after ENTER -> original -> EXIT ran through
        # the wrapper, so matching it proves the whole intercept path fired.
        PASS_REGULAR_EXPRESSION "my_cb op=.* phase=EXIT")
