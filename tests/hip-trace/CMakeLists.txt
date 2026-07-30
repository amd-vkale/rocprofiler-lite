# Step 4 verification: prove the engine swaps HIP's dispatch-table slot and its
# wrapper fires the tool's callback (ENTER/EXIT) around the original function.
#
# The driver is a fake HIP runtime that passes a real HipDispatchTable. We reuse
# the Step 2/3 tool-stub (defined in tests/configure-handshake) as the tool: it
# already configures a HIP_RUNTIME_API callback service and starts its context,
# and its my_cb now logs the phase.

add_executable(hip-trace-driver driver.cpp)

# hip_api_trace.hpp pulls in hip/hip_runtime.h, which needs the platform macro.
target_compile_definitions(hip-trace-driver PRIVATE __HIP_PLATFORM_AMD__)

# register + ROCm headers (for the HIP dispatch table), all from installed ROCm.
target_include_directories(hip-trace-driver SYSTEM PRIVATE ${ROCM_PATH}/include)

# link the installed register .so (resolved once in the top-level CMakeLists).
target_link_libraries(hip-trace-driver PRIVATE ${ROCPROFILER_REGISTER_LIBRARY})

add_test(NAME hip-trace COMMAND hip-trace-driver)

set_tests_properties(
    hip-trace
    PROPERTIES
        ENVIRONMENT
        "ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub>"
        # The EXIT line is only emitted after ENTER -> original -> EXIT ran through
        # the wrapper, so matching it (single line; cmsys regex '.' won't cross
        # newlines) proves the whole intercept path fired.
        PASS_REGULAR_EXPRESSION "my_cb op=.* phase=EXIT")
