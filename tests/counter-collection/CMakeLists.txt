# Step 7a verification: prove the engine's counter-catalog + config-object
# surface (counters.cpp + the dispatch-counting service in context.cpp) links and
# a tool can run the full counter-collection SETUP against it — with no GPU.
#
# We reuse the Step 1 register-handshake-driver (a fake HIP runtime) to trigger
# the register -> engine handshake; the engine then discovers this stub tool and
# drives its initialize, which walks query_available_agents -> supported_counters
# -> create_counter_config -> configure_buffer_dispatch_counting_service. The
# engine hands back a single SYNTHETIC GPU agent, so this needs no real device.

add_library(tool-stub-counter SHARED tool_stub_counter.cpp)

target_include_directories(
    tool-stub-counter SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

target_compile_features(tool-stub-counter PRIVATE cxx_std_17)

# rocprofiler.h / dispatch_counting_service.h transitively pull in hip/api_args.h,
# which needs the platform macro.
target_compile_definitions(tool-stub-counter PRIVATE __HIP_PLATFORM_AMD__)

add_test(NAME counter-collection-setup COMMAND register-handshake-driver)

set_tests_properties(
    counter-collection-setup
    PROPERTIES
        ENVIRONMENT
        "ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub-counter>"
        # This single line is only reached if every setup call above returned
        # SUCCESS and exactly one synthetic GPU agent got a config. cmsys regex
        # '.' won't cross newlines, so matching it proves the whole 7a path.
        PASS_REGULAR_EXPRESSION "setup ok agents_configured=1")

# --------------------------------------------------------------------------------
# Step 7b-1: config-selection wiring on a REAL GPU dispatch. Reuses the HIP app
# built by tests/kernel-dispatch (kernel-dispatch-vectoradd), so this section is
# only meaningful when HIP was found there. Guard identically: skip if no HIP.
find_package(hip QUIET)
if(NOT hip_FOUND)
    message(STATUS "counter-collection 7b-1 GPU test: HIP not found; skipping")
    return()
endif()

# A counter tool that ALSO returns its config from the per-dispatch callback, so
# the engine's kernel-dispatch intercept resolves + logs the chosen counters.
add_library(tool-stub-counter-gpu SHARED tool_stub_counter_gpu.cpp)

target_include_directories(
    tool-stub-counter-gpu SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

target_compile_features(tool-stub-counter-gpu PRIVATE cxx_std_17)
target_compile_definitions(tool-stub-counter-gpu PRIVATE __HIP_PLATFORM_AMD__)

# Reuse the real HIP kernel app from tests/kernel-dispatch as the CTest command.
add_test(NAME counter-collection COMMAND kernel-dispatch-vectoradd)

set_tests_properties(
    counter-collection
    PROPERTIES
        ENVIRONMENT
        "LD_PRELOAD=${ROCPROFILER_REGISTER_BUILD}/lib/librocprofiler-register.so;ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub-counter-gpu>"
        # Printed by the TOOL STUB's buffer callback after the engine injected the
        # START/READ/STOP packets around the kernel, read the PMC back on STOP, and
        # emitted a DISPATCH_HEADER + VALUE record into the counter buffer that was
        # delivered to the tool. Matching the TOOL-side line (not the engine log)
        # proves the whole 7b-2b path end to end: injection -> readback -> record
        # emit -> buffered delivery -> tool consume. cmsys regex '.' won't cross
        # newlines, so this single line covers the full chain.
        PASS_REGULAR_EXPRESSION "record SQ_WAVES = [0-9]"
        SKIP_REGULAR_EXPRESSION "kernel-dispatch: no gpu")
