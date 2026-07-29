# Step 6b verification: a REAL HIP kernel dispatch, end to end on a real GPU.
# vectoradd launches one kernel; the engine hijacks hsa_queue_create so the queue
# becomes an AMD intercept queue, attaches its own completion signal to the AQL
# dispatch packet, times the kernel (hsa_amd_profiling_get_dispatch_time), and
# emits a buffered + callback KERNEL_DISPATCH record. The tool stub prints one
# recognizable line per record.
#
# Unlike every earlier test (which used a FAKE driver + the real register .so),
# this one needs a real GPU and the HIP compiler, so it is doubly guarded:
#   - configure time: if HIP isn't found we skip building the test entirely;
#   - run time: vectoradd prints "no gpu" when no device is visible and CTest's
#     SKIP_REGULAR_EXPRESSION turns that into a skip, not a failure.

find_package(hip QUIET)
if(NOT hip_FOUND)
    message(STATUS "kernel-dispatch test: HIP not found; skipping")
    return()
endif()

# Compile the kernel with the HIP toolchain (device code needs hipcc/clang).
enable_language(HIP)

add_executable(kernel-dispatch-vectoradd vectoradd.cpp)
set_source_files_properties(vectoradd.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(kernel-dispatch-vectoradd PRIVATE hip::host)

# The buffered + callback KERNEL_DISPATCH tool.
add_library(tool-stub-kernel-dispatch SHARED tool_stub_kernel_dispatch.cpp)

target_include_directories(
    tool-stub-kernel-dispatch SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

# rocprofiler.h transitively pulls in hip/api_args.h, which needs the platform.
target_compile_definitions(tool-stub-kernel-dispatch PRIVATE __HIP_PLATFORM_AMD__)

add_test(NAME kernel-dispatch COMMAND kernel-dispatch-vectoradd)

# The real ROCm HSA runtime performs the register handshake. We LD_PRELOAD OUR
# rocprofiler-register build so it (not the system copy) mediates the handoff, and
# point it at our engine + tool exactly as the fake-driver tests do. FORCE_LOAD
# makes register load the engine even though the runtime version differs.
set_tests_properties(
    kernel-dispatch
    PROPERTIES
        ENVIRONMENT
        "LD_PRELOAD=${ROCPROFILER_REGISTER_BUILD}/lib/librocprofiler-register.so;ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub-kernel-dispatch>"
        # op=2 is ROCPROFILER_KERNEL_DISPATCH_COMPLETE and ok=1 means a real
        # start<=end window came back from get_dispatch_time -> the full intercept
        # + completion-signal + timing path fired for a real GPU kernel.
        PASS_REGULAR_EXPRESSION "kernel_dispatch op=2 ok=1"
        SKIP_REGULAR_EXPRESSION "kernel-dispatch: no gpu")
