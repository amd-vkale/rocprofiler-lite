# Step 2 verification: prove the engine discovers a tool, calls its
# rocprofiler_configure, and drives its initialize — which in turn calls the
# five public SDK symbols the engine now exports (context.cpp).
#
# We reuse the Step 1 register-handshake-driver (a fake HIP runtime) to trigger
# the register -> engine handshake; the engine's set_api_table then bootstraps
# the tool. The tool here is a stand-in (tool_stub.cpp), not the real
# rocprofiler-lite tool.

# The stand-in tool: a shared library exporting rocprofiler_configure. Its
# references to rocprofiler_create_context/... are left undefined and resolved at
# runtime against the engine (loaded RTLD_GLOBAL by rocprofiler-register).
add_library(tool-stub SHARED tool_stub.cpp)

target_include_directories(
    tool-stub SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

target_compile_features(tool-stub PRIVATE cxx_std_17)

# rocprofiler.h transitively pulls in hip/api_args.h, which needs the platform macro.
target_compile_definitions(tool-stub PRIVATE __HIP_PLATFORM_AMD__)

# Register a CTest that runs the (already-defined) register-handshake-driver with
# the engine as the register library and the stub as the tool library.
add_test(NAME configure-handshake COMMAND register-handshake-driver)

set_tests_properties(
    configure-handshake
    PROPERTIES
        ENVIRONMENT
        "ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub>"
        # The dup line is only reached if the first configure succeeded
        # (tool_init returns early otherwise), and only prints
        # SERVICE_ALREADY_CONFIGURED if the service was actually stored. cmsys
        # regex '.' does not cross newlines, so we assert this single line.
        PASS_REGULAR_EXPRESSION
        "configure_cb\\(dup\\) -> ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED")
