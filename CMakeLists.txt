cmake_minimum_required(VERSION 3.21)
project(rocprofiler-lite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Point these at your rocprofiler-sdk source + build trees.
# We consume the SDK headers directly and link librocprofiler-sdk.so by path,
# deliberately avoiding the exported find_package target (whose build-tree
# INTERFACE deps reference internal *-nolink stub libraries).
set(ROCPROFILER_SDK_ROOT
    "/dockerx/workarea/rocm-systems/projects/rocprofiler-sdk"
    CACHE PATH "rocprofiler-sdk source tree")
set(ROCPROFILER_SDK_BUILD
    "${ROCPROFILER_SDK_ROOT}/build-sdk"
    CACHE PATH "rocprofiler-sdk build tree")

# ROCm install providing hsa/ and hsakmt/ headers that the SDK source headers
# (agent.h and everything that includes it) pull in.
set(ROCM_PATH
    "/opt/rocm"
    CACHE PATH "ROCm installation prefix")

# rocprofiler-register source + build trees. The light engine is discovered and
# called by the real register library; the Step 1 handshake driver links it.
set(ROCPROFILER_REGISTER_ROOT
    "/dockerx/workarea/rocm-systems/projects/rocprofiler-register"
    CACHE PATH "rocprofiler-register source tree")
set(ROCPROFILER_REGISTER_BUILD
    "${ROCPROFILER_REGISTER_ROOT}/build"
    CACHE PATH "rocprofiler-register build tree")

option(ROCPROFILER_BUILD_TESTS "Build tests/drivers" OFF)

# the light rocprofiler-sdk engine (librocprofiler-sdk.so). Added FIRST so its
# target (rocprofiler-sdk-engine) exists when the tool below links against it.
add_subdirectory(source/lib/engine)

# the tool/client library (rocprofiler-lite), linked against our engine above
add_subdirectory(source/lib)

if(ROCPROFILER_BUILD_TESTS)
    enable_testing()
    # register-handshake must come first: configure-handshake reuses its driver
    # target (register-handshake-driver) as the CTest command.
    add_subdirectory(tests/register-handshake)
    add_subdirectory(tests/configure-handshake)
    add_subdirectory(tests/hip-trace)
    # hip-buffered-trace reuses hip-trace-driver as its CTest command, so it must
    # come after tests/hip-trace where that target is defined.
    add_subdirectory(tests/hip-buffered-trace)
    add_subdirectory(tests/hsa-trace)
    # hsa-buffered-trace reuses hsa-trace-driver as its CTest command, so it must
    # come after tests/hsa-trace where that target is defined.
    add_subdirectory(tests/hsa-buffered-trace)
    # kernel-dispatch is the first REAL-GPU test: it self-guards on HIP being
    # found at configure time (returns early otherwise) and on a device being
    # present at run time (CTest SKIP), so it is always safe to add here.
    add_subdirectory(tests/kernel-dispatch)
    # counter-collection-setup (Step 7a) drives the engine's counter surface with
    # a synthetic agent via the fake register-handshake-driver, so it needs no
    # GPU and reuses that driver target (defined in tests/register-handshake).
    add_subdirectory(tests/counter-collection)
endif()
