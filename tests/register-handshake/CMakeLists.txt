# Driver that links the REAL rocprofiler-register library to exercise the
# register -> engine handshake against our light librocprofiler-sdk.so.
add_executable(register-handshake-driver driver.cpp)

# real register headers: source tree (rocprofiler-register.h) + build tree
# (generated version.h)
target_include_directories(
    register-handshake-driver SYSTEM
    PRIVATE ${ROCPROFILER_REGISTER_ROOT}/source/include
            ${ROCPROFILER_REGISTER_BUILD}/source/include)

# link the real register .so by full path
target_link_libraries(
    register-handshake-driver
    PRIVATE ${ROCPROFILER_REGISTER_BUILD}/lib/librocprofiler-register.so)
