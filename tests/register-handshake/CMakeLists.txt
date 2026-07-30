# Driver that links the REAL rocprofiler-register library to exercise the
# register -> engine handshake against our light librocprofiler-sdk.so.
add_executable(register-handshake-driver driver.cpp)

# real register headers, from the installed ROCm (rocprofiler-register.h +
# generated version.h both ship under ${ROCM_PATH}/include).
target_include_directories(register-handshake-driver SYSTEM
                           PRIVATE ${ROCM_PATH}/include)

# link the installed register .so (resolved once in the top-level CMakeLists).
target_link_libraries(register-handshake-driver
                      PRIVATE ${ROCPROFILER_REGISTER_LIBRARY})
