find_package(hip QUIET)
if(NOT hip_FOUND)
    message(STATUS "range-replay test: HIP not found; skipping")
    return()
endif()

enable_language(HIP)
add_executable(range-replay-accumulate accumulate.cpp)
set_source_files_properties(accumulate.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(range-replay-accumulate PRIVATE hip::host rocprofiler-sdk-engine)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME range-replay-tool COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/run_and_validate.py
    $<TARGET_FILE:range-replay-accumulate>
    ${CMAKE_CURRENT_BINARY_DIR}/range-replay-tool-out/range_replay.csv)
set_tests_properties(
    range-replay-tool PROPERTIES
    ENVIRONMENT
    "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:rocprofiler-sdk-engine>:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH};LD_PRELOAD=${ROCPROFILER_REGISTER_LIBRARY};ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:rocprofiler-lite>;ROCPROFILER_LITE_MODE=range-replay;ROCPROFILER_LITE_COUNTERS=SQ_WAVES,GRBM_COUNT,SQ_WAVES;ROCPROFILER_LITE_OUTPUT=${CMAKE_CURRENT_BINARY_DIR}/range-replay-tool-out"
    PASS_REGULAR_EXPRESSION "range-replay: CSV verified rows=6"
    FAIL_REGULAR_EXPRESSION "range-replay: FAILED"
    SKIP_REGULAR_EXPRESSION "range-replay: no gpu")
