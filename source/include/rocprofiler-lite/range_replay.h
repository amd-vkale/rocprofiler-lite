#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__)
#    define ROCPROFILER_LITE_API __attribute__((visibility("default")))
#else
#    define ROCPROFILER_LITE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum rocprofiler_lite_range_status_t
{
    ROCPROFILER_LITE_RANGE_SUCCESS = 0,
    ROCPROFILER_LITE_RANGE_INVALID_ARGUMENT,
    ROCPROFILER_LITE_RANGE_NESTED,
    ROCPROFILER_LITE_RANGE_SNAPSHOT_FAILED,
    ROCPROFILER_LITE_RANGE_MULTIPLE_QUEUES,
    ROCPROFILER_LITE_RANGE_BODY_FAILED,
    ROCPROFILER_LITE_RANGE_FENCE_FAILED,
    ROCPROFILER_LITE_RANGE_ALLOCATION_CHANGED
} rocprofiler_lite_range_status_t;

typedef struct rocprofiler_lite_host_region_t
{
    void* address;
    size_t size;
} rocprofiler_lite_host_region_t;

typedef int (*rocprofiler_lite_range_body_t)(uint64_t pass, void* user_data);
typedef int (*rocprofiler_lite_range_fence_t)(void* user_data);

typedef struct rocprofiler_lite_range_options_t
{
    uint64_t range_id;
    uint64_t passes; /* 0 uses the tool's configured counter-pass count, otherwise explicit. */
    rocprofiler_lite_range_body_t body;
    rocprofiler_lite_range_fence_t fence; /* Must finish all GPU work; 0 means success. */
    void* user_data;
    const rocprofiler_lite_host_region_t* host_regions;
    size_t host_region_count;
} rocprofiler_lite_range_options_t;

/* Re-run application code, restoring tracked device bytes and explicit host regions
 * between passes, never after the last pass. No packet capture or nonlocal jumps.
 * Single submission thread, at most one queue, no allocations/frees inside the body.
 * The fence must not submit more GPU work, allocate/free, or rely on another thread's
 * future submission. Its wait policy belongs to the application.
 * Invalid arguments/nesting run nothing. Snapshot/multi-queue decline runs one body
 * when detected before execution. Other errors stop at the completed pass.
 * Failed restore is fatal. C++ body exceptions propagate without restoring.
 */
ROCPROFILER_LITE_API rocprofiler_lite_range_status_t
rocprofiler_lite_range_replay_host_run(const rocprofiler_lite_range_options_t* options);

/* Tool setup only, before any application submissions. */
ROCPROFILER_LITE_API void
rocprofiler_lite_range_replay_set_pass_count(uint64_t passes);

/* Tool dispatch callback: returns 1 only inside a range's body/final fence.
 * The ordinal is 1-based within each pass, independent of global dispatch ids.
 */
ROCPROFILER_LITE_API int
rocprofiler_lite_range_replay_current(uint64_t* range_id, uint64_t* pass, uint64_t* ordinal);

#ifdef __cplusplus
}
#endif
