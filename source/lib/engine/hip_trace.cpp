// light rocprofiler-sdk ENGINE — Step 4: HIP dispatch-table swap + wrapper.
//
// The real engine (rocprofiler-sdk source/lib/rocprofiler-sdk/hip/hip.cpp) walks
// HIP's whole HipDispatchTable, saves every original function pointer, and (for
// ops any context wants) overwrites each slot with a template-generated wrapper
// that fires ENTER/EXIT callbacks around the original. We shrink that to ONE op,
// hipGetDevice, written out by hand so the mechanism is visible:
//   1) size-guarded save of the original slot          (cf. hip.cpp:490-528,:501)
//   2) overwrite the slot with our wrapper             (cf. hip.cpp:530-562,:558)
//   3) wrapper: ENTER cb -> original -> EXIT cb         (cf. hip.cpp:187-300)
// The wrapper is the first real caller of find_active_callback_service (Step 3).

#include "hip_trace.hpp"

#include "buffer.hpp"
#include "context.hpp"

#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/hip/runtime_api_id.h>

// HipDispatchTable lives in hip_api_trace.hpp, but that header references the
// versioned ABI-compat structs (hipDeviceProp_tR0000, from hip_deprecated.h) and
// the GL-interop enums/handles (hipGLDeviceList/GLuint, from amd_hip_gl_interop.h)
// WITHOUT pulling them in itself. find_package(hip)'s imported target papers over
// this in the real SDK build; consuming the headers directly, we must include the
// prerequisites first, in this order, or the typedef block fails to compile.
#include <hip/hip_runtime.h>
#include <hip/hip_deprecated.h>
#include <hip/amd_detail/amd_hip_gl_interop.h>
#include <hip/amd_detail/hip_api_trace.hpp>

#include <sys/syscall.h>
#include <unistd.h>

#include <cstddef>
#include <cstdio>
#include <ctime>

namespace light_engine
{
namespace
{
// The original hipGetDevice, stashed before we overwrite HIP's slot. All calls
// the wrapper forwards go here.
t_hipGetDevice saved_hipGetDevice = nullptr;

// Monotonic nanosecond clock for buffered-record timestamps (light analog of the
// engine's timestamp service, hip.cpp:271-286).
rocprofiler_timestamp_t
timestamp_ns()
{
    auto ts = timespec{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<rocprofiler_timestamp_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<rocprofiler_timestamp_t>(ts.tv_nsec);
}

// Signature must match t_hipGetDevice exactly: hipError_t(*)(int*).
hipError_t
hipGetDevice_wrapper(int* deviceId)
{
    // Two independent sinks may want this op: a synchronous callback service
    // (Step 3/4) and/or a buffered service (Step 5). The real functor checks for
    // both and services whichever are configured (hip.cpp:255-329).
    const auto* cb_svc = find_active_callback_service(ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API);
    const auto* buf_svc = find_active_buffered_service(ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API);

    const auto has_cb  = (cb_svc != nullptr && cb_svc->callback != nullptr);
    const auto has_buf = (buf_svc != nullptr);

    // Fast path: nobody tracing HIP -> call original with zero overhead
    // (mirrors hip.cpp:225-232).
    if(!has_cb && !has_buf) return saved_hipGetDevice(deviceId);

    // Callback ENTER (synchronous, before the real call).
    auto record      = rocprofiler_callback_tracing_record_t{};
    record.kind      = ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API;
    record.operation = ROCPROFILER_HIP_RUNTIME_API_ID_hipGetDevice;
    // user_data is a per-call scratch slot the tool carries from ENTER to EXIT.
    // The callback typedef marks it NONNULL(2), so it must never be null.
    auto user_data = rocprofiler_user_data_t{};
    if(has_cb)
    {
        record.phase = ROCPROFILER_CALLBACK_PHASE_ENTER;
        cb_svc->callback(record, &user_data, cb_svc->callback_data);
    }

    // Time the real function so the buffered record can report a duration.
    const auto start = timestamp_ns();
    auto       ret   = saved_hipGetDevice(deviceId);
    const auto end   = timestamp_ns();

    // Callback EXIT (synchronous, after the real call).
    if(has_cb)
    {
        record.phase = ROCPROFILER_CALLBACK_PHASE_EXIT;
        cb_svc->callback(record, &user_data, cb_svc->callback_data);
    }

    // Buffered path: build one POD record and append it. Delivery to the tool is
    // deferred to flush/watermark inside buffer_emit (cf. hip.cpp:302-329).
    if(has_buf)
    {
        auto brec            = rocprofiler_buffer_tracing_hip_api_record_t{};
        brec.size            = sizeof(brec);
        brec.kind            = ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API;
        brec.operation       = ROCPROFILER_HIP_RUNTIME_API_ID_hipGetDevice;
        brec.start_timestamp = start;
        brec.end_timestamp   = end;
        brec.thread_id       = static_cast<rocprofiler_thread_id_t>(syscall(SYS_gettid));
        // correlation_id left zero: no correlation service in the light engine.
        buffer_emit(buf_svc->buffer_handle,
                    ROCPROFILER_BUFFER_CATEGORY_TRACING,
                    ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API,
                    &brec,
                    sizeof(brec));
    }

    return ret;
}
}  // namespace

void
install_hip_wrappers(void* hip_dispatch_table)
{
    if(hip_dispatch_table == nullptr) return;

    auto* table = static_cast<HipDispatchTable*>(hip_dispatch_table);

    // ABI-forward-compat guard: only touch the slot if the incoming table is
    // actually large enough to contain it (mirrors hip.cpp:501's offset>=size).
    if(offsetof(HipDispatchTable, hipGetDevice_fn) >= table->size)
    {
        fprintf(stderr, "[engine] hip table too small for hipGetDevice; skipping\n");
        return;
    }

    saved_hipGetDevice     = table->hipGetDevice_fn;   // save original
    table->hipGetDevice_fn = &hipGetDevice_wrapper;    // overwrite slot
    fprintf(stderr, "[engine] installed hipGetDevice wrapper (orig=%p)\n",
            reinterpret_cast<void*>(saved_hipGetDevice));
}
}  // namespace light_engine

extern "C" {
// Public SDK entrypoint a tool uses to turn a buffered HIP-API record's numeric
// operation id into a human name for its output (see the tool's op_name()). The
// real SDK returns a name for every HIP op from a generated table; the light
// engine wraps exactly one op (hipGetDevice), so that is the only id with a name.
// Any other op yields OPERATION_NOT_FOUND and the tool falls back to "op_<n>";
// a non-HIP domain yields KIND_NOT_FOUND. Exported via rocprofiler_EXPORTS.
rocprofiler_status_t
rocprofiler_query_buffer_tracing_kind_operation_name(rocprofiler_buffer_tracing_kind_t kind,
                                                     rocprofiler_tracing_operation_t   operation,
                                                     const char**                      name,
                                                     uint64_t*                         name_len)
{
    if(kind != ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API)
        return ROCPROFILER_STATUS_ERROR_KIND_NOT_FOUND;
    if(operation != ROCPROFILER_HIP_RUNTIME_API_ID_hipGetDevice)
        return ROCPROFILER_STATUS_ERROR_OPERATION_NOT_FOUND;

    static const char k_op_name[] = "hipGetDevice";
    if(name != nullptr) *name = k_op_name;
    if(name_len != nullptr) *name_len = sizeof(k_op_name) - 1;
    return ROCPROFILER_STATUS_SUCCESS;
}
}  // extern "C"
