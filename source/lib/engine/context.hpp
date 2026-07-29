// Engine-internal declarations (NOT part of the public rocprofiler-sdk ABI).
//
// Step 3 gives a context the ability to remember which tracing services a tool
// asked for. This header exposes just enough of that bookkeeping for a later
// step (Step 4, the HIP table swap) to answer "which started context wants a
// callback for this domain?" without reaching into context.cpp internals.

#pragma once

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/fwd.h>

#include <cstdint>
#include <vector>

namespace light_engine
{
// Light analog of the real callback_tracing_service's per-kind {callback, data}
// record (rocprofiler-sdk context/context.hpp:54-67). One of these is stored per
// configured domain on a context.
struct callback_service_t
{
    rocprofiler_callback_tracing_kind_t kind          = ROCPROFILER_CALLBACK_TRACING_NONE;
    rocprofiler_callback_tracing_cb_t   callback      = nullptr;
    void*                               callback_data = nullptr;
    std::vector<uint32_t>               operations    = {};  // empty => trace all ops
};

// The Step 3 -> Step 4 bridge. Returns the callback service for the first STARTED
// context that has one configured for the given domain, or nullptr if none. The
// light engine returns a single match; the real engine fans out to every active
// context. Not yet called (Step 4 wires the HIP intercept through it).
const callback_service_t*
find_active_callback_service(rocprofiler_callback_tracing_kind_t kind);

// Step 5 buffered analog of callback_service_t. Unlike a callback service, a
// buffered service carries no callback itself: it only names the buffer (by
// handle) that records for this domain are appended to. The callback lives on the
// buffer (rocprofiler_create_buffer), matching buffer_tracing.h:604-609 where the
// configure call's last argument is a rocprofiler_buffer_id_t, not a function.
struct buffered_service_t
{
    rocprofiler_buffer_tracing_kind_t kind          = ROCPROFILER_BUFFER_TRACING_NONE;
    uint64_t                          buffer_handle = 0;
    std::vector<uint32_t>             operations    = {};  // empty => trace all ops
};

// The Step 5 bridge, mirroring find_active_callback_service but for buffered
// services: the first STARTED context with a buffered service for this domain, or
// nullptr. The HIP intercept uses it to decide whether to emit a buffered record.
const buffered_service_t*
find_active_buffered_service(rocprofiler_buffer_tracing_kind_t kind);

// Generic function-pointer alias used to stash the tool's dispatch-counting
// callback without dragging dispatch_counting_service.h (and, transitively,
// <hsa/hsa.h>) into every TU that includes context.hpp. Casting a function
// pointer through another function-pointer type is well defined; the counter
// path casts it back to rocprofiler_dispatch_counting_service_cb_t before use.
using dispatch_counting_cb_fn_t = void (*)();

// Step 7 dispatch-counting analog of buffered_service_t. A dispatch-counting
// service has no "kind": there is at most one per context. It names the buffer
// counter records land in and carries the tool's per-dispatch config-selection
// callback (dispatch_counting_service.h:133-139). The Step 7b kernel-dispatch
// intercept uses it to decide whether to inject counter AQL packets and, if so,
// which counters to collect (via the callback's returned config).
struct dispatch_counting_service_t
{
    uint64_t                  buffer_handle = 0;
    dispatch_counting_cb_fn_t callback      = nullptr;  // real: rocprofiler_dispatch_counting_service_cb_t
    void*                     callback_data = nullptr;
};

// The Step 7 bridge: the dispatch-counting service of the first STARTED context
// that configured one, or nullptr. Mirrors find_active_buffered_service.
const dispatch_counting_service_t*
find_active_dispatch_counting_service();
}  // namespace light_engine
