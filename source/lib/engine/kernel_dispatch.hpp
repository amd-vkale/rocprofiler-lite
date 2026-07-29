// Engine-internal declaration for real kernel-dispatch tracing (Step 6b).
//
// This is the second half of the HSA intercept. Step 6a swapped a plain core-API
// slot (hsa_iterate_agents) to trace an ordinary HSA call. Step 6b traces the
// asynchronous work a queue actually runs: every kernel the app dispatches. It
// does this the way the real engine does (source/lib/rocprofiler-sdk/hsa/queue.cpp):
//   1) hijack CoreApiTable::hsa_queue_create_fn so every queue becomes an
//      AMD "intercept" queue (hsa_amd_queue_intercept_create) with profiling on;
//   2) register a packet writer on that queue; for each kernel-dispatch AQL
//      packet the writer attaches OUR completion signal, arms an async handler,
//      and appends a barrier-AND packet that forwards the app's original signal;
//   3) when the kernel finishes, the async handler reads the hardware start/end
//      timestamps (hsa_amd_profiling_get_dispatch_time) and emits a record.
//
// registration.cpp never calls this directly; install_hsa_wrappers (hsa_trace.cpp)
// forwards the same root HsaApiTable* here so the HSA header dependency stays in
// the two HSA translation units only. The argument is a void* for the same reason
// as install_hsa_wrappers: callers need not include the heavy HSA header.

#pragma once

namespace light_engine
{
// Given HSA's live root API table (tables[0]), save the amd_ext + core function
// pointers needed for queue interception and dispatch timing, then overwrite
// CoreApiTable::hsa_queue_create_fn with our wrapper. Safe with a nullptr root,
// null core_/amd_ext_ sub-tables, or undersized sub-tables (size guards skip).
void
install_kernel_dispatch_wrappers(void* hsa_api_table);
}  // namespace light_engine
