// Engine-internal declaration for the HIP dispatch-table swap (Step 4).
//
// registration.cpp calls this once, from rocprofiler_set_api_table, when a HIP
// runtime hands us its API table. The parameter is a void* so registration.cpp
// need not pull in the heavy HIP header — the cast to HipDispatchTable* happens
// inside hip_trace.cpp, the one TU that owns the HIP dependency (mirroring how
// the real engine isolates HIP under source/lib/rocprofiler-sdk/hip/).

#pragma once

namespace light_engine
{
// Given HIP's live dispatch table (as passed in tables[0]), save the original
// hipGetDevice function pointer and overwrite the slot with our wrapper. Safe to
// call with a nullptr or an undersized table (the size guard skips the field).
void
install_hip_wrappers(void* hip_dispatch_table);
}  // namespace light_engine
