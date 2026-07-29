// Engine-internal declaration for the HSA dispatch-table swap (Step 6a).
//
// registration.cpp calls this once, from rocprofiler_set_api_table, when the HSA
// runtime hands us its API table with name=="hsa". The parameter is a void* so
// registration.cpp need not pull in the heavy HSA header — the cast to
// HsaApiTable* happens inside hsa_trace.cpp, the one TU that owns the HSA
// dependency (mirroring how the real engine isolates HSA under
// source/lib/rocprofiler-sdk/hsa/).

#pragma once

namespace light_engine
{
// Given HSA's live root API table (as passed in tables[0]), reach into its core_
// sub-table, save the original hsa_iterate_agents function pointer, and overwrite
// the slot with our wrapper. Safe to call with a nullptr root, a null core_
// sub-table, or an undersized core_ table (the size guard skips the field).
void
install_hsa_wrappers(void* hsa_api_table);
}  // namespace light_engine
