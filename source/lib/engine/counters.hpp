// Engine-internal accessors for the Step 7a counter catalog (counters.cpp), used
// by the Step 7b kernel-dispatch intercept. NOT part of the public rocprofiler-sdk
// ABI: these expose just enough of the translation-unit-local config registry so
// kernel_dispatch.cpp can turn a tool-selected config handle into the concrete
// counters to program for a dispatch — without pulling in the public counter
// headers or reaching into counters.cpp internals.

#pragma once

#include <cstdint>
#include <vector>

namespace light_engine
{
// The one synthetic GPU agent's rocprofiler handle (see counters.cpp). The
// dispatch intercept stamps this into dispatch_info.agent_id so the tool's config
// map (keyed on agent handle) resolves for the single-GPU demo.
constexpr uint64_t k_synthetic_agent_handle = 1;

// A copy of the counter ids bundled into a created config (empty if the handle is
// unknown). Returned by value: the registry is mutex-guarded and may rehash on a
// concurrent create, so a copy under the lock is safer than a dangling pointer.
std::vector<uint64_t>
config_counter_ids(uint64_t config_handle);

// Human-readable name for a counter handle from the synthetic catalog, or nullptr
// if the handle is not one we offer.
const char*
counter_name(uint64_t counter_handle);
}  // namespace light_engine
