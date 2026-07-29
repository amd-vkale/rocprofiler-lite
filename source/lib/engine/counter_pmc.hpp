// Engine-internal PMC (performance-counter) plumbing over the AMD aqlprofile
// library, used by the Step 7b kernel-dispatch intercept. NOT part of the public
// rocprofiler-sdk ABI.
//
// A "pmc session" is the light analog of the real SDK's CounterAQLPacket
// (source/lib/rocprofiler-sdk/hsa/aql_packet.cpp): it maps our catalog counter
// handles to concrete aqlprofile hardware events, allocates the command + output
// buffers aqlprofile needs, and populates the START / READ / STOP AQL packets that
// bracket a kernel dispatch. Step 7b-2a builds and immediately tears a session
// down (no queue injection); Step 7b-2b keeps it alive to inject the packets and
// read the counters back.

#pragma once

#include <cstdint>
#include <vector>

namespace light_engine
{
// Opaque; the full definition (aqlprofile profile + buffers + packets) lives in
// counter_pmc.cpp so this header stays free of the HSA/aqlprofile includes.
struct pmc_session_t;

// Build a PMC session on the GPU agent (an hsa_agent_t handle) for the given
// counter handles (from the counters.cpp catalog). Allocates the aqlprofile
// command/output buffers and populates the start/read/stop AQL packets (headers
// already stamped: START=vendor-specific, READ/STOP=vendor-specific+barrier).
// Returns nullptr if aqlprofile is unusable, no counter maps to a hardware event,
// or an allocation/populate step fails. The caller owns the returned session.
pmc_session_t*
pmc_session_create(uint64_t gpu_agent_handle, const std::vector<uint64_t>& counter_handles);

// Release the session's aqlprofile buffers and the session object.
void
pmc_session_destroy(pmc_session_t* session);

// Hand back pointers to the three populated 64-byte AQL packets that bracket a
// dispatch. Each points to an hsa_ext_amd_aql_pm4_packet_t (64 bytes) owned by
// the session; the caller copies them into its queue and (for STOP) stamps a
// completion signal. Pointers stay valid until pmc_session_destroy.
void
pmc_session_packets(const pmc_session_t* session,
                    const void**         start,
                    const void**         read,
                    const void**         stop);

// One counter's collected value, keyed by the catalog counter handle.
struct pmc_value_t
{
    uint64_t counter_handle = 0;
    uint64_t value          = 0;
};

// Read the counters back from the session's output buffer (call after the STOP
// packet has completed on the GPU). Wraps hsa_ven_amd_aqlprofile_iterate_data and
// reverse-maps each hardware event to its catalog counter handle.
std::vector<pmc_value_t>
pmc_session_read(const pmc_session_t* session);
}  // namespace light_engine
