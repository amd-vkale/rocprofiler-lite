// light rocprofiler-sdk ENGINE — Step 6b: real kernel-dispatch tracing.
//
// Unlike Step 6a (a synchronous slot swap around one HSA call), a kernel dispatch
// is ASYNCHRONOUS: hsa_queue_create hands the app a queue, the app writes AQL
// kernel-dispatch packets into it, and the GPU runs them later. To time them we
// mirror the real engine (source/lib/rocprofiler-sdk/hsa/queue.cpp):
//
//   install: swap CoreApiTable::hsa_queue_create_fn -> hsa_queue_create_wrapper.
//   create : the wrapper builds an AMD "intercept" queue instead of a plain one
//            (hsa_amd_queue_intercept_create, queue.cpp:786), turns on per-dispatch
//            profiling (hsa_amd_profiling_set_profiler_enabled, queue.cpp:796) and
//            registers packet_writer on it (hsa_amd_queue_intercept_register,:837).
//   submit : for every kernel-dispatch packet the app enqueues, packet_writer
//            (hsa_amd_queue_intercept_handler) swaps in OUR completion signal
//            (queue.cpp:521), arms an async handler on it (queue.cpp:936) and
//            appends a barrier-AND packet that completes the app's ORIGINAL signal
//            so the application still sees its kernel finish (queue.cpp:290-299).
//   finish : the GPU decrements our signal; HSA's own event thread calls
//            on_dispatch_complete, which reads the hardware timestamps
//            (hsa_amd_profiling_get_dispatch_time, profiling_time.cpp:50) and emits
//            a buffered and/or callback KERNEL_DISPATCH record.
//
// HIP rides on HSA: a HIP kernel launch ultimately calls hsa_queue_create and
// pushes AQL dispatch packets, so hijacking the HSA slot alone traces HIP kernels
// with no HIP-side hooks.
//
// Deliberate simplifications vs. the real engine (all safe for a single-GPU demo):
//   - one global set of saved fn pointers (real: per-instance table copies);
//   - a fresh completion signal per dispatch that we intentionally LEAK (real:
//     a recycled signal pool). Leaking avoids racing the packet processor, which
//     may still be reading the signal as a barrier dependency when the kernel
//     completes; a pool with reference counting is the real fix;
//   - dispatch_info carries only what the AQL packet already holds (sizes); the
//     agent_id/queue_id/kernel_id/correlation_id need caches we omit and stay 0;
//   - queues are never torn down here, so the per-queue context is never freed.

#include "kernel_dispatch.hpp"

#include "buffer.hpp"
#include "context.hpp"
#include "counter_pmc.hpp"
#include "counters.hpp"

#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/fwd.h>

// Same AMD_INTERNAL_BUILD dance as hsa_trace.cpp: it flips hsa_api_trace.h onto the
// flat ext-header names that actually ship in /opt/rocm/include/hsa. Pulling in
// hsa_api_trace.h transitively brings hsa.h (AQL packets) and hsa_ext_amd.h
// (intercept + profiling entrypoints).
#ifndef AMD_INTERNAL_BUILD
#    define AMD_INTERNAL_BUILD 1
#    define LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD 1
#endif
#include <hsa/hsa_api_trace.h>
#ifdef LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD
#    undef AMD_INTERNAL_BUILD
#    undef LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD
#endif

#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace light_engine
{
namespace
{
// Saved originals. Using decltype on the TABLE MEMBERS keeps each pointer's type
// exactly in lockstep with the ABI, regardless of how the header spells the
// underlying function/typedef.
decltype(CoreApiTable::hsa_queue_create_fn)  saved_hsa_queue_create  = nullptr;
decltype(CoreApiTable::hsa_signal_create_fn) saved_hsa_signal_create = nullptr;

decltype(AmdExtTable::hsa_amd_queue_intercept_create_fn)   saved_intercept_create   = nullptr;
decltype(AmdExtTable::hsa_amd_queue_intercept_register_fn) saved_intercept_register = nullptr;
decltype(AmdExtTable::hsa_amd_profiling_set_profiler_enabled_fn) saved_set_profiler_enabled =
    nullptr;
decltype(AmdExtTable::hsa_amd_profiling_get_dispatch_time_fn) saved_get_dispatch_time = nullptr;
decltype(AmdExtTable::hsa_amd_signal_async_handler_fn)        saved_async_handler     = nullptr;

// Monotonic per-process dispatch counter -> rocprofiler_kernel_dispatch_info_t.dispatch_id.
std::atomic<uint64_t> g_dispatch_counter{0};

// Per-queue state handed to packet_writer as its user data: the agent is needed to
// resolve dispatch timing (hsa_amd_profiling_get_dispatch_time takes the agent).
struct queue_ctx_t
{
    hsa_agent_t agent = {};
};

// Per-dispatch state carried from packet_writer to the async completion handler.
struct dispatch_pending_t
{
    hsa_agent_t                        agent     = {};
    hsa_signal_t                       signal    = {};  // our (leaked) completion signal
    rocprofiler_thread_id_t            thread_id = 0;    // thread that launched the kernel
    rocprofiler_kernel_dispatch_info_t info      = {};
};

// Per-dispatch counter state: the live aqlprofile session whose STOP packet drives
// `signal`. When the signal fires the counters are in the session's output buffer,
// ready to read back (Step 7b-2b). buffer_handle + info are captured at inject time
// so the completion handler can emit the buffered counter records (7b-2b-2) without
// re-querying the (possibly-changed) service.
struct counter_pending_t
{
    pmc_session_t*                     pmc           = nullptr;
    hsa_signal_t                       signal        = {};  // our (leaked) STOP completion signal
    uint64_t                           buffer_handle = 0;   // counter buffer to emit into
    rocprofiler_kernel_dispatch_info_t info          = {};  // dispatch_id + agent_id for records
};

// A raw 64-byte AQL packet slot. Kernel-dispatch and barrier-AND packets are both
// exactly 64 bytes; over-aligning to 64 lets us reinterpret slots as either type
// without tripping the alignment their uint64_t members require.
struct alignas(64) aql_packet_t
{
    uint8_t bytes[64];
};

// Is any STARTED context asking for KERNEL_DISPATCH records (buffered or callback)?
bool
kernel_dispatch_wants_tracing()
{
    const auto* buf = find_active_buffered_service(ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH);
    const auto* cb  = find_active_callback_service(ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH);
    return buf != nullptr || (cb != nullptr && cb->callback != nullptr);
}

// Does the queue need to become an intercept queue? True if anyone wants
// KERNEL_DISPATCH records OR counter collection (which also rides on the packet
// writer). Decided at hsa_queue_create time; tools start their context in
// tool_init, before the app creates queues, so the answer is already stable.
bool
kernel_dispatch_needs_intercept()
{
    return kernel_dispatch_wants_tracing() || find_active_dispatch_counting_service() != nullptr;
}

// HSA event-thread callback: the GPU has decremented our signal to 0, so the
// kernel is done. Read its hardware start/end and emit the record(s). Returning
// false unregisters this one-shot handler.
bool
on_dispatch_complete(hsa_signal_value_t /*value*/, void* arg)
{
    auto* pending = static_cast<dispatch_pending_t*>(arg);

    auto t = hsa_amd_profiling_dispatch_time_t{};
    if(saved_get_dispatch_time != nullptr)
        saved_get_dispatch_time(pending->agent, pending->signal, &t);

    // Buffered sink: one POD record appended to the tool's buffer (delivered on
    // flush/watermark). operation is always COMPLETE — there is no real "enter"
    // wrapper around an individual async dispatch (buffer_tracing.h:335-338).
    const auto* buf_svc = find_active_buffered_service(ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH);
    if(buf_svc != nullptr)
    {
        auto brec            = rocprofiler_buffer_tracing_kernel_dispatch_record_t{};
        brec.size            = sizeof(brec);
        brec.kind            = ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH;
        brec.operation       = ROCPROFILER_KERNEL_DISPATCH_COMPLETE;
        brec.thread_id       = pending->thread_id;
        brec.start_timestamp = t.start;
        brec.end_timestamp   = t.end;
        brec.dispatch_info   = pending->info;
        buffer_emit(buf_svc->buffer_handle,
                    ROCPROFILER_BUFFER_CATEGORY_TRACING,
                    ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH,
                    &brec,
                    sizeof(brec));
    }

    // Callback sink: a kernel dispatch delivers a single phase=NONE callback (the
    // op has no enter/exit), with the timing payload attached.
    const auto* cb_svc = find_active_callback_service(ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH);
    if(cb_svc != nullptr && cb_svc->callback != nullptr)
    {
        auto data            = rocprofiler_callback_tracing_kernel_dispatch_data_t{};
        data.size            = sizeof(data);
        data.start_timestamp = t.start;
        data.end_timestamp   = t.end;
        data.dispatch_info   = pending->info;

        auto record      = rocprofiler_callback_tracing_record_t{};
        record.thread_id = pending->thread_id;
        record.kind      = ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH;
        record.operation = ROCPROFILER_KERNEL_DISPATCH_COMPLETE;
        record.phase     = ROCPROFILER_CALLBACK_PHASE_NONE;
        record.payload   = &data;

        auto user_data = rocprofiler_user_data_t{};
        cb_svc->callback(record, &user_data, cb_svc->callback_data);
    }

    // NOTE: the signal is intentionally leaked (see file header). delete the
    // per-dispatch state though — that one is ours alone and safe to free here.
    delete pending;
    return false;
}

// HSA event-thread callback for a counting dispatch: the STOP packet retired, so
// the PMC values are in the session's output buffer. Read them back, log each
// value, then (7b-2b-2) emit them to the tool's counter buffer as a
// DISPATCH_HEADER record followed by one VALUE record per counter — the exact
// pair the tool's counter_buffer_callback demuxes into CSV rows. One-shot: return
// false to unregister.
bool
on_counter_complete(hsa_signal_value_t /*value*/, void* arg)
{
    auto* pending = static_cast<counter_pending_t*>(arg);
    const auto values = pmc_session_read(pending->pmc);

    for(const auto& v : values)
    {
        const auto* name = counter_name(v.counter_handle);
        fprintf(stderr, "[engine] counter %s = %lu\n", (name != nullptr) ? name : "?", v.value);
    }

    // Emit buffered records so the tool can write them out. The header MUST precede
    // its values in the buffer (dispatch_counting_service.h:57): the tool keys
    // per-dispatch metadata off the header, then attaches each following VALUE to
    // it by dispatch_id.
    if(pending->buffer_handle != 0 && !values.empty())
    {
        auto hrec         = rocprofiler_dispatch_counting_service_record_t{};
        hrec.size         = sizeof(hrec);
        hrec.num_records  = values.size();
        hrec.dispatch_info = pending->info;
        // correlation_id / timestamps stay zero (no correlation service here).
        buffer_emit(pending->buffer_handle,
                    ROCPROFILER_BUFFER_CATEGORY_COUNTERS,
                    ROCPROFILER_COUNTER_RECORD_PROFILE_COUNTING_DISPATCH_HEADER,
                    &hrec,
                    sizeof(hrec));

        for(const auto& v : values)
        {
            auto vrec          = rocprofiler_counter_record_t{};
            // The light engine encodes the counter handle directly as the instance
            // id; the tool decodes it via rocprofiler_query_record_counter_id
            // (counters.cpp:189) back to this handle to label the row.
            vrec.id            = v.counter_handle;
            vrec.counter_value = static_cast<double>(v.value);
            vrec.dispatch_id   = pending->info.dispatch_id;
            vrec.agent_id      = pending->info.agent_id;
            buffer_emit(pending->buffer_handle,
                        ROCPROFILER_BUFFER_CATEGORY_COUNTERS,
                        ROCPROFILER_COUNTER_RECORD_VALUE,
                        &vrec,
                        sizeof(vrec));
        }
    }

    // Session done: free its aqlprofile buffers. The STOP signal is leaked for the
    // same reason the timing path leaks its signal (see file header).
    pmc_session_destroy(pending->pmc);
    delete pending;
    return false;
}

// hsa_amd_queue_intercept_handler: called with the AQL packet(s) the app enqueued.
// We must ultimately hand the (possibly rewritten) packets to writer() so they
// actually reach the hardware queue.
void
packet_writer(const void*                            pkts,
              uint64_t                               pkt_count,
              uint64_t                               /*user_pkt_index*/,
              void*                                  data,
              hsa_amd_queue_intercept_packet_writer  writer)
{
    auto* qctx = static_cast<queue_ctx_t*>(data);

    // Tracing/counter-collection may have stopped after the queue was made:
    // forward untouched unless someone wants KERNEL_DISPATCH records OR counters.
    const auto* cc_svc       = find_active_dispatch_counting_service();
    const bool  want_records = kernel_dispatch_wants_tracing();
    if((!want_records && cc_svc == nullptr) || saved_hsa_signal_create == nullptr)
    {
        writer(pkts, pkt_count);
        return;
    }

    static_assert(sizeof(hsa_kernel_dispatch_packet_t) == sizeof(aql_packet_t), "AQL packet size");
    static_assert(sizeof(hsa_barrier_and_packet_t) == sizeof(aql_packet_t), "barrier packet size");

    const auto* in  = static_cast<const aql_packet_t*>(pkts);
    auto        out = std::vector<aql_packet_t>{};
    out.reserve(pkt_count * 2);  // worst case: a barrier appended after every packet

    for(auto i = uint64_t{0}; i < pkt_count; ++i)
    {
        const auto header = *reinterpret_cast<const uint16_t*>(&in[i]);
        const auto type   = static_cast<uint8_t>((header >> HSA_PACKET_HEADER_TYPE) & 0xFF);
        if(type != HSA_PACKET_TYPE_KERNEL_DISPATCH)
        {
            out.push_back(in[i]);  // forward every non-dispatch packet verbatim
            continue;
        }

        // --- Step 7b counter-collection hook -----------------------------------
        // Ask the tool which counter config to collect for THIS dispatch, resolve
        // + log the chosen counters, then (7b-2b) bracket the kernel with the
        // aqlprofile START / READ / STOP packets and read the values back when the
        // STOP packet's completion signal fires.
        if(cc_svc != nullptr && cc_svc->callback != nullptr)
        {
            auto dd                       = rocprofiler_dispatch_counting_service_data_t{};
            dd.size                       = sizeof(dd);
            dd.dispatch_info.size         = sizeof(dd.dispatch_info);
            dd.dispatch_info.agent_id.handle = k_synthetic_agent_handle;
            dd.dispatch_info.dispatch_id  = g_dispatch_counter.load() + 1;  // peek; timing owns +1

            auto config    = rocprofiler_counter_config_id_t{};
            auto user_data = rocprofiler_user_data_t{};
            // context.hpp stores the callback as a generic fn-ptr to keep the
            // public header out of every includer; cast it back here.
            auto cc_cb =
                reinterpret_cast<rocprofiler_dispatch_counting_service_cb_t>(cc_svc->callback);
            cc_cb(dd, &config, &user_data, cc_svc->callback_data);

            const auto ids = config_counter_ids(config.handle);
            for(const auto id : ids)
            {
                const auto* name = counter_name(id);
                fprintf(stderr,
                        "[engine] counter-collection: dispatch config=%lu counter=%s ok=1\n",
                        config.handle,
                        (name != nullptr) ? name : "?");
            }

            // 7b-2b: build the aqlprofile session, then emit START before the
            // kernel and READ + STOP after it, so the counters bracket exactly this
            // dispatch. A completion signal on STOP fires when the PMCs are latched.
            // (async_handler is required to read back; without it fall through and
            // run the kernel plain.) SIMPLIFICATION: no serializer, so overlapping
            // profiled dispatches would clobber the global PMCs — fine for the
            // single-dispatch demo (same spirit as the leaked-signal note above).
            auto* pmc = (!ids.empty() && saved_async_handler != nullptr)
                            ? pmc_session_create(qctx->agent.handle, ids)
                            : nullptr;
            if(pmc != nullptr)
            {
                auto pmc_signal = hsa_signal_t{};
                if(saved_hsa_signal_create(1, 0, nullptr, &pmc_signal) == HSA_STATUS_SUCCESS)
                {
                    const void* start = nullptr;
                    const void* read  = nullptr;
                    const void* stop  = nullptr;
                    pmc_session_packets(pmc, &start, &read, &stop);

                    // START, kernel, READ, STOP — the STOP slot carries our signal.
                    // completion_signal sits at the same 64-byte-packet offset in
                    // every AQL packet type, so the kernel-dispatch cast reaches it.
                    auto slot = aql_packet_t{};
                    std::memcpy(&slot, start, sizeof(slot));
                    out.push_back(slot);
                    out.push_back(in[i]);  // the kernel itself, unmodified
                    std::memcpy(&slot, read, sizeof(slot));
                    out.push_back(slot);
                    std::memcpy(&slot, stop, sizeof(slot));
                    reinterpret_cast<hsa_kernel_dispatch_packet_t*>(&slot)->completion_signal =
                        pmc_signal;
                    out.push_back(slot);

                    auto* cpending          = new counter_pending_t{};
                    cpending->pmc           = pmc;
                    cpending->signal        = pmc_signal;
                    cpending->buffer_handle = cc_svc->buffer_handle;
                    cpending->info          = dd.dispatch_info;  // dispatch_id + agent_id for records
                    saved_async_handler(
                        pmc_signal, HSA_SIGNAL_CONDITION_LT, 1, &on_counter_complete, cpending);
                    continue;  // this kernel packet is fully handled
                }
                pmc_session_destroy(pmc);  // signal alloc failed; run the kernel plain
            }
        }

        // No counters (or PMC setup failed): forward the kernel, then do Step 6b
        // TIMING only when a KERNEL_DISPATCH record is actually wanted.
        out.push_back(in[i]);
        if(!want_records) continue;

        const auto* kd         = reinterpret_cast<const hsa_kernel_dispatch_packet_t*>(&in[i]);
        const auto  app_signal = kd->completion_signal;

        // Our proxy completion signal: 1 now, GPU drives it to 0 on kernel finish.
        auto prof_signal = hsa_signal_t{};
        if(saved_hsa_signal_create(1, 0, nullptr, &prof_signal) != HSA_STATUS_SUCCESS) continue;

        // Redirect the OUTPUT kernel packet to complete our signal instead.
        reinterpret_cast<hsa_kernel_dispatch_packet_t*>(&out.back())->completion_signal =
            prof_signal;

        auto* pending                    = new dispatch_pending_t{};
        pending->agent                   = qctx->agent;
        pending->signal                  = prof_signal;
        pending->thread_id               = static_cast<rocprofiler_thread_id_t>(syscall(SYS_gettid));
        pending->info.size               = sizeof(pending->info);
        pending->info.dispatch_id        = g_dispatch_counter.fetch_add(1) + 1;
        pending->info.private_segment_size = kd->private_segment_size;
        pending->info.group_segment_size   = kd->group_segment_size;
        pending->info.workgroup_size = rocprofiler_dim3_t{static_cast<uint32_t>(kd->workgroup_size_x),
                                                          static_cast<uint32_t>(kd->workgroup_size_y),
                                                          static_cast<uint32_t>(kd->workgroup_size_z)};
        pending->info.grid_size = rocprofiler_dim3_t{kd->grid_size_x, kd->grid_size_y, kd->grid_size_z};

        // Arm the one-shot completion handler on our signal (fires when it < 1).
        if(saved_async_handler != nullptr)
            saved_async_handler(prof_signal, HSA_SIGNAL_CONDITION_LT, 1, &on_dispatch_complete,
                                pending);

        // Append a barrier-AND that waits on our signal and completes the app's
        // ORIGINAL signal, so the application's own wait still observes the kernel.
        auto barrier   = hsa_barrier_and_packet_t{};
        barrier.header = static_cast<uint16_t>(
            (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
        barrier.dep_signal[0]     = prof_signal;
        barrier.completion_signal = app_signal;

        auto slot = aql_packet_t{};
        std::memcpy(&slot, &barrier, sizeof(barrier));
        out.push_back(slot);
    }

    writer(out.data(), out.size());
}

// Build an intercept queue (instead of a plain one), enable dispatch profiling on
// it, and register our packet writer. Same argument list as hsa_queue_create.
hsa_status_t
create_intercept_queue(hsa_agent_t        agent,
                       uint32_t           size,
                       hsa_queue_type32_t type,
                       void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data),
                       void*         cb_data,
                       uint32_t      private_segment_size,
                       uint32_t      group_segment_size,
                       hsa_queue_t** queue)
{
    auto st = saved_intercept_create(
        agent, size, type, callback, cb_data, private_segment_size, group_segment_size, queue);
    if(st != HSA_STATUS_SUCCESS || queue == nullptr || *queue == nullptr) return st;

    if(saved_set_profiler_enabled != nullptr) saved_set_profiler_enabled(*queue, 1);

    auto* qctx = new queue_ctx_t{agent};  // lives for the program (queues not torn down)
    if(saved_intercept_register != nullptr) saved_intercept_register(*queue, &packet_writer, qctx);

    fprintf(stderr, "[engine] created intercept queue %p (profiling on)\n",
            reinterpret_cast<void*>(*queue));
    return st;
}

// The slot we install over CoreApiTable::hsa_queue_create_fn. Signature must match
// hsa_queue_create (hsa.h:2431).
hsa_status_t
hsa_queue_create_wrapper(hsa_agent_t        agent,
                         uint32_t           size,
                         hsa_queue_type32_t type,
                         void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data),
                         void*         cb_data,
                         uint32_t      private_segment_size,
                         uint32_t      group_segment_size,
                         hsa_queue_t** queue)
{
    // Fast path: if nobody wants kernel-dispatch records OR counters, hand back a
    // plain queue with zero interception overhead. Tools start their context in
    // tool_init, which runs before the app creates queues, so the gate is decided.
    if(!kernel_dispatch_needs_intercept() || saved_intercept_create == nullptr)
        return saved_hsa_queue_create(
            agent, size, type, callback, cb_data, private_segment_size, group_segment_size, queue);

    return create_intercept_queue(
        agent, size, type, callback, cb_data, private_segment_size, group_segment_size, queue);
}
}  // namespace

void
install_kernel_dispatch_wrappers(void* hsa_api_table)
{
    if(hsa_api_table == nullptr) return;

    auto* root = static_cast<HsaApiTable*>(hsa_api_table);
    auto* core = root->core_;
    auto* amd  = root->amd_ext_;
    if(core == nullptr || amd == nullptr)
    {
        fprintf(stderr,
                "[engine] hsa root missing core_/amd_ext_; kernel-dispatch tracing disabled\n");
        return;
    }

    // ABI-forward-compat guard (minor_id carries sizeof(sub-table)): the highest
    // amd_ext field we touch is hsa_amd_queue_intercept_register_fn, so guarding on
    // it covers every earlier amd_ext slot too.
    if(offsetof(AmdExtTable, hsa_amd_queue_intercept_register_fn) >= amd->version.minor_id)
    {
        fprintf(stderr, "[engine] amd_ext table too small for queue-intercept; disabled\n");
        return;
    }
    saved_intercept_create     = amd->hsa_amd_queue_intercept_create_fn;
    saved_intercept_register   = amd->hsa_amd_queue_intercept_register_fn;
    saved_set_profiler_enabled = amd->hsa_amd_profiling_set_profiler_enabled_fn;
    saved_get_dispatch_time    = amd->hsa_amd_profiling_get_dispatch_time_fn;
    saved_async_handler        = amd->hsa_amd_signal_async_handler_fn;

    // Guard on the highest core field we touch (hsa_queue_create_fn is well past
    // hsa_signal_create_fn, so it dominates).
    if(offsetof(CoreApiTable, hsa_queue_create_fn) >= core->version.minor_id)
    {
        fprintf(stderr, "[engine] hsa core table too small for hsa_queue_create; disabled\n");
        return;
    }
    saved_hsa_signal_create   = core->hsa_signal_create_fn;
    saved_hsa_queue_create    = core->hsa_queue_create_fn;
    core->hsa_queue_create_fn = &hsa_queue_create_wrapper;

    fprintf(stderr,
            "[engine] installed hsa_queue_create wrapper (orig=%p) for kernel-dispatch tracing\n",
            reinterpret_cast<void*>(saved_hsa_queue_create));
}
}  // namespace light_engine
