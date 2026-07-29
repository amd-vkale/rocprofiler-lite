// light rocprofiler-sdk ENGINE — Step 5: buffered tracing.
//
// The real engine's buffer (rocprofiler-sdk source/lib/rocprofiler-sdk/buffer.cpp
// + buffer.hpp) is a double-buffered latch: two slots guarded by per-slot atomic
// flags, an atomic write index, a watermark, and a background task-group thread
// that drains the inactive slot and invokes the tool callback off the caller's
// thread (buffer.cpp:133-268, buffer.hpp:45-196). We keep the OBSERVABLE contract
// — create/flush/destroy + batched delivery of rocprofiler_record_header_t** —
// but strip the concurrency so the mechanism is legible. Deliberate divergences:
//   * SYNCHRONOUS flush on the caller's thread; no task group  (real: buffer.cpp:261)
//   * SINGLE std::vector + std::mutex; no double-buffer latch  (real: buffer.hpp:48-53)
//   * DISCARD only: full => ++drop_count, no LOSSLESS retry    (real: buffer.hpp:172-182)
// Correlation ids are left zero (no correlation service; Step 6+).

#include "buffer.hpp"

#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/fwd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <utility>
#include <vector>

namespace
{
// One appended record: its demux tag (category|kind) plus a private copy of the
// payload bytes. The header handed to the tool at flush points at bytes.data().
struct stored_record_t
{
    uint32_t                   category = 0;
    uint32_t                   kind     = 0;
    std::vector<unsigned char> bytes    = {};
};

// Light analog of buffer::instance (buffer.hpp:45-68), minus the latch/threading.
struct buffer_instance_t
{
    uint64_t                        handle        = 0;
    uint64_t                        context_handle = 0;
    size_t                          capacity      = 0;  // soft byte cap; 0 => unbounded
    size_t                          watermark     = 0;  // flush at N records; 0 => every record
    rocprofiler_buffer_policy_t     policy        = ROCPROFILER_BUFFER_POLICY_NONE;
    rocprofiler_buffer_tracing_cb_t callback      = nullptr;
    void*                           callback_data = nullptr;
    uint64_t                        drop_count    = 0;
    size_t                          used_bytes    = 0;
    bool                            alive         = false;
    std::vector<stored_record_t>    records       = {};
};

std::mutex&
buffer_mutex()
{
    static auto _mutex = std::mutex{};
    return _mutex;
}

std::vector<buffer_instance_t>&
buffers()
{
    static auto _buffers = std::vector<buffer_instance_t>{};
    return _buffers;
}

// Caller holds the buffer mutex. Returns nullptr for unknown/destroyed handles.
buffer_instance_t*
find_buffer(uint64_t handle)
{
    for(auto& itr : buffers())
    {
        if(itr.alive && itr.handle == handle) return &itr;
    }
    return nullptr;
}

// Drain the buffer and hand the batch to the tool. The lock is RELEASED across
// the callback (mirrors the real engine, which delivers off-thread): we move the
// records out first so no engine state is touched while the tool runs.
void
flush_locked(buffer_instance_t& buf, std::unique_lock<std::mutex>& lk)
{
    if(buf.records.empty()) return;

    auto records = std::move(buf.records);
    buf.records.clear();
    auto drops       = buf.drop_count;
    buf.drop_count   = 0;
    buf.used_bytes   = 0;
    auto cb          = buf.callback;
    auto cb_data     = buf.callback_data;
    auto ctx         = rocprofiler_context_id_t{buf.context_handle};
    auto bid         = rocprofiler_buffer_id_t{buf.handle};

    // Build the header array the tool iterates; payload points into `records`,
    // which stays alive on this stack frame until the callback returns.
    auto headers = std::vector<rocprofiler_record_header_t>{};
    headers.reserve(records.size());
    for(auto& rec : records)
    {
        auto hdr     = rocprofiler_record_header_t{};
        hdr.category = rec.category;
        hdr.kind     = rec.kind;
        hdr.payload  = rec.bytes.data();
        headers.push_back(hdr);
    }
    auto ptrs = std::vector<rocprofiler_record_header_t*>{};
    ptrs.reserve(headers.size());
    for(auto& hdr : headers)
        ptrs.push_back(&hdr);

    lk.unlock();
    if(cb != nullptr) cb(ctx, bid, ptrs.data(), ptrs.size(), cb_data, drops);
    lk.lock();
}
}  // namespace

namespace light_engine
{
bool
buffer_emit(uint64_t buffer_handle, uint32_t category, uint32_t kind, const void* record,
            size_t record_size)
{
    auto  lk  = std::unique_lock<std::mutex>{buffer_mutex()};
    auto* buf = find_buffer(buffer_handle);
    if(buf == nullptr) return false;

    // DISCARD when the soft cap would be exceeded (real LOSSLESS path omitted).
    if(buf->capacity > 0 && buf->used_bytes + record_size > buf->capacity)
    {
        ++buf->drop_count;
        return true;
    }

    auto rec     = stored_record_t{};
    rec.category = category;
    rec.kind     = kind;
    rec.bytes.assign(static_cast<const unsigned char*>(record),
                     static_cast<const unsigned char*>(record) + record_size);
    buf->used_bytes += record_size;
    buf->records.push_back(std::move(rec));

    // watermark==0 => deliver every record (buffer.h:69-70); otherwise at N.
    if(buf->watermark == 0 || buf->records.size() >= buf->watermark) flush_locked(*buf, lk);

    return true;
}
}  // namespace light_engine

extern "C" {

rocprofiler_status_t
rocprofiler_create_buffer(rocprofiler_context_id_t        context,
                          size_t                          size,
                          size_t                          watermark,
                          rocprofiler_buffer_policy_t     policy,
                          rocprofiler_buffer_tracing_cb_t callback,
                          void*                           callback_data,
                          rocprofiler_buffer_id_t*        buffer_id)
{
    // buffer.h:85 marks callback (5) and buffer_id (7) NONNULL.
    if(callback == nullptr || buffer_id == nullptr)
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    auto lk = std::lock_guard<std::mutex>{buffer_mutex()};

    auto entry           = buffer_instance_t{};
    entry.handle         = static_cast<uint64_t>(buffers().size() + 1);  // 1-based
    entry.context_handle = context.handle;
    entry.capacity       = size;
    entry.watermark      = watermark;
    entry.policy         = policy;
    entry.callback       = callback;
    entry.callback_data  = callback_data;
    entry.alive          = true;
    buffers().push_back(std::move(entry));

    buffer_id->handle = buffers().back().handle;
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_flush_buffer(rocprofiler_buffer_id_t buffer_id)
{
    auto  lk  = std::unique_lock<std::mutex>{buffer_mutex()};
    auto* buf = find_buffer(buffer_id.handle);
    if(buf == nullptr) return ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND;

    flush_locked(*buf, lk);
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_destroy_buffer(rocprofiler_buffer_id_t buffer_id)
{
    auto  lk  = std::unique_lock<std::mutex>{buffer_mutex()};
    auto* buf = find_buffer(buffer_id.handle);
    if(buf == nullptr) return ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND;

    // Real destroy flushes-if-non-empty is the caller's job (buffer.h:93-94); we
    // just drop the remaining records and retire the slot (handle stays taken).
    flush_locked(*buf, lk);
    buf->records.clear();
    buf->alive = false;
    return ROCPROFILER_STATUS_SUCCESS;
}
}  // extern "C"
