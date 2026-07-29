// Engine-internal declaration (NOT part of the public rocprofiler-sdk ABI).
//
// Step 5 adds buffered tracing: instead of calling the tool inline (Step 3/4),
// the HIP wrapper builds one POD record and drops it into a buffer; the buffer
// delivers whole batches to the tool later (on flush or watermark). The public
// buffer entrypoints (rocprofiler_create_buffer/flush_buffer/destroy_buffer) live
// in buffer.cpp; this header exposes only the one internal hook the HIP intercept
// path in hip_trace.cpp needs to append a record.

#pragma once

#include <cstddef>
#include <cstdint>

namespace light_engine
{
// Append record_size bytes of *record into the buffer identified by handle. The
// bytes are copied and owned by the buffer until flush. category/kind tag the
// emitted rocprofiler_record_header_t so the tool can demux on delivery. Returns
// false if the handle is unknown (buffer destroyed / never created). If the
// buffer's watermark is reached this also triggers a synchronous flush.
bool
buffer_emit(uint64_t    buffer_handle,
            uint32_t    category,
            uint32_t    kind,
            const void* record,
            size_t      record_size);
}  // namespace light_engine
