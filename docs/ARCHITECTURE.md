# Architecture deep dive

Diagrams below render natively on GitHub (Mermaid). They map 1:1 onto the source;
each note points at the file that implements the step.

## Contents

- [Context + service lifecycle](#context--service-lifecycle)
- [Kernel-dispatch timing (`kernel-trace`)](#kernel-dispatch-timing-kernel-trace)
- [Counter collection (`counter-collection`)](#counter-collection-counter-collection)
- [Buffer delivery model](#buffer-delivery-model)

---

## Context + service lifecycle

A tool owns one **context**. It attaches services while the context is stopped,
starts it before the app runs, and the engine finalizes it at exit.

```mermaid
stateDiagram-v2
    [*] --> Created: rocprofiler_create_context
    Created --> Configured: attach services (buffers, dispatch counting, callbacks)
    Configured --> Started: rocprofiler_start_context
    Started --> Intercepting: app creates queues → intercept queue installed
    Intercepting --> Finalized: atexit → finalize() flushes buffers + closes CSV
    Finalized --> [*]
```

Source: `source/lib/tool.cpp` (`tool_init`/`tool_fini`), per-mode
`setup_*`/`finalize_*` in `source/lib/*.cpp`, and the engine's atexit in
`source/lib/engine/registration.cpp` (`engine_finalize`).

---

## Kernel-dispatch timing (`kernel-trace`)

The engine turns the app's queue into an **intercept queue**, then rewrites each
kernel packet so a proxy signal it owns fires on completion. A trailing
barrier-AND re-completes the app's original signal so the app still sees its
kernel finish.

```mermaid
sequenceDiagram
    autonumber
    participant APP as app (queue submit)
    participant PW as packet_writer (engine)
    participant GPU
    participant CB as on_dispatch_complete (engine)
    participant BUF as kernel buffer
    participant TCB as tool kernel_buffer_callback

    APP->>PW: kernel-dispatch AQL packet (app_signal)
    PW->>PW: redirect completion → prof_signal
    PW->>PW: append barrier-AND(dep=prof_signal, completes=app_signal)
    PW->>GPU: kernel(prof_signal), barrier
    GPU-->>CB: prof_signal == 0
    CB->>CB: hsa_amd_profiling_get_dispatch_time (start/end)
    CB->>BUF: emit KERNEL_DISPATCH record
    Note over BUF: delivered at watermark or finalize flush
    BUF->>TCB: deliver record(s)
    TCB->>TCB: resolve kernel name + write_csv_row
```

Source: `source/lib/engine/kernel_dispatch.cpp` (`packet_writer`,
`on_dispatch_complete`), tool side in `source/lib/kernel_trace.cpp`.

---

## Counter collection (`counter-collection`)

Same intercept queue, but instead of just timing, the engine asks the tool which
counters to collect for each dispatch, brackets the kernel with aqlprofile
**START / READ / STOP** packets, and reads the PMC values back when STOP retires.

```mermaid
sequenceDiagram
    autonumber
    participant APP as app (queue submit)
    participant PW as packet_writer (engine)
    participant TOOL as tool dispatch_config_callback
    participant GPU
    participant CB as on_counter_complete (engine)
    participant BUF as counter buffer
    participant TCB as tool counter_buffer_callback
    participant CSV as counter_collection.csv

    APP->>PW: kernel-dispatch AQL packet
    PW->>TOOL: which counter config for this dispatch?
    TOOL-->>PW: config id (e.g. SQ_WAVES)
    PW->>GPU: START, kernel, READ, STOP(+pmc_signal)
    GPU-->>CB: pmc_signal == 0 (PMCs latched)
    CB->>CB: pmc_session_read()
    CB->>BUF: emit DISPATCH_HEADER, then one VALUE per counter
    Note over BUF: header precedes its values in the same flush
    BUF->>TCB: deliver records
    TCB->>TCB: decode instance id → counter name
    TCB->>CSV: write_csv_row (one row per counter per dispatch)
```

> [!IMPORTANT]
> The header **must** precede its VALUE records: the tool keys per-dispatch
> metadata off the `DISPATCH_HEADER`, then attaches each following `VALUE` to it
> by `dispatch_id`.

Source: `source/lib/engine/kernel_dispatch.cpp` (counter hook in `packet_writer`,
`on_counter_complete`), `source/lib/engine/counter_pmc.cpp` (aqlprofile session),
tool side in `source/lib/counter_collection.cpp`.

---

## Buffer delivery model

Records are appended to an in-memory buffer and delivered to the tool's callback
in batches — when the record count crosses the **watermark**, or on an explicit
**flush** at finalize.

```mermaid
flowchart TD
    emit["buffer_emit(record)"] --> chk{"records ≥ watermark<br/>or watermark == 0?"}
    chk -->|yes| flush["flush_locked → tool callback(headers[])"]
    chk -->|no| hold["hold in buffer"]
    hold -.->|"later"| emit
    fin["finalize: rocprofiler_flush_buffer"] --> flush
    flush --> tool["tool demuxes by category/kind → CSV"]
```

> [!WARNING]
> All modes here use a large watermark, so in practice a short run only delivers
> at the **finalize flush**. That is exactly why the engine's atexit-driven
> finalize (Step 8) is required — without it the CSV stays empty even though the
> records were emitted.

Source: `source/lib/engine/buffer.cpp` (`buffer_emit`, `flush_locked`),
`rocprofiler_flush_buffer`.
