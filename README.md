# rocprofiler-lite

A minimal, **educational** reimplementation of the AMD
[rocprofiler-sdk](https://github.com/ROCm/rocprofiler-sdk) profiling stack. The
goal is to show, in the smallest amount of readable code, how the SDK actually
plugs into a running GPU application: how `rocprofiler-register` finds a
profiling engine, how the engine intercepts the HIP/HSA dispatch tables,
discovers a tool, times kernel dispatches, and collects hardware counters —
then how the tool turns those records into CSV.

It is **not** production software. It targets a single GPU, leaks a few objects
on purpose (documented inline), and omits the caches, serializers, and
thread-safety the real SDK needs. Every simplification is commented next to the
real-SDK `file:line` it stands in for.

## Two halves, one repo

The real system is two cooperating shared libraries, and so is this one:

| Part | Source | Artifact | Role |
|------|--------|----------|------|
| **Tool / client** | `source/lib/` | `librocprofiler-lite.so` | Implements `rocprofiler_configure` + `tool_init`/`tool_fini`, attaches services, and streams CSV. |
| **Engine** | `source/lib/engine/` | `librocprofiler-sdk.so` | Implements the register handshake, tool discovery, HIP/HSA table interception, tracing, counter collection, and finalize. |

The engine's output name is deliberately `librocprofiler-sdk.so` because that is
the exact filename `rocprofiler-register` looks for when it loads an engine.

## Architecture

The traced process ends up holding all these libraries at once. Solid arrows are
runtime calls; dashed arrows are `DT_NEEDED` links the loader resolves for free.

```mermaid
flowchart LR
    app["HIP application"] -->|"kernel launches / API calls"| hip["libamdhip64.so"]
    hip --> hsa["libhsa-runtime64.so"]
    hip -. DT_NEEDED .-> reg["librocprofiler-register.so"]
    hsa -. DT_NEEDED .-> reg
    reg -->|"dlopen + set_api_table"| eng["librocprofiler-sdk.so<br/>(ENGINE)"]
    eng -->|"dlopen + rocprofiler_configure"| tool["librocprofiler-lite.so<br/>(TOOL)"]
    eng --> aql["libhsa-amd-aqlprofile64.so"]
    tool -->|writes| out[("*.csv")]

    classDef ours fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20;
    class eng,tool ours;
```

> [!NOTE]
> The two green boxes are the code in this repo. The engine is named
> `librocprofiler-sdk.so` on purpose — that is the exact filename
> `rocprofiler-register` looks for when loading an engine.

## How it works at runtime

Because the ROCm runtimes already `DT_NEEDED`-link `librocprofiler-register.so`,
nothing needs to be `LD_PRELOAD`ed — setting two env vars is enough, and the
`bin/rocprofv3-lite` launcher does exactly that.

```mermaid
sequenceDiagram
    autonumber
    participant RT as HIP/HSA runtime
    participant REG as rocprofiler-register
    participant ENG as engine (librocprofiler-sdk.so)
    participant TOOL as tool (librocprofiler-lite.so)

    RT->>REG: rocprofiler_register_library_api_table("hip"/"hsa", table)
    Note over REG: reads ROCPROFILER_REGISTER_LIBRARY<br/>+ ROCP_TOOL_LIBRARIES
    REG->>ENG: dlopen(RTLD_GLOBAL) + rocprofiler_set_api_table(name, tables)
    activate ENG
    ENG->>ENG: engine_initialize() — once via std::call_once
    ENG->>TOOL: rocprofiler_configure() → returns init/fini pointers
    ENG->>TOOL: tool_init(): create context, attach services, open CSV
    ENG->>RT: swap HIP/HSA dispatch-table slots to wrappers
    deactivate ENG
    Note over RT,TOOL: application runs — wrappers emit records into buffers
    RT-->>ENG: process exit
    ENG->>TOOL: atexit → finalize(): flush buffers → close CSV
```

## Modes

Selected with `--mode`; each writes one CSV into the output directory:

| Mode | Output file | What it captures |
|------|-------------|------------------|
| `hip-trace` | `hip_api_trace.csv` | HIP API calls (buffered tracing). |
| `kernel-trace` | `kernel_trace.csv` | Kernel dispatches with hardware start/end timestamps. |
| `counter-collection` | `counter_collection.csv` | PMC hardware counters per dispatch (via aqlprofile). |
| `kernel-replay` | `kernel_replay.csv` | One counter per pass: each kernel is run once per requested counter, with device memory restored between passes. |
| `range-replay` | `range_replay.csv` | Re-runs an explicitly annotated host body, restoring tracked device memory and registered host bytes between counter passes. |

> [!TIP]
> See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for sequence/state diagrams
> of the context lifecycle, kernel-dispatch timing, counter collection, kernel
> replay, and the buffer delivery model.

## Building

You need a ROCm install plus a checked-out **source and build tree** of
`rocprofiler-sdk` (the engine consumes SDK public headers that are not shipped in
the ROCm package). The real `rocprofiler-register` library the tests link comes
straight from your ROCm install, so no separate checkout is needed for it.

The SDK trees are **auto-detected** when `rocprofiler-sdk` is a sibling checkout
(e.g. `<workarea>/rocm-systems/projects/rocprofiler-sdk` next to this repo), so a
plain configure usually just works:

```bash
cmake -B build -DROCPROFILER_BUILD_TESTS=ON
cmake --build build -j
```

If the SDK lives elsewhere, point CMake at it explicitly:

```bash
cmake -B build \
  -DROCPROFILER_SDK_ROOT=/path/to/rocprofiler-sdk \
  -DROCPROFILER_SDK_BUILD=/path/to/rocprofiler-sdk/build-sdk \
  -DROCM_PATH=/opt/rocm \
  -DROCPROFILER_BUILD_TESTS=ON

cmake --build build -j
```

This produces `build/source/lib/librocprofiler-lite.so` and
`build/source/lib/engine/librocprofiler-sdk.so`.

## Running

`bin/rocprofv3-lite` is a small Python launcher that wires the env vars and
`exec`s your application:

```bash
# profile any HIP executable you built
./bin/rocprofv3-lite --mode counter-collection -o ./out ./your_hip_app
cat ./out/counter_collection.csv
```

```
usage: rocprofv3-lite [--mode MODE] [-o OUTPUT] <app> [args...]
       MODE = hip-trace | kernel-trace | counter-collection | kernel-replay | range-replay
```

Kernel replay collects more counters than one run of a kernel can hold by running
the kernel again, in place, once per counter:

```bash
ROCPROFILER_LITE_COUNTERS=SQ_WAVES,GRBM_COUNT \
  ./bin/rocprofv3-lite --mode kernel-replay -o ./out ./your_hip_app
cat ./out/kernel_replay.csv   # Agent_Id,Dispatch_Id,Replay_Pass,Counter_Name,Counter_Value
```

Range replay is an **application API**, not an automatic start/stop capture.
Move the phase into a body callback and provide a fence that finishes its GPU
work. Include `rocprofiler-lite/range_replay.h` from `source/include`, and link
the application to `rocprofiler-sdk-engine` (or its built shared library).
`tests/range-replay/accumulate.cpp` is a complete HIP example with two dependent
kernels and one registered host integer:

```cpp
// body(pass, &state) runs the whole phase; fence(&state) finishes all GPU work.
rocprofiler_lite_host_region_t host = {&state.host, sizeof(state.host)};
rocprofiler_lite_range_options_t range = {
    42, 0, body, fence, &state, &host, 1
};
auto status = rocprofiler_lite_range_replay_host_run(&range);
// Check status: snapshot or multi-queue decline runs once and returns an error.
```

With `passes=0`, the tool chooses one host execution per requested counter.
Explicit nonzero pass counts are also supported; do not request more passes
than counter configs if every pass needs counter output.

```bash
ROCPROFILER_LITE_COUNTERS=SQ_WAVES,GRBM_COUNT,SQ_WAVES \
  ./bin/rocprofv3-lite --mode range-replay -o ./out ./range_app
cat ./out/range_replay.csv
# Range_Id,Range_Dispatch,Agent_Id,Dispatch_Id,Replay_Pass,Counter_Name,Counter_Value
```

Each host execution makes fresh kernel launches and completion signals. Kernel
replay is suppressed inside the range, and counters are collected only inside
the body/final fence. `Range_Dispatch` is a 1-based ordinal within each pass;
global `Dispatch_Id` values remain distinct. Use a unique range id per invocation
when comparing multiple ranges.

Bring your own HIP app to profile (any executable that launches a kernel works),
or use the test app built under `tests/kernel-dispatch/` when tests are enabled.
Useful overrides: `ROCPROFILER_LITE_COUNTERS` (comma-separated counter names,
default `SQ_WAVES`; `SQ_WAVES,GRBM_COUNT` in `kernel-replay` mode, where each name
is one pass), `ROCPROFILER_LITE_TOOL_LIB`, `ROCPROFILER_LITE_ENGINE_LIB`.

## Tests

CTest coverage lives under `tests/` and is built when
`-DROCPROFILER_BUILD_TESTS=ON`. It ranges from GPU-free unit checks (register /
configure handshake, counter-collection setup against a synthetic agent) to
real-GPU end-to-end tests (HIP/HSA trace, kernel dispatch, full counter readback
→ buffer → CSV, kernel replay). GPU tests self-skip when no device is present.

The kernel-replay tests run a kernel that modifies its own input
(`acc[i] += inc[i]`). `kernel-replay` passes only if the tool saw every pass
**and** the application still got the single-run answer;
`kernel-replay-no-restore-control` turns the restore off and passes only if the
answer then comes out wrong, which shows the first test can fail.

`replay-memory` additionally exercises host-body replay without a GPU: two
dependent operations and registered host state start identically on each pass,
the final pass's result remains, and failures/nesting stop explicitly.
`range-replay-tool` checks the real HIP result **and** the exact six-row CSV:
three passes of two dispatches, distinct dispatch ids, correct counter labels,
and equal repeated `SQ_WAVES`. It needs working HSA registration and PMC support.

```bash
cd build && ctest --output-on-failure
```

## Repository layout

```
source/lib/            tool/client (librocprofiler-lite.so)
  engine/              engine (librocprofiler-sdk.so)
bin/rocprofv3-lite     launcher
tests/                 CTest drivers + tool stubs per feature
docs/ARCHITECTURE.md   sequence/state diagrams (deep dive)
```

## Status / caveats

- Single GPU; no multi-stream serialization for overlapping profiled dispatches.
- Completion signals for profiled dispatches are intentionally leaked (a real
  recycled signal pool is the correct fix; noted inline).
- Counter instance ids are encoded as the raw counter handle for simplicity.
- PMC event selections come from the gfx9 catalog. Other GPU architectures are
  not validated by this demo; zero-valued records do not prove hardware counting
  worked, and the replay tests deliberately require positive `SQ_WAVES`.
- Kernel replay is a teaching subset of the SDK's (beta) feature:
  - only a submission of exactly one packet, a kernel dispatch, is replayed;
  - both classic and descriptor-based compute queue creation are intercepted.
    Descriptor device-memory rings fall back to system memory with a diagnostic;
    non-default priorities and CU masks are explicitly unsupported;
  - only memory from `hsa_amd_memory_pool_allocate` in a coarse-grained GPU pool
    (what `hipMalloc` returns) is saved and restored. Module-scope device
    variables, fine-grained, managed and host memory are not, so a kernel that
    writes to those sees values accumulated across passes;
  - submissions and queue creation are serialized while replay is active.
    Replay declines once more than one queue has been created (even if one was
    destroyed), instead of implementing sibling-queue drains. Use one queue;
  - tool callbacks must not launch GPU work or create queues recursively;
    violations abort with a diagnostic instead of deadlocking;
  - waits have a 60-second deadline and abort on expiry. Allocation identity is
    checked before restore; a changed inventory aborts rather than skipping bytes;
  - every dispatch is replayed, including the small kernels HIP runs itself for
    `hipMemcpy`;
  - the snapshot copies every tracked allocation to host memory on every
    dispatch, which is slow for large allocations.
- Educational code — read the inline comments for the exact real-SDK
  `file:line` each shortcut corresponds to.

Range replay has the same tracked-memory restrictions, plus:

- One submission thread and at most one queue ever created. Pre-create/warm up
  the queue before entering a range. No new allocations, frees, graph launches,
  MPI, peer writes, managed/untracked memory, or overlapping host/device writers.
- Only explicitly registered host bytes are rewound. Files, I/O, process state,
  and unregistered host side effects happen once per body call.
- The application fence must complete all GPU work before it returns success.
  Its wait policy is application-owned; this engine cannot interrupt a hung
  callback. The fence must not depend on future submissions from other threads,
  because the range holds the submission gate.
- Snapshot or pre-existing multi-queue decline executes the body once and
  returns a non-success status. A body/fence failure or an in-body allocation/
  queue change stops without another pass. A failed restore aborts; C++ body
  exceptions propagate without restoring and release the range gate.
- This is a lite-specific API, not the SDK experimental range ABI. No packet
  re-submission, `setjmp`/`longjmp`, context masks, MPI lockstep, or automatic
  ROCTx range discovery.
