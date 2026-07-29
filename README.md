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

## How it works at runtime

```
HIP/HSA runtime  ──DT_NEEDED──▶  librocprofiler-register.so   (auto-loaded)
       │  runtime hands register its API table
       ▼
  register reads env:
    ROCPROFILER_REGISTER_LIBRARY = <engine .so>
    ROCP_TOOL_LIBRARIES          = <tool .so>
       │  dlopen(engine, RTLD_GLOBAL); call rocprofiler_set_api_table
       ▼
  ENGINE (librocprofiler-sdk.so)
    ├─ discovers the tool via rocprofiler_configure
    ├─ runs tool_init  → tool creates a context + services + opens its CSV
    ├─ swaps HIP/HSA dispatch-table slots to its own wrappers
    ├─ intercepts kernel dispatches / API calls, emits records into buffers
    └─ atexit → drives each tool's finalize → flush buffers → close CSV
```

Because the ROCm runtimes already link `librocprofiler-register.so`, nothing
needs to be `LD_PRELOAD`ed — setting the two env vars is enough. The
`bin/rocprofv3-lite` launcher does exactly that.

## Modes

Selected with `--mode`; each writes one CSV into the output directory:

| Mode | Output file | What it captures |
|------|-------------|------------------|
| `hip-trace` | `hip_api_trace.csv` | HIP API calls (buffered tracing). |
| `kernel-trace` | `kernel_trace.csv` | Kernel dispatches with hardware start/end timestamps. |
| `counter-collection` | `counter_collection.csv` | PMC hardware counters per dispatch (via aqlprofile). |

## Building

You need a ROCm install plus checked-out **source and build trees** of
`rocprofiler-sdk` and `rocprofiler-register` (the engine consumes the SDK public
headers and the tests link the real register library). Point CMake at them:

```bash
cmake -B build \
  -DROCPROFILER_SDK_ROOT=/path/to/rocprofiler-sdk \
  -DROCPROFILER_SDK_BUILD=/path/to/rocprofiler-sdk/build-sdk \
  -DROCPROFILER_REGISTER_ROOT=/path/to/rocprofiler-register \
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
       MODE = hip-trace | kernel-trace | counter-collection
```

Bring your own HIP app to profile (any executable that launches a kernel works),
or use the test app built under `tests/kernel-dispatch/` when tests are enabled.
Useful overrides: `ROCPROFILER_LITE_COUNTERS` (comma-separated counter names,
default `SQ_WAVES`), `ROCPROFILER_LITE_TOOL_LIB`, `ROCPROFILER_LITE_ENGINE_LIB`.

## Tests

CTest coverage lives under `tests/` and is built when
`-DROCPROFILER_BUILD_TESTS=ON`. It ranges from GPU-free unit checks (register /
configure handshake, counter-collection setup against a synthetic agent) to
real-GPU end-to-end tests (HIP/HSA trace, kernel dispatch, full counter readback
→ buffer → CSV). GPU tests self-skip when no device is present.

```bash
cd build && ctest --output-on-failure
```

## Repository layout

```
source/lib/            tool/client (librocprofiler-lite.so)
  engine/              engine (librocprofiler-sdk.so)
bin/rocprofv3-lite     launcher
tests/                 CTest drivers + tool stubs per feature
```

## Status / caveats

- Single GPU; no multi-stream serialization for overlapping profiled dispatches.
- Completion signals for profiled dispatches are intentionally leaked (a real
  recycled signal pool is the correct fix; noted inline).
- Counter instance ids are encoded as the raw counter handle for simplicity.
- Educational code — read the inline comments for the exact real-SDK
  `file:line` each shortcut corresponds to.
