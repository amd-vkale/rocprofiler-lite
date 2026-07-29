// light rocprofiler-sdk ENGINE — Step 1+2: the register handshake entrypoint
// plus engine-side tool discovery.
//
// This translation unit builds into librocprofiler-sdk.so. rocprofiler-register
// (the matchmaker) locates our engine by two hard-coded constants (see
// rocprofiler-register/.../rocprofiler_register.cpp:153-154):
//   - library name:      "librocprofiler-sdk.so"   (our OUTPUT_NAME)
//   - engine entrypoint: "rocprofiler_set_api_table" (the symbol below)
//
// When a runtime (HIP/HSA) hands register its API table, register dlopen's this
// .so, dlsym's rocprofiler_set_api_table, and calls it with the runtime's live
// function-pointer table. Step 1 proved the handshake. Step 2 adds the other
// half: the FIRST time set_api_table fires, we go discover the tool(s), call
// their rocprofiler_configure, and drive their initialize function — mirroring
// how the real engine bootstraps a tool. Table parsing + wrapper installation
// come later.

#include "hip_trace.hpp"
#include "hsa_trace.hpp"

#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/version.h>

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

// Weak declaration of the tool entrypoint. A tool linked into (or preloaded
// alongside) our image defines rocprofiler_configure; if none does, the address
// of this symbol is null and we simply skip it. This matches how the real engine
// discovers a same-image tool (rocprofiler-sdk registration.cpp:95-99).
extern "C" __attribute__((weak)) rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t*);

namespace
{
// Handed to a tool's initialize() so it can force early finalization. Step 2
// keeps this a no-op; real finalize orchestration is a later step.
void
client_finalize(rocprofiler_client_id_t)
{}

// Collect every distinct rocprofiler_configure we can reach, across the same
// discovery channels the real engine uses:
//   1) explicit tool libraries named in ROCP_TOOL_LIBRARIES (colon-separated)
//   2) the weak symbol in our own image
//   3) any rocprofiler_configure already visible in the default search scope
std::vector<rocprofiler_configure_func_t>
find_clients()
{
    auto out = std::vector<rocprofiler_configure_func_t>{};

    auto add = [&out](rocprofiler_configure_func_t fn) {
        if(fn == nullptr) return;
        for(auto* itr : out)
            if(itr == fn) return;  // de-duplicate
        out.push_back(fn);
    };

    // 1) ROCP_TOOL_LIBRARIES: colon-separated list of .so paths to dlopen.
    if(const char* env = getenv("ROCP_TOOL_LIBRARIES"))
    {
        auto paths = std::string{env};
        auto start = std::string::size_type{0};
        while(start <= paths.size())
        {
            auto pos = paths.find(':', start);
            auto end = (pos == std::string::npos) ? paths.size() : pos;
            auto one = paths.substr(start, end - start);
            start    = (pos == std::string::npos) ? paths.size() + 1 : pos + 1;
            if(one.empty()) continue;

            void* handle = dlopen(one.c_str(), RTLD_LOCAL | RTLD_LAZY);
            if(handle == nullptr)
            {
                fprintf(stderr, "[light-engine] dlopen(%s) failed: %s\n", one.c_str(), dlerror());
                continue;
            }
            add(reinterpret_cast<rocprofiler_configure_func_t>(
                dlsym(handle, "rocprofiler_configure")));
        }
    }

    // 2) weak symbol from our own image
    add(&rocprofiler_configure);

    // 3) already-loaded symbol in the global scope
    add(reinterpret_cast<rocprofiler_configure_func_t>(
        dlsym(RTLD_DEFAULT, "rocprofiler_configure")));

    return out;
}

// The tools we configured, kept so engine_finalize can reach each one's finalize
// pointer at process exit. Real engine: these finalize functions are invoked from
// rocprofiler's own atexit handler (registration.h:56-60).
std::vector<rocprofiler_tool_configure_result_t*>&
active_tools()
{
    static auto _tools = std::vector<rocprofiler_tool_configure_result_t*>{};
    return _tools;
}

// atexit handler: give every configured tool a chance to flush its buffers and
// write output. Without this a tool's buffered records (e.g. the counter VALUE
// records on_counter_complete emits) sit in engine buffers that are never
// flushed, so the tool's CSV stays empty. Runs at most once.
void
engine_finalize()
{
    static auto _done = false;
    if(_done) return;
    _done = true;

    for(auto* res : active_tools())
    {
        if(res == nullptr || res->finalize == nullptr) continue;
        res->finalize(res->tool_data);
    }
    fprintf(stderr, "[light-engine] finalized %zu tool(s)\n", active_tools().size());
}

// One-time bootstrap: discover tools, then run the two-pass protocol the real
// engine uses — configure everyone first, then initialize everyone.
void
engine_initialize()
{
    auto clients = find_clients();
    fprintf(stderr, "[light-engine] discovered %zu tool(s)\n", clients.size());

    // pass 1: configure. priority = number of tools configured before this one
    // (first main tool sees priority 0). Keep the non-null results.
    auto results  = std::vector<rocprofiler_tool_configure_result_t*>{};
    auto priority = uint32_t{0};
    for(auto* fn : clients)
    {
        auto client = rocprofiler_client_id_t{sizeof(rocprofiler_client_id_t), nullptr, priority};
        auto* res =
            fn(ROCPROFILER_VERSION, ROCPROFILER_VERSION_STRING, priority, &client);
        fprintf(stderr,
                "[light-engine] configure(priority=%u) -> %p name=%s\n",
                priority,
                static_cast<void*>(res),
                (client.name != nullptr ? client.name : "(null)"));
        if(res != nullptr) results.push_back(res);
        ++priority;
    }

    // pass 2: initialize each configured tool.
    for(auto* res : results)
    {
        if(res->initialize == nullptr) continue;
        auto rc = res->initialize(&client_finalize, res->tool_data);
        fprintf(stderr, "[light-engine] initialize -> %d\n", rc);
    }

    // Step 8: keep the configured tools and register the atexit hook that drives
    // their finalize (flush buffers + write/close output) at process exit — the
    // real engine finalizes tools from its own atexit handler (registration.h:56-60).
    active_tools() = results;
    std::atexit(&engine_finalize);
}

std::once_flag&
init_flag()
{
    static auto _flag = std::once_flag{};
    return _flag;
}
}  // namespace

// Exact engine-side signature register expects (its extern decl at
// rocprofiler_register.cpp:93-94). extern "C" => unmangled name so dlsym finds
// it; default visibility so it survives -fvisibility=hidden.
extern "C" __attribute__((visibility("default"))) int
rocprofiler_set_api_table(const char* name,
                          uint64_t    lib_version,
                          uint64_t    lib_instance,
                          void**      tables,
                          uint64_t    num_tables)
{
    fprintf(stderr,
            "[light-engine] rocprofiler_set_api_table: name=%s version=%lu "
            "instance=%lu num_tables=%lu tables[0]=%p\n",
            name,
            static_cast<unsigned long>(lib_version),
            static_cast<unsigned long>(lib_instance),
            static_cast<unsigned long>(num_tables),
            (num_tables > 0 ? tables[0] : nullptr));

    // First runtime handoff triggers tool bootstrap exactly once. Must run
    // BEFORE we install wrappers so the tool has created + started its context;
    // otherwise find_active_callback_service would find nothing at intercept.
    std::call_once(init_flag(), engine_initialize);

    // The real engine reuses this same entrypoint for every runtime and dispatches
    // on the name string (registration.cpp:1173 "hip", :1228 "hsa"). We mirror that:
    // - "hip": tables[0] is a live HipDispatchTable*
    // - "hsa": tables[0] is a live HsaApiTable* (root, holding sub-table pointers)
    // In each case we swap in our wrappers so subsequent API calls flow through us.
    if(name != nullptr && num_tables > 0 && tables[0] != nullptr)
    {
        auto runtime = std::string{name};
        if(runtime == "hip")
            light_engine::install_hip_wrappers(tables[0]);
        else if(runtime == "hsa")
            light_engine::install_hsa_wrappers(tables[0]);
    }

    return 0;  // 0 => register maps to ROCP_REG_SUCCESS
}
