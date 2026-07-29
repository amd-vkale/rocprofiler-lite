// Step 6b verification app: the smallest REAL HIP program that dispatches one
// kernel. HIP kernel launches ride on HSA (hsa_queue_create + AQL dispatch
// packets), so the engine's queue interception (kernel_dispatch.cpp) sees this
// dispatch with no HIP-side hooks — that is the whole point of hijacking the HSA
// core-table slot.
//
// GPU guard: if no device is visible (CI box, no --device passthrough) we print
// the "no gpu" marker and exit 0; the CTest SKIP_REGULAR_EXPRESSION turns that
// into a skipped (not failed) result.

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

// Bail (failing the test) on any real HIP error; the no-GPU case is handled
// separately below and exits 0.
#define HIP_CHECK(expr)                                                                             \
    do                                                                                              \
    {                                                                                               \
        const hipError_t _err = (expr);                                                             \
        if(_err != hipSuccess)                                                                       \
        {                                                                                           \
            printf("kernel-dispatch: hip error %d at %s\n", static_cast<int>(_err), #expr);          \
            return 1;                                                                               \
        }                                                                                           \
    } while(0)

__global__ void
vadd(const float* a, const float* b, float* c, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) c[i] = a[i] + b[i];
}

int
main()
{
    auto ndev = int{0};
    if(hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0)
    {
        printf("kernel-dispatch: no gpu\n");
        return 0;
    }

    const auto n     = int{256};
    const auto bytes = static_cast<size_t>(n) * sizeof(float);

    auto ha = std::vector<float>(n, 1.0f);
    auto hb = std::vector<float>(n, 2.0f);
    auto hc = std::vector<float>(n, 0.0f);

    auto* da = static_cast<float*>(nullptr);
    auto* db = static_cast<float*>(nullptr);
    auto* dc = static_cast<float*>(nullptr);
    HIP_CHECK(hipMalloc(&da, bytes));
    HIP_CHECK(hipMalloc(&db, bytes));
    HIP_CHECK(hipMalloc(&dc, bytes));
    HIP_CHECK(hipMemcpy(da, ha.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, hb.data(), bytes, hipMemcpyHostToDevice));

    const auto block = dim3{64};
    const auto grid  = dim3{static_cast<uint32_t>((n + 63) / 64)};
    hipLaunchKernelGGL(vadd, grid, block, 0, 0, da, db, dc, n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // The dispatch record is emitted asynchronously by HSA's event thread when our
    // completion signal fires. hipDeviceSynchronize returns as soon as the app's
    // signal is forwarded (barrier packet), which may be a hair before that handler
    // runs; give it a moment so the buffered/callback record is delivered before we
    // exit. (The light engine has no finalize-time flush yet — that is Step 8.)
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    HIP_CHECK(hipMemcpy(hc.data(), dc, bytes, hipMemcpyDeviceToHost));
    printf("kernel-dispatch: vectoradd done c[0]=%.1f\n", static_cast<double>(hc[0]));

    HIP_CHECK(hipFree(da));
    HIP_CHECK(hipFree(db));
    HIP_CHECK(hipFree(dc));
    return 0;
}
