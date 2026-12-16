#include <rocprofiler-lite/range_replay.h>
#include <hip/hip_runtime.h>

#include <cstdio>

__global__ void increment(float* value) { *value += 1.0f; }
__global__ void double_value(float* value) { *value *= 2.0f; }

struct state_t
{
    float* device = nullptr;
    int host = 0;
    int calls = 0;
};

int body(uint64_t, void* data)
{
    auto& state = *static_cast<state_t*>(data);
    ++state.calls;
    ++state.host;
    increment<<<1, 1>>>(state.device);
    double_value<<<1, 1>>>(state.device);
    return hipGetLastError() == hipSuccess ? 0 : 1;
}

int fence(void*) { return hipDeviceSynchronize() == hipSuccess ? 0 : 1; }

int main()
{
    int count = 0;
    if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
    {
        puts("range-replay: no gpu");
        return 0;
    }
    auto state = state_t{};
    float value = 7.0f;
    if(hipMalloc(&state.device, sizeof(value)) != hipSuccess ||
       hipMemcpy(state.device, &value, sizeof(value), hipMemcpyHostToDevice) != hipSuccess)
        return 1;
    // Warm up the single queue before the snapshot. Kernels are disabled outside
    // an annotated range in the range-replay tool mode.
    increment<<<1, 1>>>(state.device);
    if(hipDeviceSynchronize() != hipSuccess ||
       hipMemcpy(state.device, &value, sizeof(value), hipMemcpyHostToDevice) != hipSuccess)
        return 1;
    const auto region = rocprofiler_lite_host_region_t{&state.host, sizeof(state.host)};
    const auto options = rocprofiler_lite_range_options_t{42, 0, &body, &fence, &state, &region, 1};
    const auto status = rocprofiler_lite_range_replay_host_run(&options);
    if(hipMemcpy(&value, state.device, sizeof(value), hipMemcpyDeviceToHost) != hipSuccess)
        return 1;
    if(hipFree(state.device) != hipSuccess) return 1;
    if(status != ROCPROFILER_LITE_RANGE_SUCCESS || state.calls != 3 ||
       state.host != 1 || value != 16.0f)
    {
        printf("range-replay: FAILED status=%d calls=%d host=%d value=%.0f\n",
               static_cast<int>(status), state.calls, state.host, value);
        return 1;
    }
    printf("range-replay: result ok calls=%d host=%d value=%.0f\n", state.calls, state.host, value);
}
