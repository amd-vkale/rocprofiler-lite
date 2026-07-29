// write a simple HIP program that prints "Hello, HIP!" from the GPU
#include <hip/hip_runtime.h>
#include <iostream>
__global__ void hello_hip() {
    printf("Hello, HIP!\n");
}
int main() {
    // Launch the kernel with 1 block and 1 thread
    hello_hip<<<1, 1>>>();
    // Wait for the GPU to finish
    hipDeviceSynchronize();
    return 0;
}
