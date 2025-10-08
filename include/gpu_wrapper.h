#pragma once
#include <cuda_runtime.h>
#include <stdio.h>

template<typename Func>
__global__ void kernel_wrapper(int n, Func f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}

template<typename Func>
void gpu_parallel(int n, Func f, int threads_per_block = 256) {
    int blocks = (n + threads_per_block - 1) / threads_per_block;
    kernel_wrapper<<<blocks, threads_per_block>>>(n, f);
    cudaDeviceSynchronize();
}
