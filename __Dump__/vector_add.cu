#include <iostream>
__global__ void add(int *a, int *b, int *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    int n = 10;
    int *a, *b, *c;
    int size = n * sizeof(int);

    cudaMallocManaged(&a, size);
    cudaMallocManaged(&b, size);
    cudaMallocManaged(&c, size);

    for (int i = 0; i < n; i++) { a[i] = i; b[i] = i*2; }

    add<<<1, n>>>(a, b, c, n);
    cudaDeviceSynchronize();

    for (int i = 0; i < n; i++) std::cout << c[i] << " ";
    std::cout << std::endl;

    cudaFree(a); cudaFree(b); cudaFree(c);
}
