#include "gpu_wrapper.h"

struct PrintIndex {
    __device__ void operator()(int i) { printf("%d ", i); }
};

int main() {
    int n = 10;
    gpu_parallel(n, PrintIndex{});
    return 0;
}
