#include <cstdio>
#include <random>
#include <cuda_runtime.h>

// Thread (blockIdx.x = y, threadIdx.x = x) writes a*x + y to its own slot of dA.
__global__ void compute(int *dA, int a) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    dA[idx] = a * threadIdx.x + blockIdx.x;
}

int main() {
    const int numBlocks = 2;
    const int threadsPerBlock = 8;
    const int n = numBlocks * threadsPerBlock;

    // Random integer a in [1, 10]
    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_int_distribution<int> dist(1, 10);
    int a = dist(generator);

    int *dA;
    cudaMalloc((void **)&dA, n * sizeof(int));

    compute<<<numBlocks, threadsPerBlock>>>(dA, a);

    int hA[n];
    cudaMemcpy(hA, dA, n * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; i++) {
        std::printf("%d", hA[i]);
        if (i != n - 1) {
            std::printf(" ");
        }
    }
    std::printf("\n");

    cudaFree(dA);
    return 0;
}
