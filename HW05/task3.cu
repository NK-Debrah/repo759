#include <cstdio>
#include <cstdlib>
#include <random>
#include <cuda_runtime.h>
#include "vscale.cuh"

// Threads per block. 512 by default; Problem 3(c) recompiles with -DTPB=16.
#ifndef TPB
#define TPB 512
#endif

int main(int argc, char *argv[]) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s n\n", argv[0]);
        return 1;
    }
    unsigned int n = std::strtoul(argv[1], nullptr, 10);

    // Host arrays with random values: a in [-10, 10], b in [0, 1]
    float *hA = new float[n];
    float *hB = new float[n];

    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_real_distribution<float> distA(-10.0f, 10.0f);
    std::uniform_real_distribution<float> distB(0.0f, 1.0f);
    for (unsigned int i = 0; i < n; i++) {
        hA[i] = distA(generator);
        hB[i] = distB(generator);
    }

    // Device arrays
    float *dA;
    float *dB;
    cudaMalloc((void **)&dA, n * sizeof(float));
    cudaMalloc((void **)&dB, n * sizeof(float));
    cudaMemcpy(dA, hA, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, n * sizeof(float), cudaMemcpyHostToDevice);

    // 1D launch: enough blocks to cover n elements
    unsigned int numBlocks = (n + TPB - 1) / TPB;

    // Time only the kernel, using CUDA events
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    vscale<<<numBlocks, TPB>>>(dA, dB, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // Bring the result back to the host
    cudaMemcpy(hB, dB, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", ms);
    std::printf("%f\n", hB[0]);
    std::printf("%f\n", hB[n - 1]);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    delete[] hA;
    delete[] hB;
    return 0;
}
