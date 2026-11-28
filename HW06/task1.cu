#include <cstdio>
#include <cstdlib>
#include <random>
#include <cuda_runtime.h>
#include "matmul.cuh"

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s n threads_per_block\n", argv[0]);
        return 1;
    }
    size_t n = std::strtoull(argv[1], nullptr, 10);
    unsigned int threads_per_block = std::strtoul(argv[2], nullptr, 10);
    size_t size = n * n;

    // Host matrices (1D row major) filled with random values in [-1, 1]
    float *hA = new float[size];
    float *hB = new float[size];
    float *hC = new float[size];

    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < size; i++) {
        hA[i] = dist(generator);
        hB[i] = dist(generator);
    }

    // Device matrices
    float *dA;
    float *dB;
    float *dC;
    cudaMalloc((void **)&dA, size * sizeof(float));
    cudaMalloc((void **)&dB, size * sizeof(float));
    cudaMalloc((void **)&dC, size * sizeof(float));
    cudaMemcpy(dA, hA, size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, size * sizeof(float), cudaMemcpyHostToDevice);

    // Time the matmul call with CUDA events
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul(dA, dB, dC, n, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(hC, dC, size * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", hC[size - 1]);
    std::printf("%f\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    delete[] hA;
    delete[] hB;
    delete[] hC;
    return 0;
}
