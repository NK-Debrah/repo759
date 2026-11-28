#include <cstdio>
#include <cstdlib>
#include <random>
#include <cuda_runtime.h>
#include "stencil.cuh"

int main(int argc, char *argv[]) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s n R threads_per_block\n", argv[0]);
        return 1;
    }
    unsigned int n = std::strtoul(argv[1], nullptr, 10);
    unsigned int R = std::strtoul(argv[2], nullptr, 10);
    unsigned int threads_per_block = std::strtoul(argv[3], nullptr, 10);
    unsigned int mask_len = 2 * R + 1;

    // Host arrays: image and mask random in [-1, 1]
    float *hImage = new float[n];
    float *hOutput = new float[n];
    float *hMask = new float[mask_len];

    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (unsigned int i = 0; i < n; i++) {
        hImage[i] = dist(generator);
    }
    for (unsigned int i = 0; i < mask_len; i++) {
        hMask[i] = dist(generator);
    }

    // Device arrays
    float *dImage;
    float *dOutput;
    float *dMask;
    cudaMalloc((void **)&dImage, (size_t)n * sizeof(float));
    cudaMalloc((void **)&dOutput, (size_t)n * sizeof(float));
    cudaMalloc((void **)&dMask, mask_len * sizeof(float));
    cudaMemcpy(dImage, hImage, (size_t)n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dMask, hMask, mask_len * sizeof(float), cudaMemcpyHostToDevice);

    // Time the stencil call with CUDA events
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    stencil(dImage, dMask, dOutput, n, R, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(hOutput, dOutput, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", hOutput[n - 1]);
    std::printf("%f\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dImage);
    cudaFree(dOutput);
    cudaFree(dMask);
    delete[] hImage;
    delete[] hOutput;
    delete[] hMask;
    return 0;
}
