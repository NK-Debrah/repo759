#include "stencil.cuh"

// Each thread computes one element of output. Dynamic shared memory holds, in order:
//   the whole mask (2R + 1 floats),
//   the image elements this block needs (blockDim.x + 2R floats, out-of-range = 1),
//   this block's output elements (blockDim.x floats) before they go to global memory.
__global__ void stencil_kernel(const float *image, const float *mask, float *output, unsigned int n,
                               unsigned int R) {
    extern __shared__ float shmem[];
    unsigned int mask_len = 2 * R + 1;
    unsigned int tile_len = blockDim.x + 2 * R;
    float *s_mask = shmem;
    float *s_image = s_mask + mask_len;
    float *s_output = s_image + tile_len;

    unsigned int tid = threadIdx.x;
    long long i = (long long)blockIdx.x * blockDim.x + tid;

    // Load the mask
    for (unsigned int j = tid; j < mask_len; j += blockDim.x) {
        s_mask[j] = mask[j];
    }

    // Load image[blockStart - R .. blockStart + blockDim.x + R - 1]; outside [0, n) counts as 1
    long long base = (long long)blockIdx.x * blockDim.x - R;
    for (unsigned int j = tid; j < tile_len; j += blockDim.x) {
        long long g = base + j;
        s_image[j] = (g < 0 || g >= (long long)n) ? 1.0f : image[g];
    }

    __syncthreads();

    if (i < n) {
        // s_image[tid + k] is image[i + k - R], and s_mask[k] is mask[(k - R) + R]
        float sum = 0.0f;
        for (unsigned int k = 0; k < mask_len; k++) {
            sum += s_image[tid + k] * s_mask[k];
        }
        s_output[tid] = sum;
        output[i] = s_output[tid];
    }
}

__host__ void stencil(const float *image, const float *mask, float *output, unsigned int n,
                      unsigned int R, unsigned int threads_per_block) {
    unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;
    size_t shmem_bytes = ((2 * R + 1) + (threads_per_block + 2 * R) + threads_per_block) * sizeof(float);
    stencil_kernel<<<num_blocks, threads_per_block, shmem_bytes>>>(image, mask, output, n, R);
    cudaDeviceSynchronize();
}
