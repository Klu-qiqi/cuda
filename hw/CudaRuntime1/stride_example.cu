#include <iostream>
#include <cuda_runtime.h>

#define N (1 << 24) // ~16 млн элементов

__global__ void kernel_stride(float* in, float* out, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int strided_idx = (idx * stride) % N;
    out[idx] = 2.0f * in[strided_idx];
}

void run(int stride) {
    float *in, *out;
    cudaMalloc(&in, N * sizeof(float));
    cudaMalloc(&out, N * sizeof(float));

    // просто заполняем
    cudaMemset(in, 1, N * sizeof(float));

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    kernel_stride<<<gridSize, blockSize>>>(in, out, stride);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << "Stride = " << stride << " time: " << ms << " ms\n";

    cudaFree(in);
    cudaFree(out);
}

int main() {
    run(1);  // coalesced
    run(4);  // хуже
    run(8);  // ещё хуже
}