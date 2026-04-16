#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/reduce.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>

#define CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
        exit(EXIT_FAILURE); \
    } \
}


constexpr int N = 1 << 16;              
constexpr int BLOCK_SIZE = 128;         
constexpr int NUM_BLOCKS = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
constexpr int ITERATIONS = 100;          

__global__ void naiveReduce(const float* d_in, float* d_partial, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float sum = 0.0f;

    for (int i = tid; i < n; i += stride) {
        sum += d_in[i];
    }
    d_partial[blockIdx.x] = sum;
}

__global__ void sharedReduce(const float* d_in, float* d_partial, int n) {
    __shared__ float sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float sum = 0.0f;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        sum += d_in[i];
    }

    sdata[tid] = sum;
    __syncthreads();

    // дерево редукции
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) d_partial[blockIdx.x] = sdata[0];
}

__global__ void shuffleReduce(const float* d_in, float* d_partial, int n) {
    __shared__ float warpSums[32];
    int tid = threadIdx.x;
    int warpId = tid / 32;
    int laneId = tid % 32;
    float sum = 0.0f;
    int stride = blockDim.x * gridDim.x;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        sum += d_in[i];
    }

    // Редукция внутри варпа
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (laneId == 0) warpSums[warpId] = sum;
    __syncthreads();

    // Первый варп сворачивает результаты всех варпов блока
    if (warpId == 0 && laneId < (blockDim.x / 32)) {
        float ws = warpSums[laneId];
        for (int offset = 16; offset > 0; offset >>= 1) {
            ws += __shfl_down_sync(0xffffffff, ws, offset);
        }
        if (laneId == 0) d_partial[blockIdx.x] = ws;
    }
}

float runThrust(const float* d_in, int n) {
    return thrust::reduce(thrust::device, d_in, d_in + n, 0.0f, thrust::plus<float>());
}

float timeKernel(void (*kernel)(const float*, float*, int),
    const float* d_in, float* d_partial, int n,
    int blocks, int threads) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float total_ms = 0.0f;
    for (int i = 0; i < ITERATIONS; ++i) {
        CHECK(cudaEventRecord(start));
        kernel << <blocks, threads >> > (d_in, d_partial, n);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_ms += ms;
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return total_ms / ITERATIONS;
}

int main() {
    std::cout << "elenment: " << N << " (" << N * sizeof(float) / 1024.0 / 1024 << " mb)\n";
    std::cout << "size block: " << BLOCK_SIZE << ", grid: " << NUM_BLOCKS << "\n";

    std::vector<float> h_in(N);
    for (int i = 0; i < N; ++i) {
        h_in[i] = 1.0f + (i % 100) * 0.01f; 
    }

    float* d_in, * d_partial;
    CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CHECK(cudaMalloc(&d_partial, NUM_BLOCKS * sizeof(float)));
    CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    double h_ref = 0.0;
    for (float v : h_in) h_ref += v;

    float t_naive = timeKernel(naiveReduce, d_in, d_partial, N, NUM_BLOCKS, BLOCK_SIZE);
    float t_shared = timeKernel(sharedReduce, d_in, d_partial, N, NUM_BLOCKS, BLOCK_SIZE);
    float t_shuffle = timeKernel(shuffleReduce, d_in, d_partial, N, NUM_BLOCKS, BLOCK_SIZE);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float thrust_total = 0.0f;
    for (int i = 0; i < ITERATIONS; ++i) {
        CHECK(cudaEventRecord(start));
        runThrust(d_in, N);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        thrust_total += ms;
    }
    float t_thrust = thrust_total / ITERATIONS;
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    std::vector<float> h_partial(NUM_BLOCKS);
    float h_naive, h_shared, h_shuffle, h_thrust;

    CHECK(cudaMemcpy(h_partial.data(), d_partial, NUM_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost));
    h_naive = 0.0f; for (auto v : h_partial) h_naive += v;

    sharedReduce << <NUM_BLOCKS, BLOCK_SIZE >> > (d_in, d_partial, N);
    CHECK(cudaMemcpy(h_partial.data(), d_partial, NUM_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost));
    h_shared = 0.0f; for (auto v : h_partial) h_shared += v;

    shuffleReduce << <NUM_BLOCKS, BLOCK_SIZE >> > (d_in, d_partial, N);
    CHECK(cudaMemcpy(h_partial.data(), d_partial, NUM_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost));
    h_shuffle = 0.0f; for (auto v : h_partial) h_shuffle += v;

    h_thrust = runThrust(d_in, N);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << std::left << std::setw(18) << "method"
        << std::setw(12) << "time (ms)"
        << std::setw(16) << "res"
        << "error\n";
   

    auto print_row = [&](const char* name, float time, float res) {
        double err = std::abs(res - h_ref) / h_ref * 100.0;
        std::cout << std::left << std::setw(18) << name
            << std::setw(12) << time
            << std::setw(16) << res
            << err << "%\n";
        };

    print_row("1. Naive", t_naive, h_naive);
    print_row("2. Shared Mem", t_shared, h_shared);
    print_row("3. Warp Shuffle", t_shuffle, h_shuffle);
    print_row("4. Thrust", t_thrust, h_thrust);

    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_partial));
    CHECK(cudaDeviceReset());
    return 0;
}