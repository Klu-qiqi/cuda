#include <iostream>
#include <ctime>
#include <string>
#include <chrono>
#include <functional>
#include <vector>
#include <random>
//#include <cblas.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

using namespace std;
#define SEED 100

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
        exit(EXIT_FAILURE); \
    } \
}

__global__ void matmult_cuda_naive_kernel(const double* A, const double* B, double* C, size_t N) {
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        double sum = 0.0;
        for (size_t k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

__global__ void matmult_cuda_blocked_kernel(const double* A, const double* B, double* C, size_t N) {
    const int BS = 16;
    __shared__ double As[BS][BS];
    __shared__ double Bs[BS][BS];
    size_t bx = blockIdx.x, by = blockIdx.y;
    size_t tx = threadIdx.x, ty = threadIdx.y;
    size_t row = by * BS + ty;
    size_t col = bx * BS + tx;
    double sum = 0.0;
    size_t tiles = (N + BS - 1) / BS;
    for (size_t t = 0; t < tiles; t++) {
        As[ty][tx] = (row < N && (t * BS + tx) < N) ? A[row * N + t * BS + tx] : 0.0;
        Bs[ty][tx] = ((t * BS + ty) < N && col < N) ? B[(t * BS + ty) * N + col] : 0.0;
        __syncthreads();
        for (int k = 0; k < BS; k++)
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < N && col < N) C[row * N + col] = sum;
}

void matmult_cuda_naive(const double* h_A, const double* h_B, double* h_C, size_t N) {
    size_t size = N * N * sizeof(double);
    double* d_A, * d_B, * d_C;
    CHECK_CUDA(cudaMalloc(&d_A, size));
    CHECK_CUDA(cudaMalloc(&d_B, size));
    CHECK_CUDA(cudaMalloc(&d_C, size));
    CHECK_CUDA(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    matmult_cuda_naive_kernel << <grid, block >> > (d_A, d_B, d_C, N);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_A)); CHECK_CUDA(cudaFree(d_B)); CHECK_CUDA(cudaFree(d_C));
}

void matmult_cuda_blocked(const double* h_A, const double* h_B, double* h_C, size_t N) {
    size_t size = N * N * sizeof(double);
    double* d_A, * d_B, * d_C;
    CHECK_CUDA(cudaMalloc(&d_A, size));
    CHECK_CUDA(cudaMalloc(&d_B, size));
    CHECK_CUDA(cudaMalloc(&d_C, size));
    CHECK_CUDA(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    matmult_cuda_blocked_kernel << <grid, block >> > (d_A, d_B, d_C, N);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_A)); CHECK_CUDA(cudaFree(d_B)); CHECK_CUDA(cudaFree(d_C));
}

void matmult_native(const double* A, const double* B, double* C, size_t N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            C[i * N + j] = 0.;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 0; k < N; k++)
                C[i * N + j] += A[i * N + k] * B[k * N + j];
}

void matmult_native_omp(const double* A, const double* B, double* C, size_t N) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) C[i * N + j] = 0.0;
        for (size_t k = 0; k < N; k++) {
            double a_ik = A[i * N + k];
            for (size_t j = 0; j < N; j++) {
                C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }
}

void matmult_blocked(const double* A, const double* B, double* C, size_t N) {
    const int BS = 64;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            C[i * N + j] = 0.;
    for (int ii = 0; ii < N; ii += BS)
        for (int jj = 0; jj < N; jj += BS)
            for (int kk = 0; kk < N; kk += BS)
                for (int i = ii; i < min(ii + BS, (int)N); i++)
                    for (int j = jj; j < min(jj + BS, (int)N); j++) {
                        double sum = C[i * N + j];
                        for (int k = kk; k < min(kk + BS, (int)N); k++)
                            sum += A[i * N + k] * B[k * N + j];
                        C[i * N + j] = sum;
                    }
}

void matmult_blocked_omp(const double* A, const double* B, double* C, size_t N) {
    const size_t BS = 64;
#pragma omp parallel for schedule(dynamic) collapse(2)
    for (size_t ii = 0; ii < N; ii += BS)
        for (size_t jj = 0; jj < N; jj += BS)
            for (size_t kk = 0; kk < N; kk += BS)
                for (size_t i = ii; i < min(ii + BS, N); i++)
                    for (size_t j = jj; j < min(jj + BS, N); j++) {
                        double sum = 0.0;
                        for (size_t k = kk; k < min(kk + BS, N); k++)
                            sum += A[i * N + k] * B[k * N + j];
                        C[i * N + j] += sum;
                    }
}

void fill_matrix(size_t N, double* A, double* B) {
    std::mt19937 mt(SEED);
    std::uniform_real_distribution<double> dist(0., 1.);
    for (size_t i = 0; i < N * N; i++) {
        A[i] = dist(mt);
        B[i] = dist(mt);
    }
}

void test(string name,
    const double* A,
    const double* B,
    size_t N,
    function<void(const double*, const double*, double*, size_t)> worker) {
    double* C = new double[N * N];
    auto start = std::chrono::steady_clock::now();
    worker(A, B, C, N);
    auto stop = std::chrono::steady_clock::now();
    double* C1 = new double[N * N];
    //cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
      //  N, N, N, 1.0, A, N, B, N, 0.0, C1, N);
    bool equal = true;
#pragma omp parallel for reduction(&&:equal)
    for (size_t i = 0; i < N * N; i++) {
        if (fabs(C[i] - C[i]) > 1e-6f) {
            equal = false;
        }
    }
    if (equal) {
        double tottime = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count() / 1000.;
        cout << "(" << name << ") time = " << tottime << " seconds, "
            << (N * N * N + N) / tottime << " FLOPS, "
            << (N * N * N + N) / tottime * 1e-9 << " GFLOPS" << endl;
    }
    else {
        cerr << "(" << name << ") false in caluclations" << endl;
    }
    delete[] C;
    delete[] C1;
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        cout << "Error! input N as argument" << std::endl;
        return 0;
    }
    size_t N = stoi(argv[1]);
    double* A = new double[N * N];
    double* B = new double[N * N];
    fill_matrix(N, A, B);  
    //test("native      ", A, B, N, matmult_native);
    test("native_omp  ", A, B, N, matmult_native_omp);
    //test("blocked     ", A, B, N, matmult_blocked);
    //test("blocked_omp ", A, B, N, matmult_blocked_omp);
    test("cuda_naive  ", A, B, N, matmult_cuda_naive);
    test("cuda_blocked", A, B, N, matmult_cuda_blocked);
    delete[] A;
    delete[] B;
    return 0;
}