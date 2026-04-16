#include <stdio.h>
#include <cuda_runtime.h>
#include <time.h>

#define BLOCK_SIZE 8
#define N 24  

__global__ void update_kernel(const float* uold, float* unew, const float koeff, const int ncells){
	__shared__ float u_shared[BLOCK_SIZE + 2];

	const int g_idx = blockIdx.x * blockDim.x + threadIdx.x + 1;
	const int s_idx = threadIdx.x + 1;

	if (g_idx > ncells)
		return;

	u_shared[s_idx] = uold[g_idx];

	if (threadIdx.x == 0)
		u_shared[0] = uold[g_idx-1];
	if (threadIdx.x == blockDim.x-1 || g_idx == ncells)
		u_shared[s_idx+1] = uold[g_idx + 1];

    __syncthreads();

    if (g_idx > 0 && g_idx < N - 1)
        unew[g_idx] = u_shared[s_idx] + koeff * (u_shared[s_idx + 1] - 2. * u_shared[s_idx] + u_shared[s_idx - 1]);
}

__global__ void update_kernel_g(const float* uold, float* unew, const float koeff, const int ncells, const float g0, const float gn) {
    __shared__ float u_shared[BLOCK_SIZE + 2];

    const int g_idx = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int s_idx = threadIdx.x + 1;

    if (g_idx > ncells)
        return;

    u_shared[s_idx] = uold[g_idx];

    if (threadIdx.x == 0)
        u_shared[0] = g0;
    if (threadIdx.x == blockDim.x - 1 || g_idx == ncells)
        u_shared[s_idx + 1] = gn;

    __syncthreads();

    if (g_idx > 0 && g_idx < N - 1)
        unew[g_idx] = u_shared[s_idx] + koeff * (u_shared[s_idx + 1] - 2. * u_shared[s_idx] + u_shared[s_idx - 1]);
}

__global__ void update_kernel_pad(const float* uold, float* unew, float koeff, int n) {
 
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > n) return;
    unew[i] = uold[i] + koeff * (uold[i + 1] - 2.0f * uold[i] + uold[i - 1]);
}

int run1() {
    const float koef = 0.4f;
    const size_t size = N * sizeof(float);

    float* h_u = new float[N];
    float* h_u_new = new float[N];

    for (int i = 0; i < N; ++i) 
        h_u[i] = 15.0f;

    h_u[0] = 30.0f;
    h_u[N - 1] = 0.0f;

    float* d_u, * d_u_new;
    cudaMalloc((void**)&d_u, size);
    cudaMalloc((void**)&d_u_new, size);

    cudaMemcpy(d_u, h_u, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u_new, h_u, size, cudaMemcpyHostToDevice);

    dim3 threads(BLOCK_SIZE);
    dim3 blocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    float* d_cur = d_u, * d_next = d_u_new;
    const int steps = 20;

    for (int step = 0; step < steps; ++step) {
        update_kernel << <blocks, threads >> > (d_cur, d_next, koef, N);
        cudaDeviceSynchronize();

        float* temp = d_cur;
        d_cur = d_next;
        d_next = temp;
    }

    cudaMemcpy(h_u_new, d_cur, size, cudaMemcpyDeviceToHost);

    for (int i = 0; i < N; ++i)
        printf("%6.2f ", h_u_new[i]);
    printf("\n");

    cudaFree(d_u);
    cudaFree(d_u_new);
    delete[] h_u;
    delete[] h_u_new;

    return 0;
}

int run2() {
    const float koef = 0.4f;
    const size_t size = N * sizeof(float);

    float* h_u = new float[N];
    float* h_u_new = new float[N];

    for (int i = 0; i < N; ++i)
        h_u[i] = 15.0f;

    h_u[0] = 30.0f;
    h_u[N - 1] = 0.0f;

    float* d_u, * d_u_new;
    cudaMalloc((void**)&d_u, size);
    cudaMalloc((void**)&d_u_new, size);

    cudaMemcpy(d_u, h_u, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u_new, h_u, size, cudaMemcpyHostToDevice);

    dim3 threads(BLOCK_SIZE);
    dim3 blocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    float* d_cur = d_u, * d_next = d_u_new;
    const int steps = 20;

    for (int step = 0; step < steps; ++step) {
        update_kernel_g << <blocks, threads >> > (d_cur, d_next, koef, N, 30.0f, 0.0f);
        cudaDeviceSynchronize();

        float* temp = d_cur;
        d_cur = d_next;
        d_next = temp;
    }

    cudaMemcpy(h_u_new, d_cur, size, cudaMemcpyDeviceToHost);

    for (int i = 0; i < N; ++i)
        printf("%6.2f ", h_u_new[i]);
    printf("\n");

    cudaFree(d_u);
    cudaFree(d_u_new);
    delete[] h_u;
    delete[] h_u_new;

    return 0;
}

int run3() {
    const float koef = 0.4f;
    const int N_PAD = N; 
    const size_t size_pad = N_PAD * sizeof(float);

    float* h_pad = new float[N_PAD];
    float* h_res = new float[N];

    for (int i = 1; i <= N; ++i) h_pad[i] = 15.0f;
 
    h_pad[0] = 30.0f;
    h_pad[N -1] = 0.0f;

    float* d_cur, * d_next;
    cudaMalloc((void**)&d_cur, size_pad);
    cudaMalloc((void**)&d_next, size_pad);

    cudaMemcpy(d_cur, h_pad, size_pad, cudaMemcpyHostToDevice);
    cudaMemcpy(d_next, h_pad, size_pad, cudaMemcpyHostToDevice);

    dim3 threads(BLOCK_SIZE);
    dim3 blocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    float* d_cur_ptr = d_cur;
    float* d_next_ptr = d_next;

    const float g0 = 30.0f;
    const float gn = 0.0f;
    const int steps = 20;

    for (int step = 0; step < steps; ++step) {
        cudaMemcpy(&d_cur_ptr[0], &g0, sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(&d_cur_ptr[N - 1], &gn, sizeof(float), cudaMemcpyHostToDevice);

        update_kernel_pad << <blocks, threads >> > (d_cur_ptr, d_next_ptr, koef, N);
        cudaDeviceSynchronize();

        float* temp = d_cur_ptr;
        d_cur_ptr = d_next_ptr;
        d_next_ptr = temp;
    }

    cudaMemcpy(h_res, &d_cur_ptr[1], N * sizeof(float), cudaMemcpyDeviceToHost);

    printf("Run3 (Padding): ");
    for (int i = 0; i < N; ++i)
        printf("%6.2f ", h_res[i]);
    printf("\n");

    cudaFree(d_cur);
    cudaFree(d_next);
    delete[] h_pad;
    delete[] h_res;
    return 0;
}
int main() {
    clock_t start = clock();
    run1();
    clock_t end = clock();
    clock_t start1 = clock();
    run2();
    clock_t end1 = clock();
    clock_t start2 = clock();
    run3();
    clock_t end2 = clock();

    double seconds = (double)(end - start) / CLOCKS_PER_SEC;
    double seconds1 = (double)(end1 - start1) / CLOCKS_PER_SEC;
    double seconds2 = (double)(end2 - start2) / CLOCKS_PER_SEC;
    printf("time no: %f sec \n", seconds);
    printf("time gran: %f sec \n", seconds1);
    printf("time pad: %f sec \n", seconds2);

    return 0;
}