#include <stdio.h>
#include <cuda_runtime.h>
#include <time.h>
#include <omp.h>

#define N (16*16)

__global__ void add_matrix(float* a, float* b, float* c) {
	const size_t col = blockIdx.x * blockDim.x + threadIdx.x;
	const size_t row = blockIdx.y * blockDim.y + threadIdx.y;
	const size_t idx = row * N + col;
	c[idx] = a[idx] + b[idx];
}

int main(void) {
	dim3 treads(2, 2);
	dim3 blocks(N / treads.x, N / treads.y);

	float* a = new float[N], * dev_a;
	float* b = new float[N], * dev_b;
	float* c = new float[N], * dev_c;

	int size = N * sizeof(float);
	for (size_t i = 0; i < N; i++) {
		a[i] = i;
		b[i] = N-i-1;
	}

	cudaMalloc((void**)&dev_a, size);
	cudaMalloc((void**)&dev_b, size);
	cudaMalloc((void**)&dev_c, size);

	cudaMemcpy(dev_a, a, size, cudaMemcpyHostToDevice);
	cudaMemcpy(dev_b, b, size, cudaMemcpyHostToDevice);
	
	add_matrix <<< blocks, treads >>> (dev_a, dev_b, dev_c);
	cudaDeviceSynchronize();
	
	cudaMemcpy(c, dev_c, size, cudaMemcpyDeviceToHost);
	cudaFree(dev_a);
	cudaFree(dev_b);
	cudaFree(dev_c);
	
	for (int i = 0; i < N; i++)
		if (c[i] != a[i] + b[i])
			printf("error");

	return 0;
}