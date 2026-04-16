#include <stdio.h>
#include <cuda_runtime.h>
#include <time.h>
#include <omp.h>

__global__ void add_vector(float* a, float* b, float* c) {
	const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	c[idx] = a[idx] + b[idx];
}

int main(void) {
	int n = 200000000;
	float* a = new float[n], * dev_a;
	float* b = new float[n], * dev_b;
	float* c = new float[n], * dev_c;

	int size = n * sizeof(float);
	for (size_t i = 0; i < n; i++) {
		a[i] = i;
		b[i] = i;
	}
	const int block_size = 256;
	int num_blocks = (n + block_size - 1) / block_size;

	cudaMalloc((void**)&dev_a, size);
	cudaMalloc((void**)&dev_b, size);
	cudaMalloc((void**)&dev_c, size);
	
	clock_t start = clock();
	cudaMemcpy(dev_a, a, size, cudaMemcpyHostToDevice);
	cudaMemcpy(dev_b, b, size, cudaMemcpyHostToDevice);
	clock_t start1 = clock();
	add_vector <<< num_blocks, block_size >>> (dev_a, dev_b, dev_c);
	cudaDeviceSynchronize(); 
	clock_t end1 = clock();
	cudaMemcpy(c, dev_c, size, cudaMemcpyDeviceToHost);
	cudaFree(dev_a);
	cudaFree(dev_b);
	cudaFree(dev_c);
	clock_t end = clock();

	for (int i = 0; i < 4; i++)
		printf("c[%d] = %.1f (check: %.1f)\n", i, c[i], a[i] + b[i]);
	double seconds = (double)(end - start) / CLOCKS_PER_SEC;
	double seconds1 = (double)(end1 - start1) / CLOCKS_PER_SEC;
	printf("time: %f sec GPU (solv %f)\n", seconds, seconds1);

	start = clock();
#pragma omp parallel for
	for (int i = 0; i < n; ++i)
		c[i] = a[i] + b[i];
	end = clock();
	seconds = (double)(end - start) / CLOCKS_PER_SEC;
	printf("time: %f sec CPU\n", seconds);
	return 0;
}