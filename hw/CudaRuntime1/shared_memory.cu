#include <stdio.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 5
#define N 24

__global__ void update_kernel_old(const float* uold, float* unew,
 const float alpha_dt_dx2, const int ncells)
{

	 const int g_idx = blockIdx.x * blockDim.x + threadIdx.x + 1;

	 unew[g_idx] = unew[g_idx] + alpha_dt_dx2 
	 * (unew[g_idx + 1] - 2.0f * unew[g_idx]
	 + unew[g_idx - 1]);
}

__global__ void update_kernel(const float* uold, float* unew,
 const float alpha_dt_dx2, const int ncells)
{
	 __shared__ float u_shared[BLOCK_SIZE + 2];
	 
	 const int g_idx = blockIdx.x * blockDim.x + threadIdx.x + 1;
	 const int s_idx = threadIdx.x + 1;
	 if (g_idx > ncells)
	 return;
	 u_shared[s_idx] = uold[g_idx];
	 if (threadIdx.x == 0)
	 u_shared[0] = uold[g_idx - 1];
	 
	 if (threadIdx.x == blockDim.x - 1 || g_idx == ncells)
	 u_shared[s_idx + 1] = uold[g_idx + 1];
	 __syncthreads();
	 
	 unew[g_idx] = u_shared[s_idx] + alpha_dt_dx2 
	 * (u_shared[s_idx + 1] - 2.0f * u_shared[s_idx]
	 + u_shared[s_idx - 1]);
}

int main(int argc, char* argv[])
{
	float* h_u = (float*) malloc((N+2)*sizeof(float));
	float * d_uOld; 
	float * d_uNew; 

	cudaMalloc(&d_uOld, (N+2)*sizeof(float));
	cudaMalloc(&d_uNew, (N+2)*sizeof(float));

	for (int i=0; i< N+1; i++){
		h_u[i] = 0;
	}
	h_u[N+1] = 10; 

	float alpha_dt_dx2 = 0.1;

	cudaMemcpy(d_uOld, h_u, (N+2)*sizeof(float), cudaMemcpyHostToDevice);


    const int num_threads = BLOCK_SIZE;
    const int num_blocks = (N+1) / BLOCK_SIZE;

    for (int i=0; i<1000; i++){
    	if (i%2==0)
    		update_kernel<<<num_blocks, num_threads>>>(d_uOld, d_uNew, alpha_dt_dx2, N);
    	else
    		update_kernel<<<num_blocks, num_threads>>>(d_uNew, d_uOld, alpha_dt_dx2, N);
    	//printf("%d\n", i);
    	cudaError_t err = cudaGetLastError();
	    if (err != cudaSuccess) {
	        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
	    }
	}

	cudaMemcpy(h_u, d_uOld, (N+2)*sizeof(float), cudaMemcpyDeviceToHost);
	for (int i=0; i< N+2; i++){
		printf("%g ", h_u[i]);
	}
	printf("\n");

    

    cudaDeviceSynchronize();

    return 0;
}