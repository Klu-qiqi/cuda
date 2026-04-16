#include <stdio.h>
#include <cuda_runtime.h>


__global__ void hello_kernel()
{
    printf("hello from GPU %d out of %d of block %d out of %d \n",
        threadIdx.x, blockDim.x, blockIdx.x, gridDim.x);
}

int main(int argc, char* argv[])
{
    const int num_t = 3;
    const int num_b = 3;
    hello_kernel <<< num_b, num_t >>> ();
    cudaDeviceSynchronize();
    return 0;
}

