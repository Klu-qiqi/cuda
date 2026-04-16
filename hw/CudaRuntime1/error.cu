// Компилируем с ключом -DCUDA_DEBUG для включения проверок
#ifndef CUDA_DEBUG
#define CUDART_CHECK(call) call
#else
#define CUDART_CHECK(call) cuda_error_check((call), __FILE__, __LINE__)

static inline void cuda_error_check(cudaError_t err,
    const char* file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA check failed at %s:%d: %s\n",
            file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}
#endif

// Запуск синхронной функции, которая возвращает код ошибок
CUDART_CHECK(cudaMalloc(&devptr, N * sizeof(float)));

// Kernel запуск асинхронные, поэтому нужно проверять cudaGetLastError()
kernel << <grid, block> (args);
CUDART_CHECK(cudaGetLastError());