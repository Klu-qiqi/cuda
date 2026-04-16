#include <cuda_runtime.h>
#include <cuda.h>
#include <iostream>

int main() {
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);

    int runtimeVersion;
    cudaRuntimeGetVersion(&runtimeVersion);
    std::cout << "Compile-time CUDA Version: " << CUDA_VERSION << std::endl;
    std::cout << "Runtime CUDA Version: " << runtimeVersion << std::endl;

    std::cout << "Number of CUDA devices: " << deviceCount << "\n\n";

    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);

        std::cout << "=== Device " << i << " ===\n";
        std::cout << "Name: " << prop.name << "\n";
        std::cout << "Compute capability: " << prop.major << "." << prop.minor << "\n";
        std::cout << "Total global memory: " << prop.totalGlobalMem / (1024 * 1024) << " MB\n";
        std::cout << "Shared memory per block: " << prop.sharedMemPerBlock / 1024 << " KB\n";
        std::cout << "Registers per block: " << prop.regsPerBlock << "\n";
        std::cout << "Warp size: " << prop.warpSize << "\n";
        std::cout << "Memory bus width (bits): " << prop.memoryBusWidth << "\n";
        std::cout << "Multiprocessor count: " << prop.multiProcessorCount << "\n";
        std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << "\n";
        std::cout << "Max threads per multiprocessor: " << prop.maxThreadsPerMultiProcessor << "\n";
        std::cout << "Max threads dim: "
                  << prop.maxThreadsDim[0] << ", "
                  << prop.maxThreadsDim[1] << ", "
                  << prop.maxThreadsDim[2] << "\n";
        std::cout << "Max grid size: "
                  << prop.maxGridSize[0] << ", "
                  << prop.maxGridSize[1] << ", "
                  << prop.maxGridSize[2] << "\n";
        std::cout << "Total constant memory: " << prop.totalConstMem / 1024 << " KB\n";
        std::cout << "Texture alignment: " << prop.textureAlignment << "\n";
        std::cout << "Integrated: " << prop.integrated << "\n";
        std::cout << "Can map host memory: " << prop.canMapHostMemory << "\n";
        std::cout << "Concurrent kernels: " << prop.concurrentKernels << "\n";
        std::cout << "ECC enabled: " << prop.ECCEnabled << "\n";
        std::cout << "PCI Bus ID: " << prop.pciBusID << "\n";
        std::cout << "PCI Device ID: " << prop.pciDeviceID << "\n";
        std::cout << "L2 cache size: " << prop.l2CacheSize / 1024 << " KB\n";
        std::cout << "Max threads per multiprocessor: " << prop.maxThreadsPerMultiProcessor << "\n";

        #if CUDA_VERSION < 13000
          std::cout << "Memory clock rate (KHz): " << prop.memoryClockRate << "\n";
          std::cout << "Clock rate: " << prop.clockRate / 1000 << " MHz\n";
          std::cout << "Device overlap: " << prop.deviceOverlap << "\n";
          std::cout << "Kernel execution timeout enabled: " << prop.kernelExecTimeoutEnabled << "\n";
        #endif

        std::cout << "\n";
    }

    return 0;
}
