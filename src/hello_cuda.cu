// hello_cuda.cu - Phase 0 toolchain test: GPU info + vector addition.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

// Every CUDA call returns an error code. This macro checks it and stops
// the program with a clear message (file + line) if something failed.
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err_ = (call);                                          \
        if (err_ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error in %s at %s:%d: %s\n", #call,  \
                         __FILE__, __LINE__, cudaGetErrorString(err_));     \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)

// KERNEL: runs on the GPU. Every thread executes this same function,
// but each one computes a different index i, so each handles one element.
__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // this thread's global index
    if (i < n) {                                    // the last block may have extra threads
        c[i] = a[i] + b[i];
    }
}

int main() {
    // ---- 1. Find the GPU and print its key properties ----
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::printf("No CUDA-capable GPU found.\n");
        return 1;
    }
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    std::printf("GPU: %s\n", p.name);
    std::printf("  Compute capability:          %d.%d\n", p.major, p.minor);
    std::printf("  Streaming multiprocessors:   %d\n", p.multiProcessorCount);
    std::printf("  Global memory:               %.0f MiB\n",
                p.totalGlobalMem / (1024.0 * 1024.0));
    std::printf("  Max threads per block:       %d\n", p.maxThreadsPerBlock);
    std::printf("  Max threads per SM:          %d\n", p.maxThreadsPerMultiProcessor);
    std::printf("  Warp size:                   %d\n", p.warpSize);
    std::printf("  Shared memory per block:     %zu bytes\n", p.sharedMemPerBlock);
    std::printf("  Shared memory per SM:        %zu bytes\n", p.sharedMemPerMultiprocessor);
    std::printf("  Registers per SM:            %d\n", p.regsPerMultiprocessor);
    std::printf("  L2 cache:                    %d bytes\n\n", p.l2CacheSize);

    // ---- 2. Prepare data on the CPU (the "host") ----
    const int n = 1 << 20;                  // 1,048,576 elements
    const size_t bytes = n * sizeof(float);
    std::vector<float> a(n), b(n), c(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = 2.0f * static_cast<float>(i);
    }

    // ---- 3. Allocate GPU memory and copy inputs to it ----
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, b.data(), bytes, cudaMemcpyHostToDevice));

    // ---- 4. Launch the kernel and time it with CUDA events ----
    const int threadsPerBlock = 256;
    const int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;  // round up
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    vectorAdd<<<blocks, threadsPerBlock>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());          // catches bad launch settings
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));  // wait until the GPU is done
    float kernelMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, start, stop));

    // ---- 5. Copy the result back and check EVERY element ----
    CUDA_CHECK(cudaMemcpy(c.data(), dC, bytes, cudaMemcpyDeviceToHost));
    int errors = 0;
    for (int i = 0; i < n; ++i) {
        if (c[i] != 3.0f * static_cast<float>(i)) ++errors;  // exact for these values
    }

    std::printf("Vector add: %d elements, %d blocks x %d threads\n",
                n, blocks, threadsPerBlock);
    std::printf("Kernel time: %.3f ms (first launch, includes warm-up)\n", kernelMs);
    std::printf("Mismatches: %d\n", errors);
    std::printf("%s\n", errors == 0 ? "PASSED" : "FAILED");

    // ---- 6. Clean up ----
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return errors == 0 ? 0 : 1;
}
