// cuda_cfar.cu - CUDA kernels for CA-CFAR (naive and shared-memory tiled) and OS-CFAR.
//
// Model: ONE GPU THREAD PER MAP CELL. Thread (x, y) of block (bx, by) handles
//   column c = bx * blockDim.x + x,  row r = by * blockDim.y + y.
// Each call does: copy map to GPU -> run kernel -> copy mask back. Each stage is timed
// with CUDA events so we can see how much of the GPU time is just moving data.
#include "cfar/cuda_cfar.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

// Every CUDA call returns an error code; turn failures into C++ exceptions with the
// file and line, so a problem is reported immediately instead of giving wrong results.
#define CUDA_CHECK(call)                                                                       \
    do {                                                                                       \
        const cudaError_t err_ = (call);                                                       \
        if (err_ != cudaSuccess) {                                                             \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err_) +  \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));     \
        }                                                                                      \
    } while (0)

namespace cfar {

namespace {

// Window geometry passed to kernels by value (lands in fast constant/parameter memory).
struct DevWindow {
    int guardR, guardD, outerR, outerD;
};

DevWindow toDev(const WindowConfig& w) { return DevWindow{w.guardR, w.guardD, w.outerR(), w.outerD()}; }

__device__ __forceinline__ bool isBorder(int r, int c, int R, int C, const DevWindow& w) {
    return r < w.outerR || r >= R - w.outerR || c < w.outerD || c >= C - w.outerD;
}

__device__ __forceinline__ bool isGuard(int dr, int dc, const DevWindow& w) {
    return abs(dr) <= w.guardR && abs(dc) <= w.guardD;
}

// Threshold and decision, written with explicit round-to-nearest multiplies so the compiler
// cannot fuse them differently from the CPU (no fast-math anywhere in this project).
__device__ __forceinline__ unsigned char decide(float cut, float sum, float invN, float alpha) {
    const float t = __fmul_rn(alpha, __fmul_rn(sum, invN));
    return cut > t ? 1 : 0;   // strict >
}

// ---------------------------------------------------------------- CA, naive
// Each thread reads its training cells directly from global memory. Neighbouring
// threads read overlapping windows, so every map value is fetched ~112 times
// (the L1/L2 caches absorb much of this).
__global__ void caNaiveKernel(const float* __restrict__ in, unsigned char* __restrict__ mask,
                              int R, int C, DevWindow w, float alpha, float invN) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= R || c >= C) return;                         // threads past the map edge do nothing
    const size_t i = static_cast<size_t>(r) * C + c;
    if (isBorder(r, c, R, C, w)) { mask[i] = 2; return; }

    float sum = 0.0f;                                     // same order as the CPU: rows, then columns
    for (int dr = -w.outerR; dr <= w.outerR; ++dr) {
        const float* row = in + static_cast<size_t>(r + dr) * C + c;
        for (int dc = -w.outerD; dc <= w.outerD; ++dc) {
            if (isGuard(dr, dc, w)) continue;
            sum += row[dc];
        }
    }
    mask[i] = decide(in[i], sum, invN, alpha);
}

// ---------------------------------------------------------------- CA, shared-memory tiled
// Step 1: all threads of the block cooperatively copy the block's area PLUS a halo of
//         outerR rows / outerD columns on each side into shared memory (one global read
//         per value instead of ~112).
// Step 2: __syncthreads() - wait until the whole tile is loaded.
// Step 3: each thread sums its window from shared memory, same order as the CPU.
__global__ void caTiledKernel(const float* __restrict__ in, unsigned char* __restrict__ mask,
                              int R, int C, DevWindow w, float alpha, float invN) {
    extern __shared__ float tile[];
    const int tileW = blockDim.x + 2 * w.outerD;
    const int tileH = blockDim.y + 2 * w.outerR;
    const int rowStart = blockIdx.y * blockDim.y - w.outerR;   // map row of tile row 0
    const int colStart = blockIdx.x * blockDim.x - w.outerD;   // map column of tile column 0
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nThreads = blockDim.x * blockDim.y;

    // Consecutive threads load consecutive columns -> coalesced global reads.
    for (int t = tid; t < tileW * tileH; t += nThreads) {
        const int gr = rowStart + t / tileW;
        const int gc = colStart + t % tileW;
        tile[t] = (gr >= 0 && gr < R && gc >= 0 && gc < C) ? in[static_cast<size_t>(gr) * C + gc] : 0.0f;
    }
    __syncthreads();   // must be reached by ALL threads of the block, so no early return above

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= R || c >= C) return;
    const size_t i = static_cast<size_t>(r) * C + c;
    if (isBorder(r, c, R, C, w)) { mask[i] = 2; return; }

    const int ty = threadIdx.y + w.outerR;   // this thread's CUT inside the tile
    const int tx = threadIdx.x + w.outerD;
    float sum = 0.0f;
    for (int dr = -w.outerR; dr <= w.outerR; ++dr) {
        const float* row = tile + (ty + dr) * tileW + tx;
        for (int dc = -w.outerD; dc <= w.outerD; ++dc) {
            if (isGuard(dr, dc, w)) continue;
            sum += row[dc];
        }
    }
    mask[i] = decide(tile[ty * tileW + tx], sum, invN, alpha);
}

// ---------------------------------------------------------------- OS
// Each thread copies its N training values into a private array, then finds the k-th
// smallest. Because k = 84 of 112 is near the top, it is cheaper to find the
// (N-k+1)-th LARGEST: repeat "find the maximum, remove it" N-k+1 = 29 times; the last
// maximum found is the answer. ~29 x 112 comparisons per cell, no sorting, no recursion.
// The private array is too big for registers, so it lives in "local memory" (cached).
__global__ void osKernel(const float* __restrict__ in, unsigned char* __restrict__ mask,
                         int R, int C, DevWindow w, int N, int k, float alpha) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= R || c >= C) return;
    const size_t i = static_cast<size_t>(r) * C + c;
    if (isBorder(r, c, R, C, w)) { mask[i] = 2; return; }

    float buf[kCudaMaxTraining];
    int n = 0;
    for (int dr = -w.outerR; dr <= w.outerR; ++dr) {
        const float* row = in + static_cast<size_t>(r + dr) * C + c;
        for (int dc = -w.outerD; dc <= w.outerD; ++dc) {
            if (isGuard(dr, dc, w)) continue;
            buf[n++] = row[dc];
        }
    }
    float kth = 0.0f;
    const int passes = N - k + 1;
    for (int p = 0; p < passes; ++p) {
        int best = 0;
        float bestVal = buf[0];
        for (int j = 1; j < N; ++j) {
            if (buf[j] > bestVal) { bestVal = buf[j]; best = j; }
        }
        kth = bestVal;
        buf[best] = -1.0f;   // powers are >= 0, so a removed value is never picked again
    }
    const float t = __fmul_rn(alpha, kth);
    mask[i] = in[i] > t ? 1 : 0;
}

// ---------------------------------------------------------------- host side

// Device buffers are kept between calls, so repeated benchmark runs do not pay for
// cudaMalloc each time (allocation is not part of what we want to measure).
struct DeviceBuffers {
    float* in = nullptr;
    unsigned char* mask = nullptr;
    size_t capacity = 0;   // number of cells
    void ensure(size_t cells) {
        if (cells <= capacity) return;
        release();
        CUDA_CHECK(cudaMalloc(&in, cells * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&mask, cells));
        capacity = cells;
    }
    void release() {
        if (in) cudaFree(in);
        if (mask) cudaFree(mask);
        in = nullptr; mask = nullptr; capacity = 0;
    }
};

DeviceBuffers& buffers() {
    static DeviceBuffers b;   // freed automatically when the program exits
    return b;
}

struct Events {
    cudaEvent_t e[4];
    Events() { for (auto& x : e) CUDA_CHECK(cudaEventCreate(&x)); }
    ~Events() { for (auto& x : e) cudaEventDestroy(x); }
};

// Runs copy -> launch -> copy back and fills timing. `launch` starts the kernel.
template <typename Launch>
void runOnGpu(const MapF& in, std::vector<std::uint8_t>& mask, GpuTiming* timing, Launch launch) {
    if (in.rows <= 0 || in.cols <= 0) throw std::invalid_argument("CUDA CFAR: empty map");
    const size_t cells = in.size();
    DeviceBuffers& b = buffers();
    b.ensure(cells);
    mask.resize(cells);

    Events ev;
    CUDA_CHECK(cudaEventRecord(ev.e[0]));
    CUDA_CHECK(cudaMemcpy(b.in, in.data.data(), cells * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev.e[1]));
    launch(b.in, b.mask);
    CUDA_CHECK(cudaGetLastError());              // catches bad launch configurations
    CUDA_CHECK(cudaEventRecord(ev.e[2]));
    CUDA_CHECK(cudaMemcpy(mask.data(), b.mask, cells, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev.e[3]));
    CUDA_CHECK(cudaEventSynchronize(ev.e[3]));   // also reports errors that happened inside the kernel

    if (timing) {
        CUDA_CHECK(cudaEventElapsedTime(&timing->h2dMs, ev.e[0], ev.e[1]));
        CUDA_CHECK(cudaEventElapsedTime(&timing->kernelMs, ev.e[1], ev.e[2]));
        CUDA_CHECK(cudaEventElapsedTime(&timing->d2hMs, ev.e[2], ev.e[3]));
    }
}

dim3 gridFor(const MapF& in, dim3 block) {
    return dim3((static_cast<unsigned>(in.cols) + block.x - 1) / block.x,
                (static_cast<unsigned>(in.rows) + block.y - 1) / block.y);
}

void checkWindowForGpu(const WindowConfig& w) {
    if (w.guardR < 0 || w.guardD < 0 || w.trainR < 0 || w.trainD < 0 || w.trainingCount() <= 0) {
        throw std::invalid_argument("CUDA CFAR: invalid window");
    }
}

}  // namespace

bool cudaAvailable() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::string cudaDeviceSummary() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s, %d SMs, %.1f GB, compute capability %d.%d", p.name,
                  p.multiProcessorCount, static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                  p.major, p.minor);
    return buf;
}

void caCfarCuda(const MapF& in, const WindowConfig& w, float alpha, std::vector<std::uint8_t>& mask,
                CaKernel kernel, GpuTiming* timing) {
    checkWindowForGpu(w);
    const DevWindow dw = toDev(w);
    const float invN = 1.0f / static_cast<float>(w.trainingCount());   // same value as the CPU
    const int R = in.rows, C = in.cols;

    if (kernel == CaKernel::Naive) {
        const dim3 block(16, 16);
        const dim3 grid = gridFor(in, block);
        runOnGpu(in, mask, timing, [&](const float* dIn, unsigned char* dMask) {
            caNaiveKernel<<<grid, block>>>(dIn, dMask, R, C, dw, alpha, invN);
        });
    } else {
        const dim3 block = kernel == CaKernel::Tiled16x16 ? dim3(16, 16) : dim3(32, 8);
        const dim3 grid = gridFor(in, block);
        const size_t shared = (block.x + 2u * dw.outerD) * (block.y + 2u * dw.outerR) * sizeof(float);
        if (shared > 48u * 1024u) throw std::invalid_argument("CUDA tiled CA: window too large for shared memory");
        runOnGpu(in, mask, timing, [&](const float* dIn, unsigned char* dMask) {
            caTiledKernel<<<grid, block, shared>>>(dIn, dMask, R, C, dw, alpha, invN);
        });
    }
}

void osCfarCuda(const MapF& in, const WindowConfig& w, int k, float alpha,
                std::vector<std::uint8_t>& mask, GpuTiming* timing) {
    checkWindowForGpu(w);
    const int N = w.trainingCount();
    if (N > kCudaMaxTraining) throw std::invalid_argument("CUDA OS-CFAR: at most 128 training cells supported");
    if (k < 1 || k > N) throw std::invalid_argument("CUDA OS-CFAR: need 1 <= k <= N");
    const DevWindow dw = toDev(w);
    const int R = in.rows, C = in.cols;
    const dim3 block(16, 16);
    const dim3 grid = gridFor(in, block);
    runOnGpu(in, mask, timing, [&](const float* dIn, unsigned char* dMask) {
        osKernel<<<grid, block>>>(dIn, dMask, R, C, dw, N, k, alpha);
    });
}

}  // namespace cfar
