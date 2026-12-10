// cuda_cfar.hpp - GPU (CUDA) CFAR detectors. Plain C++ interface: the program and the
// tests call these like normal functions; all CUDA details stay inside cuda_cfar.cu.
//
// Every function follows the same contract as the CPU reference (cfar.hpp) and must
// produce exactly the same mask (0 = no detection, 1 = detection, 2 = untested).
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "cfar/cfar.hpp"
#include "cfar/types.hpp"

namespace cfar {

// How the CA kernel reads its neighbours.
enum class CaKernel {
    Naive,       // every thread reads its 112 training cells straight from global memory
    Tiled16x16,  // block of 16x16 threads first copies a 26x26 tile (block + halo) into shared memory
    Tiled32x8    // block of 32x8 threads, tile 42x18 (wider rows -> better coalesced loads)
};

// Time spent in each stage of one GPU call, measured with CUDA events (milliseconds).
struct GpuTiming {
    float h2dMs = 0.0f;     // copy map host -> device
    float kernelMs = 0.0f;  // the kernel itself
    float d2hMs = 0.0f;     // copy mask device -> host
    float totalMs() const { return h2dMs + kernelMs + d2hMs; }
};

// Largest training-cell count the OS kernel supports (per-thread array size).
constexpr int kCudaMaxTraining = 128;

bool cudaAvailable();               // true if a CUDA GPU can be used
std::string cudaDeviceSummary();    // e.g. "NVIDIA GeForce RTX ..., 36 SMs, 8.0 GB, compute 12.0"

void caCfarCuda(const MapF& in, const WindowConfig& w, float alpha, std::vector<std::uint8_t>& mask,
                CaKernel kernel = CaKernel::Naive, GpuTiming* timing = nullptr);
void osCfarCuda(const MapF& in, const WindowConfig& w, int k, float alpha,
                std::vector<std::uint8_t>& mask, GpuTiming* timing = nullptr);

}  // namespace cfar
