// test_gpu.cpp - checks that every CUDA kernel gives EXACTLY the same mask as the
// sequential CPU reference. Run on the machine with the NVIDIA GPU.
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cfar/cfar.hpp"
#include "cfar/cuda_cfar.hpp"
#include "cfar/generator.hpp"

namespace {
int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

long long mismatches(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size()) return -1;
    long long n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

// Compares all GPU variants with the CPU reference on one map and window.
void compareAll(const std::string& label, const cfar::MapF& m, const cfar::WindowConfig& w, double pfa) {
    const int N = w.trainingCount();
    const int k = cfar::defaultOsRank(N);
    const float aCA = static_cast<float>(cfar::alphaCA(N, pfa));
    const float aOS = static_cast<float>(cfar::alphaOS(N, k, pfa));
    std::vector<std::uint8_t> refCA, refOS, gpu;
    cfar::caCfarSequential(m, w, aCA, refCA);
    cfar::osCfarSequential(m, w, k, aOS, refOS);
    const long long det = cfar::countMask(refCA, cfar::kDetection);

    struct V { const char* name; cfar::CaKernel kind; };
    for (V v : {V{"CA naive", cfar::CaKernel::Naive}, V{"CA tiled 16x16", cfar::CaKernel::Tiled16x16},
                V{"CA tiled 32x8", cfar::CaKernel::Tiled32x8}}) {
        cfar::caCfarCuda(m, w, aCA, gpu, v.kind);
        const long long bad = mismatches(gpu, refCA);
        check(bad == 0, label + ": " + v.name + " = CPU (" + std::to_string(det) + " detections, " +
                            std::to_string(bad) + " mismatches)");
    }
    cfar::osCfarCuda(m, w, k, aOS, gpu);
    const long long bad = mismatches(gpu, refOS);
    check(bad == 0, label + ": OS = CPU (" + std::to_string(cfar::countMask(refOS, cfar::kDetection)) +
                        " detections, " + std::to_string(bad) + " mismatches)");
}

}  // namespace

int main() {
    if (!cfar::cudaAvailable()) {
        std::printf("No CUDA GPU found - GPU tests cannot run on this machine.\n");
        return 1;
    }
    std::printf("GPU: %s\n\n", cfar::cudaDeviceSummary().c_str());
    try {
        const cfar::WindowConfig def;

        // 1) All four scenarios at 512x512, default window.
        for (auto kind : {cfar::ScenarioKind::Noise, cfar::ScenarioKind::Isolated,
                          cfar::ScenarioKind::Masking, cfar::ScenarioKind::Clutter}) {
            cfar::ScenarioConfig cfg;
            cfg.kind = kind;
            cfg.noise.rows = 512; cfg.noise.cols = 512; cfg.noise.seed = 42;
            compareAll(cfar::scenarioName(kind) + " 512x512", cfar::generateScenario(cfg).map, def, 1e-3);
        }

        // 2) Awkward sizes: not multiples of the block size, tall/thin, only-border maps.
        const int sizes[][2] = {{257, 131}, {37, 1000}, {1000, 37}, {11, 11}, {10, 40}, {1, 1}};
        for (const auto& sz : sizes) {
            cfar::NoiseConfig nc; nc.rows = sz[0]; nc.cols = sz[1]; nc.seed = 5;
            compareAll("noise " + std::to_string(sz[0]) + "x" + std::to_string(sz[1]),
                       cfar::generateNoise(nc), def, 1e-2);   // high Pfa -> many detections to compare
        }

        // 3) Other window shapes (the kernels must not assume 11x11).
        cfar::WindowConfig small; small.guardR = 0; small.guardD = 0; small.trainR = 2; small.trainD = 1;
        cfar::WindowConfig asym; asym.guardR = 2; asym.guardD = 1; asym.trainR = 3; asym.trainD = 2;
        cfar::NoiseConfig nc; nc.rows = 300; nc.cols = 200; nc.seed = 9;
        compareAll("window 5x3 (N=14)", cfar::generateNoise(nc), small, 1e-2);
        compareAll("window 11x7 (N=62)", cfar::generateNoise(nc), asym, 1e-2);

        // 4) A large map, to exercise many blocks.
        cfar::ScenarioConfig big;
        big.kind = cfar::ScenarioKind::Clutter;
        big.noise.rows = 2048; big.noise.cols = 2048; big.noise.seed = 77;
        compareAll("clutter 2048x2048", cfar::generateScenario(big).map, def, 1e-3);

        // 5) Edge cases on the GPU: rank extremes k = 1 and k = N, ties, all-zero map.
        {
            cfar::NoiseConfig en; en.rows = 70; en.cols = 90; en.seed = 31;
            const cfar::MapF em = cfar::generateNoise(en);
            const int N = def.trainingCount();
            std::vector<std::uint8_t> ref, gpu;
            for (int k : {1, N}) {
                cfar::osCfarSequential(em, def, k, 1.0f, ref);
                cfar::osCfarCuda(em, def, k, 1.0f, gpu);
                const long long bad = mismatches(gpu, ref);
                check(bad == 0, "OS rank k = " + std::to_string(k) + " (alpha 1): GPU = CPU (" + std::to_string(bad) + " mismatches)");
            }
            cfar::MapF tie(40, 40, 2.5f);
            tie.at(20, 20) = 2.6f;   // just above the tied background
            cfar::osCfarSequential(tie, def, 84, 1.0f, ref);
            cfar::osCfarCuda(tie, def, 84, 1.0f, gpu);
            check(mismatches(gpu, ref) == 0 && gpu[tie.index(20, 20)] == 1,
                  "ties (all 2.5): GPU OS picks 2.5, so 2.6 is detected, same as CPU");
            cfar::MapF zero(40, 40, 0.0f);
            cfar::caCfarCuda(zero, def, 7.0f, gpu, cfar::CaKernel::Tiled32x8);
            check(cfar::countMask(gpu, cfar::kDetection) == 0, "all-zero map: no GPU detections");
        }

        // 6) Unsupported OS window is rejected cleanly.
        cfar::WindowConfig huge; huge.trainR = 6; huge.trainD = 6;   // 15x15 - 9 = 216 > 128
        bool threw = false;
        std::vector<std::uint8_t> m;
        try { cfar::osCfarCuda(cfar::generateNoise(nc), huge, 100, 5.0f, m); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "OS kernel rejects windows with more than 128 training cells");
    } catch (const std::exception& e) {
        std::printf("[FAIL] exception: %s\n", e.what());
        ++g_failures;
    }
    std::printf("\n%d checks, %d failed\n", g_checks, g_failures);
    std::printf("%s\n", g_failures == 0 ? "ALL GPU TESTS PASSED" : "SOME GPU TESTS FAILED");
    return g_failures == 0 ? 0 : 1;
}
