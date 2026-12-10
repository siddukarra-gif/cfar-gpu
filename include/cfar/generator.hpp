// generator.hpp - synthetic range-Doppler map generation.
//
// Step 1.1: homogeneous exponential noise.
// Step 1.2: test scenarios = background (noise, optionally a clutter block)
//           plus targets at known positions with known strength (ground truth).
#pragma once
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "cfar/types.hpp"

namespace cfar {

struct NoiseConfig {
    int rows = 256;            // range bins
    int cols = 256;            // Doppler bins
    double mu = 1.0;           // mean noise power (linear)
    std::uint64_t seed = 1;    // experiment seed
    std::uint64_t mapId = 0;   // which map in a series of maps
};

// Homogeneous exponential noise. Parallelised over rows with OpenMP;
// the result does not depend on the number of threads.
MapF generateNoise(const NoiseConfig& cfg);

// 64-bit fingerprint (FNV-1a) of the map's size and bytes.
// Two maps with the same checksum are, for our purposes, identical.
std::uint64_t checksum(const MapF& m);

// ---------------------------------------------------------------- Step 1.2

// Inclusive rectangle of cells: rows r0..r1, columns c0..c1.
// An "empty" rectangle (the default) has r1 < r0.
struct Rect {
    int r0 = 0, c0 = 0, r1 = -1, c1 = -1;
    bool empty() const { return r1 < r0 || c1 < c0; }
    bool contains(int r, int c) const { return !empty() && r >= r0 && r <= r1 && c >= c0 && c <= c1; }
};

// One planted target = one line of truth.csv.
struct Target {
    int id = 0;
    int row = 0, col = 0;
    double snrDb = 0.0;        // target power relative to the local background mean, in dB
    double addedPower = 0.0;   // linear power added to the cell = localMean * 10^(snrDb/10)
    double localMean = 0.0;    // mean background power at this cell (mu, or the clutter mean)
    std::string region;        // "noise" or "clutter"
    int distToEdge = -1;       // Chebyshev distance to the clutter edge (-1 if no clutter)
    std::string role;          // isolated / weak / strong / edge_in / edge_out / clutter_inside / noise
};

enum class ScenarioKind { Noise, Isolated, Masking, Clutter };

struct ScenarioConfig {
    ScenarioKind kind = ScenarioKind::Noise;
    NoiseConfig noise;          // size, mu, seed, mapId
    double cnrDb = 10.0;        // clutter-to-noise ratio of the clutter block (clutter scenario)
    double snrDb = 13.0;        // SNR of ordinary targets (masking: the weak target; clutter: all targets)
    double strongSnrDb = 25.0;  // SNR of the strong masking target
    int maskOffset = 3;         // columns between weak and strong target (masking scenario)
    // Isolated scenario: target SNRs cycle start, start+step, ..., start+(count-1)*step.
    double isoSnrStartDb = 4.0;
    double isoSnrStepDb = 2.0;
    int isoSnrCount = 7;
};

struct Scenario {
    MapF map;
    std::vector<Target> targets;
    Rect clutter;               // empty unless kind == Clutter
    double clutterMean = 0.0;   // mu * 10^(cnrDb/10) inside the clutter block, else 0
};

Scenario generateScenario(const ScenarioConfig& cfg);

// "noise" / "isolated" / "masking" / "clutter" <-> ScenarioKind.
ScenarioKind parseScenarioKind(const std::string& name);   // throws std::invalid_argument
std::string scenarioName(ScenarioKind kind);

// +10 dB = x10 power, +3 dB ~ x2 power, 0 dB = x1.
inline double dbToLinear(double db) { return std::pow(10.0, db / 10.0); }

}  // namespace cfar
