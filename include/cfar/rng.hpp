// rng.hpp - reproducible, thread-safe random numbers.
//
// Instead of one shared random generator (which would give different maps
// depending on which thread runs first), every cell gets its own random value
// computed purely from (seed, mapId, row, col). Same inputs -> same number,
// on any compiler, any thread count, any order.
#pragma once
#include <cmath>
#include <cstdint>

namespace cfar {

// SplitMix64: a small, well-known 64-bit mixing function.
inline std::uint64_t splitmix64(std::uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// A random 64-bit value for one cell of one map.
inline std::uint64_t cellHash(std::uint64_t seed, std::uint64_t mapId, int row, int col) {
    const std::uint64_t stream = splitmix64(seed ^ splitmix64(mapId + 0x632BE59BD9B4E019ULL));
    const std::uint64_t counter =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(row)) << 32) |
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(col));
    return splitmix64(stream ^ splitmix64(counter));
}

// Uniform number in [0, 1): use the top 53 bits (the precision of a double).
inline double uniform01(std::uint64_t h) {
    return static_cast<double>(h >> 11) * 0x1.0p-53;
}

// Exponential random number with the given mean.
// This models radar NOISE POWER after a square-law detector.
// u is in [0, 1), so 1 - u is in (0, 1] and the log is always finite.
inline double exponentialFromHash(std::uint64_t h, double mean) {
    return -mean * std::log1p(-uniform01(h));
}

}  // namespace cfar
