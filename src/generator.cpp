// generator.cpp - synthetic map generation.
#include "cfar/generator.hpp"

#include <algorithm>
#include <stdexcept>
#include "cfar/rng.hpp"

namespace cfar {

namespace {

// Targets are never planted closer than this to the map border, so the
// CFAR window (radius 5) around every target fits inside the map.
constexpr int kBorderMargin = 8;

void validate(const NoiseConfig& cfg) {
    if (cfg.rows <= 0 || cfg.cols <= 0) {
        throw std::invalid_argument("generateNoise: rows and cols must be positive");
    }
    if (!(cfg.mu > 0.0)) {
        throw std::invalid_argument("generateNoise: mu must be > 0");
    }
}

// Shared background fill: exponential noise with mean mu everywhere,
// except inside `clutter` where the mean is `clutterMean`.
// Every cell uses its own hash, so the result is thread-count independent.
MapF generateBackground(const NoiseConfig& cfg, const Rect& clutter, double clutterMean) {
    validate(cfg);
    MapF m(cfg.rows, cfg.cols);
    const int rows = cfg.rows;
    const int cols = cfg.cols;
    float* out = m.data.data();

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double mean = clutter.contains(r, c) ? clutterMean : cfg.mu;
            const std::uint64_t h = cellHash(cfg.seed, cfg.mapId, r, c);
            out[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)] =
                static_cast<float>(exponentialFromHash(h, mean));
        }
    }
    return m;
}

void requireSize(const NoiseConfig& n, int minSize, const char* scenario) {
    if (n.rows < minSize || n.cols < minSize) {
        throw std::invalid_argument(std::string(scenario) + " scenario needs at least " +
                                    std::to_string(minSize) + " x " + std::to_string(minSize) + " cells");
    }
}

// Chebyshev ("chessboard") distance from (r, c) to the clutter edge.
// Inside: how many steps to the nearest boundary cell (a boundary cell itself = 0).
// Outside: how many steps to the nearest clutter cell (the cell next to it = 1).
int distanceToEdge(const Rect& k, int r, int c) {
    if (k.empty()) return -1;
    if (k.contains(r, c)) {
        return std::min({r - k.r0, k.r1 - r, c - k.c0, k.c1 - c});
    }
    const int dr = r < k.r0 ? k.r0 - r : (r > k.r1 ? r - k.r1 : 0);
    const int dc = c < k.c0 ? k.c0 - c : (c > k.c1 ? c - k.c1 : 0);
    return std::max(dr, dc);
}

// Adds one target to the map and records it in the truth list.
void plant(Scenario& s, const ScenarioConfig& cfg, int r, int c, double snrDb, const std::string& role) {
    Target t;
    t.id = static_cast<int>(s.targets.size());
    t.row = r;
    t.col = c;
    t.snrDb = snrDb;
    const bool inClutter = s.clutter.contains(r, c);
    t.localMean = inClutter ? s.clutterMean : cfg.noise.mu;
    t.addedPower = t.localMean * dbToLinear(snrDb);
    t.region = inClutter ? "clutter" : "noise";
    t.distToEdge = distanceToEdge(s.clutter, r, c);
    t.role = role;
    s.map.at(r, c) += static_cast<float>(t.addedPower);
    s.targets.push_back(t);
}

}  // namespace

MapF generateNoise(const NoiseConfig& cfg) {
    return generateBackground(cfg, Rect{}, 0.0);
}

std::uint64_t checksum(const MapF& m) {
    std::uint64_t h = 1469598103934665603ULL;  // FNV-1a offset basis
    auto mix = [&h](unsigned char byte) {
        h ^= byte;
        h *= 1099511628211ULL;                    // FNV-1a prime
    };
    // Include the dimensions so a 4x2 and a 2x4 map never collide.
    const std::uint32_t dims[2] = {static_cast<std::uint32_t>(m.rows), static_cast<std::uint32_t>(m.cols)};
    const auto* d = reinterpret_cast<const unsigned char*>(dims);
    for (std::size_t i = 0; i < sizeof(dims); ++i) mix(d[i]);

    const auto* p = reinterpret_cast<const unsigned char*>(m.data.data());
    const std::size_t n = m.data.size() * sizeof(float);
    for (std::size_t i = 0; i < n; ++i) mix(p[i]);
    return h;
}

Scenario generateScenario(const ScenarioConfig& cfg) {
    validate(cfg.noise);
    const int R = cfg.noise.rows;
    const int C = cfg.noise.cols;
    const int last_r = R - 1 - kBorderMargin;   // last row a target may use
    const int last_c = C - 1 - kBorderMargin;

    Scenario s;
    switch (cfg.kind) {
    case ScenarioKind::Noise: {
        s.map = generateNoise(cfg.noise);
        break;
    }
    case ScenarioKind::Isolated: {
        // A grid of targets 16 bins apart: far enough that no target sits
        // inside another target's 11x11 CFAR window. SNR cycles 4, 6, ..., 16 dB
        // so one map gives detection results for 7 different strengths
        // (start, step and count can be changed for finer detection curves).
        requireSize(cfg.noise, 32, "isolated");
        if (cfg.isoSnrCount < 1) throw std::invalid_argument("isolated: SNR count must be >= 1");
        s.map = generateNoise(cfg.noise);
        int k = 0;
        for (int r = kBorderMargin; r <= last_r; r += 16) {
            for (int c = kBorderMargin; c <= last_c; c += 16) {
                plant(s, cfg, r, c, cfg.isoSnrStartDb + cfg.isoSnrStepDb * (k % cfg.isoSnrCount), "isolated");
                ++k;
            }
        }
        break;
    }
    case ScenarioKind::Masking: {
        // Pairs: a weak target and, maskOffset columns to its right, a strong one.
        // With offset 2..5 the strong target lands in the weak target's training
        // cells and inflates the CA-CFAR noise estimate ("masking").
        requireSize(cfg.noise, 32, "masking");
        if (cfg.maskOffset < 1 || cfg.maskOffset > 16) {
            throw std::invalid_argument("masking: mask offset must be between 1 and 16");
        }
        s.map = generateNoise(cfg.noise);
        for (int r = kBorderMargin; r <= last_r; r += 32) {
            for (int c = kBorderMargin; c + cfg.maskOffset <= last_c; c += 32) {
                plant(s, cfg, r, c, cfg.snrDb, "weak");
                plant(s, cfg, r, c + cfg.maskOffset, cfg.strongSnrDb, "strong");
            }
        }
        break;
    }
    case ScenarioKind::Clutter: {
        // A block of stronger background (clutter) in the middle half of the map.
        requireSize(cfg.noise, 64, "clutter");
        s.clutter = Rect{R / 4, C / 4, 3 * R / 4 - 1, 3 * C / 4 - 1};
        s.clutterMean = cfg.noise.mu * dbToLinear(cfg.cnrDb);
        s.map = generateBackground(cfg.noise, s.clutter, s.clutterMean);
        const Rect& k = s.clutter;
        const int midC = (k.c0 + k.c1) / 2;

        // 1) Targets right at the left/right clutter edges, every 16 rows.
        //    Alternate rows swap which side gets the inside (1 bin in) and
        //    outside (2 bins out) target, so both kinds appear on both edges.
        int i = 0;
        for (int r = k.r0 + 8; r <= k.r1 - 8; r += 16, ++i) {
            if (i % 2 == 0) {
                plant(s, cfg, r, k.c0 + 1, cfg.snrDb, "edge_in");
                plant(s, cfg, r, k.c1 + 2, cfg.snrDb, "edge_out");
            } else {
                plant(s, cfg, r, k.c0 - 2, cfg.snrDb, "edge_out");
                plant(s, cfg, r, k.c1 - 1, cfg.snrDb, "edge_in");
            }
        }
        // 2) Targets deep inside the clutter (centre column), every 32 rows.
        for (int r = k.r0 + 16; r <= k.r1 - 16; r += 32) {
            plant(s, cfg, r, midC, cfg.snrDb, "clutter_inside");
        }
        // 3) Targets in plain noise, halfway between the clutter and the border.
        for (int r = k.r0 + 16; r <= k.r1 - 16; r += 32) {
            plant(s, cfg, r, k.c0 / 2, cfg.snrDb, "noise");
            plant(s, cfg, r, (k.c1 + C) / 2, cfg.snrDb, "noise");
        }
        break;
    }
    }
    return s;
}

ScenarioKind parseScenarioKind(const std::string& name) {
    if (name == "noise") return ScenarioKind::Noise;
    if (name == "isolated") return ScenarioKind::Isolated;
    if (name == "masking") return ScenarioKind::Masking;
    if (name == "clutter") return ScenarioKind::Clutter;
    throw std::invalid_argument("unknown scenario '" + name + "' (use noise, isolated, masking or clutter)");
}

std::string scenarioName(ScenarioKind kind) {
    switch (kind) {
    case ScenarioKind::Noise: return "noise";
    case ScenarioKind::Isolated: return "isolated";
    case ScenarioKind::Masking: return "masking";
    case ScenarioKind::Clutter: return "clutter";
    }
    return "unknown";
}

}  // namespace cfar
