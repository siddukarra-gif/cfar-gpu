// test_main.cpp - automatic checks for the CFAR project.
// Each CHECK prints PASS or FAIL. The program exits with code 1 if anything failed,
// so CTest (and you) can see at a glance whether everything still works.
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "cfar/cfar.hpp"
#include "cfar/evaluate.hpp"
#include "cfar/generator.hpp"
#include "cfar/io.hpp"

namespace {
int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

template <typename F>
bool throwsInvalidArgument(F&& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
    return false;
}

void testRowMajorIndex() {
    cfar::MapF m(3, 4);
    check(m.size() == 12, "MapF(3,4) holds 12 values");
    check(m.index(0, 0) == 0 && m.index(0, 3) == 3, "row 0 occupies indices 0..3");
    check(m.index(1, 0) == 4, "row 1 starts at index 4 (one full row of 4 later)");
    check(m.index(2, 1) == 9, "(row 2, col 1) -> 2*4 + 1 = 9");
}

void testReproducibility() {
    cfar::NoiseConfig cfg;
    cfg.rows = 128; cfg.cols = 96; cfg.seed = 42; cfg.mapId = 0;
    const auto a = cfar::checksum(cfar::generateNoise(cfg));
    const auto b = cfar::checksum(cfar::generateNoise(cfg));
    check(a == b, "same seed and map id -> identical map");

    cfar::NoiseConfig other = cfg; other.seed = 43;
    check(cfar::checksum(cfar::generateNoise(other)) != a, "different seed -> different map");

    other = cfg; other.mapId = 1;
    check(cfar::checksum(cfar::generateNoise(other)) != a, "different map id -> different map");
}

void testThreadIndependence() {
#ifdef _OPENMP
    cfar::NoiseConfig cfg;
    cfg.rows = 257; cfg.cols = 131; cfg.seed = 7;   // odd sizes on purpose
    const int maxT = omp_get_max_threads();
    const int manyT = maxT > 4 ? maxT : 4;   // force several threads even on small machines
    omp_set_num_threads(1);
    const auto one = cfar::checksum(cfar::generateNoise(cfg));
    omp_set_num_threads(manyT);
    const auto many = cfar::checksum(cfar::generateNoise(cfg));
    omp_set_num_threads(maxT);                // restore the default
    check(one == many, "map is identical with 1 thread and " + std::to_string(manyT) + " threads");
#else
    check(false, "OpenMP is not enabled in this build");
#endif
}

void testStatistics() {
    // Exponential noise with mean mu has variance mu^2.
    // With 512*512 = 262,144 samples the sample mean should be within about 1%
    // of mu (about 5 standard errors), and the variance within about 3%.
    for (double mu : {1.0, 2.5}) {
        cfar::NoiseConfig cfg;
        cfg.rows = 512; cfg.cols = 512; cfg.seed = 2026; cfg.mu = mu;
        const auto m = cfar::generateNoise(cfg);
        double sum = 0.0, sumSq = 0.0;
        bool allValid = true;
        for (float v : m.data) {
            if (!std::isfinite(v) || v < 0.0f) allValid = false;
            sum += v; sumSq += static_cast<double>(v) * v;
        }
        const double n = static_cast<double>(m.size());
        const double mean = sum / n;
        const double var = sumSq / n - mean * mean;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "mu=%.1f: all values finite and >= 0", mu);
        check(allValid, buf);
        std::snprintf(buf, sizeof(buf), "mu=%.1f: sample mean %.4f within 1%% of mu", mu, mean);
        check(std::fabs(mean / mu - 1.0) < 0.01, buf);
        std::snprintf(buf, sizeof(buf), "mu=%.1f: sample variance %.4f within 3%% of mu^2", mu, var);
        check(std::fabs(var / (mu * mu) - 1.0) < 0.03, buf);
    }
}

void testInvalidInputs() {
    cfar::NoiseConfig bad;
    bad.rows = 0;
    check(throwsInvalidArgument([&] { cfar::generateNoise(bad); }), "rows = 0 is rejected");
    bad = cfar::NoiseConfig{}; bad.cols = -5;
    check(throwsInvalidArgument([&] { cfar::generateNoise(bad); }), "negative cols is rejected");
    bad = cfar::NoiseConfig{}; bad.mu = 0.0;
    check(throwsInvalidArgument([&] { cfar::generateNoise(bad); }), "mu = 0 is rejected");
}

void testSaveLoadRoundTrip() {
    cfar::NoiseConfig cfg;
    cfg.rows = 40; cfg.cols = 33; cfg.seed = 5;
    const auto m = cfar::generateNoise(cfg);
    const auto path = (std::filesystem::temp_directory_path() / "cfar_test_map.bin").string();
    cfar::saveMapBin(m, path);
    const auto back = cfar::loadMapBin(path, cfg.rows, cfg.cols);
    check(cfar::checksum(back) == cfar::checksum(m), "map saved to .bin and loaded back is identical");
    std::filesystem::remove(path);

    const auto bmp = (std::filesystem::temp_directory_path() / "cfar_test_map.bmp").string();
    cfar::saveBmpDb(m, bmp);
    const auto expected = 54u + ((33u * 3u + 3u) & ~3u) * 40u;   // header + padded rows
    check(std::filesystem::file_size(bmp) == expected, "BMP image has the expected size (rows padded to 4 bytes)");
    std::filesystem::remove(bmp);
}

// ------------------------------------------------------------ Step 1.2 tests

// The value at a target cell must be exactly background + addedPower
// (same float arithmetic as the generator), so we rebuild the background
// with the same seed and compare.
bool targetsMatchBackground(const cfar::Scenario& s, const cfar::MapF& background) {
    for (const auto& t : s.targets) {
        const float expected = background.at(t.row, t.col) + static_cast<float>(t.addedPower);
        if (s.map.at(t.row, t.col) != expected) return false;
    }
    return true;
}

// Number of map cells that differ from the background. Must equal the number of targets.
int changedCells(const cfar::MapF& a, const cfar::MapF& b) {
    int n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) if (a.data[i] != b.data[i]) ++n;
    return n;
}

void testScenarioNames() {
    bool ok = true;
    for (auto k : {cfar::ScenarioKind::Noise, cfar::ScenarioKind::Isolated,
                   cfar::ScenarioKind::Masking, cfar::ScenarioKind::Clutter}) {
        ok = ok && cfar::parseScenarioKind(cfar::scenarioName(k)) == k;
    }
    check(ok, "scenario names convert both ways (noise/isolated/masking/clutter)");
    check(throwsInvalidArgument([] { cfar::parseScenarioKind("rain"); }), "unknown scenario name is rejected");
    check(std::fabs(cfar::dbToLinear(10.0) - 10.0) < 1e-12 && std::fabs(cfar::dbToLinear(20.0) - 100.0) < 1e-9,
          "dB conversion: 10 dB = x10, 20 dB = x100");
}

void testNoiseScenario() {
    cfar::ScenarioConfig cfg;
    cfg.kind = cfar::ScenarioKind::Noise;
    cfg.noise.rows = 100; cfg.noise.cols = 80; cfg.noise.seed = 11;
    const auto s = cfar::generateScenario(cfg);
    check(s.targets.empty() && s.clutter.empty(), "noise scenario: no targets, no clutter");
    check(cfar::checksum(s.map) == cfar::checksum(cfar::generateNoise(cfg.noise)),
          "noise scenario map is identical to generateNoise (Step 1.1 unchanged)");
}

void testIsolatedScenario() {
    cfar::ScenarioConfig cfg;
    cfg.kind = cfar::ScenarioKind::Isolated;
    cfg.noise.rows = 256; cfg.noise.cols = 256; cfg.noise.seed = 3;
    const auto s = cfar::generateScenario(cfg);
    const auto bg = cfar::generateNoise(cfg.noise);
    // Rows/cols 8, 24, ..., 247 -> 15 x 15 = 225 targets.
    check(s.targets.size() == 225, "isolated 256x256: 15 x 15 = 225 targets (got " +
                                       std::to_string(s.targets.size()) + ")");
    check(targetsMatchBackground(s, bg), "isolated: each target cell = background + addedPower");
    check(changedCells(s.map, bg) == static_cast<int>(s.targets.size()),
          "isolated: only the target cells differ from plain noise");

    bool snrOk = true, powerOk = true, borderOk = true;
    for (std::size_t i = 0; i < s.targets.size(); ++i) {
        const auto& t = s.targets[i];
        snrOk = snrOk && t.snrDb == 4.0 + 2.0 * static_cast<double>(i % 7);
        powerOk = powerOk && std::fabs(t.addedPower - cfg.noise.mu * cfar::dbToLinear(t.snrDb)) < 1e-9;
        borderOk = borderOk && t.row >= 8 && t.col >= 8 && t.row <= 247 && t.col <= 247;
    }
    check(snrOk, "isolated: SNR cycles 4, 6, ..., 16 dB");
    check(powerOk, "isolated: addedPower = mu * 10^(SNR/10)");
    check(borderOk, "isolated: every target is at least 8 bins from the border");

    int minGap = 1 << 30;   // smallest Chebyshev distance between two targets
    for (std::size_t i = 0; i < s.targets.size(); ++i)
        for (std::size_t j = i + 1; j < s.targets.size(); ++j)
            minGap = std::min(minGap, std::max(std::abs(s.targets[i].row - s.targets[j].row),
                                               std::abs(s.targets[i].col - s.targets[j].col)));
    check(minGap == 16, "isolated: targets are 16 bins apart (outside each other's 11x11 window)");
}

void testMaskingScenario() {
    cfar::ScenarioConfig cfg;
    cfg.kind = cfar::ScenarioKind::Masking;
    cfg.noise.rows = 256; cfg.noise.cols = 256; cfg.noise.seed = 4;
    const auto s = cfar::generateScenario(cfg);
    const auto bg = cfar::generateNoise(cfg.noise);
    // Rows 8, 40, ..., 232 -> 8 rows; weak cols 8, 40, ..., 232 -> 8 per row; 2 targets per pair.
    check(s.targets.size() == 128, "masking 256x256: 8 x 8 pairs = 128 targets (got " +
                                       std::to_string(s.targets.size()) + ")");
    bool pairsOk = s.targets.size() % 2 == 0;
    for (std::size_t i = 0; pairsOk && i + 1 < s.targets.size(); i += 2) {
        const auto& w = s.targets[i];
        const auto& g = s.targets[i + 1];
        pairsOk = w.role == "weak" && g.role == "strong" && w.row == g.row && g.col == w.col + cfg.maskOffset &&
                  w.snrDb == 13.0 && g.snrDb == 25.0;
    }
    check(pairsOk, "masking: each weak 13 dB target has a strong 25 dB target 3 columns to its right");
    check(std::fabs(s.targets[1].addedPower - 316.227766) < 1e-3, "masking: strong target adds 10^2.5 = 316.2 x mu");
    check(targetsMatchBackground(s, bg), "masking: each target cell = background + addedPower");

    cfar::ScenarioConfig bad = cfg;
    bad.maskOffset = 0;
    check(throwsInvalidArgument([&] { cfar::generateScenario(bad); }), "masking: offset 0 is rejected");
}

void testClutterScenario() {
    cfar::ScenarioConfig cfg;
    cfg.kind = cfar::ScenarioKind::Clutter;
    cfg.noise.rows = 512; cfg.noise.cols = 512; cfg.noise.seed = 5; cfg.cnrDb = 10.0;
    const auto s = cfar::generateScenario(cfg);
    check(s.clutter.r0 == 128 && s.clutter.c0 == 128 && s.clutter.r1 == 383 && s.clutter.c1 == 383,
          "clutter 512x512: block covers rows/cols 128..383 (middle half)");
    check(std::fabs(s.clutterMean - 10.0) < 1e-12, "clutter: mean inside = mu * 10^(10/10) = 10");

    // Background-only statistics (target cells skipped).
    std::vector<char> isTarget(s.map.size(), 0);
    for (const auto& t : s.targets) isTarget[s.map.index(t.row, t.col)] = 1;
    double sumIn = 0, sumOut = 0; double nIn = 0, nOut = 0;
    for (int r = 0; r < s.map.rows; ++r)
        for (int c = 0; c < s.map.cols; ++c) {
            if (isTarget[s.map.index(r, c)]) continue;
            if (s.clutter.contains(r, c)) { sumIn += s.map.at(r, c); ++nIn; }
            else { sumOut += s.map.at(r, c); ++nOut; }
        }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "clutter: background mean inside %.3f within 2%% of 10", sumIn / nIn);
    check(std::fabs(sumIn / nIn / 10.0 - 1.0) < 0.02, buf);
    std::snprintf(buf, sizeof(buf), "clutter: background mean outside %.4f within 2%% of 1", sumOut / nOut);
    check(std::fabs(sumOut / nOut - 1.0) < 0.02, buf);

    int edgeIn = 0, edgeOut = 0, inside = 0, noise = 0;
    bool fieldsOk = true;
    for (const auto& t : s.targets) {
        const bool inBlock = s.clutter.contains(t.row, t.col);
        const double expectedMean = inBlock ? 10.0 : 1.0;
        fieldsOk = fieldsOk && (t.region == (inBlock ? "clutter" : "noise")) &&
                   std::fabs(t.localMean - expectedMean) < 1e-12 &&
                   std::fabs(t.addedPower - expectedMean * cfar::dbToLinear(13.0)) < 1e-9;
        if (t.role == "edge_in") { ++edgeIn; fieldsOk = fieldsOk && inBlock && t.distToEdge == 1; }
        if (t.role == "edge_out") { ++edgeOut; fieldsOk = fieldsOk && !inBlock && t.distToEdge == 2; }
        if (t.role == "clutter_inside") { ++inside; fieldsOk = fieldsOk && inBlock && t.distToEdge >= 16; }
        if (t.role == "noise") { ++noise; fieldsOk = fieldsOk && !inBlock && t.distToEdge >= 32; }
    }
    check(fieldsOk, "clutter: region, local mean, SNR power and edge distance correct for every target");
    check(edgeIn == 15 && edgeOut == 15 && inside == 7 && noise == 14,
          "clutter: 15 edge_in, 15 edge_out, 7 clutter_inside, 14 noise targets");

    cfar::ScenarioConfig small = cfg;
    small.noise.rows = 48;
    check(throwsInvalidArgument([&] { cfar::generateScenario(small); }), "clutter: map smaller than 64x64 is rejected");

#ifdef _OPENMP
    const int maxT = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto one = cfar::checksum(cfar::generateScenario(cfg).map);
    omp_set_num_threads(maxT > 4 ? maxT : 4);
    const auto many = cfar::checksum(cfar::generateScenario(cfg).map);
    omp_set_num_threads(maxT);
    check(one == many && one == cfar::checksum(s.map), "clutter scenario is identical with 1 and many threads");
#endif
}

void testTruthCsv() {
    cfar::ScenarioConfig cfg;
    cfg.kind = cfar::ScenarioKind::Masking;
    cfg.noise.rows = 64; cfg.noise.cols = 64;
    const auto s = cfar::generateScenario(cfg);
    const auto path = (std::filesystem::temp_directory_path() / "cfar_test_truth.csv").string();
    cfar::writeTruthCsv(path, s.targets);
    std::ifstream f(path);
    std::string header, line;
    std::getline(f, header);
    int lines = 0;
    while (std::getline(f, line)) if (!line.empty()) ++lines;
    f.close();
    std::filesystem::remove(path);
    check(header == "id,row,col,snr_db,added_power,local_mean,region,dist_to_edge,role", "truth.csv has the expected header");
    check(lines == static_cast<int>(s.targets.size()), "truth.csv has one line per target");
}

// ------------------------------------------------------- Step 1.3 / 1.4 tests

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

void testCalibration() {
    const cfar::WindowConfig w;
    check(w.trainingCount() == 112, "default window: 11x11 minus 3x3 guard = 112 training cells");
    check(cfar::defaultOsRank(112) == 84, "OS rank k = ceil(0.75 * 112) = 84");
    // Reference values computed independently in Python and checked by Monte Carlo.
    check(near(cfar::alphaCA(112, 1e-3), 7.12523, 1e-4), "alpha_CA(N=112, Pfa=1e-3) = 7.12523");
    check(near(cfar::alphaCA(112, 1e-4), 9.59965, 1e-4), "alpha_CA(N=112, Pfa=1e-4) = 9.59965");
    check(near(cfar::alphaCA(8, 1e-3), 10.97099, 1e-4), "alpha_CA(N=8, Pfa=1e-3) = 10.97099");
    check(near(cfar::alphaOS(112, 84, 1e-3), 5.27813, 1e-4), "alpha_OS(N=112, k=84, Pfa=1e-3) = 5.27813");
    check(near(cfar::alphaOS(112, 84, 1e-4), 7.15070, 1e-4), "alpha_OS(N=112, k=84, Pfa=1e-4) = 7.15070");
    check(near(cfar::alphaOS(8, 6, 1e-3), 11.08589, 1e-4), "alpha_OS(N=8, k=6, Pfa=1e-3) = 11.08589");
    // Plugging alpha back into the Pfa formula must give the Pfa we asked for.
    bool residualOk = true;
    for (double p : {1e-2, 1e-3, 1e-4, 1e-6}) {
        residualOk = residualOk && near(cfar::pfaCA(112, cfar::alphaCA(112, p)) / p, 1.0, 1e-9) &&
                     near(cfar::pfaOS(112, 84, cfar::alphaOS(112, 84, p)) / p, 1.0, 1e-9);
    }
    check(residualOk, "calibration round trip: Pfa(alpha(Pfa)) = Pfa for 1e-2 ... 1e-6 (CA and OS)");
    check(throwsInvalidArgument([] { cfar::alphaCA(112, 0.0); }) &&
          throwsInvalidArgument([] { cfar::alphaOS(112, 113, 1e-3); }), "invalid Pfa or rank is rejected");
}

// The 3x3 worked example from the blueprint: guard 0, training 1 -> N = 8.
cfar::MapF workedExample(float cut, float corner) {
    cfar::MapF m(3, 3);
    const float v[9] = {1.2f, 0.8f, 1.0f, 0.9f, cut, 1.1f, 0.7f, corner, 1.0f};
    for (int i = 0; i < 9; ++i) m.data[static_cast<std::size_t>(i)] = v[i];
    return m;
}

void testWorkedExample() {
    cfar::WindowConfig w; w.guardR = w.guardD = 0; w.trainR = w.trainD = 1;
    check(w.trainingCount() == 8, "worked example window: 3x3 minus the CUT = 8 training cells");
    const float aCA = static_cast<float>(cfar::alphaCA(8, 1e-3));
    const float aOS = static_cast<float>(cfar::alphaOS(8, 6, 1e-3));
    std::vector<std::uint8_t> mask; cfar::MapF thr;

    // Training values 1.2 0.8 1.0 0.9 1.1 0.7 1.3 1.0 -> mean 1.0 -> CA threshold 10.97.
    cfar::caCfarSequential(workedExample(10.9f, 1.3f), w, aCA, mask, &thr);
    check(near(thr.at(1, 1), 10.97099, 1e-4), "worked example: CA threshold = 10.971 x mean 1.0 = 10.971");
    check(mask[4] == cfar::kNoDetection, "worked example: CUT 10.9 < 10.97 -> no detection");
    check(cfar::countMask(mask, cfar::kUntested) == 8, "worked example: the 8 border cells are untested (mask 2)");
    cfar::caCfarSequential(workedExample(11.0f, 1.3f), w, aCA, mask);
    check(mask[4] == cfar::kDetection, "worked example: CUT 11.0 > 10.97 -> detection");

    // OS: sorted 0.7 0.8 0.9 1.0 1.0 1.1 1.2 1.3 -> 6th smallest = 1.1 -> threshold 12.19.
    cfar::osCfarSequential(workedExample(11.0f, 1.3f), w, 6, aOS, mask, &thr);
    check(near(thr.at(1, 1), 1.1 * 11.08589, 1e-3), "worked example: OS picks 1.1 -> threshold 12.19");

    // Masking: one training cell becomes 40. CA mean 5.84 -> threshold 64 -> CUT 15 missed.
    cfar::caCfarSequential(workedExample(15.0f, 40.0f), w, aCA, mask, &thr);
    check(mask[4] == cfar::kNoDetection && near(thr.at(1, 1), 64.04, 0.01),
          "masking example: CA threshold jumps to 64.0, CUT 15 is MISSED");
    cfar::osCfarSequential(workedExample(15.0f, 40.0f), w, 6, aOS, mask, &thr);
    check(mask[4] == cfar::kDetection && near(thr.at(1, 1), 12.19, 0.01),
          "masking example: OS threshold stays 12.19, CUT 15 is DETECTED");
}

void testDetectorBasics() {
    const cfar::WindowConfig w;
    const float aCA = static_cast<float>(cfar::alphaCA(112, 1e-3));
    const float aOS = static_cast<float>(cfar::alphaOS(112, 84, 1e-3));
    std::vector<std::uint8_t> mask;

    cfar::MapF flat(40, 30, 1.0f);
    cfar::caCfarSequential(flat, w, aCA, mask);
    check(cfar::countMask(mask, cfar::kUntested) == 40 * 30 - 30 * 20,
          "40x30 map: (40-10) x (30-10) = 600 cells tested, the rest untested");
    check(cfar::countMask(mask, cfar::kDetection) == 0, "constant map: no detections (CA)");

    cfar::MapF spike(21, 21, 1.0f);
    spike.at(10, 10) = 100.0f;
    cfar::caCfarSequential(spike, w, aCA, mask);
    check(cfar::countMask(mask, cfar::kDetection) == 1 && mask[spike.index(10, 10)] == cfar::kDetection,
          "single spike on flat background: exactly one detection, at the spike (CA)");
    cfar::osCfarSequential(spike, w, 84, aOS, mask);
    check(cfar::countMask(mask, cfar::kDetection) == 1 && mask[spike.index(10, 10)] == cfar::kDetection,
          "single spike on flat background: exactly one detection, at the spike (OS)");

    // Strict '>': a CUT exactly equal to the threshold is not a detection.
    cfar::MapF equal(11, 11, 1.0f);
    equal.at(5, 5) = 2.0f;
    cfar::caCfarSequential(equal, w, 2.0f, mask);
    check(mask[equal.index(5, 5)] == cfar::kNoDetection, "CUT exactly equal to threshold -> no detection (strict >)");
}

void testFalseAlarmRate() {
    // Pure noise: the measured false-alarm rate must match the design Pfa.
    cfar::ScenarioConfig cfg;
    cfg.noise.rows = 1024; cfg.noise.cols = 1024; cfg.noise.seed = 99;
    const auto s = cfar::generateScenario(cfg);
    std::vector<std::uint8_t> mask;
    cfar::caCfarSequential(s.map, cfar::WindowConfig{}, static_cast<float>(cfar::alphaCA(112, 1e-3)), mask);
    const auto e = cfar::evaluate(s, mask);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "CA on 1024x1024 noise: measured Pfa %.3e within 15%% of 1e-3", e.pfaMeasured);
    check(e.pfaMeasured > 0.85e-3 && e.pfaMeasured < 1.15e-3, buf);

    cfg.noise.rows = 512; cfg.noise.cols = 512;
    const auto s2 = cfar::generateScenario(cfg);
    cfar::osCfarSequential(s2.map, cfar::WindowConfig{}, 84, static_cast<float>(cfar::alphaOS(112, 84, 1e-3)), mask);
    const auto e2 = cfar::evaluate(s2, mask);
    std::snprintf(buf, sizeof(buf), "OS on 512x512 noise: measured Pfa %.3e within 25%% of 1e-3", e2.pfaMeasured);
    check(e2.pfaMeasured > 0.75e-3 && e2.pfaMeasured < 1.25e-3, buf);
}

double roleRate(const cfar::Evaluation& e, const std::string& role) {
    for (const auto& r : e.byRole) if (r.role == role) return r.rate();
    return -1.0;
}

void testScenarioBehaviour() {
    const cfar::WindowConfig w;
    const float aCA = static_cast<float>(cfar::alphaCA(112, 1e-3));
    const float aOS = static_cast<float>(cfar::alphaOS(112, 84, 1e-3));
    std::vector<std::uint8_t> mca, mos;

    cfar::ScenarioConfig cfg;
    cfg.kind = cfar::ScenarioKind::Masking;
    cfg.noise.rows = 256; cfg.noise.cols = 256; cfg.noise.seed = 8;
    auto s = cfar::generateScenario(cfg);
    cfar::caCfarSequential(s.map, w, aCA, mca);
    cfar::osCfarSequential(s.map, w, 84, aOS, mos);
    const auto eca = cfar::evaluate(s, mca), eos = cfar::evaluate(s, mos);
    check(roleRate(eca, "weak") < 0.1 && roleRate(eos, "weak") > 0.9,
          "masking: CA misses the weak targets (<10%), OS finds them (>90%)");

    cfg.kind = cfar::ScenarioKind::Isolated;
    s = cfar::generateScenario(cfg);
    cfar::caCfarSequential(s.map, w, aCA, mca);
    const auto ei = cfar::evaluate(s, mca);
    check(!ei.bySnr.empty() && ei.bySnr.back().rate() > ei.bySnr.front().rate(),
          "isolated: stronger targets are detected more often than weak ones");
}

// ---------------------------------------------------------- Phase 2: OpenMP

void testOpenMPMatchesSequential() {
    // Every scenario, both methods: the OpenMP mask must equal the sequential mask exactly,
    // with several thread counts (1 thread is the trivial case; odd counts split rows unevenly).
    const cfar::WindowConfig w;
    const float aCA = static_cast<float>(cfar::alphaCA(112, 1e-3));
    const float aOS = static_cast<float>(cfar::alphaOS(112, 84, 1e-3));
    bool allOk = true;
    for (auto kind : {cfar::ScenarioKind::Noise, cfar::ScenarioKind::Masking, cfar::ScenarioKind::Clutter}) {
        cfar::ScenarioConfig cfg;
        cfg.kind = kind;
        cfg.noise.rows = 203; cfg.noise.cols = 167; cfg.noise.seed = 12;   // odd sizes on purpose
        const auto s = cfar::generateScenario(cfg);
        std::vector<std::uint8_t> seqCA, seqOS, ompCA, ompOS;
        cfar::caCfarSequential(s.map, w, aCA, seqCA);
        cfar::osCfarSequential(s.map, w, 84, aOS, seqOS);
#ifdef _OPENMP
        const int maxT = omp_get_max_threads();
        for (int t : {1, 3, maxT > 4 ? maxT : 4}) {
            omp_set_num_threads(t);
            cfar::caCfarOpenMP(s.map, w, aCA, ompCA);
            cfar::osCfarOpenMP(s.map, w, 84, aOS, ompOS);
            allOk = allOk && ompCA == seqCA && ompOS == seqOS;
        }
        omp_set_num_threads(maxT);
#else
        allOk = false;
#endif
    }
    check(allOk, "OpenMP CA and OS masks identical to sequential (3 scenarios, 1/3/many threads)");

    // Threshold maps must match too (not just the 0/1 decisions).
    cfar::NoiseConfig nc; nc.rows = 64; nc.cols = 80; nc.seed = 3;
    const auto m = cfar::generateNoise(nc);
    std::vector<std::uint8_t> a, b; cfar::MapF ta, tb;
    cfar::caCfarSequential(m, w, aCA, a, &ta);
    cfar::caCfarOpenMP(m, w, aCA, b, &tb);
    check(ta.data == tb.data, "OpenMP CA thresholds are bit-identical to sequential");
}

// ------------------------------------------------- edge cases (ties, rank extremes, bad input)

void testEdgeCases() {
    const cfar::WindowConfig w;   // 11x11, N = 112
    const int N = w.trainingCount();
    std::vector<std::uint8_t> mask; cfar::MapF thr;

    // All-zero map: threshold 0, CUT 0 is not > 0 -> no detections anywhere.
    cfar::MapF zero(21, 21, 0.0f);
    cfar::caCfarSequential(zero, w, 7.0f, mask, &thr);
    check(cfar::countMask(mask, cfar::kDetection) == 0 && thr.at(10, 10) == 0.0f,
          "all-zero map: CA threshold is 0 and nothing is detected (0 is not > 0)");
    cfar::osCfarSequential(zero, w, 84, 5.0f, mask);
    check(cfar::countMask(mask, cfar::kDetection) == 0, "all-zero map: OS detects nothing either");

    // Ties: every training value equal -> the OS statistic is exactly that value,
    // and the CA mean is that value too (alpha = 1 makes the threshold equal the statistic).
    cfar::MapF tie(11, 11, 2.5f);
    tie.at(5, 5) = 100.0f;
    cfar::osCfarSequential(tie, w, 84, 1.0f, mask, &thr);
    check(thr.at(5, 5) == 2.5f, "ties: all training values 2.5 -> OS statistic is exactly 2.5");
    cfar::caCfarSequential(tie, w, 1.0f, mask, &thr);
    check(std::fabs(thr.at(5, 5) - 2.5f) < 1e-5f, "ties: all training values 2.5 -> CA mean is 2.5");

    // Rank extremes against a full sort: k = 1 must be the minimum, k = N the maximum,
    // and k = 84 the 84th value of the sorted list, for every tested cell of a noise map.
    cfar::NoiseConfig nc; nc.rows = 30; nc.cols = 27; nc.seed = 21;
    const cfar::MapF m = cfar::generateNoise(nc);
    bool extremesOk = true;
    for (int k : {1, 84, N}) {
        cfar::osCfarSequential(m, w, k, 1.0f, mask, &thr);
        for (int r = w.outerR(); r < m.rows - w.outerR() && extremesOk; ++r) {
            for (int c = w.outerD(); c < m.cols - w.outerD(); ++c) {
                std::vector<float> vals;
                for (int dr = -w.outerR(); dr <= w.outerR(); ++dr)
                    for (int dc = -w.outerD(); dc <= w.outerD(); ++dc)
                        if (!(std::abs(dr) <= w.guardR && std::abs(dc) <= w.guardD)) vals.push_back(m.at(r + dr, c + dc));
                std::sort(vals.begin(), vals.end());
                if (thr.at(r, c) != vals[static_cast<std::size_t>(k - 1)]) { extremesOk = false; break; }
            }
        }
    }
    check(extremesOk, "OS rank k = 1 is the minimum, k = 84 the 84th, k = N the maximum (vs full sort, every cell)");

    // Invalid parameters are rejected.
    check(throwsInvalidArgument([&] { cfar::osCfarSequential(m, w, 0, 1.0f, mask); }) &&
          throwsInvalidArgument([&] { cfar::osCfarSequential(m, w, N + 1, 1.0f, mask); }),
          "OS rank k = 0 and k = N + 1 are rejected");
    check(throwsInvalidArgument([] { cfar::alphaCA(112, 1.0); }) &&
          throwsInvalidArgument([] { cfar::alphaOS(112, 84, 0.0); }),
          "Pfa = 1 and Pfa = 0 are rejected");

    // Invalid map values are rejected; a valid map passes.
    cfar::MapF bad = m;
    bad.at(3, 4) = std::nanf("");
    check(throwsInvalidArgument([&] { cfar::validateMap(bad); }), "a NaN power value is rejected");
    bad = m; bad.at(7, 2) = -1.0f;
    check(throwsInvalidArgument([&] { cfar::validateMap(bad); }), "a negative power value is rejected");
    bad = m; bad.at(0, 0) = std::numeric_limits<float>::infinity();
    check(throwsInvalidArgument([&] { cfar::validateMap(bad); }), "an infinite power value is rejected");
    bool validOk = true;
    try { cfar::validateMap(m); } catch (...) { validOk = false; }
    check(validOk, "a normal noise map passes validation");

    // Smallest legal map 11 x 11: exactly one cell (the centre) is tested.
    cfar::MapF tiny(11, 11, 1.0f);
    cfar::caCfarSequential(tiny, w, 7.0f, mask);
    check(cfar::countMask(mask, cfar::kUntested) == 120 && mask[tiny.index(5, 5)] != cfar::kUntested,
          "11 x 11 map: exactly one tested cell (the centre), 120 untested");
}

}  // namespace

int main() {
    testRowMajorIndex();
    testReproducibility();
    testThreadIndependence();
    testStatistics();
    testInvalidInputs();
    testSaveLoadRoundTrip();
    testScenarioNames();
    testNoiseScenario();
    testIsolatedScenario();
    testMaskingScenario();
    testClutterScenario();
    testTruthCsv();
    testCalibration();
    testWorkedExample();
    testDetectorBasics();
    testFalseAlarmRate();
    testScenarioBehaviour();
    testOpenMPMatchesSequential();
    testEdgeCases();
    std::printf("\n%d checks, %d failed\n", g_checks, g_failures);
    std::printf("%s\n", g_failures == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return g_failures == 0 ? 0 : 1;
}
