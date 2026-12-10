// main.cpp - command-line program for the CFAR project.
// Step 1.2: generates a test scenario (noise, isolated, masking or clutter)
// and saves the map (data + image), the ground truth and a description.
// Step 1.3/1.4: calibrates alpha and runs the sequential CA / OS CFAR detectors,
// scores them against the truth and saves masks + overlay pictures.
// Phase 2: runs the same detectors on other backends (OpenMP, CUDA, tiled CUDA),
// checks each mask against the sequential reference and times them (timing.csv).
//
// Example benchmark:
//   cfar --scenario noise --rows 2048 --cols 2048 --seed 1 --backends seq,omp,cuda,tiled16,tiled32
//        --repeat 10 --no-images --out C:\Builds\cfar-runs\bench_2048 --csv C:\Builds\cfar-runs\timing.csv
//
// Usage:
//   cfar --scenario masking --rows 512 --cols 512 --seed 42 --out C:\Builds\cfar-runs\masking_s42
// Options: [--cfar none|ca|os|both] [--pfa 1e-3] [--os-rank 84] [--map-id 0] [--mu 1.0] [--cnr 10] [--snr 13] [--strong-snr 25] [--mask-offset 3] [--threads 8]
#include <algorithm>
#include <functional>
#include <sstream>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "cfar/cfar.hpp"
#include "cfar/cuda_cfar.hpp"
#include "cfar/evaluate.hpp"
#include "cfar/generator.hpp"
#include "cfar/io.hpp"

namespace {

void usage() {
    std::printf(
        "Usage: cfar --out DIR [--scenario noise|isolated|masking|clutter] [--rows R] [--cols C]\n"
        "            [--seed S] [--map-id ID] [--mu MEAN] [--cnr DB] [--snr DB] [--strong-snr DB]\n"
        "            [--mask-offset N] [--threads T] [--cfar none|ca|os|both] [--pfa P] [--os-rank K]\n"
        "            [--backends seq,omp,cuda,tiled16,tiled32] [--repeat N] [--no-images] [--no-verify] [--csv FILE]\n"
        "            [--quality-csv FILE] [--iso-snr-start DB] [--iso-snr-step DB] [--iso-snr-count N]\n");
}

// Returns the value after a flag, or exits with a message if it is missing.
const char* nextArg(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value after %s\n", argv[i]);
        usage();
        std::exit(2);
    }
    return argv[++i];
}

std::string fmt(double v) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.6g", v);
    return b;
}

std::vector<std::string> splitList(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

long long countMismatches(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size()) return -1;
    long long n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    cfar::ScenarioConfig cfg;
    std::string scenario = "noise";
    std::string outDir;
    int threads = 0;  // 0 = OpenMP default (all cores)
    std::string cfarMode = "both";
    double pfa = 1e-3;
    int osRank = 0;   // 0 = default ceil(0.75 N)
    std::string backendList = "seq";
    int repeat = 1;
    bool images = true;
    bool verify = true;
    std::string csvPath;
    std::string qualityPath;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rows") cfg.noise.rows = std::atoi(nextArg(i, argc, argv));
        else if (a == "--cols") cfg.noise.cols = std::atoi(nextArg(i, argc, argv));
        else if (a == "--seed") cfg.noise.seed = std::strtoull(nextArg(i, argc, argv), nullptr, 10);
        else if (a == "--map-id") cfg.noise.mapId = std::strtoull(nextArg(i, argc, argv), nullptr, 10);
        else if (a == "--mu") cfg.noise.mu = std::atof(nextArg(i, argc, argv));
        else if (a == "--scenario") scenario = nextArg(i, argc, argv);
        else if (a == "--cnr") cfg.cnrDb = std::atof(nextArg(i, argc, argv));
        else if (a == "--snr") cfg.snrDb = std::atof(nextArg(i, argc, argv));
        else if (a == "--strong-snr") cfg.strongSnrDb = std::atof(nextArg(i, argc, argv));
        else if (a == "--mask-offset") cfg.maskOffset = std::atoi(nextArg(i, argc, argv));
        else if (a == "--iso-snr-start") cfg.isoSnrStartDb = std::atof(nextArg(i, argc, argv));
        else if (a == "--iso-snr-step") cfg.isoSnrStepDb = std::atof(nextArg(i, argc, argv));
        else if (a == "--iso-snr-count") cfg.isoSnrCount = std::atoi(nextArg(i, argc, argv));
        else if (a == "--threads") threads = std::atoi(nextArg(i, argc, argv));
        else if (a == "--cfar") cfarMode = nextArg(i, argc, argv);
        else if (a == "--pfa") pfa = std::atof(nextArg(i, argc, argv));
        else if (a == "--os-rank") osRank = std::atoi(nextArg(i, argc, argv));
        else if (a == "--backends") backendList = nextArg(i, argc, argv);
        else if (a == "--repeat") repeat = std::max(1, std::atoi(nextArg(i, argc, argv)));
        else if (a == "--no-images") images = false;
        else if (a == "--no-verify") verify = false;
        else if (a == "--csv") csvPath = nextArg(i, argc, argv);
        else if (a == "--quality-csv") qualityPath = nextArg(i, argc, argv);
        else if (a == "--out") outDir = nextArg(i, argc, argv);
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); usage(); return 2; }
    }
    if (outDir.empty()) { std::fprintf(stderr, "--out is required\n"); usage(); return 2; }

#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
    const int usedThreads = threads > 0 ? threads : omp_get_max_threads();
#else
    const int usedThreads = 1;
#endif

    try {
        cfg.kind = cfar::parseScenarioKind(scenario);
        if (cfarMode != "none" && cfarMode != "ca" && cfarMode != "os" && cfarMode != "both") {
            throw std::invalid_argument("--cfar must be none, ca, os or both");
        }
        std::filesystem::create_directories(outDir);

        const auto t0 = std::chrono::steady_clock::now();
        const cfar::Scenario s = cfar::generateScenario(cfg);
        cfar::validateMap(s.map);   // finite, non-negative power everywhere (not timed)
        const auto t1 = std::chrono::steady_clock::now();
        const double genMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Background statistics, measured separately inside and outside the clutter.
        // (Whole map mean includes targets, so it is a bit higher than mu.)
        double sumAll = 0.0, sumIn = 0.0, sumOut = 0.0;
        std::size_t nIn = 0, nOut = 0;
        float mn = std::numeric_limits<float>::max(), mx = 0.0f;
        for (int r = 0; r < s.map.rows; ++r) {
            for (int c = 0; c < s.map.cols; ++c) {
                const float v = s.map.at(r, c);
                sumAll += v; mn = std::min(mn, v); mx = std::max(mx, v);
                if (s.clutter.contains(r, c)) { sumIn += v; ++nIn; } else { sumOut += v; ++nOut; }
            }
        }
        const std::uint64_t sum64 = cfar::checksum(s.map);
        char hex[32];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(sum64));

        const std::filesystem::path dir(outDir);
        if (images) {
            cfar::saveMapBin(s.map, (dir / "map.bin").string());
            cfar::saveBmpDb(s.map, (dir / "map_db.bmp").string());
        }
        cfar::writeTruthCsv((dir / "truth.csv").string(), s.targets);

        std::string rect = "none";
        if (!s.clutter.empty()) {
            rect = std::to_string(s.clutter.r0) + "," + std::to_string(s.clutter.c0) + "," +
                   std::to_string(s.clutter.r1) + "," + std::to_string(s.clutter.c1);
        }
        cfar::writeKeyValues((dir / "config.txt").string(), {
            {"scenario", cfar::scenarioName(cfg.kind)},
            {"rows", std::to_string(cfg.noise.rows)},
            {"cols", std::to_string(cfg.noise.cols)},
            {"mu", fmt(cfg.noise.mu)},
            {"seed", std::to_string(cfg.noise.seed)},
            {"map_id", std::to_string(cfg.noise.mapId)},
            {"cnr_db", fmt(cfg.cnrDb)},
            {"snr_db", fmt(cfg.snrDb)},
            {"strong_snr_db", fmt(cfg.strongSnrDb)},
            {"mask_offset", std::to_string(cfg.maskOffset)},
            {"clutter_rect_r0_c0_r1_c1", rect},
            {"clutter_mean", fmt(s.clutterMean)},
            {"targets", std::to_string(s.targets.size())},
            {"checksum", hex},
        });

        std::printf("Generated %d x %d '%s' map (seed %llu, map %llu, mu %.3f)\n",
                    cfg.noise.rows, cfg.noise.cols, cfar::scenarioName(cfg.kind).c_str(),
                    static_cast<unsigned long long>(cfg.noise.seed),
                    static_cast<unsigned long long>(cfg.noise.mapId), cfg.noise.mu);
        std::printf("  OpenMP threads: %d\n", usedThreads);
        std::printf("  Generation time: %.2f ms\n", genMs);
        std::printf("  Targets planted: %zu\n", s.targets.size());
        std::printf("  Mean power (whole map, incl. targets): %.4f\n", sumAll / static_cast<double>(s.map.size()));
        if (!s.clutter.empty()) {
            std::printf("  Clutter block rows %d..%d, cols %d..%d\n",
                        s.clutter.r0, s.clutter.r1, s.clutter.c0, s.clutter.c1);
            std::printf("  Mean inside clutter: %.4f (expected about %.4f = mu * 10^(%.1f/10), plus targets)\n",
                        sumIn / static_cast<double>(nIn), s.clutterMean, cfg.cnrDb);
            std::printf("  Mean outside clutter: %.4f (expected about %.4f, plus targets)\n",
                        sumOut / static_cast<double>(nOut), cfg.noise.mu);
        }
        std::printf("  Min / max: %.6f / %.3f\n", mn, mx);
        std::printf("  Checksum: %s\n", hex);
        std::printf("  Saved: %s  (map.bin, map_db.bmp, truth.csv, config.txt)\n", dir.string().c_str());

        // ---------------- CFAR detection
        if (cfarMode != "none") {
            const cfar::WindowConfig win;   // guard 1, training 4 -> 11x11 window, N = 112
            const int N = win.trainingCount();
            const int k = osRank > 0 ? osRank : cfar::defaultOsRank(N);
            // alpha computed in double on the CPU, converted to float ONCE and given to every backend.
            const double aCA = cfar::alphaCA(N, pfa);
            const double aOS = cfar::alphaOS(N, k, pfa);
            const float fCA = static_cast<float>(aCA), fOS = static_cast<float>(aOS);
            std::printf("CFAR window: guard %d, training %d -> %dx%d, N = %d training cells, Pfa %.1e\n",
                        win.guardR, win.trainR, 2 * win.outerR() + 1, 2 * win.outerD() + 1, N, pfa);

            const std::vector<std::string> backends = splitList(backendList);
            for (const auto& b : backends) {
                if (b != "seq" && b != "omp" && b != "cuda" && b != "tiled16" && b != "tiled32") {
                    throw std::invalid_argument("unknown backend '" + b + "' (use seq, omp, cuda, tiled16, tiled32)");
                }
            }
            bool wantsGpu = false;
            for (const auto& b : backends) wantsGpu = wantsGpu || (b != "seq" && b != "omp");
            const bool gpuOk = wantsGpu && cfar::cudaAvailable();
            if (wantsGpu) {
                if (gpuOk) std::printf("GPU: %s\n", cfar::cudaDeviceSummary().c_str());
                else std::printf("GPU: no CUDA device available - GPU backends skipped\n");
            }

            // Timing CSV: one line per (method, backend). Appends, so many runs can share one file.
            const std::string csvFile = csvPath.empty() ? (dir / "timing.csv").string() : csvPath;
            const bool csvNew = !std::filesystem::exists(csvFile);
            std::ofstream csv(csvFile, std::ios::app);
            if (!csv) throw std::runtime_error("cannot open " + csvFile);
            if (csvNew) {
                csv << "scenario,rows,cols,method,backend,threads,repeat,median_ms,min_ms,"
                       "h2d_ms,kernel_ms,d2h_ms,detections,mismatches,speedup_vs_seq\n";
            }

            // Quality CSV: detection rate per target group, false alarms, measured Pfa.
            const std::string qFile = qualityPath.empty() ? (dir / "quality.csv").string() : qualityPath;
            const bool qNew = !std::filesystem::exists(qFile);
            std::ofstream qcsv(qFile, std::ios::app);
            if (!qcsv) throw std::runtime_error("cannot open " + qFile);
            if (qNew) {
                qcsv << "scenario,rows,cols,seed,pfa,cnr_db,snr_db,mask_offset,method,group,total,detected,rate,"
                        "tested_cells,false_alarms,false_alarms_clutter,pfa_measured\n";
            }

            std::vector<std::pair<std::string, std::string>> results = {
                {"N", std::to_string(N)}, {"pfa", fmt(pfa)}, {"os_rank", std::to_string(k)},
                {"alpha_ca", fmt(aCA)}, {"alpha_os", fmt(aOS)}};

            auto runMethod = [&](const std::string& method) {
                const bool isCA = method == "ca";
                std::printf("%s-CFAR  (alpha = %.5f%s)\n", isCA ? "CA" : "OS", isCA ? aCA : aOS,
                            isCA ? "" : (", k = " + std::to_string(k)).c_str());

                // Reference mask from the sequential oracle (also used for the truth evaluation).
                std::vector<std::uint8_t> ref;
                double seqMedian = -1.0;
                auto runSeq = [&](std::vector<std::uint8_t>& m) {
                    if (isCA) cfar::caCfarSequential(s.map, win, fCA, m);
                    else cfar::osCfarSequential(s.map, win, k, fOS, m);
                };
                const bool haveRef = verify || std::find(backends.begin(), backends.end(), "seq") != backends.end();
                if (haveRef) runSeq(ref);

                std::vector<std::uint8_t> evalMask;   // mask used for the quality evaluation
                std::printf("  %-8s %11s %10s   %-28s %11s %9s\n", "backend", "median ms", "min ms",
                            "GPU split H2D/kernel/D2H ms", "mismatches", "speedup");
                for (const auto& b : backends) {
                    const bool gpu = b != "seq" && b != "omp";
                    if (gpu && !gpuOk) continue;
                    std::function<void(std::vector<std::uint8_t>&, cfar::GpuTiming*)> run;
                    if (b == "seq") run = [&](std::vector<std::uint8_t>& m, cfar::GpuTiming*) { runSeq(m); };
                    else if (b == "omp") run = [&](std::vector<std::uint8_t>& m, cfar::GpuTiming*) {
                        if (isCA) cfar::caCfarOpenMP(s.map, win, fCA, m);
                        else cfar::osCfarOpenMP(s.map, win, k, fOS, m);
                    };
                    else if (!isCA && b != "cuda") continue;   // tiling is a CA-only optimisation
                    else run = [&, b](std::vector<std::uint8_t>& m, cfar::GpuTiming* t) {
                        if (!isCA) { cfar::osCfarCuda(s.map, win, k, fOS, m, t); return; }
                        const cfar::CaKernel kind = b == "cuda" ? cfar::CaKernel::Naive
                                                  : b == "tiled16" ? cfar::CaKernel::Tiled16x16
                                                                   : cfar::CaKernel::Tiled32x8;
                        cfar::caCfarCuda(s.map, win, fCA, m, kind, t);
                    };

                    std::vector<std::uint8_t> m;
                    cfar::GpuTiming t;
                    run(m, &t);   // warm-up: first call pays one-time costs (GPU context, caches)
                    std::vector<double> times, h2d, ker, d2h;
                    for (int rep = 0; rep < repeat; ++rep) {
                        const auto c0 = std::chrono::steady_clock::now();
                        run(m, &t);
                        const auto c1 = std::chrono::steady_clock::now();
                        if (gpu) {   // GPU: CUDA-event time of copy in + kernel + copy out
                            times.push_back(t.totalMs());
                            h2d.push_back(t.h2dMs); ker.push_back(t.kernelMs); d2h.push_back(t.d2hMs);
                        } else {
                            times.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count());
                        }
                    }
                    const double med = median(times);
                    const double mn = *std::min_element(times.begin(), times.end());
                    if (b == "seq") seqMedian = med;
                    const long long mism = haveRef ? countMismatches(m, ref) : -1;
                    const long long det = cfar::countMask(m, cfar::kDetection);
                    if (evalMask.empty()) evalMask = m;
                    char split[64] = "";
                    if (gpu) std::snprintf(split, sizeof(split), "%.3f / %.3f / %.3f", median(h2d), median(ker), median(d2h));
                    char speed[32] = "";
                    if (seqMedian > 0.0) std::snprintf(speed, sizeof(speed), "%.1fx", seqMedian / med);
                    std::printf("  %-8s %11.3f %10.3f   %-28s %11s %9s\n", b.c_str(), med, mn, split,
                                mism < 0 ? "n/a" : std::to_string(mism).c_str(), speed);

                    csv << cfar::scenarioName(cfg.kind) << ',' << cfg.noise.rows << ',' << cfg.noise.cols << ','
                        << method << ',' << b << ',' << (b == "omp" ? usedThreads : 1) << ',' << repeat << ','
                        << med << ',' << mn << ',';
                    if (gpu) csv << median(h2d) << ',' << median(ker) << ',' << median(d2h);
                    else csv << ",,";
                    csv << ',' << det << ',' << mism << ',';
                    if (seqMedian > 0.0) csv << seqMedian / med;
                    csv << '\n';
                    results.push_back({method + "_" + b + "_median_ms", fmt(med)});
                    results.push_back({method + "_" + b + "_mismatches", std::to_string(mism)});
                    if (mism > 0) std::printf("  WARNING: %s mask differs from the sequential reference!\n", b.c_str());
                }

                // Detection quality is the same for every backend (identical masks), so evaluate once:
                // the sequential reference if we have it, otherwise the first backend's mask.
                if (haveRef) evalMask = ref;
                if (!evalMask.empty()) {
                    const cfar::Evaluation ev = cfar::evaluate(s, evalMask);
                    std::printf("%s", cfar::formatEvaluation(ev).c_str());
                    results.push_back({method + "_detections", std::to_string(ev.detections)});
                    results.push_back({method + "_false_alarms", std::to_string(ev.falseAlarms)});
                    results.push_back({method + "_pfa_measured", fmt(ev.pfaMeasured)});
                    for (const auto& r : ev.byRole) results.push_back({method + "_rate_" + r.role, fmt(r.rate())});

                    auto qrow = [&](const std::string& group, int total, int detected) {
                        qcsv << cfar::scenarioName(cfg.kind) << ',' << cfg.noise.rows << ',' << cfg.noise.cols << ','
                             << cfg.noise.seed << ',' << pfa << ',' << cfg.cnrDb << ',' << cfg.snrDb << ','
                             << cfg.maskOffset << ',' << method << ',' << group << ',' << total << ',' << detected << ','
                             << (total > 0 ? static_cast<double>(detected) / total : 0.0) << ',' << ev.testedCells << ','
                             << ev.falseAlarms << ',' << ev.falseAlarmsClutter << ',' << ev.pfaMeasured << '\n';
                    };
                    qrow("all", 0, 0);
                    for (const auto& r : ev.byRole) qrow(r.role, r.total, r.detected);
                    if (cfg.kind == cfar::ScenarioKind::Isolated) {
                        for (const auto& r : ev.bySnr) {   // r.role is e.g. "8 dB"
                            qrow("snr_" + r.role.substr(0, r.role.find(' ')), r.total, r.detected);
                        }
                    }
                    if (images) {
                        std::ofstream mf((dir / ("mask_" + method + ".bin")).string(), std::ios::binary);
                        mf.write(reinterpret_cast<const char*>(evalMask.data()), static_cast<std::streamsize>(evalMask.size()));
                        cfar::saveOverlayBmp(s, evalMask, (dir / ("overlay_" + method + ".bmp")).string());
                    }
                }
            };
            if (cfarMode == "ca" || cfarMode == "both") runMethod("ca");
            if (cfarMode == "os" || cfarMode == "both") runMethod("os");
            cfar::writeKeyValues((dir / "results.txt").string(), results);
            std::printf("  Saved results.txt%s; timing -> %s; quality -> %s\n",
                        images ? ", masks and overlays" : "", csvFile.c_str(), qFile.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
