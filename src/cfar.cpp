// cfar.cpp - calibration and sequential CFAR detectors.
#include "cfar/cfar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace cfar {

namespace {

void checkWindow(const WindowConfig& w) {
    if (w.guardR < 0 || w.guardD < 0 || w.trainR < 0 || w.trainD < 0 || w.trainingCount() <= 0) {
        throw std::invalid_argument("CFAR window: guard/training sizes must be >= 0 and N > 0");
    }
}

void checkPfa(double pfa) {
    if (!(pfa > 0.0 && pfa < 1.0)) throw std::invalid_argument("Pfa must be between 0 and 1");
}

// Common driver: visits every cell, marks the border as untested and asks a
// per-thread estimator for the noise estimate of each tested cell.
// parallel = false -> plain sequential loop (the reference "oracle").
// parallel = true  -> same loop, rows shared among OpenMP threads.
// makeEstimator() is called once per thread so each thread gets its own scratch
// buffer (OS-CFAR needs one); sharing one buffer between threads would be a data race.
template <typename MakeEstimator>
void runCfar(const MapF& in, const WindowConfig& w, float alpha, std::vector<std::uint8_t>& mask,
             MapF* threshold, bool parallel, MakeEstimator makeEstimator) {
    checkWindow(w);
    const int R = in.rows, C = in.cols, oR = w.outerR(), oD = w.outerD();
    mask.assign(in.size(), kUntested);
    if (threshold) *threshold = MapF(R, C, 0.0f);
    std::uint8_t* out = mask.data();
    float* thr = threshold ? threshold->data.data() : nullptr;
    const int rEnd = R - oR, cEnd = C - oD;

    #pragma omp parallel if (parallel)
    {
        auto estimate = makeEstimator();
        // Each row is independent: no thread reads anything another thread writes.
        #pragma omp for schedule(static)
        for (int r = oR; r < rEnd; ++r) {
            for (int c = oD; c < cEnd; ++c) {
                const float t = alpha * estimate(r, c);
                const std::size_t i = in.index(r, c);
                out[i] = in.data[i] > t ? kDetection : kNoDetection;   // strict >
                if (thr) thr[i] = t;
            }
        }
    }
}

// CA estimate: mean of training cells, float sum in a FIXED order
// (window rows top to bottom, each left to right). The CUDA kernels use the
// same order, so CPU and GPU produce bit-identical sums.
auto makeCaEstimator(const MapF& in, const WindowConfig& w) {
    return [&in, w]() {
        const float invN = 1.0f / static_cast<float>(w.trainingCount());
        return [&in, w, invN](int r, int c) {
            float sum = 0.0f;
            for (int dr = -w.outerR(); dr <= w.outerR(); ++dr) {
                for (int dc = -w.outerD(); dc <= w.outerD(); ++dc) {
                    if (std::abs(dr) <= w.guardR && std::abs(dc) <= w.guardD) continue;   // guard or CUT
                    sum += in.at(r + dr, c + dc);
                }
            }
            return sum * invN;
        };
    };
}

// OS estimate: k-th smallest training value (k is 1-based).
auto makeOsEstimator(const MapF& in, const WindowConfig& w, int k) {
    return [&in, w, k]() {
        std::vector<float> buf(static_cast<std::size_t>(w.trainingCount()));   // one per thread
        return [&in, w, k, buf](int r, int c) mutable {
            std::size_t n = 0;
            for (int dr = -w.outerR(); dr <= w.outerR(); ++dr) {
                for (int dc = -w.outerD(); dc <= w.outerD(); ++dc) {
                    if (std::abs(dr) <= w.guardR && std::abs(dc) <= w.guardD) continue;
                    buf[n++] = in.at(r + dr, c + dc);
                }
            }
            // k-th smallest (1-based) = element k-1 after a partial sort.
            std::nth_element(buf.begin(), buf.begin() + (k - 1), buf.end());
            return buf[static_cast<std::size_t>(k - 1)];
        };
    };
}

void checkRank(const WindowConfig& w, int k) {
    if (k < 1 || k > w.trainingCount()) throw std::invalid_argument("OS-CFAR: need 1 <= k <= N");
}

}  // namespace

double alphaCA(int N, double pfa) {
    if (N <= 0) throw std::invalid_argument("alphaCA: N must be > 0");
    checkPfa(pfa);
    return static_cast<double>(N) * std::expm1(-std::log(pfa) / static_cast<double>(N));
}

double pfaCA(int N, double alpha) {
    return std::exp(-static_cast<double>(N) * std::log1p(alpha / static_cast<double>(N)));
}

double pfaOS(int N, int k, double alpha) {
    double logP = 0.0;
    for (int j = 0; j < k; ++j) logP -= std::log1p(alpha / static_cast<double>(N - j));
    return std::exp(logP);
}

double alphaOS(int N, int k, double pfa) {
    if (N <= 0 || k < 1 || k > N) throw std::invalid_argument("alphaOS: need 1 <= k <= N");
    checkPfa(pfa);
    // f(a) = log Pfa_OS(a) - log(pfa) falls steadily as a grows, so bisection is safe.
    const double target = std::log(pfa);
    auto f = [&](double a) {
        double s = 0.0;
        for (int j = 0; j < k; ++j) s -= std::log1p(a / static_cast<double>(N - j));
        return s - target;
    };
    double lo = 0.0, hi = 1.0;
    while (f(hi) > 0.0) {                       // grow the bracket until the sign changes
        hi *= 2.0;
        if (hi > 1e12) throw std::runtime_error("alphaOS: no solution found");
    }
    for (int it = 0; it < 200 && hi - lo > 1e-14 * hi; ++it) {
        const double mid = 0.5 * (lo + hi);
        (f(mid) > 0.0 ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

int defaultOsRank(int N) { return static_cast<int>(std::ceil(0.75 * static_cast<double>(N))); }

void caCfarSequential(const MapF& in, const WindowConfig& w, float alpha,
                      std::vector<std::uint8_t>& mask, MapF* threshold) {
    runCfar(in, w, alpha, mask, threshold, false, makeCaEstimator(in, w));
}

void osCfarSequential(const MapF& in, const WindowConfig& w, int k, float alpha,
                      std::vector<std::uint8_t>& mask, MapF* threshold) {
    checkRank(w, k);
    runCfar(in, w, alpha, mask, threshold, false, makeOsEstimator(in, w, k));
}

void caCfarOpenMP(const MapF& in, const WindowConfig& w, float alpha,
                  std::vector<std::uint8_t>& mask, MapF* threshold) {
    runCfar(in, w, alpha, mask, threshold, true, makeCaEstimator(in, w));
}

void osCfarOpenMP(const MapF& in, const WindowConfig& w, int k, float alpha,
                  std::vector<std::uint8_t>& mask, MapF* threshold) {
    checkRank(w, k);
    runCfar(in, w, alpha, mask, threshold, true, makeOsEstimator(in, w, k));
}

void validateMap(const MapF& in) {
    if (in.rows <= 0 || in.cols <= 0 || in.data.size() != in.size()) {
        throw std::invalid_argument("map has no cells or the wrong number of values");
    }
    for (std::size_t i = 0; i < in.data.size(); ++i) {
        const float v = in.data[i];
        if (!std::isfinite(v) || v < 0.0f) {
            const std::size_t r = i / static_cast<std::size_t>(in.cols), c = i % static_cast<std::size_t>(in.cols);
            throw std::invalid_argument("map value at row " + std::to_string(r) + ", col " + std::to_string(c) +
                                        (std::isfinite(v) ? " is negative" : " is NaN or infinite") +
                                        " (CFAR needs finite power >= 0)");
        }
    }
}

long long countMask(const std::vector<std::uint8_t>& mask, std::uint8_t value) {
    // Parallel count with an OpenMP reduction (each thread counts a chunk, results are added).
    const long long n = static_cast<long long>(mask.size());
    const std::uint8_t* m = mask.data();
    long long count = 0;
    #pragma omp parallel for schedule(static) reduction(+ : count)
    for (long long i = 0; i < n; ++i) count += (m[i] == value) ? 1 : 0;
    return count;
}

}  // namespace cfar
