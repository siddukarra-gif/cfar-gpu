// cfar.hpp - CFAR detection: window geometry, threshold calibration, CPU reference detectors.
//
// Contract (frozen, every backend must follow it):
//   * Map is row-major linear power. Window centred on the cell under test (CUT).
//   * A cell at offset (dr, dc) is a GUARD cell when |dr| <= guardR AND |dc| <= guardD
//     (this includes the CUT itself). All other cells with |dr| <= outerR and
//     |dc| <= outerD are TRAINING cells. Default 11x11 window, 3x3 guard -> N = 112.
//   * CUTs whose full window does not fit in the map are UNTESTED (mask value 2).
//   * Decision: detection when CUT > alpha * estimate (strict >).
//   * CA estimate = mean of training cells (float sum in fixed row-major order, / N).
//   * OS estimate = k-th smallest training value (k is 1-based; default k = ceil(0.75 N)).
#pragma once
#include <cstdint>
#include <vector>
#include "cfar/types.hpp"

namespace cfar {

struct WindowConfig {
    int guardR = 1, guardD = 1;   // guard half-widths (range, Doppler)
    int trainR = 4, trainD = 4;   // training depth beyond the guard
    int outerR() const { return guardR + trainR; }
    int outerD() const { return guardD + trainD; }
    // Number of training cells N.
    int trainingCount() const {
        return (2 * outerR() + 1) * (2 * outerD() + 1) - (2 * guardR + 1) * (2 * guardD + 1);
    }
};

// Mask values.
constexpr std::uint8_t kNoDetection = 0;
constexpr std::uint8_t kDetection = 1;
constexpr std::uint8_t kUntested = 2;

// ---- Calibration: choose alpha so that, in pure exponential noise, P(false alarm) = pfa.
// CA:  Pfa = (1 + alpha/N)^(-N)            ->  alpha = N * (Pfa^(-1/N) - 1)
// OS:  Pfa = prod_{j=0}^{k-1} (N-j)/(N-j+alpha)   (solved numerically)
double alphaCA(int N, double pfa);
double alphaOS(int N, int k, double pfa);
double pfaCA(int N, double alpha);          // inverse formulas, used to check the solution
double pfaOS(int N, int k, double alpha);
int defaultOsRank(int N);                   // ceil(0.75 * N); 84 for N = 112

// ---- Sequential reference ("oracle") detectors. Every faster version is compared to these.
// mask gets rows*cols values (0/1/2). If threshold != nullptr it receives alpha*estimate
// for tested cells and 0 for untested cells.
void caCfarSequential(const MapF& in, const WindowConfig& w, float alpha,
                      std::vector<std::uint8_t>& mask, MapF* threshold = nullptr);
void osCfarSequential(const MapF& in, const WindowConfig& w, int k, float alpha,
                      std::vector<std::uint8_t>& mask, MapF* threshold = nullptr);

// ---- OpenMP versions: identical per-cell code, rows split across CPU threads.
// Must give exactly the same mask as the sequential versions.
void caCfarOpenMP(const MapF& in, const WindowConfig& w, float alpha,
                  std::vector<std::uint8_t>& mask, MapF* threshold = nullptr);
void osCfarOpenMP(const MapF& in, const WindowConfig& w, int k, float alpha,
                  std::vector<std::uint8_t>& mask, MapF* threshold = nullptr);

// Input check: every value must be a finite, non-negative power. Throws
// std::invalid_argument naming the first bad cell. Called once by the program
// before any detector runs (outside the timed region), so timings are unaffected.
void validateMap(const MapF& in);

// Number of cells with a given mask value.
long long countMask(const std::vector<std::uint8_t>& mask, std::uint8_t value);

}  // namespace cfar
