// evaluate.hpp - compare a detection mask with the ground truth.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "cfar/generator.hpp"

namespace cfar {

struct RoleStats {
    std::string role;      // isolated / weak / strong / edge_in / ... ; for isolated also "isolated_8dB" etc.
    int total = 0;         // targets of this role that were tested (not in the untested border)
    int detected = 0;
    double rate() const { return total > 0 ? static_cast<double>(detected) / total : 0.0; }
};

struct Evaluation {
    std::vector<RoleStats> byRole;   // detection rate per target role
    std::vector<RoleStats> bySnr;    // detection rate per SNR value (useful for "isolated")
    long long testedCells = 0;       // cells with mask 0 or 1
    long long detections = 0;        // cells with mask 1
    long long falseAlarms = 0;       // detections on cells that are NOT targets
    long long falseAlarmsClutter = 0;// ... of which inside the clutter block
    double pfaMeasured = 0.0;        // falseAlarms / tested non-target cells
};

Evaluation evaluate(const Scenario& s, const std::vector<std::uint8_t>& mask);

// Colour picture: grey dB map; red = false alarm; green box = detected target;
// yellow box = missed target. Lets you see at a glance where the detector is right or wrong.
void saveOverlayBmp(const Scenario& s, const std::vector<std::uint8_t>& mask, const std::string& path);

// Text table of an evaluation (also printed by the program).
std::string formatEvaluation(const Evaluation& e);

}  // namespace cfar
