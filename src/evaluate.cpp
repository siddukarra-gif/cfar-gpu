// evaluate.cpp - detection scoring against truth, and the overlay picture.
#include "cfar/evaluate.hpp"

#include <cstdio>
#include <map>
#include <stdexcept>
#include "cfar/cfar.hpp"
#include "cfar/io.hpp"

namespace cfar {

Evaluation evaluate(const Scenario& s, const std::vector<std::uint8_t>& mask) {
    if (mask.size() != s.map.size()) throw std::invalid_argument("evaluate: mask size does not match map");
    Evaluation e;
    std::vector<char> isTarget(mask.size(), 0);
    std::map<std::string, RoleStats> roles;
    std::map<double, RoleStats> snrs;
    for (const Target& t : s.targets) {
        const std::size_t i = s.map.index(t.row, t.col);
        isTarget[i] = 1;
        if (mask[i] == kUntested) continue;
        const bool hit = mask[i] == kDetection;
        RoleStats& rs = roles[t.role];
        rs.role = t.role; ++rs.total; if (hit) ++rs.detected;
        RoleStats& ss = snrs[t.snrDb];
        char name[32]; std::snprintf(name, sizeof(name), "%g dB", t.snrDb);
        ss.role = name; ++ss.total; if (hit) ++ss.detected;
    }
    // Counting over all cells is split across CPU threads with OpenMP. Each thread keeps
    // private counters and OpenMP adds them up at the end (reduction), so no locks are needed.
    long long tested = 0, detections = 0, falseAlarms = 0, falseAlarmsClutter = 0, testedNonTarget = 0;
    const int rows = s.map.rows, cols = s.map.cols;
    const char* tgt = isTarget.data();
    const std::uint8_t* m = mask.data();
    #pragma omp parallel for schedule(static) reduction(+ : tested, detections, falseAlarms, falseAlarmsClutter, testedNonTarget)
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const std::size_t i = static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c);
            if (m[i] == kUntested) continue;
            ++tested;
            if (m[i] == kDetection) ++detections;
            if (tgt[i]) continue;
            ++testedNonTarget;
            if (m[i] == kDetection) {
                ++falseAlarms;
                if (s.clutter.contains(r, c)) ++falseAlarmsClutter;
            }
        }
    }
    e.testedCells = tested;
    e.detections = detections;
    e.falseAlarms = falseAlarms;
    e.falseAlarmsClutter = falseAlarmsClutter;
    e.pfaMeasured = testedNonTarget > 0 ? static_cast<double>(e.falseAlarms) / static_cast<double>(testedNonTarget) : 0.0;
    for (auto& [k, v] : roles) e.byRole.push_back(v);
    for (auto& [k, v] : snrs) e.bySnr.push_back(v);
    return e;
}

void saveOverlayBmp(const Scenario& s, const std::vector<std::uint8_t>& mask, const std::string& path) {
    if (mask.size() != s.map.size()) throw std::invalid_argument("saveOverlayBmp: mask size does not match map");
    std::vector<unsigned char> rgb = greyDb(s.map);
    const int R = s.map.rows, C = s.map.cols;
    auto paint = [&](int r, int c, unsigned char red, unsigned char green, unsigned char blue) {
        if (r < 0 || c < 0 || r >= R || c >= C) return;
        const std::size_t i = s.map.index(r, c) * 3u;
        rgb[i] = red; rgb[i + 1] = green; rgb[i + 2] = blue;
    };
    std::vector<char> isTarget(mask.size(), 0);
    for (const Target& t : s.targets) isTarget[s.map.index(t.row, t.col)] = 1;
    // False alarms: red 3x3 blob so single pixels are visible.
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            if (mask[s.map.index(r, c)] == kDetection && !isTarget[s.map.index(r, c)])
                for (int dr = -1; dr <= 1; ++dr)
                    for (int dc = -1; dc <= 1; ++dc) paint(r + dr, c + dc, 255, 0, 0);
    // Targets: hollow 5x5 box, green if detected, yellow if missed (untested: left grey).
    for (const Target& t : s.targets) {
        const std::uint8_t m = mask[s.map.index(t.row, t.col)];
        if (m == kUntested) continue;
        const bool hit = m == kDetection;
        for (int d = -2; d <= 2; ++d) {
            const unsigned char red = hit ? 0 : 255, green = 255, blue = 0;
            paint(t.row - 2, t.col + d, red, green, blue);
            paint(t.row + 2, t.col + d, red, green, blue);
            paint(t.row + d, t.col - 2, red, green, blue);
            paint(t.row + d, t.col + 2, red, green, blue);
        }
    }
    saveBmpRgb(R, C, rgb, path);
}

std::string formatEvaluation(const Evaluation& e) {
    std::string out;
    char line[160];
    std::snprintf(line, sizeof(line), "    tested cells %lld, detections %lld, false alarms %lld (%lld in clutter), measured Pfa %.2e\n",
                  e.testedCells, e.detections, e.falseAlarms, e.falseAlarmsClutter, e.pfaMeasured);
    out += line;
    for (const auto& r : e.byRole) {
        std::snprintf(line, sizeof(line), "    %-15s %4d / %-4d detected (%5.1f%%)\n", r.role.c_str(), r.detected, r.total, 100.0 * r.rate());
        out += line;
    }
    if (e.bySnr.size() > 1) {
        out += "    by SNR:";
        for (const auto& r : e.bySnr) {
            std::snprintf(line, sizeof(line), "  %s %.0f%%", r.role.c_str(), 100.0 * r.rate());
            out += line;
        }
        out += "\n";
    }
    return out;
}

}  // namespace cfar
