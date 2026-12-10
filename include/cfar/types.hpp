// types.hpp - shared data structures for the CFAR project.
#pragma once
#include <cstddef>
#include <vector>

namespace cfar {

// A 2-D power map stored in ROW-MAJOR order:
// element (row r, column c) lives at index r * cols + c.
// Rows are range bins, columns are Doppler bins. Values are LINEAR power (not dB).
struct MapF {
    int rows = 0;
    int cols = 0;
    std::vector<float> data;

    MapF() = default;
    MapF(int r, int c, float fill = 0.0f)
        : rows(r), cols(c), data(static_cast<std::size_t>(r) * static_cast<std::size_t>(c), fill) {}

    std::size_t index(int r, int c) const {
        return static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c);
    }
    float& at(int r, int c) { return data[index(r, c)]; }
    float at(int r, int c) const { return data[index(r, c)]; }
    std::size_t size() const { return data.size(); }
};

}  // namespace cfar
