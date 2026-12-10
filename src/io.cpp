// io.cpp - saving and loading maps and images.
#include "cfar/io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace cfar {

void saveMapBin(const MapF& m, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("saveMapBin: cannot open " + path);
    f.write(reinterpret_cast<const char*>(m.data.data()),
            static_cast<std::streamsize>(m.data.size() * sizeof(float)));
    if (!f) throw std::runtime_error("saveMapBin: write failed for " + path);
}

MapF loadMapBin(const std::string& path, int rows, int cols) {
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("loadMapBin: bad size");
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("loadMapBin: cannot open " + path);
    MapF m(rows, cols);
    f.read(reinterpret_cast<char*>(m.data.data()),
           static_cast<std::streamsize>(m.data.size() * sizeof(float)));
    if (f.gcount() != static_cast<std::streamsize>(m.data.size() * sizeof(float))) {
        throw std::runtime_error("loadMapBin: file too small for " + std::to_string(rows) + "x" +
                                 std::to_string(cols) + ": " + path);
    }
    return m;
}

namespace {
// Write little-endian integers (BMP stores all numbers this way).
void putU16(std::ofstream& f, std::uint16_t v) {
    const unsigned char b[2] = {static_cast<unsigned char>(v & 0xFF), static_cast<unsigned char>(v >> 8)};
    f.write(reinterpret_cast<const char*>(b), 2);
}
void putU32(std::ofstream& f, std::uint32_t v) {
    const unsigned char b[4] = {static_cast<unsigned char>(v & 0xFF), static_cast<unsigned char>((v >> 8) & 0xFF),
                                static_cast<unsigned char>((v >> 16) & 0xFF), static_cast<unsigned char>(v >> 24)};
    f.write(reinterpret_cast<const char*>(b), 4);
}
}  // namespace

void saveBmpRgb(int rows, int cols, const std::vector<unsigned char>& rgb, const std::string& path) {
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("saveBmpRgb: empty image");
    if (rgb.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * 3u) {
        throw std::invalid_argument("saveBmpRgb: rgb buffer has the wrong size");
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("saveBmp: cannot open " + path);

    // 24-bit BMP: each pixel is 3 bytes (blue, green, red); each row is padded to 4 bytes.
    const std::uint32_t rowBytes = static_cast<std::uint32_t>(cols) * 3u;
    const std::uint32_t stride = (rowBytes + 3u) & ~3u;
    const std::uint32_t imageBytes = stride * static_cast<std::uint32_t>(rows);

    // File header (14 bytes) + info header (40 bytes) = 54 bytes before the pixels.
    f.put('B'); f.put('M');
    putU32(f, 54u + imageBytes);              // total file size
    putU32(f, 0u);                            // reserved
    putU32(f, 54u);                           // where the pixels start
    putU32(f, 40u);                           // info header size
    putU32(f, static_cast<std::uint32_t>(cols));  // width
    putU32(f, static_cast<std::uint32_t>(rows));  // height (positive = stored bottom row first)
    putU16(f, 1u);                            // colour planes
    putU16(f, 24u);                           // bits per pixel
    putU32(f, 0u);                            // no compression
    putU32(f, imageBytes);
    putU32(f, 2835u); putU32(f, 2835u);       // 72 dpi
    putU32(f, 0u); putU32(f, 0u);             // no palette

    std::vector<unsigned char> row(stride, 0);
    for (int r = rows - 1; r >= 0; --r) {     // bottom row first, so row 0 appears at the top
        for (int c = 0; c < cols; ++c) {
            const std::size_t src = (static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)) * 3u;
            row[3 * static_cast<std::size_t>(c) + 0] = rgb[src + 2];   // blue
            row[3 * static_cast<std::size_t>(c) + 1] = rgb[src + 1];   // green
            row[3 * static_cast<std::size_t>(c) + 2] = rgb[src + 0];   // red
        }
        f.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(stride));
    }
    if (!f) throw std::runtime_error("saveBmp: write failed for " + path);
}

std::vector<unsigned char> greyDb(const MapF& m, double loDb, double hiDb) {
    if (!(hiDb > loDb)) throw std::invalid_argument("greyDb: hiDb must exceed loDb");
    std::vector<unsigned char> rgb(m.size() * 3u);
    for (std::size_t i = 0; i < m.size(); ++i) {
        const double p = std::max(static_cast<double>(m.data[i]), 1e-12);  // avoid log(0)
        const double db = 10.0 * std::log10(p);
        const double t = std::clamp((db - loDb) / (hiDb - loDb), 0.0, 1.0);
        const auto g = static_cast<unsigned char>(std::lround(t * 255.0));
        rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = g;
    }
    return rgb;
}

void saveBmpDb(const MapF& m, const std::string& path, double loDb, double hiDb) {
    if (m.rows <= 0 || m.cols <= 0) throw std::invalid_argument("saveBmpDb: empty map");
    saveBmpRgb(m.rows, m.cols, greyDb(m, loDb, hiDb), path);
}

void writeKeyValues(const std::string& path,
                    const std::vector<std::pair<std::string, std::string>>& kv) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("writeKeyValues: cannot open " + path);
    for (const auto& [k, v] : kv) f << k << "=" << v << "\n";
}

void writeTruthCsv(const std::string& path, const std::vector<Target>& targets) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("writeTruthCsv: cannot open " + path);
    f << "id,row,col,snr_db,added_power,local_mean,region,dist_to_edge,role\n";
    char line[256];
    for (const Target& t : targets) {
        std::snprintf(line, sizeof(line), "%d,%d,%d,%.2f,%.6g,%.6g,%s,%d,%s\n",
                      t.id, t.row, t.col, t.snrDb, t.addedPower, t.localMean,
                      t.region.c_str(), t.distToEdge, t.role.c_str());
        f << line;
    }
    if (!f) throw std::runtime_error("writeTruthCsv: write failed for " + path);
}

}  // namespace cfar
