// io.hpp - saving and loading maps and images.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "cfar/generator.hpp"
#include "cfar/types.hpp"

namespace cfar {

// Raw little-endian float32, row-major, rows*cols values, no header.
void saveMapBin(const MapF& m, const std::string& path);
MapF loadMapBin(const std::string& path, int rows, int cols);

// Grey BMP image of the map in decibels, clamped to [loDb, hiDb].
// Black = loDb or below, white = hiDb or above. Row 0 is drawn at the top.
// BMP opens directly in Windows Photos (double-click the file).
void saveBmpDb(const MapF& m, const std::string& path, double loDb = -10.0, double hiDb = 30.0);

// Generic 24-bit image writer. rgb holds rows*cols*3 bytes (red, green, blue), row 0 first.
void saveBmpRgb(int rows, int cols, const std::vector<unsigned char>& rgb, const std::string& path);
// Grey dB rendering of a map as an rgb buffer (what saveBmpDb writes).
std::vector<unsigned char> greyDb(const MapF& m, double loDb = -10.0, double hiDb = 30.0);

// Simple "key=value" text file describing how a map was made.
void writeKeyValues(const std::string& path,
                    const std::vector<std::pair<std::string, std::string>>& kv);

// Ground truth: one line per planted target.
// Columns: id,row,col,snr_db,added_power,local_mean,region,dist_to_edge,role
void writeTruthCsv(const std::string& path, const std::vector<Target>& targets);

}  // namespace cfar
