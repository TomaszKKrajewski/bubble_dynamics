// NumPy files: float64 .npy arrays in (the J_b table, initial profiles) and uncompressed .npz
// archives of 1-D float64 arrays out (numpy.load reads them).
#pragma once

#include <cstddef>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

struct NpyArray {
    std::vector<std::size_t> shape;
    std::vector<double> data;  // C order
};

// A little-endian float64 ('<f8'), C-ordered .npy file.
NpyArray read_npy(const std::string& path);

// One name.npy entry per array, stored without compression.
void write_npz(const std::string& path,
               std::initializer_list<std::pair<const char*, const std::vector<double>&>> arrays);
