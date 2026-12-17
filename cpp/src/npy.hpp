// Minimal NumPy file support: read float64 .npy files (the thermal-function tables) and write
// uncompressed .npz archives (checkpoints readable with numpy.load, same keys as run.py).
#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace ff {

struct NpyArray {
    std::vector<std::size_t> shape;
    std::vector<double> data;  // C order
};

// Reads a little-endian float64 ('<f8'), C-ordered .npy file.
NpyArray read_npy(const std::string& path);

// Writes 1-D float64 arrays into a .npz archive (zip, stored without compression).
class NpzWriter {
public:
    explicit NpzWriter(const std::string& path);
    ~NpzWriter();
    NpzWriter(const NpzWriter&) = delete;
    NpzWriter& operator=(const NpzWriter&) = delete;

    void add(const std::string& name, const std::vector<double>& values);
    void close();

private:
    struct Entry {
        std::string name;
        std::uint32_t crc;
        std::uint32_t size;
        std::uint32_t offset;
    };
    std::string path_;
    std::ofstream out_;
    std::vector<Entry> entries_;
    bool closed_ = false;
};

}  // namespace ff
