#include "npy.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

std::uint32_t crc32(const std::string& bytes) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t c = 0xFFFFFFFFu;
    for (const unsigned char b : bytes) c = table[(c ^ b) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

// Appends little-endian integer fields given as {value, number of bytes}.
void put(std::string& s, std::initializer_list<std::pair<std::uint32_t, int>> fields) {
    for (const auto& [value, bytes] : fields)
        for (int i = 0; i < bytes; ++i) s.push_back(static_cast<char>((value >> (8 * i)) & 0xFF));
}

std::string npy_bytes(const std::vector<double>& values) {
    std::string header =
        "{'descr': '<f8', 'fortran_order': False, 'shape': (" + std::to_string(values.size()) + ",), }";
    // magic (6) + version (2) + length (2) + header + '\n' must be a multiple of 64
    header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
    header.push_back('\n');
    std::string out("\x93NUMPY\x01\x00", 8);
    put(out, {{static_cast<std::uint32_t>(header.size()), 2}});
    out += header;
    out.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(double));
    return out;
}

}  // namespace

NpyArray read_npy(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error(path + ": not a .npy file");
    unsigned char length[4] = {0, 0, 0, 0};
    in.read(reinterpret_cast<char*>(length), magic[6] == 1 ? 2 : 4);  // format 1.0: 2 bytes, later: 4
    std::string header(length[0] | length[1] << 8 | length[2] << 16 | std::size_t{length[3]} << 24, ' ');
    in.read(&header[0], static_cast<std::streamsize>(header.size()));
    if (!in) throw std::runtime_error(path + ": truncated header");
    if (header.find("'<f8'") == std::string::npos || header.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error(path + ": only C-ordered float64 ('<f8') arrays are supported");
    const auto open = header.find('(', header.find("'shape'"));
    const auto close = header.find(')', open);
    if (open == std::string::npos || close == std::string::npos) throw std::runtime_error(path + ": no shape");

    NpyArray a;
    std::size_t count = 1;
    std::istringstream dims(header.substr(open + 1, close - open - 1));
    for (std::string item; std::getline(dims, item, ',');) {
        if (item.find_first_not_of(' ') == std::string::npos) continue;
        a.shape.push_back(std::stoull(item));
        count *= a.shape.back();
    }
    a.data.resize(count);
    in.read(reinterpret_cast<char*>(a.data.data()), static_cast<std::streamsize>(count * sizeof(double)));
    if (!in) throw std::runtime_error(path + ": truncated data");
    return a;
}

void write_npz(const std::string& path,
               std::initializer_list<std::pair<const char*, const std::vector<double>&>> arrays) {
    const std::uint32_t date = 1 << 5 | 1;  // 1980-01-01 in MS-DOS format
    std::string files, directory;
    for (const auto& [name, values] : arrays) {
        const std::string file = std::string(name) + ".npy", data = npy_bytes(values);
        const auto crc = crc32(data), size = static_cast<std::uint32_t>(data.size());
        const auto name_size = static_cast<std::uint32_t>(file.size()), offset = static_cast<std::uint32_t>(files.size());
        // local file header: signature, version, flags, method (stored), time, date, crc, sizes, name, extra
        put(files, {{0x04034b50u, 4}, {20, 2}, {0, 2}, {0, 2}, {0, 2}, {date, 2}, {crc, 4}, {size, 4}, {size, 4},
                    {name_size, 2}, {0, 2}});
        files += file + data;
        // central directory: as above, after "version made by", then comment, disk, attributes, offset
        put(directory, {{0x02014b50u, 4}, {20, 2}, {20, 2}, {0, 2}, {0, 2}, {0, 2}, {date, 2}, {crc, 4}, {size, 4},
                        {size, 4}, {name_size, 2}, {0, 2}, {0, 2}, {0, 2}, {0, 2}, {0, 4}, {offset, 4}});
        directory += file;
    }
    const auto entries = static_cast<std::uint32_t>(arrays.size());
    std::string end;
    put(end, {{0x06054b50u, 4}, {0, 2}, {0, 2}, {entries, 2}, {entries, 2},
              {static_cast<std::uint32_t>(directory.size()), 4}, {static_cast<std::uint32_t>(files.size()), 4}, {0, 2}});

    std::ofstream out(path, std::ios::binary);
    out << files << directory << end;
    if (!out) throw std::runtime_error("cannot write " + path);
}
