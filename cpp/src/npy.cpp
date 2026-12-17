#include "npy.hpp"

#include <array>
#include <cstring>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace ff {

namespace {

std::uint32_t crc32(const std::string& bytes) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t c = 0xFFFFFFFFu;
    for (unsigned char b : bytes) c = table[(c ^ b) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

void put16(std::string& s, std::uint16_t v) {
    s.push_back(static_cast<char>(v & 0xFF));
    s.push_back(static_cast<char>((v >> 8) & 0xFF));
}

void put32(std::string& s, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) s.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

std::string npy_bytes(const std::vector<double>& values) {
    std::string header = "{'descr': '<f8', 'fortran_order': False, 'shape': (" +
                         std::to_string(values.size()) + ",), }";
    // magic (6) + version (2) + header length (2) + header + '\n' must be a multiple of 64
    const std::size_t total = 10 + header.size() + 1;
    header.append((64 - total % 64) % 64, ' ');
    header.push_back('\n');
    std::string out("\x93NUMPY\x01\x00", 8);
    put16(out, static_cast<std::uint16_t>(header.size()));
    out += header;
    const std::size_t start = out.size();
    out.resize(start + values.size() * sizeof(double));
    if (!values.empty()) std::memcpy(&out[start], values.data(), values.size() * sizeof(double));
    return out;
}

constexpr std::uint16_t kDosDate = (0 << 9) | (1 << 5) | 1;  // 1980-01-01

}  // namespace

NpyArray read_npy(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char magic[6];
    in.read(magic, 6);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error(path + ": not a .npy file");
    unsigned char version[2];
    in.read(reinterpret_cast<char*>(version), 2);
    std::uint32_t header_len = 0;
    if (version[0] == 1) {
        unsigned char b[2];
        in.read(reinterpret_cast<char*>(b), 2);
        header_len = b[0] | (b[1] << 8);
    } else {
        unsigned char b[4];
        in.read(reinterpret_cast<char*>(b), 4);
        header_len = b[0] | (b[1] << 8) | (b[2] << 16) | (static_cast<std::uint32_t>(b[3]) << 24);
    }
    std::string header(header_len, '\0');
    in.read(&header[0], header_len);
    if (!in) throw std::runtime_error(path + ": truncated header");
    if (header.find("'<f8'") == std::string::npos) throw std::runtime_error(path + ": only '<f8' arrays are supported");
    if (header.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error(path + ": only C-ordered arrays are supported");
    std::smatch m;
    if (!std::regex_search(header, m, std::regex("'shape':\\s*\\(([^)]*)\\)")))
        throw std::runtime_error(path + ": cannot parse shape");
    NpyArray arr;
    std::stringstream dims(m[1].str());
    std::string item;
    std::size_t count = 1;
    while (std::getline(dims, item, ',')) {
        if (item.find_first_not_of(" ") == std::string::npos) continue;
        arr.shape.push_back(static_cast<std::size_t>(std::stoull(item)));
        count *= arr.shape.back();
    }
    arr.data.resize(count);
    in.read(reinterpret_cast<char*>(arr.data.data()), static_cast<std::streamsize>(count * sizeof(double)));
    if (!in) throw std::runtime_error(path + ": truncated data");
    return arr;
}

NpzWriter::NpzWriter(const std::string& path) : path_(path), out_(path, std::ios::binary) {
    if (!out_) throw std::runtime_error("cannot write " + path);
}

NpzWriter::~NpzWriter() {
    try {
        close();
    } catch (...) {
    }
}

void NpzWriter::add(const std::string& name, const std::vector<double>& values) {
    if (closed_) throw std::runtime_error("NpzWriter: archive already closed");
    const std::string file_name = name + ".npy";
    const std::string data = npy_bytes(values);
    Entry e{file_name, crc32(data), static_cast<std::uint32_t>(data.size()),
            static_cast<std::uint32_t>(out_.tellp())};
    std::string h;
    put32(h, 0x04034b50u);
    put16(h, 20);  // version needed
    put16(h, 0);   // flags
    put16(h, 0);   // stored
    put16(h, 0);   // time
    put16(h, kDosDate);
    put32(h, e.crc);
    put32(h, e.size);
    put32(h, e.size);
    put16(h, static_cast<std::uint16_t>(file_name.size()));
    put16(h, 0);
    h += file_name;
    out_.write(h.data(), static_cast<std::streamsize>(h.size()));
    out_.write(data.data(), static_cast<std::streamsize>(data.size()));
    entries_.push_back(e);
}

void NpzWriter::close() {
    if (closed_) return;
    closed_ = true;
    const auto cd_offset = static_cast<std::uint32_t>(out_.tellp());
    std::string cd;
    for (const auto& e : entries_) {
        put32(cd, 0x02014b50u);
        put16(cd, 20);
        put16(cd, 20);
        put16(cd, 0);
        put16(cd, 0);
        put16(cd, 0);
        put16(cd, kDosDate);
        put32(cd, e.crc);
        put32(cd, e.size);
        put32(cd, e.size);
        put16(cd, static_cast<std::uint16_t>(e.name.size()));
        put16(cd, 0);
        put16(cd, 0);
        put16(cd, 0);
        put16(cd, 0);
        put32(cd, 0);
        put32(cd, e.offset);
        cd += e.name;
    }
    std::string end;
    put32(end, 0x06054b50u);
    put16(end, 0);
    put16(end, 0);
    put16(end, static_cast<std::uint16_t>(entries_.size()));
    put16(end, static_cast<std::uint16_t>(entries_.size()));
    put32(end, static_cast<std::uint32_t>(cd.size()));
    put32(end, cd_offset);
    put16(end, 0);
    out_.write(cd.data(), static_cast<std::streamsize>(cd.size()));
    out_.write(end.data(), static_cast<std::streamsize>(end.size()));
    out_.close();
    if (!out_) throw std::runtime_error("error writing " + path_);
}

}  // namespace ff
