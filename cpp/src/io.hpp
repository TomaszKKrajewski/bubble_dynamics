// Small input/output helpers: initial field profiles from files, JSON run summaries.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "lattice.hpp"

namespace ff {

// Field profile on the lattice r from
//   *.npy  1-D array with one value per lattice node, or a (n, 2) array of (r, phi) rows;
//   text   one column (one value per node) or two columns r, phi (whitespace or comma separated).
// (r, phi) tables are interpolated linearly; phi = phi(r_first) below and 0 above the table.
Vec load_profile(const std::string& path, const Vec& r);

// Minimal JSON object writer (numbers, strings, booleans and nested objects, in insertion order).
class JsonObject {
public:
    void add(const std::string& key, double value);
    void add(const std::string& key, long long value);
    void add(const std::string& key, int value) { add(key, static_cast<long long>(value)); }
    void add(const std::string& key, bool value);
    void add(const std::string& key, const std::string& value);
    void add(const std::string& key, const char* value) { add(key, std::string(value)); }
    void add_object(const std::string& key, const JsonObject& value);
    std::string str(int indent = 1, int level = 0) const;
    void write(const std::string& path) const;

private:
    std::vector<std::pair<std::string, std::string>> items_;  // key -> rendered value (or nested marker)
    std::vector<JsonObject> nested_;
};

std::string json_escape(const std::string& s);

}  // namespace ff
