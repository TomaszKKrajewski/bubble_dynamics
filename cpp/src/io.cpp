#include "io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "npy.hpp"

namespace ff {

namespace {

Vec interpolate_table(const std::vector<double>& rt, const std::vector<double>& pt, const Vec& r) {
    if (rt.size() < 2) throw std::runtime_error("profile table needs at least two rows");
    for (std::size_t i = 1; i < rt.size(); ++i)
        if (!(rt[i] > rt[i - 1])) throw std::runtime_error("profile table: r must increase");
    Vec out(r.size());
    for (std::size_t j = 0; j < r.size(); ++j) {
        const double x = r[j];
        if (x <= rt.front()) {
            out[j] = pt.front();
        } else if (x > rt.back()) {
            out[j] = 0.0;
        } else {
            const std::size_t i = static_cast<std::size_t>(std::lower_bound(rt.begin(), rt.end(), x) - rt.begin());
            const double w = (x - rt[i - 1]) / (rt[i] - rt[i - 1]);
            out[j] = pt[i - 1] + w * (pt[i] - pt[i - 1]);
        }
    }
    return out;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string render(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

}  // namespace

Vec load_profile(const std::string& path, const Vec& r) {
    if (ends_with(path, ".npy")) {
        const NpyArray a = read_npy(path);
        if (a.shape.size() == 1) {
            if (a.data.size() != r.size())
                throw std::runtime_error(path + ": " + std::to_string(a.data.size()) + " values, the lattice has " +
                                         std::to_string(r.size()) + " nodes");
            return a.data;
        }
        if (a.shape.size() == 2 && a.shape[1] == 2) {
            std::vector<double> rt(a.shape[0]), pt(a.shape[0]);
            for (std::size_t i = 0; i < a.shape[0]; ++i) {
                rt[i] = a.data[2 * i];
                pt[i] = a.data[2 * i + 1];
            }
            return interpolate_table(rt, pt, r);
        }
        throw std::runtime_error(path + ": expected a 1-D array or (n, 2) rows of (r, phi)");
    }
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(in, line)) {
        const std::size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ls(line);
        std::vector<double> row;
        double x;
        while (ls >> x) row.push_back(x);
        if (!row.empty()) rows.push_back(row);
    }
    if (rows.empty()) throw std::runtime_error(path + ": no data");
    if (rows[0].size() == 1) {
        if (rows.size() != r.size())
            throw std::runtime_error(path + ": " + std::to_string(rows.size()) + " values, the lattice has " +
                                     std::to_string(r.size()) + " nodes");
        Vec out(r.size());
        for (std::size_t j = 0; j < r.size(); ++j) out[j] = rows[j][0];
        return out;
    }
    std::vector<double> rt, pt;
    for (const auto& row : rows) {
        if (row.size() < 2) throw std::runtime_error(path + ": inconsistent number of columns");
        rt.push_back(row[0]);
        pt.push_back(row[1]);
    }
    return interpolate_table(rt, pt, r);
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (const char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    o += buf;
                } else {
                    o += c;
                }
        }
    }
    return o;
}

void JsonObject::add(const std::string& key, double value) { items_.emplace_back(key, render(value)); }
void JsonObject::add(const std::string& key, long long value) { items_.emplace_back(key, std::to_string(value)); }
void JsonObject::add(const std::string& key, bool value) { items_.emplace_back(key, value ? "true" : "false"); }
void JsonObject::add(const std::string& key, const std::string& value) {
    items_.emplace_back(key, "\"" + json_escape(value) + "\"");
}
void JsonObject::add_object(const std::string& key, const JsonObject& value) {
    nested_.push_back(value);
    items_.emplace_back(key, "\x01" + std::to_string(nested_.size() - 1));  // marker: nested object
}

std::string JsonObject::str(int indent, int level) const {
    const std::string pad(static_cast<std::size_t>(indent * (level + 1)), ' ');
    const std::string pad_end(static_cast<std::size_t>(indent * level), ' ');
    std::string o = "{\n";
    for (std::size_t i = 0; i < items_.size(); ++i) {
        const auto& [k, v] = items_[i];
        o += pad + "\"" + json_escape(k) + "\": ";
        if (!v.empty() && v[0] == '\x01')
            o += nested_[std::stoul(v.substr(1))].str(indent, level + 1);
        else
            o += v;
        o += (i + 1 < items_.size()) ? ",\n" : "\n";
    }
    return o + pad_end + "}";
}

void JsonObject::write(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << str() << "\n";
}

}  // namespace ff
