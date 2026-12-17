// Run settings: "key = value" lines, '#' starts a comment; "key=value" arguments on the command line
// override the file, and "key=" unsets a key. Takes the place of parameters.py and lattice.py.
#pragma once

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// Parses the whole of s as a number.
inline bool parse_double(const std::string& s, double& x) {
    std::size_t used = 0;
    try {
        x = std::stod(s, &used);
    } catch (const std::exception&) {
        return false;
    }
    return !s.empty() && used == s.size();
}

class Config {
public:
    Config(const std::string& file, const std::vector<std::string>& overrides) : file_(file) {
        std::ifstream in(file);
        if (!in) throw std::runtime_error("cannot open config file " + file);
        std::string line;
        for (int number = 1; std::getline(in, line); ++number) {
            line = trim(line.substr(0, line.find('#')));
            if (line.empty()) continue;
            const auto eq = line.find('=');
            if (eq == std::string::npos)
                throw std::runtime_error(file + ":" + std::to_string(number) + ": expected 'key = value'");
            const std::string key = trim(line.substr(0, eq));
            set(key, trim(line.substr(eq + 1)));
            from_file_.insert(key);
        }
        for (const std::string& arg : overrides) {
            const auto eq = arg.find('=');
            if (eq == std::string::npos) throw std::runtime_error("expected key=value, got '" + arg + "'");
            const std::string key = arg.substr(0, eq);
            set(key, arg.substr(eq + 1));
            from_file_.erase(key);
        }
    }

    // Given, with a value that is not empty.
    bool has(const std::string& key) const {
        const auto it = values_.find(key);
        return it != values_.end() && !it->second.empty();
    }

    std::string text(const std::string& key) const {
        if (!has(key)) throw std::runtime_error("missing configuration key '" + key + "'");
        used_.insert(key);
        return values_.at(key);
    }
    std::string text(const std::string& key, const std::string& fallback) const {
        return has(key) ? text(key) : fallback;
    }

    double number(const std::string& key) const {
        double x = 0;
        if (!parse_double(text(key), x))
            throw std::runtime_error("configuration key '" + key + "': not a number: '" + text(key) + "'");
        return x;
    }
    double number(const std::string& key, double fallback) const { return has(key) ? number(key) : fallback; }

    long long integer(const std::string& key) const {
        const double x = number(key);
        if (x != std::floor(x) || std::fabs(x) > 9e15)
            throw std::runtime_error("configuration key '" + key + "': not an integer: '" + text(key) + "'");
        return static_cast<long long>(x);
    }
    long long integer(const std::string& key, long long fallback) const { return has(key) ? integer(key) : fallback; }

    // A file name: relative to the config file's folder if the file gave it, else to the working directory.
    std::string path(const std::string& key) const {
        const std::string name = text(key);
        if (!from_file_.count(key) || !std::filesystem::path(name).is_relative()) return name;
        return (std::filesystem::path(file_).parent_path() / name).lexically_normal().string();
    }

    const std::string& file() const { return file_; }
    const std::map<std::string, std::string>& values() const { return values_; }

    // Keys given but read by nothing: misspelt, or not used by this model or program.
    std::vector<std::string> unused_keys() const {
        std::vector<std::string> keys;
        for (const auto& [key, value] : values_)
            if (!value.empty() && !used_.count(key)) keys.push_back(key);
        return keys;
    }

private:
    static std::string trim(const std::string& s) {
        const auto begin = s.find_first_not_of(" \t\r\n");
        return begin == std::string::npos ? "" : s.substr(begin, s.find_last_not_of(" \t\r\n") - begin + 1);
    }
    void set(const std::string& key, const std::string& value) {
        if (key.empty()) throw std::runtime_error("empty configuration key");
        values_[key] = value;
    }

    std::string file_;
    std::map<std::string, std::string> values_;
    std::set<std::string> from_file_;  // keys whose value comes from the file
    mutable std::set<std::string> used_;
};
