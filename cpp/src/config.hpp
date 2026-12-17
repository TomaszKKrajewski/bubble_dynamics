// Run configuration: replaces parameters.py and lattice.py of the Python code.
//
// File format: one "key = value" per line; '#' starts a comment. Arguments "key=value" on the
// command line override entries of the file.
#pragma once

#include <map>
#include <string>

namespace ff {

class Config {
public:
    void load_file(const std::string& path);
    void set(const std::string& key, const std::string& value);
    bool has(const std::string& key) const;

    std::string get_string(const std::string& key) const;  // throws if missing
    std::string get_string(const std::string& key, const std::string& fallback) const;
    double get_double(const std::string& key) const;
    double get_double(const std::string& key, double fallback) const;
    long long get_int(const std::string& key) const;
    long long get_int(const std::string& key, long long fallback) const;

    const std::map<std::string, std::string>& entries() const { return entries_; }

private:
    std::map<std::string, std::string> entries_;
};

}  // namespace ff
