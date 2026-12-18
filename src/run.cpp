#include "run.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "bounce.hpp"
#include "config.hpp"
#include "npy.hpp"
#include "primitive_variables/primitive_variables.hpp"

namespace fs = std::filesystem;

namespace {

// eta_schedule = "t:eta, t:eta, ..." (commas or blanks between the items): from time t on (the step
// nearest to t / dt) the friction is eta (GeV). Times must not decrease nor lie after the end of the run.
std::vector<EtaSwitch> parse_eta_schedule(const std::string& text, double dt, long long nsteps) {
    std::vector<EtaSwitch> switches;
    std::string item;
    for (const char c : text + ",") {
        if (c != ',' && c != ' ' && c != '\t') {
            item += c;
            continue;
        }
        if (item.empty()) continue;
        const auto colon = item.find(':');
        double t = 0, eta = 0;
        if (colon == std::string::npos || !parse_double(item.substr(0, colon), t) ||
            !parse_double(item.substr(colon + 1), eta) || !std::isfinite(t) || !std::isfinite(eta) || t < 0 || eta < 0)
            throw std::runtime_error("eta_schedule: expected t:eta with t >= 0 and eta >= 0, got '" + item + "'");
        const long long step = std::llround(t / dt);
        if (step > nsteps) throw std::runtime_error("eta_schedule: '" + item + "' is after the end of the run");
        if (!switches.empty() && step < switches.back().step)
            throw std::runtime_error("eta_schedule: times must not decrease ('" + item + "')");
        switches.push_back({step, eta});
        item.clear();
    }
    return switches;
}

// "tau[j]" for the first value that is not finite (nodes 0..N-1), "" if there is none.
std::string first_nonfinite(const State& s, int N) {
    const std::pair<const char*, const Vec*> fields[] = {{"tau", &s.cons.tau},  {"Z", &s.cons.Z},  {"phi", &s.phi},
                                                         {"phidot", &s.phidot}, {"T", &s.prim.T}, {"v", &s.prim.v}};
    for (const auto& [name, a] : fields)
        for (int j = 0; j < N; ++j)
            if (!std::isfinite((*a)[j])) return std::string(name) + "[" + std::to_string(j) + "]";
    return "";
}

}  // namespace

Settings read_settings(const Config& cfg) {
    // keys of cpp/'s field_fluid that this version left out: ignoring them would change the physics
    for (const char* key : {"model_preset", "bounce_rtol", "bounce_xtol", "bounce_match_tol", "bounce_tail"})
        if (cfg.has(key))
            throw std::runtime_error(std::string("key '") + key + "' is not supported by this version (README.md)");
    Settings s;
    s.Tn = cfg.number("Tn");
    if (cfg.has("eta") && cfg.has("eta_over_Tc")) throw std::runtime_error("give either eta or eta_over_Tc");
    s.eta = cfg.has("eta_over_Tc") ? cfg.number("eta_over_Tc") * cfg.number("Tc") : cfg.number("eta", 0.0);
    s.R = cfg.number("R");
    s.dr = cfg.number("dr");
    s.dt = cfg.number("dt");
    // the end time t_max (GeV^-1) wins over nsteps
    s.nsteps = cfg.has("t_max") ? std::llround(cfg.number("t_max") / s.dt) : cfg.integer("nsteps", 100000);
    s.psteps = cfg.integer("psteps", 500);
    s.last_snapshots = cfg.integer("last_snapshots", 0);
    if (s.psteps < 1 || s.last_snapshots < 0)
        throw std::runtime_error("psteps must be positive and last_snapshots not negative");
    s.progress_every = cfg.integer("progress_every", 0);
    if (cfg.has("eta_schedule")) s.eta_schedule = parse_eta_schedule(cfg.text("eta_schedule"), s.dt, s.nsteps);
    s.scheme = read_scheme(cfg);
    if (cfg.has("initial_profile")) s.initial_profile = cfg.path("initial_profile");
    s.vt_scan_max = cfg.number("vt_scan_max", 20000.);
    s.vt_scan_points = cfg.integer("vt_scan_points", 1000000);
    s.output_dir = cfg.text("output_dir", "output");
    s.run_info = cfg.text("run_info", (fs::path(s.output_dir) / "run_info.json").string());
    s.threads = static_cast<int>(cfg.integer("threads", 0));
    return s;
}

Scheme read_scheme(const Config& cfg) {
    // fct = 1 (default): the redesigned flux-corrected transport with the admissibility limiter, which works on
    // the centred step, and the L-stable source step. fct = 0: the upwind step and the source step of run.py,
    // with every default as before the change.
    Scheme x;
    x.fct.on = cfg.integer("fct", 1) != 0;
    x.centred_fluxes = cfg.integer("centred_fluxes", x.fct.on ? 1 : 0) != 0;
    x.fct.acoustic = cfg.number("fct_acoustic", x.fct.on ? 1.0 : 0.0);
    x.fct.cap = cfg.number("fct_exp_pre", x.fct.on ? 0.02 : 0.0);
    x.fct.admissible = cfg.number("fct_admissible", x.fct.on ? 0.5 : 0.0);
    if (x.fct.on && !x.centred_fluxes)
        throw std::runtime_error("fct = 1 (the default) needs centred_fluxes = 1; give fct = 0 for the upwind step");
    if (!(x.fct.acoustic >= 0) || !(x.fct.cap >= 0))
        throw std::runtime_error("fct_acoustic and fct_exp_pre must not be negative");
    if (!(x.fct.admissible >= 0 && x.fct.admissible < 1))  // kappa >= 1 would zero or reverse fluxes
        throw std::runtime_error("fct_admissible must be at least 0 and less than 1");
    if (!x.fct.on && (x.fct.acoustic > 0 || x.fct.cap > 0 || x.fct.admissible > 0))
        throw std::runtime_error("fct_acoustic, fct_exp_pre and fct_admissible need fct = 1");
    // implicit_source follows fct; implicit_source = 0: the explicit source step of run.py (README.md)
    x.implicit_source = cfg.integer("implicit_source", x.fct.on ? 1 : 0) != 0;
    // sigma_vacuum follows implicit_source; sigma_vacuum = 0: sigma_lo without the vacuum energy (README.md)
    x.sigma_vacuum = cfg.integer("sigma_vacuum", x.implicit_source ? 1 : 0) != 0;
    if (x.sigma_vacuum && !x.implicit_source) throw std::runtime_error("sigma_vacuum needs implicit_source = 1");
    return x;
}

std::string describe_fluid_step(const Scheme& scheme) {
    const char* const source = !scheme.implicit_source ? ""
                               : scheme.sigma_vacuum   ? ", L-stable source step (sigma_lo with the vacuum energy)"
                                                       : ", L-stable source step";
    if (!scheme.fct.on) return std::string(scheme.centred_fluxes ? "upwind, centred fluxes" : "upwind") + source;
    char text[200];
    std::snprintf(text, sizeof text,
                  "flux-corrected transport (acoustic c = %g, expansion cap %g, admissibility limiter %g)%s",
                  scheme.fct.acoustic, scheme.fct.cap, scheme.fct.admissible, source);
    return text;
}

int set_threads(const Settings& settings) {
#ifdef _OPENMP
    if (settings.threads > 0) omp_set_num_threads(settings.threads);
    return omp_get_max_threads();
#else
    (void)settings;
    return 1;
#endif
}

long long progress_interval(const Settings& settings) {
    return settings.progress_every > 0 ? settings.progress_every : std::max(1LL, settings.nsteps / 10);
}

bool snapshot_after(const Settings& settings, long long step) {
    return step % settings.psteps == 0 || step > settings.nsteps - settings.last_snapshots;
}

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char escaped[8];
            std::snprintf(escaped, sizeof escaped, "\\u%04x", static_cast<unsigned>(c));
            out += escaped;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

std::string json_number(double x) {
    if (!std::isfinite(x)) return "null";
    char text[32];
    std::snprintf(text, sizeof text, "%.17g", x);
    return text;
}

std::string json_text(const JsonObject& object, int level) {
    const std::string indent(2 * static_cast<std::size_t>(level + 1), ' ');
    std::string out = "{";
    for (std::size_t i = 0; i < object.size(); ++i)
        out += (i ? ",\n" : "\n") + indent + json_string(object[i].first) + ": " + object[i].second;
    return out + "\n" + std::string(2 * static_cast<std::size_t>(level), ' ') + "}";
}

InitialField initial_field(const Settings& settings, const potential::cpu::Potential& V, const Lattice& L) {
    if (!settings.initial_profile.empty()) {
        NpyArray a = read_npy(settings.initial_profile);
        if (a.shape.size() != 1 || a.data.size() != L.r.size())
            throw std::runtime_error(settings.initial_profile + ": expected a 1-D array with a value at each of the " +
                                     std::to_string(L.r.size()) + " lattice nodes");
        std::printf("[field_fluid] initial profile from %s: phi(0) = %.12g\n", settings.initial_profile.c_str(),
                    a.data[0]);
        return {std::move(a.data),
                {{"source", json_string("initial_profile")}, {"file", json_string(settings.initial_profile)}}};
    }
    const double T = settings.Tn;
    const Bounce b = critical_bubble(V, T, L.r, settings.vt_scan_max, settings.vt_scan_points);
    return {b.phi,
            {{"source", json_string("bounce")}, {"T", json_number(T)}, {"vt", json_number(b.vt)},
             {"vt_grid", json_number(b.vt_grid)}, {"phi_top", json_number(b.phi_top)},
             {"phi_bar", json_number(b.phi_bar)}, {"rscale", json_number(b.rscale)}, {"phi0", json_number(b.phi0)},
             {"S3", json_number(b.S3)}, {"S3_over_T", json_number(b.S3 / T)}, {"virial", json_number(b.virial)},
             {"r_match", json_number(b.r_match)}, {"m_false", json_number(b.m)},
             {"bisections", json_number(b.bisections)}}};
}

void write_initial_state(const Settings& settings, const Lattice& L, const State& s) {
    const fs::path dir = settings.output_dir;
    write_npz((dir / "critical_bubble.npz").string(), {{"r", L.r}, {"phi", s.phi}});
    write_npz((dir / "critical_plasma.npz").string(),
              {{"r", L.r}, {"P", s.prim.P}, {"tau", s.cons.tau}, {"Z", s.cons.Z}});
}

void write_snapshot(const Settings& settings, const Lattice& L, long long step, const State& s) {
    const double t = static_cast<double>(step - 1) * L.dt;
    Vec xi(L.r.size());
    for (std::size_t j = 0; j < xi.size(); ++j) xi[j] = L.r[j] / t;
    const fs::path file = fs::path(settings.output_dir) / ("profiles_step_new" + std::to_string(step) + ".npz");
    write_npz(file.string(), {{"r", L.r}, {"xi", xi}, {"phi", s.phi}, {"phidot", s.phidot}, {"psi", s.psi},
                              {"v", s.prim.v}, {"T", s.prim.T}, {"P", s.prim.P}, {"tau", s.cons.tau},
                              {"Z", s.cons.Z}});
}

double ms_per_step(const RunResult& res) {
    return res.steps > 0 ? 1e3 * res.seconds / static_cast<double>(res.steps) : 0.0;
}

RunResult evolve(const Settings& settings, const Lattice& L, const potential::cpu::Potential& V, State& s) {
    TimeStep step(L, V, s, settings.scheme);
    const long long nsteps = settings.nsteps;
    const long long report = progress_interval(settings);
    double eta = settings.eta;
    std::size_t next_switch = 0;
    RunResult res;
    const auto t0 = std::chrono::steady_clock::now();
    const auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    for (long long k = 1; k <= nsteps; ++k) {  // step k takes the state from t = (k - 1) dt to k dt
        for (; next_switch < settings.eta_schedule.size() && settings.eta_schedule[next_switch].step < k; ++next_switch)
            eta = settings.eta_schedule[next_switch].eta;
        res.steps = k;
        try {
            step.advance(s, eta);
        } catch (const primitive_variables::ConversionError& e) {
            res.error = std::string(e.what()) + " in step " + std::to_string(k);
            break;
        }
        if (const std::string bad = first_nonfinite(s, L.N); !bad.empty()) {
            res.error = "non-finite " + bad + " in step " + std::to_string(k);
            break;
        }
        if (snapshot_after(settings, k)) {
            write_snapshot(settings, L, k, s);
            ++res.snapshots;
        }
        if (k % report == 0 && k < nsteps) {
            const double el = elapsed();
            std::printf("[field_fluid] step %lld/%lld  %.1f s elapsed, ~%.0f s left\n", k, nsteps, el,
                        el / static_cast<double>(k) * static_cast<double>(nsteps - k));
            std::fflush(stdout);
        }
    }
    res.seconds = elapsed();
    res.admissible_cuts = step.admissible_cuts();
    return res;
}

void write_run_info(const Config& cfg, const Settings& settings, const potential::cpu::Potential& V, const Lattice& L,
                    const JsonObject& program, const JsonObject& start, const RunResult& res, double elapsed) {
    JsonObject config;
    for (const auto& [key, value] : cfg.values()) config.emplace_back(key, json_string(value));
    JsonObject info{{"status", json_string(res.error.empty() ? "ok" : "failed")}};
    if (!res.error.empty()) info.emplace_back("error", json_string(res.error));
    info.insert(info.end(), program.begin(), program.end());
    info.emplace_back("potential", json_string(V.describe()));
    info.emplace_back("config_file", json_string(cfg.file()));
    info.emplace_back("config", json_text(config, 1));
    info.emplace_back("eta", json_number(settings.eta));
    if (!settings.eta_schedule.empty()) {
        info.emplace_back("eta_switches", json_number(static_cast<double>(settings.eta_schedule.size())));
        info.emplace_back("eta_final", json_number(settings.eta_schedule.back().eta));
    }
    info.emplace_back("N", json_number(L.N));
    info.emplace_back("nsteps", json_number(static_cast<double>(settings.nsteps)));
    info.emplace_back("initial_state", json_text(start, 1));
    info.emplace_back("elapsed_s", json_number(elapsed));
    info.emplace_back("time_loop", json_text({{"centred_fluxes", settings.scheme.centred_fluxes ? "true" : "false"},
                                              {"fct", settings.scheme.fct.on ? "true" : "false"},
                                              {"fct_acoustic", json_number(settings.scheme.fct.acoustic)},
                                              {"fct_exp_pre", json_number(settings.scheme.fct.cap)},
                                              {"fct_admissible", json_number(settings.scheme.fct.admissible)},
                                              {"fct_admissible_cuts", json_number(static_cast<double>(res.admissible_cuts))},
                                              {"implicit_source", settings.scheme.implicit_source ? "true" : "false"},
                                              {"sigma_vacuum", settings.scheme.sigma_vacuum ? "true" : "false"},
                                              {"steps", json_number(static_cast<double>(res.steps))},
                                              {"seconds", json_number(res.seconds)},
                                              {"ms_per_step", json_number(ms_per_step(res))}},
                                             1));
    info.emplace_back("snapshots", json_number(res.snapshots));
    std::ofstream out(settings.run_info, std::ios::binary);
    out << json_text(info) << "\n";
    if (!out) throw std::runtime_error("cannot write " + settings.run_info);
}

Run::Run(const Config& cfg, std::string tag)
    : cfg_(cfg), tag_(std::move(tag)), V_(::potential::make_potential(cfg)), settings_(read_settings(cfg)) {}

void Run::start(const std::string& throttling) {
    const char* tag = tag_.c_str();
    for (const std::string& key : cfg_.unused_keys())
        std::fprintf(stderr, "[%s] warning: configuration key '%s' is not used\n", tag, key.c_str());
    threads_ = set_threads(settings_);
    const Lattice& L = L_.emplace(settings_.R, settings_.dr, settings_.dt);
    fs::create_directories(settings_.output_dir);
    std::printf("[%s] %s\n", tag, V_->describe().c_str());
    std::printf("[%s] Tn = %g GeV, eta = %g GeV, lattice: N = %d, dr = %g, dt = %g, R = %g GeV^-1\n", tag,
                settings_.Tn, settings_.eta, L.N, L.dr, L.dt, L.r[L.N]);
    if (!throttling.empty()) std::printf("[%s] Windows power throttling: %s\n", tag, throttling.c_str());
    std::fflush(stdout);
    field_ = initial_field(settings_, *V_, L);
    s_ = initial_state(*V_, field_.phi, settings_.Tn);
    write_initial_state(settings_, L, s_);
}

void Run::log_time_loop(const std::string& where) const {
    const char* tag = tag_.c_str();
    std::printf("[%s] %lld steps (t_max = %g GeV^-1), snapshot every %lld steps, %s\n", tag, settings_.nsteps,
                static_cast<double>(settings_.nsteps) * L_->dt, settings_.psteps, where.c_str());
    std::printf("[%s] fluid step: %s\n", tag, describe_fluid_step(settings_.scheme).c_str());
    if (!settings_.eta_schedule.empty())
        std::printf("[%s] eta schedule: %zu switch(es), the last to eta = %g GeV at step %lld\n", tag,
                    settings_.eta_schedule.size(), settings_.eta_schedule.back().eta, settings_.eta_schedule.back().step);
    std::fflush(stdout);
}

int Run::finish(const JsonObject& program, const RunResult& res, int decimals,
                std::chrono::steady_clock::time_point t_start) const {
    const char* tag = tag_.c_str();
    if (settings_.scheme.fct.admissible > 0)
        std::printf("[%s] admissibility limiter: %lld of %lld edge-steps cut\n", tag, res.admissible_cuts,
                    res.steps * (L_->N - 1));
    write_run_info(cfg_, settings_, *V_, *L_, program, field_.about, res,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    std::printf("[%s] %s: %lld steps in %.*f s (%.*f ms/step), %d snapshot(s) in %s%s%s\n", tag,
                res.error.empty() ? "done" : "FAILED", res.steps, decimals, res.seconds, decimals + 2, ms_per_step(res),
                res.snapshots, settings_.output_dir.c_str(), res.error.empty() ? "" : ": ", res.error.c_str());
    return res.error.empty() ? 0 : 1;
}
