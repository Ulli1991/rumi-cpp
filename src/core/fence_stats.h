#pragma once
// NBODY_FENCE_STATS=1 (gpu-idle prototype): count Kokkos fences (by name), deep copies (by direction) and kernel
// launches per step through the Kokkos Tools callbacks; rank 0 prints the table after every step.
// NBODY_KERNEL_PROFILE=1: fence before and after every Kokkos kernel launch (parallel_for / reduce / scan) and print
// a sorted per-kernel wall-time, call-count, mean-us, max-ms, and %-of-total table after every step.
#include <Kokkos_Core.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <algorithm>
#include <execinfo.h>
#include <dlfcn.h>
#include "host_exec.h"

namespace fence_stats {
struct KernelRow {
    long long calls = 0;
    double sec = 0.0;
    double max_sec = 0.0;
    char kind = 'F';   // F = parallel_for, R = reduce, S = scan
};

struct Stats {
    std::map<std::string, long long> fences;
    long long dc_h2d = 0, dc_d2h = 0, dc_d2d = 0, dc_h2h = 0;
    long long pfor = 0, pred = 0, pscan = 0;
    std::map<std::string, long long> sites;   // NBODY_FENCE_STATS=2: fence name + raw return addresses
    std::map<std::string, KernelRow> kernels; // NBODY_KERNEL_PROFILE=1: exact fenced time per kernel name
};
inline Stats& S() { static Stats s; return s; }
inline bool& on() { static bool b = false; return b; }
inline bool& kprof_on() { static bool b = false; return b; }
inline bool& in_kprof_fence() {
    static thread_local bool f = false;
    return f;
}
inline int& mode() { static int m = 0; return m; }

struct ActiveKernel {
    std::string name;
    char kind = 'F';
    std::chrono::steady_clock::time_point t0;
    bool valid = false;
};
inline ActiveKernel& cur_kernel() {
    static thread_local ActiveKernel ak;
    return ak;
}

inline void kprof_sync() {
    if (host_exec() || in_kprof_fence()) return;
    in_kprof_fence() = true;
    Kokkos::DefaultExecutionSpace().fence("kprof_sync");
    in_kprof_fence() = false;
}

inline void begin_fence(const char* name, uint32_t, uint64_t*) {
    if (in_kprof_fence()) return;
    if (!on()) return;
    S().fences[name]++;
    if (mode() >= 2 && std::strncmp(name, "Kokkos::Tools::invoke", 21) != 0) {
        void* bt[10];
        int n = backtrace(bt, 10);
        char key[512];
        int len = std::snprintf(key, sizeof key, "%.40s |", name);
        // offsets in the loaded object (dladdr): addr2line -f -e <binary> <offset> resolves them despite ASLR
        for (int k = 2; k < n && len < 480; k++) {
            Dl_info info;
            if (dladdr(bt[k], &info) && info.dli_fbase)
                len += std::snprintf(key + len, sizeof key - len, " %s+%#lx", std::strrchr(info.dli_fname, '/') ?
                                     std::strrchr(info.dli_fname, '/') + 1 : info.dli_fname,
                                     (unsigned long)((char*)bt[k] - (char*)info.dli_fbase));
            else
                len += std::snprintf(key + len, sizeof key - len, " %p", bt[k]);
        }
        S().sites[key]++;
    }
}
inline void end_fence(uint64_t) {}

inline void begin_kernel_common(const char* name, char kind) {
    if (!kprof_on() || host_exec()) return;
    kprof_sync();
    auto& ak = cur_kernel();
    ak.name = (name && name[0]) ? name : "<unnamed>";
    ak.kind = kind;
    ak.t0 = std::chrono::steady_clock::now();
    ak.valid = true;
}

inline void begin_pfor(const char* name, uint32_t, uint64_t*) {
    if (on()) S().pfor++;
    begin_kernel_common(name, 'F');
}
inline void begin_pred(const char* name, uint32_t, uint64_t*) {
    if (on()) S().pred++;
    begin_kernel_common(name, 'R');
}
inline void begin_pscan(const char* name, uint32_t, uint64_t*) {
    if (on()) S().pscan++;
    begin_kernel_common(name, 'S');
}
inline void end_k(uint64_t) {
    auto& ak = cur_kernel();
    if (!ak.valid) return;
    kprof_sync();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ak.t0).count();
    ak.valid = false;
    auto& row = S().kernels[ak.name];
    row.calls++;
    row.sec += dt;
    if (dt > row.max_sec) row.max_sec = dt;
    row.kind = ak.kind;
}
inline void begin_dc(Kokkos::Tools::SpaceHandle dst, const char*, const void*, Kokkos::Tools::SpaceHandle src,
                     const char*, const void*, uint64_t) {
    if (!on()) return;
    bool dh = std::strcmp(dst.name, "Host") == 0, sh = std::strcmp(src.name, "Host") == 0;
    if (dh && sh) S().dc_h2h++;
    else if (dh) S().dc_d2h++;
    else if (sh) S().dc_h2d++;
    else S().dc_d2d++;
}

inline void init() {
    const char* e = std::getenv("NBODY_FENCE_STATS");
    const char* kp = std::getenv("NBODY_KERNEL_PROFILE");
    if (e && e[0] && e[0] != '0') {
        on() = true;
        mode() = std::atoi(e);
    }
    if (kp && kp[0] && kp[0] != '0') {
        kprof_on() = true;
    }
    if (!on() && !kprof_on()) return;
    namespace KT = Kokkos::Tools::Experimental;
    KT::set_begin_fence_callback(begin_fence);
    KT::set_end_fence_callback(end_fence);
    KT::set_begin_parallel_for_callback(begin_pfor);
    KT::set_end_parallel_for_callback(end_k);
    KT::set_begin_parallel_reduce_callback(begin_pred);
    KT::set_end_parallel_reduce_callback(end_k);
    KT::set_begin_parallel_scan_callback(begin_pscan);
    KT::set_end_parallel_scan_callback(end_k);
    if (on()) KT::set_begin_deep_copy_callback(begin_dc);
}

inline void report(int step, bool print) {
    if (!on() && !kprof_on()) return;
    auto& s = S();
    if (print && on()) {
        long long tot = 0;
        std::vector<std::pair<long long, std::string>> v;
        for (auto& kv : s.fences) { tot += kv.second; v.push_back({kv.second, kv.first}); }
        std::sort(v.rbegin(), v.rend());
        std::printf("FENCE_STATS step %d: fences %lld, deep_copy h2d %lld d2h %lld d2d %lld h2h %lld, "
                    "parallel_for %lld reduce %lld scan %lld\n", step, tot, s.dc_h2d, s.dc_d2h, s.dc_d2d, s.dc_h2h,
                    s.pfor, s.pred, s.pscan);
        for (size_t i = 0; i < v.size() && i < 25; i++)
            std::printf("FENCE_STATS   %9lld  %s\n", v[i].first, v[i].second.c_str());
        if (mode() >= 2) {
            std::vector<std::pair<long long, std::string>> w;
            for (auto& kv : s.sites) w.push_back({kv.second, kv.first});
            std::sort(w.rbegin(), w.rend());
            for (size_t i = 0; i < w.size() && i < 600; i++)
                std::printf("FENCE_SITE %9lld %s\n", w[i].first, w[i].second.c_str());
        }
        std::fflush(stdout);
    }
    if (print && kprof_on() && !s.kernels.empty()) {
        double tot_sec = 0.0;
        long long tot_calls = 0;
        struct Item { double sec; std::string name; KernelRow r; };
        std::vector<Item> items;
        items.reserve(s.kernels.size());
        for (const auto& kv : s.kernels) {
            tot_sec += kv.second.sec;
            tot_calls += kv.second.calls;
            items.push_back({kv.second.sec, kv.first, kv.second});
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.sec > b.sec; });
        std::printf("KERNEL_PROFILE step %d: %zu unique kernels, %lld launches, %.4f s total device kernel time\n",
                    step, items.size(), tot_calls, tot_sec);
        std::printf("  %-34s %4s %10s %10s %10s %10s %7s\n",
                    "Kernel", "Kind", "Calls", "Total[s]", "Mean[us]", "Max[ms]", "Share%");
        for (const auto& it : items) {
            const double pct = tot_sec > 0.0 ? (100.0 * it.sec / tot_sec) : 0.0;
            const double mean_us = it.r.calls > 0 ? (1e6 * it.sec / it.r.calls) : 0.0;
            std::printf("  %-34.34s %4c %10lld %10.4f %10.2f %10.3f %6.2f%%\n",
                        it.name.c_str(), it.r.kind, it.r.calls, it.sec, mean_us, 1e3 * it.r.max_sec, pct);
        }
        std::fflush(stdout);
    }
    s = Stats();
}
}  // namespace fence_stats
