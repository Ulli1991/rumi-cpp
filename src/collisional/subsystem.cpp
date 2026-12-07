#include "small_for.h"
#include "lean_sync.h"
#include "device_staging.h"
#include "host_exec.h"
#include <climits>
#include "subsystem.h"
#include "pert_rates.h"
#include "stellar_cache.h"
#include "collisional_config.h"
#include "constants.h"
#include "diagnostics.h"
#include "stall.h"
#include <algorithm>
#include <unordered_map>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

// Global subsystem manager instance
SubsystemManager g_subsystem_mgr;

// ============================================================================
// Cached pid → array index map
// ============================================================================

void SubsystemManager::rebuild_pid_to_idx(const Particles& p) {
    // Local managers (LogH batches) borrow the global map
    if (this != &g_subsystem_mgr) {
        g_subsystem_mgr.rebuild_pid_to_idx(p);
        shared_map_ = &g_subsystem_mgr;   // no copy of the O(max_pid) vector
        return;
    }
    // Incremental: only the slots touched since the last build (O(count) instead of O(N) per call)
    const int lo = p.layout_dirty_lo, hi = std::min(p.layout_dirty_hi, p.N);
    if (map_source_ == &p && !pid_to_idx_.empty() && p.layout_dirty_hi != INT_MAX) {
        for (int pid : p.removed_pid_log)
            if (pid >= 0 && pid < (int)pid_to_idx_.size()) pid_to_idx_[pid] = -1;
        bool ok = true;
        if (lo < hi) {
            auto h_rng = host_copy(Kokkos::subview(p.particle_id, Kokkos::pair<int,int>(lo, hi)));
            for (int i = lo; i < hi && ok; i++) {
                int pid = h_rng(i - lo);
                if (pid < 0 || pid >= (int)pid_to_idx_.size()) ok = false;
                else pid_to_idx_[pid] = i;
            }
        }
        if (ok) {
            p.layout_dirty_lo = INT_MAX; p.layout_dirty_hi = 0; p.removed_pid_log.clear();
            if (std::getenv("NBODY_CHECK_PIDMAP")) check_pid_to_idx(p);
            return;
        }
    }
    auto h_pid = host_copy(Kokkos::subview(p.particle_id, Kokkos::make_pair(0, p.N)));
    int max_pid = 0;
    for (int i = 0; i < p.N; i++) max_pid = std::max(max_pid, h_pid(i));
    if ((int)pid_to_idx_.size() < max_pid + 1) {
        pid_to_idx_.resize(max_pid + 1, -1);
    } else {
        std::fill(pid_to_idx_.begin(), pid_to_idx_.end(), -1);
    }
    for (int i = 0; i < p.N; i++) pid_to_idx_[h_pid(i)] = i;
    pid_to_idx_max_ = max_pid;
    map_source_ = &p;
    p.layout_dirty_lo = INT_MAX; p.layout_dirty_hi = 0; p.removed_pid_log.clear();
}

void SubsystemManager::check_pid_to_idx(const Particles& p) const {
    auto h_pid = host_copy(Kokkos::subview(p.particle_id, Kokkos::make_pair(0, p.N)));
    std::vector<int> full(pid_to_idx_.size(), -1);
    for (int i = 0; i < p.N; i++) if (h_pid(i) >= 0 && h_pid(i) < (int)full.size()) full[h_pid(i)] = i;
    // A host subtree (host_exec.h) maps only its set's ids to host slots; every other id keeps its device slot
    if (host_exec()) {
        for (int i = 0; i < p.N; i++)
            if (pid_to_idx_[h_pid(i)] != i) {
                std::fprintf(stderr, "PIDMAP MISMATCH (host subtree) pid=%d map=%d actual=%d\n", h_pid(i),
                             pid_to_idx_[h_pid(i)], i);
                std::abort();
            }
        return;
    }
    for (size_t k = 0; k < full.size(); k++)
        if (full[k] != pid_to_idx_[k]) {
            std::fprintf(stderr, "PIDMAP MISMATCH pid=%zu map=%d actual=%d\n", k, pid_to_idx_[k], full[k]);
            std::abort();
        }
}

namespace {
// Host copy of the subsystem members' state only (instead of full O(N) arrays per HHS level). The
// columns keep the h_x(idx) call syntax of the code that used full-array mirrors.
struct MemberData {
    enum { X, Y, Z, VX, VY, VZ, AX, AY, AZ, M, DT, PID, NF };
    // particle slot -> member row: dense over the slots' range [lo, lo + loc.size()) (-1: not a member)
    int lo = 0;
    std::vector<int> loc;
    std::vector<int> idx;
    std::vector<double> f[NF];

    struct Col {
        std::vector<double>* v; const std::vector<int>* loc; const int* lo;   // lo by pointer: md may be rebuilt
        double& operator()(int i) const {
            const int k = i - *lo;
            const int r = (k >= 0 && k < (int)loc->size()) ? (*loc)[k] : -1;
            if (r < 0) {   // a slot outside the gathered members: map and gather disagree
                std::fprintf(stderr, "MemberData: slot %d was not gathered\n", i);
                std::abort();
            }
            return (*v)[r];
        }
    };
    Col col(int k) { return Col{&f[k], &loc, &lo}; }

    // Rows in first-appearance order of the valid slots
    template <class Slots>
    void build(const Slots& for_each_slot, int N) {
        int mn = INT_MAX, mx = -1;
        for_each_slot([&](int i) { if (i >= 0 && i < N) { mn = std::min(mn, i); mx = std::max(mx, i); } });
        if (mx < 0) return;
        lo = mn;
        loc.assign(mx - mn + 1, -1);
        for_each_slot([&](int i) {
            if (i < 0 || i >= N) return;
            int& r = loc[i - lo];
            if (r < 0) { r = (int)idx.size(); idx.push_back(i); }
        });
    }

    MemberData(const std::vector<Subsystem>& subs, const std::vector<int>& p2i, const Particles& p) {
        build([&](auto&& fn) {
            for (const auto& sub : subs)
                for (int pid : sub.particle_ids) fn((pid >= 0 && pid < (int)p2i.size()) ? p2i[pid] : -1);
        }, p.N);
        gather(p);
    }
    MemberData(const std::vector<int>& slots, const Particles& p) {
        build([&](auto&& fn) { for (int i : slots) fn(i); }, p.N);
        gather(p);
    }

    void gather(const Particles& p) {
        const int n = (int)idx.size();
        for (auto& v : f) v.resize(n);
        if (n == 0) return;
        DeviceStaging& st = DeviceStaging::get<1>();
        st.reserve(n, NF);
        std::copy(idx.begin(), idx.end(), st.h_idx.data());
        st.upload_idx(n);
        auto d_idx = raw(st.d_idx);
        auto d_buf = raw(st.d_buf);
        auto px = raw(p.x), py = raw(p.y), pz = raw(p.z), pvx = raw(p.vx), pvy = raw(p.vy), pvz = raw(p.vz);
        auto pax = raw(p.ax), pay = raw(p.ay), paz = raw(p.az), pm = raw(p.mass), pdt = raw(p.dt_adapt);
        auto ppid = raw(p.particle_id);
        small_for("member_gather", n, KOKKOS_LAMBDA(int k) {
            int i = d_idx(k);
            double* b = &d_buf(k * NF);
            b[X] = px(i); b[Y] = py(i); b[Z] = pz(i); b[VX] = pvx(i); b[VY] = pvy(i); b[VZ] = pvz(i);
            b[AX] = pax(i); b[AY] = pay(i); b[AZ] = paz(i); b[M] = pm(i); b[DT] = pdt(i);
            b[PID] = (double)ppid(i);   // ids are exactly representable
        });
        st.download_buf((size_t)n * NF);
        auto h_buf = st.h_buf;
        for (int k = 0; k < n; k++)
            for (int c = 0; c < NF; c++) f[c][k] = h_buf(k * NF + c);
    }

    // Write the members' dt back to the device
    void scatter_dt(Particles& p) const {
        const int n = (int)idx.size();
        if (n == 0) return;
        DeviceStaging& st = DeviceStaging::get<1>();
        st.reserve(n, 1);
        for (int k = 0; k < n; k++) { st.h_idx(k) = idx[k]; st.h_buf(k) = f[DT][k]; }
        st.upload_idx(n);
        st.upload_buf(n);
        auto d_idx = raw(st.d_idx);
        auto d_dt = raw(st.d_buf);
        auto pdt = raw(p.dt_adapt);
        small_for("member_scatter_dt", n, KOKKOS_LAMBDA(int k) { pdt(d_idx(k)) = d_dt(k); });
    }
};
}  // namespace

// ============================================================================
// GPU buffer allocation
// ============================================================================

namespace {
// Device buffer, or host memory inside a host subtree (zero-filled, like a View allocation)
std::vector<std::shared_ptr<void>> g_host_buf_mem;
template <class T>
Kokkos::View<T*> alloc_buf(const char* label, size_t n) {
    if (host_exec()) return host_view<Kokkos::View<T*>>(g_host_buf_mem, n);
    return Kokkos::View<T*>(label, n);
}
}  // namespace

void SubsystemManager::allocate_ngb_buffers(int max_pairs) {
    if (max_pairs <= max_ngb_pairs) return;
    max_ngb_pairs = max_pairs;
    ngb_pair_i     = alloc_buf<int>("ngb_i", max_pairs);
    ngb_pair_j     = alloc_buf<int>("ngb_j", max_pairs);
    ngb_pair_a     = alloc_buf<double>("ngb_a", max_pairs);
    ngb_pair_e     = alloc_buf<double>("ngb_e", max_pairs);
    ngb_pair_E     = alloc_buf<double>("ngb_E", max_pairs);
    ngb_pair_bound = alloc_buf<int>("ngb_bound", max_pairs);
    ngb_count      = alloc_buf<int>("ngb_count", 1);
}

void SubsystemManager::use_host_buffers(bool on) {
    if (on == host_buffers_) return;
    Buffers cur{ngb_pair_i, ngb_pair_j, ngb_pair_bound, ngb_count, cm_buf_, flag_buf_, ngb_pair_a, ngb_pair_e,
                ngb_pair_E, cm_buf_host_, max_ngb_pairs};
    const Buffers& b = parked_;
    ngb_pair_i = b.ngb_i; ngb_pair_j = b.ngb_j; ngb_pair_bound = b.ngb_bound; ngb_count = b.ngb_count;
    cm_buf_ = b.cm_buf; flag_buf_ = b.flag_buf; ngb_pair_a = b.ngb_a; ngb_pair_e = b.ngb_e; ngb_pair_E = b.ngb_E;
    cm_buf_host_ = b.cm_buf_host; max_ngb_pairs = b.max_ngb_pairs;
    parked_ = cur;
    host_buffers_ = on;
    // the host set starts as large as the device set
    if (on && max_ngb_pairs < parked_.max_ngb_pairs) {
        HostExecScope hs;
        const int n = parked_.max_ngb_pairs;
        max_ngb_pairs = 0;
        allocate_ngb_buffers(n);
    }
}

void SubsystemManager::reset_ngb_count() {
    if (ngb_count.extent(0) > 0) {
        dcopy(ngb_count, 0);
    }
}

// ============================================================================
// Union-Find for connected components
// ============================================================================

struct UnionFind {
    std::vector<int> parent, rank_uf;

    UnionFind(int n) : parent(n), rank_uf(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int find(int x) {
        if (x < 0 || x >= (int)parent.size()) {
            std::fprintf(stderr, "UnionFind: index %d outside [0, %zu)\n", x, parent.size());
            std::abort();
        }
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void unite(int x, int y) {
        x = find(x); y = find(y);
        if (x == y) return;
        if (rank_uf[x] < rank_uf[y]) std::swap(x, y);
        parent[y] = x;
        if (rank_uf[x] == rank_uf[y]) rank_uf[x]++;
    }
};

// ============================================================================
// Mardling (2001) stability criterion
// ============================================================================

bool SubsystemManager::mardling_stability(double a_in, double a_out, double e_out,
                                           double m1, double m2, double m3, double i_mut) {
    // Mardling & Aarseth (2001), as used by Rantala et al. (2023, Sec. 3.11): the triple is stable if
    //   R_p = a_out (1 - e_out) > R_p,crit = 2.8 [(1 + q_out) (1 + e_out) / sqrt(1 - e_out)]^(2/5) (1 - 0.3 i/pi) a_in
    // with q_out = m3 / (m1 + m2) and i the mutual inclination in radians (0..pi). (Rantala et al. 2023 misplace a
    // parenthesis, "(1+q_out (1+e_out)/...)"; this is the MA01 form.) The criterion does not involve e_in.
    if (!(a_in > 0.0) || !(a_out > 0.0) || !(e_out < 1.0)) return false;
    const double q_out = m3 / (m1 + m2);
    const double i = std::min(std::max(i_mut, 0.0), M_PI);
    const double Rp_crit = 2.8 * std::pow((1.0 + q_out) * (1.0 + e_out) / std::sqrt(1.0 - e_out), 0.4) *
                           (1.0 - 0.3 * i / M_PI) * a_in;
    return a_out * (1.0 - e_out) > Rp_crit;
}

double SubsystemManager::mutual_inclination(const double r_in[3], const double v_in[3],
                                            const double r_out[3], const double v_out[3]) {
    const double L_in[3] = {r_in[1]*v_in[2] - r_in[2]*v_in[1], r_in[2]*v_in[0] - r_in[0]*v_in[2],
                            r_in[0]*v_in[1] - r_in[1]*v_in[0]};
    const double L_out[3] = {r_out[1]*v_out[2] - r_out[2]*v_out[1], r_out[2]*v_out[0] - r_out[0]*v_out[2],
                             r_out[0]*v_out[1] - r_out[1]*v_out[0]};
    const double n_in = std::sqrt(L_in[0]*L_in[0] + L_in[1]*L_in[1] + L_in[2]*L_in[2]);
    const double n_out = std::sqrt(L_out[0]*L_out[0] + L_out[1]*L_out[1] + L_out[2]*L_out[2]);
    if (!(n_in > 0.0) || !(n_out > 0.0)) return 0.0;
    const double c = (L_in[0]*L_out[0] + L_in[1]*L_out[1] + L_in[2]*L_out[2]) / (n_in * n_out);
    return std::acos(std::min(1.0, std::max(-1.0, c)));
}

// ============================================================================
// Detect subsystems from neighbor pairs
// ============================================================================

void SubsystemManager::detect_from_pairs(Particles& p, double G, double dt_step,
                                          double r_ngb, double r_ngb_max,
                                          int n_orb_secular) {
    (void)r_ngb;
    (void)r_ngb_max;
    // Rantala et al. 2023, Section 3.5: fresh detection at each HHS level.
    // Save existing subsystems for persistent state transfer, then start fresh.
    std::vector<Subsystem> old_active = std::move(active);
    active.clear();

    // Neighbour count: as neighbor_search_subset read it (same device value; -1: read it here)
    int n_pairs = ngb_count_host;
    if (n_pairs < 0) {
        auto h_count = host_copy(ngb_count);
        n_pairs = h_count(0);
    }
    ngb_count_host = -1;
    if (n_pairs == 0) {
        // No neighbors at this level — no subsystems
        last_level_pairs = 0;
        last_level_bound = 0;
        return;
    }
    n_pairs = std::min(n_pairs, max_ngb_pairs);
    last_level_pairs = n_pairs;

    // Copy neighbor pairs to host: packed by one kernel into a persistent buffer (i, j, a, e, E, bound per pair;
    // the ints are exact as doubles), one transfer instead of six
    constexpr int PF = 6;
    DeviceStaging& st = DeviceStaging::get<3>();
    st.reserve(1, PF * n_pairs);
    {
        auto d_buf = raw(st.d_buf);
        auto pi = raw(ngb_pair_i), pj = raw(ngb_pair_j), pb = raw(ngb_pair_bound);
        auto pa = raw(ngb_pair_a), pe = raw(ngb_pair_e), pE = raw(ngb_pair_E);
        small_for("ngb_pair_pack", n_pairs, KOKKOS_LAMBDA(int k) {
            d_buf(k * PF + 0) = (double)pi(k); d_buf(k * PF + 1) = (double)pj(k);
            d_buf(k * PF + 2) = pa(k); d_buf(k * PF + 3) = pe(k); d_buf(k * PF + 4) = pE(k);
            d_buf(k * PF + 5) = (double)pb(k);
        });
    }
    st.download_buf((size_t)PF * n_pairs);
    auto h_pbuf = st.h_buf;
    auto h_pi = [&](int k) { return (int)h_pbuf(k * PF + 0); };
    auto h_pj = [&](int k) { return (int)h_pbuf(k * PF + 1); };
    auto h_pa = [&](int k) { return h_pbuf(k * PF + 2); };
    auto h_pe = [&](int k) { return h_pbuf(k * PF + 3); };
    auto h_pE = [&](int k) { return h_pbuf(k * PF + 4); };
    auto h_pb = [&](int k) { return (int)h_pbuf(k * PF + 5); };

    // Count bound pairs for diagnostics
    {
        int nb = 0;
        for (int k = 0; k < n_pairs; k++) { if (h_pb(k)) nb++; }
        last_level_bound = nb;
    }

    // Ids, time-steps, masses (and positions for triples) of the pair members only, not all N
    std::vector<int> pair_slots(2 * (size_t)n_pairs);
    for (int k = 0; k < n_pairs; k++) { pair_slots[2 * k] = h_pi(k); pair_slots[2 * k + 1] = h_pj(k); }
    MemberData md(pair_slots, p);
    auto h_pid_d = md.col(MemberData::PID);
    auto h_pid = [&](int i) { return (int)h_pid_d(i); };
    auto h_dt  = md.col(MemberData::DT);

    // Rebuild cached pid → index mapping
    rebuild_pid_to_idx(p);
    const auto& pid_to_idx = pid_to_idx_;
    int max_pid = pid_to_idx_max_;

    // Sort pairs by (min_pid, max_pid) for determinism across MPI ranks
    struct PairInfo {
        int pid_lo, pid_hi;
        double a, e, E_orb;
        bool bound;
    };
    std::vector<PairInfo> pairs(n_pairs);
    for (int k = 0; k < n_pairs; k++) {
        int pi = h_pi(k), pj = h_pj(k);
        // Convert array indices to particle IDs
        int pid_i = h_pid(pi);
        int pid_j = h_pid(pj);
        pairs[k].pid_lo = std::min(pid_i, pid_j);
        pairs[k].pid_hi = std::max(pid_i, pid_j);
        pairs[k].a = h_pa(k);
        pairs[k].e = h_pe(k);
        pairs[k].E_orb = h_pE(k);
        pairs[k].bound = (h_pb(k) != 0);
    }
    std::sort(pairs.begin(), pairs.end(), [](const PairInfo& a, const PairInfo& b) {
        if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
        return a.pid_hi < b.pid_hi;
    });

    // Remove duplicates (same pair may be found by different threads)
    pairs.erase(std::unique(pairs.begin(), pairs.end(),
        [](const PairInfo& a, const PairInfo& b) {
            return a.pid_lo == b.pid_lo && a.pid_hi == b.pid_hi;
        }), pairs.end());

    // Distant fly-bys of a binary member (FLYBY_NGB_CM, default on). The pair test (Rantala et al. 2023, sec. 3.5, Eq. 4: r_peri <
    // r_ngb and 0.5 r / v < dt) takes the member's instantaneous orbital velocity, which reverses every binary period:
    // near a hard binary (hundreds of km/s) a passing star "reaches pericentre" with one member along a straight line
    // the star never follows. The star then joins a 3-body LogH subsystem whose inner binary makes thousands of orbits
    // per step (200k, 10 % binaries, seed 13: a 0.92+0.92 Msun binary at 0.011 AU and a star whose pericentre about the
    // binary is 0.011 pc; LogH hit its step limit in every piece, gave up after 256 subdivisions, |dE/E| +1.1e-9).
    // So for a distant fly-by (unbound, r >= r_ngb) of a particle with exactly one bound partner in this list, test
    // the other particle against the pair's centre of mass instead, the same reasoning by which FROST-CLUSTERS II
    // (Rantala et al. 2025, sec. 2.1) takes binary c.o.m. velocities in the fly-by time steps.
    last_level_flyby_cm_dropped = 0;
    last_level_ngb_mass_kept = 0;
    last_level_weak_split = 0;
    last_level_flyby_curved = 0;
    // A distant fly-by (unbound, r >= r_ngb, accepted by Eq. 4 alone) assumes straight-line motion until pericentre.
    // When the pair's differential acceleration changes its relative velocity by more than that velocity within
    // the time to pericentre, the extrapolation is void: a star orbiting a 258 Msun binary at 260 AU "reached" a
    // light star 0.08 pc away along its orbital velocity (200k, seed 42, step 64), the fake fly-by subsystem carried
    // the binary's pull as an external perturbation and its 6e-11 Myr perturbation step became the level-0 step of
    // both stars (25 HHS levels). Such pairs stay in the field, where the pair time steps resolve them
    {
        auto ax = md.col(MemberData::AX), ay = md.col(MemberData::AY), az = md.col(MemberData::AZ);
        auto px = md.col(MemberData::X), py = md.col(MemberData::Y), pz = md.col(MemberData::Z);
        auto vx = md.col(MemberData::VX), vy = md.col(MemberData::VY), vz = md.col(MemberData::VZ);
        auto pm = md.col(MemberData::M);
        std::vector<PairInfo> kept;
        kept.reserve(pairs.size());
        for (const auto& pr : pairs) {
            if (!pr.bound) {
                const int ia = pid_to_idx[pr.pid_lo], ib = pid_to_idx[pr.pid_hi];
                const double dx = px(ib) - px(ia), dy = py(ib) - py(ia), dz = pz(ib) - pz(ia);
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                const double rs = r_ngb * std::max(1.0, std::cbrt(std::max(pm(ia), pm(ib)) * g_collisional.ngb_inv_mref));
                if (r >= std::max(r_ngb, rs)) {
                    const double ux = vx(ib) - vx(ia), uy = vy(ib) - vy(ia), uz = vz(ib) - vz(ia);
                    const double v = std::sqrt(ux * ux + uy * uy + uz * uz);
                    const double gx = ax(ib) - ax(ia), gy = ay(ib) - ay(ia), gz = az(ib) - az(ia);
                    const double da = std::sqrt(gx * gx + gy * gy + gz * gz);
                    if (v > 0.0 && da * 0.5 * r / v > v) { last_level_flyby_curved++; continue; }
                }
            }
            kept.push_back(pr);
        }
        pairs.swap(kept);
    }
    const bool mass_scaled = g_collisional.ngb_inv_mref > 0.0;
    // Local ids of the pair members: a dense pid -> id array kept between calls (all -1 outside), instead of hash maps
    if (pid_scratch_.size() < pid_to_idx.size()) pid_scratch_.resize(pid_to_idx.size(), -1);
    std::vector<int>& lid = pid_scratch_;
    std::vector<int> lpids;   // local id -> pid
    auto assign_lids = [&]() {
        lpids.clear();
        for (const auto& pr : pairs)
            for (int q : {pr.pid_lo, pr.pid_hi})
                if (lid[q] < 0) { lid[q] = (int)lpids.size(); lpids.push_back(q); }
    };
    auto clear_lids = [&]() { for (int q : lpids) lid[q] = -1; lpids.clear(); };
    if (g_collisional.flyby_ngb_cm || mass_scaled) {
        assign_lids();
        std::vector<int> partner(lpids.size(), -2);   // local id -> its bound partner's pid, -1 with more than one, -2 none
        bool any_partner = false;
        for (const auto& pr : pairs) {
            if (!pr.bound) continue;
            for (int s = 0; s < 2; s++) {
                const int a = s ? pr.pid_hi : pr.pid_lo, b = s ? pr.pid_lo : pr.pid_hi;
                int& t = partner[lid[a]];
                t = (t == -2) ? b : -1;
                any_partner = true;
            }
        }
        if (any_partner || mass_scaled) {
            auto mx = md.col(MemberData::X), my = md.col(MemberData::Y), mz = md.col(MemberData::Z);
            auto mvx = md.col(MemberData::VX), mvy = md.col(MemberData::VY), mvz = md.col(MemberData::VZ);
            auto mm = md.col(MemberData::M);
            // Mass, position and velocity of a particle, or of the c.o.m. of it and its single bound partner
            auto body = [&](int pid, int other, double s[7]) {
                int ids[2] = {pid, -1};
                const int pp = partner[lid[pid]];
                if (pp >= 0 && pp != other) ids[1] = pp;
                for (int k = 0; k < 7; k++) s[k] = 0.0;
                for (int q = 0; q < 2 && ids[q] >= 0; q++) {
                    const int i = pid_to_idx[ids[q]];
                    const double m = mm(i);
                    s[0] += m; s[1] += m * mx(i); s[2] += m * my(i); s[3] += m * mz(i);
                    s[4] += m * mvx(i); s[5] += m * mvy(i); s[6] += m * mvz(i);
                }
                for (int k = 1; k < 7; k++) s[k] /= s[0];
                return ids[1] >= 0;
            };
            // Orbit of B about A: separation r, speed^2 u2, pericentre rp (current r if receding or bound beyond it)
            auto orbit = [&](const double A[7], const double B[7], double& r, double& u2, double& a, double& e) {
                const double rx = B[1] - A[1], ry = B[2] - A[2], rz = B[3] - A[3];
                const double ux = B[4] - A[4], uy = B[5] - A[5], uz = B[6] - A[6];
                r = std::sqrt(rx * rx + ry * ry + rz * rz); u2 = ux * ux + uy * uy + uz * uz;
                const double mu = G * (A[0] + B[0]), en = 0.5 * u2 - mu / r;
                const double lx = ry * uz - rz * uy, ly = rz * ux - rx * uz, lz = rx * uy - ry * ux;
                a = -mu / (2.0 * en);
                e = std::sqrt(std::max(en < 0.0 ? 0.0 : 1.0, 1.0 + 2.0 * en * (lx * lx + ly * ly + lz * lz) / (mu * mu)));
            };
            // Apocentre separation of a particle's bound pair (0 if it has none)
            auto pair_apo = [&](int pid, int other) {
                const int pp = partner[lid[pid]];
                if (pp < 0 || pp == other) return 0.0;
                const int i = pid_to_idx[pid], j = pid_to_idx[pp];
                double P[7] = {mm(i), mx(i), my(i), mz(i), mvx(i), mvy(i), mvz(i)};
                double Q[7] = {mm(j), mx(j), my(j), mz(j), mvx(j), mvy(j), mvz(j)};
                double r, u2, a, e;
                orbit(P, Q, r, u2, a, e);
                return a > 0.0 ? a * (1.0 + e) : r;
            };
            // The internal scale of each particle's other neighbour pairs that pass the unscaled test: apocentre of
            // a bound partner, current separation of a fly-by partner. A perturber's tide is measured against it when
            // the particle has no bound partner: a star bound to a massive body just beyond r_ngb, next to that body's
            // fly-by partner, dominates the fly-by (tidal ratio ~1e3, 3-body reproduction ss_companion_flyby) and
            // left in the field it forced 1e-14 Myr tidal-sampling steps on the subsystem
            // local id -> (partner, scale), CSR in pair order
            std::vector<int> bs_off(mass_scaled ? lpids.size() + 1 : 0, 0);
            std::vector<std::pair<int, double>> bs;
            std::vector<double> pair_sc;   // per pair: its scale, or -1 if not a base pair
            if (mass_scaled) {
                pair_sc.assign(pairs.size(), -1.0);
                for (size_t k = 0; k < pairs.size(); k++) {
                    const auto& pr = pairs[k];
                    const int ia = pid_to_idx[pr.pid_lo], ib = pid_to_idx[pr.pid_hi];
                    double P[7] = {mm(ia), mx(ia), my(ia), mz(ia), mvx(ia), mvy(ia), mvz(ia)};
                    double Q[7] = {mm(ib), mx(ib), my(ib), mz(ib), mvx(ib), mvy(ib), mvz(ib)};
                    double r, u2, a, e;
                    orbit(P, Q, r, u2, a, e);
                    const bool base = (a > 0.0) ? (a < r_ngb || r < r_ngb || a < g_collisional.r_ngb_wide)
                                                : (r < r_ngb || (std::fabs(a) * (e - 1.0) < r_ngb && u2 > 0.0 &&
                                                                 0.5 * r / std::sqrt(u2) < dt_step));
                    if (!base) continue;
                    pair_sc[k] = a > 0.0 ? a * (1.0 + e) : r;
                    bs_off[lid[pr.pid_lo] + 1]++;
                    bs_off[lid[pr.pid_hi] + 1]++;
                }
                for (size_t q = 1; q < bs_off.size(); q++) bs_off[q] += bs_off[q - 1];
                bs.resize(bs_off.back());
                std::vector<int> fill(bs_off.begin(), bs_off.end() - 1);
                for (size_t k = 0; k < pairs.size(); k++) {
                    if (pair_sc[k] < 0.0) continue;
                    const auto& pr = pairs[k];
                    bs[fill[lid[pr.pid_lo]]++] = {pr.pid_hi, pair_sc[k]};
                    bs[fill[lid[pr.pid_hi]]++] = {pr.pid_lo, pair_sc[k]};
                }
            }
            auto scale_of = [&](int pid, int other) {
                const double apo = pair_apo(pid, other);
                if (apo > 0.0) return apo;
                double sc = 0.0;
                if (mass_scaled) {
                    const int l = lid[pid];
                    for (int q = bs_off[l]; q < bs_off[l + 1]; q++) if (bs[q].first != other) sc = std::max(sc, bs[q].second);
                }
                return sc;
            };
            std::vector<PairInfo> kept;
            kept.reserve(pairs.size());
            for (const auto& pr : pairs) {
                bool keep = true;
                if (mass_scaled) {
                    // NGB_MASS_SCALING: the kernel took r_ngb (m_max / <m>)^(1/3). A pair that passes the unscaled
                    // test (Rantala et al. 2023, Eq. 4, component velocities) is a neighbour as before; one that passes only with
                    // the scaled radius joins only as a strong perturber of a binary: tidal ratio at its pericentre
                    // about the binary's c.o.m., 2 m_p R^3 / (M r_p^3) with R the binary's apocentre, above
                    // NGB_MASS_GAMMA. So hard binaries keep their distant stars out (orbit-by-orbit LogH, 900 s
                    // intervals with the bare PeTar radius) and singles keep the old radius
                    const int ia = pid_to_idx[pr.pid_lo], ib = pid_to_idx[pr.pid_hi];
                    double P[7] = {mm(ia), mx(ia), my(ia), mz(ia), mvx(ia), mvy(ia), mvz(ia)};
                    double Q[7] = {mm(ib), mx(ib), my(ib), mz(ib), mvx(ib), mvy(ib), mvz(ib)};
                    double r, u2, a, e;
                    orbit(P, Q, r, u2, a, e);
                    const bool base = (a > 0.0) ? (a < r_ngb || r < r_ngb || a < g_collisional.r_ngb_wide)
                                                : (r < r_ngb || (std::fabs(a) * (e - 1.0) < r_ngb && u2 > 0.0 &&
                                                                 0.5 * r / std::sqrt(u2) < dt_step));
                    if (!base) {
                        keep = false;
                        double A[7], B[7];
                        body(pr.pid_lo, pr.pid_hi, A);
                        body(pr.pid_hi, pr.pid_lo, B);
                        orbit(A, B, r, u2, a, e);
                        double rp = (a > 0.0) ? a * (1.0 - e) : std::fabs(a) * (e - 1.0);
                        // inside the scaled radius already, or reaching pericentre within the step (Eq. 4)
                        const double rs = r_ngb * std::max(1.0, std::cbrt(std::max(mm(ia), mm(ib)) * g_collisional.ngb_inv_mref));
                        const bool soon = a > 0.0 || r < rs || (u2 > 0.0 && 0.5 * r / std::sqrt(u2) < dt_step);
                        rp = std::max(rp, 1e-30);
                        const double Ra = scale_of(pr.pid_lo, pr.pid_hi), Rb = scale_of(pr.pid_hi, pr.pid_lo);
                        const double ga = Ra > 0.0 ? 2.0 * B[0] * Ra * Ra * Ra / (A[0] * rp * rp * rp) : 0.0;
                        const double gb = Rb > 0.0 ? 2.0 * A[0] * Rb * Rb * Rb / (B[0] * rp * rp * rp) : 0.0;
                        if (soon && std::max(ga, gb) >= g_collisional.ngb_mass_gamma) { keep = true; last_level_ngb_mass_kept++; }
                        if (!keep) last_level_flyby_cm_dropped++;
                        if (keep) kept.push_back(pr);
                        continue;
                    }
                }
                if (!pr.bound && g_collisional.flyby_ngb_cm) {
                    const int ia = pid_to_idx[pr.pid_lo], ib = pid_to_idx[pr.pid_hi];
                    const double dx = mx(ib) - mx(ia), dy = my(ib) - my(ia), dz = mz(ib) - mz(ia);
                    double A[7], B[7];
                    const double rn = r_ngb;   // pairs accepted only by the mass-scaled radius were handled above
                    if (std::sqrt(dx * dx + dy * dy + dz * dz) >= rn &&
                        (body(pr.pid_lo, pr.pid_hi, A) | body(pr.pid_hi, pr.pid_lo, B))) {
                        const double rx = B[1] - A[1], ry = B[2] - A[2], rz = B[3] - A[3];
                        const double ux = B[4] - A[4], uy = B[5] - A[5], uz = B[6] - A[6];
                        const double r = std::sqrt(rx * rx + ry * ry + rz * rz), u2 = ux * ux + uy * uy + uz * uz;
                        const double mu = G * (A[0] + B[0]), en = 0.5 * u2 - mu / r;
                        const double lx = ry * uz - rz * uy, ly = rz * ux - rx * uz, lz = rx * uy - ry * ux;
                        const double a = -mu / (2.0 * en);
                        const double e = std::sqrt(std::max(en < 0.0 ? 0.0 : 1.0,
                                                            1.0 + 2.0 * en * (lx * lx + ly * ly + lz * lz) / (mu * mu)));
                        if (en < 0.0) keep = a < rn || r < rn;
                        else keep = r < rn || (std::fabs(a) * (e - 1.0) < rn && u2 > 0.0 &&
                                                  0.5 * r / std::sqrt(u2) < dt_step);
                    }
                }
                if (keep) kept.push_back(pr); else last_level_flyby_cm_dropped++;
            }
            pairs.swap(kept);
        }
        clear_lids();
    }

    // MSTAR_TIDAL_JOIN (C31): bodies that sample an MSTAR group's fast internal motion join the group. In the
    // H-splitting of BIFROST (Rantala et al. 2023, sec. 3.2) the outside bodies act on the members by the FSI kicks; a
    // kick samples the potential of the group's fast internal pairs (period below this level's step) at one phase, so
    // an outside body at d from such a pair (reduced mass mu, semi-major axis a) gets an error of the order of the
    // pair's quadrupole energy G m mu a^2 / d^3 per kick. The tidal-sampling cap (FLYBY_CM_EPS) bounded that by
    // shortening the whole group's step, down to the pericentre passage of its closest pair: a 300-body IMBH cusp sat
    // at HHS level 29 (C30). Instead, a body above the same budget, FLYBY_CM_EPS x |E0| per kick, becomes a member
    // (BIFROST's subsystems contain their strongly coupled neighbours: no perturbers in the regularised step), and
    // MSTAR groups keep only the ordinary step criteria (ff, fb, gradient, eta_pert; fill_cm_velocity drops the cap).
    // IMBH-cusp cut-out without the cap: 5.7e-6 per 1e-4 Myr with the cusp split between group and field, 1.2e-11
    // with the whole cusp in the group (R_NGB 2e-3); the error did not follow the steps (x 0.25: 5.7e-6, 3.7e-6)
    last_level_mstar_joined = 0;
    if (g_collisional.mstar && g_collisional.mstar_tidal_join && g_collisional.flyby_cm_eps > 0.0 &&
        g_collisional.e_ref > 0.0 && !pairs.empty() && dt_step > 0.0) {
        // preliminary components of the pair graph (pid -> compact id)
        std::unordered_map<int, int> cid;
        std::vector<int> cpid;
        for (const auto& pr : pairs)
            for (int q : {pr.pid_lo, pr.pid_hi})
                if (cid.emplace(q, (int)cpid.size()).second) cpid.push_back(q);
        UnionFind puf((int)cpid.size());
        for (const auto& pr : pairs) puf.unite(cid[pr.pid_lo], cid[pr.pid_hi]);
        std::unordered_map<int, std::vector<int>> comp;
        for (int k = 0; k < (int)cpid.size(); k++) comp[puf.find(k)].push_back(cpid[k]);
        std::vector<std::vector<int>> big;
        for (auto& [r, mem] : comp)
            if ((int)mem.size() > LOGH_MAX_BODIES && (int)mem.size() <= g_collisional.mstar_max) {
                std::sort(mem.begin(), mem.end());
                big.push_back(mem);
            }
        std::sort(big.begin(), big.end());   // deterministic order
        const int s0 = std::max(det_start, 0), c0 = det_count < 0 ? p.N - s0 : std::min(det_count, p.N - s0);
        if (!big.empty() && c0 > 0) {
            // host copies of the level's range (a host subtree holds device-typed views over host memory)
            auto cp = [&](auto v) {
                using T = typename decltype(v)::non_const_value_type;
                std::vector<T> out(c0);
                if (host_exec()) std::copy(v.data() + s0, v.data() + s0 + c0, out.begin());
                else {
                    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                                 Kokkos::subview(v, Kokkos::make_pair(s0, s0 + c0)));
                    std::copy(h.data(), h.data() + c0, out.begin());
                }
                return out;
            };
            const auto vx_ = cp(p.x), vy_ = cp(p.y), vz_ = cp(p.z), vvx = cp(p.vx), vvy = cp(p.vy), vvz = cp(p.vz);
            const auto vm = cp(p.mass);
            const auto vpid = cp(p.particle_id);
            auto hx = [&](int k) { return vx_[k]; }; auto hy = [&](int k) { return vy_[k]; };
            auto hz = [&](int k) { return vz_[k]; }; auto hvx = [&](int k) { return vvx[k]; };
            auto hvy = [&](int k) { return vvy[k]; }; auto hvz = [&](int k) { return vvz[k]; };
            auto hm = [&](int k) { return vm[k]; }; auto hpid = [&](int k) { return (int)vpid[k]; };
            const double tol = g_collisional.flyby_cm_eps * g_collisional.e_ref;
            std::unordered_map<int, int> loc;   // pid -> slot in the range copy
            loc.reserve(2 * (size_t)c0);
            for (int k = 0; k < c0; k++) loc.emplace(hpid(k), k);
            std::vector<char> taken(c0, 0);
            for (const auto& mem : big)
                for (int q : mem) { auto it = loc.find(q); if (it != loc.end()) taken[it->second] = 1; }
            std::vector<PairInfo> add;
            std::vector<int> join_slots;
            for (const auto& mem : big) {
                std::vector<int> sl;
                for (int q : mem) { auto it = loc.find(q); if (it != loc.end()) sl.push_back(it->second); }
                if ((int)sl.size() != (int)mem.size()) continue;   // members outside this level's range
                // fast internal pairs: each member with its most bound member partner, period below the level's step
                struct FastPair { double cx, cy, cz, q, a; int pid; };
                std::vector<FastPair> fp;
                std::set<std::pair<int, int>> seen;
                double M = 0, gx = 0, gy = 0, gz = 0;
                for (int i : sl) { M += hm(i); gx += hm(i) * hx(i); gy += hm(i) * hy(i); gz += hm(i) * hz(i); }
                gx /= M; gy /= M; gz /= M;
                double Rg = 0.0, Q = 0.0;
                for (int i : sl) {
                    Rg = std::max(Rg, std::sqrt((hx(i) - gx) * (hx(i) - gx) + (hy(i) - gy) * (hy(i) - gy) +
                                                (hz(i) - gz) * (hz(i) - gz)));
                    int best = -1;
                    double ebest = 0.0;
                    for (int k : sl) {
                        if (k == i) continue;
                        const double dx = hx(k) - hx(i), dy = hy(k) - hy(i), dz = hz(k) - hz(i);
                        const double ux = hvx(k) - hvx(i), uy = hvy(k) - hvy(i), uz = hvz(k) - hvz(i);
                        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                        if (r <= 0.0) continue;
                        const double en = 0.5 * (ux * ux + uy * uy + uz * uz) - G * (hm(i) + hm(k)) / r;
                        if (en < ebest) { ebest = en; best = k; }
                    }
                    if (best < 0) continue;
                    const auto key = std::make_pair(std::min(i, best), std::max(i, best));
                    if (!seen.insert(key).second) continue;
                    const double mt = hm(i) + hm(best), a = -G * mt / (2.0 * ebest);
                    const double P = 2.0 * M_PI * std::sqrt(a * a * a / (G * mt));
                    if (!(P < dt_step)) continue;
                    const double q = hm(i) * hm(best) / mt * a * a;
                    fp.push_back({(hm(i) * hx(i) + hm(best) * hx(best)) / mt, (hm(i) * hy(i) + hm(best) * hy(best)) / mt,
                                  (hm(i) * hz(i) + hm(best) * hz(best)) / mt, q, a, (int)hpid(hm(i) >= hm(best) ? i : best)});
                    Q += q;
                }
                if (fp.empty()) continue;
                for (int j = 0; j < c0; j++) {
                    if (taken[j]) continue;
                    const double dgx = hx(j) - gx, dgy = hy(j) - gy, dgz = hz(j) - gz;
                    const double dg = std::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) - Rg;
                    if (dg > 0.0 && G * hm(j) * Q / (dg * dg * dg) <= tol) continue;   // bound over all fast pairs
                    double est = 0.0, dmin = 1e300;
                    int near = -1;
                    for (const auto& f : fp) {
                        const double dx = hx(j) - f.cx, dy = hy(j) - f.cy, dz = hz(j) - f.cz;
                        const double d = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), f.a);
                        est += G * hm(j) * f.q / (d * d * d);
                        if (d < dmin) { dmin = d; near = f.pid; }
                    }
                    if (est <= tol) continue;
                    taken[j] = 1;
                    PairInfo pr;
                    pr.pid_lo = std::min((int)hpid(j), near); pr.pid_hi = std::max((int)hpid(j), near);
                    pr.a = 0.0; pr.e = 0.0; pr.E_orb = 0.0; pr.bound = false;
                    add.push_back(pr);
                    join_slots.push_back(s0 + j);
                    last_level_mstar_joined++;
                }
            }
            if (!add.empty()) {
                // the joined bodies' rows (the columns of md keep pointing at its members: rebuilt in place)
                std::vector<int> slots = pair_slots;
                slots.insert(slots.end(), join_slots.begin(), join_slots.end());
                md = MemberData(slots, p);
                pairs.insert(pairs.end(), add.begin(), add.end());
                std::sort(pairs.begin(), pairs.end(), [](const PairInfo& a, const PairInfo& b) {
                    return a.pid_lo != b.pid_lo ? a.pid_lo < b.pid_lo : a.pid_hi < b.pid_hi;
                });
                pairs.erase(std::unique(pairs.begin(), pairs.end(), [](const PairInfo& a, const PairInfo& b) {
                    return a.pid_lo == b.pid_lo && a.pid_hi == b.pid_hi; }), pairs.end());
            }
        }
    }

    // Union-find to identify connected components
    // Merge ALL pairs (bound and unbound fly-bys both form subsystems)
    // Union-find on compact ids (O(pairs), not sized by the largest particle id)
    (void)max_pid;
    assign_lids();   // compact ids in first-appearance order over the pairs
    const int n_lid = (int)lpids.size();
    UnionFind uf(n_lid);
    for (auto& pr : pairs) {
        uf.unite(lid[pr.pid_lo], lid[pr.pid_hi]);
    }

    // Components: (root, pid) sorted and unique (members ascending, as before); each component's pairs in their
    // sorted order (CSR over the roots), for the triple search below
    std::vector<std::pair<int, int>> root_pid;
    root_pid.reserve(2 * pairs.size());
    std::vector<int> por_off(n_lid + 1, 0), por;   // pairs of each root
    std::vector<int> pair_root(pairs.size());
    for (int k = 0; k < (int)pairs.size(); k++) {
        const auto& pr = pairs[k];
        int root = uf.find(lid[pr.pid_lo]);
        root_pid.push_back({root, pr.pid_lo});
        root_pid.push_back({root, pr.pid_hi});
        pair_root[k] = root;
        por_off[root + 1]++;
    }
    clear_lids();
    for (int q = 1; q <= n_lid; q++) por_off[q] += por_off[q - 1];
    por.resize(pairs.size());
    {
        std::vector<int> fill(por_off.begin(), por_off.end() - 1);
        for (int k = 0; k < (int)pairs.size(); k++) por[fill[pair_root[k]]++] = k;
    }
    std::sort(root_pid.begin(), root_pid.end());
    root_pid.erase(std::unique(root_pid.begin(), root_pid.end()), root_pid.end());
    // Components in ascending key: roots >= 0; the parts of split oversize groups get keys -1, -2, ... (they come
    // first, the last made first, as in the ordered map this replaces)
    struct Component { int key; std::vector<int> members; };
    std::vector<Component> components;
    for (size_t k = 0; k < root_pid.size();) {
        size_t e = k;
        std::vector<int> members;
        while (e < root_pid.size() && root_pid[e].first == root_pid[k].first) members.push_back(root_pid[e++].second);
        components.push_back({root_pid[k].first, std::move(members)});
        k = e;
    }
    // Pair of two particle ids in the sorted, unique pair list (binary search), or null
    auto find_pair = [&](int a, int b) -> const PairInfo* {
        int lo = std::min(a, b), hi = std::max(a, b);
        auto it = std::lower_bound(pairs.begin(), pairs.end(), std::make_pair(lo, hi),
                                   [](const PairInfo& p, const std::pair<int, int>& k) {
                                       return p.pid_lo != k.first ? p.pid_lo < k.first : p.pid_hi < k.second;
                                   });
        return (it != pairs.end() && it->pid_lo == lo && it->pid_hi == hi) ? &*it : nullptr;
    };

    // A group larger than LogH's storage is usually a chain linked partly by unbound fly-bys (dense
    // cores). Split it along its bound pairs only: its binaries and triples still become subsystems
    // instead of the whole group being integrated orbit by orbit by the FSI.
    // With MSTAR (NBODY_MSTAR=1) groups up to NBODY_MSTAR_MAX bodies stay whole (one MSTAR subsystem).
    const int max_group = g_collisional.subsys_max_bodies(LOGH_MAX_BODIES);
    {
        std::vector<Component> split;   // creation order
        std::vector<Component> kept_c;
        int next_key = -1;
        bool any_oversize = false;
        for (const auto& comp : components) any_oversize |= (int)comp.members.size() > max_group;
        for (auto& comp : components) {
            if (!any_oversize) break;
            if ((int)comp.members.size() <= max_group) { kept_c.push_back(std::move(comp)); continue; }
            std::unordered_map<int, int> in_group;
            for (int pid : comp.members) in_group.emplace(pid, (int)in_group.size());
            UnionFind bound_uf((int)in_group.size());
            for (const auto& pr : pairs) {
                if (!pr.bound) continue;
                auto a = in_group.find(pr.pid_lo), b = in_group.find(pr.pid_hi);
                if (a != in_group.end() && b != in_group.end()) bound_uf.unite(a->second, b->second);
            }
            std::map<int, std::vector<int>> parts;
            for (const auto& [pid, k] : in_group) parts[bound_uf.find(k)].push_back(pid);
            for (auto& [r, part] : parts) {
                if (part.size() < 2) continue;   // a single star: field particle
                if (g_collisional.mstar && (int)part.size() > max_group) {
                    // MSTAR core (NBODY_MSTAR_MAX): the max_group members nearest to the most massive one (an IMBH and
                    // the inner cusp) stay one subsystem, the others are field particles. A whole 0.01 pc cusp (238 of
                    // 300 stars around a 1000 Msun binary) as one group put its members at HHS level 13-29 through the
                    // tidal-sampling step of its outer members (200k IMBH A/B, CASES.md C30)
                    auto px = md.col(MemberData::X), py = md.col(MemberData::Y), pz = md.col(MemberData::Z);
                    auto pm = md.col(MemberData::M);
                    int c0 = part[0];
                    for (int pid : part) if (pm(pid_to_idx[pid]) > pm(pid_to_idx[c0])) c0 = pid;
                    const int i0 = pid_to_idx[c0];
                    std::vector<std::pair<double, int>> dist;
                    dist.reserve(part.size());
                    for (int pid : part) {
                        const int i = pid_to_idx[pid];
                        const double dx = px(i) - px(i0), dy = py(i) - py(i0), dz = pz(i) - pz(i0);
                        dist.push_back({dx * dx + dy * dy + dz * dz, pid});
                    }
                    std::sort(dist.begin(), dist.end());
                    part.clear();
                    for (int q = 0; q < max_group; q++) part.push_back(dist[q].second);
                }
                std::sort(part.begin(), part.end());
                split.push_back({next_key--, part});   // still > max_group: left to the FSI below
            }
        }
        if (any_oversize) {
            components.clear();
            for (auto it = split.rbegin(); it != split.rend(); ++it) components.push_back(std::move(*it));
            for (auto& c : kept_c) components.push_back(std::move(c));
        }
    }

    // Build lookup from sorted pid set → old subsystem for persistent state transfer
    // (aux_vel, normalization scales carried over for identical member sets)
    // (members are ascending; the old subsystem with the same member set, the last one if several)
    std::vector<int> old_next(old_active.size(), -1);   // candidates by smallest member, chained through lid
    for (int q = 0; q < (int)old_active.size(); q++) {
        const auto& ids = old_active[q].particle_ids;
        if (ids.empty()) continue;
        const int m0 = *std::min_element(ids.begin(), ids.end());
        if (m0 < 0 || m0 >= (int)lid.size()) continue;
        if (lid[m0] < 0) lpids.push_back(m0);
        old_next[q] = lid[m0];
        lid[m0] = q;
    }
    auto find_old = [&](const std::vector<int>& members) -> Subsystem* {
        if (members.empty() || members[0] < 0 || members[0] >= (int)lid.size()) return nullptr;
        Subsystem* best = nullptr;
        int best_q = -1;
        for (int q = lid[members[0]]; q >= 0; q = old_next[q]) {
            const auto& ids = old_active[q].particle_ids;
            if (ids.size() != members.size()) continue;
            bool same;
            if (std::is_sorted(ids.begin(), ids.end())) same = std::equal(ids.begin(), ids.end(), members.begin());
            else { std::vector<int> k = ids; std::sort(k.begin(), k.end()); same = (k == members); }
            if (same && q > best_q) { best_q = q; best = &old_active[q]; }
        }
        return best;
    };

    auto h_mass = md.col(MemberData::M);
    auto h_x  = md.col(MemberData::X);
    auto h_y  = md.col(MemberData::Y);
    auto h_z  = md.col(MemberData::Z);
    auto h_vx = md.col(MemberData::VX);
    auto h_vy = md.col(MemberData::VY);
    auto h_vz = md.col(MemberData::VZ);

    // Helper: min dt_adapt over subsystem members (used for binary, triple, multiplet)
    auto min_dt_members = [&](const Subsystem& s) {
        double dt_min = 1e30;
        for (int pid : s.particle_ids) {
            int idx = pid_to_idx[pid];
            if (idx >= 0) dt_min = std::min(dt_min, h_dt(idx));
        }
        return dt_min;
    };

    active.reserve(components.size());
    for (auto& comp : components) {
        const int root = comp.key;
        const auto& members = comp.members;
        // LogH has fixed storage for LOGH_MAX_BODIES; larger groups are MSTAR subsystems when MSTAR is on
        // (NBODY_MSTAR=1, up to NBODY_MSTAR_MAX), else they stay field particles, integrated by the FSI directly.
        if ((int)members.size() > max_group) {
            static bool warned = false;
            if (!warned) {
                std::printf("WARNING: %d-body group exceeds LOGH_MAX_BODIES=%d (subsystem limit %d; NBODY_MSTAR=1 "
                            "raises it), left to the FSI (reported once)\n", (int)members.size(), LOGH_MAX_BODIES,
                            max_group);
                warned = true;
            }
            continue;
        }

        // Check if this component exactly matches an existing subsystem
        Subsystem* old = find_old(members);

        Subsystem sub{};
        if (old) {
            // Same members — carry over persistent LogH state
            sub.id = old->id;
            sub.has_aux_vel = old->has_aux_vel;
            std::memcpy(sub.aux_vel_phys, old->aux_vel_phys, sizeof(sub.aux_vel_phys));
            // Carry over fixed normalization scales
            sub.V_scale = old->V_scale;
            sub.R_scale = old->R_scale;
            sub.T_scale = old->T_scale;
            sub.E_scale = old->E_scale;
            sub.scales_set = old->scales_set;
            sub.ext_tidal = old->ext_tidal;
        } else {
            sub.id = next_id++;
        }
        sub.particle_ids = members;
        sub.n_bodies = (int)members.size();
        sub.is_secular = false;
        sub.inner_binary_id = -1;
        sub.outer_companion_pid = -1;

        if (sub.n_bodies == 2) {
            // Binary or fly-by
            int idx_i = pid_to_idx[members[0]];
            int idx_j = pid_to_idx[members[1]];

            // Find the pair info
            bool pair_bound = false;
            if (const PairInfo* pr = find_pair(members[0], members[1])) {
                sub.orb.a = pr->a;
                sub.orb.e = pr->e;
                sub.orb.E_orb = pr->E_orb;
                pair_bound = pr->bound;
            }

            // Compute period (only meaningful for bound orbits with a > 0)
            if (sub.orb.a > 0 && idx_i >= 0 && idx_j >= 0) {
                double mu = G * (h_mass(idx_i) + h_mass(idx_j));
                sub.orb.period = 2.0 * M_PI * std::sqrt(sub.orb.a * sub.orb.a * sub.orb.a / mu);
                sub.n_orb_per_dt = (int)(dt_step / sub.orb.period);
                sub.is_secular = (sub.n_orb_per_dt >= n_orb_secular);
            }
            // Without PN any isolated pair takes the Kepler drift (advance_subsystems_in_range
            // re-decides it from the current state every call)
            if (idx_i >= 0 && idx_j >= 0 &&
                g_collisional.kepler_2body_pair(h_mass(idx_i), StellarPropsCache::get().type_of(p, members[0]),
                                                h_mass(idx_j), StellarPropsCache::get().type_of(p, members[1])))
                sub.is_secular = true;

            sub.type = pair_bound ? SubsystemType::BINARY : SubsystemType::FLYBY;
            sub.dt_sub = min_dt_members(sub);
        } else if (sub.n_bodies == 3) {
            // Triple — check stability
            // Find the tightest pair (inner binary)
            double a_min = 1e30;
            int inner_i = -1, inner_j = -1;
            for (int q = root >= 0 ? por_off[root] : 0; q < (root >= 0 ? por_off[root + 1] : 0); q++) {
                const auto& pr = pairs[por[q]];   // this component's pairs, in the order of the full list
                if (pr.bound && pr.a > 0 && pr.a < a_min) {
                    a_min = pr.a;
                    inner_i = pr.pid_lo;
                    inner_j = pr.pid_hi;
                }
            }

            // Outer companion is the remaining member
            int outer_pid = -1;
            for (int pid : members) {
                if (pid != inner_i && pid != inner_j) {
                    outer_pid = pid;
                    break;
                }
            }

            if (inner_i >= 0 && inner_j >= 0 && outer_pid >= 0) {
                int idx_i = pid_to_idx[inner_i];
                int idx_j = pid_to_idx[inner_j];
                int idx_o = pid_to_idx[outer_pid];

                if (idx_i >= 0 && idx_j >= 0 && idx_o >= 0) {
                    double m1 = h_mass(idx_i), m2 = h_mass(idx_j), m3 = h_mass(idx_o);

                    // Find inner and outer orbital elements
                    double a_in = a_min, e_in = 0.0;
                    if (const PairInfo* pr = find_pair(inner_i, inner_j)) e_in = pr->e;

                    // Compute outer orbit relative to inner binary COM
                    // (pairwise elements use wrong mu and wrong relative vector)
                    double M_in = m1 + m2;
                    double mu_out = G * (M_in + m3);
                    double cx  = (m1*h_x(idx_i)  + m2*h_x(idx_j))  / M_in;
                    double cy  = (m1*h_y(idx_i)  + m2*h_y(idx_j))  / M_in;
                    double cz  = (m1*h_z(idx_i)  + m2*h_z(idx_j))  / M_in;
                    double cvx = (m1*h_vx(idx_i) + m2*h_vx(idx_j)) / M_in;
                    double cvy = (m1*h_vy(idx_i) + m2*h_vy(idx_j)) / M_in;
                    double cvz = (m1*h_vz(idx_i) + m2*h_vz(idx_j)) / M_in;
                    double r_out[3] = { h_x(idx_o)-cx,  h_y(idx_o)-cy,  h_z(idx_o)-cz };
                    double v_out[3] = { h_vx(idx_o)-cvx, h_vy(idx_o)-cvy, h_vz(idx_o)-cvz };
                    auto oe_out = cartesian_to_elements(r_out, v_out, mu_out);
                    double a_out = oe_out.a;
                    double e_out = oe_out.e;

                    // Always store inner binary elements for triples
                    // (needed for timestep clamping in enforce_shared_timestep)
                    if (a_in > 0) {
                        sub.orb.a = a_in;
                        sub.orb.e = e_in;
                    }

                    const double r_in[3] = {h_x(idx_j)-h_x(idx_i), h_y(idx_j)-h_y(idx_i), h_z(idx_j)-h_z(idx_i)};
                    const double v_in[3] = {h_vx(idx_j)-h_vx(idx_i), h_vy(idx_j)-h_vy(idx_i),
                                            h_vz(idx_j)-h_vz(idx_i)};
                    const bool stable_out = a_out > 0 && mardling_stability(a_in, a_out, e_out, m1, m2, m3,
                                                                          mutual_inclination(r_in, v_in, r_out, v_out));
                    // Weakly perturbed inner binary of a fly-by or unstable triple: tidal ratio of the third body
                    // at its closest approach in the current two-body orbit about the binary's c.o.m.,
                    // gamma = 2 m3 R_apo^3 / (M_in r_close^3) (Mikkola & Aarseth 1996; NBODY6 integrates a KS pair
                    // as unperturbed below gamma_min, Aarseth 2003 sec. 8). Below the threshold the binary is its
                    // own subsystem (Kepler / secular) and the third body a field particle, instead of LogH
                    // following every orbit of the binary for the whole fly-by (run 200k seed 3: 19.3 + 6.2 Msun BH
                    // binary, P = 1 h, with a 1.25 Msun star at 600 AU, gamma ~ 1e-15: 6.7M GBS steps, 200 s).
                    // WEAK_SPLIT_GAMMA, off by default: with 1e-6 that step takes 5.8 s, but its |dE/E| is 3.4e-11
                    // instead of 1.1e-12 (the field star's tide is sampled by the kicks); test weak_split_bh_binary
                    const double weak_gamma = g_collisional.weak_split_gamma;
                    if (weak_gamma > 0.0 && a_in > 0.0 && !stable_out) {
                        const double r_now = std::sqrt(r_out[0]*r_out[0] + r_out[1]*r_out[1] + r_out[2]*r_out[2]);
                        const double rv = r_out[0]*v_out[0] + r_out[1]*v_out[1] + r_out[2]*v_out[2];
                        double r_close = r_now;
                        if (a_out > 0.0) r_close = std::min(r_now, a_out * (1.0 - e_out));        // comes back
                        else if (rv < 0.0) r_close = std::min(r_now, -a_out * (e_out - 1.0));     // inbound
                        const double r_apo_in = a_in * (1.0 + e_in);
                        const double x = r_apo_in / std::max(r_close, 1e-300);
                        const double gamma = 2.0 * m3 / M_in * x * x * x;
                        const double P_in = 2.0 * M_PI * std::sqrt(a_in * a_in * a_in / (G * M_in));
                        const int n_orb = (int)std::min(dt_step / P_in, 2e9);
                        if (gamma < weak_gamma && n_orb >= n_orb_secular) {
                            std::vector<int> pair_ids = {std::min(inner_i, inner_j), std::max(inner_i, inner_j)};
                            Subsystem bin{};
                            if (Subsystem* op = find_old(pair_ids)) {
                                bin.id = op->id;
                                bin.has_aux_vel = op->has_aux_vel;
                                std::memcpy(bin.aux_vel_phys, op->aux_vel_phys, sizeof(bin.aux_vel_phys));
                                bin.V_scale = op->V_scale;
                                bin.R_scale = op->R_scale;
                                bin.T_scale = op->T_scale;
                                bin.E_scale = op->E_scale;
                                bin.scales_set = op->scales_set;
                            } else {
                                bin.id = (old && old->id == sub.id) ? next_id++ : sub.id;
                            }
                            bin.particle_ids = pair_ids;
                            bin.n_bodies = 2;
                            bin.inner_binary_id = -1;
                            bin.outer_companion_pid = -1;
                            bin.type = SubsystemType::BINARY;
                            bin.orb.a = a_in;
                            bin.orb.e = e_in;
                            if (const PairInfo* pr = find_pair(inner_i, inner_j)) bin.orb.E_orb = pr->E_orb;
                            bin.orb.period = P_in;
                            bin.n_orb_per_dt = n_orb;
                            bin.is_secular = true;
                            bin.dt_sub = min_dt_members(bin);
                            last_level_weak_split++;
                            active.push_back(std::move(bin));
                            continue;
                        }
                    }

                    if (a_out > 0) {
                        bool stable = stable_out;
                        sub.type = stable ? SubsystemType::TRIPLE_STABLE : SubsystemType::TRIPLE_UNSTABLE;
                        sub.inner_binary_id = inner_i;  // store inner binary info
                        sub.outer_companion_pid = outer_pid;

                        // Secular flag for stable triples: based on inner binary period
                        if (stable && a_in > 0 && g_collisional.secular_triples) {
                            double mu_in = G * (m1 + m2);
                            double P_in = 2.0 * M_PI * std::sqrt(a_in * a_in * a_in / mu_in);
                            sub.n_orb_per_dt = (int)(dt_step / P_in);
                            sub.is_secular = (sub.n_orb_per_dt >= n_orb_secular);
                        }
                    } else {
                        sub.type = SubsystemType::TRIPLE_UNSTABLE;
                    }
                }
            } else {
                sub.type = SubsystemType::TRIPLE_UNSTABLE;
            }
            sub.dt_sub = min_dt_members(sub);
        } else {
            sub.type = SubsystemType::MULTIPLET;
            sub.dt_sub = min_dt_members(sub);
        }

        active.push_back(std::move(sub));
    }
    clear_lids();
}

// ============================================================================
// Update subsystem_id in Particles
// ============================================================================

void SubsystemManager::restore_active(const std::vector<Subsystem>& saved) {
    active = saved;
    strip_removed();
}

void SubsystemManager::strip_removed() {
    if (removed_pids.empty()) return;
    for (auto& sub : active) {
        int k = 0;
        for (int b = 0; b < (int)sub.particle_ids.size(); b++)
            if (!removed_pids.count(sub.particle_ids[b])) sub.particle_ids[k++] = sub.particle_ids[b];
        if (k == (int)sub.particle_ids.size()) continue;
        // A member merged away (inside a subsystem integration, finalize_subsystem_collision): the remnant and
        // the other members stay one subsystem; per-body PN auxiliary velocities and the normalisation scales
        // (total mass) start afresh, the hierarchy is re-derived by the next detection
        sub.particle_ids.resize(k);
        sub.n_bodies = k;
        sub.has_aux_vel = false;
        sub.scales_set = false;
        sub.inner_binary_id = -1;
        sub.outer_companion_pid = -1;
        sub.is_secular = false;
        if (k == 2) sub.type = SubsystemType::BINARY;   // re-classified (BINARY / FLYBY) by the advance
        else if (k == 3) sub.type = SubsystemType::TRIPLE_UNSTABLE;
    }
    active.erase(std::remove_if(active.begin(), active.end(), [](const Subsystem& sub) { return sub.n_bodies < 2; }),
                 active.end());
}

void SubsystemManager::ghosts_compacted(Particles& p, size_t log_from) {
    for (size_t k = log_from; k < p.removed_pid_log.size(); k++) {
        const int pid = p.removed_pid_log[k];
        ghost_pids.erase(pid);
        removed_pids.insert(pid);
    }
    strip_removed();
    rebuild_pid_to_idx(p);
    update_particle_flags(p);
}

void SubsystemManager::update_particle_flags(Particles& p) {
    // subsystem_id exists only in collisional mode; the HHS recursion calls this unconditionally
    if (!p.collisional) return;
    // Reset all to -1 on the device, then scatter only the members (no O(N) host loop or upload)
    auto sid = raw(p.subsystem_id);
    int N = p.N;
    xfor("reset_sid", N, KOKKOS_LAMBDA(int i) { sid(i) = -1; });

    if (active.empty()) return;
    rebuild_pid_to_idx(p);   // incremental: partitions may have moved particles since the last build

    const auto& p2i = pid_to_idx_;
    std::vector<int> idx_sid;
    idx_sid.reserve(4 * active.size());
    for (const auto& sub : active) {
        for (int pid : sub.particle_ids) {
            int idx = (pid >= 0 && pid < (int)p2i.size()) ? p2i[pid] : -1;
            if (idx >= 0 && idx < N) { idx_sid.push_back(idx); idx_sid.push_back(sub.id); }
        }
    }
    const int n = (int)idx_sid.size() / 2;
    if (n == 0) return;
    if ((int)flag_buf_.extent(0) < 2 * n) flag_buf_ = alloc_buf<int>("sid_scatter", 4 * n);
    Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> h_buf(idx_sid.data(), idx_sid.size());
    dcopy(Kokkos::subview(flag_buf_, Kokkos::pair<int,int>(0, 2 * n)),
                      Kokkos::subview(h_buf, Kokkos::pair<int,int>(0, 2 * n)));
    auto buf = raw(flag_buf_);
    small_for("scatter_sid", n, KOKKOS_LAMBDA(int k) { sid(buf(2 * k)) = buf(2 * k + 1); });
}

double SubsystemManager::max_member_separation(Particles& p) {
    double loc_max2 = 0.0;
    if (p.collisional && !active.empty() && p.N > 1) {
        rebuild_pid_to_idx(p);
        const auto& p2i = pid_to_idx();
        const int N = p.N;
        std::vector<int>& h = cm_host_;
        const int base = (int)active.size() + 1;
        h.assign(base, 0);
        int n_sub = 0;
        for (const auto& sub : active) {
            const int n0 = (int)h.size();
            for (int pid : sub.particle_ids) {
                const int i = (pid >= 0 && pid < (int)p2i.size()) ? p2i[pid] : -1;
                if (i >= 0 && i < N) h.push_back(i);
            }
            if ((int)h.size() - n0 < 2) {
                h.resize(n0);
                continue;
            }
            n_sub++;
            h[n_sub] = (int)h.size() - base;
        }
        if (n_sub > 0) {
            const int n = (int)h.size();
            if ((int)cm_buf_.extent(0) < n) {
                cm_buf_ = alloc_buf<int>("cm_members", 2 * n);
                cm_buf_host_ = host_exec() ? decltype(cm_buf_host_)(cm_buf_.data(), 2 * n)
                                           : Kokkos::create_mirror_view(cm_buf_);
            }
            std::copy(h.begin(), h.end(), cm_buf_host_.data());
            dcopy(Kokkos::subview(cm_buf_, Kokkos::pair<int, int>(0, n)),
                  Kokkos::subview(cm_buf_host_, Kokkos::pair<int, int>(0, n)));
            auto buf = raw(cm_buf_);
            auto px_ = raw(p.x), py_ = raw(p.y), pz_ = raw(p.z);
            if (host_exec()) {
                for (int k = 0; k < n_sub; k++) {
                    const int a = base + buf(k), e = base + buf(k + 1);
                    for (int q = a; q < e; q++) {
                        const int i = buf(q);
                        for (int s = q + 1; s < e; s++) {
                            const int j = buf(s);
                            const double dx = px_(j) - px_(i), dy = py_(j) - py_(i), dz = pz_(j) - pz_(i);
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 > loc_max2) loc_max2 = d2;
                        }
                    }
                }
            } else {
                Kokkos::parallel_reduce("sub_max_sep", n_sub, KOKKOS_LAMBDA(int k, double& mx) {
                    const int a = base + buf(k), e = base + buf(k + 1);
                    for (int q = a; q < e; q++) {
                        const int i = buf(q);
                        for (int s = q + 1; s < e; s++) {
                            const int j = buf(s);
                            const double dx = px_(j) - px_(i), dy = py_(j) - py_(i), dz = pz_(j) - pz_(i);
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 > mx) mx = d2;
                        }
                    }
                }, Kokkos::Max<double>(loc_max2));
            }
        }
    }
    return loc_max2 > 0.0 ? std::sqrt(loc_max2) : 0.0;
}

// ============================================================================
// Remap indices after partition
// ============================================================================

void SubsystemManager::remap_indices(const Particles& p) {
    (void)p;
    // Subsystem tracks permanent particle_ids, not array indices.
    // No remapping needed — we always look up by particle_id.
}

// ============================================================================
// Enforce shared timestep for subsystem members (Rantala et al. 2023, Section 3.4.2)
// ============================================================================


// Pericentre passage time 2 pi r_p / v_p = 2 pi r_p^2 / L of a two-body orbit (bound or not) with relative position r,
// velocity u and mu = G (m1 + m2); 0 for a radial orbit
KOKKOS_INLINE_FUNCTION double pericentre_passage_time(double rx, double ry, double rz, double ux, double uy, double uz,
                                                      double mu) {
    const double r = Kokkos::sqrt(rx * rx + ry * ry + rz * rz), u2 = ux * ux + uy * uy + uz * uz;
    const double lx = ry * uz - rz * uy, ly = rz * ux - rx * uz, lz = rx * uy - ry * ux;
    const double l2 = lx * lx + ly * ly + lz * lz;
    if (!(r > 0.0) || !(l2 > 0.0) || !(mu > 0.0)) return 0.0;
    const double en = 0.5 * u2 - mu / r;
    const double ecc = Kokkos::sqrt(Kokkos::fmax(0.0, 1.0 + 2.0 * en * l2 / (mu * mu)));
    const double rp = l2 / (mu * (1.0 + ecc));
    return 2.0 * M_PI * rp * rp / Kokkos::sqrt(l2);
}

// FROST-CLUSTERS II (Rantala et al. 2025, arXiv:2506.04330) sec. 2.1: "for the fly-by time-steps of binary stars
// in subsystems, we now use binary centre-of-mass velocities in the BIFROST fly-by time-step criteria instead of
// the velocities of the binary components". Non-members keep their velocity; members of one subsystem do not pair
// in the FSI at all. Only [lo, hi) is copied (the kernels' sinks and sources); the member slots are listed on the
// host (one upload into a persistent buffer) and each subsystem sums its members in particle_ids order on the
// device, so neither the member state nor an O(N) array crosses to the host.
void SubsystemManager::fill_cm_velocity(const Particles& p, int lo, int hi, Kokkos::View<double*> cvx_,
                                         Kokkos::View<double*> cvy_, Kokkos::View<double*> cvz_,
                                         Kokkos::View<double*> ck_, Kokkos::View<double*> cf_, double tol,
                                         double res, bool cm) {
    auto vx = raw(p.vx), vy = raw(p.vy), vz = raw(p.vz);
    auto cvx = raw(cvx_), cvy = raw(cvy_), cvz = raw(cvz_), ck = raw(ck_), cf = raw(cf_);
    if (!cm && tol <= 0.0) return;
    if (hi > lo)
        xfor("cm_vel_copy", lo, hi, KOKKOS_LAMBDA(int i) {
            if (cm) { cvx(i) = vx(i); cvy(i) = vy(i); cvz(i) = vz(i); }
            if (tol > 0.0) { ck(i) = 1e30; cf(i) = 0.0; }
        });
    if (active.empty()) return;
    rebuild_pid_to_idx(p);   // incremental: partitions since the last build moved slots
    const auto& p2i = pid_to_idx();
    const int N = p.N;
    // cm_host_: [n_sub + 1 offsets into the slot list][member slots]
    std::vector<int>& h = cm_host_;
    const int base = (int)active.size() + 1;   // slot list start
    h.assign(base, 0);
    int n_sub = 0;
    for (const auto& sub : active) {
        const int n0 = (int)h.size();
        for (int pid : sub.particle_ids) {
            int i = (pid >= 0 && pid < (int)p2i.size()) ? p2i[pid] : -1;
            if (i >= 0 && i < N) h.push_back(i);
        }
        if ((int)h.size() == n0) continue;
        n_sub++;
        h[n_sub] = (int)h.size() - base;
    }
    if (n_sub == 0) return;
    const int n = (int)h.size();
    if ((int)cm_buf_.extent(0) < n) {
        cm_buf_ = alloc_buf<int>("cm_members", 2 * n);
        cm_buf_host_ = host_exec() ? decltype(cm_buf_host_)(cm_buf_.data(), 2 * n) : Kokkos::create_mirror_view(cm_buf_);
    }
    std::copy(h.begin(), h.end(), cm_buf_host_.data());
    dcopy(Kokkos::subview(cm_buf_, Kokkos::pair<int,int>(0, n)),
                      Kokkos::subview(cm_buf_host_, Kokkos::pair<int,int>(0, n)));
    auto buf = raw(cm_buf_);
    auto pm = raw(p.mass);
    auto px_ = raw(p.x), py_ = raw(p.y), pz_ = raw(p.z);
    const double G = g_collisional.G;
    // TIDAL_FLOOR_ADAPT: per subsystem the factor on the floor (1 unless subsystem_timesteps found the binary's local
    // tidal estimate above its share)
    const bool adapt = g_collisional.tidal_floor_adapt && tol > 0.0;
    static DualBuf<double> scale_buf("tidal_floor_scale");
    static bool scale_hook = (Kokkos::push_finalize_hook([] { scale_buf.release(); }), true);
    (void)scale_hook;
    Kokkos::View<double*> scale_v;
    if (adapt) {
        std::vector<double> sc(n_sub, 1.0);
        int q = 0;
        for (const auto& sub : active) {
            bool has = false;
            for (int pid : sub.particle_ids) {
                const int i = (pid >= 0 && pid < (int)p2i.size()) ? p2i[pid] : -1;
                if (i >= 0 && i < N) { has = true; break; }
            }
            if (!has) continue;   // skipped above as well
            if (sub.n_bodies == 2 && sub.particle_ids.size() == 2) {
                auto it = tidal_floor_scale_.find(pair_key(sub.particle_ids[0], sub.particle_ids[1]));
                if (it != tidal_floor_scale_.end()) sc[q] = it->second;
            }
            q++;
        }
        scale_v = scale_buf.get(n_sub);
        if (host_exec()) std::copy(sc.begin(), sc.end(), scale_v.data());
        else Kokkos::deep_copy(Kokkos::subview(scale_v, Kokkos::pair<int, int>(0, n_sub)),
                               Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                                   sc.data(), n_sub));
    }
    auto fscale = raw(scale_v);
    auto pax = raw(p.ax), pay = raw(p.ay), paz = raw(p.az);   // external only (the force kernel skips member pairs)
    const double tpert = g_collisional.tidal_step_pert;
    // NBODY_MSTAR_TIDE: MSTAR groups get c.o.m. kicks and their tide inside MSTAR, so the tidal-sampling cap does not
    // apply to them (it would put a 300-body IMBH cusp at HHS level 13-29: 200k IMBH A/B, CASES.md C30)
    // NBODY_MSTAR_NO_TIDCAP=1 (experiment): no tidal-sampling cap for MSTAR groups (BIFROST: the eta_pert step alone)
    static const bool mstar_no_tidcap = std::getenv("NBODY_MSTAR_NO_TIDCAP") && std::atoi(std::getenv("NBODY_MSTAR_NO_TIDCAP")) != 0;
    // MSTAR_TIDAL_JOIN (C31, default): the bodies above the budget are members (detect_from_pairs), so no cap either
    const bool mstar_tide_groups = g_collisional.mstar && (g_collisional.mstar_tide || mstar_no_tidcap ||
                                                           g_collisional.mstar_tidal_join);
    small_for("cm_vel_members", n_sub, KOKKOS_LAMBDA(int k) {
        const int a = base + buf(k), e = base + buf(k + 1);
        double M = 0, px = 0, py = 0, pz = 0, cx = 0, cy = 0, cz = 0;
        for (int q = a; q < e; q++) {
            const int i = buf(q);
            M += pm(i); px += pm(i) * vx(i); py += pm(i) * vy(i); pz += pm(i) * vz(i);
            cx += pm(i) * px_(i); cy += pm(i) * py_(i); cz += pm(i) * pz_(i);
        }
        if (M <= 0) return;
        double kt = 1e30, kfl = 0.0;
        if (tol > 0.0) {
            double ext = 0.0, muv = 0.0;
            if (e - a > LOGH_MAX_BODIES) {
                // MSTAR group (more members than the tree arrays below hold): the energy a tide T puts in per unit
                // time, sum_i m_i (v_i - V) . T (r_i - R), is at most |T| sum_i m_i |r_i - R| |v_i - V| (each member
                // about the c.o.m.); the former bound max_i 2 |dr_i| sum_i m_i |dv_i| took the extent from the
                // outermost member and the speed from the tight BH binary (200k + IMBH cusp, 238-body group: HHS
                // steps down to 1e-12 Myr). Fastest pair time scale as below
                const double ccx = cx / M, ccy = cy / M, ccz = cz / M;
                const double vcx = px / M, vcy = py / M, vcz = pz / M;
                double smrv = 0.0, tmin = 1e300;
                for (int q = a; q < e; q++) {
                    const int i = buf(q);
                    const double dx = px_(i) - ccx, dy = py_(i) - ccy, dz = pz_(i) - ccz;
                    const double ux = vx(i) - vcx, uy = vy(i) - vcy, uz = vz(i) - vcz;
                    smrv += pm(i) * Kokkos::sqrt(dx * dx + dy * dy + dz * dz) * Kokkos::sqrt(ux * ux + uy * uy + uz * uz);
                    for (int s2 = q + 1; s2 < e; s2++) {
                        const int j = buf(s2);
                        tmin = Kokkos::fmin(tmin, pericentre_passage_time(px_(j) - px_(i), py_(j) - py_(i),
                                                                          pz_(j) - pz_(i), vx(j) - vx(i),
                                                                          vy(j) - vy(i), vz(j) - vz(i),
                                                                          G * (pm(i) + pm(j))));
                    }
                }
                ext = 1.0;
                muv = mstar_tide_groups ? 0.0 : smrv;
                kfl = tmin < 1e300 ? res * tmin : 0.0;
            } else if (e - a == 2) {
                const int i = buf(a), j = buf(a + 1);
                const double rx = px_(j) - px_(i), ry = py_(j) - py_(i), rz = pz_(j) - pz_(i);
                const double ux = vx(j) - vx(i), uy = vy(j) - vy(i), uz = vz(j) - vz(i);
                const double r = Kokkos::sqrt(rx * rx + ry * ry + rz * rz), mu = G * M;
                const double u2 = ux * ux + uy * uy + uz * uz, en = 0.5 * u2 - mu / r;
                ext = r; muv = pm(i) * pm(j) / M * Kokkos::sqrt(u2);
                if (en < 0.0) {
                    const double sa = -mu / (2.0 * en);
                    const double lx = ry * uz - rz * uy, ly = rz * ux - rx * uz, lz = rx * uy - ry * ux;
                    const double e2 = 1.0 - (lx * lx + ly * ly + lz * lz) / (mu * sa);
                    const double ecc = Kokkos::fmin(Kokkos::sqrt(e2 > 0.0 ? e2 : 0.0), 1.0 - 1e-12);
                    ext = sa * (1.0 + ecc);
                    // resolve the pericentre passage: P (1 - e)^(3/2) = 2 pi (r_p^3 / mu)^(1/2)
                    const double rp = sa * (1.0 - ecc);
                    kfl = res * 2.0 * M_PI * Kokkos::sqrt(rp * rp * rp / mu);
                    if (adapt) kfl *= fscale(k);   // C5: below 1 where the binary's tidal estimate exceeds its share
                    if (tpert > 0.0) {   // TIDAL_STEP_PERT: the external tide's time, not the pericentre passage
                        const double fx = pax(j) - pax(i), fy = pay(j) - pay(i), fz = paz(j) - paz(i);
                        const double fm = Kokkos::sqrt(fx * fx + fy * fy + fz * fz);
                        if (fm > 0.0) kfl = Kokkos::fmax(kfl, tpert * Kokkos::sqrt(r / fm));
                    }
                    muv = pm(i) * pm(j) / M * Kokkos::sqrt(mu * (1.0 + ecc) / (sa * (1.0 - ecc)));
                } else {
                    kfl = res * pericentre_passage_time(rx, ry, rz, ux, uy, uz, mu);
                }
            } else {
                // The energy the tide T of a slow particle puts into the subsystem per unit time is
                // sum_i m_i dv_i . T dr_i (relative to the c.o.m.), which in the coordinates of a binary tree
                // (Jacobi: merge two bodies into their c.o.m., repeat) is exactly sum_nodes mu_n u_n . T r_n. So the
                // bound is sum_nodes mu_n r_n u_n, with r_apo v_p for bound nodes as in the two-body branch. The
                // tree merges the closest pair first. The bound max_i 2 |dr_i| sum_i m_i |dv_i| used before took the
                // extent from a distant member and the speed from a tight pair (137 + 135 Msun binary, e = 0.93,
                // a = 9.5 AU, with a 0.85 Msun member at 1400 AU in run B: 19x the tree bound, nearby stars at L18)
                // Run B, 4 steps, 3 seeds: 778-1222 -> 88-109 s, |dE/E| 1.9e-9 -> 7.9e-10, 1.9e-10 -> 1.7e-10, 2.84e-10
                // -> 2.83e-10; 200k, 10 % binaries, 61 steps, 5 seeds: |dE/E| better on 4, equal on 1 (9.0e-12 vs
                // 9.2e-12); |dP|, |dL/L| unchanged (1e-14 km/s, <= 4e-12)
                double bm[LOGH_MAX_BODIES], bs[LOGH_MAX_BODIES][6];
                int nb = 0;
                for (int q = a; q < e && nb < LOGH_MAX_BODIES; q++, nb++) {   // subsystems have <= LOGH_MAX_BODIES
                    const int i = buf(q);
                    bm[nb] = pm(i);
                    bs[nb][0] = px_(i); bs[nb][1] = py_(i); bs[nb][2] = pz_(i);
                    bs[nb][3] = vx(i); bs[nb][4] = vy(i); bs[nb][5] = vz(i);
                }
                ext = 1.0;
                while (nb > 1) {
                    int qa = 0, qb = 1;
                    double best = 1e300;
                    for (int q = 0; q < nb; q++)
                        for (int s = q + 1; s < nb; s++) {
                            const double dx = bs[s][0] - bs[q][0], dy = bs[s][1] - bs[q][1], dz = bs[s][2] - bs[q][2];
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best) { best = d2; qa = q; qb = s; }
                        }
                    const double ma = bm[qa], mb = bm[qb], mt = ma + mb, mu = G * mt;
                    const double rx = bs[qb][0] - bs[qa][0], ry = bs[qb][1] - bs[qa][1], rz = bs[qb][2] - bs[qa][2];
                    const double ux = bs[qb][3] - bs[qa][3], uy = bs[qb][4] - bs[qa][4], uz = bs[qb][5] - bs[qa][5];
                    const double r = Kokkos::sqrt(rx * rx + ry * ry + rz * rz), u2 = ux * ux + uy * uy + uz * uz;
                    const double en = 0.5 * u2 - mu / r;
                    double rv = r * Kokkos::sqrt(u2);
                    if (en < 0.0 && r > 0.0) {
                        const double sa = -mu / (2.0 * en);
                        const double lx = ry * uz - rz * uy, ly = rz * ux - rx * uz, lz = rx * uy - ry * ux;
                        const double e2 = 1.0 - (lx * lx + ly * ly + lz * lz) / (mu * sa);
                        const double ecc = Kokkos::fmin(Kokkos::sqrt(e2 > 0.0 ? e2 : 0.0), 1.0 - 1e-12);
                        rv = sa * (1.0 + ecc) * Kokkos::sqrt(mu * (1.0 + ecc) / (sa * (1.0 - ecc)));
                    }
                    muv += ma * mb / mt * rv;
                    for (int c = 0; c < 6; c++) bs[qa][c] = (ma * bs[qa][c] + mb * bs[qb][c]) / mt;
                    bm[qa] = mt;
                    for (int c = 0; c < 6; c++) bs[qb][c] = bs[nb - 1][c];
                    bm[qb] = bm[nb - 1];
                    nb--;
                }
                // the fastest internal time scale: the shortest pericentre passage of any member pair
                double tmin = 1e300;
                for (int q = a; q < e; q++)
                    for (int s = q + 1; s < e; s++) {
                        const int i = buf(q), j = buf(s);
                        tmin = Kokkos::fmin(tmin, pericentre_passage_time(px_(j) - px_(i), py_(j) - py_(i),
                                                                          pz_(j) - pz_(i), vx(j) - vx(i),
                                                                          vy(j) - vy(i), vz(j) - vz(i),
                                                                          G * (pm(i) + pm(j))));
                    }
                kfl = tmin < 1e300 ? res * tmin : 0.0;
            }
            if (ext > 0.0 && muv > 0.0) kt = tol / (2.0 * G * ext * muv);
        }
        for (int q = a; q < e; q++) {
            const int i = buf(q);
            if (cm) { cvx(i) = px / M; cvy(i) = py / M; cvz(i) = pz / M; }
            if (tol > 0.0) { ck(i) = kt; cf(i) = kfl; }
        }
    });
}

// Shared time step of each subsystem on gathered member data (min over its members)
static void shared_timestep_md(const std::vector<Subsystem>& active, const std::vector<int>& pid_to_idx, MemberData& md) {
    auto h_dt = md.col(MemberData::DT);
    for (const auto& sub : active) {
        double dt_min = 1e30;
        for (int pid : sub.particle_ids) {
            int idx = pid_to_idx[pid];
            if (idx >= 0) dt_min = std::min(dt_min, h_dt(idx));
        }
        for (int pid : sub.particle_ids) {
            int idx = pid_to_idx[pid];
            if (idx >= 0) h_dt(idx) = dt_min;
        }
    }
}

void SubsystemManager::enforce_shared_timestep(Particles& p) const {
    if (active.empty()) return;
    MemberData md(active, pid_to_idx_, p);
    shared_timestep_md(active, pid_to_idx_, md);
    md.scatter_dt(p);
}

// ============================================================================
// Perturbation timestep for subsystems (Rantala et al. 2023, Section 3.4.3, Eq. 30)
//
// 2-body: Gauss planetary equations for da/dt, de/dt from tidal perturbation
//   ε_pert = η_pert * min{ |a/ȧ|, |1/ė| }
// N>2 body: total energy and angular momentum rates
//   ε_pert = η_pert * min{ |E/Ė|, |L/L̇| }
// ============================================================================

// Perturbation time step (Rantala et al. 2023, Eq. 30) on gathered member data; returns whether any member was clamped
static bool perturbation_timestep_md(const std::vector<Subsystem>& active, const std::vector<int>& pid_to_idx,
                                     MemberData& md, double G, double eta_pert, const Particles* p_dbg,
                                     std::unordered_map<long long, double>* floor_scale) {
    auto h_x  = md.col(MemberData::X);
    auto h_y  = md.col(MemberData::Y);
    auto h_z  = md.col(MemberData::Z);
    auto h_vx = md.col(MemberData::VX);
    auto h_vy = md.col(MemberData::VY);
    auto h_vz = md.col(MemberData::VZ);
    auto h_ax = md.col(MemberData::AX);
    auto h_ay = md.col(MemberData::AY);
    auto h_az = md.col(MemberData::AZ);
    auto h_m  = md.col(MemberData::M);
    auto h_dt = md.col(MemberData::DT);

    bool modified = false;

    for (const auto& sub : active) {
        double dt_pert = 1e30;

        if (sub.n_bodies == 2) {
            // --- 2-body: Gauss equations for ȧ, ė from tidal perturbation ---
            int idx_i = pid_to_idx[sub.particle_ids[0]];
            int idx_j = pid_to_idx[sub.particle_ids[1]];
            if (idx_i < 0 || idx_j < 0) continue;

            // Relative position
            double rx = h_x(idx_j) - h_x(idx_i);
            double ry = h_y(idx_j) - h_y(idx_i);
            double rz = h_z(idx_j) - h_z(idx_i);
            double r2 = rx*rx + ry*ry + rz*rz;
            double r_mag = std::sqrt(r2);
            if (r_mag < 1e-30) continue;
            double r_inv = 1.0 / r_mag;

            // Relative velocity
            double dvx = h_vx(idx_j) - h_vx(idx_i);
            double dvy = h_vy(idx_j) - h_vy(idx_i);
            double dvz = h_vz(idx_j) - h_vz(idx_i);
            double v2 = dvx*dvx + dvy*dvy + dvz*dvz;

            double mu = G * (h_m(idx_i) + h_m(idx_j));

            // Tidal perturbation = differential external acceleration
            // (force kernel excludes internal subsystem pairs, so ax/ay/az are external only)
            double fx = h_ax(idx_j) - h_ax(idx_i);
            double fy = h_ay(idx_j) - h_ay(idx_i);
            double fz = h_az(idx_j) - h_az(idx_i);
            double f_mag = std::sqrt(fx*fx + fy*fy + fz*fz);
            if (f_mag < 1e-30) continue;

            // Orbital elements from current state
            double E_orb = 0.5 * v2 - mu * r_inv;
            double a = -mu / (2.0 * E_orb);  // negative for unbound (hyperbolic)

            // Element rates, vector forms for any orbit (pert_rates.h). The anomaly form (e = sqrt(1 - p/a), cos nu
            // from e) lost e to cancellation: edot 190% off at e = 1e-8
            const double r3[3] = {rx, ry, rz}, v3[3] = {dvx, dvy, dvz}, f3[3] = {fx, fy, fz};
            const PertRates2<double> pr = pert_rates_2body(r3, v3, f3, mu);
            const double Edot = pr.Edot, adot = pr.adot, e = pr.e, edot = pr.edot, gn = pr.gn;
            const double Lx = ry * dvz - rz * dvy, Ly = rz * dvx - rx * dvz, Lz = rx * dvy - ry * dvx;
            const double p_param = (Lx * Lx + Ly * Ly + Lz * Lz) / mu;  // semi-latus rectum (debug print)

            // dt_pert = η * min{ |a/ȧ|, |1/ė| }
            double dt_a = std::fabs(adot) > 1e-30 ? std::fabs(a / adot) : 1e30;
            double dt_e = std::fabs(edot) > 1e-30 ? 1.0 / std::fabs(edot) : 1e30;
            if (E_orb >= 0.0) {
                // Unbound (fly-by) pair: |E / Edot| and the relative change of the eccentricity vector (a unit
                // change of e means nothing at e >> 1). Seed 42, step 64: e = 346, 1 / |edot| gave 5.7e-11 Myr
                dt_a = std::fabs(Edot) > 1e-30 ? std::fabs(E_orb / Edot) : 1e30;
                dt_e = gn > 1e-30 ? e / gn : 1e30;
            }
            dt_pert = std::min(dt_a, dt_e) * eta_pert;
            // TIDAL_FLOOR_ADAPT (C5, perturbed binaries sampled by the field kicks): the binary's local estimate of
            // the energy one kick interval at its TIDAL_STEP_RES floor f = res P (1 - e)^(3/2) puts in, mu |T| v_p f
            // (T the tidal acceleration of all perturbers now, as in the STALL lines), against its share of the step
            // budget, FLYBY_CM_EPS x |E0| (the tolerance of the tidal-sampling step). Above it the floor shrinks by
            // sqrt(share / est): below the floor the kicks resolve the orbit and the splitting error (the
            // shadow-Hamiltonian term of the kick, bounded) scales as dt^2. Resolving the perturbed binary's orbit
            // with the perturbers' forces is what KS regularisation does for perturbed binaries (NBODY6: perturbers
            // down to gamma_min ~ 1e-6, forces at every KS step); pulling the perturber into the subsystem instead
            // was slower and worse here (C5, 2026-10-17). Binaries within their share keep the floor (factor 1).
            if (floor_scale && E_orb < 0.0 && g_collisional.e_ref > 0.0) {
                const double share = g_collisional.flyby_cm_eps * g_collisional.e_ref;
                const double res = g_collisional.tidal_step_res;
                double scale = 1.0;
                if (share > 0.0 && res > 0.0 && e < 1.0) {
                    const double rp = a * (1.0 - e);
                    const double fl = res * 2.0 * M_PI * std::sqrt(rp * rp * rp / mu);
                    const double vp = std::sqrt(mu * (1.0 + e) / rp);
                    const double mi = h_m(idx_i), mj = h_m(idx_j);
                    const double est = mi * mj / (mi + mj) * f_mag * vp * fl;
                    if (est > share) scale = std::sqrt(share / est);
                }
                (*floor_scale)[SubsystemManager::pair_key(sub.particle_ids[0], sub.particle_ids[1])] = scale;
            }
            {
                static const bool deep_log = std::getenv("NBODY_DEEP_LOG") != nullptr;
                if (deep_log && dt_pert * TIME_UNIT_MYR < 1e-9)
                    std::printf("PERT2 pids %d %d type %d dt_pert %.3e Myr dt_a %.3e dt_e %.3e a %.3e e %.6g p/r %.3e "
                                "adot %.3e edot %.3e f %.3e r %.3e v %.3e\n",
                                sub.particle_ids[0], sub.particle_ids[1], (int)sub.type, dt_pert * TIME_UNIT_MYR,
                                dt_a, dt_e, a, e, p_param * r_inv, adot, edot, f_mag, r_mag, std::sqrt(v2));
                if (deep_log && dt_pert * TIME_UNIT_MYR < 1e-9) {   // each member's 3 nearest particles
                    auto ax_ = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->x);
                    auto ay_ = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->y);
                    auto az_ = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->z);
                    auto avx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->vx);
                    auto avy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->vy);
                    auto avz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->vz);
                    auto am = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->mass);
                    auto apid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->particle_id);
                    auto asid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_dbg->subsystem_id);
                    for (int q : {idx_i, idx_j}) {
                        std::vector<std::pair<double, int>> nb;
                        for (int k = 0; k < p_dbg->N; k++) {
                            if (k == q) continue;
                            const double dx = ax_(k) - ax_(q), dy = ay_(k) - ay_(q), dz = az_(k) - az_(q);
                            nb.push_back({dx*dx + dy*dy + dz*dz, k});
                        }
                        std::partial_sort(nb.begin(), nb.begin() + 3, nb.end());
                        std::printf("PERT2   member pid %d m %.4g sid %d:", apid(q), am(q), asid(q));
                        for (int t = 0; t < 3; t++) {
                            const int k = nb[t].second;
                            const double ux = avx(k) - avx(q), uy = avy(k) - avy(q), uz = avz(k) - avz(q);
                            std::printf(" | pid %d m %.4g sid %d r %.3e v %.3e", apid(k), am(k), asid(k),
                                        std::sqrt(nb[t].first), std::sqrt(ux*ux + uy*uy + uz*uz));
                        }
                        std::printf("\n");
                    }
                    std::fflush(stdout);
                }
            }
            if (a > 0.0 && g_collisional.e_ref > 0.0) {   // STALL lines: the largest tidal-sampling estimates
                const double mi = h_m(idx_i), mj = h_m(idx_j);
                const double dte = std::min(h_dt(idx_i), dt_pert);
                StallRecorder::Tidal t;
                t.est = mi * mj / (mi + mj) * f_mag * std::sqrt(v2) * dte / g_collisional.e_ref;
                t.a = a; t.e = e; t.gamma = f_mag * r2 / mu; t.dt_myr = dte * TIME_UNIT_MYR;
                t.P_myr = 2.0 * M_PI * std::sqrt(a * a * a / mu) * TIME_UNIT_MYR;
                t.pid0 = sub.particle_ids[0]; t.pid1 = sub.particle_ids[1]; t.m0 = mi; t.m1 = mj;
                g_stall.note_tidal(t);
            }
            if (g_eattr.on && a > 0.0) {
                const double mi = h_m(idx_i), mj = h_m(idx_j);
                const double dte = std::min(std::min(h_dt(idx_i), dt_pert), g_eattr.dt_cap);
                const double est = mi * mj / (mi + mj) * f_mag * std::sqrt(v2) * dte;
                if (est > g_eattr.tid_max) {
                    g_eattr.tid_max = est; g_eattr.tid_a = a; g_eattr.tid_e = e; g_eattr.tid_gamma = f_mag * r2 / mu;
                    g_eattr.tid_dt = dte; g_eattr.tid_P = 2.0 * M_PI * std::sqrt(a * a * a / mu);
                    g_eattr.tid_m1 = mi; g_eattr.tid_m2 = mj;
                    g_eattr.tid_pid0 = sub.particle_ids[0]; g_eattr.tid_pid1 = sub.particle_ids[1];
                }
            }
        } else {
            // --- N>2 body: |E/Ė| and |L/L̇| from tidal perturbation ---
            // Compute subsystem COM position, velocity, acceleration
            double cx = 0, cy = 0, cz = 0;
            double cvx = 0, cvy = 0, cvz = 0;
            double cax = 0, cay = 0, caz = 0;
            double M_tot = 0;
            std::vector<int> idxs;
            bool skip = false;
            for (int pid : sub.particle_ids) {
                int idx = (pid < (int)pid_to_idx.size()) ? pid_to_idx[pid] : -1;
                if (idx < 0) { skip = true; break; }
                idxs.push_back(idx);
                double m = h_m(idx);
                M_tot += m;
                cx += m * h_x(idx);  cy += m * h_y(idx);  cz += m * h_z(idx);
                cvx += m * h_vx(idx); cvy += m * h_vy(idx); cvz += m * h_vz(idx);
                cax += m * h_ax(idx); cay += m * h_ay(idx); caz += m * h_az(idx);
            }
            if (skip || M_tot < 1e-30) continue;
            double M_inv = 1.0 / M_tot;
            cx *= M_inv; cy *= M_inv; cz *= M_inv;
            cvx *= M_inv; cvy *= M_inv; cvz *= M_inv;
            cax *= M_inv; cay *= M_inv; caz *= M_inv;

            // Compute internal KE, PE, L and their time derivatives from external perturbation
            double KE = 0, PE = 0;
            double Lx = 0, Ly = 0, Lz = 0;
            double dE_dt = 0;
            double dLx_dt = 0, dLy_dt = 0, dLz_dt = 0;

            for (int k = 0; k < sub.n_bodies; k++) {
                int idx = idxs[k];
                double m = h_m(idx);
                // Relative to COM
                double rx = h_x(idx) - cx, ry = h_y(idx) - cy, rz = h_z(idx) - cz;
                double vx = h_vx(idx) - cvx, vy = h_vy(idx) - cvy, vz = h_vz(idx) - cvz;
                // External perturbation on this particle (= a_external - a_COM_external)
                double fx = h_ax(idx) - cax, fy = h_ay(idx) - cay, fz = h_az(idx) - caz;

                KE += 0.5 * m * (vx*vx + vy*vy + vz*vz);
                Lx += m * (ry*vz - rz*vy);
                Ly += m * (rz*vx - rx*vz);
                Lz += m * (rx*vy - ry*vx);

                // dE/dt from external perturbation: Σ m_k v_k · f_k
                dE_dt += m * (vx*fx + vy*fy + vz*fz);
                // dL/dt from external perturbation: Σ m_k (r_k × f_k)
                dLx_dt += m * (ry*fz - rz*fy);
                dLy_dt += m * (rz*fx - rx*fz);
                dLz_dt += m * (rx*fy - ry*fx);

                // PE from internal pairwise interactions
                for (int l = k + 1; l < sub.n_bodies; l++) {
                    int idx2 = idxs[l];
                    double dx = h_x(idx2) - h_x(idx);
                    double dy = h_y(idx2) - h_y(idx);
                    double dz = h_z(idx2) - h_z(idx);
                    double r = std::sqrt(dx*dx + dy*dy + dz*dz);
                    if (r > 1e-30)
                        PE -= G * m * h_m(idx2) / r;
                }
            }

            double E_int = KE + PE;
            double L_mag = std::sqrt(Lx*Lx + Ly*Ly + Lz*Lz);
            double dL_dt = (L_mag > 1e-30) ?
                (Lx*dLx_dt + Ly*dLy_dt + Lz*dLz_dt) / L_mag : 0.0;

            // dt_pert = η * min{ |E/Ė|, |L/L̇| }
            if (std::fabs(dE_dt) > 1e-30 && std::fabs(E_int) > 1e-30)
                dt_pert = std::min(dt_pert, std::fabs(E_int / dE_dt));
            if (std::fabs(dL_dt) > 1e-30 && L_mag > 1e-30)
                dt_pert = std::min(dt_pert, L_mag / std::fabs(dL_dt));

            dt_pert *= eta_pert;
            static const bool deep_log = std::getenv("NBODY_DEEP_LOG") != nullptr;
            if (deep_log && dt_pert * TIME_UNIT_MYR < 1e-9)
                std::printf("PERTN n %d pid0 %d type %d dt_pert %.3e Myr E %.3e dE/dt %.3e L %.3e dL/dt %.3e\n", sub.n_bodies,
                            sub.particle_ids[0], (int)sub.type, dt_pert * TIME_UNIT_MYR, E_int, dE_dt, L_mag, dL_dt);
        }

        if (dt_pert >= 1e30) continue;

        // Clamp dt_adapt of all members
        for (int pid : sub.particle_ids) {
            int idx = (pid < (int)pid_to_idx.size()) ? pid_to_idx[pid] : -1;
            if (idx >= 0 && dt_pert < h_dt(idx)) {
                h_dt(idx) = dt_pert;
                modified = true;
            }
        }
    }

    return modified;
}

void SubsystemManager::apply_perturbation_timestep(Particles& p, double G, double eta_pert) const {
    if (active.empty() || eta_pert <= 0.0) return;
    MemberData md(active, pid_to_idx_, p);
    if (perturbation_timestep_md(active, pid_to_idx_, md, G, eta_pert, &p,
                                 g_collisional.tidal_floor_adapt ? &tidal_floor_scale_ : nullptr))
        md.scatter_dt(p);
}

void SubsystemManager::subsystem_timesteps(Particles& p, double G, double eta_pert, bool full_set) const {
    if (active.empty()) return;
    MemberData md(active, pid_to_idx_, p);   // one gather and one scatter for both passes
    shared_timestep_md(active, pid_to_idx_, md);
    if (g_collisional.sdar) {   // SDAR: external tidal strength of each 3+ body subsystem (Subsystem::ext_tidal)
        auto x = md.col(MemberData::X), y = md.col(MemberData::Y), z = md.col(MemberData::Z);
        auto ax = md.col(MemberData::AX), ay = md.col(MemberData::AY), az = md.col(MemberData::AZ);
        auto slot = [&](int pid) { return (pid >= 0 && pid < (int)pid_to_idx_.size()) ? pid_to_idx_[pid] : -1; };
        for (const auto& sub : active) {
            if (sub.n_bodies < 3) continue;
            double tid = 0.0;
            for (int b = 0; b < sub.n_bodies; b++)
                for (int c = b + 1; c < sub.n_bodies; c++) {
                    const int i = slot(sub.particle_ids[b]), j = slot(sub.particle_ids[c]);
                    if (i < 0 || j < 0 || i >= p.N || j >= p.N) continue;
                    const double dx = x(j) - x(i), dy = y(j) - y(i), dz = z(j) - z(i);
                    const double fx = ax(j) - ax(i), fy = ay(j) - ay(i), fz = az(j) - az(i);
                    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (r > 0.0) tid = std::max(tid, std::sqrt(fx * fx + fy * fy + fz * fz) / (G * r));
                }
            // a deeper set lacks the slower perturbers (their forces come by the parent's kicks): keep the largest
            // value since the last full set (depth 0) of the step
            sub.ext_tidal = full_set ? tid : std::max(sub.ext_tidal, tid);
        }
    }
    if (eta_pert > 0.0)
        perturbation_timestep_md(active, pid_to_idx_, md, G, eta_pert, &p,
                                 g_collisional.tidal_floor_adapt ? &tidal_floor_scale_ : nullptr);
    md.scatter_dt(p);
}

void SubsystemManager::reset_step_diagnostics() {
    step_total_pairs = 0;
    step_total_bound = 0;
    step_total_subsystems = 0;
    step_n_bin = 0; step_n_fly = 0; step_n_trip_s = 0; step_n_trip_u = 0; step_n_multi = 0;
    step_flyby_cm_dropped = 0;
    step_flyby_curved = 0;
    step_ngb_mass_kept = 0;
    step_mstar_joined = 0;
    step_weak_split = 0;
    step_sec_triple_unfixed = 0;
    step_n_secular = 0;
    step_total_members = 0;
    last_level_pairs = 0;
    last_level_bound = 0;
    step_logh_calls = 0;
    step_logh_gbs_total = 0;
    step_logh_worst_dE = 0;
    step_logh_best_dE = 1e30;
    step_logh_cap_hit = 0;
    step_logh_restarts = 0;
    step_logh_restart_ok = 0;
    step_sdar_calls = 0;
    step_sdar_kappa_max = 0.0;
    step_sec_inner = 0;
    step_irk = step_irk_fb = 0;
    step_mstar = step_mstar_dev = step_mstar_nmax = 0;
    step_mstar_gbs = 0;
    step_secular_evolved = 0;
    step_secular_substeps = 0;
    step_kepler2 = 0;
    step_secular_triples = 0;
    step_secular_peri_logh = 0;
    step_mergers = 0;
    step_ngb_regrows = 0;
    step_subsys_collisions = 0;
    step_peri_landings = 0;
    step_peri_misses = 0;
    step_escapers = 0;
}

void SubsystemManager::accumulate_diagnostics() {
    // Use pair counts already computed by detect_from_pairs
    step_total_pairs += last_level_pairs;
    step_total_bound += last_level_bound;
    step_flyby_cm_dropped += last_level_flyby_cm_dropped;
    step_flyby_curved += last_level_flyby_curved;
    step_ngb_mass_kept += last_level_ngb_mass_kept;
    step_mstar_joined += last_level_mstar_joined;
    step_weak_split += last_level_weak_split;
    step_total_subsystems += (int)active.size();
    for (const auto& sub : active) {
        step_total_members += sub.n_bodies;
        switch (sub.type) {
            case SubsystemType::BINARY:         step_n_bin++; break;
            case SubsystemType::FLYBY:          step_n_fly++; break;
            case SubsystemType::TRIPLE_STABLE:  step_n_trip_s++; break;
            case SubsystemType::TRIPLE_UNSTABLE:step_n_trip_u++; break;
            case SubsystemType::MULTIPLET:      step_n_multi++; break;
        }
        if (sub.is_secular) step_n_secular++;
    }
}

void SubsystemManager::print_step_summary() const {
    // --- Collisional ---
    std::printf("\n  --- Collisional ");
    for (int i = 0; i < 62; i++) std::printf("-");
    std::printf("\n");

    std::printf("    Subsystems: %d pairs (%d bound), %d active (%d particles)\n",
                step_total_pairs, step_total_bound, step_total_subsystems, step_total_members);
    std::printf("      Types:  bin=%d  fly=%d  tri_s=%d  tri_u=%d  multi=%d",
                step_n_bin, step_n_fly, step_n_trip_s, step_n_trip_u, step_n_multi);
    if (step_flyby_cm_dropped > 0) std::printf("  flyby_cm_dropped=%d", step_flyby_cm_dropped);
    if (step_flyby_curved > 0) std::printf("  flyby_curved=%d", step_flyby_curved);
    if (step_ngb_mass_kept > 0) std::printf("  ngb_mass_kept=%d", step_ngb_mass_kept);
    if (step_mstar_joined > 0) std::printf("  mstar_joined=%d", step_mstar_joined);
    if (step_weak_split > 0) std::printf("  weak_split=%d", step_weak_split);
    if (step_sec_triple_unfixed > 0) std::printf("  sec_triple_unfixed=%d", step_sec_triple_unfixed);
    if (step_ngb_regrows > 0) std::printf("  ngb_regrows=%d", step_ngb_regrows);
    std::printf("\n");

    // Integration summary
    std::printf("    Integration: LogH=%d", step_logh_calls);
    if (step_logh_calls > 0) {
        std::printf(" (gbs=%d, dE=[%.1e,%.1e]",
                    step_logh_gbs_total,
                    step_logh_best_dE, step_logh_worst_dE);
        if (step_logh_cap_hit > 0)
            std::printf(", cap=%d", step_logh_cap_hit);
        if (step_logh_restarts > 0)
            std::printf(", restart=%d/%d", step_logh_restart_ok, step_logh_restarts);
        if (step_sdar_calls > 0)
            std::printf(", sdar=%d kappa_max=%.2e", step_sdar_calls, step_sdar_kappa_max);
        if (step_sec_inner > 0)
            std::printf(", secinner=%d", step_sec_inner);
        if (step_irk > 0 || step_irk_fb > 0)
            std::printf(", irk=%d irk_fb=%d", step_irk, step_irk_fb);
        if (step_mstar > 0)
            std::printf(", mstar=%d (dev %d, gbs %ld, nmax %d)", step_mstar, step_mstar_dev, step_mstar_gbs, step_mstar_nmax);
        std::printf(")");
    }
    std::printf("  Secular=%d", step_secular_evolved);
    if (step_secular_evolved > 0) std::printf(" (substeps=%lld)", step_secular_substeps);
    if (step_kepler2 > 0) std::printf("  Kepler2=%d", step_kepler2);
    if (step_secular_peri_logh > 0) std::printf("  SecPeriLogH=%d", step_secular_peri_logh);
    std::printf("  SecTriple=%d\n", step_secular_triples);

    // Events
    std::printf("    Events: mergers=%d  escapers=%d", step_mergers, step_escapers);
    if (step_subsys_collisions > 0 || step_peri_landings > 0)   // FROST-CLUSTERS I App. B3, inside the integrations
        std::printf("  subsys_collisions=%d (pericentre landings %d, %d outside r_coll)", step_subsys_collisions,
                    step_peri_landings, step_peri_misses);
    std::printf("\n");
}

void SubsystemManager::clear() {
    active.clear();
    map_source_ = nullptr;
    pid_to_idx_.clear();
}
