#include "small_for.h"
#include "lean_sync.h"
#include "integrator_internal.h"
#include "constants.h"
#ifdef ENABLE_COLLISIONAL
#include "subsystem.h"
#include "stellar_cache.h"
#include "mergers.h"
#endif
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// =============================================================================
// Host-resident subtrees (HOST_SUBTREE_MAX, host_exec.h). A set of at most host_subtree_max particles runs its whole
// sub-recursion on the host: one packed copy of its particles in, the same recursion code on a host copy (time steps,
// detection, subsystems, mergers, kicks, drifts), one packed copy out. On a discrete GPU each deep call is a chain of
// tiny launches and synchronisations (0.2-0.3 ms per call for 4-13 particles in run B, 2026-10-15), a few us on the
// host. The device code runs unchanged: it reads the particle arrays through raw pointers, which here point to host
// memory. Host and device arithmetic differ in the last bits (rsqrt, FMA contraction), so the trajectories change
// within round-off; the placement depends only on the set size (deterministic, rank-count independent).
// =============================================================================
namespace {
struct HostSubtree {
    // Particle fields moved in and out: doubles, ints and int64s, field-major ([field][slot]) in one buffer each.
    // The host buffers are the host copy's storage (its views point into them)
    enum { X, Y, Z, VX, VY, VZ, CVX, CVY, CVZ, AX, AY, AZ, M, DT, ND_BASE,
           MZAMS = ND_BASE, AGE, RAD, LUM, CMASS, SMAG, DTL0, GMAG, SPX, SPY, SPZ, ND_COLL };
    enum { LEVEL, ORIG, NI_BASE, PID = NI_BASE, SID, STYPE, NI_COLL };
    enum { IX, IY, IZ, NL };
    using PinD = Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>;
    using PinI = Kokkos::View<int*, Kokkos::SharedHostPinnedSpace>;
    using PinL = Kokkos::View<int64_t*, Kokkos::SharedHostPinnedSpace>;
    Kokkos::View<double*> d_dbl;
    Kokkos::View<int*> d_int;
    Kokkos::View<int64_t*> d_l;
    PinD h_dbl;
    PinI h_int;
    PinL h_l;
    std::vector<double> scr_d;     // scratch views of the host copy
    std::vector<int> scr_i;
    std::vector<int64_t> scr_l;
    std::vector<double> packed;    // pos_packed, vel_packed (unused on the local path, sized for safety)
    std::vector<double> spin;      // spin_vec (LayoutRight [n][3])
    Particles q;
    int cap = 0;

    // the device arrays of the moved fields (spin_vec apart: interleaved)
    struct PtrsD { double* v[ND_COLL - 3]; };
    struct PtrsI { int* v[NI_COLL]; };
    static PtrsD ptrs_d(const Particles& p) {
        const bool c = p.collisional;
        return {{p.x.data(), p.y.data(), p.z.data(), p.vx.data(), p.vy.data(), p.vz.data(), p.cvx.data(), p.cvy.data(),
                 p.cvz.data(), p.ax.data(), p.ay.data(), p.az.data(), p.mass.data(), p.dt_adapt.data(),
                 c ? p.m_zams.data() : nullptr, c ? p.stellar_age.data() : nullptr, c ? p.stellar_radius.data() : nullptr,
                 c ? p.luminosity.data() : nullptr, c ? p.core_mass.data() : nullptr, c ? p.spin_mag.data() : nullptr,
                 c ? p.dt_level0.data() : nullptr, c ? p.grad_mag.data() : nullptr}};
    }
    static PtrsI ptrs_i(const Particles& p) {
        const bool c = p.collisional;
        return {{p.level.data(), p.orig_index.data(), c ? p.particle_id.data() : nullptr,
                 c ? p.subsystem_id.data() : nullptr, c ? p.stellar_type.data() : nullptr}};
    }
    static int nd(bool coll) { return coll ? ND_COLL : ND_BASE; }
    static int ni(bool coll) { return coll ? NI_COLL : NI_BASE; }

    void reserve(int n) {
        if (n <= cap) return;
        cap = n;
        if constexpr (!kHostAccessibleDevice) {
            d_dbl = Kokkos::View<double*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "hs_d"), (size_t)ND_COLL * n);
            d_int = Kokkos::View<int*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "hs_i"), (size_t)NI_COLL * n);
            d_l = Kokkos::View<int64_t*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "hs_l"), (size_t)NL * n);
        }
        h_dbl = PinD(Kokkos::view_alloc(Kokkos::WithoutInitializing, "hs_hd"), (size_t)ND_COLL * n);
        h_int = PinI(Kokkos::view_alloc(Kokkos::WithoutInitializing, "hs_hi"), (size_t)NI_COLL * n);
        h_l = PinL(Kokkos::view_alloc(Kokkos::WithoutInitializing, "hs_hl"), (size_t)NL * n);
        scr_d.assign((size_t)11 * n, 0.0);
        scr_i.assign((size_t)3 * n, 0);
        scr_l.assign((size_t)3 * n, 0);
        packed.assign((size_t)8 * n, 0.0);
        spin.assign((size_t)3 * n, 0.0);
    }

    // The host copy's views over the buffers, for a set of n particles
    void wrap(const Particles& p, int n) {
        using VD = Kokkos::View<double*>;
        using VI = Kokkos::View<int*>;
        using VL = Kokkos::View<int64_t*>;
        auto d = [&](int f) { return VD(h_dbl.data() + (size_t)f * n, n); };
        auto i = [&](int f) { return VI(h_int.data() + (size_t)f * n, n); };
        auto l = [&](int f) { return VL(h_l.data() + (size_t)f * n, n); };
        q.N = n;
        q.collisional = p.collisional;
        q.x = d(X); q.y = d(Y); q.z = d(Z); q.vx = d(VX); q.vy = d(VY); q.vz = d(VZ);
        q.cvx = d(CVX); q.cvy = d(CVY); q.cvz = d(CVZ); q.ax = d(AX); q.ay = d(AY); q.az = d(AZ);
        q.mass = d(M); q.dt_adapt = d(DT);
        q.level = i(LEVEL); q.orig_index = i(ORIG);
        q.ix = l(IX); q.iy = l(IY); q.iz = l(IZ);
        VD* sd[11] = {&q.scratch1, &q.scratch2, &q.scratch3, &q.scratch4, &q.scratch5, &q.scratch6, &q.scratch7,
                      &q.scratch8, &q.scratch9, &q.scratch10, &q.scratch11};
        for (int k = 0; k < 11; k++) *sd[k] = VD(scr_d.data() + (size_t)k * n, n);
        q.scratch_i = VI(scr_i.data(), n); q.scratch_i2 = VI(scr_i.data() + n, n); q.scratch_i3 = VI(scr_i.data() + 2 * n, n);
        q.scratch_l1 = VL(scr_l.data(), n); q.scratch_l2 = VL(scr_l.data() + n, n); q.scratch_l3 = VL(scr_l.data() + 2 * n, n);
        q.pos_packed = decltype(q.pos_packed)(packed.data(), n);
        q.vel_packed = decltype(q.vel_packed)(packed.data() + 4 * (size_t)n, n);
        q.layout_dirty_lo = INT_MAX; q.layout_dirty_hi = 0; q.removed_pid_log.clear();
        if (!p.collisional) return;
        q.m_zams = d(MZAMS); q.stellar_age = d(AGE); q.stellar_radius = d(RAD); q.luminosity = d(LUM);
        q.core_mass = d(CMASS); q.spin_mag = d(SMAG); q.dt_level0 = d(DTL0); q.grad_mag = d(GMAG);
        q.spin_vec = decltype(q.spin_vec)(spin.data(), n);
        q.particle_id = i(PID); q.subsystem_id = i(SID); q.stellar_type = i(STYPE);
    }

    // [start, start + n) of p into the host copy: one pack kernel and one transfer per buffer (or direct coherent copy on APUs)
    void copy_in(Particles& p, int start, int n) {
        reserve(n);
        const bool coll = p.collisional;
        const PtrsD pd = ptrs_d(p);
        const PtrsI pi = ptrs_i(p);
        const int64_t* lx = p.ix.data(); const int64_t* ly = p.iy.data(); const int64_t* lz = p.iz.data();
        const double* sp = coll ? p.spin_vec.data() : nullptr;
        const int ndd = nd(coll), nii = ni(coll);
        if constexpr (kHostAccessibleDevice) {
            if (!host_exec()) Kokkos::DefaultExecutionSpace().fence("hs_copy_in");
            double* hd = h_dbl.data();
            int* hi = h_int.data();
            int64_t* hl = h_l.data();
            for (int f = 0; f < ND_BASE; f++) std::memcpy(hd + (size_t)f * n, pd.v[f] + start, (size_t)n * sizeof(double));
            if (coll) {
                for (int f = ND_BASE; f < ND_COLL - 3; f++)
                    std::memcpy(hd + (size_t)f * n, pd.v[f] + start, (size_t)n * sizeof(double));
                std::memcpy(spin.data(), sp + 3 * (size_t)start, 3 * (size_t)n * sizeof(double));
            }
            for (int f = 0; f < nii; f++) std::memcpy(hi + (size_t)f * n, pi.v[f] + start, (size_t)n * sizeof(int));
            std::memcpy(hl, lx + start, (size_t)n * sizeof(int64_t));
            std::memcpy(hl + (size_t)n, ly + start, (size_t)n * sizeof(int64_t));
            std::memcpy(hl + 2 * (size_t)n, lz + start, (size_t)n * sizeof(int64_t));
            wrap(p, n);
            return;
        }
        RawView o{d_dbl.data()};
        Raw1<int> oi{d_int.data()};
        Raw1<int64_t> ol{d_l.data()};
        Kokkos::parallel_for("hs_pack", n, KOKKOS_LAMBDA(int k) {
            const int s = start + k;
            for (int f = 0; f < ND_BASE; f++) o((size_t)f * n + k) = pd.v[f][s];
            if (coll) {
                for (int f = ND_BASE; f < ND_COLL - 3; f++) o((size_t)f * n + k) = pd.v[f][s];
                for (int c = 0; c < 3; c++) o((size_t)(SPX + c) * n + k) = sp[3 * (size_t)s + c];
            }
            for (int f = 0; f < nii; f++) oi((size_t)f * n + k) = pi.v[f][s];
            ol(k) = lx[s]; ol((size_t)n + k) = ly[s]; ol(2 * (size_t)n + k) = lz[s];
        });
        auto cp = [&](auto& h, auto& dv, size_t len) {
            dcopy(Kokkos::subview(h, Kokkos::make_pair((size_t)0, len)), Kokkos::subview(dv, Kokkos::make_pair((size_t)0, len)));
        };
        cp(h_dbl, d_dbl, (size_t)ndd * n);
        cp(h_int, d_int, (size_t)nii * n);
        cp(h_l, d_l, (size_t)NL * n);
        wrap(p, n);
        if (coll)
            for (int k = 0; k < n; k++)
                for (int c = 0; c < 3; c++) spin[3 * (size_t)k + c] = h_dbl((size_t)(SPX + c) * n + k);
    }

    // The host copy back to [start, start+n): its first n_out slots (a compaction on the host keeps the field stride
    // n), then n - n_out removed slots (mass 0, ids `gone`)
    void copy_out(Particles& p, int start, int n, int n_out, const std::vector<int>& gone) {
        const bool coll = p.collisional;
        const int ndd = nd(coll), nii = ni(coll);
        for (int k = n_out; k < n; k++) {
            h_dbl((size_t)M * n + k) = 0.0;
            if (coll) { h_int((size_t)PID * n + k) = gone[k - n_out]; h_int((size_t)SID * n + k) = -1; }
        }
        const PtrsD pd = ptrs_d(p);
        const PtrsI pi = ptrs_i(p);
        int64_t* lx = p.ix.data(); int64_t* ly = p.iy.data(); int64_t* lz = p.iz.data();
        double* sp = coll ? p.spin_vec.data() : nullptr;
        if constexpr (kHostAccessibleDevice) {
            const double* hd = h_dbl.data();
            const int* hi = h_int.data();
            const int64_t* hl = h_l.data();
            for (int f = 0; f < ND_BASE; f++) std::memcpy(pd.v[f] + start, hd + (size_t)f * n, (size_t)n * sizeof(double));
            if (coll) {
                for (int f = ND_BASE; f < ND_COLL - 3; f++)
                    std::memcpy(pd.v[f] + start, hd + (size_t)f * n, (size_t)n * sizeof(double));
                std::memcpy(sp + 3 * (size_t)start, spin.data(), 3 * (size_t)n * sizeof(double));
            }
            for (int f = 0; f < nii; f++) std::memcpy(pi.v[f] + start, hi + (size_t)f * n, (size_t)n * sizeof(int));
            std::memcpy(lx + start, hl, (size_t)n * sizeof(int64_t));
            std::memcpy(ly + start, hl + (size_t)n, (size_t)n * sizeof(int64_t));
            std::memcpy(lz + start, hl + 2 * (size_t)n, (size_t)n * sizeof(int64_t));
            return;
        }
        if (coll)
            for (int k = 0; k < n; k++)
                for (int c = 0; c < 3; c++) h_dbl((size_t)(SPX + c) * n + k) = spin[3 * (size_t)k + c];
        auto cp = [&](auto& dv, auto& h, size_t len) {
            dcopy(Kokkos::subview(dv, Kokkos::make_pair((size_t)0, len)), Kokkos::subview(h, Kokkos::make_pair((size_t)0, len)));
        };
        cp(d_dbl, h_dbl, (size_t)ndd * n);
        cp(d_int, h_int, (size_t)nii * n);
        cp(d_l, h_l, (size_t)NL * n);
        RawView o{d_dbl.data()};
        Raw1<int> oi{d_int.data()};
        Raw1<int64_t> ol{d_l.data()};
        Kokkos::parallel_for("hs_unpack", n, KOKKOS_LAMBDA(int k) {
            const int s = start + k;
            for (int f = 0; f < ND_BASE; f++) pd.v[f][s] = o((size_t)f * n + k);
            if (coll) {
                for (int f = ND_BASE; f < ND_COLL - 3; f++) pd.v[f][s] = o((size_t)f * n + k);
                for (int c = 0; c < 3; c++) sp[3 * (size_t)s + c] = o((size_t)(SPX + c) * n + k);
            }
            for (int f = 0; f < nii; f++) pi.v[f][s] = oi((size_t)f * n + k);
            lx[s] = ol(k); ly[s] = ol((size_t)n + k); lz[s] = ol(2 * (size_t)n + k);
        });
    }
};
struct HostSubtreeStats {   // printed at exit (tests read it)
    long long calls = 0, particles = 0;
    ~HostSubtreeStats() {
        if (calls) std::printf("HOST_SUBTREE: %lld calls, %lld particles\n", calls, particles);
        std::fflush(stdout);
    }
} g_host_subtree_stats;
HostSubtree& host_subtree() {
    static HostSubtree* h = nullptr;
    if (!h) {
        h = new HostSubtree();
        Kokkos::push_finalize_hook([] { delete h; h = nullptr; });
    }
    return *h;
}
}  // namespace

// Whether a set of `count` particles runs as a host subtree here: local path (no MPI distribution, no tree), and
// no integer positions (the host copy runs direct O(c^2) recursion for c <= HOST_SUBTREE_MAX with host_exec() == true,
// bypassing device HHS_CC buffers cleanly while outer levels still split fast sets via HHS_CC!)
bool host_subtree_eligible(const Particles& p, int count, bool use_mpi, bool tree_eligible, int depth) {
    if (host_subtree_max <= 0 || count > host_subtree_max || host_exec() || use_mpi || tree_eligible) return false;
    if (use_integer_positions) return false;
    if (use_fmm && fmm_hhs_mode >= 1 && (depth == 0 || fmm_hhs_mode >= 3) && count >= fmm_threshold) return false;
#ifdef ENABLE_COLLISIONAL
#endif
    (void)p;
    return true;
}

int hhs_fsi_host_subtree(Particles& p, DistributedParticles* dp, int start, int count, double pivot_dt,
                                double G, double soft2, double dt_min, double eta, bool dt_valid, int depth) {
    HostSubtree& hs = host_subtree();
    NvtxScope nvtx_hostsub("HOSTSUB");
    StepProfiler::Region prof_hostsub(g_profiler, StepProfiler::HOST_SUBTREE);
    g_host_subtree_stats.calls++;
    g_host_subtree_stats.particles += count;
    g_profiler.start();
    hs.copy_in(p, start, count);
    g_profiler.stop(StepProfiler::CPU_PATH);
    Particles& q = hs.q;
#ifdef ENABLE_COLLISIONAL
    // The pid map points the set's ids at their host slots for the duration (the map entries of all other ids stay
    // untouched: no subsystem of the host copy refers to them); subsystems with a member outside the set are not the
    // set's (parent levels); the stellar cache must hold every particle before (a refresh inside sees only the set)
    SubsystemManager& mgr = g_subsystem_mgr;
    const long long cache_refreshes = StellarPropsCache::get().refreshes;
    if (p.collisional) {
        if (!StellarPropsCache::get().valid) StellarPropsCache::get().ensure(p);
        mgr.rebuild_pid_to_idx(p);
        const int* pid = q.particle_id.data();
        for (int k = 0; k < count; k++) mgr.pid_to_idx_[pid[k]] = k;
        mgr.map_source_ = &q;
        std::vector<Subsystem> mine;
        for (const auto& sub : mgr.active) {
            bool in = true;
            for (int m : sub.particle_ids) {
                const int i = mgr.safe_pid_to_idx(m);
                in = in && i >= 0 && i < count && pid[i] == m;
            }
            if (in) mine.push_back(sub);
        }
        mgr.active.swap(mine);
        mgr.use_host_buffers(true);
    }
#endif
    std::vector<int> pids_in;
    if (p.collisional) pids_in.assign(q.particle_id.data(), q.particle_id.data() + count);
    int n_removed = 0;
    {
#ifdef ENABLE_COLLISIONAL
        SubtreeExternalScope ext_scope(p, start, count);
#endif
        HostExecScope on;
        n_removed = hhs_fsi_recursive(q, nullptr, 0, count, pivot_dt, G, soft2, dt_min, eta, dt_valid, false, depth);
    }
    const int n_out = count - n_removed;
    std::vector<int> gone;   // ids merged away on the host
    if (n_removed > 0) {
        std::vector<int> kept(q.particle_id.data(), q.particle_id.data() + n_out);
        std::sort(kept.begin(), kept.end());
        for (int pid : pids_in)
            if (!std::binary_search(kept.begin(), kept.end(), pid)) gone.push_back(pid);
        if ((int)gone.size() != n_removed) {
            std::fprintf(stderr, "host subtree: %d particles removed, %zu ids gone\n", n_removed, gone.size());
            std::abort();
        }
    }
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        mgr.use_host_buffers(false);
        const int* pid = q.particle_id.data();
        for (int k = 0; k < n_out; k++) mgr.pid_to_idx_[pid[k]] = start + k;
        for (int g : gone) mgr.pid_to_idx_[g] = -1;
        mgr.map_source_ = &p;
        if (StellarPropsCache::get().refreshes != cache_refreshes) StellarPropsCache::get().invalidate();
    }
#endif
    g_profiler.start();
    hs.copy_out(p, start, count, n_out, gone);
    g_profiler.stop(StepProfiler::CPU_PATH);
#ifdef ENABLE_COLLISIONAL
    if (n_removed > 0) {
        // the removed particles' slots (mass 0) leave the device arrays: the tail shifts down as after a merger here
        const int k = p.compact_remove_zero_mass(start + n_out, start + count);
        if (k != n_removed) {
            std::fprintf(stderr, "host subtree: %d particles removed on the host, %d on the device\n", n_removed, k);
            std::abort();
        }
        sync_after_removal(p, dp);
        g_subsystem_mgr.update_particle_flags(p);
    }
#endif
    if (dp) p.pack_pos_range(start, n_out);
    return n_removed;
}
