#include "forces.h"
#include "lean_sync.h"
#include "host_exec.h"
#include "constants.h"
#include "integrator.h"
#include "n2_kernels.h"
#include "dt_tree.h"
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "subsystem.h"
#endif
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

// All pairwise kernels run through run_n2 (n2_driver.h) with the interactions of n2_kernels.h.

namespace {
struct Etas { double ff, fb, jerk, va; };
Etas etas(double eta) {
#ifdef ENABLE_COLLISIONAL
    (void)eta;
    return {g_collisional.eta_ff, g_collisional.eta_fb, g_collisional.eta_jerk, g_collisional.eta_va};
#else
    return {eta, eta, 0.0, eta};
#endif
}
const int* sid_ptr(const Particles& p, bool coll) { return coll ? p.subsystem_id.data() : nullptr; }

struct PairVel { RawView x, y, z, k, kf; };
PairVel pair_vel(Particles& p, bool coll, int lo, int hi) {
    PairVelocities v = coll ? pair_velocities(p, lo, hi)
                            : PairVelocities{p.vx.data(), p.vy.data(), p.vz.data(), nullptr, nullptr};
    return {{v.x}, {v.y}, {v.z}, {v.k}, {v.kf}};
}
// Union of the sink and source ranges of a pairwise kernel
int range_lo(int i0, int ni, int j0, int nj) { return std::min(ni > 0 ? i0 : j0, nj > 0 ? j0 : i0); }
int range_hi(int i0, int ni, int j0, int nj) { return std::max(i0 + ni, j0 + nj); }

}  // namespace

bool flyby_cm_velocity = false;
Softening g_softening{};

PairVelocities pair_velocities(Particles& p, int lo, int hi) {
#ifdef ENABLE_COLLISIONAL
    // FLYBY_CM_EPS x |E0|: the tidal-sampling step applies with either velocity choice. With component velocities
    // the slow particle's kicks sample the subsystem's orbit just the same (200k, 10 % binaries, seed 7: a 29+29
    // Msun BH binary at 55 AU and a passing star, |dE/E| 1.2e-8 over four steps)
    const double tol = g_collisional.flyby_cm_eps * g_collisional.e_ref;
    if (p.collisional && (flyby_cm_velocity || tol > 0.0)) {
        // device buffers, host twins in a host subtree (host_exec.h)
        static DualBuf<double> bx("cm_vx"), by("cm_vy"), bz("cm_vz"), bk("cm_k"), bf("cm_kf");
        static bool hook = (Kokkos::push_finalize_hook([] { for (auto* b : {&bx, &by, &bz, &bk, &bf}) b->release(); }), true);
        (void)hook;
        const int cap = std::max(p.N, hi);
        Kokkos::View<double*> cx, cy, cz;
        if (flyby_cm_velocity) { cx = bx.get(cap); cy = by.get(cap); cz = bz.get(cap); }
        Kokkos::View<double*> ck = bk.get(cap), cf = bf.get(cap);
        g_subsystem_mgr.fill_cm_velocity(p, std::max(lo, 0), std::max(p.N, hi), cx, cy, cz, ck, cf, tol,
                                         g_collisional.tidal_step_res, flyby_cm_velocity);
        double* k = tol > 0.0 ? ck.data() : nullptr;
        double* kf = tol > 0.0 ? cf.data() : nullptr;
        if (!flyby_cm_velocity) return {p.vx.data(), p.vy.data(), p.vz.data(), k, kf};
        return {cx.data(), cy.data(), cz.data(), k, kf};
    }
#else
    (void)lo; (void)hi;
#endif
    return {p.vx.data(), p.vy.data(), p.vz.data(), nullptr, nullptr};
}
int tree_dt_min_n = 0;
int tree_ngb_min_n = 0;
int tree_dt_cpu_max = 0;
double tree_dt_vc_fac = 30.0;

// ==========================================================================
// Exact tree searches for time steps and neighbours (dt_tree.h). TREE_DT_MIN_N: device tree for source sets of at
// least this many particles; TREE_DT_CPU_MAX: host-thread tree for source sets up to this size, where the host can
// read device memory (host builds, APUs). 0 = off (default). NBODY_CHECK_TREE_DT=1 runs the O(N^2) kernel after
// every tree search and aborts on any bitwise difference in dt, the partner-free accelerations or the neighbour pairs.
// ==========================================================================
namespace {
using DevExec = Kokkos::DefaultExecutionSpace;
using HostExec = Kokkos::DefaultHostExecutionSpace;
enum class TreeMode { None, Device, Host };

TreeMode tree_mode(int nj, int min_n = tree_dt_min_n) {
    if (nj < 2 || host_exec()) return TreeMode::None;
    if constexpr (kHostAccessibleDevice) {
        if (tree_dt_cpu_max > 0 && nj <= tree_dt_cpu_max) return TreeMode::Host;
    }
    if (min_n > 0 && nj >= min_n) return TreeMode::Device;
    return TreeMode::None;
}

bool check_dt_f32() {
    static const bool v = std::getenv("NBODY_CHECK_DT_FP32") && std::atoi(std::getenv("NBODY_CHECK_DT_FP32")) != 0;
    return v;
}
struct DtF32Checked {
    long long n = 0;
    void operator++(int) { n++; }
    ~DtF32Checked() {
        if (n) { std::printf("DT_FP32 CHECK: %lld time-step kernels identical to fp64\n", n); std::fflush(stdout); }
    }
} g_dt_f32_checked;

bool check_tree() {
    static const bool v = std::getenv("NBODY_CHECK_TREE_DT") && std::atoi(std::getenv("NBODY_CHECK_TREE_DT")) != 0;
    return v;
}

struct TreeStats {
    long long dt_calls = 0, dt_sinks = 0, dt_pairs = 0, dt_n2_pairs = 0, ngb_calls = 0, ngb_pairs = 0, ngb_regrows = 0, checked = 0;
    ~TreeStats() {
        if (dt_calls + ngb_calls == 0) return;
        std::printf("TREE_DT: dt calls=%lld sinks=%lld pairs=%lld (N^2 %lld) ngb calls=%lld pairs=%lld regrows=%lld checked=%lld\n",
                    dt_calls, dt_sinks, dt_pairs, dt_n2_pairs, ngb_calls, ngb_pairs, ngb_regrows, checked);
        std::fflush(stdout);
    }
} g_tree_stats;

template <class Exec>
struct TreePair {
    dtt::PointTree<Exec> pos, vel;
    dtt::TidalTrees<Exec> tid;
    dtt::HashCellList<Exec> ngb_hcl;
};
template <class Exec>
TreePair<Exec>& trees() {
    static TreePair<Exec>* t = nullptr;
    if (!t) {
        t = new TreePair<Exec>();
        Kokkos::push_finalize_hook([] { delete t; t = nullptr; });
    }
    return *t;
}

// Minimum pair step of the sinks over the sources into dt_adapt (sink i), on Exec
template <class Exec>
void tree_min_dt_on(Particles& p, int i0, int ni, int j0, int nj, const PairVel& cv, const int* sid, double G,
                    double soft2, double eta_ff, double eta_fb) {
    auto& T = trees<Exec>();
    const double *X = p.x.data(), *Y = p.y.data(), *Z = p.z.data(), *M = p.mass.data();
    ScratchArena* arena = nullptr;
    if constexpr (std::is_same_v<Exec, DevExec>) {
        arena = &ScratchArena::global();
        arena->begin("dt_tree");
    }
    T.pos.build(j0, nj, X, Y, Z, cv.x.ptr, cv.y.ptr, cv.z.ptr, M, false, true, nullptr, nullptr, sid, arena);
    T.vel.build(j0, nj, X, Y, Z, cv.x.ptr, cv.y.ptr, cv.z.ptr, M, true, false, nullptr, nullptr, sid, arena);
    T.tid.invalidate();
    dtt::DtParams prm{G, soft2, eta_ff, eta_fb, tree_dt_vc_fac, cv.k.ptr, cv.kf.ptr};
    long long np = 0;
    dtt::min_pair_dt(T.pos, T.vel, i0, ni, X, Y, Z, cv.x.ptr, cv.y.ptr, cv.z.ptr, M, sid, p.dt_adapt.data(), prm, &np, nullptr, &T.tid, arena);
    g_tree_stats.dt_pairs += np;
    if constexpr (std::is_same_v<Exec, DevExec>) {
        T.pos.release();
        T.vel.release();
        T.tid.release();
        arena->end("dt_tree");
    }
}

void tree_min_dt(TreeMode mode, Particles& p, int i0, int ni, int j0, int nj, const PairVel& cv, const int* sid,
                 double G, double soft2, double eta_ff, double eta_fb) {
    g_tree_stats.dt_calls++;
    g_tree_stats.dt_sinks += ni;
    g_tree_stats.dt_n2_pairs += (long long)ni * nj;
    if (mode == TreeMode::Host) {
        Kokkos::fence("forces.cpp:145");
        tree_min_dt_on<HostExec>(p, i0, ni, j0, nj, cv, sid, G, soft2, eta_ff, eta_fb);
    } else {
        tree_min_dt_on<DevExec>(p, i0, ni, j0, nj, cv, sid, G, soft2, eta_ff, eta_fb);
    }
}

std::vector<double> host_range(const Kokkos::View<double*>& v, int i0, int n) {
    std::vector<double> out(n);
    auto h = host_copy(Kokkos::subview(v, Kokkos::make_pair(i0, i0 + n)));
    std::memcpy(out.data(), h.data(), n * sizeof(double));
    return out;
}

void compare_or_abort(const char* what, const std::vector<double>& a, const std::vector<double>& b, int i0) {
    int bad = 0;
    for (size_t k = 0; k < a.size(); k++) {
        if (std::memcmp(&a[k], &b[k], sizeof(double)) != 0) {
            if (bad < 10) std::fprintf(stderr, "TREE_DT CHECK: %s differs at particle %d: tree %.17g N^2 %.17g\n", what,
                                       i0 + (int)k, a[k], b[k]);
            bad++;
        }
    }
    if (bad) {
        std::fprintf(stderr, "TREE_DT CHECK FAILED: %d of %zu values of %s differ\n", bad, a.size(), what);
        std::fflush(stderr);
        std::abort();
    }
}
}  // namespace

// ==========================================================================
// Accelerations and adaptive time steps of all particles
// ==========================================================================
template <bool COLL>
static void acc_dt_range(Particles& p, int i0, int ni, int j0, int nj, double G, double soft2, double eta) {
    Etas e = etas(eta);
    PairVel cv = pair_vel(p, COLL, range_lo(i0, ni, j0, nj), range_hi(i0, ni, j0, nj));
    // component fly-by velocities (cv = v): without the second staged velocity copy (CV = false), as in DtK
    auto run = [&](auto cv_tag) {
        constexpr bool CV = decltype(cv_tag)::value;
        AccDtK<COLL, true, CV> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.vx.data()}, {p.vy.data()},
                                 {p.vz.data()}, {p.ax.data()}, {p.ay.data()}, {p.az.data()}, {p.dt_adapt.data()},
                                 cv.x, cv.y, cv.z, cv.k, cv.kf, sid_ptr(p, COLL), G, soft2, e.ff, e.fb, e.jerk, e.va};
        run_n2("acc_dt", i0, ni, j0, nj, k);
    };
    if (COLL && cv.x.ptr != p.vx.data()) run(std::true_type{});
    else run(std::false_type{});
}

void acceleration_and_timestep_range(Particles& p, int i0, int ni, int j0, int nj, double G, double soft2,
                                     double eta) {
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) { acc_dt_range<true>(p, i0, ni, j0, nj, G, soft2, eta); return; }
#endif
    if (g_softening.spline && soft2 > 0.0) {
        const Softening soft = g_softening;
        const Etas e = etas(eta);
        auto px = p.x, py = p.y, pz = p.z, pm = p.mass;
        auto pvx = p.vx, pvy = p.vy, pvz = p.vz;
        auto pax = p.ax, pay = p.ay, paz = p.az, pdt = p.dt_adapt;
        Kokkos::parallel_for("acc_dt_spline", ni, KOKKOS_LAMBDA(int ii) {
            const int i = i0 + ii;
            const double xi = px(i), yi = py(i), zi = pz(i), mi = pm(i);
            const double vxi = pvx(i), vyi = pvy(i), vzi = pvz(i);
            double ax = 0, ay = 0, az = 0, cx = 0, cy = 0, cz = 0, dt_min = 1e30;
            for (int jj = 0; jj < nj; jj++) {
                const int j = j0 + jj;
                if (j == i) continue;
                const double dx = px(j) - xi, dy = py(j) - yi, dz = pz(j) - zi;
                const double r2 = dx * dx + dy * dy + dz * dz;
                double g = 0, k = 0;
                soft.spline_gk(r2, g, k);
                const double f = G * pm(j) * g;
                kahan_add(ax, cx, f * dx);
                kahan_add(ay, cy, f * dy);
                kahan_add(az, cz, f * dz);
                const double r2_eff = r2 + 0.25 * soft.h * soft.h;
                double t_ff, t_fb;
                symmetrized_timestep(r2_eff, fast_rsqrt(r2_eff), dx, dy, dz,
                                     pvx(j) - vxi, pvy(j) - vyi, pvz(j) - vzi,
                                     G, mi + pm(j), e.ff, e.fb, t_ff, t_fb);
                dt_min = Kokkos::fmin(dt_min, Kokkos::fmin(e.ff * t_ff, e.fb * t_fb));
            }
            pax(i) = ax; pay(i) = ay; paz(i) = az;
            const double v2 = vxi * vxi + vyi * vyi + vzi * vzi;
            const double a2 = ax * ax + ay * ay + az * az;
            if (a2 > 0.0 && e.va > 0.0) {
                const double dt_va = e.va * Kokkos::sqrt((v2 + EPS) / a2);
                dt_min = Kokkos::fmin(dt_min, dt_va);
            }
            pdt(i) = dt_min;
        });
        return;
    }
    acc_dt_range<false>(p, i0, ni, j0, nj, G, soft2, eta);
}

void compute_acceleration_and_timestep(Particles& p, double G, double soft2, double eta) {
    acceleration_and_timestep_range(p, 0, p.N, 0, p.N, G, soft2, eta);
}

// ==========================================================================
// Accelerations of sinks [i0, i0+ni) from sources [j0, j0+nj)
// ==========================================================================
template <bool COLL>
static void force_range(Particles& p, int i0, int ni, int j0, int nj, double G, double soft2) {
    ForceK<COLL> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.ax.data()}, {p.ay.data()},
                   {p.az.data()}, sid_ptr(p, COLL), G, soft2};
    run_n2("force", i0, ni, j0, nj, k);
}

void acceleration_range(Particles& p, int i0, int ni, int j0, int nj, double G, double soft2) {
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) { force_range<true>(p, i0, ni, j0, nj, G, soft2); return; }
#endif
    if (g_softening.spline && soft2 > 0.0) {
        const Softening soft = g_softening;
        auto px = p.x, py = p.y, pz = p.z, pm = p.mass;
        auto pax = p.ax, pay = p.ay, paz = p.az;
        Kokkos::parallel_for("force_spline", ni, KOKKOS_LAMBDA(int ii) {
            const int i = i0 + ii;
            const double xi = px(i), yi = py(i), zi = pz(i);
            double ax = 0, ay = 0, az = 0, cx = 0, cy = 0, cz = 0;
            for (int jj = 0; jj < nj; jj++) {
                const int j = j0 + jj;
                if (j == i) continue;
                const double dx = px(j) - xi, dy = py(j) - yi, dz = pz(j) - zi;
                double g = 0, k = 0;
                soft.spline_gk(dx * dx + dy * dy + dz * dz, g, k);
                const double f = G * pm(j) * g;
                kahan_add(ax, cx, f * dx);
                kahan_add(ay, cy, f * dy);
                kahan_add(az, cz, f * dz);
            }
            pax(i) = ax; pay(i) = ay; paz(i) = az;
        });
        return;
    }
    force_range<false>(p, i0, ni, j0, nj, G, soft2);
}

void self_acceleration(Particles& p, int start, int count, double G, double soft2) {
    acceleration_range(p, start, count, start, count, G, soft2);
}


// An empty group gives the other one zero acceleration, which callers kick with
void cross_acceleration(Particles& p, int a_start, int a_count, int b_start, int b_count, double G, double soft2) {
    acceleration_range(p, a_start, a_count, b_start, b_count, G, soft2);
    acceleration_range(p, b_start, b_count, a_start, a_count, G, soft2);
}

// ==========================================================================
// Gradient correction of sinks [i0, i0+ni) from sources [j0, j0+nj), from acceleration snapshots
// ==========================================================================
template <bool COLL>
static void grad_range(Particles& p, int i0, int ni, int j0, int nj, const GradSnapshot& si,
                       const GradSnapshot& sj, double G, double soft2, double dt, bool write_gmag) {
    RawView gm{nullptr};
#ifdef ENABLE_COLLISIONAL
    if (COLL && write_gmag) gm = RawView{p.grad_mag.data()};
#else
    (void)write_gmag;
#endif
    GradK<COLL> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.ax.data()}, {p.ay.data()},
                  {p.az.data()}, {si.x}, {si.y}, {si.z}, {sj.x}, {sj.y}, {sj.z}, si.offset, sj.offset, gm,
                  sid_ptr(p, COLL), G * dt * dt * GRAD_COEFF, soft2, 1.0 / (dt * dt)};
    run_n2("grad", i0, ni, j0, nj, k);
}

#ifdef ENABLE_COLLISIONAL
void gradient_magnitude_range(Particles& p, int i0, int ni, int j0, int nj, double G, double soft2) {
    if (ni <= 0 || nj <= 0) return;
    GradMagK<true> k;
    static_cast<GradK<true>&>(k) = GradK<true>{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.ax.data()},
        {p.ay.data()}, {p.az.data()}, {p.ax.data()}, {p.ay.data()}, {p.az.data()}, {p.ax.data()}, {p.ay.data()},
        {p.az.data()}, 0, 0, {p.grad_mag.data()}, sid_ptr(p, true), G * GRAD_COEFF, soft2, 1.0};
    run_n2("grad_mag", i0, ni, j0, nj, k);
}
#endif

void gradient_correction_range(Particles& p, int i0, int ni, int j0, int nj, const GradSnapshot& si,
                               const GradSnapshot& sj, double G, double soft2, double dt, bool write_gmag) {
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) { grad_range<true>(p, i0, ni, j0, nj, si, sj, G, soft2, dt, write_gmag); return; }
#endif
    if (g_softening.spline && soft2 > 0.0) {
        const Softening soft = g_softening;
        const double coeff = G * dt * dt * GRAD_COEFF;
        auto px = p.x, py = p.y, pz = p.z, pm = p.mass;
        auto pax = p.ax, pay = p.ay, paz = p.az;
        RawView isx{si.x}, isy{si.y}, isz{si.z}, jsx{sj.x}, jsy{sj.y}, jsz{sj.z};
        const int ioff = si.offset, joff = sj.offset;
        Kokkos::parallel_for("grad_spline", ni, KOKKOS_LAMBDA(int ii) {
            const int i = i0 + ii;
            const double xi = px(i), yi = py(i), zi = pz(i);
            const double axi = isx(i - ioff), ayi = isy(i - ioff), azi = isz(i - ioff);
            double sx = 0, sy = 0, sz = 0, cx = 0, cy = 0, cz = 0;
            for (int jj = 0; jj < nj; jj++) {
                const int j = j0 + jj;
                if (j == i) continue;
                const double dx = px(j) - xi, dy = py(j) - yi, dz = pz(j) - zi;
                const double dax = jsx(j - joff) - axi, day = jsy(j - joff) - ayi, daz = jsz(j - joff) - azi;
                double g = 0, k = 0;
                soft.spline_gk(dx * dx + dy * dy + dz * dz, g, k);
                const double c = coeff * pm(j);
                const double rda = dx * dax + dy * day + dz * daz;
                kahan_add(sx, cx, c * (g * dax + k * rda * dx));
                kahan_add(sy, cy, c * (g * day + k * rda * dy));
                kahan_add(sz, cz, c * (g * daz + k * rda * dz));
            }
            pax(i) = axi + sx; pay(i) = ayi + sy; paz(i) = azi + sz;
        });
        return;
    }
    grad_range<false>(p, i0, ni, j0, nj, si, sj, G, soft2, dt, write_gmag);
}

// Copy ax, ay, az of [start, start+count) into three scratch arrays (index ii = i - start)
static GradSnapshot snapshot_acc(Particles& p, int start, int count, Kokkos::View<double*> sx,
                                 Kokkos::View<double*> sy, Kokkos::View<double*> sz) {
    RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()};
    RawView ox{sx.data()}, oy{sy.data()}, oz{sz.data()};
    xfor("snap_acc", count, KOKKOS_LAMBDA(int ii) {
        ox(ii) = ax(start + ii); oy(ii) = ay(start + ii); oz(ii) = az(start + ii);
    });
    return {sx.data(), sy.data(), sz.data(), start};
}

void self_gradient_correction(Particles& p, int start, int count, double G, double soft2, double dt) {
    if (count <= 0) return;
    GradSnapshot s = snapshot_acc(p, start, count, p.scratch1, p.scratch2, p.scratch3);
    gradient_correction_range(p, start, count, start, count, s, s, G, soft2, dt, true);
}

void cross_gradient_correction(Particles& p, int a_start, int a_count, int b_start, int b_count,
                               double G, double soft2, double dt) {
    GradSnapshot sa = snapshot_acc(p, a_start, a_count, p.scratch1, p.scratch2, p.scratch3);
    GradSnapshot sb = snapshot_acc(p, b_start, b_count, p.scratch4, p.scratch5, p.scratch6);
    gradient_correction_range(p, a_start, a_count, b_start, b_count, sa, sb, G, soft2, dt, true);
    gradient_correction_range(p, b_start, b_count, a_start, a_count, sb, sa, G, soft2, dt, true);
}

// ==========================================================================
// Adaptive time steps of sinks [i0, i0+ni) from the subset [j0, j0+nj) (HHS recursion)
// ==========================================================================
template <bool COLL>
static void dt_range(Particles& p, int i0, int ni, int j0, int nj, double G, double soft2, double eta) {
    Etas e = etas(eta);
    PairVel cv = pair_vel(p, COLL, range_lo(i0, ni, j0, nj), range_hi(i0, ni, j0, nj));
    // O(N^2) time-step kernel; with component fly-by velocities (cv = v) without the second staged velocity copy
    // F32: with the single-precision pre-rejects (pair_dt_reject_f32, device code)
    // DtMixK (mixed precision) for the production variant: collisional, component velocities, no jerk, unsoftened
    const bool mix = COLL && e.jerk <= 0.0 && soft2 == 0.0;
    auto run_dtk_f = [&](const char* name, auto f32_tag) {
        constexpr bool F32 = decltype(f32_tag)::value;
        if (mix && cv.x.ptr == p.vx.data()) {
            DtMixK<false> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.vx.data()}, {p.vy.data()},
                    {p.vz.data()}, {p.ax.data()}, {p.ay.data()}, {p.az.data()}, {p.dt_adapt.data()}, cv.k, cv.kf,
                    sid_ptr(p, COLL), (float)G, (float)e.ff, (float)e.fb};
            run_n2(name, i0, ni, j0, nj, k);
        } else if (!COLL || cv.x.ptr == p.vx.data()) {
            DtK<COLL, false, false, F32> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.vx.data()}, {p.vy.data()},
                    {p.vz.data()}, {p.ax.data()}, {p.ay.data()}, {p.az.data()}, {p.dt_adapt.data()},
                    cv.x, cv.y, cv.z, cv.k, cv.kf, sid_ptr(p, COLL), G, soft2, e.ff, e.fb, COLL ? e.jerk : 0.0};
            run_n2(name, i0, ni, j0, nj, k);
        } else {
            DtK<COLL, false, true, F32> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.vx.data()}, {p.vy.data()},
                    {p.vz.data()}, {p.ax.data()}, {p.ay.data()}, {p.az.data()}, {p.dt_adapt.data()},
                    cv.x, cv.y, cv.z, cv.k, cv.kf, sid_ptr(p, COLL), G, soft2, e.ff, e.fb, COLL ? e.jerk : 0.0};
            run_n2(name, i0, ni, j0, nj, k);
        }
    };
    // NBODY_CHECK_DT_FP32=1: rerun without the pre-rejects and abort on any bitwise difference in dt, ax, ay, az
    auto run_dtk = [&](const char* name) {
        run_dtk_f(name, std::true_type{});
        if (!check_dt_f32()) return;
        Kokkos::fence();
        std::vector<double> fdt = host_range(p.dt_adapt, i0, ni), fax, fay, faz;
        if (COLL) { fax = host_range(p.ax, i0, ni); fay = host_range(p.ay, i0, ni); faz = host_range(p.az, i0, ni); }
        run_dtk_f(name, std::false_type{});
        Kokkos::fence();
        compare_or_abort("dt (fp32 pre-reject)", fdt, host_range(p.dt_adapt, i0, ni), i0);
        if (COLL) {
            compare_or_abort("ax (fp32 pre-reject)", fax, host_range(p.ax, i0, ni), i0);
            compare_or_abort("ay (fp32 pre-reject)", fay, host_range(p.ay, i0, ni), i0);
            compare_or_abort("az (fp32 pre-reject)", faz, host_range(p.az, i0, ni), i0);
        }
        g_dt_f32_checked++;
    };
    // The tree bounds cover the ff/fb pair steps and the FLYBY_CM_EPS tidal-sampling step (cv.k, dt_tree.h)
    const TreeMode mode = tree_mode(nj);
    if ( mode != TreeMode::None ) {
        // minimum over the pair steps from the tree into dt_adapt; collisional mode then accumulates the partner-free
        // acceleration and jerk over all sources (O(N^2), identical sums) and applies the jerk criterion as DtK does
        tree_min_dt(mode, p, i0, ni, j0, nj, cv, sid_ptr(p, COLL), G, soft2, e.ff, e.fb);
        if (COLL && mix) {
            DtMixK<true> ks{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.vx.data()}, {p.vy.data()},
                    {p.vz.data()}, {p.ax.data()}, {p.ay.data()}, {p.az.data()}, {p.dt_adapt.data()}, cv.k, cv.kf,
                    sid_ptr(p, COLL), (float)G, (float)e.ff, (float)e.fb};
            run_n2("dt_sums", i0, ni, j0, nj, ks);
        } else if (COLL) {   // sums only: the pair-step velocities are not read (CV = false)
            DtK<COLL, true, false> ks{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.vx.data()}, {p.vy.data()},
                               {p.vz.data()}, {p.ax.data()}, {p.ay.data()}, {p.az.data()}, {p.dt_adapt.data()},
                               cv.x, cv.y, cv.z, cv.k, cv.kf, sid_ptr(p, COLL), G, soft2, e.ff, e.fb, COLL ? e.jerk : 0.0};
            run_n2("dt_sums", i0, ni, j0, nj, ks);
        }
        if (!check_tree()) return;
        Kokkos::fence("forces.cpp:300");
        std::vector<double> tdt = host_range(p.dt_adapt, i0, ni), tax, tay, taz;
        if (COLL) { tax = host_range(p.ax, i0, ni); tay = host_range(p.ay, i0, ni); taz = host_range(p.az, i0, ni); }
        run_dtk("dt_subset");
        Kokkos::fence("forces.cpp:dt_subset");
        compare_or_abort("dt", tdt, host_range(p.dt_adapt, i0, ni), i0);
        if (COLL) {
            compare_or_abort("ax", tax, host_range(p.ax, i0, ni), i0);
            compare_or_abort("ay", tay, host_range(p.ay, i0, ni), i0);
            compare_or_abort("az", taz, host_range(p.az, i0, ni), i0);
        }
        g_tree_stats.checked++;
        return;
    }
    run_dtk("dt_subset");
}

void timestep_range(Particles& p, int i0, int ni, int j0, int nj, double G, double soft2, double eta) {
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) { dt_range<true>(p, i0, ni, j0, nj, G, soft2, eta); return; }
#endif
    dt_range<false>(p, i0, ni, j0, nj, G, soft2, eta);
}

bool compute_timestep_min_only(Particles& p, int start, int count, double G, double soft2, double eta,
                               int sink_i0, int sink_ni, bool allow_jerk) {
    if (count <= 1) return true;
    const int s0 = sink_i0 < 0 ? start : sink_i0;
    const int sc = sink_i0 < 0 ? count : std::max(0, sink_ni);
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        Etas e = etas(eta);
        if ((!allow_jerk && e.jerk > 0.0) || check_tree()) return false;
        const TreeMode mode = tree_mode(count, std::min(tree_dt_min_n > 0 ? tree_dt_min_n : 2048, 2048));
        if (mode == TreeMode::None) return false;
        if (sc > 0) {
            PairVel cv = pair_vel(p, true, start, start + count);
            tree_min_dt(mode, p, s0, sc, start, count, cv, sid_ptr(p, true), G, soft2, e.ff, e.fb);
        }
        return true;
    }
#endif
    Etas e = etas(eta);
    if (check_tree()) return false;
    const TreeMode mode = tree_mode(count, std::min(tree_dt_min_n > 0 ? tree_dt_min_n : 2048, 2048));
    if (mode == TreeMode::None) return false;
    if (sc > 0) {
        PairVel cv = pair_vel(p, false, start, start + count);
        tree_min_dt(mode, p, s0, sc, start, count, cv, nullptr, G, soft2, e.ff, e.fb);
    }
    return true;
}

void compute_timestep_subset(Particles& p, int start, int count, double G, double soft2, double eta) {
    if (count <= 1) return;  // no pairs
    timestep_range(p, start, count, start, count, G, soft2, eta);
}

// ==========================================================================
// Standalone neighbor search (Rantala et al. 2023, Section 3.5)
// Lightweight N² tiled kernel that detects neighbor pairs without computing
// forces or timesteps. Called once per HHS level BEFORE subsystem detection
// and timestep computation.
// No subsystem exclusion — every pair is checked fresh.
// ==========================================================================
#ifdef ENABLE_COLLISIONAL
static void neighbor_search_kernel(Particles& p, int start, int count, double G, double r_ngb, double r_ngb_max,
                                   double pivot_dt, bool allow_tree = true) {
    auto& mgr = g_subsystem_mgr;
    const TreeMode mode = allow_tree ? tree_mode(count, tree_ngb_min_n) : TreeMode::None;
    if ( mode != TreeMode::None ) {
        dtt::NgbOut o{mgr.ngb_pair_i.data(), mgr.ngb_pair_j.data(), mgr.ngb_pair_bound.data(), mgr.ngb_count.data(),
                      mgr.ngb_pair_a.data(), mgr.ngb_pair_e.data(), mgr.ngb_pair_E.data(), mgr.max_ngb_pairs};
        const double *X = p.x.data(), *Y = p.y.data(), *Z = p.z.data(), *VX = p.vx.data(), *VY = p.vy.data(),
                     *VZ = p.vz.data(), *M = p.mass.data();
        if (mode == TreeMode::Host) {
            if (!host_exec()) Kokkos::fence("forces.cpp:353");
            auto& T = trees<HostExec>();
            T.ngb_hcl.build(start, count, r_ngb_max, X, Y, Z, VX, VY, VZ, M,
                            r_ngb, pivot_dt, g_collisional.ngb_inv_mref, g_collisional.r_ngb_wide);
            dtt::ngb_pairs_hash_cell_list(T.ngb_hcl, G, r_ngb, r_ngb_max * r_ngb_max, pivot_dt, o,
                                          g_collisional.ngb_inv_mref, g_collisional.r_ngb_wide);
        } else {
            auto& T = trees<DevExec>();
            ScratchArena::ScopedGuard guard(ScratchArena::global(), "ngb_hcl");
            T.ngb_hcl.build(start, count, r_ngb_max, X, Y, Z, VX, VY, VZ, M,
                            r_ngb, pivot_dt, g_collisional.ngb_inv_mref, g_collisional.r_ngb_wide,
                            &ScratchArena::global());
            dtt::ngb_pairs_hash_cell_list(T.ngb_hcl, G, r_ngb, r_ngb_max * r_ngb_max, pivot_dt, o,
                                          g_collisional.ngb_inv_mref, g_collisional.r_ngb_wide);
            T.ngb_hcl.release();
        }
        if (!host_exec()) Kokkos::fence("forces.cpp:362");
        return;
    }
    NgbK k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.vx.data()}, {p.vy.data()}, {p.vz.data()},
           mgr.ngb_pair_i.data(), mgr.ngb_pair_j.data(), mgr.ngb_pair_bound.data(), mgr.ngb_count.data(),
           mgr.ngb_pair_a.data(), mgr.ngb_pair_e.data(), mgr.ngb_pair_E.data(), mgr.max_ngb_pairs,
           G, r_ngb, r_ngb_max * r_ngb_max, pivot_dt, g_collisional.ngb_inv_mref, g_collisional.r_ngb_wide};
    run_n2("ngb_search", start, count, start, count, k);
    lean_fence("forces.cpp:370");
}

// NBODY_CHECK_TREE_DT: the pairs found by the tree (sorted, with their a, e, E and bound flag) must equal the O(N^2)
// kernel's bitwise; the N^2 result stays in the buffers
static void check_ngb_against_n2(Particles& p, int start, int count, double G, double r_ngb, double r_ngb_max,
                                 double pivot_dt) {
    auto& mgr = g_subsystem_mgr;
    struct Row { int i, j, b; double a, e, E; };
    auto rows = [&]() {
        int n = 0;
        dcopy(n, Kokkos::subview(mgr.ngb_count, 0));
        n = std::min(n, mgr.max_ngb_pairs);
        auto cp = [&](auto v) {
            return host_copy(Kokkos::subview(v, Kokkos::make_pair(0, n)));
        };
        auto hi = cp(mgr.ngb_pair_i), hj = cp(mgr.ngb_pair_j), hb = cp(mgr.ngb_pair_bound);
        auto ha = cp(mgr.ngb_pair_a), he = cp(mgr.ngb_pair_e), hE = cp(mgr.ngb_pair_E);
        std::vector<Row> r(n);
        for (int k = 0; k < n; k++) r[k] = {hi(k), hj(k), hb(k), ha(k), he(k), hE(k)};
        std::sort(r.begin(), r.end(), [](const Row& x, const Row& y) { return x.i != y.i ? x.i < y.i : x.j < y.j; });
        return r;
    };
    int n_before = 0;
    dcopy(n_before, Kokkos::subview(mgr.ngb_count, 0));
    std::vector<Row> tree_rows = rows();
    // the HHS call sites reset the counter before the search, so the buffer holds this search's pairs only
    mgr.reset_ngb_count();
    neighbor_search_kernel(p, start, count, G, r_ngb, r_ngb_max, pivot_dt, false);
    int n_after = 0;
    dcopy(n_after, Kokkos::subview(mgr.ngb_count, 0));
    std::vector<Row> n2_rows = rows();
    bool ok = n_before == n_after && tree_rows.size() == n2_rows.size();
    for (size_t k = 0; ok && k < tree_rows.size(); k++) {
        const Row &a = tree_rows[k], &b = n2_rows[k];
        ok = a.i == b.i && a.j == b.j && a.b == b.b && std::memcmp(&a.a, &b.a, sizeof(double)) == 0 &&
             std::memcmp(&a.e, &b.e, sizeof(double)) == 0 && std::memcmp(&a.E, &b.E, sizeof(double)) == 0;
        if (!ok) std::fprintf(stderr, "TREE_DT CHECK: neighbour pair %zu differs: tree (%d,%d) N^2 (%d,%d)\n", k, a.i, a.j,
                              b.i, b.j);
    }
    if (!ok) {
        std::fprintf(stderr, "TREE_DT CHECK FAILED: neighbour pairs tree %d (%zu stored) vs N^2 %d (%zu stored)\n",
                     n_before, tree_rows.size(), n_after, n2_rows.size());
        std::fflush(stderr);
        std::abort();
    }
    g_tree_stats.ngb_pairs += n_after;
    g_tree_stats.checked++;
}

void neighbor_search_subset(Particles& p, int start, int count,
                            double G, double r_ngb, double r_ngb_max,
                            double pivot_dt) {
    if (count <= 1) return;
    // Pre-size ngb pair capacity to avoid initial overflow + full re-run at N >= 1e5..1e6!
    if (g_subsystem_mgr.max_ngb_pairs < count + 1024) {
        g_subsystem_mgr.allocate_ngb_buffers(std::max(1000, count * 3 / 2 + 1024));
        g_subsystem_mgr.reset_ngb_count();
    }
    if (tree_mode(count, tree_ngb_min_n) != TreeMode::None) g_tree_stats.ngb_calls++;   // once per search (a buffer overflow repeats it)
    neighbor_search_kernel(p, start, count, G, r_ngb, r_ngb_max, pivot_dt);
    // The kernel counts every pair but stores only max_ngb_pairs: an overflow would silently drop pairs
    // (binaries left undetected are then integrated orbit by orbit by the FSI). Grow and search again.
    int n_found = 0;
    dcopy(n_found, Kokkos::subview(g_subsystem_mgr.ngb_count, 0));
    if (n_found > g_subsystem_mgr.max_ngb_pairs) {
        g_tree_stats.ngb_regrows++;
        g_subsystem_mgr.step_ngb_regrows++;
        g_subsystem_mgr.allocate_ngb_buffers(2 * n_found);
        g_subsystem_mgr.reset_ngb_count();
        neighbor_search_kernel(p, start, count, G, r_ngb, r_ngb_max, pivot_dt);
        dcopy(n_found, Kokkos::subview(g_subsystem_mgr.ngb_count, 0));
    }
    g_subsystem_mgr.ngb_count_host = n_found;   // detect_from_pairs reads it instead of copying the count again
    if (check_tree() && tree_mode(count, tree_ngb_min_n) != TreeMode::None)
        check_ngb_against_n2(p, start, count, G, r_ngb, r_ngb_max, pivot_dt);
}
#else
void neighbor_search_subset(Particles&, int, int, double, double, double, double) {}
#endif


// ==========================================================================
// HHS with connected components (HHS_CC)
// ==========================================================================
namespace {
Kokkos::View<int*>& cc_buf(int k) {   // 0: edge i, 1: edge j, 2: counter
    static Kokkos::View<int*> b[3] = {Kokkos::View<int*>("cc_ei", 0), Kokkos::View<int*>("cc_ej", 0), Kokkos::View<int*>("cc_cnt", 1)};
    static bool hook = (Kokkos::push_finalize_hook([] { for (auto& v : b) v = Kokkos::View<int*>(); }), true);
    (void)hook;
    return b[k];
}
}  // namespace

static bool collect_fast_pair_edges(Particles& p, int start, int count, double pivot, double G, double soft2,
                                    double eta, std::vector<std::pair<int, int>>& edges_out, int max_edges) {
    edges_out.clear();
    if (count < 2) return true;
    const int cap = max_edges > 0 ? max_edges : (16 * count + 1024);
    Etas e = etas(eta);
    PairVel cv = pair_vel(p, p.collisional, start, start + count);
    const int* sid = sid_ptr(p, p.collisional);
    if (host_exec()) {
        std::vector<double> h_dmin(count);
        std::vector<int> h_ei(cap), h_ej(cap);
        int h_cnt = 0;
        PairMinK pm{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, cv.x, cv.y, cv.z, cv.k, cv.kf,
                    {h_dmin.data()}, start, sid, G, soft2, e.ff, e.fb};
        run_n2("cc_pair_min_host", start, count, start, count, pm);
        auto launch_h = [&](auto coll_tag) {
            constexpr bool COLL = decltype(coll_tag)::value;
            EdgeK<COLL> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, cv.x, cv.y, cv.z, cv.k, cv.kf,
                          sid_ptr(p, COLL), h_ei.data(), h_ej.data(), &h_cnt, cap,
                          G, soft2, e.ff, e.fb, pivot, {h_dmin.data()}, start};
            run_n2("cc_edges_host", start, count, start, count, k);
        };
#ifdef ENABLE_COLLISIONAL
        if (p.collisional) launch_h(std::true_type{}); else
#endif
        launch_h(std::false_type{});
        if (h_cnt > cap) return false;
        edges_out.reserve((size_t)h_cnt + 16);
        for (int k = 0; k < h_cnt; k++) {
            int a = h_ei[k] - start, b = h_ej[k] - start;
            if (a > b) std::swap(a, b);
            if (a >= 0 && b < count && a != b) edges_out.push_back({a, b});
        }
        return true;
    }
    if ((int)cc_buf(0).extent(0) < cap) { Kokkos::realloc(cc_buf(0), cap); Kokkos::realloc(cc_buf(1), cap); }
    if (cc_buf(2).extent(0) < 1) Kokkos::realloc(cc_buf(2), 1);
    dcopy(cc_buf(2), 0);
    static Kokkos::View<double*> dmin("cc_dmin", 0);
    static bool hook = (Kokkos::push_finalize_hook([] { dmin = Kokkos::View<double*>(); }), true);
    (void)hook;
    if ((int)dmin.extent(0) < count) Kokkos::realloc(dmin, count);
    const TreeMode mode = tree_mode(count);
    if ( mode != TreeMode::None ) {
        auto run_tree_edges = [&](auto exec_tag) {
            using Exec = decltype(exec_tag);
            auto& T = trees<Exec>();
            const double *X = p.x.data(), *Y = p.y.data(), *Z = p.z.data(), *M = p.mass.data();
            ScratchArena* arena = nullptr;
            if constexpr (std::is_same_v<Exec, DevExec>) {
                arena = &ScratchArena::global();
                arena->begin("cc_tree");
            }
            T.pos.build(start, count, X, Y, Z, cv.x.ptr, cv.y.ptr, cv.z.ptr, M, false, true, nullptr, nullptr, sid, arena);
            T.vel.build(start, count, X, Y, Z, cv.x.ptr, cv.y.ptr, cv.z.ptr, M, true, false, nullptr, nullptr, sid, arena);
            T.tid.invalidate();
            dtt::DtParams prm{G, soft2, e.ff, e.fb, tree_dt_vc_fac, cv.k.ptr, cv.kf.ptr};
            dtt::min_pair_dt(T.pos, T.vel, start, count, X, Y, Z, cv.x.ptr, cv.y.ptr, cv.z.ptr, M, sid,
                             dmin.data() - start, prm, nullptr, nullptr, &T.tid, arena);
            dtt::fast_pair_edges(T.pos, T.vel, start, count, X, Y, Z, cv.x.ptr, cv.y.ptr, cv.z.ptr, M, sid,
                                 dmin.data() - start, pivot, cc_buf(0).data(), cc_buf(1).data(), cc_buf(2).data(),
                                 cap, prm, &T.tid, arena);
            if constexpr (std::is_same_v<Exec, DevExec>) {
                T.pos.release();
                T.vel.release();
                T.tid.release();
                arena->end("cc_tree");
            }
        };
        if (mode == TreeMode::Host) {
            Kokkos::fence("forces.cpp:cc_tree_host");
            run_tree_edges(HostExec{});
        } else {
            run_tree_edges(DevExec{});
        }
        Kokkos::fence("forces.cpp:cc_tree_done");
    } else {
        PairMinK pm{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, cv.x, cv.y, cv.z, cv.k, cv.kf,
                    {dmin.data()}, start, sid, G, soft2, e.ff, e.fb};
        run_n2("cc_pair_min", start, count, start, count, pm);
        auto launch = [&](auto coll_tag) {
            constexpr bool COLL = decltype(coll_tag)::value;
            EdgeK<COLL> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, cv.x, cv.y, cv.z, cv.k, cv.kf,
                          sid_ptr(p, COLL), cc_buf(0).data(), cc_buf(1).data(), cc_buf(2).data(), cap,
                          G, soft2, e.ff, e.fb, pivot, {dmin.data()}, start};
            run_n2("cc_edges", start, count, start, count, k);
        };
#ifdef ENABLE_COLLISIONAL
        if (p.collisional) launch(std::true_type{}); else
#endif
        launch(std::false_type{});
    }
    static const bool check_cc = std::getenv("NBODY_CHECK_CC") != nullptr;
    if (check_cc) {
        RawView dm{dmin.data()}, dta{p.dt_adapt.data()};
        int nbad = 0;
        Kokkos::parallel_reduce("cc_check", count, KOKKOS_LAMBDA(int k, int& n) {
            if (dm(k) < dta(start + k) * (1.0 - 1e-12)) n++;
        }, nbad);
        if (nbad > 0) std::printf("CC_CHECK: %d of %d particles with a pair step below dt_adapt\n", nbad, count);
    }
    int n_edges = 0;
    dcopy(n_edges, Kokkos::subview(cc_buf(2), 0));
    if (n_edges > cap) return false;
    auto hi = host_copy(Kokkos::subview(cc_buf(0), Kokkos::make_pair(0, n_edges)));
    auto hj = host_copy(Kokkos::subview(cc_buf(1), Kokkos::make_pair(0, n_edges)));
    edges_out.reserve((size_t)n_edges + 64);
    for (int k = 0; k < n_edges; k++) {
        int a = hi(k) - start, b = hj(k) - start;
        if (a > b) std::swap(a, b);
        if (a >= 0 && b < count && a != b) edges_out.push_back({a, b});
    }
#ifdef ENABLE_COLLISIONAL
    // In tree mode, subsystem-internal pairs (sid >= 0) were skipped in the tree walk and are added in O(count) here:
    if (mode != TreeMode::None && p.collisional) {
        auto hsid = host_copy(Kokkos::subview(p.subsystem_id, Kokkos::make_pair(start, start + count)));
        std::vector<std::pair<int, int>> by_sid;
        for (int k = 0; k < count; k++) if (hsid(k) >= 0) by_sid.push_back({hsid(k), k});
        std::sort(by_sid.begin(), by_sid.end());
        size_t i = 0;
        while (i < by_sid.size()) {
            size_t j = i + 1;
            while (j < by_sid.size() && by_sid[j].first == by_sid[i].first) j++;
            for (size_t u = i; u < j; u++)
                for (size_t v = u + 1; v < j; v++) {
                    int a = by_sid[u].second, b = by_sid[v].second;
                    if (a > b) std::swap(a, b);
                    edges_out.push_back({a, b});
                }
            i = j;
        }
        if ((int)edges_out.size() > cap) return false;
    }
#endif
    return true;
}

std::vector<int> cc_components(Particles& p, int start, int count, double pivot, double G, double soft2, double eta,
                               int min_size) {
    std::vector<int> sizes{count};
    if (count < 2) return sizes;
    std::vector<std::pair<int, int>> edges;
    if (!collect_fast_pair_edges(p, start, count, pivot, G, soft2, eta, edges, 16 * count + 1024))
        return sizes;   // dense: one component
    std::vector<int> parent(count);
    for (int k = 0; k < count; k++) parent[k] = k;
    auto find = [&](int a) { while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    for (const auto& [u, v] : edges) {
        int a = find(u), b = find(v);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
    // components ordered by their first slot; slots in their original order inside a component
    std::vector<int> root(count), comp_of_root(count, -1), order;
    sizes.clear();
    for (int k = 0; k < count; k++) {
        root[k] = find(k);
        if (comp_of_root[root[k]] < 0) { comp_of_root[root[k]] = (int)sizes.size(); sizes.push_back(0); }
        sizes[comp_of_root[root[k]]]++;
    }
    if (sizes.size() == 1) return sizes;
    // HHS_CC_MIN: batch all small components (`< min_size`) into one merged group so a cluster with hundreds of fast
    // binaries (`N=1M`, `HHS_CC_MIN=32`) stays a single set (~300 total calls/step) instead of inflating per-set
    // kernel/sync overhead 100x across tens of thousands of tiny components; when `HHS_CC_MIN=0` or the merged group
    // itself shrinks to `<= HOST_SUBTREE_MAX`, `HostSubtree` advances it directly on the CPU.
    if (min_size > 0) {
        const int nc = (int)sizes.size();
        int n_small = 0;
        for (int c = 0; c < nc; c++) if (sizes[c] < min_size) n_small++;
        if (n_small >= 2) {
            std::vector<int> remap(nc), merged;
            int small_slot = -1;
            for (int c = 0; c < nc; c++) {
                if (sizes[c] >= min_size) {
                    remap[c] = (int)merged.size();
                    merged.push_back(sizes[c]);
                } else {
                    if (small_slot < 0) { small_slot = (int)merged.size(); merged.push_back(0); }
                    remap[c] = small_slot;
                    merged[small_slot] += sizes[c];
                }
            }
            for (int r = 0; r < count; r++) if (comp_of_root[r] >= 0) comp_of_root[r] = remap[comp_of_root[r]];
            sizes = std::move(merged);
            if (sizes.size() == 1) return sizes;
        }
    }
    std::vector<int> offs(sizes.size(), 0);
    for (size_t c = 1; c < sizes.size(); c++) offs[c] = offs[c - 1] + sizes[c - 1];
    order.resize(count);
    for (int k = 0; k < count; k++) order[offs[comp_of_root[root[k]]]++] = start + k;
    if (host_exec()) {
        int* si = p.scratch_i.data();
        for (int k = 0; k < count; k++) si[k] = order[k];
    } else {
        auto hs = host_copy(p.scratch_i);
        for (int k = 0; k < count; k++) hs(k) = order[k];
        dcopy(p.scratch_i, hs.v);
    }
    p.apply_permutation(start, count);
    return sizes;
}

void cc_inter_acceleration_range(Particles& p, int sink_start, int sink_count, int src_start, int src_count,
                                 const int* cid, double G, double soft2) {
    if (sink_count <= 0 || src_count <= 0) return;
    auto launch = [&](auto coll_tag) {
        constexpr bool COLL = decltype(coll_tag)::value;
        ForceCidK<COLL> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.ax.data()}, {p.ay.data()},
                          {p.az.data()}, sid_ptr(p, COLL), cid, G, soft2};
        run_n2("cc_inter_force", sink_start, sink_count, src_start, src_count, k);
    };
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) { launch(std::true_type{}); return; }
#endif
    launch(std::false_type{});
}

void cc_inter_acceleration(Particles& p, int start, int count, const int* cid, double G, double soft2) {
    cc_inter_acceleration_range(p, start, count, start, count, cid, G, soft2);
}

void cc_inter_gradient_range(Particles& p, int sink_start, int sink_count, int src_start, int src_count,
                             const int* cid, const GradSnapshot& s, double G, double soft2, double dt) {
    if (sink_count <= 0 || src_count <= 0) return;
    auto launch = [&](auto coll_tag) {
        constexpr bool COLL = decltype(coll_tag)::value;
        GradCidK<COLL> k{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()}, {p.ax.data()}, {p.ay.data()},
                         {p.az.data()}, {s.x}, {s.y}, {s.z}, s.offset, sid_ptr(p, COLL), cid,
                         G * dt * dt * GRAD_COEFF, soft2};
        run_n2("cc_inter_grad", sink_start, sink_count, src_start, src_count, k);
    };
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) { launch(std::true_type{}); return; }
#endif
    launch(std::false_type{});
}

void cc_inter_gradient(Particles& p, int start, int count, const int* cid, const GradSnapshot& s, double G, double soft2,
                       double dt) {
    cc_inter_gradient_range(p, start, count, start, count, cid, s, G, soft2, dt);
}
