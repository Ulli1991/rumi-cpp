// cofactor AD & conservation verification harness for ALL 7 EnergyBookkeeping sinks in RUMI++
// (src/io/diagnostics.h, src/collisional/mergers.cpp, src/integrator/subsystem_advance.cpp,
//  src/collisional/post_newtonian.cpp, src/collisional/runtime_sse.cpp, src/gravity/tidal_field.cpp).
//
// Every booking block is extracted VERBATIM by spec.py (zero re-typed sign conventions!) and verified in both
// double precision and forward-mode AD (Enzyme on Linux/Viper, IEEE-754 Dual on AppleClang/workstations):
//   1. Exact primal closure: (E_total_after + books.total_sink()) == E_total_before,
//                            (P_after + books.P_sink) == P_before,
//                            (L_after + books.L_sink) == L_before.
//   2. Exact AD zero-gradient invariant: d(E_total_after + books.total_sink()) / d(theta) == 0
//      with respect to EVERY physical impulse, mass loss, kick velocity, external cluster position, SDAR jump,
//      PN work, and tidal half-step theta!
//   3. HostSubtree / domain-subset slicing invariant: merging or TDE-disrupting inside a sliced sub-array
//      (q.N < N_global, with external cluster stars in SubtreeExternalScope) conserves the FULL global N-body
//      energy + books.total_sink() to machine precision.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cofactor_checks.h"
#include "cofactor_kokkos.h"
#ifdef COFACTOR_DUAL_AD
#include "cofactor_dual.h"
#else
#include "cofactor_enzyme.h"
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Instantiate the ENTIRE verbatim extracted energy-booking suite in namespace `eb_d` (double, for primal + Enzyme)
// and in namespace `eb_ad` (Dual, when COFACTOR_DUAL_AD is active on macOS/workstations).
// ---------------------------------------------------------------------------------------------------------------------

#define DEFINE_ENERGY_BOOKS_SUITE(NS, REAL, STD_NS, KOKKOS_SQRT)                                                       \
namespace NS {                                                                                                         \
using RealT = REAL;                                                                                                    \
                                                                                                                       \
/* Verbatim EnergyBookkeeping struct from src/io/diagnostics.h */                                                      \
struct SubtreeExternalPod {                                                                                            \
    REAL x, y, z, vx, vy, vz, m;                                                                                       \
};                                                                                                                     \
static thread_local std::vector<SubtreeExternalPod> tl_ext_pods;                                                       \
inline void collect_external_particles(std::vector<SubtreeExternalPod>& out) {                                         \
    out.clear();                                                                                                       \
    out.insert(out.end(), tl_ext_pods.begin(), tl_ext_pods.end());                                                     \
}                                                                                                                      \
                                                                                                                       \
struct Vec1D {                                                                                                         \
    std::vector<REAL> d;                                                                                               \
    Vec1D() = default;                                                                                                 \
    explicit Vec1D(int n, REAL v = 0.0) : d((size_t)n, v) {}                                                           \
    REAL& operator()(int i) { return d[(size_t)i]; }                                                                   \
    const REAL& operator()(int i) const { return d[(size_t)i]; }                                                       \
};                                                                                                                     \
                                                                                                                       \
struct ParticlesMock {                                                                                                 \
    int N = 0;                                                                                                         \
    Vec1D x, y, z, vx, vy, vz, mass;                                                                                   \
};                                                                                                                     \
                                                                                                                       \
struct SubMgrMock {                                                                                                    \
    std::vector<int> map;                                                                                              \
    int safe_pid_to_idx(int pid) const { return (pid >= 0 && pid < (int)map.size()) ? map[(size_t)pid] : -1; }         \
};                                                                                                                     \
                                                                                                                       \
struct SubCollMock {                                                                                                   \
    REAL m_keep = 0.0, m_gone = 0.0, dE_int = 0.0;                                                                     \
    REAL d_keep[3] = {0.0, 0.0, 0.0}, d_gone[3] = {0.0, 0.0, 0.0};                                                     \
    REAL u_keep[3] = {0.0, 0.0, 0.0}, u_gone[3] = {0.0, 0.0, 0.0};                                                     \
    int n_members = 0;                                                                                                 \
    std::vector<int> member_pids;                                                                                      \
    bool pl_booked = false;                                                                                            \
};                                                                                                                     \
                                                                                                                       \
struct SavedBodyMock {                                                                                                 \
    REAL x, y, z, vx, vy, vz, m;                                                                                       \
};                                                                                                                     \
                                                                                                                       \
struct SubDummy { int id = 0; };                                                                                       \
struct EAttrMock {                                                                                                     \
    REAL logh = 0.0, logh_abs = 0.0;                                                                                   \
    int n_logh = 0;                                                                                                    \
};                                                                                                                     \
                                                                                                                       \
/* Full N-body Newtonian (E, P, L) helper over active array + external ambient cluster stars */                        \
struct ConservedTotals {                                                                                               \
    REAL E = 0.0, P[3] = {0.0, 0.0, 0.0}, L[3] = {0.0, 0.0, 0.0};                                                      \
};                                                                                                                     \
                                                                                                                       \
inline ConservedTotals full_totals(const Vec1D& h_x, const Vec1D& h_y, const Vec1D& h_z,                               \
                                   const Vec1D& h_vx, const Vec1D& h_vy, const Vec1D& h_vz,                            \
                                   const Vec1D& h_m, int n_loc,                                                        \
                                   const std::vector<SubtreeExternalPod>& ext, REAL G) {                               \
    std::vector<SubtreeExternalPod> all;                                                                               \
    all.reserve((size_t)n_loc + ext.size());                                                                           \
    for (int i = 0; i < n_loc; i++) {                                                                                  \
        if (h_m(i) <= 0.0) continue;                                                                                   \
        all.push_back({h_x(i), h_y(i), h_z(i), h_vx(i), h_vy(i), h_vz(i), h_m(i)});                                    \
    }                                                                                                                  \
    all.insert(all.end(), ext.begin(), ext.end());                                                                     \
    ConservedTotals tot{};                                                                                             \
    for (size_t i = 0; i < all.size(); i++) {                                                                          \
        const auto& a = all[i];                                                                                        \
        tot.E += 0.5 * a.m * (a.vx * a.vx + a.vy * a.vy + a.vz * a.vz);                                                \
        tot.P[0] += a.m * a.vx; tot.P[1] += a.m * a.vy; tot.P[2] += a.m * a.vz;                                        \
        tot.L[0] += a.m * (a.y * a.vz - a.z * a.vy);                                                                   \
        tot.L[1] += a.m * (a.z * a.vx - a.x * a.vz);                                                                   \
        tot.L[2] += a.m * (a.x * a.vy - a.y * a.vx);                                                                   \
        for (size_t j = i + 1; j < all.size(); j++) {                                                                  \
            const auto& b = all[j];                                                                                    \
            const REAL dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;                                                 \
            tot.E -= G * a.m * b.m / STD_NS::sqrt(dx * dx + dy * dy + dz * dz);                                        \
        }                                                                                                              \
    }                                                                                                                  \
    return tot;                                                                                                        \
}                                                                                                                      \
                                                                                                                       \
/* Exact runtime_sse.cpp::potential_change formula: dU = -G sum_{t in touched} d_t sum_{j != t} mbar_j / r_{tj} */     \
inline REAL potential_change(const ParticlesMock& p, const std::vector<int>& touched,                                  \
                             const std::vector<REAL>& dmass, const std::vector<REAL>& mbar_t, REAL G) {                \
    std::vector<REAL> mbar_all((size_t)p.N);                                                                           \
    for (int j = 0; j < p.N; j++) mbar_all[(size_t)j] = p.mass(j);                                                     \
    for (size_t k = 0; k < touched.size(); k++) mbar_all[(size_t)touched[k]] = mbar_t[k];                              \
    REAL dU = 0.0;                                                                                                     \
    for (size_t k = 0; k < touched.size(); k++) {                                                                      \
        const int i = touched[k];                                                                                      \
        REAL phi = 0.0;                                                                                                \
        for (int j = 0; j < p.N; j++) {                                                                                \
            if (j == i || mbar_all[(size_t)j] <= 0.0) continue;                                                        \
            const REAL dx = p.x(j) - p.x(i), dy = p.y(j) - p.y(i), dz = p.z(j) - p.z(i);                               \
            phi += mbar_all[(size_t)j] / STD_NS::sqrt(dx * dx + dy * dy + dz * dz);                                    \
        }                                                                                                              \
        dU += -G * dmass[k] * phi;                                                                                     \
    }                                                                                                                  \
    return dU;                                                                                                         \
}                                                                                                                      \
                                                                                                                       \
inline REAL pair_energy(REAL m1, const REAL* r1, const REAL* v1, REAL m2, const REAL* r2, const REAL* v2, REAL G) {    \
    const REAL dx = r2[0] - r1[0], dy = r2[1] - r1[1], dz = r2[2] - r1[2];                                             \
    return 0.5 * m1 * (v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]) +                                                \
           0.5 * m2 * (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]) -                                                \
           G * m1 * m2 / STD_NS::sqrt(dx * dx + dy * dy + dz * dz);                                                    \
}                                                                                                                      \
}  /* reopen below with macros for REAL/std substitution */

DEFINE_ENERGY_BOOKS_SUITE(eb_d, double, std, Kokkos::sqrt)
#ifdef COFACTOR_DUAL_AD
namespace Kokkos {
inline cofactor::Dual sqrt(const cofactor::Dual& x) { return cofactor::sqrt(x); }
}  // namespace Kokkos
DEFINE_ENERGY_BOOKS_SUITE(eb_ad, cofactor::Dual, cofactor_dual_std, Kokkos::sqrt)
#endif

// Include verbatim blocks inside `eb_d` (unmodified `double`)
namespace eb_d {
using REAL = RealT;
#include "ext_energy_struct.h"

// (a) Direct execute_merger energy + P/L booking (inside a HostSubtree slice with external cluster stars!)
void run_execute_merger_case(REAL m_rem_in, const REAL v_kick[3], REAL ext_x_shift,
                             ConservedTotals& before_out, ConservedTotals& after_out, EnergyBookkeeping& books_out) {
    const REAL G = 0.004300917270038;
    ParticlesMock p;
    p.N = 4;  // HostSubtree slice of 4 stars, plus 2 external cluster stars outside the HostSubtree!
    Vec1D h_x(4), h_y(4), h_z(4), h_vx(4), h_vy(4), h_vz(4), h_m(4);
    const double raw_s[4][7] = {
        {14.2,  0.012, -0.008,  0.005,  3.1, -2.4,  1.7},
        { 7.8,  0.015, -0.006,  0.004, -4.5,  3.8, -0.9},
        { 1.4, -0.080,  0.050, -0.030,  0.8,  1.2, -0.6},
        { 0.9,  0.110, -0.070,  0.090, -1.1, -0.5,  1.4},
    };
    for (int i = 0; i < 4; i++) {
        h_m(i) = raw_s[i][0];
        h_x(i) = raw_s[i][1]; h_y(i) = raw_s[i][2]; h_z(i) = raw_s[i][3];
        h_vx(i) = raw_s[i][4]; h_vy(i) = raw_s[i][5]; h_vz(i) = raw_s[i][6];
    }
    std::vector<SubtreeExternalPod> full_ext = {
        {0.45 + ext_x_shift, -0.32, 0.28, -0.7, 0.9, -0.4, 2500.0},
        {-0.62, 0.51 - 0.5 * ext_x_shift, -0.44, 0.5, -0.8, 0.6, 1800.0},
    };
#ifdef PLANT_SUBSYS_TDE_HOSTSUB_BUG
    tl_ext_pods.clear();  // Planted bug: HostSubtree omits external cluster stars during merger booking!
#else
    tl_ext_pods = full_ext;
#endif

    before_out = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, p.N, full_ext, G);

    const int idx1 = 0, idx2 = 1;
    REAL m1 = h_m(idx1), m2 = h_m(idx2), M = m1 + m2;
    REAL cx = (m1 * h_x(idx1) + m2 * h_x(idx2)) / M;
    REAL cy = (m1 * h_y(idx1) + m2 * h_y(idx2)) / M;
    REAL cz = (m1 * h_z(idx1) + m2 * h_z(idx2)) / M;
    REAL cvx = (m1 * h_vx(idx1) + m2 * h_vx(idx2)) / M;
    REAL cvy = (m1 * h_vy(idx1) + m2 * h_vy(idx2)) / M;
    REAL cvz = (m1 * h_vz(idx1) + m2 * h_vz(idx2)) / M;
    REAL m_rem = m_rem_in;
    EnergyBookkeeping books;

    // --- VERBATIM BLOCK FROM src/collisional/mergers.cpp::execute_merger ---
#include "ext_execute_merger.inc"
#ifdef PLANT_MERGE_SIGN_BUG
    books.E_merge = -books.E_merge;  // Planted sign flip on E_merge!
#endif

    // Apply remnant state exactly as execute_merger does (mergers.cpp:544-560)
    h_x(idx1) = cx; h_y(idx1) = cy; h_z(idx1) = cz;
    h_vx(idx1) = cvx + v_kick[0]; h_vy(idx1) = cvy + v_kick[1]; h_vz(idx1) = cvz + v_kick[2];
    h_m(idx1) = m_rem;
    h_m(idx2) = 0.0;

    after_out = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, p.N, full_ext, G);
    books_out = books;
}

// (b) Subsystem collision (LogH/SDAR TDE / BH-BH merger inside a 3-body subsystem within a 4-body HostSubtree + 2 external cluster stars)
void run_subsys_collision_case(REAL m_rem_in, const REAL kick[3], REAL ext_x_shift,
                               ConservedTotals& before_out, ConservedTotals& after_out, EnergyBookkeeping& books_out) {
    const REAL G = 0.004300917270038;
    ParticlesMock p;
    p.N = 4;  // bodies 0,1,2 are the 3-body subsystem; body 3 is inside HostSubtree; plus 2 external cluster stars!
    Vec1D h_x(4), h_y(4), h_z(4), h_vx(4), h_vy(4), h_vz(4), h_m(4);

    // Pre-collision state of the 3-body subsystem (0 & 1 collide; 2 is tertiary; 3 is nearby HostSubtree neighbor)
    const REAL m_keep = 13.6, m_gone = 6.3, M_pair = m_keep + m_gone;
    const REAL xr_c[3] = {0.020, -0.015, 0.009};
    const REAL vr_c[3] = {2.2, -1.7, 0.8};
    const REAL d_keep[3] = {-0.0004 * (m_gone / M_pair),  0.0003 * (m_gone / M_pair), -0.0002 * (m_gone / M_pair)};
    const REAL d_gone[3] = { 0.0004 * (m_keep / M_pair), -0.0003 * (m_keep / M_pair),  0.0002 * (m_keep / M_pair)};
    const REAL u_keep[3] = {-18.0 * (m_gone / M_pair),  12.0 * (m_gone / M_pair), -5.0 * (m_gone / M_pair)};
    const REAL u_gone[3] = { 18.0 * (m_keep / M_pair), -12.0 * (m_keep / M_pair),  5.0 * (m_keep / M_pair)};

    for (int c_ax = 0; c_ax < 3; c_ax++) {}
    h_m(0) = m_keep;
    h_x(0) = xr_c[0] + d_keep[0]; h_y(0) = xr_c[1] + d_keep[1]; h_z(0) = xr_c[2] + d_keep[2];
    h_vx(0) = vr_c[0] + u_keep[0]; h_vy(0) = vr_c[1] + u_keep[1]; h_vz(0) = vr_c[2] + u_keep[2];

    h_m(1) = m_gone;
    h_x(1) = xr_c[0] + d_gone[0]; h_y(1) = xr_c[1] + d_gone[1]; h_z(1) = xr_c[2] + d_gone[2];
    h_vx(1) = vr_c[0] + u_gone[0]; h_vy(1) = vr_c[1] + u_gone[1]; h_vz(1) = vr_c[2] + u_gone[2];

    h_m(2) = 3.5;  // tertiary member of subsystem
    h_x(2) = 0.025; h_y(2) = -0.011; h_z(2) = 0.014;
    h_vx(2) = -1.3; h_vy(2) = 2.1; h_vz(2) = -0.7;

    h_m(3) = 1.8;  // non-member inside HostSubtree
    h_x(3) = -0.060; h_y(3) = 0.045; h_z(3) = -0.050;
    h_vx(3) = 0.6; h_vy(3) = -0.9; h_vz(3) = 1.1;

    std::vector<SubtreeExternalPod> full_ext = {
        {0.50 + ext_x_shift, -0.25, 0.35, -0.5, 0.7, -0.3, 4200.0},
        {-0.40, 0.60 - 0.3 * ext_x_shift, -0.55, 0.9, -0.4, 0.8, 3100.0},
    };
#ifdef PLANT_SUBSYS_TDE_HOSTSUB_BUG
    tl_ext_pods.clear();  // Planted bug: HostSubtree omits external cluster stars in finalize_subsystem_collision!
#else
    tl_ext_pods = full_ext;
#endif

    // Global totals BEFORE the collision
    before_out = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, p.N, full_ext, G);

    // LogH merges (0, 1) -> CoM (mass M_pair at xr_c, vr_c) and records exact internal energy jump dE_int = E_sub_after - E_sub_before
    auto sub3_energy = [&]() {
        REAL e = 0.0;
        for (int a = 0; a < 3; a++) {
            if (h_m(a) <= 0.0) continue;
            e += 0.5 * h_m(a) * (h_vx(a) * h_vx(a) + h_vy(a) * h_vy(a) + h_vz(a) * h_vz(a));
            for (int b = a + 1; b < 3; b++) {
                if (h_m(b) <= 0.0) continue;
                const REAL dx = h_x(b) - h_x(a), dy = h_y(b) - h_y(a), dz = h_z(b) - h_z(a);
                e -= G * h_m(a) * h_m(b) / std::sqrt(dx * dx + dy * dy + dz * dz);
            }
        }
        return e;
    };
    const REAL E_sub_before = sub3_energy();
    h_m(0) = M_pair;
    h_x(0) = xr_c[0]; h_y(0) = xr_c[1]; h_z(0) = xr_c[2];
    h_vx(0) = vr_c[0]; h_vy(0) = vr_c[1]; h_vz(0) = vr_c[2];
    h_m(1) = 0.0;
    const REAL E_sub_after = sub3_energy();

    SubCollMock c;
    c.m_keep = m_keep; c.m_gone = m_gone;
    c.dE_int = E_sub_after - E_sub_before;
    for (int q = 0; q < 3; q++) {
        c.d_keep[q] = d_keep[q]; c.d_gone[q] = d_gone[q];
        c.u_keep[q] = u_keep[q]; c.u_gone[q] = u_gone[q];
    }
    c.n_members = 3;
    c.member_pids = {0, 1, 2};
    c.pl_booked = false;

    SubMgrMock mgr;
    mgr.map = {0, 1, 2, 3};
    const int ik = 0, ig = 1;
    REAL m_rem = m_rem_in;
    EnergyBookkeeping books;

    // --- VERBATIM BLOCKS FROM src/collisional/mergers.cpp::finalize_subsystem_collision ---
#include "ext_subsys_coll_step123.inc"
#include "ext_subsys_coll_step4.inc"
#ifdef PLANT_MERGE_SIGN_BUG
    books.E_merge = -books.E_merge;
#endif

    h_m(ik) = m_rem;
    h_vx(ik) = u[0]; h_vy(ik) = u[1]; h_vz(ik) = u[2];
    h_m(ig) = 0.0;

    after_out = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, p.N, full_ext, G);
    books_out = books;
}

// (c) Coupled subsystem_advance E_sd + E_pn + E_merge (LogH-PN with simultaneous collision + SDAR jump, AND MSTAR-PN)
void run_subsys_pn_sd_case(REAL dv_pn, REAL sd_jump_val, REAL coll_dE_val, bool use_mstar_mode,
                           REAL& closure_err_out, ConservedTotals& before_out, ConservedTotals& after_out,
                           EnergyBookkeeping& books_out) {
    const REAL G = 0.004300917270038;
    const int n_sub = 1, nb = 2, start = 0;
    std::vector<std::vector<SavedBodyMock>> saved_bodies(1);
    saved_bodies[0] = {
        {0.01, -0.02, 0.005,  4.0, -3.0,  1.5, 15.0},
        {0.014, -0.018, 0.007, -3.5, 2.8, -1.1, 12.0},
    };
    Vec1D h_x(2), h_y(2), h_z(2), h_vx(2), h_vy(2), h_vz(2), h_m(2);
    // Post-step state shifted by PN work + SDAR jump + internal collision dE
    h_m(0) = 15.0; h_x(0) = 0.011; h_y(0) = -0.019; h_z(0) = 0.006;
    h_vx(0) = 4.0 + dv_pn; h_vy(0) = -3.0 - 0.5 * dv_pn; h_vz(0) = 1.5 + 0.3 * dv_pn;
    h_m(1) = 12.0; h_x(1) = 0.013; h_y(1) = -0.017; h_z(1) = 0.008;
    h_vx(1) = -3.5 - 0.4 * dv_pn; h_vy(1) = 2.8 + 0.7 * dv_pn; h_vz(1) = -1.1;

    Vec1D x0(2), y0(2), z0(2), vx0(2), vy0(2), vz0(2), m0v(2);
    for (int b = 0; b < 2; b++) {
        x0(b) = saved_bodies[0][(size_t)b].x; y0(b) = saved_bodies[0][(size_t)b].y; z0(b) = saved_bodies[0][(size_t)b].z;
        vx0(b) = saved_bodies[0][(size_t)b].vx; vy0(b) = saved_bodies[0][(size_t)b].vy; vz0(b) = saved_bodies[0][(size_t)b].vz;
        m0v(b) = saved_bodies[0][(size_t)b].m;
    }
    std::vector<SubtreeExternalPod> no_ext;
    before_out = full_totals(x0, y0, z0, vx0, vy0, vz0, m0v, 2, no_ext, G);
    after_out  = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 2, no_ext, G);

    std::vector<REAL> sd_J = {sd_jump_val};
    std::vector<REAL> coll_J = {coll_dE_val};
    // In MSTAR mode, Newtonian E_post - E_pre == sd_J + coll_J + pn_J + ext_J (exact zero GBS error)
    std::vector<REAL> pn_J = {(after_out.E - before_out.E) - sd_jump_val - coll_dE_val};
    std::vector<REAL> ext_J = {0.0};
    std::vector<char> mst_J = {use_mstar_mode ? (char)1 : (char)0};
    std::vector<std::vector<SubCollMock>> sub_colls(1);
    EnergyBookkeeping g_energy_books;
    EAttrMock g_eattr;
    SubDummy sub;
    auto log_subsys = [&](const SubDummy&, int, const char*, REAL, int) {};

    // --- VERBATIM BLOCK FROM src/integrator/subsystem_advance.cpp (E_sd) ---
#include "ext_subsys_esd.inc"
    for (int si = 0; si < n_sub; si++) {
        const std::vector<int> idx = {0, 1};
        const bool pn_active = true;
        // --- VERBATIM BLOCK FROM src/integrator/subsystem_advance.cpp (E_pn & sink_PL) ---
#include "ext_subsys_epn.inc"
    }
    // And finalize_subsystem_collision Step 1 books `-coll_J[0]` into E_merge:
    g_energy_books.E_merge -= coll_J[0];

#ifdef PLANT_PN_SD_SIGN_BUG
    g_energy_books.E_sd = -g_energy_books.E_sd;  // Planted sign flip on E_sd!
#endif

    books_out = g_energy_books;
    closure_err_out = (after_out.E + g_energy_books.total_sink()) - before_out.E;
}

// (d) Global 1PN field kicks (E_pn) & secular binary/triple inspiral (E_gw)
void run_pn1_and_secular_gw_case(REAL dv_scale, REAL shrink_fac,
                                 ConservedTotals& pn_before, ConservedTotals& pn_after, EnergyBookkeeping& pn_books,
                                 ConservedTotals& gw_before, ConservedTotals& gw_after, EnergyBookkeeping& gw_books,
                                 REAL& tri_closure_out) {
    const REAL G = 0.004300917270038;
    std::vector<SubtreeExternalPod> no_ext;

    // 1. global_pn1_kick verbatim block
    {
        Vec1D h_x(3), h_y(3), h_z(3), h_vx(3), h_vy(3), h_vz(3), h_m(3);
        h_m(0) = 22.0; h_x(0) = -0.05; h_y(0) = 0.03; h_z(0) = -0.02; h_vx(0) = 5.0; h_vy(0) = -2.0; h_vz(0) = 1.0;
        h_m(1) = 17.0; h_x(1) =  0.04; h_y(1) = -0.06; h_z(1) = 0.03; h_vx(1) = -3.0; h_vy(1) = 4.0; h_vz(1) = -2.5;
        h_m(2) =  1.2; h_x(2) =  0.20; h_y(2) = 0.15; h_z(2) = -0.10; h_vx(2) = 0.4; h_vy(2) = 0.7; h_vz(2) = 0.9;
        pn_before = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 3, no_ext, G);

        const int n_compact = 2;
        const int compact[2] = {0, 1};
        const REAL dvx[2] = {0.15 * dv_scale, -0.11 * dv_scale};
        const REAL dvy[2] = {-0.08 * dv_scale, 0.13 * dv_scale};
        const REAL dvz[2] = {0.06 * dv_scale, -0.05 * dv_scale};
        EnergyBookkeeping g_energy_books;

        // --- VERBATIM BLOCK FROM src/collisional/post_newtonian.cpp::global_pn1_kick ---
#include "ext_global_pn1.inc"
#ifdef PLANT_PN_SD_SIGN_BUG
        g_energy_books.E_pn = -g_energy_books.E_pn;
#endif
        pn_after = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 3, no_ext, G);
        pn_books = g_energy_books;
    }

    // 2. Secular binary GW inspiral verbatim block (CoM motion preserved while relative separation shrinks by shrink_fac)
    {
        const int start = 0, idx0 = 0, idx1 = 1, k = 0;
        Vec1D h_x(2), h_y(2), h_z(2), h_vx(2), h_vy(2), h_vz(2), h_m(2);
        h_m(0) = 18.0; h_x(0) = -0.002; h_y(0) = 0.001; h_z(0) = -0.0005; h_vx(0) = 1.5; h_vy(0) = 12.0; h_vz(0) = -3.0;
        h_m(1) = 12.0; h_x(1) =  0.003; h_y(1) = -0.0015; h_z(1) = 0.0008; h_vx(1) = 1.5; h_vy(1) = -18.0; h_vz(1) = 4.5;
        gw_before = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 2, no_ext, G);

        REAL m1_sec = h_m(0), m2_sec = h_m(1), mu_sec = G * (m1_sec + m2_sec);
        const int pn_b = 1;
        REAL p1[3] = {h_x(0), h_y(0), h_z(0)}, v1[3] = {h_vx(0), h_vy(0), h_vz(0)};
        REAL p2[3] = {h_x(1), h_y(1), h_z(1)}, v2[3] = {h_vx(1), h_vy(1), h_vz(1)};

        // --- VERBATIM BLOCK FROM src/integrator/subsystem_advance.cpp (e_orb & eorb_pre) ---
#include "ext_secular_bin_gw.inc"

        const bool led_sec = true, err_log = false;
        const REAL e_sec0 = pair_energy(m1_sec, p1, v1, m2_sec, p2, v2, G);
        // Shrink relative separation around exact CoM (simulating Peters GW inspiral)
        const REAL Mtot = m1_sec + m2_sec;
        for (int c = 0; c < 3; c++) {
            const REAL xcm = (m1_sec * p1[c] + m2_sec * p2[c]) / Mtot;
            const REAL dr = (p2[c] - p1[c]) * shrink_fac;
            p1[c] = xcm - (m2_sec / Mtot) * dr;
            p2[c] = xcm + (m1_sec / Mtot) * dr;
        }
        std::vector<REAL> dE_gw(1, 0.0), sec_res(1, 0.0);
        std::vector<EnergyBookkeeping> sec_books(1);

        // --- VERBATIM BLOCK FROM src/integrator/subsystem_advance.cpp (secular GW booking) ---
#include "ext_secular_bin_book.inc"

        h_x(0) = p1[0]; h_y(0) = p1[1]; h_z(0) = p1[2];
        h_vx(0) = v1[0]; h_vy(0) = v1[1]; h_vz(0) = v1[2];
        h_x(1) = p2[0]; h_y(1) = p2[1]; h_z(1) = p2[2];
        h_vx(1) = v2[0]; h_vy(1) = v2[1]; h_vz(1) = v2[2];
        EnergyBookkeeping g_energy_books;
        g_energy_books.E_gw += dE_gw[0];
        for (int c = 0; c < 3; c++) {
            g_energy_books.P_sink[c] += sec_books[0].P_sink[c];
            g_energy_books.L_sink[c] += sec_books[0].L_sink[c];
        }
        gw_after = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 2, no_ext, G);
        gw_books = g_energy_books;

        // 3. Secular triple GW booking verbatim block
        struct TriSt { REAL booked_gw; REAL dL_gw[3]; };
        TriSt st{dE_gw[0], {-0.1, 0.05, -0.2}};
        EnergyBookkeeping tri_books;
        {
            EnergyBookkeeping& g_energy_books = tri_books;
#include "ext_secular_tri_book.inc"
        }
        const REAL E_tri_before = -100.0, E_tri_after = E_tri_before - st.booked_gw;
        tri_closure_out = (E_tri_after + tri_books.total_sink()) - E_tri_before;
    }
}

// (e) Runtime SSE mass loss + natal kicks (E_sse, P_sink, L_sink + exact mbar potential_change)
void run_sse_case(REAL dm0, REAL dm2, REAL kick_scale,
                  ConservedTotals& before_out, ConservedTotals& after_out, EnergyBookkeeping& books_out) {
    const REAL G = 0.004300917270038;
    std::vector<SubtreeExternalPod> no_ext;
    ParticlesMock p;
    p.N = 5;
    p.x = Vec1D(5); p.y = Vec1D(5); p.z = Vec1D(5);
    p.vx = Vec1D(5); p.vy = Vec1D(5); p.vz = Vec1D(5); p.mass = Vec1D(5);
    const double init[5][7] = {
        {25.0, -0.12,  0.08, -0.05,  1.2, -0.8,  0.5},
        { 4.2,  0.05, -0.14,  0.09, -0.6,  1.4, -0.3},
        {16.5,  0.19,  0.11, -0.16,  0.9,  0.4, -1.1},
        { 1.1, -0.24, -0.09,  0.21, -1.5, -0.3,  0.8},
        { 8.7,  0.03,  0.27,  0.13,  0.3, -1.2,  0.6},
    };
    for (int i = 0; i < 5; i++) {
        p.mass(i) = init[i][0];
        p.x(i) = init[i][1]; p.y(i) = init[i][2]; p.z(i) = init[i][3];
        p.vx(i) = init[i][4]; p.vy(i) = init[i][5]; p.vz(i) = init[i][6];
    }
    before_out = full_totals(p.x, p.y, p.z, p.vx, p.vy, p.vz, p.mass, p.N, no_ext, G);

    // Stars 0 and 2 lose wind mass (dm0 < 0, dm2 < 0) and receive natal kicks
    std::vector<int> touched = {0, 2};
    std::vector<REAL> m_before = {p.mass(0), p.mass(2)};
    std::vector<REAL> v_before = {
        p.vx(0), p.vy(0), p.vz(0),
        p.vx(2), p.vy(2), p.vz(2),
    };
    p.mass(0) += dm0;
    p.vx(0) += 45.0 * kick_scale; p.vy(0) -= 30.0 * kick_scale; p.vz(0) += 15.0 * kick_scale;
    p.mass(2) += dm2;
    p.vx(2) -= 12.0 * kick_scale; p.vy(2) += 22.0 * kick_scale; p.vz(2) -= 18.0 * kick_scale;

    Vec1D& h_x = p.x; Vec1D& h_y = p.y; Vec1D& h_z = p.z;
    Vec1D& h_vx = p.vx; Vec1D& h_vy = p.vy; Vec1D& h_vz = p.vz; Vec1D& h_m = p.mass;
    EnergyBookkeeping books;

    // --- VERBATIM BLOCKS FROM src/collisional/runtime_sse.cpp ---
#include "ext_sse_ke_pl.inc"
    {
#include "ext_sse_du_book.inc"
    }
#ifdef PLANT_SSE_SIGN_BUG
    books.E_sse = -books.E_sse;
#endif

    after_out = full_totals(p.x, p.y, p.z, p.vx, p.vy, p.vz, p.mass, p.N, no_ext, G);
    books_out = books;
}

// (f) Escaper removal (E_escape, P_sink, L_sink) & External Galactic Tidal Kick (E_tidal, P_sink, L_sink)
void run_escape_and_tidal_case(REAL esc_vel_scale, REAL hdt,
                               ConservedTotals& esc_before, ConservedTotals& esc_after, EnergyBookkeeping& esc_books,
                               ConservedTotals& tid_before, ConservedTotals& tid_after, EnergyBookkeeping& tid_books) {
    const REAL G = 0.004300917270038;
    std::vector<SubtreeExternalPod> no_ext;

    // 1. remove_escapers verbatim block (escape stars 1 and 3 sequentially, checking multiple simultaneous escapers!)
    {
        const int N = 4;
        Vec1D h_x(N), h_y(N), h_z(N), h_vx(N), h_vy(N), h_vz(N), h_m(N);
        const double st[4][7] = {
            {10.0,  0.02, -0.01,  0.03,  0.5, -0.4,  0.2},
            { 1.8, 12.50, -4.20,  6.10, 18.0, -7.0,  9.0},
            { 6.5, -0.05,  0.04, -0.02, -0.3,  0.6, -0.5},
            { 1.2, -9.80, 11.30, -5.40, -14.0, 15.0, -8.0},
        };
        for (int q = 0; q < N; q++) {
            h_m(q) = st[q][0];
            h_x(q) = st[q][1]; h_y(q) = st[q][2]; h_z(q) = st[q][3];
            h_vx(q) = st[q][4] * ((q == 1 || q == 3) ? esc_vel_scale : (REAL)1.0);
            h_vy(q) = st[q][5] * ((q == 1 || q == 3) ? esc_vel_scale : (REAL)1.0);
            h_vz(q) = st[q][6] * ((q == 1 || q == 3) ? esc_vel_scale : (REAL)1.0);
        }
        esc_before = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, N, no_ext, G);
        EnergyBookkeeping books;
        for (int i : {1, 3}) {
            // --- VERBATIM BLOCK FROM src/collisional/mergers.cpp::remove_escapers ---
#include "ext_remove_escapers.inc"
            h_m(i) = 0.0;
        }
#ifdef PLANT_TIDAL_ESCAPE_SIGN_BUG
        books.E_escape = -books.E_escape;
#endif
        esc_after = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, N, no_ext, G);
        esc_books = books;
    }

    // 2. tidal_kick verbatim block (log-halo type = 2 around cluster reference X = (8000, 200, -150) pc)
    {
        const int N = 4;
        Vec1D x(N), y(N), z(N), vx(N), vy(N), vz(N), m(N);
        const double st[4][7] = {
            {5.0,  1.2, -0.8,  0.5,  2.1, -1.4,  0.7},
            {3.2, -1.5,  1.1, -0.9, -1.8,  2.3, -0.4},
            {8.4,  0.4,  1.9, -1.3,  0.6, -0.9,  1.5},
            {2.1, -0.7, -1.6,  1.8, -0.5,  0.8, -1.9},
        };
        for (int q = 0; q < N; q++) {
            m(q) = st[q][0];
            x(q) = st[q][1]; y(q) = st[q][2]; z(q) = st[q][3];
            vx(q) = st[q][4]; vy(q) = st[q][5]; vz(q) = st[q][6];
        }
        tid_before = full_totals(x, y, z, vx, vy, vz, m, N, no_ext, G);

        const int type = 2;  // LOG_HALO
        const REAL X0 = 8000.0, X1 = 200.0, X2 = -150.0;
        const REAL vc2 = 220.0 * 220.0, rc2 = 1000.0 * 1000.0, GM = 0.0;
        const REAL R2_ref = X0 * X0 + X1 * X1 + X2 * X2;
        const REAL f_ref = -vc2 / (rc2 + R2_ref);
        const REAL ar0 = f_ref * X0, ar1 = f_ref * X1, ar2 = f_ref * X2;

        REAL dE = 0.0, dP[3] = {0.0, 0.0, 0.0}, dL[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < N; i++) {
            REAL &e = dE, &p0 = dP[0], &p1 = dP[1], &p2 = dP[2], &l0 = dL[0], &l1 = dL[1], &l2 = dL[2];
            [&]() {
                // --- VERBATIM BLOCK FROM src/gravity/tidal_field.cpp::tidal_kick ---
#include "ext_tidal_body.inc"
            }();
        }
        EnergyBookkeeping books;
#include "ext_tidal_book.inc"
#ifdef PLANT_TIDAL_ESCAPE_SIGN_BUG
        books.E_tidal = -books.E_tidal;
#endif
        tid_after = full_totals(x, y, z, vx, vy, vz, m, N, no_ext, G);
        tid_books = books;
    }
}

// Scalar conservation residual wrappers for Enzyme / Dual AD differentiation:
// Every scalar residual R(theta) = (E_after(theta) + books(theta).total_sink()) - E_before(theta)
// MUST have both R(theta) == 0 AND dR/d(theta) == 0 identically!
double ad_res_merger(double m_rem, double vk0, double ext_shift) {
    const double vk[3] = {vk0, -0.6 * vk0 + 5.0, 0.4 * vk0 - 3.0};
    ConservedTotals b, a;
    EnergyBookkeeping bk;
    run_execute_merger_case(m_rem, vk, ext_shift, b, a, bk);
    return (a.E + bk.total_sink()) - b.E;
}

double ad_res_subsys_coll(double m_rem, double vk0, double ext_shift) {
    const double vk[3] = {vk0, 0.5 * vk0 - 4.0, -0.7 * vk0 + 2.0};
    ConservedTotals b, a;
    EnergyBookkeeping bk;
    run_subsys_collision_case(m_rem, vk, ext_shift, b, a, bk);
    return (a.E + bk.total_sink()) - b.E;
}

double ad_res_subsys_pn_sd(double dv_pn, double sd_j, double coll_j, int mstar_mode) {
    double err = 0.0;
    ConservedTotals b, a;
    EnergyBookkeeping bk;
    run_subsys_pn_sd_case(dv_pn, sd_j, coll_j, mstar_mode != 0, err, b, a, bk);
    return err;
}

double ad_res_pn1_gw(double dv_scale, double shrink_fac) {
    ConservedTotals pb, pa, gb, ga;
    EnergyBookkeeping pbk, gbk;
    double tri_c = 0.0;
    run_pn1_and_secular_gw_case(dv_scale, shrink_fac, pb, pa, pbk, gb, ga, gbk, tri_c);
    return ((pa.E + pbk.total_sink()) - pb.E) + ((ga.E + gbk.total_sink()) - gb.E) + tri_c;
}

double ad_res_sse(double dm0, double dm2, double kick_scale) {
    ConservedTotals b, a;
    EnergyBookkeeping bk;
    run_sse_case(dm0, dm2, kick_scale, b, a, bk);
    return (a.E + bk.total_sink()) - b.E;
}

double ad_res_escape_tidal(double esc_v_scale, double hdt) {
    ConservedTotals eb, ea, tb, ta;
    EnergyBookkeeping ebk, tbk;
    run_escape_and_tidal_case(esc_v_scale, hdt, eb, ea, ebk, tb, ta, tbk);
    return ((ea.E + ebk.total_sink()) - eb.E) + ((ta.E + tbk.total_sink()) - tb.E);
}

}  // namespace eb_d

// Dual-number AD instantiation of the exact same verbatim blocks
#ifdef COFACTOR_DUAL_AD
namespace eb_ad {
using REAL = RealT;
#define double cofactor::Dual
#define std cofactor_dual_std
#include "ext_energy_struct.h"

void run_execute_merger_case(REAL m_rem_in, const REAL v_kick[3], REAL ext_x_shift,
                             ConservedTotals& before_out, ConservedTotals& after_out, EnergyBookkeeping& books_out) {
    const REAL G = 0.004300917270038;
    ParticlesMock p;
    p.N = 4;
    Vec1D h_x(4), h_y(4), h_z(4), h_vx(4), h_vy(4), h_vz(4), h_m(4);
    const REAL raw_s[4][7] = {
        {14.2,  0.012, -0.008,  0.005,  3.1, -2.4,  1.7},
        { 7.8,  0.015, -0.006,  0.004, -4.5,  3.8, -0.9},
        { 1.4, -0.080,  0.050, -0.030,  0.8,  1.2, -0.6},
        { 0.9,  0.110, -0.070,  0.090, -1.1, -0.5,  1.4},
    };
    for (int i = 0; i < 4; i++) {
        h_m(i) = raw_s[i][0];
        h_x(i) = raw_s[i][1]; h_y(i) = raw_s[i][2]; h_z(i) = raw_s[i][3];
        h_vx(i) = raw_s[i][4]; h_vy(i) = raw_s[i][5]; h_vz(i) = raw_s[i][6];
    }
    std::vector<SubtreeExternalPod> full_ext = {
        {0.45 + ext_x_shift, -0.32, 0.28, -0.7, 0.9, -0.4, 2500.0},
        {-0.62, 0.51 - 0.5 * ext_x_shift, -0.44, 0.5, -0.8, 0.6, 1800.0},
    };
#ifdef PLANT_SUBSYS_TDE_HOSTSUB_BUG
    tl_ext_pods.clear();
#else
    tl_ext_pods = full_ext;
#endif
    before_out = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, p.N, full_ext, G);
    const int idx1 = 0, idx2 = 1;
    REAL m1 = h_m(idx1), m2 = h_m(idx2), M = m1 + m2;
    REAL cx = (m1 * h_x(idx1) + m2 * h_x(idx2)) / M;
    REAL cy = (m1 * h_y(idx1) + m2 * h_y(idx2)) / M;
    REAL cz = (m1 * h_z(idx1) + m2 * h_z(idx2)) / M;
    REAL cvx = (m1 * h_vx(idx1) + m2 * h_vx(idx2)) / M;
    REAL cvy = (m1 * h_vy(idx1) + m2 * h_vy(idx2)) / M;
    REAL cvz = (m1 * h_vz(idx1) + m2 * h_vz(idx2)) / M;
    REAL m_rem = m_rem_in;
    EnergyBookkeeping books;
#include "ext_execute_merger.inc"
#ifdef PLANT_MERGE_SIGN_BUG
    books.E_merge = -books.E_merge;
#endif
    h_x(idx1) = cx; h_y(idx1) = cy; h_z(idx1) = cz;
    h_vx(idx1) = cvx + v_kick[0]; h_vy(idx1) = cvy + v_kick[1]; h_vz(idx1) = cvz + v_kick[2];
    h_m(idx1) = m_rem;
    h_m(idx2) = 0.0;
    after_out = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, p.N, full_ext, G);
    books_out = books;
}

void run_subsys_collision_case(REAL m_rem_in, const REAL kick[3], REAL ext_x_shift,
                               ConservedTotals& before_out, ConservedTotals& after_out, EnergyBookkeeping& books_out) {
    const REAL G = 0.004300917270038;
    ParticlesMock p;
    p.N = 4;
    Vec1D h_x(4), h_y(4), h_z(4), h_vx(4), h_vy(4), h_vz(4), h_m(4);
    const REAL m_keep = 13.6, m_gone = 6.3, M_pair = m_keep + m_gone;
    const REAL xr_c[3] = {0.020, -0.015, 0.009};
    const REAL vr_c[3] = {2.2, -1.7, 0.8};
    const REAL d_keep[3] = {-0.0004 * (m_gone / M_pair),  0.0003 * (m_gone / M_pair), -0.0002 * (m_gone / M_pair)};
    const REAL d_gone[3] = { 0.0004 * (m_keep / M_pair), -0.0003 * (m_keep / M_pair),  0.0002 * (m_keep / M_pair)};
    const REAL u_keep[3] = {-18.0 * (m_gone / M_pair),  12.0 * (m_gone / M_pair), -5.0 * (m_gone / M_pair)};
    const REAL u_gone[3] = { 18.0 * (m_keep / M_pair), -12.0 * (m_keep / M_pair),  5.0 * (m_keep / M_pair)};

    h_m(0) = m_keep;
    h_x(0) = xr_c[0] + d_keep[0]; h_y(0) = xr_c[1] + d_keep[1]; h_z(0) = xr_c[2] + d_keep[2];
    h_vx(0) = vr_c[0] + u_keep[0]; h_vy(0) = vr_c[1] + u_keep[1]; h_vz(0) = vr_c[2] + u_keep[2];
    h_m(1) = m_gone;
    h_x(1) = xr_c[0] + d_gone[0]; h_y(1) = xr_c[1] + d_gone[1]; h_z(1) = xr_c[2] + d_gone[2];
    h_vx(1) = vr_c[0] + u_gone[0]; h_vy(1) = vr_c[1] + u_gone[1]; h_vz(1) = vr_c[2] + u_gone[2];
    h_m(2) = 3.5; h_x(2) = 0.025; h_y(2) = -0.011; h_z(2) = 0.014; h_vx(2) = -1.3; h_vy(2) = 2.1; h_vz(2) = -0.7;
    h_m(3) = 1.8; h_x(3) = -0.060; h_y(3) = 0.045; h_z(3) = -0.050; h_vx(3) = 0.6; h_vy(3) = -0.9; h_vz(3) = 1.1;

    std::vector<SubtreeExternalPod> full_ext = {
        {0.50 + ext_x_shift, -0.25, 0.35, -0.5, 0.7, -0.3, 4200.0},
        {-0.40, 0.60 - 0.3 * ext_x_shift, -0.55, 0.9, -0.4, 0.8, 3100.0},
    };
#ifdef PLANT_SUBSYS_TDE_HOSTSUB_BUG
    tl_ext_pods.clear();
#else
    tl_ext_pods = full_ext;
#endif
    before_out = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, p.N, full_ext, G);
    auto sub3_energy = [&]() {
        REAL e = 0.0;
        for (int a = 0; a < 3; a++) {
            if (h_m(a) <= 0.0) continue;
            e += 0.5 * h_m(a) * (h_vx(a) * h_vx(a) + h_vy(a) * h_vy(a) + h_vz(a) * h_vz(a));
            for (int b = a + 1; b < 3; b++) {
                if (h_m(b) <= 0.0) continue;
                const REAL dx = h_x(b) - h_x(a), dy = h_y(b) - h_y(a), dz = h_z(b) - h_z(a);
                e -= G * h_m(a) * h_m(b) / std::sqrt(dx * dx + dy * dy + dz * dz);
            }
        }
        return e;
    };
    const REAL E_sub_before = sub3_energy();
    h_m(0) = M_pair;
    h_x(0) = xr_c[0]; h_y(0) = xr_c[1]; h_z(0) = xr_c[2];
    h_vx(0) = vr_c[0]; h_vy(0) = vr_c[1]; h_vz(0) = vr_c[2];
    h_m(1) = 0.0;
    const REAL E_sub_after = sub3_energy();

    SubCollMock c;
    c.m_keep = m_keep; c.m_gone = m_gone;
    c.dE_int = E_sub_after - E_sub_before;
    for (int q = 0; q < 3; q++) {
        c.d_keep[q] = d_keep[q]; c.d_gone[q] = d_gone[q];
        c.u_keep[q] = u_keep[q]; c.u_gone[q] = u_gone[q];
    }
    c.n_members = 3;
    c.member_pids = {0, 1, 2};
    c.pl_booked = false;

    SubMgrMock mgr;
    mgr.map = {0, 1, 2, 3};
    const int ik = 0, ig = 1;
    REAL m_rem = m_rem_in;
    EnergyBookkeeping books;
#include "ext_subsys_coll_step123.inc"
#include "ext_subsys_coll_step4.inc"
#ifdef PLANT_MERGE_SIGN_BUG
    books.E_merge = -books.E_merge;
#endif
    h_m(ik) = m_rem;
    h_vx(ik) = u[0]; h_vy(ik) = u[1]; h_vz(ik) = u[2];
    h_m(ig) = 0.0;
    after_out = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, p.N, full_ext, G);
    books_out = books;
}

void run_subsys_pn_sd_case(REAL dv_pn, REAL sd_jump_val, REAL coll_dE_val, bool use_mstar_mode,
                           REAL& closure_err_out, ConservedTotals& before_out, ConservedTotals& after_out,
                           EnergyBookkeeping& books_out) {
    const REAL G = 0.004300917270038;
    const int n_sub = 1, nb = 2, start = 0;
    std::vector<std::vector<SavedBodyMock>> saved_bodies(1);
    saved_bodies[0] = {
        {0.01, -0.02, 0.005,  4.0, -3.0,  1.5, 15.0},
        {0.014, -0.018, 0.007, -3.5, 2.8, -1.1, 12.0},
    };
    Vec1D h_x(2), h_y(2), h_z(2), h_vx(2), h_vy(2), h_vz(2), h_m(2);
    h_m(0) = 15.0; h_x(0) = 0.011; h_y(0) = -0.019; h_z(0) = 0.006;
    h_vx(0) = 4.0 + dv_pn; h_vy(0) = -3.0 - 0.5 * dv_pn; h_vz(0) = 1.5 + 0.3 * dv_pn;
    h_m(1) = 12.0; h_x(1) = 0.013; h_y(1) = -0.017; h_z(1) = 0.008;
    h_vx(1) = -3.5 - 0.4 * dv_pn; h_vy(1) = 2.8 + 0.7 * dv_pn; h_vz(1) = -1.1;

    Vec1D x0(2), y0(2), z0(2), vx0(2), vy0(2), vz0(2), m0v(2);
    for (int b = 0; b < 2; b++) {
        x0(b) = saved_bodies[0][(size_t)b].x; y0(b) = saved_bodies[0][(size_t)b].y; z0(b) = saved_bodies[0][(size_t)b].z;
        vx0(b) = saved_bodies[0][(size_t)b].vx; vy0(b) = saved_bodies[0][(size_t)b].vy; vz0(b) = saved_bodies[0][(size_t)b].vz;
        m0v(b) = saved_bodies[0][(size_t)b].m;
    }
    std::vector<SubtreeExternalPod> no_ext;
    before_out = full_totals(x0, y0, z0, vx0, vy0, vz0, m0v, 2, no_ext, G);
    after_out  = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 2, no_ext, G);

    std::vector<REAL> sd_J = {sd_jump_val};
    std::vector<REAL> coll_J = {coll_dE_val};
    std::vector<REAL> pn_J = {(after_out.E - before_out.E) - sd_jump_val - coll_dE_val};
    std::vector<REAL> ext_J = {0.0};
    std::vector<char> mst_J = {use_mstar_mode ? (char)1 : (char)0};
    std::vector<std::vector<SubCollMock>> sub_colls(1);
    EnergyBookkeeping g_energy_books;
    EAttrMock g_eattr;
    SubDummy sub;
    auto log_subsys = [&](const SubDummy&, int, const char*, REAL, int) {};

#include "ext_subsys_esd.inc"
    for (int si = 0; si < n_sub; si++) {
        const std::vector<int> idx = {0, 1};
        const bool pn_active = true;
#include "ext_subsys_epn.inc"
    }
    g_energy_books.E_merge -= coll_J[0];
#ifdef PLANT_PN_SD_SIGN_BUG
    g_energy_books.E_sd = -g_energy_books.E_sd;
#endif
    books_out = g_energy_books;
    closure_err_out = (after_out.E + g_energy_books.total_sink()) - before_out.E;
}

void run_pn1_and_secular_gw_case(REAL dv_scale, REAL shrink_fac,
                                 ConservedTotals& pn_before, ConservedTotals& pn_after, EnergyBookkeeping& pn_books,
                                 ConservedTotals& gw_before, ConservedTotals& gw_after, EnergyBookkeeping& gw_books,
                                 REAL& tri_closure_out) {
    const REAL G = 0.004300917270038;
    std::vector<SubtreeExternalPod> no_ext;
    {
        Vec1D h_x(3), h_y(3), h_z(3), h_vx(3), h_vy(3), h_vz(3), h_m(3);
        h_m(0) = 22.0; h_x(0) = -0.05; h_y(0) = 0.03; h_z(0) = -0.02; h_vx(0) = 5.0; h_vy(0) = -2.0; h_vz(0) = 1.0;
        h_m(1) = 17.0; h_x(1) =  0.04; h_y(1) = -0.06; h_z(1) = 0.03; h_vx(1) = -3.0; h_vy(1) = 4.0; h_vz(1) = -2.5;
        h_m(2) =  1.2; h_x(2) =  0.20; h_y(2) = 0.15; h_z(2) = -0.10; h_vx(2) = 0.4; h_vy(2) = 0.7; h_vz(2) = 0.9;
        pn_before = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 3, no_ext, G);
        const int n_compact = 2;
        const int compact[2] = {0, 1};
        const REAL dvx[2] = {0.15 * dv_scale, -0.11 * dv_scale};
        const REAL dvy[2] = {-0.08 * dv_scale, 0.13 * dv_scale};
        const REAL dvz[2] = {0.06 * dv_scale, -0.05 * dv_scale};
        EnergyBookkeeping g_energy_books;
#include "ext_global_pn1.inc"
#ifdef PLANT_PN_SD_SIGN_BUG
        g_energy_books.E_pn = -g_energy_books.E_pn;
#endif
        pn_after = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 3, no_ext, G);
        pn_books = g_energy_books;
    }
    {
        const int start = 0, idx0 = 0, idx1 = 1, k = 0;
        Vec1D h_x(2), h_y(2), h_z(2), h_vx(2), h_vy(2), h_vz(2), h_m(2);
        h_m(0) = 18.0; h_x(0) = -0.002; h_y(0) = 0.001; h_z(0) = -0.0005; h_vx(0) = 1.5; h_vy(0) = 12.0; h_vz(0) = -3.0;
        h_m(1) = 12.0; h_x(1) =  0.003; h_y(1) = -0.0015; h_z(1) = 0.0008; h_vx(1) = 1.5; h_vy(1) = -18.0; h_vz(1) = 4.5;
        gw_before = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 2, no_ext, G);
        REAL m1_sec = h_m(0), m2_sec = h_m(1), mu_sec = G * (m1_sec + m2_sec);
        const int pn_b = 1;
        REAL p1[3] = {h_x(0), h_y(0), h_z(0)}, v1[3] = {h_vx(0), h_vy(0), h_vz(0)};
        REAL p2[3] = {h_x(1), h_y(1), h_z(1)}, v2[3] = {h_vx(1), h_vy(1), h_vz(1)};
#include "ext_secular_bin_gw.inc"
        const bool led_sec = true, err_log = false;
        const REAL e_sec0 = pair_energy(m1_sec, p1, v1, m2_sec, p2, v2, G);
        const REAL Mtot = m1_sec + m2_sec;
        for (int c = 0; c < 3; c++) {
            const REAL xcm = (m1_sec * p1[c] + m2_sec * p2[c]) / Mtot;
            const REAL dr = (p2[c] - p1[c]) * shrink_fac;
            p1[c] = xcm - (m2_sec / Mtot) * dr;
            p2[c] = xcm + (m1_sec / Mtot) * dr;
        }
        std::vector<REAL> dE_gw(1, 0.0), sec_res(1, 0.0);
        std::vector<EnergyBookkeeping> sec_books(1);
#include "ext_secular_bin_book.inc"
        h_x(0) = p1[0]; h_y(0) = p1[1]; h_z(0) = p1[2];
        h_vx(0) = v1[0]; h_vy(0) = v1[1]; h_vz(0) = v1[2];
        h_x(1) = p2[0]; h_y(1) = p2[1]; h_z(1) = p2[2];
        h_vx(1) = v2[0]; h_vy(1) = v2[1]; h_vz(1) = v2[2];
        EnergyBookkeeping g_energy_books;
        g_energy_books.E_gw += dE_gw[0];
        for (int c = 0; c < 3; c++) {
            g_energy_books.P_sink[c] += sec_books[0].P_sink[c];
            g_energy_books.L_sink[c] += sec_books[0].L_sink[c];
        }
        gw_after = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, 2, no_ext, G);
        gw_books = g_energy_books;

        struct TriSt { REAL booked_gw; REAL dL_gw[3]; };
        TriSt st{dE_gw[0], {-0.1, 0.05, -0.2}};
        EnergyBookkeeping tri_books;
        {
            EnergyBookkeeping& g_energy_books = tri_books;
#include "ext_secular_tri_book.inc"
        }
        const REAL E_tri_before = -100.0, E_tri_after = E_tri_before - st.booked_gw;
        tri_closure_out = (E_tri_after + tri_books.total_sink()) - E_tri_before;
    }
}

void run_sse_case(REAL dm0, REAL dm2, REAL kick_scale,
                  ConservedTotals& before_out, ConservedTotals& after_out, EnergyBookkeeping& books_out) {
    const REAL G = 0.004300917270038;
    std::vector<SubtreeExternalPod> no_ext;
    ParticlesMock p;
    p.N = 5;
    p.x = Vec1D(5); p.y = Vec1D(5); p.z = Vec1D(5);
    p.vx = Vec1D(5); p.vy = Vec1D(5); p.vz = Vec1D(5); p.mass = Vec1D(5);
    const REAL init[5][7] = {
        {25.0, -0.12,  0.08, -0.05,  1.2, -0.8,  0.5},
        { 4.2,  0.05, -0.14,  0.09, -0.6,  1.4, -0.3},
        {16.5,  0.19,  0.11, -0.16,  0.9,  0.4, -1.1},
        { 1.1, -0.24, -0.09,  0.21, -1.5, -0.3,  0.8},
        { 8.7,  0.03,  0.27,  0.13,  0.3, -1.2,  0.6},
    };
    for (int i = 0; i < 5; i++) {
        p.mass(i) = init[i][0];
        p.x(i) = init[i][1]; p.y(i) = init[i][2]; p.z(i) = init[i][3];
        p.vx(i) = init[i][4]; p.vy(i) = init[i][5]; p.vz(i) = init[i][6];
    }
    before_out = full_totals(p.x, p.y, p.z, p.vx, p.vy, p.vz, p.mass, p.N, no_ext, G);
    std::vector<int> touched = {0, 2};
    std::vector<REAL> m_before = {p.mass(0), p.mass(2)};
    std::vector<REAL> v_before = {
        p.vx(0), p.vy(0), p.vz(0),
        p.vx(2), p.vy(2), p.vz(2),
    };
    p.mass(0) += dm0;
    p.vx(0) += 45.0 * kick_scale; p.vy(0) -= 30.0 * kick_scale; p.vz(0) += 15.0 * kick_scale;
    p.mass(2) += dm2;
    p.vx(2) -= 12.0 * kick_scale; p.vy(2) += 22.0 * kick_scale; p.vz(2) -= 18.0 * kick_scale;
    Vec1D& h_x = p.x; Vec1D& h_y = p.y; Vec1D& h_z = p.z;
    Vec1D& h_vx = p.vx; Vec1D& h_vy = p.vy; Vec1D& h_vz = p.vz; Vec1D& h_m = p.mass;
    EnergyBookkeeping books;
#include "ext_sse_ke_pl.inc"
    {
#include "ext_sse_du_book.inc"
    }
#ifdef PLANT_SSE_SIGN_BUG
    books.E_sse = -books.E_sse;
#endif
    after_out = full_totals(p.x, p.y, p.z, p.vx, p.vy, p.vz, p.mass, p.N, no_ext, G);
    books_out = books;
}

void run_escape_and_tidal_case(REAL esc_vel_scale, REAL hdt,
                               ConservedTotals& esc_before, ConservedTotals& esc_after, EnergyBookkeeping& esc_books,
                               ConservedTotals& tid_before, ConservedTotals& tid_after, EnergyBookkeeping& tid_books) {
    const REAL G = 0.004300917270038;
    std::vector<SubtreeExternalPod> no_ext;
    {
        const int N = 4;
        Vec1D h_x(N), h_y(N), h_z(N), h_vx(N), h_vy(N), h_vz(N), h_m(N);
        const REAL st[4][7] = {
            {10.0,  0.02, -0.01,  0.03,  0.5, -0.4,  0.2},
            { 1.8, 12.50, -4.20,  6.10, 18.0, -7.0,  9.0},
            { 6.5, -0.05,  0.04, -0.02, -0.3,  0.6, -0.5},
            { 1.2, -9.80, 11.30, -5.40, -14.0, 15.0, -8.0},
        };
        for (int q = 0; q < N; q++) {
            h_m(q) = st[q][0];
            h_x(q) = st[q][1]; h_y(q) = st[q][2]; h_z(q) = st[q][3];
            h_vx(q) = st[q][4] * ((q == 1 || q == 3) ? esc_vel_scale : REAL(1.0));
            h_vy(q) = st[q][5] * ((q == 1 || q == 3) ? esc_vel_scale : REAL(1.0));
            h_vz(q) = st[q][6] * ((q == 1 || q == 3) ? esc_vel_scale : REAL(1.0));
        }
        esc_before = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, N, no_ext, G);
        EnergyBookkeeping books;
        for (int i : {1, 3}) {
#include "ext_remove_escapers.inc"
            h_m(i) = 0.0;
        }
#ifdef PLANT_TIDAL_ESCAPE_SIGN_BUG
        books.E_escape = -books.E_escape;
#endif
        esc_after = full_totals(h_x, h_y, h_z, h_vx, h_vy, h_vz, h_m, N, no_ext, G);
        esc_books = books;
    }
    {
        const int N = 4;
        Vec1D x(N), y(N), z(N), vx(N), vy(N), vz(N), m(N);
        const REAL st[4][7] = {
            {5.0,  1.2, -0.8,  0.5,  2.1, -1.4,  0.7},
            {3.2, -1.5,  1.1, -0.9, -1.8,  2.3, -0.4},
            {8.4,  0.4,  1.9, -1.3,  0.6, -0.9,  1.5},
            {2.1, -0.7, -1.6,  1.8, -0.5,  0.8, -1.9},
        };
        for (int q = 0; q < N; q++) {
            m(q) = st[q][0];
            x(q) = st[q][1]; y(q) = st[q][2]; z(q) = st[q][3];
            vx(q) = st[q][4]; vy(q) = st[q][5]; vz(q) = st[q][6];
        }
        tid_before = full_totals(x, y, z, vx, vy, vz, m, N, no_ext, G);
        const int type = 2;
        const REAL X0 = 8000.0, X1 = 200.0, X2 = -150.0;
        const REAL vc2 = 220.0 * 220.0, rc2 = 1000.0 * 1000.0, GM = 0.0;
        const REAL R2_ref = X0 * X0 + X1 * X1 + X2 * X2;
        const REAL f_ref = -vc2 / (rc2 + R2_ref);
        const REAL ar0 = f_ref * X0, ar1 = f_ref * X1, ar2 = f_ref * X2;
        REAL dE = 0.0, dP[3] = {0.0, 0.0, 0.0}, dL[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < N; i++) {
            REAL &e = dE, &p0 = dP[0], &p1 = dP[1], &p2 = dP[2], &l0 = dL[0], &l1 = dL[1], &l2 = dL[2];
            [&]() {
#include "ext_tidal_body.inc"
            }();
        }
        EnergyBookkeeping books;
#include "ext_tidal_book.inc"
#ifdef PLANT_TIDAL_ESCAPE_SIGN_BUG
        books.E_tidal = -books.E_tidal;
#endif
        tid_after = full_totals(x, y, z, vx, vy, vz, m, N, no_ext, G);
        tid_books = books;
    }
}
#undef std
#undef double
}  // namespace eb_ad
#endif

static double conservation_rel_err(const eb_d::ConservedTotals& b, const eb_d::ConservedTotals& a,
                                   const eb_d::EnergyBookkeeping& bk) {
    const double scale_E = std::fmax(1.0, std::fabs(b.E) + std::fabs(bk.total_sink()));
    double err = std::fabs((a.E + bk.total_sink()) - b.E) / scale_E;
    double p_scale = 1.0, l_scale = 1.0;
    for (int k = 0; k < 3; k++) {
        p_scale = std::fmax(p_scale, std::fabs(b.P[k]) + std::fabs(bk.P_sink[k]));
        l_scale = std::fmax(l_scale, std::fabs(b.L[k]) + std::fabs(bk.L_sink[k]));
    }
    for (int k = 0; k < 3; k++) {
        err = std::fmax(err, std::fabs((a.P[k] + bk.P_sink[k]) - b.P[k]) / p_scale);
        err = std::fmax(err, std::fabs((a.L[k] + bk.L_sink[k]) - b.L[k]) / l_scale);
    }
    return err;
}

int main(int argc, char** argv) {
    const std::string cfg = (argc > 1) ? argv[1] : "clean";
    const char* bars = std::getenv("COFACTOR_BARS");
    if (!bars || !load_bars(bars, cfg)) return 2;

    // ---------------------------------------------------------------------------------------------------------
    // (a) execute_merger (stellar M=m1+m2, TDE mass loss, BH-BH GW kick + mass loss + HostSubtree external stars)
    // ---------------------------------------------------------------------------------------------------------
    {
        for (int mode = 0; mode < 3; mode++) {
            const double m_rem = (mode == 0) ? 22.0 : ((mode == 1) ? 18.1 : 20.9);
            const double vk0   = (mode == 2) ? 85.0 : 0.0;
            const double vk[3] = {vk0, -0.6 * vk0 + (mode == 2 ? 5.0 : 0.0), 0.4 * vk0 - (mode == 2 ? 3.0 : 0.0)};
            const double xsh   = 0.03 * mode;
            eb_d::ConservedTotals b, a;
            eb_d::EnergyBookkeeping bk;
            eb_d::run_execute_merger_case(m_rem, vk, xsh, b, a, bk);
            double err = conservation_rel_err(b, a, bk);

            // Exact AD derivatives d(E_after + total_sink - E_before) / d(m_rem, v_kick, x_ext) == 0
            double d_dm = 0.0, d_dvk = 0.0, d_dx = 0.0;
#ifdef COFACTOR_DUAL_AD
            auto eval_ad = [&](cofactor::Dual mr, cofactor::Dual v0, cofactor::Dual xs) {
                const cofactor::Dual vkd[3] = {v0, -0.6 * v0 + 5.0, 0.4 * v0 - 3.0};
                eb_ad::ConservedTotals bd, ad;
                eb_ad::EnergyBookkeeping bkd;
                eb_ad::run_execute_merger_case(mr, vkd, xs, bd, ad, bkd);
                return (ad.E + bkd.total_sink()) - bd.E;
            };
            d_dm  = eval_ad(cofactor::Dual(m_rem, 1.0), cofactor::Dual(vk0, 0.0), cofactor::Dual(xsh, 0.0)).d;
            d_dvk = eval_ad(cofactor::Dual(m_rem, 0.0), cofactor::Dual(vk0, 1.0), cofactor::Dual(xsh, 0.0)).d;
            d_dx  = eval_ad(cofactor::Dual(m_rem, 0.0), cofactor::Dual(vk0, 0.0), cofactor::Dual(xsh, 1.0)).d;
#else
            d_dm  = __enzyme_fwddiff<double>((void*)eb_d::ad_res_merger, enzyme_dup, m_rem, 1.0, enzyme_const, vk0, enzyme_const, xsh);
            d_dvk = __enzyme_fwddiff<double>((void*)eb_d::ad_res_merger, enzyme_const, m_rem, enzyme_dup, vk0, 1.0, enzyme_const, xsh);
            d_dx  = __enzyme_fwddiff<double>((void*)eb_d::ad_res_merger, enzyme_const, m_rem, enzyme_const, vk0, enzyme_dup, xsh, 1.0);
#endif
            const double scale = std::fmax(1.0, std::fabs(b.E));
            err = std::fmax(err, std::fmax(std::fabs(d_dm), std::fmax(std::fabs(d_dvk), std::fabs(d_dx))) / scale);
            rec("(a) execute_merger (E_merge, P_sink, L_sink) + HostSubtree external potential + AD d(E+sink)/d(m_rem,v_kick,x_ext) == 0",
                err, "mergers.cpp:execute_merger");
        }
    }

    // ---------------------------------------------------------------------------------------------------------
    // (b) finalize_subsystem_collision (TDE #278 class: 13.6 Msun BH + 6.3 Msun star -> 16.75 Msun inside HostSubtree!)
    // ---------------------------------------------------------------------------------------------------------
    {
        for (int mode = 0; mode < 2; mode++) {
            const double m_rem = (mode == 0) ? 16.75 : 19.1;  // mode 0 = TDE (3.15 Msun lost), mode 1 = BH-BH GW loss + kick
            const double vk0   = (mode == 0) ? 0.0 : 120.0;
            const double vk[3] = {vk0, 0.5 * vk0 - (mode == 1 ? 4.0 : 0.0), -0.7 * vk0 + (mode == 1 ? 2.0 : 0.0)};
            const double xsh   = 0.02 * mode;
            eb_d::ConservedTotals b, a;
            eb_d::EnergyBookkeeping bk;
            eb_d::run_subsys_collision_case(m_rem, vk, xsh, b, a, bk);
            double err = conservation_rel_err(b, a, bk);

            double d_dm = 0.0, d_dvk = 0.0, d_dx = 0.0;
#ifdef COFACTOR_DUAL_AD
            auto eval_ad = [&](cofactor::Dual mr, cofactor::Dual v0, cofactor::Dual xs) {
                const cofactor::Dual vkd[3] = {v0, 0.5 * v0 - 4.0, -0.7 * v0 + 2.0};
                eb_ad::ConservedTotals bd, ad;
                eb_ad::EnergyBookkeeping bkd;
                eb_ad::run_subsys_collision_case(mr, vkd, xs, bd, ad, bkd);
                return (ad.E + bkd.total_sink()) - bd.E;
            };
            d_dm  = eval_ad(cofactor::Dual(m_rem, 1.0), cofactor::Dual(vk0, 0.0), cofactor::Dual(xsh, 0.0)).d;
            d_dvk = eval_ad(cofactor::Dual(m_rem, 0.0), cofactor::Dual(vk0, 1.0), cofactor::Dual(xsh, 0.0)).d;
            d_dx  = eval_ad(cofactor::Dual(m_rem, 0.0), cofactor::Dual(vk0, 0.0), cofactor::Dual(xsh, 1.0)).d;
#else
            d_dm  = __enzyme_fwddiff<double>((void*)eb_d::ad_res_subsys_coll, enzyme_dup, m_rem, 1.0, enzyme_const, vk0, enzyme_const, xsh);
            d_dvk = __enzyme_fwddiff<double>((void*)eb_d::ad_res_subsys_coll, enzyme_const, m_rem, enzyme_dup, vk0, 1.0, enzyme_const, xsh);
            d_dx  = __enzyme_fwddiff<double>((void*)eb_d::ad_res_subsys_coll, enzyme_const, m_rem, enzyme_const, vk0, enzyme_dup, xsh, 1.0);
#endif
            const double scale = std::fmax(1.0, std::fabs(b.E));
            err = std::fmax(err, std::fmax(std::fabs(d_dm), std::fmax(std::fabs(d_dvk), std::fabs(d_dx))) / scale);
            rec("(b) finalize_subsystem_collision (TDE/BH-BH dE_int, dU_ext, m_rem, kick) + HostSubtree external potential + AD == 0",
                err, "mergers.cpp:finalize_subsystem_collision");
        }
    }

    // ---------------------------------------------------------------------------------------------------------
    // (c) subsystem_advance coupled E_sd + E_pn + E_merge (both LogH-PN and MSTAR-PN)
    // ---------------------------------------------------------------------------------------------------------
    {
        for (int mst = 0; mst <= 1; mst++) {
            const double dv_pn = 1.3, sd_j = -18.5, coll_j = 42.0;
            double cerr = 0.0;
            eb_d::ConservedTotals b, a;
            eb_d::EnergyBookkeeping bk;
            eb_d::run_subsys_pn_sd_case(dv_pn, sd_j, coll_j, mst != 0, cerr, b, a, bk);
            double err = conservation_rel_err(b, a, bk);

            double d_dv = 0.0, d_sd = 0.0, d_cj = 0.0;
#ifdef COFACTOR_DUAL_AD
            auto eval_ad = [&](cofactor::Dual dv, cofactor::Dual sj, cofactor::Dual cj) {
                cofactor::Dual ce = 0.0;
                eb_ad::ConservedTotals bd, ad;
                eb_ad::EnergyBookkeeping bkd;
                eb_ad::run_subsys_pn_sd_case(dv, sj, cj, mst != 0, ce, bd, ad, bkd);
                return ce;
            };
            d_dv = eval_ad(cofactor::Dual(dv_pn, 1.0), cofactor::Dual(sd_j, 0.0), cofactor::Dual(coll_j, 0.0)).d;
            d_sd = eval_ad(cofactor::Dual(dv_pn, 0.0), cofactor::Dual(sd_j, 1.0), cofactor::Dual(coll_j, 0.0)).d;
            d_cj = eval_ad(cofactor::Dual(dv_pn, 0.0), cofactor::Dual(sd_j, 0.0), cofactor::Dual(coll_j, 1.0)).d;
#else
            d_dv = __enzyme_fwddiff<double>((void*)eb_d::ad_res_subsys_pn_sd, enzyme_dup, dv_pn, 1.0, enzyme_const, sd_j, enzyme_const, coll_j, enzyme_const, mst);
            d_sd = __enzyme_fwddiff<double>((void*)eb_d::ad_res_subsys_pn_sd, enzyme_const, dv_pn, enzyme_dup, sd_j, 1.0, enzyme_const, coll_j, enzyme_const, mst);
            d_cj = __enzyme_fwddiff<double>((void*)eb_d::ad_res_subsys_pn_sd, enzyme_const, dv_pn, enzyme_const, sd_j, enzyme_dup, coll_j, 1.0, enzyme_const, mst);
#endif
            const double scale = std::fmax(1.0, std::fabs(b.E));
            err = std::fmax(err, std::fmax(std::fabs(d_dv), std::fmax(std::fabs(d_sd), std::fabs(d_cj))) / scale);
            rec("(c) subsystem_advance coupled E_sd + E_pn + E_merge (LogH-PN, MSTAR-PN, SDAR) + AD d(E+sink)/d(sd_J,coll_J,pn_J) == 0",
                err, mst ? "subsystem_advance.cpp:MSTAR-PN" : "subsystem_advance.cpp:LogH-PN");
        }
    }

    // ---------------------------------------------------------------------------------------------------------
    // (d) global_pn1_kick (E_pn) & secular binary/triple inspiral (E_gw)
    // ---------------------------------------------------------------------------------------------------------
    {
        const double dv_s = 1.2, sh_f = 0.82;
        eb_d::ConservedTotals pb, pa, gb, ga;
        eb_d::EnergyBookkeeping pbk, gbk;
        double tri_c = 0.0;
        eb_d::run_pn1_and_secular_gw_case(dv_s, sh_f, pb, pa, pbk, gb, ga, gbk, tri_c);
        double err = std::fmax(conservation_rel_err(pb, pa, pbk),
                               std::fmax(conservation_rel_err(gb, ga, gbk), std::fabs(tri_c) / 100.0));

        double d_dv = 0.0, d_sh = 0.0;
#ifdef COFACTOR_DUAL_AD
        auto eval_ad = [&](cofactor::Dual dvs, cofactor::Dual shf) {
            eb_ad::ConservedTotals pbd, pad, gbd, gad;
            eb_ad::EnergyBookkeeping pbkd, gbkd;
            cofactor::Dual tc = 0.0;
            eb_ad::run_pn1_and_secular_gw_case(dvs, shf, pbd, pad, pbkd, gbd, gad, gbkd, tc);
            return ((pad.E + pbkd.total_sink()) - pbd.E) + ((gad.E + gbkd.total_sink()) - gbd.E) + tc;
        };
        d_dv = eval_ad(cofactor::Dual(dv_s, 1.0), cofactor::Dual(sh_f, 0.0)).d;
        d_sh = eval_ad(cofactor::Dual(dv_s, 0.0), cofactor::Dual(sh_f, 1.0)).d;
#else
        d_dv = __enzyme_fwddiff<double>((void*)eb_d::ad_res_pn1_gw, enzyme_dup, dv_s, 1.0, enzyme_const, sh_f);
        d_sh = __enzyme_fwddiff<double>((void*)eb_d::ad_res_pn1_gw, enzyme_const, dv_s, enzyme_dup, sh_f, 1.0);
#endif
        const double scale = std::fmax(1.0, std::fabs(pb.E) + std::fabs(gb.E));
        err = std::fmax(err, std::fmax(std::fabs(d_dv), std::fabs(d_sh)) / scale);
        rec("(d) global_pn1_kick (E_pn, P_sink, L_sink) & secular binary/triple (E_gw, P_sink, L_sink) + AD d(E+sink)/d(dv,a_post) == 0",
            err, "post_newtonian.cpp+subsystem_advance.cpp");
    }

    // ---------------------------------------------------------------------------------------------------------
    // (e) runtime_sse (E_sse winds + natal kicks + mbar potential_change)
    // ---------------------------------------------------------------------------------------------------------
    {
        const double dm0 = -4.3, dm2 = -2.1, ks = 1.0;
        eb_d::ConservedTotals b, a;
        eb_d::EnergyBookkeeping bk;
        eb_d::run_sse_case(dm0, dm2, ks, b, a, bk);
        double err = conservation_rel_err(b, a, bk);

        double d_dm0 = 0.0, d_dm2 = 0.0, d_ks = 0.0;
#ifdef COFACTOR_DUAL_AD
        auto eval_ad = [&](cofactor::Dual d0, cofactor::Dual d2, cofactor::Dual ksc) {
            eb_ad::ConservedTotals bd, ad;
            eb_ad::EnergyBookkeeping bkd;
            eb_ad::run_sse_case(d0, d2, ksc, bd, ad, bkd);
            return (ad.E + bkd.total_sink()) - bd.E;
        };
        d_dm0 = eval_ad(cofactor::Dual(dm0, 1.0), cofactor::Dual(dm2, 0.0), cofactor::Dual(ks, 0.0)).d;
        d_dm2 = eval_ad(cofactor::Dual(dm0, 0.0), cofactor::Dual(dm2, 1.0), cofactor::Dual(ks, 0.0)).d;
        d_ks  = eval_ad(cofactor::Dual(dm0, 0.0), cofactor::Dual(dm2, 0.0), cofactor::Dual(ks, 1.0)).d;
#else
        d_dm0 = __enzyme_fwddiff<double>((void*)eb_d::ad_res_sse, enzyme_dup, dm0, 1.0, enzyme_const, dm2, enzyme_const, ks);
        d_dm2 = __enzyme_fwddiff<double>((void*)eb_d::ad_res_sse, enzyme_const, dm0, enzyme_dup, dm2, 1.0, enzyme_const, ks);
        d_ks  = __enzyme_fwddiff<double>((void*)eb_d::ad_res_sse, enzyme_const, dm0, enzyme_const, dm2, enzyme_dup, ks, 1.0);
#endif
        const double scale = std::fmax(1.0, std::fabs(b.E));
        err = std::fmax(err, std::fmax(std::fabs(d_dm0), std::fmax(std::fabs(d_dm2), std::fabs(d_ks))) / scale);
        rec("(e) runtime_sse (E_sse, P_sink, L_sink, mbar potential_change) + AD d(E+sink)/d(dm,dv_natal) == 0",
            err, "runtime_sse.cpp:advance_stellar_evolution");
    }

    // ---------------------------------------------------------------------------------------------------------
    // (f) remove_escapers (E_escape) & tidal_kick (E_tidal)
    // ---------------------------------------------------------------------------------------------------------
    {
        const double evs = 1.15, hdt = 0.05;
        eb_d::ConservedTotals eb, ea, tb, ta;
        eb_d::EnergyBookkeeping ebk, tbk;
        eb_d::run_escape_and_tidal_case(evs, hdt, eb, ea, ebk, tb, ta, tbk);
        double err = std::fmax(conservation_rel_err(eb, ea, ebk), conservation_rel_err(tb, ta, tbk));

        double d_ev = 0.0, d_hdt = 0.0;
#ifdef COFACTOR_DUAL_AD
        auto eval_ad = [&](cofactor::Dual ev, cofactor::Dual dt) {
            eb_ad::ConservedTotals ebd, ead, tbd, tad;
            eb_ad::EnergyBookkeeping ebkd, tbkd;
            eb_ad::run_escape_and_tidal_case(ev, dt, ebd, ead, ebkd, tbd, tad, tbkd);
            return ((ead.E + ebkd.total_sink()) - ebd.E) + ((tad.E + tbkd.total_sink()) - tbd.E);
        };
        d_ev  = eval_ad(cofactor::Dual(evs, 1.0), cofactor::Dual(hdt, 0.0)).d;
        d_hdt = eval_ad(cofactor::Dual(evs, 0.0), cofactor::Dual(hdt, 1.0)).d;
#else
        d_ev  = __enzyme_fwddiff<double>((void*)eb_d::ad_res_escape_tidal, enzyme_dup, evs, 1.0, enzyme_const, hdt);
        d_hdt = __enzyme_fwddiff<double>((void*)eb_d::ad_res_escape_tidal, enzyme_const, evs, enzyme_dup, hdt, 1.0);
#endif
        const double scale = std::fmax(1.0, std::fabs(eb.E) + std::fabs(tb.E));
        err = std::fmax(err, std::fmax(std::fabs(d_ev), std::fabs(d_hdt)) / scale);
        rec("(f) remove_escapers (E_escape, P_sink, L_sink) & tidal_kick (E_tidal, P_sink, L_sink) + AD d(E+sink)/d(m_esc,hdt) == 0",
            err, "mergers.cpp:remove_escapers+tidal_field.cpp");
    }

    return cofactor_report(cfg);
}
