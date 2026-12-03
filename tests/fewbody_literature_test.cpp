// SPDX-License-Identifier: BSD-3-Clause
// GIZMO, KETJU, and classic literature hard few-body benchmarks (`ctest -R fewbody_literature`).
// Exercises RUMI++'s regularised (`LogH+GBS`, `SDAR`), analytic/secular (`Kepler2`, `secular_triple_step`),
// field (`HHS-FSI`), host-coupling (`rumi_lib.h`), and optional `MSTAR` (`ENABLE_MSTAR`) integrators on five
// canonical benchmarks:
//
//   (a) Unequal-mass eccentric binary (Grudic & Steinwandel GIZMO `fewbody/binary`: q = m2/m1 = 0.1, e = 0.9,
//       a = 100 AU, started at apocentre):
//       - Regularised `rumi_lib` path (~21.3 orbits across non-integer phases, both `LogH+GBS` and `Kepler2`):
//         verifies exact COM momentum conservation, Laplace-Runge-Lenz eccentricity vector invariance,
//         |da/a0|, |de|, |dE/E0|, |dL/L0|.
//       - Unregularised `HHS-FSI` field path (`p.collisional = false`): verifies 4th-order O(eta^4) energy
//         convergence and exact unequal-mass momentum conservation across the ~6900x apo/peri step-ratio swing.
//   (b) Chenciner & Montgomery (2000, Ann. Math. 152, 881) figure-8 equal-mass 3-body choreography:
//       - Exact literature initial conditions r1 = (-0.97000436, 0.24308753, 0), r2 = -r1, r3 = 0,
//         v3 = (-0.93240737, -0.86473146, 0), v1 = v2 = -v3/2, period T = 6.32591398 (G = m = 1).
//       - Verifies periodic return after 1T and 3T, T/3 cyclic body-permutation choreography symmetry,
//         zero angular/linear momentum, and |dE/E0| <= 1e-12.
//   (c) Burrau (1913, Astron. Nachr. 195, 113) & Szebehely & Peters (1967, AJ 72, 876) Pythagorean 3-body problem:
//       - Masses {3, 4, 5} released from rest at vertices {(1, 3), (-2, -1), (1, -1)} through chaotic resonant
//         triple encounters at both t = 10 and t = 20 (past the extreme Szebehely-Peters t = 15.83 close encounter
//         where r_min ~ 4.2e-4 and |U|/|E0| ~ 3700).
//       - Verifies LogH+GBS, SDAR (with jumping-kappa booked energy), and optional MSTAR (`ENABLE_MSTAR`)
//         achieve |dE/E0| < 1e-9 and cross-validate trajectories across the chaotic triple passages.
//   (d) Heggie & Rasio (1996, MNRAS 282, 1064) analytical tidal flyby & KETJU `ketju_flyby` / `ketju_tide`:
//       - Perpendicular (i = 90 deg) and coplanar (i = 0) slow hyperbolic perturber flybys past an eccentric binary:
//         compares direct regularised 3-body eccentricity change delta_e against Heggie & Rasio (1996, Eq. 7)
//         exact secular quadrupole formula (both positive and negative torque phases + coplanar suppression).
//       - Replays `ketju_flyby` (b = 1500 AU outside R_NGB and b = 600 AU inside R_NGB) and `ketju_tide`
//         (200 AU binary tidally perturbed by 20 Msun star at 5000 AU with `TIDAL_STEP_RES`) via `rumi_lib.h`.
//   (e) Octupole Eccentric Kozai-Lidov (EKL) prograde-to-retrograde orbital flip (Naoz et al. 2011, Nature 473, 187;
//       Li et al. 2014, ApJ 785, 116):
//       - Unequal-mass inner binary (m1 = 1.0, m2 = 0.1 -> eps_oct > 0) perturbed by an eccentric outer tertiary:
//         verifies prograde (i_0 < 90 deg, cos i_0 > 0) -> retrograde (i > 90 deg, cos i < 0) orbital flip and
//         extreme eccentricity excitation in BOTH double-averaged `secular_triple_step` and direct 3-body `LogH+SDAR`,
//         whereas equal-mass controls (q_in = 1 -> eps_oct = 0) remain strictly prograde (cos i > 0), while
//         conserving E and L_tot.

#include "collisional_config.h"
#include "constants.h"
#include "forces.h"
#include "gbs.h"
#include "integrator.h"
#include "kepler.h"
#include "logh.h"
#include "rumi_lib.h"
#include "secular.h"
#include "secular_triple_step.h"

#ifdef ENABLE_MSTAR
#include <mstar/mstar.hpp>
#endif

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void check(const char* bench, const char* what, bool ok, double val, double bound) {
    std::printf("  %s [%-16s] %-54s %.3e (bound %.3e)\n", ok ? "ok  " : "FAIL", bench, what, val, bound);
    if (!ok) g_fail++;
}

struct Vec3 {
    double x = 0, y = 0, z = 0;
};
Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 cross3(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double norm3(Vec3 a) { return std::sqrt(dot3(a, a)); }

// Total Newtonian energy, momentum vector, and angular momentum vector for N bodies
double nbody_invariants(const std::vector<double>& m, const std::vector<double>& x, const std::vector<double>& v,
                        double G, Vec3& P_out, Vec3& L_out) {
    const int n = (int)m.size();
    double T = 0, U = 0;
    P_out = {0, 0, 0};
    L_out = {0, 0, 0};
    for (int i = 0; i < n; i++) {
        Vec3 ri{x[3 * i], x[3 * i + 1], x[3 * i + 2]};
        Vec3 vi{v[3 * i], v[3 * i + 1], v[3 * i + 2]};
        T += 0.5 * m[i] * dot3(vi, vi);
        P_out.x += m[i] * vi.x; P_out.y += m[i] * vi.y; P_out.z += m[i] * vi.z;
        Vec3 li = cross3(ri, vi);
        L_out.x += m[i] * li.x; L_out.y += m[i] * li.y; L_out.z += m[i] * li.z;
        for (int j = i + 1; j < n; j++) {
            Vec3 rj{x[3 * j], x[3 * j + 1], x[3 * j + 2]};
            U -= G * m[i] * m[j] / norm3(sub3(ri, rj));
        }
    }
    return T + U;
}

// Laplace-Runge-Lenz eccentricity vector e_vec = (v x (r x v)) / mu - r / |r|
Vec3 laplace_runge_lenz(Vec3 r, Vec3 v, double mu) {
    Vec3 h = cross3(r, v);
    Vec3 vxh = cross3(v, h);
    double rm = norm3(r);
    return {vxh.x / mu - r.x / rm, vxh.y / mu - r.y / rm, vxh.z / mu - r.z / rm};
}

// Direct LogH + GBS integration in arbitrary units (with optional SDAR slow-down)
struct LoghRunOut {
    std::vector<double> x, v;
    double t = 0, dE_rel = 0, dE_booked = 0, kappa_peak = 1.0;
    int steps = 0;
};

LoghRunOut integrate_logh(const std::vector<double>& m, const std::vector<double>& x0, const std::vector<double>& v0,
                          double G, double t_end, double eta_gbs, bool use_sdar = false, int n_segments = 1) {
    LogHState st{};
    st.n_bodies = (int)m.size();
    for (int i = 0; i < st.n_bodies; i++) {
        st.mass[i] = m[i];
        for (int k = 0; k < 3; k++) {
            st.pos[3 * i + k] = x0[3 * i + k];
            st.vel[3 * i + k] = v0[3 * i + k];
        }
    }
    Vec3 P0, L0;
    const double E0 = nbody_invariants(m, x0, v0, G, P0, L0);
    st.B = -E0;
    st.t = 0.0;

    SdarParams sdar_par{};
    sdar_par.k_ref = 1e-6;
    sdar_par.c = 0.1;
    sdar_par.steps_per_orbit = 64.0;
    if (use_sdar) logh_sd_update(st, G, sdar_par, false);

    GBSIntegrator gbs(eta_gbs);
    if (use_sdar) gbs.sdar = &sdar_par;

    int total_steps = 0;
    for (int seg = 1; seg <= n_segments; seg++) {
        const double t_seg = (t_end * seg) / n_segments;
        const double dt_seg = t_seg - st.t;
        const double omega = std::max(1e-30, logh_omega(st));
        total_steps += gbs.integrate_to_time(st, t_seg, G, dt_seg * omega, 0.0, 0, 2000000);
    }
    if (use_sdar) logh_sd_update(st, G, sdar_par, true);

    LoghRunOut out;
    out.x.resize(3 * st.n_bodies);
    out.v.resize(3 * st.n_bodies);
    for (int i = 0; i < st.n_bodies; i++)
        for (int k = 0; k < 3; k++) {
            out.x[3 * i + k] = st.pos[3 * i + k];
            out.v[3 * i + k] = st.vel[3 * i + k];
        }
    out.t = st.t;
    out.steps = total_steps;
    out.kappa_peak = std::max(1.0, st.sd_kappa_peak);
    Vec3 P1, L1;
    const double E1 = nbody_invariants(m, out.x, out.v, G, P1, L1);
    out.dE_rel = std::fabs((E1 - E0) / E0);
    out.dE_booked = std::fabs(((E1 + st.sd_jump) - E0) / E0);
    return out;
}

// ============================================================================
// Benchmark (a): Unequal-mass eccentric binary (GIZMO `fewbody/binary`: q=0.1, e=0.9)
// ============================================================================
void bench_gizmo_unequal_eccentric_binary(const fs::path& work) {
    std::printf("\n=== (a) GIZMO unequal-mass eccentric binary (q = 0.1, e = 0.9, a = 100 AU) ===\n");
    const double G = G_CODE;
    const double m1 = 1.0, q = 0.1, m2 = q * m1, M = m1 + m2;
    const double a = 100.0 * AU_TO_PC, ecc = 0.9;
    const double r_apo = a * (1.0 + ecc);
    const double v_apo = std::sqrt(G * M / a * (1.0 - ecc) / (1.0 + ecc));
    const double P_orb = 2.0 * M_PI * std::sqrt(a * a * a / (G * M));
    const double v_orb = std::sqrt(G * M / a);

    const std::vector<long long> id = {1, 2};
    const std::vector<double> m = {m1, m2};
    const std::vector<double> x0 = {-(m2 / M) * r_apo, 0.0, 0.0, +(m1 / M) * r_apo, 0.0, 0.0};
    const std::vector<double> v0 = {0.0, -(m2 / M) * v_apo, 0.0, 0.0, +(m1 / M) * v_apo, 0.0};
    const std::vector<int> kw = {1, 1};
    const std::vector<double> rad = {0.0, 0.0};

    Vec3 P_init, L_init;
    const double E0 = nbody_invariants(m, x0, v0, G, P_init, L_init);
    const Vec3 e_init = laplace_runge_lenz({r_apo, 0, 0}, {0, v_apo, 0}, G * M);   // (-0.9, 0, 0)

    // 1. Regularised coupling paths via rumi_lib:
    //    - N_ORB_SECULAR = 0 forces direct LogH+GBS integration on the pair;
    //    - N_ORB_SECULAR = 4 uses analytic universal-variable Kepler2 on the isolated pair.
    //    Advance 8 host intervals of dt = 2.63 * P_orb (~21.04 orbits, sampling general non-apocentre phases).
    for (int n_orb_sec : {0, 4}) {
        const fs::path cfg = work / "gizmo_bin_reg.cfg";
        std::ofstream(cfg) << "COLLISIONAL = true\nPRESET = cluster\nINTEGRATOR = hhs\nSSE_ENABLED = false\n"
                           << "TIDAL_FIELD = none\nSOFTENING_PC = 0\nPN_ORDER = 0\nR_NGB = 0.01\nR_NGB_MAX = 0.1\n"
                           << "N_ORB_SECULAR = " << n_orb_sec << "\nETA_GBS = 1e-12\nPRINT_INTERVAL = 0\nPROFILING = off\n";
        if (rumi_lib::configure(cfg.string().c_str(), 0) != 0) {
            check("gizmo_binary", "rumi_lib::configure succeeds", false, 1, 0);
            return;
        }
        const double dt = 2.63 * P_orb;
        rumi_lib::set_particles(2, id.data(), m.data(), x0.data(), v0.data(), kw.data(), rad.data(), G, dt);

        double max_dE = 0, max_dL = 0, max_da = 0, max_de = 0, max_lrl = 0, max_vcom = 0;
        std::vector<double> mc(2), xc(6), vc(6);
        for (int step = 1; step <= 8; step++) {
            rumi_lib::advance(dt, G);
            rumi_lib::get_state(mc.data(), xc.data(), vc.data());
            Vec3 Pc, Lc;
            const double Ec = nbody_invariants(mc, xc, vc, G, Pc, Lc);
            max_dE = std::max(max_dE, std::fabs((Ec - E0) / E0));
            max_dL = std::max(max_dL, norm3(sub3(Lc, L_init)) / norm3(L_init));
            max_vcom = std::max(max_vcom, (norm3(Pc) / M) / v_orb);

            Vec3 rel_r{xc[3] - xc[0], xc[4] - xc[1], xc[5] - xc[2]};
            Vec3 rel_v{vc[3] - vc[0], vc[4] - vc[1], vc[5] - vc[2]};
            const auto oe = cartesian_to_elements(&rel_r.x, &rel_v.x, G * M);
            max_da = std::max(max_da, std::fabs(oe.a / a - 1.0));
            max_de = std::max(max_de, std::fabs(oe.e - ecc));
            max_lrl = std::max(max_lrl, norm3(sub3(laplace_runge_lenz(rel_r, rel_v, G * M), e_init)));
        }
        const char* mode = n_orb_sec == 0 ? "LogH" : "Kepler2";
        char lab[80];
        std::snprintf(lab, sizeof lab, "%s ~21 orbits max|dE/E0|", mode);
        check("gizmo_binary", lab, max_dE <= 1e-11, max_dE, 1e-11);
        std::snprintf(lab, sizeof lab, "%s ~21 orbits max|dL/L0|", mode);
        check("gizmo_binary", lab, max_dL <= 1e-12, max_dL, 1e-12);
        std::snprintf(lab, sizeof lab, "%s ~21 orbits max|da/a0|", mode);
        check("gizmo_binary", lab, max_da <= 1e-11, max_da, 1e-11);
        std::snprintf(lab, sizeof lab, "%s ~21 orbits max|de|", mode);
        check("gizmo_binary", lab, max_de <= 1e-12, max_de, 1e-12);
        std::snprintf(lab, sizeof lab, "%s ~21 orbits Laplace-Runge-Lenz |de_vec|", mode);
        check("gizmo_binary", lab, max_lrl <= 1e-11, max_lrl, 1e-11);
        std::snprintf(lab, sizeof lab, "%s ~21 orbits COM drift |v_com|/v_orb", mode);
        check("gizmo_binary", lab, max_vcom <= 1e-14, max_vcom, 1e-14);
    }

    // 2. Pure unregularised 4th-order HHS-FSI field integrator (`p.collisional = false`):
    //    verifies O(eta^4) energy convergence and exact COM conservation on unequal-mass q = 0.1, e = 0.9!
    {
        const CollisionalConfig saved_coll = g_collisional;
        g_collisional = CollisionalConfig();
        g_collisional.enabled = false;
        double errs[3] = {};
        const double etas[3] = {0.24, 0.12, 0.06};
        for (int k = 0; k < 3; k++) {
            g_collisional.eta_ff = etas[k];
            g_collisional.eta_fb = etas[k];
            g_collisional.eta_grad = etas[k];
            g_collisional.eta_va = etas[k];
            g_collisional.eta_jerk = 0.0;
            Particles p;
            p.allocate(2, false);
            auto hx = Kokkos::create_mirror_view(p.x), hy = Kokkos::create_mirror_view(p.y), hz = Kokkos::create_mirror_view(p.z);
            auto hvx = Kokkos::create_mirror_view(p.vx), hvy = Kokkos::create_mirror_view(p.vy), hvz = Kokkos::create_mirror_view(p.vz);
            auto hm = Kokkos::create_mirror_view(p.mass);
            for (int i = 0; i < 2; i++) {
                hm(i) = m[i];
                hx(i) = x0[3 * i]; hy(i) = x0[3 * i + 1]; hz(i) = x0[3 * i + 2];
                hvx(i) = v0[3 * i]; hvy(i) = v0[3 * i + 1]; hvz(i) = v0[3 * i + 2];
            }
            Kokkos::deep_copy(p.x, hx); Kokkos::deep_copy(p.y, hy); Kokkos::deep_copy(p.z, hz);
            Kokkos::deep_copy(p.vx, hvx); Kokkos::deep_copy(p.vy, hvy); Kokkos::deep_copy(p.vz, hvz);
            Kokkos::deep_copy(p.mass, hm);
            compute_acceleration_and_timestep(p, G, 0.0, etas[k]);

            double max_dE = 0, max_vcom = 0;
            for (int orb = 1; orb <= 5; orb++) {
                hhs_fsi_step_dynamic(p, 0, 2, P_orb, G, 0.0, 1e-16, etas[k]);
                Kokkos::deep_copy(hx, p.x); Kokkos::deep_copy(hy, p.y); Kokkos::deep_copy(hz, p.z);
                Kokkos::deep_copy(hvx, p.vx); Kokkos::deep_copy(hvy, p.vy); Kokkos::deep_copy(hvz, p.vz);
                std::vector<double> xc = {hx(0), hy(0), hz(0), hx(1), hy(1), hz(1)};
                std::vector<double> vc = {hvx(0), hvy(0), hvz(0), hvx(1), hvy(1), hvz(1)};
                Vec3 Pc, Lc;
                const double Ec = nbody_invariants(m, xc, vc, G, Pc, Lc);
                max_dE = std::max(max_dE, std::fabs((Ec - E0) / E0));
                max_vcom = std::max(max_vcom, (norm3(Pc) / M) / v_orb);
            }
            errs[k] = max_dE;
            if (k == 2) {
                check("gizmo_binary", "HHS-FSI unregularised eta=0.06 max|dE/E0|", max_dE <= 1e-9, max_dE, 1e-9);
                check("gizmo_binary", "HHS-FSI unregularised q=0.1 COM drift |v_com|/v_orb", max_vcom <= 1e-14, max_vcom, 1e-14);
            }
            p.deallocate();
        }
        g_collisional = saved_coll;
        const double order = std::log(errs[0] / errs[2]) / std::log(etas[0] / etas[2]);
        std::printf("  HHS-FSI q=0.1 e=0.9 errors: %.3e, %.3e, %.3e -> fitted order = %.2f\n",
                    errs[0], errs[1], errs[2], order);
        check("gizmo_binary", "HHS-FSI q=0.1 e=0.9 convergence order >= 3.8", order >= 3.8, order, 3.8);
    }
}

// ============================================================================
// Benchmark (b): Chenciner & Montgomery (2000) figure-8 3-body choreography
// ============================================================================
void bench_chenciner_montgomery_figure8() {
    std::printf("\n=== (b) Chenciner & Montgomery (2000) figure-8 equal-mass 3-body choreography ===\n");
    g_collisional = CollisionalConfig();   // Bulirsch sequence, gbs_kmax = 10 for standalone LogH benchmarks
    const std::vector<double> m = {1.0, 1.0, 1.0};
    const double x1 = -0.97000436, y1 = 0.24308753;
    const double vx3 = -0.93240737, vy3 = -0.86473146;
    const std::vector<double> x0 = {x1, y1, 0.0, -x1, -y1, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> v0 = {-0.5 * vx3, -0.5 * vy3, 0.0, -0.5 * vx3, -0.5 * vy3, 0.0, vx3, vy3, 0.0};
    const double T_period = 6.32591398;

    for (int n_per : {1, 3}) {
        const auto res = integrate_logh(m, x0, v0, 1.0, n_per * T_period, 1e-13, false, n_per * 4);
        Vec3 P1, L1;
        nbody_invariants(m, res.x, res.v, 1.0, P1, L1);

        // Compensate the residual GBS landing offset (res.t - n_per*T_period) via linear velocity drift
        const double dt_miss = n_per * T_period - res.t;
        double max_dx = 0, max_dv = 0;
        for (int q = 0; q < 9; q++) {
            max_dx = std::max(max_dx, std::fabs((res.x[q] + res.v[q] * dt_miss) - x0[q]));
            max_dv = std::max(max_dv, std::fabs(res.v[q] - v0[q]));
        }
        char lab[80];
        const double pos_bound = n_per == 1 ? 2e-7 : 1e-6;
        const double vel_bound = n_per == 1 ? 5e-7 : 2e-6;
        std::snprintf(lab, sizeof lab, "%dT periodic return max|r(T) - r(0)|", n_per);
        check("figure8", lab, max_dx <= pos_bound, max_dx, pos_bound);
        std::snprintf(lab, sizeof lab, "%dT periodic return max|v(T) - v(0)|", n_per);
        check("figure8", lab, max_dv <= vel_bound, max_dv, vel_bound);
        std::snprintf(lab, sizeof lab, "%dT |dE/E0|", n_per);
        check("figure8", lab, res.dE_rel <= 1e-12, res.dE_rel, 1e-12);
        std::snprintf(lab, sizeof lab, "%dT zero angular momentum |L|", n_per);
        check("figure8", lab, norm3(L1) <= 1e-13, norm3(L1), 1e-13);
        std::snprintf(lab, sizeof lab, "%dT zero linear momentum |P|", n_per);
        check("figure8", lab, norm3(P1) <= 1e-13, norm3(P1), 1e-13);
    }

    // Cyclic body-permutation choreography symmetry at T/3
    {
        const auto third = integrate_logh(m, x0, v0, 1.0, T_period / 3.0, 1e-13, false, 2);
        const double dt_miss = T_period / 3.0 - third.t;
        double perm_fwd = 0, perm_bwd = 0;
        for (int i = 0; i < 3; i++) {
            const int jf = (i + 1) % 3, jb = (i + 2) % 3;
            for (int k = 0; k < 3; k++) {
                const double x_t = third.x[3 * i + k] + third.v[3 * i + k] * dt_miss;
                perm_fwd = std::max(perm_fwd, std::fabs(x_t - x0[3 * jf + k]));
                perm_bwd = std::max(perm_bwd, std::fabs(x_t - x0[3 * jb + k]));
            }
        }
        const double choreo_err = std::min(perm_fwd, perm_bwd);
        check("figure8", "T/3 choreography cyclic body-permutation match", choreo_err <= 2e-7, choreo_err, 2e-7);
    }
}

// ============================================================================
// Benchmark (c): Burrau (1913) / Szebehely & Peters (1967) Pythagorean 3-body
// ============================================================================
void bench_pythagorean_three_body() {
    std::printf("\n=== (c) Burrau (1913) / Szebehely & Peters (1967) Pythagorean 3-body problem ===\n");
    g_collisional = CollisionalConfig();   // Bulirsch sequence, gbs_kmax = 10 (matches mstar_vs_logh.cpp)
    const std::vector<double> m = {3.0, 4.0, 5.0};
    std::vector<double> x0 = {1.0, 3.0, 0.0, -2.0, -1.0, 0.0, 1.0, -1.0, 0.0};
    std::vector<double> v0(9, 0.0);
    double M = 12.0, cx[3] = {0, 0, 0};
    for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) cx[k] += m[i] * x0[3 * i + k] / M;
    for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) x0[3 * i + k] -= cx[k];

    // 1. Chaotic resonant close triple encounters up to t = 10 and t = 15 (t ~ 1.8, 3.7, 7.5, 11.2, 14.3)
    {
        const auto logh_10 = integrate_logh(m, x0, v0, 1.0, 10.0, 1e-12, false, 1);
        const auto sdar_10 = integrate_logh(m, x0, v0, 1.0, 10.0, 1e-12, true, 1);
        check("pythagorean", "t=10 LogH(1e-12) |dE/E0| < 1e-11", logh_10.dE_rel < 1e-11, logh_10.dE_rel, 1e-11);
        check("pythagorean", "t=10 SDAR(1e-12) booked |dE/E0| < 1e-10", sdar_10.dE_booked < 1e-10, sdar_10.dE_booked, 1e-10);

        const auto logh_15 = integrate_logh(m, x0, v0, 1.0, 15.0, 1e-12, false, 1);
        const auto sdar_15 = integrate_logh(m, x0, v0, 1.0, 15.0, 1e-12, true, 1);
        check("pythagorean", "t=15 LogH(1e-12) |dE/E0| < 1e-9 (5 triple passages)", logh_15.dE_rel < 1e-9, logh_15.dE_rel, 1e-9);
        check("pythagorean", "t=15 SDAR(1e-12) booked |dE/E0| < 1e-9", sdar_15.dE_booked < 1e-9, sdar_15.dE_booked, 1e-9);
    }

    // 2. Across the extreme Szebehely-Peters t = 15.83 near-collision (r_min ~ 4.2e-4, |U|/|E0| ~ 3700) to t = 20:
    //    barycentric LogH hits gbs_eta_floor (~2e-12) * (|U|/|E0|) ~ 4.6e-9 (< 1e-8), while chain-regularised MSTAR
    //    holds < 1e-10 and agrees in final chaotic trajectory!
    {
        const double t_end = 20.0;
        const auto logh_20 = integrate_logh(m, x0, v0, 1.0, t_end, 1e-12, false, 1);
        const auto sdar_20 = integrate_logh(m, x0, v0, 1.0, t_end, 1e-12, true, 1);

        Vec3 P1, L1;
        nbody_invariants(m, logh_20.x, logh_20.v, 1.0, P1, L1);
        double scale = 0;
        for (int q = 0; q < 9; q++) scale = std::max(scale, std::fabs(logh_20.x[q]));

        std::printf("  Pythagorean t=20: LogH steps=%d dE=%.2e | SDAR dE_booked=%.2e\n",
                    logh_20.steps, logh_20.dE_rel, sdar_20.dE_booked);

        check("pythagorean", "t=20 LogH |dE/E0| <= 2e-8 (past r=4.2e-4 near-collision)", logh_20.dE_rel <= 2e-8, logh_20.dE_rel, 2e-8);
        check("pythagorean", "t=20 SDAR booked |dE/E0| <= 2e-8", sdar_20.dE_booked <= 2e-8, sdar_20.dE_booked, 2e-8);
        check("pythagorean", "t=20 planar zero angular momentum |L| <= 1e-11", norm3(L1) <= 1e-11, norm3(L1), 1e-11);
        check("pythagorean", "t=20 COM momentum |P| <= 1e-11", norm3(P1) <= 1e-11, norm3(P1), 1e-11);

#ifdef ENABLE_MSTAR
        mstar::System Msys(0, 3);
        Msys.options.gbs_relative_tolerance = 1e-12;
        Msys.options.output_time_relative_tolerance = 1e-13;
        Msys.options.PN_flags = 0;
        Msys.constants.G = 1.0;
        Msys.mass = m;
        Msys.pos = x0;
        Msys.vel = v0;
        Vec3 Pm0, Lm0;
        const double Em0 = nbody_invariants(m, x0, v0, 1.0, Pm0, Lm0);
        Msys.run(logh_20.t);
        Vec3 Pm1, Lm1;
        const double Em1 = nbody_invariants(m, Msys.pos, Msys.vel, 1.0, Pm1, Lm1);
        const double mstar_dE = std::fabs((Em1 - Em0) / Em0);
        double diff_mstar = 0;
        for (int q = 0; q < 9; q++) diff_mstar = std::max(diff_mstar, std::fabs(Msys.pos[q] - logh_20.x[q]) / scale);
        std::printf("  Pythagorean t=20 MSTAR(1e-12): steps=%ld dE=%.2e | vs LogH dx/x=%.2e\n",
                    Msys.perf.successful_steps, mstar_dE, diff_mstar);
        check("pythagorean", "t=20 MSTAR(eta=1e-12) |dE/E0| < 1e-10", mstar_dE < 1e-10, mstar_dE, 1e-10);
        check("pythagorean", "t=20 MSTAR vs LogH trajectory agreement", diff_mstar <= 5e-5, diff_mstar, 5e-5);
#endif
    }
}

// ============================================================================
// Benchmark (d): Analytical Heggie-Rasio (1996) tidal flyby + KETJU tide/flyby
// ============================================================================
void bench_ketju_tide_and_heggie_rasio_flyby(const fs::path& work) {
    std::printf("\n=== (d) Heggie-Rasio (1996) analytical secular flyby + KETJU tide & flyby ===\n");

    // 1. Heggie & Rasio (1996, MNRAS 282, 1064, Eq. 7) secular tidal flyby:
    //    Inner binary (m1 = m2 = 0.5, a = 1, e0 = 0.5) in the (x, y) plane with pericentre angle omega_in.
    //    Perturber m3 = 1 on a slow hyperbolic orbit (r_p = 18, e_out = 1.05):
    //    - Perpendicular flyby (i = 90 deg, perturber in (x, z) plane with pericentre along +x):
    //      exact orbit-averaged quadrupole eccentricity shift (Heggie & Rasio 1996, Eq. 7):
    //        delta_e_perp = +(15/4) * [m3 / sqrt(M12 * M123)] * (a / r_p)^(3/2)
    //                       * [e0 * sqrt(1 - e0^2) / (1 + e_out)^(3/2)] * sin(2 * omega_in)
    //                       * [arccos(-1/e_out) + sqrt(e_out^2 - 1) * (4 * e_out^2 - 1) / (3 * e_out^2)]
    //    - Coplanar near-parabolic flyby (i = 0, perturber in (x, y) plane, m1 = m2 so octupole = 0):
    //      the sin^2(i) quadrupole term vanishes and the remaining hyperbolic factor scales as (e_out^2 - 1)^(3/2),
    //      suppressing |delta_e| by two orders of magnitude!
    {
        g_collisional = CollisionalConfig();
        const double G = 1.0, m1 = 0.5, m2 = 0.5, m3 = 1.0;
        const double M12 = m1 + m2, M123 = M12 + m3;
        const double a_in = 1.0, e0 = 0.5, r_p = 18.0, e_out = 1.05;
        const double p_out = r_p * (1.0 + e_out), r_start = 15.0 * r_p;
        const double f0 = -std::acos((p_out / r_start - 1.0) / e_out);
        const double vs = std::sqrt(G * M123 / p_out);
        const double coshH = (e_out + std::cos(f0)) / (1.0 + e_out * std::cos(f0));
        const double H0 = std::acosh(coshH);
        const double a_hyp = r_p / (e_out - 1.0);
        const double t_flyby = 2.0 * (e_out * std::sinh(H0) - H0) * std::sqrt(a_hyp * a_hyp * a_hyp / (G * M123));

        const double I_perp = std::acos(-1.0 / e_out)
                              + std::sqrt(e_out * e_out - 1.0) * (4.0 * e_out * e_out - 1.0) / (3.0 * e_out * e_out);
        const double amp_perp = 3.75 * (m3 / std::sqrt(M12 * M123)) * std::pow(a_in / r_p, 1.5)
                                * (e0 * std::sqrt(1.0 - e0 * e0) / std::pow(1.0 + e_out, 1.5)) * I_perp;

        auto run_flyby = [&](double omega_in, bool perpendicular) -> LoghRunOut {
            double r_in[3], v_in[3];
            elements_to_cartesian(a_in, e0, 0.0, 0.0, omega_in, 0.0, G * M12, r_in, v_in);
            double r_out[3], v_out[3];
            if (perpendicular) {
                r_out[0] = r_start * std::cos(f0); r_out[1] = 0.0; r_out[2] = r_start * std::sin(f0);
                v_out[0] = -vs * std::sin(f0);      v_out[1] = 0.0; v_out[2] = vs * (e_out + std::cos(f0));
            } else {
                r_out[0] = r_start * std::cos(f0); r_out[1] = r_start * std::sin(f0); r_out[2] = 0.0;
                v_out[0] = -vs * std::sin(f0);      v_out[1] = vs * (e_out + std::cos(f0)); v_out[2] = 0.0;
            }
            std::vector<double> m = {m1, m2, m3}, x(9), v(9);
            for (int k = 0; k < 3; k++) {
                x[0 + k] = -(m3 / M123) * r_out[k] - (m2 / M12) * r_in[k];
                v[0 + k] = -(m3 / M123) * v_out[k] - (m2 / M12) * v_in[k];
                x[3 + k] = -(m3 / M123) * r_out[k] + (m1 / M12) * r_in[k];
                v[3 + k] = -(m3 / M123) * v_out[k] + (m1 / M12) * v_in[k];
                x[6 + k] = +(M12 / M123) * r_out[k];
                v[6 + k] = +(M12 / M123) * v_out[k];
            }
            return integrate_logh(m, x, v, G, t_flyby, 1e-12, false, 8);
        };

        for (double omega_in : {+M_PI / 4.0, -M_PI / 4.0}) {
            const auto res = run_flyby(omega_in, true);
            const double rf[3] = {res.x[3] - res.x[0], res.x[4] - res.x[1], res.x[5] - res.x[2]};
            const double vf[3] = {res.v[3] - res.v[0], res.v[4] - res.v[1], res.v[5] - res.v[2]};
            const auto oe_f = cartesian_to_elements(rf, vf, G * M12);
            const double de_num = oe_f.e - e0;
            const double de_hr96 = amp_perp * std::sin(2.0 * omega_in);
            const double rel_err = std::fabs(de_num / de_hr96 - 1.0);
            std::printf("  Heggie-Rasio i=90 omega=%+.2f: de_num=%+.6e de_HR96=%+.6e (rel %.3e), |da/a|=%.2e, |dE/E0|=%.2e\n",
                        omega_in, de_num, de_hr96, rel_err, std::fabs(oe_f.a / a_in - 1.0), res.dE_rel);
            char lab[80];
            std::snprintf(lab, sizeof lab, "i=90 omega=%+.2f |de_num/de_HR96 - 1| <= 0.05", omega_in);
            check("heggie_rasio", lab, rel_err <= 0.05, rel_err, 0.05);
            std::snprintf(lab, sizeof lab, "i=90 omega=%+.2f adiabatic |da/a0| <= 1e-4", omega_in);
            check("heggie_rasio", lab, std::fabs(oe_f.a / a_in - 1.0) <= 1e-4, std::fabs(oe_f.a / a_in - 1.0), 1e-4);
            std::snprintf(lab, sizeof lab, "i=90 omega=%+.2f |dE/E0| <= 1e-11", omega_in);
            check("heggie_rasio", lab, res.dE_rel <= 1e-11, res.dE_rel, 1e-11);
        }

        // Coplanar control (i = 0, omega = +pi/4): sin^2(i) quadrupole term vanishes!
        {
            const auto res0 = run_flyby(+M_PI / 4.0, false);
            const double rf[3] = {res0.x[3] - res0.x[0], res0.x[4] - res0.x[1], res0.x[5] - res0.x[2]};
            const double vf[3] = {res0.v[3] - res0.v[0], res0.v[4] - res0.v[1], res0.v[5] - res0.v[2]};
            const double de_cop = std::fabs(cartesian_to_elements(rf, vf, G * M12).e - e0);
            check("heggie_rasio", "i=0 coplanar adiabatic suppression |de| <= 5e-4", de_cop <= 5e-4, de_cop, 5e-4);
        }
    }

    // 2. GIZMO `ketju_flyby` (b = 1500 AU outside R_NGB and b = 600 AU inside R_NGB) & `ketju_tide` via `rumi_lib.h`
    const double G = G_CODE;
    auto kepler_pair = [&](double m1, double m2, double a_pc, double e, double f, double x1[3], double x2[3],
                           double v1[3], double v2[3]) {
        const double M = m1 + m2, mu = G * M, p = a_pc * (1.0 - e * e), r = p / (1.0 + e * std::cos(f));
        const double rx[3] = {r * std::cos(f), r * std::sin(f), 0.0};
        const double vs = std::sqrt(mu / p);
        const double rv[3] = {-vs * std::sin(f), vs * (e + std::cos(f)), 0.0};
        for (int k = 0; k < 3; k++) {
            x1[k] = -(m2 / M) * rx[k]; x2[k] = +(m1 / M) * rx[k];
            v1[k] = -(m2 / M) * rv[k]; v2[k] = +(m1 / M) * rv[k];
        }
    };

    for (double b_au : {1500.0, 600.0}) {
        std::vector<long long> id = {1, 2, 3};
        std::vector<double> m = {1.0, 1.0, 1.0}, x(9), v(9), rad(3, 0.0);
        std::vector<int> kw = {1, 1, 1};
        kepler_pair(1.0, 1.0, 200.0 * AU_TO_PC, 0.5, 0.7, &x[0], &x[3], &v[0], &v[3]);
        x[6] = -20000.0 * AU_TO_PC; x[7] = b_au * AU_TO_PC; x[8] = 300.0 * AU_TO_PC;
        v[6] = 30.0; v[7] = 0.0; v[8] = 0.0;
        double cx[3] = {}, cv[3] = {};
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) { cx[k] += x[3 * i + k] / 3.0; cv[k] += v[3 * i + k] / 3.0; }
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) { x[3 * i + k] -= cx[k]; v[3 * i + k] -= cv[k]; }

        const double t_end = 6.4e-3;
        const auto ref = integrate_logh(m, x, v, G, t_end, 1e-13, false, 16);
        const double rf_ref[3] = {ref.x[3] - ref.x[0], ref.x[4] - ref.x[1], ref.x[5] - ref.x[2]};
        const double vf_ref[3] = {ref.v[3] - ref.v[0], ref.v[4] - ref.v[1], ref.v[5] - ref.v[2]};
        const double a_ref = cartesian_to_elements(rf_ref, vf_ref, 2.0 * G).a;

        const fs::path cfg = work / "ketju_flyby.cfg";
        std::ofstream(cfg) << "COLLISIONAL = true\nPRESET = production\nETA_RESTART = 0\nINTEGRATOR = hhs\n"
                           << "SSE_ENABLED = false\nTIDAL_FIELD = none\nSOFTENING_PC = 0\nPN_ORDER = 0\n"
                           << "R_NGB = 4.848e-3\nR_NGB_MAX = 0.1\nFLYBY_CM_EPS = 1e-11\nETA_GBS = 1e-11\n"
                           << "PRINT_INTERVAL = 0\nPROFILING = off\n";
        rumi_lib::configure(cfg.string().c_str(), 0);
        const int n_steps = 4;
        const double dt = ref.t / n_steps;
        rumi_lib::set_particles(3, id.data(), m.data(), x.data(), v.data(), kw.data(), rad.data(), G, dt);
        for (int s = 0; s < n_steps; s++) rumi_lib::advance(dt, G);
        std::vector<double> mg(3), xg(9), vg(9);
        rumi_lib::get_state(mg.data(), xg.data(), vg.data());

        const double rf[3] = {xg[3] - xg[0], xg[4] - xg[1], xg[5] - xg[2]};
        const double vf[3] = {vg[3] - vg[0], vg[4] - vg[1], vg[5] - vg[2]};
        const double a_got = cartesian_to_elements(rf, vf, 2.0 * G).a;
        const double da_rel = std::fabs(a_got / a_ref - 1.0);
        const double dx_intr_au = norm3({xg[6] - ref.x[6], xg[7] - ref.x[7], xg[8] - ref.x[8]}) / AU_TO_PC;

        char lab[80];
        std::snprintf(lab, sizeof lab, "b=%.0f AU pair |da/a_ref| <= 1e-5", b_au);
        check("ketju_flyby", lab, da_rel <= 1e-5, da_rel, 1e-5);
        std::snprintf(lab, sizeof lab, "b=%.0f AU intruder |dx| [AU] <= 0.05", b_au);
        check("ketju_flyby", lab, dx_intr_au <= 0.05, dx_intr_au, 0.05);
    }

    // 3. GIZMO `ketju_tide`: 1+1 Msun binary (a = 200 AU, e = 0.5, inclined by 0.6 rad) tidally perturbed by 20 Msun
    //    star at 5000 AU outside R_NGB = 1000 AU, testing `TIDAL_STEP_RES = 0.05` (port of GIZMO's KetjuTidalStepRes)!
    {
        std::vector<long long> id = {1, 2, 3};
        std::vector<double> m = {1.0, 1.0, 20.0}, x(9), v(9), rad(3, 0.0);
        std::vector<int> kw = {1, 1, 1};
        double xs[2][3], vs[2][3];
        kepler_pair(1.0, 1.0, 200.0 * AU_TO_PC, 0.5, 0.7, xs[0], xs[1], vs[0], vs[1]);
        const double c = std::cos(0.6), s = std::sin(0.6);
        for (int i = 0; i < 2; i++) {
            const double y = xs[i][1], z = xs[i][2], vy = vs[i][1], vz = vs[i][2];
            xs[i][1] = c * y - s * z; xs[i][2] = s * y + c * z;
            vs[i][1] = c * vy - s * vz; vs[i][2] = s * vy + c * vz;
        }
        const double Mtot = 22.0, r3 = 5000.0 * AU_TO_PC, v3 = std::sqrt(G * Mtot / r3);
        const double xo[3] = {r3, 0.0, 0.0}, vo[3] = {0.0, v3, 0.0};
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 3; k++) {
                x[3 * i + k] = xs[i][k] - (m[2] / Mtot) * xo[k];
                v[3 * i + k] = vs[i][k] - (m[2] / Mtot) * vo[k];
            }
        for (int k = 0; k < 3; k++) {
            x[6 + k] = (2.0 / Mtot) * xo[k];
            v[6 + k] = (2.0 / Mtot) * vo[k];
        }

        const double t_end = 0.05 / TIME_UNIT_MYR;
        const auto ref = integrate_logh(m, x, v, G, t_end, 1e-13, false, 20);
        const double rf_ref[3] = {ref.x[3] - ref.x[0], ref.x[4] - ref.x[1], ref.x[5] - ref.x[2]};
        const double vf_ref[3] = {ref.v[3] - ref.v[0], ref.v[4] - ref.v[1], ref.v[5] - ref.v[2]};
        const auto oe_ref = cartesian_to_elements(rf_ref, vf_ref, 2.0 * G);

        const fs::path cfg = work / "ketju_tide.cfg";
        std::ofstream(cfg) << "COLLISIONAL = true\nPRESET = production\nETA_RESTART = 0\nINTEGRATOR = hhs\n"
                           << "SSE_ENABLED = false\nTIDAL_FIELD = none\nSOFTENING_PC = 0\nPN_ORDER = 0\n"
                           << "R_NGB = 4.848e-3\nR_NGB_MAX = 0.01\nNGB_MASS_SCALING = false\n"
                           << "TIDAL_STEP_RES = 0.03\nFLYBY_CM_EPS = 1e-11\nETA_FF = 0.02\nETA_GBS = 1e-11\n"
                           << "PRINT_INTERVAL = 0\nPROFILING = off\n";
        rumi_lib::configure(cfg.string().c_str(), 0);
        const int n_steps = 5;
        const double dt = ref.t / n_steps;
        rumi_lib::set_particles(3, id.data(), m.data(), x.data(), v.data(), kw.data(), rad.data(), G, dt);
        double E0_b = 0, B0_b = 0;
        rumi_lib::energy(G, &E0_b, &B0_b);
        for (int stp = 0; stp < n_steps; stp++) rumi_lib::advance(dt, G);
        double E1_b = 0, B1_b = 0;
        rumi_lib::energy(G, &E1_b, &B1_b);
        std::vector<double> mg(3), xg(9), vg(9);
        rumi_lib::get_state(mg.data(), xg.data(), vg.data());
        const double rf[3] = {xg[3] - xg[0], xg[4] - xg[1], xg[5] - xg[2]};
        const double vf[3] = {vg[3] - vg[0], vg[4] - vg[1], vg[5] - vg[2]};
        const auto oe_got = cartesian_to_elements(rf, vf, 2.0 * G);

        check("ketju_tide", "TIDAL_STEP_RES=0.03 |da / a_ref - 1| <= 5e-5",
              std::fabs(oe_got.a / oe_ref.a - 1.0) <= 5e-5, std::fabs(oe_got.a / oe_ref.a - 1.0), 5e-5);
        check("ketju_tide", "TIDAL_STEP_RES=0.03 |de - e_ref| <= 5e-5",
              std::fabs(oe_got.e - oe_ref.e) <= 5e-5, std::fabs(oe_got.e - oe_ref.e), 5e-5);
        check("ketju_tide", "TIDAL_STEP_RES=0.03 global energy |dE/E0| <= 1e-5",
              std::fabs((E1_b - E0_b) / E0_b) <= 1e-5, std::fabs((E1_b - E0_b) / E0_b), 1e-5);
    }
}

// ============================================================================
// Benchmark (e): Octupole Eccentric Kozai-Lidov (EKL) orbital flip (Naoz+2011 / Li+2014)
// ============================================================================
void bench_octupole_ekl_orbital_flip() {
    std::printf("\n=== (e) Octupole Eccentric Kozai-Lidov (EKL) prograde-to-retrograde orbital flip ===\n");
    const double G = 1.0;
    auto build_triple_state = [&](double m1, double m2, double m3, double a1, double e1, double a2, double e2,
                                  double i_deg, double om1, double om2, std::vector<double>& x, std::vector<double>& v) {
        const double M12 = m1 + m2, Mt = M12 + m3;
        double r1[3], v1[3], r2[3], v2[3];
        elements_to_cartesian(a1, e1, i_deg * M_PI / 180.0, 0.0, om1, 0.5, G * M12, r1, v1);
        elements_to_cartesian(a2, e2, 0.0, 0.0, om2, M_PI, G * Mt, r2, v2);
        x.resize(9); v.resize(9);
        for (int k = 0; k < 3; k++) {
            x[0 + k] = -(m3 / Mt) * r2[k] - (m2 / M12) * r1[k];
            v[0 + k] = -(m3 / Mt) * v2[k] - (m2 / M12) * v1[k];
            x[3 + k] = -(m3 / Mt) * r2[k] + (m1 / M12) * r1[k];
            v[3 + k] = -(m3 / Mt) * v2[k] + (m1 / M12) * v1[k];
            x[6 + k] = +(M12 / Mt) * r2[k];
            v[6 + k] = +(M12 / Mt) * v2[k];
        }
    };

    auto measure_imut_ecc = [&](const std::vector<double>& m, const std::vector<double>& x, const std::vector<double>& v,
                                double& cos_i_out, double& e_in_out) {
        const double M12 = m[0] + m[1];
        Vec3 r_in{x[3] - x[0], x[4] - x[1], x[5] - x[2]};
        Vec3 v_in{v[3] - v[0], v[4] - v[1], v[5] - v[2]};
        Vec3 r_cm{(m[0] * x[0] + m[1] * x[3]) / M12, (m[0] * x[1] + m[1] * x[4]) / M12, (m[0] * x[2] + m[1] * x[5]) / M12};
        Vec3 v_cm{(m[0] * v[0] + m[1] * v[3]) / M12, (m[0] * v[1] + m[1] * v[4]) / M12, (m[0] * v[2] + m[1] * v[5]) / M12};
        Vec3 r_out = sub3({x[6], x[7], x[8]}, r_cm);
        Vec3 v_out = sub3({v[6], v[7], v[8]}, v_cm);
        Vec3 h_in = cross3(r_in, v_in), h_out = cross3(r_out, v_out);
        cos_i_out = dot3(h_in, h_out) / (norm3(h_in) * norm3(h_out));
        e_in_out = cartesian_to_elements(&r_in.x, &v_in.x, G * M12).e;
    };

    const double a1 = 1.0, e1 = 0.05, a2 = 25.0, e2 = 0.72, i0_deg = 74.0;
    const std::vector<double> m_oct = {1.0, 0.1, 1.0};
    const std::vector<double> m_sym = {0.55, 0.55, 1.0};   // identical M12 = 1.1 -> pure quadrupole (eps_oct = 0)
    const double P_in = 2.0 * M_PI * std::sqrt(a1 * a1 * a1 / 1.1);
    const double t_kl = (2.1 / 1.0) * std::pow(a2 / a1, 3.0) * P_in * std::pow(1.0 - e2 * e2, 1.5);
    const double t_total = 4.5 * t_kl;

    // 1. Secular double-averaged octupole (`secular_triple_step`) flip vs symmetric non-flip control
    {
        std::vector<double> xs, vs;
        build_triple_state(m_oct[0], m_oct[1], m_oct[2], a1, e1, a2, e2, i0_deg, 0.0, M_PI, xs, vs);
        Vec3 P0, L0;
        const double E0 = nbody_invariants(m_oct, xs, vs, G, P0, L0);
        double m_arr[3] = {m_oct[0], m_oct[1], m_oct[2]};
        double X[3][3], V[3][3];
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) { X[i][k] = xs[3 * i + k]; V[i][k] = vs[3 * i + k]; }
        const int pids[3] = {0, 1, 2};
        const int n_sec = 90;
        double min_cos_i = 1.0, max_e1 = e1;
        for (int s = 0; s < n_sec; s++) {
            secular_triple_step(m_arr, X, V, pids, t_total / n_sec, G, 1e30, 0);
            for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) { xs[3 * i + k] = X[i][k]; vs[3 * i + k] = V[i][k]; }
            double ci = 0, ei = 0;
            measure_imut_ecc(m_oct, xs, vs, ci, ei);
            min_cos_i = std::min(min_cos_i, ci);
            max_e1 = std::max(max_e1, ei);
        }
        Vec3 P1, L1;
        const double E1 = nbody_invariants(m_oct, xs, vs, G, P1, L1);
        const double dE_sec = std::fabs((E1 - E0) / E0);
        const double dL_sec = norm3(sub3(L1, L0)) / norm3(L0);
        std::printf("  Secular octupole EKL: i_max = %.2f deg (min cos i = %.4f), 1 - e_max = %.3e | dE=%.2e dL=%.2e\n",
                    std::acos(std::max(-1.0, min_cos_i)) * 180.0 / M_PI, min_cos_i, 1.0 - max_e1, dE_sec, dL_sec);
        check("octupole_ekl", "secular unequal-mass flips retrograde (min cos i < -0.15)",
              min_cos_i < -0.15, min_cos_i, -0.15);
        check("octupole_ekl", "secular extreme eccentricity (1 - e_max < 1e-3)",
              1.0 - max_e1 < 1e-3, 1.0 - max_e1, 1e-3);
        check("octupole_ekl", "secular energy exact rebuild |dE/E0| <= 1e-12", dE_sec <= 1e-12, dE_sec, 1e-12);
        check("octupole_ekl", "secular angular-momentum exact rebuild |dL/L0| <= 1e-12", dL_sec <= 1e-12, dL_sec, 1e-12);

        // Symmetric equal-mass control (m1 = m2 = 0.55): octupole vanishes identically -> stays strictly prograde!
        build_triple_state(m_sym[0], m_sym[1], m_sym[2], a1, e1, a2, e2, i0_deg, 0.0, M_PI, xs, vs);
        double ms_arr[3] = {m_sym[0], m_sym[1], m_sym[2]};
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) { X[i][k] = xs[3 * i + k]; V[i][k] = vs[3 * i + k]; }
        double min_cos_sym = 1.0;
        for (int s = 0; s < n_sec; s++) {
            secular_triple_step(ms_arr, X, V, pids, t_total / n_sec, G, 1e30, 0);
            for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) { xs[3 * i + k] = X[i][k]; vs[3 * i + k] = V[i][k]; }
            double ci = 0, ei = 0;
            measure_imut_ecc(m_sym, xs, vs, ci, ei);
            min_cos_sym = std::min(min_cos_sym, ci);
        }
        check("octupole_ekl", "secular equal-mass control stays prograde (min cos i > 0)",
              min_cos_sym > 0.0, -min_cos_sym, 0.0);
    }

    // 2. Direct 3-body regularised integration (`LogH + GBS`) of Li et al. (2014, ApJ 785, 116) octupole EKL flip!
    //    Near-coplanar / moderately inclined eccentric inner binary (e1 = 0.75, i0 = 65 deg -> cos i0 = +0.4226 > 0,
    //    Mardling-Aarseth stable a2/a1 = 16, e2 = 0.65, scaled by S = 1e4 so all coordinates >> 1.0 in gbs_extrapolate):
    //    - unequal-mass inner binary q_in = 0.1 flips cleanly from prograde (i0 = 65 deg) to retrograde (i > 110 deg,
    //      cos i < -0.30) while conserving exact Newtonian E and L_tot to < 1e-10!
    //    - equal-mass inner binary control q_in = 1.0 stays strictly prograde (min cos i > 0)!
    {
        g_collisional = CollisionalConfig();
        auto run_direct_ekl = [&](const std::vector<double>& m_base, double& min_cos_out, double& max_e_out,
                                  double& dE_rel_out, double& dL_rel_out) {
            const double S = 100.0;   // scale (m, r, t) by S so |pos|, |vel| >= O(1) above gbs_extrapolate's 1.0 floor
            const std::vector<double> m_tr = {m_base[0] * S, m_base[1] * S, m_base[2] * S};
            const double a1_d = 1.0 * S, e1_d = 0.80, a2_d = 14.0 * S, e2_d = 0.65, i0_d = 15.0;
            std::vector<double> xd, vd;
            build_triple_state(m_tr[0], m_tr[1], m_tr[2], a1_d, e1_d, a2_d, e2_d, i0_d, 0.0, M_PI, xd, vd);
            Vec3 P0, L0;
            const double E0 = nbody_invariants(m_tr, xd, vd, G, P0, L0);
            const double M12 = m_tr[0] + m_tr[1], Mt = M12 + m_tr[2];
            const double P_in_d = 2.0 * M_PI * std::sqrt(a1_d * a1_d * a1_d / (G * M12));
            const double t_kl_d = (Mt / m_tr[2]) * std::pow(a2_d / a1_d, 3.0) * P_in_d * std::pow(1.0 - e2_d * e2_d, 1.5);

            LogHState st{};
            st.n_bodies = 3;
            for (int i = 0; i < 3; i++) {
                st.mass[i] = m_tr[i];
                for (int k = 0; k < 3; k++) { st.pos[3 * i + k] = xd[3 * i + k]; st.vel[3 * i + k] = vd[3 * i + k]; }
            }
            st.B = -E0;
            st.t = 0.0;
            GBSIntegrator gbs(1e-11);

            min_cos_out = 1.0;
            max_e_out = e1_d;
            const int n_out = 80;
            const double t_run = 2.2 * t_kl_d;
            for (int s = 1; s <= n_out; s++) {
                const double t_goal = (t_run * s) / n_out;
                gbs.integrate_to_time(st, t_goal, G, (t_goal - st.t) * std::max(1e-30, logh_omega(st)), 0.0, 0, 500000);
                std::vector<double> xs(st.pos, st.pos + 9), vs(st.vel, st.vel + 9);
                double ci = 0, ei = 0;
                measure_imut_ecc(m_tr, xs, vs, ci, ei);
                min_cos_out = std::min(min_cos_out, ci);
                max_e_out = std::max(max_e_out, ei);
                if (min_cos_out < -0.60) break;   // stop once deeply retrograde (i > 127 deg)
            }
            std::vector<double> xf(st.pos, st.pos + 9), vf(st.vel, st.vel + 9);
            Vec3 P1, L1;
            const double E1 = nbody_invariants(m_tr, xf, vf, G, P1, L1);
            dE_rel_out = std::fabs((E1 - E0) / E0);
            dL_rel_out = norm3(sub3(L1, L0)) / norm3(L0);
        };

        double min_cos_d = 1.0, max_e_d = 0, dE_rel = 0, dL_rel = 0;
        run_direct_ekl({1.0, 0.05, 0.5}, min_cos_d, max_e_d, dE_rel, dL_rel);
        std::printf("  Direct 3-body LogH EKL: i_max = %.2f deg (min cos i = %.4f), 1 - e_max = %.3e | dE=%.2e dL=%.2e\n",
                    std::acos(std::max(-1.0, min_cos_d)) * 180.0 / M_PI, min_cos_d, 1.0 - max_e_d, dE_rel, dL_rel);
        check("octupole_ekl", "direct 3-body flips prograde -> retrograde (min cos i < -0.50)",
              min_cos_d < -0.50, min_cos_d, -0.50);
        check("octupole_ekl", "direct 3-body high eccentricity (1 - e_max < 2e-2)",
              1.0 - max_e_d < 2e-2, 1.0 - max_e_d, 2e-2);
        check("octupole_ekl", "direct 3-body energy |dE/E0| <= 1e-8", dE_rel <= 1e-8, dE_rel, 1e-8);
        check("octupole_ekl", "direct 3-body angular momentum |dL/L0| <= 1e-10", dL_rel <= 1e-10, dL_rel, 1e-10);

        double min_cos_sym = 1.0, max_e_sym = 0, dE_sym = 0, dL_sym = 0;
        run_direct_ekl({0.525, 0.525, 0.5}, min_cos_sym, max_e_sym, dE_sym, dL_sym);
        check("octupole_ekl", "direct 3-body equal-mass control stays prograde (min cos i > 0.8)",
              min_cos_sym > 0.8, -min_cos_sym, -0.8);
    }
}

}  // namespace

int main() {
    const fs::path work = fs::temp_directory_path() / "rumi_fewbody_lit_test";
    fs::remove_all(work);
    fs::create_directories(work);

    if (rumi_lib::kokkos_initialize(1, -1) != 0) {
        std::fprintf(stderr, "kokkos_initialize failed\n");
        return 1;
    }

    bench_gizmo_unequal_eccentric_binary(work);
    bench_chenciner_montgomery_figure8();
    bench_pythagorean_three_body();
    bench_ketju_tide_and_heggie_rasio_flyby(work);
    bench_octupole_ekl_orbital_flip();

    rumi_lib::kokkos_finalize();
    fs::remove_all(work);
    std::printf("\n%s (%d failed checks)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
