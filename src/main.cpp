#include "particles.h"
#include <numeric>
#include "forces.h"
#include "integrator.h"
#include "timestep.h"
#include "initial_conditions.h"
#include "diagnostics.h"
#include "cluster_diag.h"
#include "tidal_field.h"
#include "constants.h"
#include "units.h"
#include "mpi_comm.h"
#include "profiling.h"
#include "params.h"
#include "run_setup.h"
#include "domain_particles.h"
#include "fmm_let.h"
#ifdef USE_HDF5
#include "restart.h"
#include "snapshot.h"
#endif
#include "fence_stats.h"
#include "stall.h"
#include <filesystem>
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "subsystem.h"
#include "logh_batch.h"
#include "kepler.h"
#include "checkpoint.h"
#include "mergers.h"
#include "merger_tree.h"
#include "gw_output.h"
#include "runtime_sse.h"
#include "post_newtonian.h"
#include "stellar_cache.h"

// Binary orbit tracker for PN precession validation
struct BinaryTracker {
    double mu;               // G*(m1+m2)
    double omega_prev;       // previous omega for unwrapping
    double omega_cumul;      // cumulative unwrapped omega
    double orbits_cumul;     // cumulative orbit count (from elapsed time)
    double omega_gr_per_orbit; // analytic GR precession rate
    double a0, e0;           // initial orbital elements
    double period0;          // initial orbital period
    bool initialized;

    // Apoapsis-based measurement (avoids intra-orbit PN oscillation aliasing)
    double rdot_prev;        // previous r_dot for sign-change detection
    int n_apo;               // number of apoapsis passages
    double omega_at_apo_prev;// omega at previous apoapsis
    double omega_cumul_apo;  // cumulative precession measured at apoapsis
    double e_at_apo;         // eccentricity at last apoapsis

    BinaryTracker() : initialized(false), rdot_prev(0), n_apo(0),
                       omega_at_apo_prev(0), omega_cumul_apo(0), e_at_apo(0) {}

    void init(Particles& p, double G) {
        if (p.N != 2) return;
        auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
        auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
        auto h_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
        auto h_vx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vx);
        auto h_vy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vy);
        auto h_vz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vz);
        auto h_m  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.mass);

        mu = G * (h_m(0) + h_m(1));
        double r[3] = { h_x(1)-h_x(0), h_y(1)-h_y(0), h_z(1)-h_z(0) };
        double v[3] = { h_vx(1)-h_vx(0), h_vy(1)-h_vy(0), h_vz(1)-h_vz(0) };
        auto oe = cartesian_to_elements(r, v, mu);

        a0 = oe.a;
        e0 = oe.e;
        period0 = oe.period;
        omega_prev = oe.omega;
        omega_cumul = 0.0;
        orbits_cumul = 0.0;

        // Analytic PN1 precession: dw/orbit = 6*pi*G*M / (a*c^2*(1-e^2))
        // Sign: prograde (same direction as orbital motion).
        // Lz > 0 (CCW) → dw > 0;  Lz < 0 (CW) → dw < 0.
        const double c_use = g_units.c_code > 0.0 ? g_units.c_code : C_CODE;
        double c2 = c_use * c_use;
        double Lz = r[0]*v[1] - r[1]*v[0];
        double sign = (Lz >= 0) ? 1.0 : -1.0;
        omega_gr_per_orbit = sign * 6.0 * M_PI * mu / (oe.a * c2 * (1.0 - oe.e * oe.e));

        // Initial r_dot for apoapsis detection
        double rmag = std::sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
        rdot_prev = (r[0]*v[0] + r[1]*v[1] + r[2]*v[2]) / rmag;
        omega_at_apo_prev = oe.omega;
        omega_cumul_apo = 0.0;
        n_apo = 0;
        e_at_apo = oe.e;

        std::printf("BinaryTracker: a=%.4e pc (%.4f AU), e=%.4f, P=%.4e yr\n",
                    oe.a, oe.a / g_units.au_in_code, oe.e, oe.period * g_units.time_unit_yr);
        std::printf("  PN1 precession: %.4e rad/orbit (%.4f deg/orbit)\n",
                    omega_gr_per_orbit, omega_gr_per_orbit * 180.0 / M_PI);
        std::fflush(stdout);
        initialized = true;
    }

    void update(Particles& p, double G, double t_code) {
        (void)G;
        if (!initialized || p.N != 2) return;
        auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
        auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
        auto h_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
        auto h_vx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vx);
        auto h_vy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vy);
        auto h_vz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vz);

        double r[3] = { h_x(1)-h_x(0), h_y(1)-h_y(0), h_z(1)-h_z(0) };
        double v[3] = { h_vx(1)-h_vx(0), h_vy(1)-h_vy(0), h_vz(1)-h_vz(0) };
        auto oe = cartesian_to_elements(r, v, mu);

        // Count orbits from elapsed time / initial period
        orbits_cumul = t_code / period0;

        // Unwrap omega to track cumulative precession (raw, at arbitrary phase)
        double dw = oe.omega - omega_prev;
        if (dw < -M_PI) dw += 2.0 * M_PI;
        if (dw > M_PI) dw -= 2.0 * M_PI;
        omega_cumul += dw;
        omega_prev = oe.omega;

        // Apoapsis detection: r_dot changes from positive to negative
        double rmag = std::sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
        double rdot = (r[0]*v[0] + r[1]*v[1] + r[2]*v[2]) / rmag;

        if (rdot_prev > 0.0 && rdot <= 0.0) {
            // Passed through apoapsis — measure omega here
            double dw_apo = oe.omega - omega_at_apo_prev;
            if (dw_apo < -M_PI) dw_apo += 2.0 * M_PI;
            if (dw_apo > M_PI) dw_apo -= 2.0 * M_PI;
            omega_cumul_apo += dw_apo;
            omega_at_apo_prev = oe.omega;
            e_at_apo = oe.e;
            n_apo++;
        }
        rdot_prev = rdot;

        // Report: both raw (arbitrary phase) and apoapsis-based measurements
        double omega_gr_expected = orbits_cumul * omega_gr_per_orbit;
        double ratio_raw = (std::fabs(omega_gr_expected) > 1e-30)
                           ? omega_cumul / omega_gr_expected : 0.0;

        // ratio_apo uses omega measured only at apoapsis phases (less aliasing)
        // but normalized by total orbits from elapsed time (n_apo undercounts
        // because we only sample once per outer step, missing most apoapsides)
        double ratio_apo = 0.0;
        if (n_apo > 0 && std::fabs(omega_gr_expected) > 1e-30) {
            ratio_apo = omega_cumul_apo / omega_gr_expected;
        }

        std::printf("  Binary: N_orb=%.2f  a=%.4e  e=%.6f"
                    "  ratio_raw=%.4f  ratio_apo=%.4f (n_apo=%d, e_apo=%.6f)\n",
                    orbits_cumul, oe.a, oe.e,
                    ratio_raw, ratio_apo, n_apo, e_at_apo);
        std::fflush(stdout);
    }
};

// Spin tracker for a spinning BH binary (Rantala et al. 2023, sec. 3.7): |chi_i| (an exact invariant of dS/dt = Omega × S),
// the conserved J = L_N + L_PN1 + L_SO + S1 + S2 (Kidder 1995 eq. 2.9), and the precession angle of S1 about
// the initial J against the orbit-averaged spin-orbit rate (2 + 3 m2 / (2 m1)) G |J| / (c^2 a^3 (1-e^2)^1.5),
// exact for simple precession (S2 = 0).
struct SpinTracker {
    double m1 = 0, m2 = 0, chi0[2] = {0, 0}, J0[3] = {0, 0, 0}, Jhat[3] = {0, 0, 0}, e1[3] = {0, 0, 0},
           e2[3] = {0, 0, 0}, rate = 0, phi_prev = 0, phi_cumul = 0;
    bool initialized = false;

    static int find_pid(Particles& p, int pid) {
        auto h_pid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.particle_id);
        for (int i = 0; i < p.N; i++) if (h_pid(i) == pid) return i;
        return -1;
    }
    // x = x1 - x2, v = v1 - v2, physical spins and |chi|
    bool state(Particles& p, double G, double x[3], double v[3], double S1[3], double S2[3], double chi[2]) {
        int i1 = find_pid(p, 0), i2 = find_pid(p, 1);
        if (i1 < 0 || i2 < 0) return false;
        auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
        auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
        auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
        auto hvx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vx);
        auto hvy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vy);
        auto hvz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vz);
        auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.mass);
        auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.spin_vec);
        x[0] = hx(i1) - hx(i2); x[1] = hy(i1) - hy(i2); x[2] = hz(i1) - hz(i2);
        v[0] = hvx(i1) - hvx(i2); v[1] = hvy(i1) - hvy(i2); v[2] = hvz(i1) - hvz(i2);
        m1 = hm(i1); m2 = hm(i2);
        const double c_use = g_units.c_code > 0.0 ? g_units.c_code : C_CODE;
        double f1 = G * m1 * m1 / c_use, f2 = G * m2 * m2 / c_use;
        for (int k = 0; k < 3; k++) { S1[k] = hs(i1, k) * f1; S2[k] = hs(i2, k) * f2; }
        chi[0] = std::sqrt(hs(i1, 0)*hs(i1, 0) + hs(i1, 1)*hs(i1, 1) + hs(i1, 2)*hs(i1, 2));
        chi[1] = std::sqrt(hs(i2, 0)*hs(i2, 0) + hs(i2, 1)*hs(i2, 1) + hs(i2, 2)*hs(i2, 2));
        return true;
    }
    double angle(const double S1[3]) const {
        double a = S1[0]*e1[0] + S1[1]*e1[1] + S1[2]*e1[2], b = S1[0]*e2[0] + S1[1]*e2[1] + S1[2]*e2[2];
        return std::atan2(b, a);
    }
    void init(Particles& p, double G) {
        if (p.N != 2 || !p.collisional) return;
        double x[3], v[3], S1[3], S2[3];
        if (!state(p, G, x, v, S1, S2, chi0) || chi0[0] + chi0[1] == 0.0) return;
        const double c_use = g_units.c_code > 0.0 ? g_units.c_code : C_CODE;
        binary_total_angular_momentum(x, v, m1, m2, S1, S2, G, c_use, g_collisional.pn_order & 1, J0);
        double J = std::sqrt(J0[0]*J0[0] + J0[1]*J0[1] + J0[2]*J0[2]);
        for (int k = 0; k < 3; k++) Jhat[k] = J0[k] / J;
        double sJ = S1[0]*Jhat[0] + S1[1]*Jhat[1] + S1[2]*Jhat[2];
        for (int k = 0; k < 3; k++) e1[k] = S1[k] - sJ * Jhat[k];
        double ne1 = std::sqrt(e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]);
        if (ne1 > 0) for (int k = 0; k < 3; k++) e1[k] /= ne1;
        e2[0] = Jhat[1]*e1[2] - Jhat[2]*e1[1]; e2[1] = Jhat[2]*e1[0] - Jhat[0]*e1[2]; e2[2] = Jhat[0]*e1[1] - Jhat[1]*e1[0];
        auto oe = cartesian_to_elements(x, v, G * (m1 + m2));
        double ome2 = 1.0 - oe.e * oe.e;
        rate = (2.0 + 1.5 * m2 / m1) * G * J / (c_use * c_use * oe.a * oe.a * oe.a * ome2 * std::sqrt(ome2));
        phi_prev = angle(S1);
        initialized = true;
        std::printf("SpinTracker: chi1=%.4f chi2=%.4f, S1 spin-orbit precession %.4e rad/TU\n", chi0[0], chi0[1], rate);
    }
    void update(Particles& p, double G, double t_code) {
        if (!initialized) return;
        double x[3], v[3], S1[3], S2[3], chi[2], J[3];
        if (!state(p, G, x, v, S1, S2, chi)) return;
        const double c_use = g_units.c_code > 0.0 ? g_units.c_code : C_CODE;
        binary_total_angular_momentum(x, v, m1, m2, S1, S2, G, c_use, g_collisional.pn_order & 1, J);
        double dJ = std::sqrt((J[0]-J0[0])*(J[0]-J0[0]) + (J[1]-J0[1])*(J[1]-J0[1]) + (J[2]-J0[2])*(J[2]-J0[2])) /
                    std::sqrt(J0[0]*J0[0] + J0[1]*J0[1] + J0[2]*J0[2]);
        double phi = angle(S1), d = phi - phi_prev;
        if (d > M_PI) d -= 2.0 * M_PI;
        if (d < -M_PI) d += 2.0 * M_PI;
        phi_cumul += d;
        phi_prev = phi;
        double dchi = std::max(std::fabs(chi[0] - chi0[0]), std::fabs(chi[1] - chi0[1]));
        std::printf("  Spin: dchi=%.3e  dJ/J=%.3e  phi_S1=%.6e  ratio_so=%.6f\n", dchi, dJ, phi_cumul,
                    t_code > 0 ? phi_cumul / (rate * t_code) : 0.0);
        std::fflush(stdout);
    }
};

// Triple orbit tracker for Kozai-Lidov validation
// Tracks inner binary (a, e, omega) and mutual inclination at each print step.
// Conserved Kozai integral: C_K = (1 - e_in^2) * cos^2(i_mut) = const.
struct TripleTracker {
    double mu_in;            // G*(m1+m2)
    double mu_out;           // G*(m1+m2+m3)
    double m1, m2, m3;
    double C_K0;             // initial Kozai integral
    double a_in0, e_in0;     // initial inner orbital elements
    double i_mut0;           // initial mutual inclination (rad)
    int pid_in1 = 0, pid_in2 = 1, pid_out = 2;  // inner pair = closest pair at init (ids carry no hierarchy)
    bool initialized;

    TripleTracker() : initialized(false) {}

    // Find array index of particle with given permanent ID
    static int find_by_pid(Particles& p, int target_pid) {
        auto h_pid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.particle_id);
        for (int i = 0; i < p.N; i++) {
            if (h_pid(i) == target_pid) return i;
        }
        return -1;
    }

    // Compute inner binary relative state and outer relative state
    // (outer body relative to inner COM) using particle_id lookup.
    void compute_elements(Particles& p, double G,
                          OrbitalElements& oe_in, OrbitalElements& oe_out,
                          double& i_mut, double& C_K) {
        (void)G;
        // Look up particles by permanent ID (survives partition_by_level reordering)
        int i0 = find_by_pid(p, pid_in1);  // inner body 1
        int i1 = find_by_pid(p, pid_in2);  // inner body 2
        int i2 = find_by_pid(p, pid_out);  // outer body
        if (i0 < 0 || i1 < 0 || i2 < 0) return;

        auto h_x  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
        auto h_y  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
        auto h_z  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
        auto h_vx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vx);
        auto h_vy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vy);
        auto h_vz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vz);
        auto h_m  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.mass);

        // Inner binary: relative vector
        double r_in[3] = { h_x(i1)-h_x(i0),  h_y(i1)-h_y(i0),  h_z(i1)-h_z(i0)  };
        double v_in[3] = { h_vx(i1)-h_vx(i0), h_vy(i1)-h_vy(i0), h_vz(i1)-h_vz(i0) };
        oe_in = cartesian_to_elements(r_in, v_in, mu_in);

        // Inner COM
        double M_in = m1 + m2;
        double cx  = (m1*h_x(i0)  + m2*h_x(i1))  / M_in;
        double cy  = (m1*h_y(i0)  + m2*h_y(i1))  / M_in;
        double cz  = (m1*h_z(i0)  + m2*h_z(i1))  / M_in;
        double cvx = (m1*h_vx(i0) + m2*h_vx(i1)) / M_in;
        double cvy = (m1*h_vy(i0) + m2*h_vy(i1)) / M_in;
        double cvz = (m1*h_vz(i0) + m2*h_vz(i1)) / M_in;

        // Outer orbit: outer body relative to inner COM
        double r_out[3] = { h_x(i2)-cx,  h_y(i2)-cy,  h_z(i2)-cz  };
        double v_out[3] = { h_vx(i2)-cvx, h_vy(i2)-cvy, h_vz(i2)-cvz };
        oe_out = cartesian_to_elements(r_out, v_out, mu_out);

        // Angular momentum vectors
        double L_in[3]  = { r_in[1]*v_in[2]  - r_in[2]*v_in[1],
                            r_in[2]*v_in[0]  - r_in[0]*v_in[2],
                            r_in[0]*v_in[1]  - r_in[1]*v_in[0] };
        double L_out[3] = { r_out[1]*v_out[2] - r_out[2]*v_out[1],
                            r_out[2]*v_out[0] - r_out[0]*v_out[2],
                            r_out[0]*v_out[1] - r_out[1]*v_out[0] };

        double L_in_mag  = std::sqrt(L_in[0]*L_in[0]  + L_in[1]*L_in[1]  + L_in[2]*L_in[2]);
        double L_out_mag = std::sqrt(L_out[0]*L_out[0] + L_out[1]*L_out[1] + L_out[2]*L_out[2]);

        double cos_i = (L_in[0]*L_out[0] + L_in[1]*L_out[1] + L_in[2]*L_out[2])
                       / (L_in_mag * L_out_mag + 1e-30);
        cos_i = std::max(-1.0, std::min(1.0, cos_i));
        i_mut = std::acos(cos_i);
        C_K = (1.0 - oe_in.e * oe_in.e) * cos_i * cos_i;
    }

    void init(Particles& p, double G) {
        if (p.N != 3) return;
        {
            auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
            auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
            auto h_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
            auto h_pid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.particle_id);
            auto d2 = [&](int a, int b) {
                double dx = h_x(a) - h_x(b), dy = h_y(a) - h_y(b), dz = h_z(a) - h_z(b);
                return dx * dx + dy * dy + dz * dz;
            };
            int out = 2;  // the body not in the closest pair
            if (d2(0, 2) < d2(0, 1) && d2(0, 2) <= d2(1, 2)) out = 1;
            else if (d2(1, 2) < d2(0, 1) && d2(1, 2) < d2(0, 2)) out = 0;
            pid_out = h_pid(out); pid_in1 = h_pid((out + 1) % 3); pid_in2 = h_pid((out + 2) % 3);
        }
        int i0 = find_by_pid(p, pid_in1);
        int i1 = find_by_pid(p, pid_in2);
        int i2 = find_by_pid(p, pid_out);
        if (i0 < 0 || i1 < 0 || i2 < 0) return;
        auto h_m = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.mass);
        m1 = h_m(i0); m2 = h_m(i1); m3 = h_m(i2);
        mu_in  = G * (m1 + m2);
        mu_out = G * (m1 + m2 + m3);

        OrbitalElements oe_in, oe_out;
        double i_mut;
        compute_elements(p, G, oe_in, oe_out, i_mut, C_K0);
        a_in0  = oe_in.a;
        e_in0  = oe_in.e;
        i_mut0 = i_mut;

        std::printf("TripleTracker: inner a=%.4e pc (%.4f AU), e=%.6f, P=%.4e yr\n",
                    oe_in.a, oe_in.a / g_units.au_in_code, oe_in.e, oe_in.period * g_units.time_unit_yr);
        std::printf("  outer a=%.4e pc (%.4f AU), e=%.6f, P=%.4e yr\n",
                    oe_out.a, oe_out.a / g_units.au_in_code, oe_out.e, oe_out.period * g_units.time_unit_yr);
        std::printf("  i_mut=%.2f deg, Kozai C_K=%.8f\n",
                    i_mut * 180.0 / M_PI, C_K0);
        std::fflush(stdout);
        initialized = true;
    }

    void update(Particles& p, double G, double t_code) {
        if (!initialized || p.N != 3) return;

        OrbitalElements oe_in, oe_out;
        double i_mut, C_K;
        compute_elements(p, G, oe_in, oe_out, i_mut, C_K);

        double dC = (std::fabs(C_K0) > 1e-30) ? (C_K - C_K0) / C_K0 : C_K - C_K0;
        double t_yr = t_code * g_units.time_unit_yr;

        std::printf("  Triple: t=%.4f yr  a_in=%.4e  e_in=%.6f  i_mut=%.2f deg"
                    "  a_out=%.4e  e_out=%.6f  C_K=%.8f  dC/C0=%.2e\n",
                    t_yr, oe_in.a, oe_in.e, i_mut * 180.0 / M_PI,
                    oe_out.a, oe_out.e, C_K, dC);
        std::fflush(stdout);
    }
};
#endif

#include <Kokkos_Core.hpp>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <fstream>
#include <chrono>
#include <iostream>
#include <cmath>

// ---------------------------------------------------------------------------
// NBODY_DUMP (diagnostics): the particle state at each print, rows (pid m x y z vx vy vz subsystem_id) of doubles
// after the int N, to dump_<step>.bin in the run directory (step 0: the initial state)
static void dump_particles(const Particles& p, int step) {
    if (!std::getenv("NBODY_DUMP")) return;
    char fn[64];
    std::snprintf(fn, sizeof fn, "dump_%04d.bin", step);
    auto h = [](const auto& v) { return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v); };
    auto hx = h(p.x), hy = h(p.y), hz = h(p.z), hvx = h(p.vx), hvy = h(p.vy), hvz = h(p.vz), hm = h(p.mass);
    // particle_id / subsystem_id exist only in collisional runs: fall back to orig_index (survives Morton resorts!) and -1 otherwise
    const bool ids = p.particle_id.extent(0) >= (size_t)p.N, origs = p.orig_index.extent(0) >= (size_t)p.N;
    const bool subs = p.subsystem_id.extent(0) >= (size_t)p.N;
    auto hp = h(p.particle_id), ho = h(p.orig_index), hs = h(p.subsystem_id);
    FILE* f = std::fopen(fn, "wb");
    if (!f) return;
    const int n = p.N;
    std::fwrite(&n, sizeof n, 1, f);
    for (int i = 0; i < n; i++) {
        const double pid_val = ids ? (double)hp(i) : (origs ? (double)ho(i) : (double)i);
        const double r[9] = {pid_val, hm(i), hx(i), hy(i), hz(i), hvx(i), hvy(i), hvz(i),
                             subs ? (double)hs(i) : -1.0};
        std::fwrite(r, sizeof r, 1, f);
    }
    std::fclose(f);
}

// BINARY_CHI1 / BINARY_CHI2 = "cx,cy,cz" (or space-separated): dimensionless spin vectors of the two binary_test bodies
static void set_binary_spins(Particles& p, const Config& cfg) {
#ifdef ENABLE_COLLISIONAL
    if (!p.collisional) return;
    auto h_spin = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.spin_vec);
    bool any = false;
    for (int b = 0; b < 2; b++) {
        std::string s = cfg.get_str(b == 0 ? "BINARY_CHI1" : "BINARY_CHI2");
        double c[3] = {0, 0, 0};
        for (char& ch : s) if (ch == ',' || ch == ';') ch = ' ';
        if (s.empty() || std::sscanf(s.c_str(), "%lf %lf %lf", &c[0], &c[1], &c[2]) != 3) continue;
        for (int k = 0; k < 3; k++) h_spin(b, k) = c[k];
        any = true;
    }
    if (any) Kokkos::deep_copy(p.spin_vec, h_spin);
#else
    (void)p; (void)cfg;
#endif
}

static void print_usage(const char* prog) {
    std::printf("RUMI++ collisional N-body code (https://github.com/Ulli1991/rumi-cpp)\n");
    std::printf("Usage: %s [--config <file>] [--test <case>]\n", prog);
    std::printf("  --config <file>   Config file (default: config.txt)\n");
    std::printf("  --test <case>     Override TEST_CASE from config\n");
    std::printf("  --restart <file>  Continue from a restart file (\"latest\": newest in RESTART_DIR, \"auto\": that or a fresh start)\n");
    std::printf("  -h, --help        Show this help\n");
}

// PROFILING = detailed: bytes of every Kokkos deep copy by direction (Kokkos Tools callback; chains NBODY_FENCE_STATS)
static void profile_deep_copy(Kokkos::Tools::SpaceHandle dst, const char* dn, const void* dp, Kokkos::Tools::SpaceHandle src,
                              const char* sn, const void* sp, uint64_t size) {
    g_profiler.record_copy(dst.name, src.name, size);
    if (fence_stats::on()) fence_stats::begin_dc(dst, dn, dp, src, sn, sp, size);
}

static const char* outer_planet_names[] = {"Sun", "Jupiter", "Saturn", "Uranus", "Neptune"};

int main(int argc, char** argv) {
    // Initialize MPI before Kokkos (MPI may set device affinity)
    MPIComm::init(&argc, &argv);

    Kokkos::initialize(argc, argv);
    const auto prog_start = std::chrono::steady_clock::now();   // WALLTIME_LIMIT counts from here
    fence_stats::init();
    int exit_code = 0;
    {
        int my_rank = MPIComm::rank();
        int n_ranks = MPIComm::size();

        if (my_rank == 0) {
            std::printf("Kokkos configuration:\n"); std::fflush(stdout);
            Kokkos::print_configuration(std::cout);
            std::cout << std::flush;
            if (n_ranks > 1) {
                std::printf("\nMPI: %d ranks\n", n_ranks);
                if (gpu_aware_mpi_enabled())
                    std::printf("GPU-aware MPI: ENABLED\n");
                else
                    std::printf("GPU-aware MPI: disabled (host-staged transfers)\n");
            }
        }
        MPIComm::barrier();

        std::string config_file = "config.txt";
        std::string test_override;
        std::string restart_arg;

        for (int i = 1; i < argc; i++) {
            if ((!std::strcmp(argv[i], "--config") || !std::strcmp(argv[i], "-c")) && i+1 < argc)
                config_file = argv[++i];
            else if (!std::strcmp(argv[i], "--test") && i+1 < argc)
                test_override = argv[++i];
            else if (!std::strcmp(argv[i], "--restart") && i+1 < argc)
                restart_arg = argv[++i];
            else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
                print_usage(argv[0]); Kokkos::finalize(); MPIComm::finalize(); return 0;
            }
            // Silently skip Kokkos args (--kokkos-*)
            else if (std::strncmp(argv[i], "--kokkos", 8) == 0) {
                // Skip value arg if present
                if (i+1 < argc && argv[i+1][0] != '-') i++;
            }
            else {
                std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
                print_usage(argv[0]); Kokkos::finalize(); MPIComm::finalize(); return 1;
            }
        }

        // Parameters (core/params.h): unknown keys and bad values in the file are errors; every key's effective
        // value and its source go to run_params.txt (rank 0)
        Config cfg;
        cfg.load(config_file, my_rank == 0);
        if (!test_override.empty()) cfg.set_override("TEST_CASE", test_override);
        if (!restart_arg.empty()) cfg.set_override("RESTART_FILE", restart_arg);
        if (my_rank == 0) cfg.write_effective("run_params.txt");

        std::string test = cfg.get_str("TEST_CASE");
        std::string integrator = cfg.get_str("INTEGRATOR");
        double t_final_myr  = cfg.get_double("TOTAL_TIME_MYR");
        double dt_max_myr   = cfg.get_double("DT_MAX_MYR");
        double dt_min_myr   = cfg.get_double("DT_MIN_MYR");
        double eta          = cfg.get_double("ETA");
        double soft_pc      = cfg.get_double("SOFTENING_PC");
        int print_interval  = cfg.get_int("PRINT_INTERVAL");
        int replica_check_interval = cfg.get_int("REPLICA_CHECK_INTERVAL");  // steps; 0 = off
        int N_plummer       = cfg.get_int("PLUMMER_N");
        double M_total_msun = cfg.get_double("PLUMMER_M_TOTAL");
        // PLUMMER_R_HALF absent or "mass_size": r_h from the SCIC mass-size relation (Rantala et al. 2023, App. A eq. A2-A3)
        std::string r_half_str = cfg.get_str("PLUMMER_R_HALF");
        double r_half_pc    = (r_half_str == "mass_size") ? -1.0 : Config::to_double("PLUMMER_R_HALF", r_half_str);
        int seed            = cfg.get_int("PLUMMER_SEED");
        std::string mass_dist = cfg.get_str("PLUMMER_MASS_DIST");
        double age_gyr      = cfg.get_double("PLUMMER_AGE_GYR");
        double metallicity  = cfg.get_double("PLUMMER_METALLICITY");
        bool remove_bh      = cfg.get_bool("REMOVE_BH");
        double binary_frac  = cfg.get_double("BINARY_FRAC");
        double bin_a_min_au = cfg.get_double("BINARY_A_MIN_AU");
        double bin_a_max_au = cfg.get_double("BINARY_A_MAX_AU");
        std::string binary_pop = cfg.get_str("BINARY_POP");
        if (binary_pop == "bifrost") {  // deprecated alias
            if (my_rank == 0)
                std::fprintf(stderr, "WARNING: BINARY_POP = bifrost is deprecated, use flatq_massive\n");
            binary_pop = "flatq_massive";
        }
        bool binary_peri_check = cfg.get_bool("BINARY_PERI_CHECK");
        bool add_imbh       = cfg.get_bool("ADD_IMBH");
        double imbh_m1      = cfg.get_double("IMBH_M1");
        double imbh_m2      = cfg.get_double("IMBH_M2");
        double imbh_a_pc    = cfg.get_double("IMBH_A_PC");
        double imbh_e       = cfg.get_double("IMBH_E");
        double imbh_spin    = cfg.get_double("IMBH_SPIN");
#ifdef ENABLE_COLLISIONAL
        {
            ImbhCuspParams cusp;
            cusp.n = cfg.get_int("IMBH_CUSP_N");
            cusp.gamma = cfg.get_double("IMBH_CUSP_GAMMA");
            cusp.r_pc = cfg.get_double("IMBH_CUSP_R_PC");
            cusp.m = cfg.get_double("IMBH_CUSP_M");
            set_imbh_cusp(cusp);
        }
#endif
        // Artificial-binary avoidance (Rantala et al. 2023, App. A): IC_R_BREAK = r_break in units of BINARY_A_MAX_AU ("r_break ~ a
        // few times a_max", Table A1); R_BREAK_AU (absolute, AU) takes precedence when > 0
        double r_break_au   = cfg.get_double("R_BREAK_AU");
        if (r_break_au <= 0.0) r_break_au = cfg.get_double("IC_R_BREAK") * bin_a_max_au;

        // SSE model config (used by IC generator and runtime SSE)
        std::string sse_wind_str    = cfg.get_str("SSE_WIND_MODEL");
        std::string sse_remnant_str = cfg.get_str("SSE_REMNANT_MODEL");
        std::string sse_ppisn_str   = cfg.get_str("SSE_PPISN_MODEL");
        std::string sse_ecsn_str    = cfg.get_str("SSE_ECSN_MODEL");
        double sse_mxns_val         = cfg.get_double("SSE_MXNS");
        double sse_flbv_val         = cfg.get_double("SSE_FLBV");
        SSEConfig ic_sse_cfg = make_sse_config(sse_wind_str, sse_remnant_str,
                                                sse_ppisn_str, sse_ecsn_str,
                                                sse_mxns_val, sse_flbv_val);

        // PROFILING = off | on | detailed (true = on, false = off): off has no timers, counters or device fences
        const std::string profiling_mode = cfg.get_str("PROFILING");
        bool profiling_enabled = profiling_mode != "off" && profiling_mode != "false";
        g_profiler.enabled = profiling_enabled;
        g_profiler.detailed = profiling_mode == "detailed";
        g_profiler.fence = profiling_enabled && cfg.get_bool("PROFILING_FENCES");
        g_profiler.reset();   // the set-up profile starts here
        if (g_profiler.detailed) Kokkos::Tools::Experimental::set_begin_deep_copy_callback(profile_deep_copy);
        double domain_halfsize = cfg.get_double("DOMAIN_HALFSIZE_PC");
        RunSettings run_set;
        run_set.soft_pc = soft_pc;
        if (apply_run_settings(cfg, run_set) != 0) {
            Kokkos::finalize();
            MPIComm::finalize();
            return 1;
        }
        soft_pc = run_set.soft_pc;
        const bool ngb_mass_scaling = run_set.ngb_mass_scaling;
        const double ngb_mref = run_set.ngb_mref;
        const double e_ref_set = run_set.e_ref_set;

        // Restart files and snapshots (io/restart.h, io/snapshot.h). RESTART_INTERVAL / SNAPSHOT_INTERVAL in steps
        // (0: off); a restart file is also written at the end of the run and before WALLTIME_LIMIT (hours) or on
        // SIGUSR1 (both stop the run after the step). RESTART_FILE (or --restart): continue from that file.
        const int restart_interval = cfg.get_int("RESTART_INTERVAL");
        const double walltime_limit_s = cfg.get_double("WALLTIME_LIMIT") * 3600.0;
        const int snapshot_interval = cfg.get_int("SNAPSHOT_INTERVAL");
        const double stall_factor = cfg.get_double("STALL_FACTOR");
        const double stall_de_factor = cfg.get_double("STALL_DE_FACTOR");
        const bool stall_restart = cfg.get_bool("STALL_RESTART");
        restart_arg = cfg.get_str("RESTART_FILE");
#ifdef USE_HDF5
        RestartOptions restart_opt;
        restart_opt.dir = cfg.get_str("RESTART_DIR");
        restart_opt.keep = cfg.get_int("RESTART_KEEP");
        SnapshotOptions snap_opt;
        snap_opt.dir = cfg.get_str("SNAPSHOT_DIR");
        snap_opt.base = cfg.get_str("SNAPSHOT_BASE");
        snap_opt.potential = cfg.get_bool("SNAPSHOT_POTENTIAL");
        snap_opt.luna_cells = cfg.get_bool("SNAPSHOT_LUNA_CELLS");
        // "latest": the newest restart file in RESTART_DIR (must exist); "auto": the same, or a fresh start from
        // the initial conditions if there is none (one job script for every job of a chain)
        if (restart_arg == "latest" || restart_arg == "auto") {
            const bool must = restart_arg == "latest";
            restart_arg = latest_restart(restart_opt.dir);
            if (restart_arg.empty() && must) {
                if (my_rank == 0) std::fprintf(stderr, "ERROR: no restart file in %s\n", restart_opt.dir.c_str());
                Kokkos::finalize(); MPIComm::finalize(); return 1;
            }
        }
        const bool restart_output = restart_interval > 0 || walltime_limit_s > 0.0;
        if (restart_output) install_stop_signals();
#else
        if (restart_interval > 0 || walltime_limit_s > 0.0 || snapshot_interval > 0 || !restart_arg.empty() || stall_restart) {
            if (my_rank == 0)
                std::fprintf(stderr, "ERROR: restart files and snapshots need a build with HDF5 (USE_HDF5)\n");
            Kokkos::finalize(); MPIComm::finalize(); return 1;
        }
#endif
        const bool resuming = !restart_arg.empty();

        double G = cfg.get_double("G_OVERRIDE") > 0.0 ? cfg.get_double("G_OVERRIDE") : g_units.G;
        if (cfg.get_double("G_OVERRIDE") > 0.0) g_units.G = G;
#ifdef ENABLE_COLLISIONAL
        g_collisional.G = G;
#endif
        double soft2 = soft_pc * soft_pc;
        const double dt_max_cfg = cfg.get_double("DT_MAX");
        const double dt_min_cfg = cfg.get_double("DT_MIN");
        const double t_final_cfg = cfg.get_double("TOTAL_TIME");
        double dt_max = dt_max_cfg > 0.0 ? dt_max_cfg
                        : (cfg.get_double("DT_MAX_CODE") > 0.0 ? cfg.get_double("DT_MAX_CODE") : g_units.myr_to_code(dt_max_myr));
#ifdef ENABLE_COLLISIONAL
        g_eattr.dt_cap = dt_max;
#endif
        double dt_min = dt_min_cfg > 0.0 ? dt_min_cfg : g_units.myr_to_code(dt_min_myr);
        double t_final = t_final_cfg >= 0.0 ? t_final_cfg : g_units.myr_to_code(t_final_myr);

        if (use_integer_positions) {
            int_pos_scale = domain_halfsize / (double)(1LL << 62);
            int_pos_inv_scale = 1.0 / int_pos_scale;
        }

        if (cfg.get_bool("DOMAIN_DECOMP")) {
            // Phase 3 O(N_total / R) DomainParticles + Locally Essential Tree (LET-FMM) driver (fsi & collisional hhs)
            DomainParticles dom;
            const bool is_hhs_dom = (integrator == "hhs");
            bool coll_dom = false;
#ifdef ENABLE_COLLISIONAL
            coll_dom = g_collisional.enabled;
#endif
            auto t_d0 = std::chrono::high_resolution_clock::now();
            g_profiler.start();
            if (test == "particle_file") {
#ifdef USE_HDF5
                const std::string ic_path = cfg.get_str("IC_FILE");
                if (dom.load_hdf5_striped(ic_path, coll_dom, true) != 0) {
                    if (my_rank == 0) std::fprintf(stderr, "ERROR: DOMAIN_DECOMP failed to load HDF5 IC '%s'\n", ic_path.c_str());
                    release_integrator_globals(); Kokkos::finalize(); MPIComm::finalize(); return 1;
                }
#else
                if (my_rank == 0) std::fprintf(stderr, "ERROR: DOMAIN_DECOMP particle_file requires USE_HDF5\n");
                release_integrator_globals(); Kokkos::finalize(); MPIComm::finalize(); return 1;
#endif
            } else if (test == "plummer") {
                // Parallel rank-striped Plummer sampling in O(N_total / R) RAM (preserving even N_loc when binary_frac > 0),
                // tagging primordial close pairs before 3D Morton rebalance so 100% of binaries co-locate on their C.O.M. rank!
                int n_loc = ((my_rank + 1) * N_plummer) / n_ranks - (my_rank * N_plummer) / n_ranks;
                if (binary_frac > 0.0 && n_ranks > 1) {
                    const int pairs_tot = N_plummer / 2;
                    const int p0 = (my_rank * pairs_tot) / n_ranks;
                    const int p1 = ((my_rank + 1) * pairs_tot) / n_ranks;
                    n_loc = 2 * (p1 - p0) + (my_rank == n_ranks - 1 ? (N_plummer - 2 * pairs_tot) : 0);
                }
                int id_base = 0;
#ifdef USE_MPI
                if (MPIComm::is_distributed()) {
                    std::vector<int> all_nloc(n_ranks, 0);
                    MPI_CHECK(MPI_Allgather(&n_loc, 1, MPI_INT, all_nloc.data(), 1, MPI_INT, MPIComm::comm()));
                    for (int r = 0; r < my_rank; r++) id_base += all_nloc[r];
                }
#endif
                const double m_loc = M_total_msun * ((double)n_loc / std::max(1, N_plummer));
                const double rh_use = r_half_pc > 0.0 ? r_half_pc : scic_mass_size_r_half(M_total_msun);
                Particles p_loc;
                if (n_loc > 0) {
                    init_plummer(p_loc, n_loc, m_loc, rh_use, seed + 10007 * my_rank, mass_dist, age_gyr, metallicity,
                                 remove_bh, binary_frac, bin_a_min_au, bin_a_max_au, false, 0, 0, 0, 0, 0, r_break_au,
                                 &ic_sse_cfg, binary_pop, binary_peri_check);
                    // Scale C.O.M. velocities (preserving internal binary relative velocities!) to global virial mass M_total_msun
                    const double v_scale = (m_loc > 0.0 && n_ranks > 1) ? std::sqrt(M_total_msun / m_loc) : 1.0;
                    auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.x);
                    auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.y);
                    auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.z);
                    auto hvx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.vx);
                    auto hvy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.vy);
                    auto hvz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.vz);
                    auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.mass);
                    auto horig = Kokkos::create_mirror_view(p_loc.orig_index);
                    for (int i = 0; i < p_loc.N; i++) horig(i) = id_base + i;
                    Kokkos::deep_copy(p_loc.orig_index, horig);
#ifdef ENABLE_COLLISIONAL
                    if (p_loc.collisional) {
                        auto hpid = Kokkos::create_mirror_view(p_loc.particle_id);
                        auto hsid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.subsystem_id);
                        for (int i = 0; i < p_loc.N; i++) { hpid(i) = id_base + i; hsid(i) = -1; }
                        Kokkos::deep_copy(p_loc.particle_id, hpid);
                        Kokkos::deep_copy(p_loc.subsystem_id, hsid);
                        if (g_collisional.enabled && p_loc.N > 1) {
                            g_subsystem_mgr.allocate_ngb_buffers(std::max(1000, p_loc.N / 2 + 256));
                            g_subsystem_mgr.reset_ngb_count();
                            neighbor_search_subset(p_loc, 0, p_loc.N, G, g_collisional.r_ngb, g_collisional.r_ngb_max, dt_max);
                            g_subsystem_mgr.det_start = 0; g_subsystem_mgr.det_count = p_loc.N;
                            g_subsystem_mgr.detect_from_pairs(p_loc, G, dt_max, g_collisional.r_ngb, g_collisional.r_ngb_max,
                                                              g_collisional.n_orb_secular);
                            g_subsystem_mgr.det_count = -1;
                            // Give globally unique initial subsystem IDs before rebalance() so C.O.M. co-location never collides across ranks!
                            const int sid_base = my_rank * std::max(100000, N_plummer);
                            for (auto& sub : g_subsystem_mgr.active) sub.id += sid_base;
                            g_subsystem_mgr.update_particle_flags(p_loc);
                        }
                        if (v_scale != 1.0) {
                            auto hsid2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.subsystem_id);
                            std::unordered_map<int, std::array<double, 4>> com_v;
                            for (int i = 0; i < p_loc.N; i++) {
                                if (hsid2(i) >= 0) {
                                    auto& c = com_v[hsid2(i)];
                                    c[0] += hm(i); c[1] += hm(i) * hvx(i); c[2] += hm(i) * hvy(i); c[3] += hm(i) * hvz(i);
                                }
                            }
                            for (int i = 0; i < p_loc.N; i++) {
                                if (hsid2(i) >= 0) {
                                    const auto& c = com_v[hsid2(i)];
                                    const double vcx = c[1] / c[0], vcy = c[2] / c[0], vcz = c[3] / c[0];
                                    hvx(i) = vcx * v_scale + (hvx(i) - vcx);
                                    hvy(i) = vcy * v_scale + (hvy(i) - vcy);
                                    hvz(i) = vcz * v_scale + (hvz(i) - vcz);
                                } else {
                                    hvx(i) *= v_scale; hvy(i) *= v_scale; hvz(i) *= v_scale;
                                }
                            }
                        }
                    } else
#endif
                    if (v_scale != 1.0) {
                        for (int i = 0; i < p_loc.N; i++) { hvx(i) *= v_scale; hvy(i) *= v_scale; hvz(i) *= v_scale; }
                    }
                    Kokkos::deep_copy(p_loc.vx, hvx); Kokkos::deep_copy(p_loc.vy, hvy); Kokkos::deep_copy(p_loc.vz, hvz);
                } else {
                    p_loc.allocate(1, coll_dom);
                    p_loc.N = 0;
                }
                dom.assign_local(p_loc);
                p_loc.deallocate();
                dom.rebalance();
            } else {
                if (my_rank == 0) std::fprintf(stderr, "ERROR: DOMAIN_DECOMP supports TEST_CASE = plummer or particle_file\n");
                release_integrator_globals(); Kokkos::finalize(); MPIComm::finalize(); return 1;
            }
            g_profiler.stop(StepProfiler::SETUP_IC);

            g_profiler.start();
            auto compute_domain_global_mom_angmom = [&](double& Mtot, double P[3], double L[3]) {
                double loc[7] = {0, 0, 0, 0, 0, 0, 0};
                if (dom.N_owned > 0) {
                    auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(dom.local.mass, Kokkos::make_pair(0, dom.N_owned)));
                    auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(dom.local.x, Kokkos::make_pair(0, dom.N_owned)));
                    auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(dom.local.y, Kokkos::make_pair(0, dom.N_owned)));
                    auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(dom.local.z, Kokkos::make_pair(0, dom.N_owned)));
                    auto hvx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(dom.local.vx, Kokkos::make_pair(0, dom.N_owned)));
                    auto hvy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(dom.local.vy, Kokkos::make_pair(0, dom.N_owned)));
                    auto hvz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                        Kokkos::subview(dom.local.vz, Kokkos::make_pair(0, dom.N_owned)));
                    for (int i = 0; i < dom.N_owned; i++) {
                        const double m = hm(i);
                        if (!(m > 0.0)) continue;
                        loc[0] += m;
                        loc[1] += m * hvx(i);
                        loc[2] += m * hvy(i);
                        loc[3] += m * hvz(i);
                        loc[4] += m * (hy(i) * hvz(i) - hz(i) * hvy(i));
                        loc[5] += m * (hz(i) * hvx(i) - hx(i) * hvz(i));
                        loc[6] += m * (hx(i) * hvy(i) - hy(i) * hvx(i));
                    }
                }
                double glob[7] = {loc[0], loc[1], loc[2], loc[3], loc[4], loc[5], loc[6]};
#ifdef USE_MPI
                if (MPIComm::is_distributed()) {
                    MPI_CHECK(MPI_Allreduce(loc, glob, 7, MPI_DOUBLE, MPI_SUM, MPIComm::comm()));
                }
#endif
#ifdef ENABLE_COLLISIONAL
                if (coll_dom) {
                    double sink_loc[6] = {
                        g_energy_books.P_sink[0], g_energy_books.P_sink[1], g_energy_books.P_sink[2],
                        g_energy_books.L_sink[0], g_energy_books.L_sink[1], g_energy_books.L_sink[2]
                    };
                    double sink_glob[6] = {sink_loc[0], sink_loc[1], sink_loc[2], sink_loc[3], sink_loc[4], sink_loc[5]};
#ifdef USE_MPI
                    if (MPIComm::is_distributed()) {
                        MPI_CHECK(MPI_Allreduce(sink_loc, sink_glob, 6, MPI_DOUBLE, MPI_SUM, MPIComm::comm()));
                    }
#endif
                    for (int c = 0; c < 3; c++) {
                        glob[1 + c] += sink_glob[c];
                        glob[4 + c] += sink_glob[3 + c];
                    }
                }
#endif
                Mtot = glob[0];
                for (int c = 0; c < 3; c++) { P[c] = glob[1 + c]; L[c] = glob[4 + c]; }
            };
            double ke0 = 0.0, pe0 = 0.0, M0_dom = 0.0, P0_dom[3] = {0, 0, 0}, L0_dom[3] = {0, 0, 0};
            const double E0 = compute_domain_let_total_energy(dom, G, soft2, &ke0, &pe0);
            compute_domain_global_mom_angmom(M0_dom, P0_dom, L0_dom);
            const double L0_mag_dom = std::sqrt(L0_dom[0]*L0_dom[0] + L0_dom[1]*L0_dom[1] + L0_dom[2]*L0_dom[2]);
            double max_dPM_kms_dom = 0.0, max_dL_rel_dom = 0.0;
#ifdef ENABLE_COLLISIONAL
            if (coll_dom) {
                g_collisional.e_ref = e_ref_set > 0.0 ? e_ref_set : std::fabs(E0);
                if (ngb_mass_scaling && dom.N_total > 0) {
                    double loc_m = 0.0, glob_m = 0.0;
                    if (dom.N_owned > 0) {
                        auto pm = dom.local.mass;
                        Kokkos::parallel_reduce("dom_mref", dom.N_owned, KOKKOS_LAMBDA(int i, double& s) { s += pm(i); }, loc_m);
                    }
                    glob_m = loc_m;
#ifdef USE_MPI
                    if (MPIComm::is_distributed()) MPI_CHECK(MPI_Allreduce(&loc_m, &glob_m, 1, MPI_DOUBLE, MPI_SUM, MPIComm::comm()));
#endif
                    g_collisional.ngb_inv_mref = ngb_mref > 0.0 ? (1.0 / ngb_mref) : ((double)dom.N_total / std::max(1e-30, glob_m));
                }
                g_subsystem_mgr.clear();
                StellarPropsCache::get().invalidate();
                g_subsystem_mgr.allocate_ngb_buffers(std::max(1000, dom.N_owned / 4 + 256));
                if (dom.N_owned > 1) {
                    g_subsystem_mgr.reset_ngb_count();
                    neighbor_search_subset(dom.local, 0, dom.N_owned, G, g_collisional.r_ngb, g_collisional.r_ngb_max, dt_max);
                    g_subsystem_mgr.det_start = 0; g_subsystem_mgr.det_count = dom.N_owned;
                    g_subsystem_mgr.detect_from_pairs(dom.local, G, dt_max, g_collisional.r_ngb, g_collisional.r_ngb_max,
                                                      g_collisional.n_orb_secular);
                    g_subsystem_mgr.det_count = -1;
                    g_subsystem_mgr.update_particle_flags(dom.local);
                }
            }
#endif
            g_profiler.stop(StepProfiler::SETUP_DIAG);
            auto t_d1 = std::chrono::high_resolution_clock::now();
            if (my_rank == 0) {
                std::printf("=== RUMI++ DOMAIN_DECOMP + LET-FMM (%s%s): N=%lld across %d ranks (rank 0 owned=%d) ===\n",
                            is_hhs_dom ? "hhs" : "fsi", coll_dom ? ", collisional" : "",
                            (long long)dom.N_total, n_ranks, dom.N_owned);
                std::printf("Setup + rebalance + LET E0: %.3f s  (KE0=%.6e, PE0=%.6e, E0=%.6e)\n",
                            std::chrono::duration<double>(t_d1 - t_d0).count(), ke0, pe0, E0);
                std::fflush(stdout);
            }
            if (profiling_enabled) {
                g_profiler.print_setup();
                g_profiler.print_memory_report(dom.N_owned, n_ranks);
            }

            double t = 0.0;
            int step = 0;
            bool fsi_valid = false;
            auto t_loop0 = std::chrono::high_resolution_clock::now();
            while (t < t_final) {
                fence_stats::report(step, false);   // reset: count only this step
                auto st0 = std::chrono::high_resolution_clock::now();
                g_step_in_progress = step + 1;
                g_profiler.start();
                {
                    StepProfiler::Region r_(g_profiler, StepProfiler::HHS);
                    if (is_hhs_dom) {
                        hhs_fsi_step_domain_let(dom, dt_max, G, soft2, dt_min, eta);
                        fsi_valid = false;
                    } else {
                        fsi_step_domain_let(dom, G, soft2, dt_max, fsi_valid);
                        fsi_valid = true;
                    }
                }
                g_profiler.stop(StepProfiler::STEP);
                t += dt_max;
                step++;
                if (step % 10 == 0) {
#ifdef ENABLE_COLLISIONAL
                    if (coll_dom && dom.N_owned > 0) {
                        const int sid_base = my_rank * std::max(100000, (int)std::min<int64_t>(dom.N_total, 100000000LL));
                        auto hsid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                                        Kokkos::subview(dom.local.subsystem_id, Kokkos::make_pair(0, dom.N_owned)));
                        for (int i = 0; i < dom.N_owned; i++) if (hsid(i) >= 0) hsid(i) += sid_base;
                        Kokkos::deep_copy(Kokkos::subview(dom.local.subsystem_id, Kokkos::make_pair(0, dom.N_owned)), hsid);
                    }
#endif
                    dom.rebalance();
                    fsi_valid = false;
#ifdef ENABLE_COLLISIONAL
                    if (coll_dom) {
                        g_subsystem_mgr.clear();
                        StellarPropsCache::get().invalidate();
                        if (dom.N_owned > 1) {
                            g_subsystem_mgr.allocate_ngb_buffers(std::max(1000, dom.N_owned / 4 + 256));
                            g_subsystem_mgr.reset_ngb_count();
                            neighbor_search_subset(dom.local, 0, dom.N_owned, G, g_collisional.r_ngb, g_collisional.r_ngb_max, dt_max);
                            g_subsystem_mgr.det_start = 0; g_subsystem_mgr.det_count = dom.N_owned;
                            g_subsystem_mgr.detect_from_pairs(dom.local, G, dt_max, g_collisional.r_ngb, g_collisional.r_ngb_max,
                                                              g_collisional.n_orb_secular);
                            g_subsystem_mgr.det_count = -1;
                            g_subsystem_mgr.update_particle_flags(dom.local);
                        }
                    }
#endif
                }
                auto st1 = std::chrono::high_resolution_clock::now();
                const double sw = std::chrono::duration<double>(st1 - st0).count();
                g_profiler.step_wall_total += sw;
                g_profiler.step_count++;
                g_profiler.count(StepProfiler::C_STEPS, 1);
                fence_stats::report(step, my_rank == 0);
                if (my_rank == 0 && step <= 5) {
                    std::printf("Step %d: %.3fs, dt=%.2e Myr\n", step, sw, dt_max * g_units.time_unit_myr);
                    std::fflush(stdout);
                }
                if (print_interval > 0 && step % print_interval == 0) {
                    {
                        StepProfiler::Region r_diag_(g_profiler, StepProfiler::DIAG);
                        double ke = 0.0, pe = 0.0, M_now = 0.0, P_now[3] = {0, 0, 0}, L_now[3] = {0, 0, 0};
                        const double E = compute_domain_let_total_energy(dom, G, soft2, &ke, &pe);
                        compute_domain_global_mom_angmom(M_now, P_now, L_now);
                        const double rel_dE = std::fabs((E - E0) / (std::fabs(E0) + 1e-30));
                        const double dPx = P_now[0] - P0_dom[0], dPy = P_now[1] - P0_dom[1], dPz = P_now[2] - P0_dom[2];
                        const double dPM_kms = std::sqrt(dPx*dPx + dPy*dPy + dPz*dPz) / std::max(1e-30, M0_dom);
                        const double L_mag_now = std::sqrt(L_now[0]*L_now[0] + L_now[1]*L_now[1] + L_now[2]*L_now[2]);
                        const double rel_dL = L0_mag_dom > 1e-30 ? std::fabs(L_mag_now - L0_mag_dom) / L0_mag_dom : 0.0;
                        note_dE_rel(rel_dE);
                        max_dPM_kms_dom = std::max(max_dPM_kms_dom, dPM_kms);
                        max_dL_rel_dom = std::max(max_dL_rel_dom, rel_dL);
                        if (my_rank == 0) {
                            std::printf("  [LET diag] step=%d  t=%.4e Myr  N=%lld  |dE/E0|=%.3e  |dP|/M=%.3e km/s  |dL/L0|=%.3e\n",
                                        step, t * g_units.time_unit_myr, (long long)dom.N_total, rel_dE, dPM_kms, rel_dL);
                            std::fflush(stdout);
                        }
                    }
                    g_profiler.report_step = step;
                    g_profiler.report_t_myr = t * g_units.time_unit_myr;
                    if (profiling_enabled) g_profiler.print_report((int)std::min<int64_t>(dom.N_total, INT_MAX), n_ranks);
                    g_profiler.reset();
                }
#ifdef USE_HDF5
                if (snapshot_interval > 0 && step % snapshot_interval == 0) {
                    char spath[512];
                    std::snprintf(spath, sizeof(spath), "%s/%s_%03d.hdf5",
                                  cfg.get_str("SNAPSHOT_DIR").c_str(), cfg.get_str("SNAPSHOT_BASE").c_str(), step);
                    dom.write_hdf5_striped(spath, t);
                }
#endif
            }
            auto t_loop1 = std::chrono::high_resolution_clock::now();
            double keF = 0.0, peF = 0.0, MF_dom = 0.0, PF_dom[3] = {0, 0, 0}, LF_dom[3] = {0, 0, 0};
            const double EF = compute_domain_let_total_energy(dom, G, soft2, &keF, &peF);
            compute_domain_global_mom_angmom(MF_dom, PF_dom, LF_dom);
            const double final_dE = std::fabs((EF - E0) / (std::fabs(E0) + 1e-30));
            const double dPxF = PF_dom[0] - P0_dom[0], dPyF = PF_dom[1] - P0_dom[1], dPzF = PF_dom[2] - P0_dom[2];
            const double final_dPM_kms = std::sqrt(dPxF*dPxF + dPyF*dPyF + dPzF*dPzF) / std::max(1e-30, M0_dom);
            const double LF_mag_dom = std::sqrt(LF_dom[0]*LF_dom[0] + LF_dom[1]*LF_dom[1] + LF_dom[2]*LF_dom[2]);
            const double final_dL_rel = L0_mag_dom > 1e-30 ? std::fabs(LF_mag_dom - L0_mag_dom) / L0_mag_dom : 0.0;
            note_dE_rel(final_dE);
            max_dPM_kms_dom = std::max(max_dPM_kms_dom, final_dPM_kms);
            max_dL_rel_dom = std::max(max_dL_rel_dom, final_dL_rel);
            if (my_rank == 0) {
                std::printf("Step wall  %.3f s (%d steps, %.3f ms/step)\n",
                            std::chrono::duration<double>(t_loop1 - t_loop0).count(), step,
                            step > 0 ? 1e3 * std::chrono::duration<double>(t_loop1 - t_loop0).count() / step : 0.0);
                std::printf("max |dE/E0| = %.15e\n", dE_rel_max());
                std::printf("max |dP|/M  = %.15e km/s\n", max_dPM_kms_dom);
                std::printf("max |dL/L0| = %.15e\n", max_dL_rel_dom);
                std::fflush(stdout);
            }
            dom.deallocate();
#ifdef ENABLE_COLLISIONAL
            g_logh_batch = SubsystemBatch();
            g_subsystem_mgr = SubsystemManager();
#endif
            release_integrator_globals();
            Kokkos::finalize();
            MPIComm::finalize();
            return 0;
        }

        Particles p;
        DistributedParticles dp;  // For multi-GPU mode
        const char* const* names = nullptr;
        bool use_distributed = MPIComm::is_distributed();

        if (my_rank == 0) {
            std::printf("Initializing particles...\n"); std::fflush(stdout);
        }
        auto t_init0 = std::chrono::high_resolution_clock::now();
        g_profiler.start();

        // Initialize particles on rank 0 (or all ranks for single-GPU)
        // Binary test parameters
        double binary_a_pc  = cfg.get_double("BINARY_A_PC");
        double binary_e     = cfg.get_double("BINARY_E");
        double binary_m1    = cfg.get_double("BINARY_M1");
        double binary_m2    = cfg.get_double("BINARY_M2");
        double binary_rot   = cfg.get_double("BINARY_ROT_DEG");

        // Triple test parameters
        double triple_a_in  = cfg.get_double("TRIPLE_A_IN_PC");
        double triple_e_in  = cfg.get_double("TRIPLE_E_IN");
        double triple_m1    = cfg.get_double("TRIPLE_M1");
        double triple_m2    = cfg.get_double("TRIPLE_M2");
        double triple_a_out = cfg.get_double("TRIPLE_A_OUT_PC");
        double triple_e_out = cfg.get_double("TRIPLE_E_OUT");
        double triple_m3    = cfg.get_double("TRIPLE_M3");
        double triple_incl  = cfg.get_double("TRIPLE_INCL_DEG");
        bool triple_outer_first = cfg.get_bool("TRIPLE_OUTER_FIRST");
        double triple_in_rot = cfg.get_double("TRIPLE_IN_ROT_DEG");
        double triple_in_start_q = cfg.get_double("TRIPLE_IN_START_Q");
        double triple_out_start_q = cfg.get_double("TRIPLE_OUT_START_Q");

#ifdef USE_HDF5
        RunState rs;   // run-loop state of a restart (written and read by io/restart.cpp)
        if (resuming) {
            // Every rank reads the file: particles, subsystems, books, merger tree, escaper log, run state
            try {
                read_restart(restart_arg, p, rs, true);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "ERROR: restart from %s: %s\n", restart_arg.c_str(), e.what());
                Kokkos::finalize(); MPIComm::finalize(); return 1;
            }
            if (rs.integrator != integrator || rs.test != test)
                std::fprintf(stderr, "WARNING: restart file was written by INTEGRATOR=%s TEST_CASE=%s\n",
                             rs.integrator.c_str(), rs.test.c_str());
            if (my_rank == 0)
                std::printf("Restart: %s, step %d, t = %.10e Myr, N = %d\n", restart_arg.c_str(), rs.step,
                            rs.t * g_units.time_unit_myr, p.N);
        }
#endif
        if (resuming) {
            if (test == "outer_planets") names = outer_planet_names;
        } else if (my_rank == 0 || !use_distributed) {
            if (test == "outer_planets") {
                init_outer_planets(p);
                names = outer_planet_names;
            } else if (test == "plummer") {
                init_plummer(p, N_plummer, M_total_msun, r_half_pc, seed, mass_dist, age_gyr, metallicity,
                             remove_bh, binary_frac, bin_a_min_au, bin_a_max_au,
                             add_imbh, imbh_m1, imbh_m2, imbh_a_pc, imbh_e, imbh_spin,
                             r_break_au, &ic_sse_cfg, binary_pop, binary_peri_check);
            } else if (test == "binary_test") {
                init_binary_test(p, binary_a_pc, binary_e, binary_m1, binary_m2, binary_rot);
                set_binary_spins(p, cfg);
            } else if (test == "binary_test_peri") {
                init_binary_test_peri(p, binary_a_pc, binary_e, binary_m1, binary_m2);
                set_binary_spins(p, cfg);
            } else if (test == "triple_test") {
                init_triple_test(p, triple_a_in, triple_e_in, triple_m1, triple_m2,
                                 triple_a_out, triple_e_out, triple_m3, triple_incl, triple_outer_first,
                                 triple_in_rot, triple_in_start_q, triple_out_start_q);
            } else if (test == "particle_file") {
                init_particle_file(p, cfg.get_str("IC_FILE"));
            } else if (test == "quad22_test") {
                init_quad22_test(p, cfg.get_double("QUAD_M1"), cfg.get_double("QUAD_M2"), cfg.get_double("QUAD_A1_PC"),
                                 cfg.get_double("QUAD_E1"), cfg.get_double("QUAD_M3"), cfg.get_double("QUAD_M4"),
                                 cfg.get_double("QUAD_A2_PC"), cfg.get_double("QUAD_E2"), cfg.get_double("QUAD_A_OUT_PC"),
                                 cfg.get_double("QUAD_E_OUT"), cfg.get_double("QUAD_INCL_DEG"));
            } else {
                std::fprintf(stderr, "Unknown test case: %s\n", test.c_str());
                MPIComm::finalize();
                Kokkos::finalize();
                return 1;
            }
        }

#ifdef ENABLE_COLLISIONAL
        // Test cases: stellar radius of every non-BH body (collision tests; 0: none)
        {
            const double r_test = cfg.get_double("TEST_STELLAR_RADIUS_RSUN");
            if (!resuming && r_test > 0.0 && p.collisional && (my_rank == 0 || !use_distributed)) {
                auto h_st = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.stellar_type);
                auto h_sr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.stellar_radius);
                for (int i = 0; i < p.N; i++) h_sr(i) = h_st(i) < 10 ? r_test : 0.0;
                Kokkos::deep_copy(p.stellar_radius, h_sr);
                StellarPropsCache::get().invalidate();
            }
        }
        // Test cases: TEST_BOOST_KMS = "vx,vy,vz" adds a uniform velocity to every body (frame-invariance tests, e.g.
        // of the PN terms: KETJU, Mannerkoski et al. 2023, sec. 2.2)
        {
            const std::string boost = cfg.get_str("TEST_BOOST_KMS");
            if (!resuming && !boost.empty() && test != "plummer" && (my_rank == 0 || !use_distributed)) {
                double bv[3] = {0, 0, 0};
                std::sscanf(boost.c_str(), "%lf%*[, ]%lf%*[, ]%lf", &bv[0], &bv[1], &bv[2]);
                auto hvx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vx);
                auto hvy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vy);
                auto hvz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vz);
                for (int i = 0; i < p.N; i++) { hvx(i) += bv[0]; hvy(i) += bv[1]; hvz(i) += bv[2]; }
                Kokkos::deep_copy(p.vx, hvx); Kokkos::deep_copy(p.vy, hvy); Kokkos::deep_copy(p.vz, hvz);
            }
        }
#endif

        // Convert initial positions to integer representation (before MPI distribution)
        if (!resuming && use_integer_positions && (my_rank == 0 || !use_distributed)) {
            p.ensure_int_pos();
            auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
            auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
            auto h_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
            auto h_ix = Kokkos::create_mirror_view(p.ix);
            auto h_iy = Kokkos::create_mirror_view(p.iy);
            auto h_iz = Kokkos::create_mirror_view(p.iz);
            for (int i = 0; i < p.N; i++) {
                h_ix(i) = llrint(h_x(i) * int_pos_inv_scale);
                h_iy(i) = llrint(h_y(i) * int_pos_inv_scale);
                h_iz(i) = llrint(h_z(i) * int_pos_inv_scale);
                h_x(i) = (double)h_ix(i) * int_pos_scale;  // snap to integer grid
                h_y(i) = (double)h_iy(i) * int_pos_scale;
                h_z(i) = (double)h_iz(i) * int_pos_scale;
            }
            Kokkos::deep_copy(p.ix, h_ix);
            Kokkos::deep_copy(p.iy, h_iy);
            Kokkos::deep_copy(p.iz, h_iz);
            Kokkos::deep_copy(p.x, h_x);
            Kokkos::deep_copy(p.y, h_y);
            Kokkos::deep_copy(p.z, h_z);
        }

        // Distribute particles across ranks if using MPI
        if (use_distributed) {
            dp.distribute_initial(p);
#ifdef USE_HDF5
            // The broadcast carries only some fields: every rank overwrites its replica with the whole saved state
            if (resuming) {
                try {
                    read_restart(restart_arg, dp.local, rs, false);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "ERROR: restart from %s: %s\n", restart_arg.c_str(), e.what());
                    MPIComm::finalize(); return 1;
                }
            }
#endif
            // After distribution, each rank works with dp.local
            // Rank 0's 'p' is no longer valid - use dp for all operations
        }

        g_profiler.stop(StepProfiler::SETUP_IC);
        auto t_init1 = std::chrono::high_resolution_clock::now();
        if (my_rank == 0) {
            std::printf("Particle init: %.3f s\n", std::chrono::duration<double>(t_init1-t_init0).count());
            std::fflush(stdout);
        }

        // Check for duplicate positions in initial conditions (sort-based O(N log N))
        if (my_rank == 0) {
            Particles& check_p = use_distributed ? dp.local : p;
            auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), check_p.x);
            auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), check_p.y);
            auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), check_p.z);
            std::vector<int> idx(check_p.N);
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                if (hx(a) != hx(b)) return hx(a) < hx(b);
                if (hy(a) != hy(b)) return hy(a) < hy(b);
                return hz(a) < hz(b);
            });
            int n_dup = 0;
            for (int k = 1; k < check_p.N; k++) {
                int i = idx[k-1], j = idx[k];
                if (hx(i) == hx(j) && hy(i) == hy(j) && hz(i) == hz(j)) {
                    std::printf("  IC DUPLICATE: idx %d and %d at (%.15e, %.15e, %.15e)\n",
                                i, j, hx(i), hy(i), hz(i));
                    if (++n_dup >= 20) break;
                }
            }
            if (n_dup == 0)
                std::printf("  IC check: no duplicate positions found\n");
        }

        bool is_cluster = (test == "plummer");

        // Get particle count (local or total depending on mode)
        int N_display = use_distributed ? dp.N_total : p.N;

        const char* mode_str = (integrator == "hhs") ? "hhs" : "fsi";
        if (my_rank == 0) {
            std::printf("=== RUMI++: %s, %s test, N=%d ===\n",
                        mode_str, test.c_str(), N_display);
            if (use_distributed) {
                std::printf("    Distributed mode: %d ranks, %d local particles\n",
                            n_ranks, dp.N_local);
            }
            std::fflush(stdout);
            if (g_units.dimensionless) {
                std::printf("Units: %s (dimensionless Henon, G=%.6g)\n", g_units.name.c_str(), G);
            } else {
                std::printf("Units: %s (L=%.4e cm, M=%.4e g, V=%.4e cm/s, T=%.4e s, G=%.6e)\n",
                            g_units.name.c_str(), g_units.UnitLength_in_cm, g_units.UnitMass_in_g,
                            g_units.UnitVelocity_in_cm_per_s, g_units.UnitTime_in_s, G);
            }
            const char* t_unit_str = g_units.dimensionless ? "TU" : "Myr";
            const char* l_unit_str = g_units.dimensionless ? "LU" : "pc";
            std::printf("G=%.4e  soft=%.4e %s  dt_max=%.4e %s  dt_min=%.4e %s",
                        G, soft_pc, l_unit_str, dt_max * g_units.time_unit_myr, t_unit_str,
                        dt_min * g_units.time_unit_myr, t_unit_str);
#ifdef ENABLE_COLLISIONAL
            std::printf("  eta_ff=%.4f  eta_fb=%.4f\n",
                        g_collisional.eta_ff, g_collisional.eta_fb);
#else
            std::printf("  eta=%.4f\n", eta);
#endif
            std::printf("t_final=%.4e %s  print_interval=%d  profiling=%s\n",
                        t_final * g_units.time_unit_myr, t_unit_str, print_interval,
                        profiling_enabled ? "true" : "false");
            if (use_integer_positions) {
                std::printf("Integer positions: domain=%.1f pc, resolution=%.2e pc\n",
                            domain_halfsize, int_pos_scale);
            }
            if (use_tree) {
                std::printf("Barnes-Hut tree: theta=%.2f, n_leaf=%d, n_group=%d, threshold=%d\n",
                            tree_theta, tree_n_leaf, tree_n_group, tree_threshold);
            }
            if (use_fmm) {
                std::printf("FMM self-gravity: p=%d, theta=%.2f, n_leaf=%d, threshold=%d, kernel=%s%s\n",
                            fmm_order, fmm_theta, fmm_n_leaf, fmm_threshold,
                            (g_softening.spline && soft_pc > 0.0) ? "spline" : "none",
                            (integrator == "hhs" && fmm_hhs_mode > 0)
                                ? (fmm_hhs_mode == 1 ? ", hhs_mode=depth0_slow"
                                                     : (fmm_hhs_mode == 2 ? ", hhs_mode=depth0_all" : ", hhs_mode=all_depths"))
                                : "");
            }
#ifdef ENABLE_COLLISIONAL
            if (g_collisional.enabled) {
                std::printf("Collisional mode: r_ngb=%.2e, r_ngb_max=%.2e, eta_gbs=%.2e\n",
                            g_collisional.r_ngb, g_collisional.r_ngb_max, g_collisional.eta_gbs);
                std::printf("  PRESET=%s: FLYBY_CM_EPS=%.1e, ETA_RESTART=%.1e\n", cfg.get_str("PRESET").c_str(),
                            g_collisional.flyby_cm_eps, g_collisional.eta_restart);
                std::printf("  PN order=%d, M_PN=%.1f M_sun, MSTAR threshold=%d\n",
                            g_collisional.pn_order, g_collisional.m_pn, g_collisional.mstar_threshold);
                if (g_collisional.sdar)
                    std::printf("  SDAR slow-down in LogH subsystems: k_ref=%.1e, c=%.3g\n",
                                g_collisional.sdar_kref, g_collisional.sdar_c);
                if (g_collisional.sse_enabled) {
                    std::printf("  SSE: Z=%.4f, wind=%s, remnant=%s, ppisn=%s, ecsn=%s, natal kicks=%s\n",
                                g_collisional.sse_metallicity,
                                g_collisional.sse_wind.c_str(),
                                g_collisional.sse_remnant.c_str(),
                                g_collisional.sse_ppisn.c_str(),
                                g_collisional.sse_ecsn.c_str(),
                                g_collisional.sse_natal_kicks.c_str());
                }
            }
#endif
            std::printf("\n");
            std::fflush(stdout);
            if (profiling_enabled) {
                g_profiler.print_memory_report(N_display, n_ranks);
            }
        }

        auto levels = build_levels(dt_max, dt_min);

        // Get reference to working particles (local for distributed, p for single)
        Particles& work_p = use_distributed ? dp.local : p;

#ifdef ENABLE_COLLISIONAL
        // Allocate neighbor pair buffers before initial force computation
        // so the force kernels can detect close pairs
        if (g_collisional.enabled) {
            int max_pairs = std::max(1000, work_p.N / 10);
            g_subsystem_mgr.allocate_ngb_buffers(max_pairs);
            g_subsystem_mgr.reset_ngb_count();
            if (my_rank == 0) {
                std::printf("Collisional: neighbor buffer allocated for %d pairs\n", max_pairs);
                std::fflush(stdout);
            }
        }

        // Initialize SSE context for runtime stellar evolution
        SSEContext* g_sse_ctx = nullptr;
        if (g_collisional.enabled && g_collisional.sse_enabled) {
            auto sse_cfg = make_sse_config(g_collisional.sse_wind,
                                            g_collisional.sse_remnant,
                                            g_collisional.sse_ppisn,
                                            g_collisional.sse_ecsn,
                                            g_collisional.sse_mxns,
                                            g_collisional.sse_flbv);
            g_sse_ctx = new SSEContext(g_collisional.sse_metallicity, sse_cfg);
        }
#endif

#ifdef ENABLE_COLLISIONAL
        // FLYBY_CM_EPS scale: |E0| (the energy the run's |dE/E| refers to)
        if (!resuming && g_collisional.enabled && (g_collisional.flyby_cm_eps > 0.0 || g_collisional.subsys_err_tol > 0.0))   // restarts restore it
            g_collisional.e_ref = e_ref_set > 0.0 ? e_ref_set : std::fabs(compute_diagnostics(work_p, G, soft2).E_total);
        // NGB_MASS_SCALING: <m> of the initial particles (fixed for the run)
        // (restarts restore it: recomputing it from the evolved particles would change the neighbour radius)
        if (g_collisional.enabled && ngb_mass_scaling && work_p.N > 0) {
            if (!resuming) {
                double m_sum = 0.0;
                auto pm = work_p.mass;
                Kokkos::parallel_reduce("ngb_mref", work_p.N, KOKKOS_LAMBDA(int i, double& s) { s += pm(i); }, m_sum);
                g_collisional.ngb_inv_mref = work_p.N / m_sum;
                if (ngb_mref > 0.0) g_collisional.ngb_inv_mref = 1.0 / ngb_mref;
            }
            if (my_rank == 0) std::printf("NGB_MASS_SCALING: <m> = %.4f Msun\n", 1.0 / g_collisional.ngb_inv_mref);
        }
#endif
        // Initial forces, subsystems and levels (a restart continues from the saved ones instead)
        if (!resuming) {
            // Initial force computation + adaptive timestep
            if (my_rank == 0) {
                std::printf("Computing initial forces...\n"); std::fflush(stdout);
            }
            auto t0 = std::chrono::high_resolution_clock::now();
            g_profiler.start();

            if (use_distributed) {
                compute_acceleration_and_timestep_distributed(dp, G, soft2, eta);
            } else {
                compute_global_acceleration_and_timestep(work_p, G, soft2, eta);
            }

            auto t1 = std::chrono::high_resolution_clock::now();
            if (my_rank == 0) {
                std::printf("Initial forces: %.3f s\n", std::chrono::duration<double>(t1-t0).count());
                std::fflush(stdout);
            }

#ifdef ENABLE_COLLISIONAL
            // Initial subsystem detection using standalone neighbor search
            if (g_collisional.enabled) {
                g_subsystem_mgr.reset_ngb_count();
                neighbor_search_subset(work_p, 0, work_p.N, G,
                                       g_collisional.r_ngb, g_collisional.r_ngb_max, dt_max);
                g_subsystem_mgr.detect_from_pairs(work_p, G, dt_max,
                                                   g_collisional.r_ngb, g_collisional.r_ngb_max,
                                                   g_collisional.n_orb_secular);
                g_subsystem_mgr.update_particle_flags(work_p);
                g_subsystem_mgr.reset_step_diagnostics();
                g_subsystem_mgr.accumulate_diagnostics();
                if (my_rank == 0) g_subsystem_mgr.print_step_summary();
            }
#endif

            assign_levels(work_p, levels);
            work_p.partition_by_level();
            g_profiler.stop(StepProfiler::SETUP_FORCES);
        }
#ifdef ENABLE_COLLISIONAL
        if (resuming && work_p.collisional) g_subsystem_mgr.rebuild_pid_to_idx(work_p);
#endif

        if (my_rank == 0) {
            print_timebin_table(work_p, levels, -1.0, 0.0, 0.0, 0.0, 0, is_cluster);
        }

        // Print dt range
        if (my_rank == 0) {
            auto h_dt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), work_p.dt_adapt);
            double mn = 1e30, mx = 0;
            for (int i = 0; i < work_p.N; i++) {
                if (h_dt(i) < mn) mn = h_dt(i);
                if (h_dt(i) > mx) mx = h_dt(i);
            }
            std::printf("Particle dt range: [%.4e, %.4e] Myr\n\n", mn * g_units.time_unit_myr, mx * g_units.time_unit_myr);
        }

#ifdef ENABLE_COLLISIONAL
        BinaryTracker bin_tracker;
        SpinTracker spin_tracker;
        if ((test == "binary_test" || test == "binary_test_peri") && g_collisional.enabled && my_rank == 0) {
            bin_tracker.init(work_p, G);
            spin_tracker.init(work_p, G);
        }
        TripleTracker triple_tracker;
        if (test == "triple_test" && g_collisional.enabled && my_rank == 0) {
            triple_tracker.init(work_p, G);
        }
#endif
#ifdef USE_HDF5
        // Trackers continue from their saved state (tracker output of a restarted run equals the uninterrupted one)
        auto save_run_state = [&](double t_now, int step_now) {
            rs.t = t_now; rs.step = step_now; rs.integrator = integrator; rs.test = test;
#ifdef ENABLE_COLLISIONAL
            rs.put("bin_tracker", bin_tracker); rs.put("spin_tracker", spin_tracker);
            rs.put("triple_tracker", triple_tracker);
#endif
        };
        if (resuming) {
#ifdef ENABLE_COLLISIONAL
            rs.get("bin_tracker", bin_tracker); rs.get("spin_tracker", spin_tracker);
            rs.get("triple_tracker", triple_tracker);
#endif
        }
#endif

        g_profiler.start();
        auto diag0 = compute_diagnostics(work_p, G, soft2);   // collective under MPI: every rank, also on a restart
        g_profiler.stop(StepProfiler::SETUP_DIAG);
#ifdef USE_HDF5
        if (resuming) diag0 = rs.diag0;
        else rs.diag0 = diag0;
#endif
        if (my_rank == 0 && !resuming) dump_particles(work_p, 0);

        g_profiler.report_step = 0; g_profiler.report_t_myr = 0.0;   // the state the run starts from
#ifdef USE_HDF5
        if (resuming) { g_profiler.report_step = rs.step; g_profiler.report_t_myr = rs.t * g_units.time_unit_myr; }
#endif
        if (profiling_enabled) g_profiler.print_setup();   // collective; the first interval starts here
        if (my_rank == 0) {
            std::printf("Running...\n"); std::fflush(stdout);
        }

        // TIDAL_FIELD = none | pointmass | loghalo (gravity/tidal_field.h): host galaxy, cluster on a circular orbit
        // at GALAXY_R_PC; GALAXY_MASS_MSUN (point mass) or GALAXY_VC_KMS, GALAXY_RC_PC (logarithmic halo)
        {
            const std::string tf = cfg.get_str("TIDAL_FIELD");
            g_tidal.type = tf == "pointmass" ? TidalField::POINT_MASS : tf == "loghalo" ? TidalField::LOG_HALO
                                                                                       : TidalField::NONE;
            if (tf != "none" && !g_tidal.on()) { std::fprintf(stderr, "Unknown TIDAL_FIELD '%s'\n", tf.c_str()); return 1; }
            g_tidal.M_gal = cfg.get_double("GALAXY_MASS_MSUN");
            g_tidal.V_c = cfg.get_double("GALAXY_VC_KMS");
            g_tidal.R_c = cfg.get_double("GALAXY_RC_PC");
            if (g_tidal.on() && !resuming) g_tidal.init_circular(cfg.get_double("GALAXY_R_PC"), G);
            if (g_tidal.on() && my_rank == 0)
                std::printf("Tidal field %s: reference at (%.6g, %.6g, %.6g) pc, v = (%.6g, %.6g, %.6g) km/s\n", tf.c_str(),
                            g_tidal.X[0], g_tidal.X[1], g_tidal.X[2], g_tidal.V[0], g_tidal.V[1], g_tidal.V[2]);
        }
        auto tidal_print = [&](int step_now) {
            if (g_tidal.on() && my_rank == 0 && step_now % print_interval == 0)
                std::printf("TIDAL step %d X %.12e %.12e %.12e V %.12e %.12e %.12e E_tidal %.6e\n", step_now, g_tidal.X[0],
                            g_tidal.X[1], g_tidal.X[2], g_tidal.V[0], g_tidal.V[1], g_tidal.V[2]
#ifdef ENABLE_COLLISIONAL
                            , g_energy_books.E_tidal
#else
                            , 0.0
#endif
                            );
        };
        auto wall_start = std::chrono::high_resolution_clock::now();

        double t = 0;
        int step = 0;
        // CLUSTER_DIAG_INTERVAL (steps, 0: off): density centre, core, Lagrangian radii and bound pairs
        // (io/cluster_diag.h) appended to CLUSTER_DIAG_FILE by rank 0 (the full replica)
        const int cluster_diag_interval = cfg.get_int("CLUSTER_DIAG_INTERVAL");
        const std::string cluster_diag_file = cfg.get_str("CLUSTER_DIAG_FILE");
        const double cluster_diag_rpair = cfg.get_double("CLUSTER_DIAG_RPAIR_PC");
        auto cluster_diag_now = [&](double t_now, int step_now) {
            if (cluster_diag_interval <= 0 || step_now % cluster_diag_interval != 0 || my_rank != 0) return;
            StepProfiler::Region r_(g_profiler, StepProfiler::CLUSTER_DIAG);
            append_cluster_diag(cluster_diag_file, step_now,
                                compute_cluster_diag(work_p, G, t_now * g_units.time_unit_myr, cluster_diag_rpair));
        };
        if (!resuming) cluster_diag_now(t, step);
#ifdef ENABLE_COLLISIONAL
        g_gw_log.on = g_gw_log.on && g_collisional.enabled;
        g_gw_log.open(resuming);   // resumed: the rows written up to the restart point are kept, later ones dropped
#endif
#ifdef USE_HDF5
        if (resuming) { t = rs.t; step = rs.step; }
        int last_restart_step = resuming ? step : -1, last_snapshot_step = -1;
        int last_restart_snap = resuming ? rs.snapshot_index : -1;   // a later snapshot changes the restart state
        double max_step_wall = 0.0;
        bool stop_run = false;
        // Snapshot (all ranks enter: the diagnostics are collective) and restart file of the state after step_now
        // SNAPSHOT_CLUSTER_DIAG (default on): density centre, core, Lagrangian radii, binaries in the snapshot Header
        const bool snapshot_cluster_diag = cfg.get_bool("SNAPSHOT_CLUSTER_DIAG");
        auto write_snapshot_now = [&](double t_now, int step_now) {
            if (snapshot_interval <= 0 || last_snapshot_step == step_now) return;
            StepProfiler::Region r_(g_profiler, StepProfiler::SNAPSHOT_IO);
            SnapshotMeta sm;
            sm.t = t_now; sm.step = step_now; sm.index = rs.snapshot_index; sm.G = G; sm.soft2 = soft2;
            sm.integrator = integrator;
            sm.diag = compute_diagnostics(work_p, G, soft2);
            sm.diag0 = diag0;
            sm.config_json = config_json(cfg.params);
#ifdef ENABLE_COLLISIONAL
            gw_census(work_p, g_subsystem_mgr, G, g_collisional.c_code, t_now);   // compact binaries, t_gw < GW_CENSUS
#endif
            if (my_rank == 0) {
                if (snapshot_cluster_diag) {
                    sm.has_cluster = true;
                    sm.cluster = compute_cluster_diag(work_p, G, t_now * g_units.time_unit_myr, cluster_diag_rpair);
                }
                std::string path = write_snapshot(snap_opt, work_p, sm);
                std::printf("Snapshot %d written: %s\n", rs.snapshot_index, path.c_str());
                std::fflush(stdout);
            }
            rs.snapshot_index++;
            last_snapshot_step = step_now;
        };
        auto write_restart_now = [&](double t_now, int step_now) {
            if (last_restart_step == step_now && last_restart_snap == rs.snapshot_index) return;
            StepProfiler::Region r_(g_profiler, StepProfiler::RESTART_IO);
            save_run_state(t_now, step_now);
#ifdef ENABLE_COLLISIONAL
            g_gw_log.flush();   // the restart stores the row count of gw_events.dat
#endif
            // Replicated MPI state: every rank must hold the same state, rank 0 writes it
            bool agree = !use_distributed || dp.replicas_agree(step_now);
            agree = ranks_agree_on_run_state(rs) && agree;
            if (!agree) { exit_code = 3; stop_run = true; return; }
            if (my_rank == 0) {
                std::string path = write_restart(restart_opt, work_p, rs, cfg.text, cfg.params);
                std::printf("Restart file written: %s (step %d, t = %.10e Myr)\n", path.c_str(), step_now,
                            t_now * g_units.time_unit_myr);
                std::fflush(stdout);
            }
            MPIComm::barrier();
            last_restart_step = step_now;
            last_restart_snap = rs.snapshot_index;
        };
        // After every step: snapshots, periodic restart files, and the wall-clock / SIGUSR1 stop
        auto after_step_io = [&](double t_now, int step_now, double step_wall) {
            StepProfiler::Region r_(g_profiler, StepProfiler::OUTPUT_IO);
            if (snapshot_interval > 0 && step_now % snapshot_interval == 0) write_snapshot_now(t_now, step_now);
            if (!restart_output) return;
            max_step_wall = std::max(max_step_wall, step_wall);
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - prog_start).count();
            // Stop when the next step (taken as 1.5 x the slowest so far) plus a minute for the file may not fit
            bool stop = stop_requested() ||
                        (walltime_limit_s > 0.0 && elapsed + 1.5 * max_step_wall + 60.0 > walltime_limit_s);
            stop = any_rank(stop);
            if (stop || (restart_interval > 0 && step_now % restart_interval == 0)) write_restart_now(t_now, step_now);
            if (stop) {
                if (my_rank == 0)
                    std::printf("STOP: %s, restart file written at step %d\n",
                                stop_requested() ? "SIGUSR1" : "WALLTIME_LIMIT reached", step_now);
                stop_run = true;
            }
        };
        if (!resuming && snapshot_interval > 0) write_snapshot_now(t, step);
        // STALL_RESTART: the restart file of the state before the current step, in <RESTART_DIR>/stall_roll (one kept)
        RestartOptions roll_opt;
        roll_opt.dir = restart_opt.dir + "/stall_roll";
        roll_opt.keep = 1;
        auto write_roll = [&](double t_now, int step_now) {
            if (!stall_restart) return;
            StepProfiler::Region r_(g_profiler, StepProfiler::RESTART_IO);
            save_run_state(t_now, step_now);
#ifdef ENABLE_COLLISIONAL
            g_gw_log.flush();
#endif
            if (my_rank == 0) {
                std::filesystem::create_directories(roll_opt.dir);
                write_restart(roll_opt, work_p, rs, cfg.text, cfg.params);
            }
            MPIComm::barrier();
        };
#endif
        // STALL_FACTOR / STALL_DE_FACTOR: a step that took longer, or whose energy change |E(t) - E(t - dt)| / |E0|
        // (the ETA_RESTART check, ETA_RESTART > 0) was larger, than this x the median of the previous steps (at
        // least 3, the last 16; energy changes below 1e-13 never count) names what made it so (core/stall.h, the
        // subsystems of 3+ bodies at its end) and, with STALL_RESTART, keeps the restart file of the state before it
        // as <RESTART_DIR>/stall_<step>.h5 (scripts/cutout.py cuts the case out of it)
        std::vector<double> stall_hist, stall_de_hist;
        auto median16 = [](const std::vector<double>& v) {
            std::vector<double> h(v.end() - std::min<size_t>(v.size(), 16), v.end());
            std::nth_element(h.begin(), h.begin() + h.size() / 2, h.end());
            return h[h.size() / 2];
        };
        auto stall_check = [&](int step_now, double step_wall, double step_de) {
            char head[200];
            bool hit = false;
            if (stall_factor > 0.0 && stall_hist.size() >= 3) {
                const double med = median16(stall_hist);
                if (step_wall > stall_factor * med) {
                    std::snprintf(head, sizeof(head), "STALL step %d: %.3f s (median of the previous steps %.3f s)",
                                  step_now, step_wall, med);
                    if (my_rank == 0) g_stall.print(head);
                    hit = true;
                }
            }
            const double ade = std::fabs(step_de);
            if (stall_de_factor > 0.0 && std::isfinite(ade) && stall_de_hist.size() >= 3) {
                const double med = median16(stall_de_hist);
                if (ade > 1e-13 && ade > stall_de_factor * med) {
                    std::snprintf(head, sizeof(head),
                                  "STALL energy step %d: dE/E0 %.3e (median of the previous steps %.3e)",
                                  step_now, step_de, med);
                    if (my_rank == 0) g_stall.print(head);
                    hit = true;
                }
            }
#ifdef ENABLE_COLLISIONAL
            if (hit && my_rank == 0)
                for (const auto& sub : g_subsystem_mgr.active)
                    if (sub.n_bodies >= 3) {
                        std::printf("STALL group n %d pids", sub.n_bodies);
                        for (int pid : sub.particle_ids) std::printf(" %d", pid);
                        std::printf("\n");
                    }
#endif
#ifdef USE_HDF5
            if (hit && my_rank == 0) {
                const std::string roll = latest_restart(roll_opt.dir);
                if (stall_restart && !roll.empty()) {
                    const std::string keep = restart_opt.dir + "/stall_" + std::to_string(step_now) + ".h5";
                    std::error_code ec;
                    std::filesystem::rename(roll, keep, ec);
                    std::printf("STALL restart %s%s\n", keep.c_str(), ec ? " (rename failed)" : "");
                }
            }
#endif
            if (hit && my_rank == 0) std::fflush(stdout);
            stall_hist.push_back(step_wall);
            if (std::isfinite(ade)) stall_de_hist.push_back(ade);
        };

        // Diagnostics are read-only on the integrator state (docs/CASES.md C15). The time-bin table needs the
        // levels of the current state, so the print recomputes accelerations and time steps; it used to leave them
        // in the particles and re-sort the particles by level (partition_by_level), so the next step started from
        // another slot order (other summation orders) and other ax / dt_adapt / level: the trajectory depended on
        // PRINT_INTERVAL. Now the overwritten fields are saved before and restored after the print, and the
        // particles keep their slots (the table counts levels, it needs no partition).
        struct DiagSave {
            Kokkos::View<double*> ax, ay, az, dt;
            Kokkos::View<int*> level;
            int n = -1;
        } diag_save;
        auto diag_levels_begin = [&]() {
            const int n = work_p.N;
            auto keep = [n](auto& dst, const auto& src, const char* name) {
                using V = std::decay_t<decltype(dst)>;
                if ((int)dst.extent(0) < n) dst = V(name, n);
                Kokkos::deep_copy(Kokkos::subview(dst, Kokkos::make_pair(0, n)),
                                  Kokkos::subview(src, Kokkos::make_pair(0, n)));
            };
            keep(diag_save.ax, work_p.ax, "diag_ax");
            keep(diag_save.ay, work_p.ay, "diag_ay");
            keep(diag_save.az, work_p.az, "diag_az");
            keep(diag_save.dt, work_p.dt_adapt, "diag_dt");
            keep(diag_save.level, work_p.level, "diag_level");
            diag_save.n = n;
            if (use_distributed) {
                compute_acceleration_and_timestep_distributed(dp, G, soft2, eta);
            } else {
                compute_global_acceleration_and_timestep(work_p, G, soft2, eta);
            }
            assign_levels(work_p, levels);
        };
        auto diag_levels_end = [&]() {
            const int n = diag_save.n;
            if (n != work_p.N) { std::fprintf(stderr, "diag_levels_end: N changed during the print\n"); std::abort(); }
            auto back = [n](const auto& dst, const auto& src) {
                Kokkos::deep_copy(Kokkos::subview(dst, Kokkos::make_pair(0, n)),
                                  Kokkos::subview(src, Kokkos::make_pair(0, n)));
            };
            back(work_p.ax, diag_save.ax);
            back(work_p.ay, diag_save.ay);
            back(work_p.az, diag_save.az);
            back(work_p.dt_adapt, diag_save.dt);
            back(work_p.level, diag_save.level);
            diag_save.n = -1;
        };

        DiagnosticState last_print_diag{};
        auto print_progress = [&](double t_now, int step_now, const double* pe_known = nullptr) {
            auto diag = compute_diagnostics(work_p, G, soft2, pe_known);
            last_print_diag = diag;
            double dE, dP, dL;
            compute_errors(diag, diag0, work_p, is_cluster, dE, dP, dL);
            if (my_rank == 0) {
                print_timebin_table(work_p, levels, dE, dP, dL, t_now * g_units.time_unit_myr, step_now, is_cluster);
                dump_particles(work_p, step_now);
#ifdef ENABLE_COLLISIONAL
                // SDAR: |dE/E| above includes the booked slow-down energy E_sd; the physical energy alone is off
                // by E_sd (bounded oscillation of the slowed binaries' two-body energies, Wang+2020 Eq. 29)
                if (g_collisional.enabled && g_collisional.sdar)
                    std::printf("SDAR step %d E_sd/E0 %.6e unbooked_dE/E0 %.6e\n", step_now,
                                g_energy_books.E_sd / std::fabs(diag0.E_total),
                                (diag.E_total + g_energy_books.total_sink() - g_energy_books.E_sd - diag0.E_total) /
                                    std::fabs(diag0.E_total));
                if (g_eattr.on) {
                    const double E0 = std::fabs(diag0.E_total);
                    std::printf("EATTR step %d signed_dE %.6e logh %.6e logh_abs %.6e n_logh %d books: gw %.6e pn %.6e "
                                "merge %.6e esc %.6e | worst %.6e n=%d type=%d pids %d %d a=%.4e e=%.4f dt=%.3e m=%.3f %.3f %.3f %.3f\n",
                                step_now, (diag.E_total + g_energy_books.total_sink() - diag0.E_total) / E0,
                                g_eattr.logh / E0, g_eattr.logh_abs / E0, g_eattr.n_logh, g_energy_books.E_gw / E0,
                                g_energy_books.E_pn / E0, g_energy_books.E_merge / E0, g_energy_books.E_escape / E0,
                                g_eattr.worst / E0, g_eattr.worst_n, g_eattr.worst_type, g_eattr.worst_pid0,
                                g_eattr.worst_pid1, g_eattr.worst_a, g_eattr.worst_e, g_eattr.worst_dt * g_units.time_unit_myr,
                                g_eattr.worst_m[0], g_eattr.worst_m[1],
                                g_eattr.worst_m[2], g_eattr.worst_m[3]);
                    std::printf("EATTR_TID step %d max_est %.6e pids %d %d m %.3f %.3f a=%.4e e=%.4f gamma=%.3e P=%.3e dt=%.3e\n",
                                step_now, g_eattr.tid_max / E0, g_eattr.tid_pid0, g_eattr.tid_pid1, g_eattr.tid_m1,
                                g_eattr.tid_m2, g_eattr.tid_a, g_eattr.tid_e, g_eattr.tid_gamma,
                                g_eattr.tid_P * g_units.time_unit_myr, g_eattr.tid_dt * g_units.time_unit_myr);
                    { extern double g_sec_nonpn_gw;
                      std::printf("EATTR_SEC step %d nonpn_gw_booked %.6e\n", step_now, g_sec_nonpn_gw / E0); }
                    g_eattr.reset();
                }
#endif
#ifdef ENABLE_COLLISIONAL
                if (bin_tracker.initialized) {
                    bin_tracker.update(work_p, G, t_now);
                }
                if (spin_tracker.initialized) {
                    spin_tracker.update(work_p, G, t_now);
                }
                if (triple_tracker.initialized) {
                    triple_tracker.update(work_p, G, t_now);
                }
                if (g_collisional.enabled && !g_subsystem_mgr.active.empty()) {
                    print_subsystem_diagnostics(work_p, G);
                }
#endif
            }
        };

        if (integrator == "fsi") {
            // All particles at the fastest occupied level (FROST sec. 6.2), not the floor of the
            // level table (levels.back() is DT_MIN: ~1e11 steps for a 1000 yr run)
            double dt_min_particle = 1e300;
            {
                auto h_dt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), work_p.dt_adapt);
                for (int i = 0; i < work_p.N; i++) dt_min_particle = std::min(dt_min_particle, h_dt(i));
            }
            double dt_global = levels.back();
            for (double lv : levels) {
                if (lv <= dt_min_particle) { dt_global = lv; break; }
            }
#ifdef USE_HDF5
            if (resuming) dt_global = rs.dt_global;   // fixed at the start of the run
            rs.dt_global = dt_global;
#endif
            if (my_rank == 0) std::printf("FSI global step: %.4e Myr\n", dt_global * g_units.time_unit_myr);
            g_step_in_progress = step + 1;
            bool fsi_forces_valid = false;
            while (t < t_final) {
                auto step_t0 = std::chrono::high_resolution_clock::now();
                g_profiler.start();   // STEP
                { StepProfiler::Region r_(g_profiler, StepProfiler::TIDAL); tidal_kick(work_p, 0.5 * dt_global, G, g_energy_books); }
                // In replicated mode, work_p contains all particles on all ranks; FSAL-chain closing self-accelerations
                { StepProfiler::Region r_(g_profiler, StepProfiler::HHS); fsi_step(work_p, 0, work_p.N, G, soft2, dt_global, fsi_forces_valid); }
                fsi_forces_valid = can_reuse_slow_forces(work_p);
                tidal_drift_reference(dt_global);
                { StepProfiler::Region r_(g_profiler, StepProfiler::TIDAL); tidal_kick(work_p, 0.5 * dt_global, G, g_energy_books); }
#ifdef ENABLE_COLLISIONAL
                // Placeholders of bodies merged inside subsystem integrations
                if (work_p.collisional && !g_subsystem_mgr.ghost_pids.empty() &&
                    compact_zero_mass_range(work_p, 0, work_p.N) > 0) {
                    if (use_distributed) dp.sync_count();
                    g_subsystem_mgr.rebuild_pid_to_idx(work_p);
                    g_subsystem_mgr.update_particle_flags(work_p);
                    fsi_forces_valid = false;
                }
#endif
                t += dt_global;
                step++;
                g_step_in_progress = step + 1;
                tidal_print(step);
                g_profiler.stop(StepProfiler::STEP);
                auto step_t1 = std::chrono::high_resolution_clock::now();
                double step_wall = std::chrono::duration<double>(step_t1 - step_t0).count();
                g_profiler.step_wall_total += step_wall;
                g_profiler.step_count++;
                g_profiler.count(StepProfiler::C_STEPS, 1);
                if (step % print_interval == 0) {
                    {
                        StepProfiler::Region r_diag_(g_profiler, StepProfiler::DIAG);
                        {
                            StepProfiler::Region r_(g_profiler, StepProfiler::DIAG_FORCES);
                            diag_levels_begin();
                        }
                        StepProfiler::Region r_(g_profiler, StepProfiler::DIAG_PRINT);
                        print_progress(t, step);
                        diag_levels_end();
                    }
                    g_profiler.report_step = step; g_profiler.report_t_myr = t * g_units.time_unit_myr;
                    if (profiling_enabled) g_profiler.print_report(N_display, n_ranks);   // collective
                    g_profiler.reset();
                    g_subset_hist.reset();
                }
                cluster_diag_now(t, step);
#ifdef USE_HDF5
                after_step_io(t, step, step_wall);
                if (stop_run) break;
#endif
            }
        } else {
            // HHS-FSI (FROST Algorithm 3)
            // Note: the post-step force+timestep recomputation is only needed for
            // diagnostics. HHS recomputes adaptive timesteps at the start of each step from
            // the same state, so skipping it for non-diagnostic steps saves a
            // full O(N^2) pass per step.
#ifdef ENABLE_COLLISIONAL
            Checkpoint checkpoint;
            // KE + PE of the state accepted at the end of the last step: the next step's E_step_start (AUDIT G row 3).
            // Recomputed when the particles changed in between (SSE here; escaper removal changes N)
            double E_carry = 0;
            int E_carry_N = -1;
            // PE of the accepted state from the energy check: the print diagnostics reuse it while the particles
            // keep their slots (same order, same summation, same bits); any reordering in between (a level partition
            // that moves a particle, a compaction, a restore: Particles::layout_version) makes them recompute it
            double pe_chk = 0.0;
            bool pe_chk_valid = false;
            unsigned long long pe_chk_layout = 0;   // work_p.layout_version at the check
#endif
            g_step_in_progress = step + 1;
            while (t < t_final) {
                NBODY_NVTX_PUSH("STEP");
                fence_stats::report(step, false);   // reset: count only this step
                auto step_t0 = std::chrono::high_resolution_clock::now();
                g_profiler.start();   // STEP
                g_stall.reset();
#ifdef ENABLE_COLLISIONAL
                pe_chk_valid = false;
#endif
                double step_de = std::nan("");
#ifdef ENABLE_COLLISIONAL
                g_sim_time = t;
#endif
                { StepProfiler::Region r_(g_profiler, StepProfiler::TIDAL); tidal_kick(work_p, 0.5 * dt_max, G, g_energy_books); }

#ifdef ENABLE_COLLISIONAL
                // Runtime stellar evolution before each step
                if (g_collisional.enabled && g_collisional.sse_enabled && g_sse_ctx) {
                    StepProfiler::Region r_(g_profiler, StepProfiler::STELLAR_EVOLUTION);
                    E_carry_N = -1;
                    double dt_sse_myr = dt_max * g_units.time_unit_myr;
                    g_profiler.count(StepProfiler::C_SSE_STARS, work_p.N);
                    advance_stellar_evolution(work_p, *g_sse_ctx, dt_sse_myr,
                                              g_energy_books, G);
                    // Massless remnants (kw = 15) leave now: inside the step, compaction must only ever
                    // remove particles from the current HHS range
                    if (work_p.compact_remove_zero_mass() > 0) {
                        if (use_distributed) dp.sync_count();
                        for (int pid : work_p.removed_pid_log) { g_subsystem_mgr.removed_pids.insert(pid); g_subsystem_mgr.ghost_pids.erase(pid); }
                        g_subsystem_mgr.rebuild_pid_to_idx(work_p);
                    }
                }

                // ============================================================
                // Adaptive restart loop (Rantala et al. 2023, §3.19)
                // If energy error is too large, restore checkpoint, reduce all
                // eta parameters by 50%, increase r_ngb by 15%, and retry.
                // Escape valves: max retries exhausted, or error not decreasing.
                // ============================================================
                if (g_collisional.enabled && g_collisional.eta_restart > 0.0) {
                    // Per-step reference energy (Rantala et al. 2023, §3.19: "beginning of the interval")
                    // Rantala et al. 2023: |ΔE_s/E| = |E(t) - E(t-τ)| / |E(t₀)|
                    //   numerator: per-step change (E_after - E_step_start)
                    //   denominator: initial energy E(t₀) = diag0.E_total
                    g_profiler.start();
                    double E_step_start = E_carry_N == work_p.N ? E_carry + g_energy_books.total_sink()
                                                                : compute_total_energy(work_p, g_energy_books, G, soft2);
                    g_profiler.stop(StepProfiler::ENERGY_CHECK);

                    // Save originals ONCE before the loop
                    double eta_ff_orig   = g_collisional.eta_ff;
                    double eta_fb_orig   = g_collisional.eta_fb;
                    double eta_gbs_orig  = g_collisional.eta_gbs;
                    double eta_grad_orig = g_collisional.eta_grad;
                    double eta_jerk_orig = g_collisional.eta_jerk;
                    double eta_va_orig   = g_collisional.eta_va;
                    double eta_pert_orig = g_collisional.eta_pert;
                    double r_ngb_orig    = g_collisional.r_ngb;

                    constexpr int max_restarts = 10;
                    double prev_dE = 1e30;
                    Checkpoint best;  // post-step state of the attempt with the smallest error
                    double best_dE = 1e30;
                    double best_Epart = 0;

                    for (int restart = 0; restart <= max_restarts; restart++) {
                        // Save checkpoint
                        { NvtxScope nv_("CKPT"); StepProfiler::Region r_(g_profiler, StepProfiler::CHECKPOINT);
                          checkpoint.save(work_p, g_subsystem_mgr, g_energy_books); }

                        // Run HHS step
                        { NvtxScope nv_("HHS"); StepProfiler::Region r_(g_profiler, StepProfiler::HHS);
                        if (use_distributed) {
                            hhs_fsi_step_distributed(dp, dt_max, G, soft2, dt_min, eta, 2);
                        } else {
                            hhs_fsi_step_dynamic(p, 0, p.N, dt_max, G, soft2, dt_min, eta);
                        }
                        }

                        // Per-step error: |E(t) - E(t-τ)| / |E(t₀)|  (Rantala et al. 2023, §3.19)
                        g_profiler.start();
                        double PE_part = 0.0;
                        double E_part = compute_particle_energy(work_p, G, soft2, &PE_part);
                        double E_after = E_part + g_energy_books.total_sink();
                        g_profiler.stop(StepProfiler::ENERGY_CHECK);
                        double dE = std::fabs((E_after - E_step_start) / (std::fabs(diag0.E_total) + 1e-30));

                        if (dE < g_collisional.eta_restart) {
                            // Accepted
                            E_carry = E_part;
                            E_carry_N = work_p.N;
                            pe_chk = PE_part;
                            pe_chk_layout = work_p.layout_version;
                            pe_chk_valid = true;
                            break;
                        }

                        bool give_up = restart == max_restarts || (restart > 0 && dE >= prev_dE);
                        if (give_up) {
                            // Max retries exhausted, or the error grew again (Rantala et al. 2023: accept the
                            // attempt with the smallest error rather than the last one)
                            if (dE > best_dE) {
                                StepProfiler::Region r_(g_profiler, StepProfiler::CHECKPOINT);
                                best.restore(work_p, g_subsystem_mgr, g_energy_books);
                                if (use_distributed) dp.sync_count();
                            }
                            std::printf("RESTART: %s, accepting |dE/E|=%.2e\n",
                                        restart == max_restarts ? "max retries reached" : "dE not decreasing",
                                        std::min(dE, best_dE));
                            E_carry = dE > best_dE ? best_Epart : E_part;
                            pe_chk = PE_part;
                            pe_chk_layout = work_p.layout_version;
                            pe_chk_valid = !(dE > best_dE);   // a restored best state: recompute
                            E_carry_N = work_p.N;
                            break;
                        }

                        prev_dE = dE;
                        if (dE < best_dE) {
                            best_dE = dE;
                            best_Epart = E_part;
                            StepProfiler::Region r_(g_profiler, StepProfiler::CHECKPOINT);
                            best.save(work_p, g_subsystem_mgr, g_energy_books);
                        }

                        // Restore checkpoint
                        {
                            StepProfiler::Region r_(g_profiler, StepProfiler::CHECKPOINT);
                            checkpoint.restore(work_p, g_subsystem_mgr, g_energy_books);
                            if (use_distributed) dp.sync_count();
                        }

                        // Reduce ALL eta parameters by 50% (Rantala et al. 2023, §3.19)
                        g_collisional.eta_ff   *= 0.5;
                        g_collisional.eta_fb   *= 0.5;
                        g_collisional.eta_gbs  *= 0.5;
                        g_collisional.eta_grad *= 0.5;
                        g_collisional.eta_jerk *= 0.5;
                        g_collisional.eta_va   *= 0.5;
                        g_collisional.eta_pert *= 0.5;

                        g_profiler.count(StepProfiler::C_RESTART_RETRIES, 1);
                        // Increase r_ngb by 15%
                        g_collisional.r_ngb *= 1.15;
                        g_collisional.r_ngb_sq = g_collisional.r_ngb * g_collisional.r_ngb;

                        std::printf("RESTART[%d]: |dE/E|=%.2e, reducing etas by 50%%, r_ngb=%.4e\n",
                                    restart + 1, dE, g_collisional.r_ngb);
                    }

                    // the accepted step's energy change (STALL_DE_FACTOR)
                    step_de = (E_carry + g_energy_books.total_sink() - E_step_start) / (std::fabs(diag0.E_total) + 1e-30);
                    note_dE_rel(std::fabs((E_carry + g_energy_books.total_sink() - diag0.E_total) /
                                          (std::fabs(diag0.E_total) + 1e-30)));
                    // Restore original parameters after step (Rantala et al. 2023: "original parameters are restored")
                    g_collisional.eta_ff   = eta_ff_orig;
                    g_collisional.eta_fb   = eta_fb_orig;
                    g_collisional.eta_gbs  = eta_gbs_orig;
                    g_collisional.eta_grad = eta_grad_orig;
                    g_collisional.eta_jerk = eta_jerk_orig;
                    g_collisional.eta_va   = eta_va_orig;
                    g_collisional.eta_pert = eta_pert_orig;
                    g_collisional.r_ngb    = r_ngb_orig;
                    g_collisional.r_ngb_sq = r_ngb_orig * r_ngb_orig;
                } else {
#endif
                    // Non-collisional or eta_restart disabled: single step, no restart
                    {
                        StepProfiler::Region r_(g_profiler, StepProfiler::HHS);
                        if (use_distributed) {
                            hhs_fsi_step_distributed(dp, dt_max, G, soft2, dt_min, eta, 2);
                        } else {
                            hhs_fsi_step_dynamic(p, 0, p.N, dt_max, G, soft2, dt_min, eta);
                        }
                    }
#ifdef ENABLE_COLLISIONAL
                }
#endif
                tidal_drift_reference(dt_max);
                { StepProfiler::Region r_(g_profiler, StepProfiler::TIDAL); tidal_kick(work_p, 0.5 * dt_max, G, g_energy_books); }

                t += dt_max;
                step++;
                g_step_in_progress = step + 1;
                tidal_print(step);

                // Replicated MPI state must stay bitwise identical; stop instead of diverging silently
                if (use_distributed && replica_check_interval > 0 && step % replica_check_interval == 0) {
                    g_profiler.start();
                    const bool agree = dp.replicas_agree(step);
                    g_profiler.stop(StepProfiler::REPLICA_CHECK);
                    if (!agree) {
                        exit_code = 3;
                        g_profiler.stop(StepProfiler::STEP);
                        break;
                    }
                }

                g_profiler.stop(StepProfiler::STEP);
                auto step_t1 = std::chrono::high_resolution_clock::now();
                double step_wall = std::chrono::duration<double>(step_t1 - step_t0).count();
                g_profiler.step_wall_total += step_wall;
                g_profiler.step_count++;
                g_profiler.count(StepProfiler::C_STEPS, 1);

                {
                    StepProfiler::Region r_(g_profiler, StepProfiler::STEP_PRINT);
                    stall_check(step, step_wall, step_de);
                    fence_stats::report(step, my_rank == 0);
                    if (my_rank == 0 && step <= 5) {
                        std::printf("Step %d: %.3fs, dt=%.2e Myr\n",
                            step, step_wall, dt_max * g_units.time_unit_myr);
                        std::fflush(stdout);
                    }
                }

                NBODY_NVTX_PUSH("DIAG");
                if (step % print_interval == 0) {
                    g_profiler.start();   // DIAG
                    // Recompute forces + timestep only for diagnostics
                    g_profiler.start();
                    diag_levels_begin();
                    g_profiler.stop(StepProfiler::DIAG_FORCES);
                    g_profiler.start();
#ifdef ENABLE_COLLISIONAL
                    {
                        // NBODY_PE_REUSE=0: always recompute; =check: recompute and compare the bits (debug)
                        static const char* reuse_env = std::getenv("NBODY_PE_REUSE");
                        static const bool reuse = !(reuse_env && reuse_env[0] == '0');
                        static const bool reuse_check = reuse_env && std::string(reuse_env) == "check";
                        const bool use_chk = reuse && pe_chk_valid && work_p.layout_version == pe_chk_layout;
                        if (use_chk && reuse_check) {
                            const double pe_new = compute_potential_energy_split(work_p, G, soft2);
                            if (my_rank == 0)
                                std::printf("PE_REUSE step %d reused %.17g recomputed %.17g %s\n", step, pe_chk, pe_new,
                                            pe_new == pe_chk ? "same" : "DIFFERENT");
                        } else if (reuse_check && my_rank == 0) {
                            std::printf("PE_REUSE step %d recompute (valid %d same layout %d)\n", step, (int)pe_chk_valid,
                                        (int)(work_p.layout_version == pe_chk_layout));
                        }
                        print_progress(t, step, use_chk ? &pe_chk : nullptr);
                    }
#else
                    print_progress(t, step);
#endif
                    diag_levels_end();
                    g_profiler.stop(StepProfiler::DIAG_PRINT);
#ifdef ENABLE_COLLISIONAL
                    // Write event logs at snapshot intervals
                    if (my_rank == 0) {
                        StepProfiler::Region r_(g_profiler, StepProfiler::EVENT_LOGS);
                        g_merger_tree.write_ascii("merger_tree.dat");
                        g_escaper_log.write_ascii("escaper_log.dat");
                    }
                    g_gw_log.flush();
#endif
                    g_profiler.stop(StepProfiler::DIAG);
                    g_profiler.report_step = step; g_profiler.report_t_myr = t * g_units.time_unit_myr;
                    if (profiling_enabled) g_profiler.print_report(N_display, n_ranks);   // collective
                    g_profiler.reset();
                    g_subset_hist.reset();
                }
                NBODY_NVTX_POP();  // DIAG
#ifdef ENABLE_COLLISIONAL
                // Escaper removal after every step: it changes the dynamics, so it must not follow the print cadence
                // (it ran at PRINT_INTERVAL before, docs/CASES.md C15). Production runs printed every step anyway.
                if (g_collisional.enabled && is_cluster && g_collisional.r_escape_rh > 0) {
                    StepProfiler::Region r_(g_profiler, StepProfiler::ESCAPERS);
                    int n_esc = remove_escapers(work_p, G, g_collisional.r_escape_rh,
                                                 g_subsystem_mgr, g_energy_books);
                    if (n_esc > 0) {
                        g_subsystem_mgr.step_escapers += n_esc;
                        g_profiler.count(StepProfiler::C_ESCAPERS, n_esc);
                        work_p.compact_remove_zero_mass();
                        if (use_distributed) dp.sync_count();
                        for (int pid : work_p.removed_pid_log) { g_subsystem_mgr.removed_pids.insert(pid); g_subsystem_mgr.ghost_pids.erase(pid); }
                    }
                }
#endif
                NBODY_NVTX_POP();  // STEP
                cluster_diag_now(t, step);
#ifdef USE_HDF5
                after_step_io(t, step, step_wall);
                if (stop_run) break;
                write_roll(t, step);   // the state the next step starts from (as the restart files)
#endif
            }
        }
#ifdef USE_HDF5
        // End of the run: a restart file (continue with a larger TOTAL_TIME_MYR) and the last snapshot, of the
        // state the loop ended with (before the final diagnostics re-sort the particles)
        // (no extra snapshot after a wall-clock stop: a chain of jobs writes the snapshots of one long run)
        if (exit_code == 0) {
            if (snapshot_interval > 0 && !stop_run) write_snapshot_now(t, step);
            if (restart_output) write_restart_now(t, step);
        }
#endif

        auto wall_end = std::chrono::high_resolution_clock::now();
        double wall_sec = std::chrono::duration<double>(wall_end - wall_start).count();

        // Final diagnostics: recompute forces + timestep if not already done
        if (step % print_interval != 0) {
            if (use_distributed) {
                compute_acceleration_and_timestep_distributed(dp, G, soft2, eta);
            } else {
                compute_global_acceleration_and_timestep(work_p, G, soft2, eta);
            }
            assign_levels(work_p, levels);
            work_p.partition_by_level();
        }
        print_progress(t, step);
        g_profiler.report_step = step; g_profiler.report_t_myr = t * g_units.time_unit_myr;
        if (profiling_enabled && g_profiler.step_count > 0) g_profiler.print_report(N_display, n_ranks);   // collective
        g_profiler.reset();
        g_subset_hist.reset();

        auto diag_final = last_print_diag;
#ifdef ENABLE_COLLISIONAL
        g_gw_log.flush();
#endif
        if (my_rank == 0) {
            print_final(diag_final, diag0, work_p, levels, is_cluster, wall_sec, step, names);
#ifdef ENABLE_COLLISIONAL
            g_merger_tree.write_ascii("merger_tree.dat");
            g_merger_tree.print_summary();
            g_escaper_log.write_ascii("escaper_log.dat");
#endif
        }

        if (use_distributed) {
            dp.local.deallocate();
        } else {
            p.deallocate();
        }
#ifdef ENABLE_COLLISIONAL
        delete g_sse_ctx;
        // Global Views must be released before Kokkos::finalize
        g_logh_batch = SubsystemBatch();
        g_subsystem_mgr = SubsystemManager();
#endif
    }
    release_integrator_globals();
    Kokkos::finalize();
    MPIComm::finalize();
    return exit_code;
}
