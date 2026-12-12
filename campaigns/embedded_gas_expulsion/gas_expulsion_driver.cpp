// =============================================================================
// RUMI++ Application 3 (Sec. 5.3, Figs. 9-10):
// Embedded Star-Forming Cluster Assembly, Gas Expulsion & Runaway OB/BH Stars
// Coupled Directly via `librumi.a` (RUMI_LIB_API_VERSION == 3)
//
// Physical Model:
//   - Molecular cloud clump M_cloud,0 = 6e4 Msun, star-formation efficiency
//     eps_star = 0.30 => M_star,0 ~= 1.8e4 Msun, N = 32,768 stars in 100%
//     primordial binaries (16,384 Kroupa binaries, 0.08-120 Msun, flat-q
//     above 5 Msun, log-uniform a in [0.05, 200] AU, thermal eccentricity),
//     live Plummer gas potential Phi_gas(r,t) = -G M_gas(t)/sqrt(r^2 + a_gas^2)
//     with compact clump scale a_gas = 0.20 pc.
//   - Phase 1 (0 <= t <= 0.5 Myr): Sequential star-formation assembly in 10
//     virial (Q_vir = 0.50, 2T / |W_star + W_gas| ~= 1.0) primordial-binary batches via
//     `rumi_lib::set_particles` (booking exact `Ledger::E_set`), converting
//     gas into stars at fixed total clump mass M_gas(t) + M_spawned(t) = 6e4 Msun.
//   - Phase 2 (0.5 < t <= 1.0 Myr): Embedded dense phase inside the live gas
//     potential well; symmetric Strang half-step kicks via `rumi_lib::kick`
//     (booking exact `Ledger::W_kick`) and massive-star wind/SN mass loss via
//     `rumi_lib::set_mass` (booking exact `E_sse`) every dt_host.
//   - Phase 3 (1.0 < t <= 5.0 Myr): Exponential feedback gas expulsion on
//     tau_exp = 0.10 Myr: M_gas(t) = M_gas(1.0) * exp(-(t - 1.0)/0.10).
// =============================================================================

#include "rumi_lib.h"
#ifdef USE_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static_assert(RUMI_LIB_API_VERSION == 3, "Requires RUMI_LIB_API_VERSION == 3");

namespace fs = std::filesystem;

namespace {

// RUMI++ astro code units: pc, Msun, km/s, TU = 1 pc / (1 km/s) = 0.977792 Myr
constexpr double G_ASTRO       = 4.300917270036279e-3;
constexpr double TU_MYR        = 0.977792;
constexpr double AU_IN_PC      = 4.84813681109536e-6;
constexpr double RSUN_IN_PC    = 2.2546101518e-8;
constexpr double C_KMS         = 299792.458;

struct StarBirth {
    long long id = 0;
    int batch = 0;
    int partner_idx = -1;
    double m_zams = 0.0;
    double a_birth_au = 0.0;
    double e_birth = 0.0;
    double x0[3] = {0, 0, 0};
    double v0[3] = {0, 0, 0};
    int kw = 1;
    double rad_rsun = 0.0;
};

double zams_radius_rsun(double m) {
    return (m <= 1.0) ? std::pow(m, 0.80) : std::pow(m, 0.57);
}

// Smooth analytic low-Z (Z ~ 0.1 Z_sun) massive-star wind + core-collapse remnant curve
// (monotone, C^1 across wind loss, transitioning massive stars > 35 Msun to compact
// remnants at t_life(m) in [3.2, 5.0] Myr so `rumi_lib::set_mass` exercises both smooth
// OB/WR winds in Phase 2-3 and core-collapse mass loss in Phase 3!).
void stellar_mass_radius_at_age(double m_zams, double age_myr, double& m_out, double& r_rsun_out, int& kw_out) {
    if (m_zams < 8.0 || age_myr <= 0.0) {
        m_out = m_zams;
        r_rsun_out = zams_radius_rsun(m_zams);
        kw_out = 1;
        return;
    }
    // Massive-star main-sequence + post-MS lifetime fit (Myr): ~3.3 Myr at 120 Msun, ~4.0 Myr at 60 Msun, ~5.2 Myr at 35 Msun
    const double t_life = 2.85 + 95.0 / std::pow(m_zams, 1.05);
    // Cumulative wind fraction lost over t_life (Vink-like Z = 0.1 Z_sun: ~4% at 15 Msun up to ~38% at 120 Msun)
    const double f_wind_tot = std::clamp(0.42 * std::pow((m_zams - 8.0) / 112.0, 1.15), 0.0, 0.42);
    if (age_myr < t_life) {
        const double tau = age_myr / t_life;
        // Accelerating WR/LBV late-MS wind profile
        const double frac_lost = f_wind_tot * (0.35 * tau + 0.65 * tau * tau);
        m_out = m_zams * (1.0 - frac_lost);
        r_rsun_out = zams_radius_rsun(m_zams) * (1.0 + 0.6 * tau);
        kw_out = 1;
    } else {
        // Direct-collapse / fallback BH remnant (Fryer-delayed + PPISN cap at 45 Msun)
        const double m_pre_sn = m_zams * (1.0 - f_wind_tot);
        double m_bh = 0.55 * m_pre_sn;
        if (m_bh > 45.0) m_bh = 45.0;
        if (m_bh < 5.0) m_bh = 5.0;
        m_out = m_bh;
        r_rsun_out = 0.0;
        kw_out = 14;
    }
}

std::vector<double> sample_kroupa(int N, double m_target_tot, std::mt19937_64& rng) {
    const double m_min = 0.08, m_brk = 0.50, m_max = 120.0;
    const double a1 = 1.3, a2 = 2.3;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double I1 = (std::pow(m_brk, 1.0 - a1) - std::pow(m_min, 1.0 - a1)) / (1.0 - a1);
    const double C  = std::pow(m_brk, a2 - a1);
    const double I2 = C * (std::pow(m_max, 1.0 - a2) - std::pow(m_brk, 1.0 - a2)) / (1.0 - a2);
    const double p1 = I1 / (I1 + I2);

    std::vector<double> m(N);
    double sum = 0.0;
    for (int i = 0; i < N; i++) {
        if (uni(rng) < p1) {
            const double u = uni(rng);
            m[i] = std::pow(std::pow(m_min, 1.0 - a1) + u * (std::pow(m_brk, 1.0 - a1) - std::pow(m_min, 1.0 - a1)),
                            1.0 / (1.0 - a1));
        } else {
            const double u = uni(rng);
            m[i] = std::pow(std::pow(m_brk, 1.0 - a2) + u * (std::pow(m_max, 1.0 - a2) - std::pow(m_brk, 1.0 - a2)),
                            1.0 / (1.0 - a2));
        }
        sum += m[i];
    }
    const double scale = m_target_tot / sum;
    for (int i = 0; i < N; i++) m[i] = std::clamp(m[i] * scale, 0.08, 120.0);
    return m;
}

// Generate all N = 32,768 stars (16,384 primordial binaries) partitioned into 10 star-forming batches
std::vector<StarBirth> generate_star_forming_catalog(int N_tot, int n_batches, double M_cloud0, double eps_star,
                                                     double a_gas_pc, double Q_subvirial, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    const double M_star_target = eps_star * M_cloud0;
    auto masses = sample_kroupa(N_tot, M_star_target, rng);

    // Pair into 100% primordial binaries: flat-q in [0.1, 1.0] for primaries > 5 Msun, random pairing below
    const int N_bin = N_tot / 2;
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(N_bin);
    std::vector<int> order(N_tot);
    for (int i = 0; i < N_tot; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return masses[a] > masses[b]; });
    std::vector<char> used(N_tot, 0);

    for (int idx : order) {
        if (used[idx]) continue;
        if (masses[idx] <= 5.0 || (int)pairs.size() >= N_bin) break;
        used[idx] = 1;
        const double q_targ = 0.10 + 0.90 * uni(rng);
        const double m2_targ = q_targ * masses[idx];
        int best_j = -1;
        double best_dm = 1e30;
        for (int j = 0; j < N_tot; j++) {
            if (!used[j]) {
                const double dm = std::fabs(masses[j] - m2_targ);
                if (dm < best_dm) { best_dm = dm; best_j = j; }
            }
        }
        if (best_j >= 0) {
            used[best_j] = 1;
            pairs.emplace_back(idx, best_j);
        }
    }
    std::vector<int> rest;
    for (int i = 0; i < N_tot; i++) if (!used[i]) rest.push_back(i);
    std::shuffle(rest.begin(), rest.end(), rng);
    for (size_t k = 0; k + 1 < rest.size() && (int)pairs.size() < N_bin; k += 2) {
        int i1 = rest[k], i2 = rest[k + 1];
        if (masses[i2] > masses[i1]) std::swap(i1, i2);
        pairs.emplace_back(i1, i2);
    }

    // Shuffle binary pairs uniformly across the 10 spawning batches so every batch samples the full IMF!
    std::shuffle(pairs.begin(), pairs.end(), rng);

    const double log_a_min = std::log(0.15 * AU_IN_PC);
    const double log_a_max = std::log(200.0 * AU_IN_PC);
    // Star-forming dense core Plummer scale inside the gas clump (stars form centrally concentrated, a_star = 0.75 a_gas)
    const double a_star = 0.75 * a_gas_pc;

    auto iso_dir = [&](double mag, double out[3]) {
        const double ct = 2.0 * uni(rng) - 1.0;
        const double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
        const double ph = 2.0 * M_PI * uni(rng);
        out[0] = mag * st * std::cos(ph);
        out[1] = mag * st * std::sin(ph);
        out[2] = mag * ct;
    };

    // Sample CoM positions & virial velocities in the combined gas + stellar clump potential.
    // Exact virial normalization: after sampling local isotropic Plummer velocities, compute
    // total CoM gravitational potential energy W_com = W_star_com + W_gas_com and rescale
    // CoM velocities so T_com / |W_com| = Q_vir (= 0.50 => 2 T_com / |W_com| = 1.00).
    struct BinCoM { double x[3], v[3], m_bin; };
    std::vector<BinCoM> coms(N_bin);
    double M_tot_actual = 0.0;
    double px_tot = 0, py_tot = 0, pz_tot = 0, cx_tot = 0, cy_tot = 0, cz_tot = 0;
    for (int b = 0; b < N_bin; b++) {
        const double m1 = masses[pairs[b].first], m2 = masses[pairs[b].second];
        const double mb = m1 + m2;
        coms[b].m_bin = mb;
        M_tot_actual += mb;

        const double U = std::clamp(uni(rng), 1e-9, 1.0 - 1e-9);
        const double r = a_star / std::sqrt(std::pow(U, -2.0 / 3.0) - 1.0);
        iso_dir(r, coms[b].x);

        // Local 1D Plummer Jeans dispersion sigma^2(r) = G M_cloud0 / (6 sqrt(r^2 + a_gas^2))
        const double sig_1d = std::sqrt(G_ASTRO * M_cloud0 / (6.0 * std::sqrt(r * r + a_gas_pc * a_gas_pc)));
        std::normal_distribution<double> gauss(0.0, sig_1d);
        coms[b].v[0] = gauss(rng);
        coms[b].v[1] = gauss(rng);
        coms[b].v[2] = gauss(rng);

        cx_tot += mb * coms[b].x[0]; cy_tot += mb * coms[b].x[1]; cz_tot += mb * coms[b].x[2];
        px_tot += mb * coms[b].v[0]; py_tot += mb * coms[b].v[1]; pz_tot += mb * coms[b].v[2];
    }
    for (int b = 0; b < N_bin; b++) {
        coms[b].x[0] -= cx_tot / M_tot_actual;
        coms[b].x[1] -= cy_tot / M_tot_actual;
        coms[b].x[2] -= cz_tot / M_tot_actual;
        coms[b].v[0] -= px_tot / M_tot_actual;
        coms[b].v[1] -= py_tot / M_tot_actual;
        coms[b].v[2] -= pz_tot / M_tot_actual;
    }

    // Exact global virial calibration T_com = Q_subvirial * |W_star_com + W_gas_com|
    // where M_gas_rem = M_cloud0 - M_tot_actual is the remaining embedded gas potential well
    // and W_gas_com = -sum_b G M_gas_rem m_b / sqrt(r_b^2 + a_gas^2) (virial work sum -sum m_b r_b . grad Phi_gas):
    {
        const double M_gas_rem = std::max(0.0, M_cloud0 - M_tot_actual);
        double T_com = 0.0;
        double vir_tot = 0.0;  // virial Clausius sum: sum_b m_b |r_b . (-grad Phi_tot)|
        // Radial shell approximation for stellar self-gravity + exact Plummer gas Clausius virial
        struct RBin { double r; int idx; };
        std::vector<RBin> rb(N_bin);
        for (int b = 0; b < N_bin; b++) {
            const double r2 = coms[b].x[0]*coms[b].x[0] + coms[b].x[1]*coms[b].x[1] + coms[b].x[2]*coms[b].x[2];
            rb[b] = {std::sqrt(r2), b};
            T_com += 0.5 * coms[b].m_bin * (coms[b].v[0]*coms[b].v[0] + coms[b].v[1]*coms[b].v[1] + coms[b].v[2]*coms[b].v[2]);
        }
        std::sort(rb.begin(), rb.end(), [](const RBin& a, const RBin& b) { return a.r < b.r; });
        double m_enc = 0.0;
        for (int k = 0; k < N_bin; k++) {
            const int b = rb[k].idx;
            const double r = std::max(rb[k].r, 1e-6);
            const double r2 = r * r;
            const double ag2 = a_gas_pc * a_gas_pc;
            // Clausius virial 2 T_vir = sum_b m_b r_b |a_rad(r_b)| = sum_b G m_b [ M_star(<r)/r + M_gas_rem r^2 / (r^2 + a_gas^2)^{3/2} ]
            const double vir_star = G_ASTRO * coms[b].m_bin * (m_enc + 0.5 * coms[b].m_bin) / r;
            const double vir_gas  = G_ASTRO * coms[b].m_bin * M_gas_rem * r2 / std::pow(r2 + ag2, 1.5);
            vir_tot += vir_star + vir_gas;
            m_enc += coms[b].m_bin;
        }
        // Q_subvirial = 0.50 corresponds to exact virial equilibrium 2 T_com = vir_tot => T_com = Q_subvirial * vir_tot
        const double T_target = Q_subvirial * vir_tot;
        const double v_scale = (T_com > 0.0) ? std::sqrt(T_target / T_com) : 1.0;
        for (int b = 0; b < N_bin; b++) {
            coms[b].v[0] *= v_scale;
            coms[b].v[1] *= v_scale;
            coms[b].v[2] *= v_scale;
        }
    }

    // Build ordered StarBirth array (2 * N_bin stars, grouped cleanly into `n_batches` batches)
    std::vector<StarBirth> stars(2 * N_bin);
    for (int b = 0; b < N_bin; b++) {
        const int batch = (b * n_batches) / N_bin;
        const double m1 = masses[pairs[b].first];
        const double m2 = masses[pairs[b].second];
        const double r1_rsun = zams_radius_rsun(m1);
        const double r2_rsun = zams_radius_rsun(m2);
        const double r_contact_pc = 2.5 * (r1_rsun + r2_rsun) * RSUN_IN_PC;

        double a_pc = std::exp(log_a_min + uni(rng) * (log_a_max - log_a_min));
        if (a_pc < 2.0 * r_contact_pc) a_pc = 2.0 * r_contact_pc;
        double ecc = std::sqrt(uni(rng));
        int tries = 0;
        while (a_pc * (1.0 - ecc) <= r_contact_pc && tries < 40) {
            ecc = std::sqrt(uni(rng));
            tries++;
        }
        if (a_pc * (1.0 - ecc) <= r_contact_pc) ecc = std::max(0.0, 1.0 - 1.2 * r_contact_pc / a_pc);

        // Random orbital orientation and random mean anomaly M in [0, 2 pi) via Newton-Raphson Kepler solve
        const double M_anom = 2.0 * M_PI * uni(rng);
        double E_anom = M_anom;
        for (int it = 0; it < 12; it++) {
            E_anom -= (E_anom - ecc * std::sin(E_anom) - M_anom) / (1.0 - ecc * std::cos(E_anom));
        }
        const double cosE = std::cos(E_anom), sinE = std::sin(E_anom);
        const double fac_e = std::sqrt(std::max(0.0, 1.0 - ecc * ecc));
        const double rx_orb = a_pc * (cosE - ecc);
        const double ry_orb = a_pc * fac_e * sinE;
        const double n_mean = std::sqrt(G_ASTRO * (m1 + m2) / (a_pc * a_pc * a_pc));
        const double denom = 1.0 - ecc * cosE;
        const double vx_orb = -a_pc * n_mean * sinE / denom;
        const double vy_orb =  a_pc * n_mean * fac_e * cosE / denom;

        // Isotropic 3D Euler rotation (Omega, inc, omega)
        const double Om = 2.0 * M_PI * uni(rng);
        const double om = 2.0 * M_PI * uni(rng);
        const double ci = 2.0 * uni(rng) - 1.0;
        const double si = std::sqrt(std::max(0.0, 1.0 - ci * ci));
        const double cO = std::cos(Om), sO = std::sin(Om);
        const double co = std::cos(om), so = std::sin(om);

        const double Px = cO * co - sO * so * ci;
        const double Py = sO * co + cO * so * ci;
        const double Pz = so * si;
        const double Qx = -cO * so - sO * co * ci;
        const double Qy = -sO * so + cO * co * ci;
        const double Qz = co * si;

        const double dr[3] = {Px * rx_orb + Qx * ry_orb, Py * rx_orb + Qy * ry_orb, Pz * rx_orb + Qz * ry_orb};
        const double dv[3] = {Px * vx_orb + Qx * vy_orb, Py * vx_orb + Qy * vy_orb, Pz * vx_orb + Qz * vy_orb};

        const double mb = m1 + m2;
        const double f1 = m2 / mb, f2 = m1 / mb;
        const int idx1 = 2 * b, idx2 = 2 * b + 1;

        StarBirth s1, s2;
        s1.id = idx1 + 1;
        s2.id = idx2 + 1;
        s1.batch = batch;
        s2.batch = batch;
        s1.partner_idx = idx2;
        s2.partner_idx = idx1;
        s1.m_zams = m1;
        s2.m_zams = m2;
        s1.a_birth_au = a_pc / AU_IN_PC;
        s2.a_birth_au = a_pc / AU_IN_PC;
        s1.e_birth = ecc;
        s2.e_birth = ecc;
        s1.kw = 1;
        s2.kw = 1;
        s1.rad_rsun = r1_rsun;
        s2.rad_rsun = r2_rsun;
        for (int c = 0; c < 3; c++) {
            s1.x0[c] = coms[b].x[c] - f1 * dr[c];
            s1.v0[c] = coms[b].v[c] - f1 * dv[c];
            s2.x0[c] = coms[b].x[c] + f2 * dr[c];
            s2.v0[c] = coms[b].v[c] + f2 * dv[c];
        }
        stars[idx1] = s1;
        stars[idx2] = s2;
    }
    return stars;
}

// Plummer gas mass schedule M_gas(t_myr)
double gas_mass_msun(double t_myr, double M_cloud0, double M_spawned_now, double M_gas_at_1myr) {
    if (t_myr <= 0.5) {
        return std::max(0.0, M_cloud0 - M_spawned_now);
    } else if (t_myr <= 1.0) {
        return M_gas_at_1myr;
    } else {
        const double tau_exp = 0.10;  // Myr
        return M_gas_at_1myr * std::exp(-(t_myr - 1.0) / tau_exp);
    }
}

// Compute Plummer gas velocity kick dv = a_gas(x) * dt_code
void compute_gas_kick(int n_slots, const double* m, const double* x, double M_gas, double a_gas_pc,
                      double dt_code, std::vector<double>& dv) {
    dv.assign(3 * (size_t)n_slots, 0.0);
    if (M_gas <= 0.0 || dt_code == 0.0) return;
    const double GM = G_ASTRO * M_gas;
    const double a2 = a_gas_pc * a_gas_pc;
    for (int k = 0; k < n_slots; k++) {
        if (m[k] <= 0.0) continue;
        const double rx = x[3 * k], ry = x[3 * k + 1], rz = x[3 * k + 2];
        const double r2 = rx * rx + ry * ry + rz * rz + a2;
        const double fac = -GM * dt_code / (r2 * std::sqrt(r2));
        dv[3 * k]     = fac * rx;
        dv[3 * k + 1] = fac * ry;
        dv[3 * k + 2] = fac * rz;
    }
}

// Fast iterative bound-cluster membership & half-mass radius diagnostic (O(N log N) spherical shell potential
// around the shrinking-sphere density center of bound stars, treating tight binary pairs by CoM so internal
// orbital KE does not artificially mark bound binaries as unbound!)
struct BoundDiag {
    double f_bound = 0.0;
    double r_h_bound_pc = 0.0;
    double r_h_all_pc = 0.0;
    double com_x[3] = {0, 0, 0};
    double com_v[3] = {0, 0, 0};
    int n_bound_stars = 0;
};

BoundDiag compute_bound_diagnostics(int n_slots, const double* m, const double* x, const double* v,
                                    double M_gas, double a_gas_pc, std::vector<char>* is_bound_out = nullptr,
                                    std::vector<double>* v_inf_out = nullptr) {
    BoundDiag res;
    // Build list of alive stars
    std::vector<int> alive;
    alive.reserve(n_slots);
    double M_alive = 0.0;
    for (int k = 0; k < n_slots; k++) {
        if (m[k] > 0.0) { alive.push_back(k); M_alive += m[k]; }
    }
    if (alive.empty() || M_alive <= 0.0) return res;

    // 1. Shrinking-sphere density center on alive particles (4 passes: 10 pc -> 3 pc -> 1 pc -> 0.4 pc)
    double cx = 0, cy = 0, cz = 0, cvx = 0, cvy = 0, cvz = 0;
    {
        for (int k : alive) { cx += m[k] * x[3*k]; cy += m[k] * x[3*k+1]; cz += m[k] * x[3*k+2]; }
        cx /= M_alive; cy /= M_alive; cz /= M_alive;
        const double radii[4] = {8.0, 2.5, 1.0, 0.45};
        for (double rcut : radii) {
            const double rc2 = rcut * rcut;
            double sw = 0, sx = 0, sy = 0, sz = 0, svx = 0, svy = 0, svz = 0;
            int cnt = 0;
            for (int k : alive) {
                const double dx = x[3*k] - cx, dy = x[3*k+1] - cy, dz = x[3*k+2] - cz;
                if (dx*dx + dy*dy + dz*dz < rc2) {
                    sw += m[k];
                    sx += m[k] * x[3*k]; sy += m[k] * x[3*k+1]; sz += m[k] * x[3*k+2];
                    svx += m[k] * v[3*k]; svy += m[k] * v[3*k+1]; svz += m[k] * v[3*k+2];
                    cnt++;
                }
            }
            if (cnt >= 64 && sw > 0.0) {
                cx = sx / sw; cy = sy / sw; cz = sz / sw;
                cvx = svx / sw; cvy = svy / sw; cvz = svz / sw;
            }
        }
    }

    // All-star half-mass radius around density center
    {
        std::vector<std::pair<double, double>> rm;
        rm.reserve(alive.size());
        for (int k : alive) {
            const double dx = x[3*k] - cx, dy = x[3*k+1] - cy, dz = x[3*k+2] - cz;
            rm.emplace_back(std::sqrt(dx*dx + dy*dy + dz*dz), m[k]);
        }
        std::sort(rm.begin(), rm.end());
        double cum = 0.0;
        for (auto& pr : rm) {
            cum += pr.second;
            if (cum >= 0.5 * M_alive) { res.r_h_all_pc = pr.first; break; }
        }
    }

    // 2. Group mutually closest bound pairs (< 5e-3 pc ~ 1000 AU) into dynamical objects (CoMs)
    // using a fast 3D spatial hash so binary internal orbital speed does not spoof cluster escape!
    const double cell_h = 5.0e-3;
    struct CellKey {
        long long ix, iy, iz;
        bool operator==(const CellKey& o) const { return ix == o.ix && iy == o.iy && iz == o.iz; }
    };
    struct CellHash {
        size_t operator()(const CellKey& c) const {
            return (size_t)(c.ix * 73856093LL) ^ (size_t)(c.iy * 19349663LL) ^ (size_t)(c.iz * 83492791LL);
        }
    };
    std::unordered_map<CellKey, std::vector<int>, CellHash> grid;
    grid.reserve(alive.size());
    for (int k : alive) {
        CellKey ck{(long long)std::floor(x[3*k] / cell_h),
                   (long long)std::floor(x[3*k+1] / cell_h),
                   (long long)std::floor(x[3*k+2] / cell_h)};
        grid[ck].push_back(k);
    }

    std::vector<int> partner(n_slots, -1);
    for (int k : alive) {
        if (partner[k] >= 0) continue;
        CellKey ck{(long long)std::floor(x[3*k] / cell_h),
                   (long long)std::floor(x[3*k+1] / cell_h),
                   (long long)std::floor(x[3*k+2] / cell_h)};
        int best_j = -1;
        double best_e = 0.0;
        for (long long dx = -1; dx <= 1; dx++)
        for (long long dy = -1; dy <= 1; dy++)
        for (long long dz = -1; dz <= 1; dz++) {
            auto it = grid.find(CellKey{ck.ix + dx, ck.iy + dy, ck.iz + dz});
            if (it == grid.end()) continue;
            for (int j : it->second) {
                if (j <= k || partner[j] >= 0) continue;
                const double rx = x[3*j] - x[3*k], ry = x[3*j+1] - x[3*k+1], rz = x[3*j+2] - x[3*k+2];
                const double r2 = rx*rx + ry*ry + rz*rz;
                if (r2 > cell_h * cell_h || r2 == 0.0) continue;
                const double r = std::sqrt(r2);
                const double ux = v[3*j] - v[3*k], uy = v[3*j+1] - v[3*k+1], uz = v[3*j+2] - v[3*k+2];
                const double eps_rel = 0.5 * (ux*ux + uy*uy + uz*uz) - G_ASTRO * (m[k] + m[j]) / r;
                if (eps_rel < best_e) { best_e = eps_rel; best_j = j; }
            }
        }
        if (best_j >= 0) { partner[k] = best_j; partner[best_j] = k; }
    }

    struct DynObj {
        int s1, s2;
        double m;
        double x[3], v[3];
        bool bound = true;
    };
    std::vector<DynObj> objs;
    objs.reserve(alive.size());
    for (int k : alive) {
        const int j = partner[k];
        if (j >= 0 && j < k) continue;
        DynObj o;
        o.s1 = k; o.s2 = j;
        if (j < 0) {
            o.m = m[k];
            for (int c = 0; c < 3; c++) { o.x[c] = x[3*k+c]; o.v[c] = v[3*k+c]; }
        } else {
            o.m = m[k] + m[j];
            for (int c = 0; c < 3; c++) {
                o.x[c] = (m[k]*x[3*k+c] + m[j]*x[3*j+c]) / o.m;
                o.v[c] = (m[k]*v[3*k+c] + m[j]*v[3*j+c]) / o.m;
            }
        }
        objs.push_back(o);
    }

    // 3. Self-consistent spherical-shell iterative boundness (3 iterations)
    for (int iter = 0; iter < 4; iter++) {
        // Sort currently bound objects by radius from (cx, cy, cz)
        struct RadEntry { double r; int idx; };
        std::vector<RadEntry> bnd;
        bnd.reserve(objs.size());
        double mb_sum = 0, sx = 0, sy = 0, sz = 0, svx = 0, svy = 0, svz = 0;
        for (size_t i = 0; i < objs.size(); i++) {
            if (!objs[i].bound) continue;
            const double dx = objs[i].x[0] - cx, dy = objs[i].x[1] - cy, dz = objs[i].x[2] - cz;
            const double r = std::sqrt(dx*dx + dy*dy + dz*dz);
            bnd.push_back({r, (int)i});
            if (r < 2.0) {
                mb_sum += objs[i].m;
                sx += objs[i].m * objs[i].x[0]; sy += objs[i].m * objs[i].x[1]; sz += objs[i].m * objs[i].x[2];
                svx += objs[i].m * objs[i].v[0]; svy += objs[i].m * objs[i].v[1]; svz += objs[i].m * objs[i].v[2];
            }
        }
        if (bnd.empty()) break;
        if (mb_sum > 0.0) {
            cvx = svx / mb_sum; cvy = svy / mb_sum; cvz = svz / mb_sum;
        }
        std::sort(bnd.begin(), bnd.end(), [](const RadEntry& a, const RadEntry& b) { return a.r < b.r; });
        const int nb = (int)bnd.size();
        std::vector<double> r_grid(nb), m_enc(nb), ext_int(nb + 1, 0.0);
        double cum_m = 0.0;
        for (int i = 0; i < nb; i++) {
            r_grid[i] = std::max(1e-5, bnd[i].r);
            cum_m += objs[bnd[i].idx].m;
            m_enc[i] = cum_m;
        }
        for (int i = nb - 1; i >= 0; i--) {
            ext_int[i] = ext_int[i + 1] + objs[bnd[i].idx].m / r_grid[i];
        }

        auto phi_star = [&](double r) {
            const double rc = std::max(1e-5, r);
            auto it = std::lower_bound(r_grid.begin(), r_grid.end(), rc);
            const int pos = (int)(it - r_grid.begin());
            const double m_in = (pos > 0) ? m_enc[pos - 1] : 0.0;
            return -G_ASTRO * (m_in / rc + ext_int[pos]);
        };

        for (auto& o : objs) {
            const double dx = o.x[0] - cx, dy = o.x[1] - cy, dz = o.x[2] - cz;
            const double r = std::sqrt(dx*dx + dy*dy + dz*dz);
            const double ux = o.v[0] - cvx, uy = o.v[1] - cvy, uz = o.v[2] - cvz;
            const double phi_g = (M_gas > 0.0) ? -G_ASTRO * M_gas / std::sqrt(r*r + a_gas_pc*a_gas_pc) : 0.0;
            const double E_spec = 0.5 * (ux*ux + uy*uy + uz*uz) + phi_star(r) + phi_g;
            o.bound = (E_spec < 0.0);
        }
    }

    res.com_x[0] = cx; res.com_x[1] = cy; res.com_x[2] = cz;
    res.com_v[0] = cvx; res.com_v[1] = cvy; res.com_v[2] = cvz;

    if (is_bound_out) is_bound_out->assign(n_slots, 0);
    if (v_inf_out) v_inf_out->assign(n_slots, 0.0);

    // Final spherical potential of bound objects for exact asymptotic v_inf = sqrt(max(0, 2 E_spec))
    struct RadEntry { double r; double m; };
    std::vector<RadEntry> bnd_final;
    double M_bound = 0.0;
    for (const auto& o : objs) {
        if (!o.bound) continue;
        M_bound += o.m;
        const double dx = o.x[0] - cx, dy = o.x[1] - cy, dz = o.x[2] - cz;
        const double r = std::sqrt(dx*dx + dy*dy + dz*dz);
        bnd_final.push_back({r, o.m});
        res.n_bound_stars += (o.s2 >= 0 ? 2 : 1);
        if (is_bound_out) {
            (*is_bound_out)[o.s1] = 1;
            if (o.s2 >= 0) (*is_bound_out)[o.s2] = 1;
        }
    }
    res.f_bound = M_bound / M_alive;
    if (!bnd_final.empty()) {
        std::sort(bnd_final.begin(), bnd_final.end(), [](const RadEntry& a, const RadEntry& b) { return a.r < b.r; });
        double cum = 0.0;
        for (const auto& e : bnd_final) {
            cum += e.m;
            if (cum >= 0.5 * M_bound) { res.r_h_bound_pc = e.r; break; }
        }
    }

    if (v_inf_out) {
        const int nb = (int)bnd_final.size();
        std::vector<double> r_grid(nb), m_enc(nb), ext_int(nb + 1, 0.0);
        double cum_m = 0.0;
        for (int i = 0; i < nb; i++) {
            r_grid[i] = std::max(1e-5, bnd_final[i].r);
            cum_m += bnd_final[i].m;
            m_enc[i] = cum_m;
        }
        for (int i = nb - 1; i >= 0; i--) ext_int[i] = ext_int[i + 1] + bnd_final[i].m / r_grid[i];
        auto phi_star = [&](double r) {
            if (nb == 0) return 0.0;
            const double rc = std::max(1e-5, r);
            auto it = std::lower_bound(r_grid.begin(), r_grid.end(), rc);
            const int pos = (int)(it - r_grid.begin());
            const double m_in = (pos > 0) ? m_enc[pos - 1] : 0.0;
            return -G_ASTRO * (m_in / rc + ext_int[pos]);
        };
        for (const auto& o : objs) {
            if (o.bound) continue;
            const double dx = o.x[0] - cx, dy = o.x[1] - cy, dz = o.x[2] - cz;
            const double r = std::sqrt(dx*dx + dy*dy + dz*dz);
            const double ux = o.v[0] - cvx, uy = o.v[1] - cvy, uz = o.v[2] - cvz;
            const double phi_g = (M_gas > 0.0) ? -G_ASTRO * M_gas / std::sqrt(r*r + a_gas_pc*a_gas_pc) : 0.0;
            const double E_spec = 0.5 * (ux*ux + uy*uy + uz*uz) + phi_star(r) + phi_g;
            const double v_inf = std::sqrt(std::max(0.0, 2.0 * E_spec));
            (*v_inf_out)[o.s1] = v_inf;
            if (o.s2 >= 0) (*v_inf_out)[o.s2] = v_inf;
        }
    }
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif

    // CLI overrides: ./gas_expulsion_driver [out_dir] [N_stars=32768] [dt_host_myr=0.00125] [t_end_myr=5.0]
    const std::string out_dir = (argc > 1) ? argv[1] : "/ptmp/uli/rumi-paper-out/app3_gas_expulsion";
    const int N_tot           = (argc > 2) ? std::atoi(argv[2]) : 32768;
    const double dt_host_myr  = (argc > 3) ? std::atof(argv[3]) : 0.00125;
    const double t_end_myr    = (argc > 4) ? std::atof(argv[4]) : 5.0;

    const int n_batches       = 10;
    const double M_cloud0     = 6.0e4;
    const double eps_star     = 0.30;
    const double a_gas_pc     = 0.20;
    const double Q_subvirial  = 0.50;
    const double dt_code      = dt_host_myr / TU_MYR;

    if (mpi_rank == 0) {
        fs::create_directories(out_dir);
    }
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif

    // Respect SLURM_LOCALID for multi-GPU runs; -1 lets Kokkos pick device 0 on 1-GPU jobs
    int dev_id = 0;
    if (const char* loc = std::getenv("SLURM_LOCALID")) dev_id = std::atoi(loc);
    int n_threads = 1;
    if (const char* omp = std::getenv("OMP_NUM_THREADS")) n_threads = std::max(1, std::atoi(omp));

    if (rumi_lib::kokkos_initialize(n_threads, dev_id) != 0) {
        std::fprintf(stderr, "kokkos_initialize failed on rank %d\n", mpi_rank);
        return 1;
    }
#ifdef USE_MPI
    if (mpi_size > 1) {
        if (rumi_lib::attach_comm(MPI_Comm_c2f(MPI_COMM_WORLD)) != 0) {
            std::fprintf(stderr, "attach_comm failed\n");
            return 1;
        }
    }
#endif

    if (mpi_rank == 0) {
        std::printf("===================================================================\n");
        std::printf("RUMI++ App 3: Embedded Cluster Assembly & Gas Expulsion (librumi.a)\n");
        std::printf("  build_id : %s\n", rumi_lib::build_id());
        std::printf("  backend  : %s  (MPI ranks = %d, OMP threads = %d)\n",
                    rumi_lib::backend_name(), mpi_size, n_threads);
        std::printf("  N_stars  : %d (100%% primordial binaries = %d pairs)\n", N_tot, N_tot / 2);
        std::printf("  M_cloud0 : %.1f Msun, eps_star = %.2f, a_gas = %.2f pc\n", M_cloud0, eps_star, a_gas_pc);
        std::printf("  dt_host  : %.5f Myr, t_end = %.2f Myr (%d host steps)\n",
                    dt_host_myr, t_end_myr, (int)std::llround(t_end_myr / dt_host_myr));
        std::printf("  out_dir  : %s\n", out_dir.c_str());
        std::printf("===================================================================\n");
        std::fflush(stdout);
    }

    // Write RUMI++ library config file
    const std::string cfg_path = out_dir + "/rumi_lib_app3.cfg";
    if (mpi_rank == 0) {
        std::ofstream fc(cfg_path);
        fc << "COLLISIONAL = true\n"
           << "PRESET = cluster\n"
           << "INTEGRATOR = hhs\n"
           << "SSE_ENABLED = false\n"
           << "TIDAL_FIELD = none\n"
           << "SOFTENING_PC = 0\n"
           << "FLYBY_CM_VELOCITY = true\n"
           << "TIDAL_FLOOR_ADAPT = true\n"
           << "HHS_CC = true\n"
           << "HHS_CC_MIN = 32\n"
           << "ETA_FF = 0.2\n"
           << "ETA_FB = 0.2\n"
           << "ETA_GRAD = 0.15\n"
           << "ETA_JERK = 0.0\n"
           << "ETA_GBS = 1e-9\n"
           << "FLYBY_CM_EPS = 1e-7\n"
           << "WEAK_SPLIT_GAMMA = 1e-6\n"
           << "PN_ORDER = 63\n"
           << "M_PN = 5.0\n"
           << "COLL_MASS_LOSS_C = 0.1\n"
           << "TDE_ACCRETION_FRACTION = 0.5\n"
           << "PRINT_INTERVAL = 0\n"
           << "PROFILING = off\n";
    }
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    if (rumi_lib::configure(cfg_path.c_str(), 1) != 0) {
        std::fprintf(stderr, "rumi_lib::configure failed\n");
        return 1;
    }

    // Generate deterministic star-formation catalog on rank 0 (all ranks need only rank-0 arrays;
    // generating with identical seed on all ranks keeps slot bookkeeping handy everywhere)
    const auto catalog = generate_star_forming_catalog(N_tot, n_batches, M_cloud0, eps_star, a_gas_pc, Q_subvirial, 20261209ULL);

    // Save birth catalog on rank 0 for Fig. 9(b) & Fig. 10 post-processing
    if (mpi_rank == 0) {
        std::ofstream fb(out_dir + "/birth_catalog.tsv");
        fb << "# slot\tid\tbatch\tpartner_slot\tm_zams\ta_birth_au\te_birth\tx0\ty0\tz0\tvx0\tvy0\tvz0\n";
        for (size_t k = 0; k < catalog.size(); k++) {
            const auto& s = catalog[k];
            fb << k << "\t" << s.id << "\t" << s.batch << "\t" << s.partner_idx << "\t"
               << s.m_zams << "\t" << s.a_birth_au << "\t" << s.e_birth << "\t"
               << s.x0[0] << "\t" << s.x0[1] << "\t" << s.x0[2] << "\t"
               << s.v0[0] << "\t" << s.v0[1] << "\t" << s.v0[2] << "\n";
        }
    }

    // Active host slot metadata (slots 0..n_active_slots-1 correspond to catalog[0..n_active_slots-1])
    int n_active_slots = 0;
    std::vector<double> slot_birth_myr;
    std::vector<double> slot_mzams;
    std::vector<int>    slot_kw_cur;
    std::vector<double> slot_rad_cur;
    double M_spawned_cum = 0.0;

    const int n_steps_total   = (int)std::llround(t_end_myr / dt_host_myr);
    const int steps_phase1    = (int)std::llround(0.50 / dt_host_myr);
    const int spawn_stride    = std::max(1, steps_phase1 / n_batches);

    auto spawn_next_batch = [&](int batch_id, double t_now_myr) {
        // Pull current state of existing slots before appending batch `batch_id`
        std::vector<double> m_cur(n_active_slots), x_cur(3 * n_active_slots), v_cur(3 * n_active_slots);
        if (n_active_slots > 0) {
            rumi_lib::get_state(m_cur.data(), x_cur.data(), v_cur.data());
        }
        // Build combined arrays: alive existing slots keep their current states, merged slots are dropped cleanly,
        // and new batch particles are appended!Wait: keeping fixed slot indices 0..new_n-1 (passing m=0? No, set_particles
        // replaces the active body set, so let's compact only alive existing particles OR keep a slot->catalog_idx map!)
    };
    (void)spawn_next_batch;

    // Maintain explicit mapping: active library slot `s` -> index in `catalog`
    std::vector<int> slot_to_cat;
    std::vector<long long> active_ids;
    std::vector<double> m_buf, x_buf, v_buf, dv_buf;

    auto do_spawn_batch = [&](int batch_id, double t_now_myr) {
        std::vector<long long> new_ids;
        std::vector<double> new_m, new_x, new_v, new_r;
        std::vector<int> new_kw, new_s2c;

        if (n_active_slots > 0) {
            m_buf.resize(n_active_slots);
            x_buf.resize(3 * (size_t)n_active_slots);
            v_buf.resize(3 * (size_t)n_active_slots);
            rumi_lib::get_state(m_buf.data(), x_buf.data(), v_buf.data());
            for (int s = 0; s < n_active_slots; s++) {
                if (m_buf[s] <= 0.0) continue;  // merged away earlier
                const int cidx = slot_to_cat[s];
                new_s2c.push_back(cidx);
                new_ids.push_back(catalog[cidx].id);
                new_m.push_back(m_buf[s]);
                new_x.insert(new_x.end(), {x_buf[3*s], x_buf[3*s+1], x_buf[3*s+2]});
                new_v.insert(new_v.end(), {v_buf[3*s], v_buf[3*s+1], v_buf[3*s+2]});
                new_kw.push_back(slot_kw_cur[cidx]);
                new_r.push_back(slot_rad_cur[cidx]);
            }
        }

        int added = 0;
        for (size_t cidx = 0; cidx < catalog.size(); cidx++) {
            if (catalog[cidx].batch != batch_id) continue;
            const auto& sb = catalog[cidx];
            new_s2c.push_back((int)cidx);
            new_ids.push_back(sb.id);
            new_m.push_back(sb.m_zams);
            new_x.insert(new_x.end(), {sb.x0[0], sb.x0[1], sb.x0[2]});
            new_v.insert(new_v.end(), {sb.v0[0], sb.v0[1], sb.v0[2]});
            new_kw.push_back(sb.kw);
            new_r.push_back(sb.rad_rsun);
            slot_birth_myr[cidx] = t_now_myr;
            M_spawned_cum += sb.m_zams;
            added++;
        }

        slot_to_cat = std::move(new_s2c);
        n_active_slots = (int)slot_to_cat.size();
        const int rc = rumi_lib::set_particles(n_active_slots, new_ids.data(), new_m.data(),
                                               new_x.data(), new_v.data(), new_kw.data(),
                                               new_r.data(), G_ASTRO, dt_code);
        if (rc != 0) {
            std::fprintf(stderr, "set_particles failed at batch %d (rc=%d)\n", batch_id, rc);
            std::exit(2);
        }
        if (mpi_rank == 0) {
            std::printf("  [SPAWN batch %d/%d @ t=%.4f Myr] +%d stars -> active=%d, M_spawned=%.1f Msun, E_set=%.6e\n",
                        batch_id + 1, n_batches, t_now_myr, added, n_active_slots,
                        M_spawned_cum, rumi_lib::ledger().E_set);
            std::fflush(stdout);
        }
    };

    slot_birth_myr.assign(catalog.size(), 0.0);
    slot_mzams.resize(catalog.size());
    slot_kw_cur.resize(catalog.size());
    slot_rad_cur.resize(catalog.size());
    std::vector<double> cat_m_cur(catalog.size());
    for (size_t k = 0; k < catalog.size(); k++) {
        slot_mzams[k]   = catalog[k].m_zams;
        slot_kw_cur[k]  = catalog[k].kw;
        slot_rad_cur[k] = catalog[k].rad_rsun;
        cat_m_cur[k]    = catalog[k].m_zams;
    }

    // Spawn Batch 0 at t = 0.0 Myr
    int next_batch = 0;
    do_spawn_batch(next_batch++, 0.0);

    std::ofstream fts;
    std::ofstream fmerg;
    if (mpi_rank == 0) {
        fts.open(out_dir + "/timeseries.tsv");
        fts << "# step\tt_myr\tn_alive\tM_star\tM_gas\tf_bound\tr_h_bound_pc\tr_h_all_pc\t"
               "E_bodies\tE_books\tW_kick\tE_set\tE_ref\trel_ledger_err\t"
               "E_escape\tE_gw\tE_merge\tE_sse\tE_pn\tE_sd\tE_tidal\tn_mergers_cum\twall_s\tdP_over_M_kms\tdL_over_L0\n";
        fmerg.open(out_dir + "/mergers.tsv");
        fmerg << "# step\tt_myr\tkept_id\tgone_id\tm_product\n";
    }

    int total_mergers_cum = 0;
    double M_gas_at_1myr = M_cloud0 * (1.0 - eps_star);
    double P_kick_cum[3] = {0.0, 0.0, 0.0};
    double P_set_cum[3]  = {0.0, 0.0, 0.0};
    double L_set_cum[3]  = {0.0, 0.0, 0.0};
    double L_ref_mag     = 0.0;
    // Account for batch 0 initial P_set, L_set
    {
        m_buf.resize(n_active_slots);
        x_buf.resize(3 * (size_t)n_active_slots);
        v_buf.resize(3 * (size_t)n_active_slots);
        rumi_lib::get_state(m_buf.data(), x_buf.data(), v_buf.data());
        for (int s = 0; s < n_active_slots; s++) {
            if (m_buf[s] <= 0.0) continue;
            for (int c = 0; c < 3; c++) P_set_cum[c] += m_buf[s] * v_buf[3*s+c];
            L_set_cum[0] += m_buf[s] * (x_buf[3*s+1]*v_buf[3*s+2] - x_buf[3*s+2]*v_buf[3*s+1]);
            L_set_cum[1] += m_buf[s] * (x_buf[3*s+2]*v_buf[3*s+0] - x_buf[3*s+0]*v_buf[3*s+2]);
            L_set_cum[2] += m_buf[s] * (x_buf[3*s+0]*v_buf[3*s+1] - x_buf[3*s+1]*v_buf[3*s+0]);
        }
        L_ref_mag = std::max(1.0, std::sqrt(L_set_cum[0]*L_set_cum[0] + L_set_cum[1]*L_set_cum[1] + L_set_cum[2]*L_set_cum[2]));
    }
    const auto t_wall_start = std::chrono::steady_clock::now();

    auto log_diagnostics = [&](int step, double t_myr) {
        m_buf.resize(n_active_slots);
        x_buf.resize(3 * (size_t)n_active_slots);
        v_buf.resize(3 * (size_t)n_active_slots);
        const int n_alive = rumi_lib::get_state(m_buf.data(), x_buf.data(), v_buf.data());

        double Eb = 0.0, Ebk = 0.0;
        rumi_lib::energy(G_ASTRO, &Eb, &Ebk);
        double bk[7] = {};
        rumi_lib::books(bk);
        const auto& L = rumi_lib::ledger();
        const double E_ref = std::max(1.0, rumi_lib::e_ref());
        const double inv_res = (Eb + Ebk - L.W_kick - L.E_set);
        const double rel_err = std::fabs(inv_res) / E_ref;

        if (mpi_rank == 0) {
            double M_star_now = 0.0;
            double Px = 0.0, Py = 0.0, Pz = 0.0, Lx = 0.0, Ly = 0.0, Lz = 0.0;
            for (int s = 0; s < n_active_slots; s++) {
                if (m_buf[s] <= 0.0) continue;
                M_star_now += m_buf[s];
                Px += m_buf[s] * v_buf[3*s];
                Py += m_buf[s] * v_buf[3*s+1];
                Pz += m_buf[s] * v_buf[3*s+2];
                Lx += m_buf[s] * (x_buf[3*s+1]*v_buf[3*s+2] - x_buf[3*s+2]*v_buf[3*s+1]);
                Ly += m_buf[s] * (x_buf[3*s+2]*v_buf[3*s+0] - x_buf[3*s+0]*v_buf[3*s+2]);
                Lz += m_buf[s] * (x_buf[3*s+0]*v_buf[3*s+1] - x_buf[3*s+1]*v_buf[3*s+0]);
            }
            const double dPx = Px - P_set_cum[0] - P_kick_cum[0];
            const double dPy = Py - P_set_cum[1] - P_kick_cum[1];
            const double dPz = Pz - P_set_cum[2] - P_kick_cum[2];
            const double dP_over_M = std::sqrt(dPx*dPx + dPy*dPy + dPz*dPz) / std::max(1.0, M_star_now);
            // Central Plummer gas exerts zero torque r x a_gas(r) = 0 about the origin!
            const double dLx = Lx - L_set_cum[0];
            const double dLy = Ly - L_set_cum[1];
            const double dLz = Lz - L_set_cum[2];
            const double dL_over_L0 = std::sqrt(dLx*dLx + dLy*dLy + dLz*dLz) / std::max(1.0, L_ref_mag);

            const double M_gas_now = gas_mass_msun(t_myr, M_cloud0, M_spawned_cum, M_gas_at_1myr);
            const BoundDiag bd = compute_bound_diagnostics(n_active_slots, m_buf.data(), x_buf.data(), v_buf.data(),
                                                           M_gas_now, a_gas_pc);
            const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall_start).count();

            fts << step << "\t" << t_myr << "\t" << n_alive << "\t"
                << M_star_now << "\t" << M_gas_now << "\t"
                << bd.f_bound << "\t" << bd.r_h_bound_pc << "\t" << bd.r_h_all_pc << "\t"
                << Eb << "\t" << Ebk << "\t" << L.W_kick << "\t" << L.E_set << "\t"
                << E_ref << "\t" << rel_err << "\t"
                << bk[0] << "\t" << bk[1] << "\t" << bk[2] << "\t" << bk[3] << "\t"
                << bk[4] << "\t" << bk[5] << "\t" << bk[6] << "\t"
                << total_mergers_cum << "\t" << wall_s << "\t"
                << dP_over_M << "\t" << dL_over_L0 << "\n";
            fts.flush();

            if (step % 40 == 0 || step == n_steps_total) {
                std::printf("[step %4d/%4d | t=%.4f Myr] N=%d M*=%.1f Mgas=%.1f f_bnd=%.3f r_h=%.3f pc |ledger|/Eref=%.3e merg=%d wall=%.1fs\n",
                            step, n_steps_total, t_myr, n_alive, M_star_now, M_gas_now,
                            bd.f_bound, bd.r_h_bound_pc, rel_err, total_mergers_cum, wall_s);
                std::fflush(stdout);
            }
        }
    };

    auto dump_snapshot = [&](const std::string& tag, double t_myr) {
        m_buf.resize(n_active_slots);
        x_buf.resize(3 * (size_t)n_active_slots);
        v_buf.resize(3 * (size_t)n_active_slots);
        rumi_lib::get_state(m_buf.data(), x_buf.data(), v_buf.data());
        if (mpi_rank != 0) return;
        const double M_gas_now = gas_mass_msun(t_myr, M_cloud0, M_spawned_cum, M_gas_at_1myr);
        std::vector<char> is_bnd;
        std::vector<double> v_inf;
        const BoundDiag bd = compute_bound_diagnostics(n_active_slots, m_buf.data(), x_buf.data(), v_buf.data(),
                                                       M_gas_now, a_gas_pc, &is_bnd, &v_inf);
        std::ofstream fsnp(out_dir + "/state_" + tag + ".tsv");
        fsnp << "# t_myr=" << t_myr << " com_x=" << bd.com_x[0] << "," << bd.com_x[1] << "," << bd.com_x[2]
             << " com_v=" << bd.com_v[0] << "," << bd.com_v[1] << "," << bd.com_v[2] << "\n";
        fsnp << "# cat_idx\tid\tm_cur\tm_zams\tkw\tx\ty\tz\tvx\tvy\tvz\tis_bound\tv_inf_kms\n";
        for (int s = 0; s < n_active_slots; s++) {
            if (m_buf[s] <= 0.0) continue;
            const int cidx = slot_to_cat[s];
            fsnp << cidx << "\t" << catalog[cidx].id << "\t" << m_buf[s] << "\t" << slot_mzams[cidx] << "\t"
                 << slot_kw_cur[cidx] << "\t"
                 << x_buf[3*s] << "\t" << x_buf[3*s+1] << "\t" << x_buf[3*s+2] << "\t"
                 << v_buf[3*s] << "\t" << v_buf[3*s+1] << "\t" << v_buf[3*s+2] << "\t"
                 << (int)is_bnd[s] << "\t" << v_inf[s] << "\n";
        }
    };

    log_diagnostics(0, 0.0);

    // Main host-coupled integration loop
    for (int step = 1; step <= n_steps_total; step++) {
        const double t_prev_myr = (step - 1) * dt_host_myr;
        const double t_now_myr  = step * dt_host_myr;

        if (std::fabs(t_prev_myr - 0.50) < 0.5 * dt_host_myr) {
            M_gas_at_1myr = std::max(0.0, M_cloud0 - M_spawned_cum);
        }

        // 1. Symmetric Strang First Half-Kick in live Plummer gas potential at t_prev_myr
        const double M_gas_prev = gas_mass_msun(t_prev_myr, M_cloud0, M_spawned_cum, M_gas_at_1myr);
        if (M_gas_prev > 1e-3) {
            m_buf.resize(n_active_slots);
            x_buf.resize(3 * (size_t)n_active_slots);
            v_buf.resize(3 * (size_t)n_active_slots);
            rumi_lib::get_state(m_buf.data(), x_buf.data(), v_buf.data());
            if (mpi_rank == 0) {
                compute_gas_kick(n_active_slots, m_buf.data(), x_buf.data(), M_gas_prev, a_gas_pc, 0.5 * dt_code, dv_buf);
                for (int s = 0; s < n_active_slots; s++) {
                    if (m_buf[s] <= 0.0) continue;
                    for (int c = 0; c < 3; c++) P_kick_cum[c] += m_buf[s] * dv_buf[3*s+c];
                }
            }
            rumi_lib::kick(mpi_rank == 0 ? dv_buf.data() : nullptr);
        }

        // 2. Collisional N-body advance over dt_code via librumi.a
        if (rumi_lib::advance(dt_code, G_ASTRO) != 0) {
            std::fprintf(stderr, "rumi_lib::advance failed at step %d\n", step);
            return 3;
        }

        // Record any internal stellar/BH collisions or mergers
        {
            std::vector<int> kept, gone;
            std::vector<double> mprod;
            const int nev = rumi_lib::merger_events(kept, gone, mprod);
            if (nev > 0) {
                total_mergers_cum += nev;
                for (int e = 0; e < nev; e++) {
                    const int ck = (kept[e] >= 0 && kept[e] < n_active_slots) ? slot_to_cat[kept[e]] : -1;
                    const int cg = (gone[e] >= 0 && gone[e] < n_active_slots) ? slot_to_cat[gone[e]] : -1;
                    if (ck >= 0) {
                        cat_m_cur[ck] = mprod[e];
                        // Keep ZAMS anchor coherent with merged mass so subsequent wind updates don't undo merger gain
                        slot_mzams[ck] = std::max(slot_mzams[ck], mprod[e]);
                    }
                    if (cg >= 0) cat_m_cur[cg] = 0.0;
                    if (mpi_rank == 0) {
                        fmerg << step << "\t" << t_now_myr << "\t"
                              << (ck >= 0 ? catalog[ck].id : -1) << "\t"
                              << (cg >= 0 ? catalog[cg].id : -1) << "\t"
                              << mprod[e] << "\n";
                    }
                }
                if (mpi_rank == 0) fmerg.flush();
            }
        }

        // 3. Symmetric Strang Second Half-Kick in live Plummer gas potential at t_now_myr
        const double M_gas_now = gas_mass_msun(t_now_myr, M_cloud0, M_spawned_cum, M_gas_at_1myr);
        if (M_gas_now > 1e-3) {
            m_buf.resize(n_active_slots);
            x_buf.resize(3 * (size_t)n_active_slots);
            v_buf.resize(3 * (size_t)n_active_slots);
            rumi_lib::get_state(m_buf.data(), x_buf.data(), v_buf.data());
            if (mpi_rank == 0) {
                compute_gas_kick(n_active_slots, m_buf.data(), x_buf.data(), M_gas_now, a_gas_pc, 0.5 * dt_code, dv_buf);
                for (int s = 0; s < n_active_slots; s++) {
                    if (m_buf[s] <= 0.0) continue;
                    for (int c = 0; c < 3; c++) P_kick_cum[c] += m_buf[s] * dv_buf[3*s+c];
                }
            }
            rumi_lib::kick(mpi_rank == 0 ? dv_buf.data() : nullptr);
        }

        // 4. Massive-star wind & remnant mass updates in Phase 2 & Phase 3 (t > 0.5 Myr) via `rumi_lib::set_mass`
        if (t_now_myr > 0.50) {
            m_buf.resize(n_active_slots);
            x_buf.resize(3 * (size_t)n_active_slots);
            v_buf.resize(3 * (size_t)n_active_slots);
            rumi_lib::get_state(m_buf.data(), x_buf.data(), v_buf.data());

            std::vector<double> m_upd(n_active_slots), r_upd(n_active_slots);
            bool any_mass_change = false;
            for (int s = 0; s < n_active_slots; s++) {
                const int cidx = slot_to_cat[s];
                if (m_buf[s] <= 0.0) {
                    m_upd[s] = 0.0;
                    r_upd[s] = 0.0;
                    continue;
                }
                const double age = t_now_myr - slot_birth_myr[cidx];
                double mt = m_buf[s], rt = slot_rad_cur[cidx];
                int kwt = slot_kw_cur[cidx];
                stellar_mass_radius_at_age(slot_mzams[cidx], age, mt, rt, kwt);
                // Only apply monotone mass loss
                if (mt < m_buf[s] - 1e-7) {
                    const double dm = mt - m_buf[s];
                    // Isotropic wind mass loss at star's velocity removes linear & angular momentum dm * v, dm * (r x v)
                    for (int c = 0; c < 3; c++) P_set_cum[c] += dm * v_buf[3*s+c];
                    L_set_cum[0] += dm * (x_buf[3*s+1]*v_buf[3*s+2] - x_buf[3*s+2]*v_buf[3*s+1]);
                    L_set_cum[1] += dm * (x_buf[3*s+2]*v_buf[3*s+0] - x_buf[3*s+0]*v_buf[3*s+2]);
                    L_set_cum[2] += dm * (x_buf[3*s+0]*v_buf[3*s+1] - x_buf[3*s+1]*v_buf[3*s+0]);
                    m_upd[s] = mt;
                    r_upd[s] = rt;
                    slot_kw_cur[cidx] = kwt;
                    slot_rad_cur[cidx] = rt;
                    cat_m_cur[cidx] = mt;
                    any_mass_change = true;
                } else {
                    m_upd[s] = m_buf[s];
                    r_upd[s] = slot_rad_cur[cidx];
                }
            }
            int flag = any_mass_change ? 1 : 0;
#ifdef USE_MPI
            if (mpi_size > 1) MPI_Bcast(&flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
            if (flag) {
                rumi_lib::set_mass(m_upd.data(), r_upd.data(), G_ASTRO);
            }
        }

        // 5. Phase 1 sequential star-formation spawning: batches 1..9 over 0 < t <= 0.5 Myr
        if (next_batch < n_batches && step % spawn_stride == 0 && step <= steps_phase1) {
            const int b_id = next_batch++;
            for (size_t cidx = 0; cidx < catalog.size(); cidx++) {
                if (catalog[cidx].batch != b_id) continue;
                const auto& sb = catalog[cidx];
                for (int c = 0; c < 3; c++) P_set_cum[c] += sb.m_zams * sb.v0[c];
                L_set_cum[0] += sb.m_zams * (sb.x0[1]*sb.v0[2] - sb.x0[2]*sb.v0[1]);
                L_set_cum[1] += sb.m_zams * (sb.x0[2]*sb.v0[0] - sb.x0[0]*sb.v0[2]);
                L_set_cum[2] += sb.m_zams * (sb.x0[0]*sb.v0[1] - sb.x0[1]*sb.v0[0]);
            }
            L_ref_mag = std::max(L_ref_mag, std::sqrt(L_set_cum[0]*L_set_cum[0] + L_set_cum[1]*L_set_cum[1] + L_set_cum[2]*L_set_cum[2]));
            do_spawn_batch(b_id, t_now_myr);
            if (next_batch == n_batches) {
                M_gas_at_1myr = std::max(0.0, M_cloud0 - M_spawned_cum);
                dump_snapshot("t0p5_spawned", t_now_myr);
            }
        }

        if (std::fabs(t_now_myr - 1.00) < 0.5 * dt_host_myr) {
            dump_snapshot("t1p0_pre_expulsion", t_now_myr);
        }

        if (step % 4 == 0 || step <= 20 || step == n_steps_total) {
            log_diagnostics(step, t_now_myr);
        }
    }

    // Final snapshot + IC dump + library timers
    dump_snapshot("t5p0_final", n_steps_total * dt_host_myr);
    rumi_lib::dump_ic((out_dir + "/final_dump_ic.txt").c_str());

    if (mpi_rank == 0) {
        const auto& tm = rumi_lib::timers();
        std::printf("===================================================================\n");
        std::printf("App 3 Complete! Library Timers:\n");
        std::printf("  advance : %.2f s (%lld calls, %.3f s/step)\n",
                    tm.advance, tm.n_advance, tm.advance / std::max(1LL, tm.n_advance));
        std::printf("  rebuild : %.2f s (%lld calls)\n", tm.rebuild, tm.n_rebuild);
        std::printf("  set_mass: %lld calls\n", tm.n_set_mass);
        std::printf("  H2D/D2H : h2d=%.3f s, d2h=%.3f s\n", tm.h2d, tm.d2h);
        std::printf("===================================================================\n");
        std::fflush(stdout);
    }

    rumi_lib::kokkos_finalize();
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
