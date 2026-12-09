// FMM check: Plummer sphere, FMM accelerations against direct summation (same kernel), momentum, timings
// against the direct GPU kernel (run_n2).
// - With arguments: benchmark mode `fmm-test N p theta [n_leaf] [kernel 0|2] [eps] [n_sample]`
// - Without arguments (CTest `fmm_unit`): asserting unit suite checking convergence with multipole order p,
//   opening angle theta, momentum conservation to round-off, cubic-spline near-field softening, and subsystem exclusion.
#include "fmm.h"
#include "dt_tree.h"
#include "n2_kernels.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct FmmMetrics {
    double rms = 0, median = 0, max_err = 0, dP = 0, torque = 0, direct_torque = 0;
    double t_fmm = 0, t_dir = 0;
    FmmStats st{};
};

void make_plummer(int N, uint64_t seed, Kokkos::View<double*>& x, Kokkos::View<double*>& y,
                  Kokkos::View<double*>& z, Kokkos::View<double*>& m) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    x = Kokkos::View<double*>("x", N);
    y = Kokkos::View<double*>("y", N);
    z = Kokkos::View<double*>("z", N);
    m = Kokkos::View<double*>("m", N);
    auto hx = Kokkos::create_mirror_view(x), hy = Kokkos::create_mirror_view(y),
         hz = Kokkos::create_mirror_view(z), hm = Kokkos::create_mirror_view(m);
    for (int i = 0; i < N; i++) {
        double r;
        do { r = 1.0 / std::sqrt(std::pow(U(rng), -2.0 / 3.0) - 1.0); } while (r > 50.0);
        double ct = 2 * U(rng) - 1, ph = 2 * M_PI * U(rng), st = std::sqrt(1 - ct * ct);
        hx(i) = r * st * std::cos(ph);
        hy(i) = r * st * std::sin(ph);
        hz(i) = r * ct;
        hm(i) = (0.5 + U(rng)) / N;
    }
    Kokkos::deep_copy(x, hx);
    Kokkos::deep_copy(y, hy);
    Kokkos::deep_copy(z, hz);
    Kokkos::deep_copy(m, hm);
}

FmmMetrics evaluate_fmm(const Kokkos::View<double*>& x, const Kokkos::View<double*>& y,
                        const Kokkos::View<double*>& z, const Kokkos::View<double*>& m,
                        const Kokkos::View<int*>& sid, const FmmParams& prm, int n_sample, bool all_particles) {
    const int N = (int)x.extent(0);
    Kokkos::View<double*> ax("ax", N), ay("ay", N), az("az", N);
    FmmMetrics out;
    fmm_accelerations(x, y, z, m, sid, 0, N, prm, ax, ay, az, &out.st);
    auto t0 = std::chrono::steady_clock::now();
    fmm_accelerations(x, y, z, m, sid, 0, N, prm, ax, ay, az, &out.st);
    out.t_fmm = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
    auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
    auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), z);
    auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m);
    auto hax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ax);
    auto hay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ay);
    auto haz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), az);

    std::vector<double> hdx(N, 0.0), hdy(N, 0.0), hdz(N, 0.0);
    if (prm.kernel == 0 && sid.extent(0) == 0) {
        Kokkos::View<double*> dx("dx", N), dy("dy", N), dz("dz", N);
        ForceK<false> k{{x.data()}, {y.data()}, {z.data()}, {m.data()}, {dx.data()}, {dy.data()}, {dz.data()}, nullptr, prm.G, 0.0};
        run_n2("direct_ref", 0, N, 0, N, k);
        Kokkos::fence();
        auto t1 = std::chrono::steady_clock::now();
        run_n2("direct_ref", 0, N, 0, N, k);
        Kokkos::fence();
        out.t_dir = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        auto mdx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dx);
        auto mdy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dy);
        auto mdz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dz);
        for (int i = 0; i < N; i++) { hdx[i] = mdx(i); hdy[i] = mdy(i); hdz[i] = mdz(i); }
    } else {
        auto hsid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sid);
        Softening soft{};
        if (prm.kernel == 2 && prm.eps > 0.0) { soft.spline = 1; soft.h = 2.8 * prm.eps; }
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; i++) {
            double sx = 0, sy = 0, sz = 0;
            for (int j = 0; j < N; j++) {
                if (i == j) continue;
                if (sid.extent(0) && hsid(i) >= 0 && hsid(i) == hsid(j)) continue;
                const double rx = hx(j) - hx(i), ry = hy(j) - hy(i), rz = hz(j) - hz(i);
                const double r2 = rx * rx + ry * ry + rz * rz;
                double g = 0.0;
                if (soft.spline) {
                    double ktmp = 0.0;
                    soft.spline_gk(r2, g, ktmp);
                } else {
                    const double ir = 1.0 / std::sqrt(r2);
                    g = ir * ir * ir;
                }
                sx += prm.G * hm(j) * g * rx;
                sy += prm.G * hm(j) * g * ry;
                sz += prm.G * hm(j) * g * rz;
            }
            hdx[i] = sx; hdy[i] = sy; hdz[i] = sz;
        }
        out.t_dir = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    }

    long double P[3] = {0, 0, 0}, Pa = 0, Tq[3] = {0, 0, 0}, Ta = 0, Td[3] = {0, 0, 0};
    for (int i = 0; i < N; i++) {
        P[0] += hm(i) * hax(i); P[1] += hm(i) * hay(i); P[2] += hm(i) * haz(i);
        double amag = std::sqrt(hax(i) * hax(i) + hay(i) * hay(i) + haz(i) * haz(i));
        Pa += hm(i) * amag;
        Tq[0] += hm(i) * (hy(i) * haz(i) - hz(i) * hay(i));
        Tq[1] += hm(i) * (hz(i) * hax(i) - hx(i) * haz(i));
        Tq[2] += hm(i) * (hx(i) * hay(i) - hy(i) * hax(i));
        Td[0] += hm(i) * (hy(i) * hdz[i] - hz(i) * hdy[i]);
        Td[1] += hm(i) * (hz(i) * hdx[i] - hx(i) * hdz[i]);
        Td[2] += hm(i) * (hx(i) * hdy[i] - hy(i) * hdx[i]);
        Ta += hm(i) * std::sqrt(hx(i) * hx(i) + hy(i) * hy(i) + hz(i) * hz(i)) * amag;
    }
    out.dP = (double)(std::sqrt(P[0] * P[0] + P[1] * P[1] + P[2] * P[2]) / Pa);
    out.torque = (double)(std::sqrt(Tq[0] * Tq[0] + Tq[1] * Tq[1] + Tq[2] * Tq[2]) / Ta);
    out.direct_torque = (double)(std::sqrt(Td[0] * Td[0] + Td[1] * Td[1] + Td[2] * Td[2]) / Ta);

    std::vector<double> err;
    if (all_particles) {
        err.reserve(N);
        for (int i = 0; i < N; i++) {
            double e = std::sqrt(std::pow(hax(i) - hdx[i], 2) + std::pow(hay(i) - hdy[i], 2) + std::pow(haz(i) - hdz[i], 2)) /
                       std::sqrt(hdx[i] * hdx[i] + hdy[i] * hdy[i] + hdz[i] * hdz[i]);
            err.push_back(e);
        }
    } else {
        std::mt19937_64 rng(99);
        std::uniform_int_distribution<int> pick(0, N - 1);
        for (int s = 0; s < n_sample; s++) {
            int i = pick(rng);
            double e = std::sqrt(std::pow(hax(i) - hdx[i], 2) + std::pow(hay(i) - hdy[i], 2) + std::pow(haz(i) - hdz[i], 2)) /
                       std::sqrt(hdx[i] * hdx[i] + hdy[i] * hdy[i] + hdz[i] * hdz[i]);
            err.push_back(e);
        }
    }
    std::sort(err.begin(), err.end());
    double rms = 0;
    for (double e : err) rms += e * e;
    out.rms = std::sqrt(rms / err.size());
    out.median = err[err.size() / 2];
    out.max_err = err.back();
    return out;
}

int run_unit_suite() {
    int fails = 0;
    auto check = [&](const char* label, bool ok, double val, double bound) {
        std::printf("  %s %-58s %.3e (bound %.3e)\n", ok ? "ok  " : "FAIL", label, val, bound);
        if (!ok) fails++;
    };

    const int N = 1024;
    Kokkos::View<double*> x, y, z, m;
    make_plummer(N, 42, x, y, z, m);
    Kokkos::View<int*> nosid;

    // 1. Convergence with multipole expansion order p at fixed opening angle theta = 0.5
    double prev_rms = 1e30;
    for (int p : {3, 6, 9, 12}) {
        FmmParams prm;
        prm.p = p;
        prm.theta = 0.5;
        prm.n_leaf = 32;
        const FmmMetrics r = evaluate_fmm(x, y, z, m, nosid, prm, N, true);
        std::printf("FMM order sweep: p=%2d theta=%.2f | rms=%.3e max=%.3e dP=%.2e m2l=%lld\n",
                    p, prm.theta, r.rms, r.max_err, r.dP, r.st.n_m2l);
        char lab[96];
        std::snprintf(lab, sizeof lab, "p=%d: M2L interactions active (> 0)", p);
        check(lab, r.st.n_m2l > 0, (double)r.st.n_m2l, 1.0);
        std::snprintf(lab, sizeof lab, "p=%d: momentum conservation dP/Pa <= 1e-14", p);
        check(lab, r.dP <= 1e-14, r.dP, 1e-14);
        if (p > 3) {
            std::snprintf(lab, sizeof lab, "p=%d: rms error shrinks monotonically (< %.2e)", p, 0.25 * prev_rms);
            check(lab, r.rms < 0.25 * prev_rms, r.rms, 0.25 * prev_rms);
        }
        if (p == 12) {
            check("p=12, theta=0.5: rms relative force error <= 3e-6", r.rms <= 3e-6, r.rms, 3e-6);
            check("p=12, theta=0.5: max relative force error <= 6e-5", r.max_err <= 6e-5, r.max_err, 6e-5);
        }
        prev_rms = r.rms;
    }

    // 2. Convergence with opening angle theta at fixed multipole order p = 6
    double prev_theta_rms = 1e30;
    for (double theta : {0.7, 0.5, 0.3}) {
        FmmParams prm;
        prm.p = 6;
        prm.theta = theta;
        prm.n_leaf = 32;
        const FmmMetrics r = evaluate_fmm(x, y, z, m, nosid, prm, N, true);
        std::printf("FMM theta sweep: p=%2d theta=%.2f | rms=%.3e max=%.3e dP=%.2e\n",
                    prm.p, theta, r.rms, r.max_err, r.dP);
        if (theta < 0.7) {
            char lab[96];
            std::snprintf(lab, sizeof lab, "theta=%.2f: rms error shrinks vs coarser theta", theta);
            check(lab, r.rms < 0.35 * prev_theta_rms, r.rms, 0.35 * prev_theta_rms);
        }
        if (theta == 0.3) {
            // With conservative fixed box centres (M_1^m != 0), p=6 theta=0.3 achieves ~1.3e-5 rms (24x below theta=0.5)
            check("p=6, theta=0.3: rms relative force error <= 2e-5", r.rms <= 2e-5, r.rms, 2e-5);
        }
        prev_theta_rms = r.rms;
    }

    // 3. Cubic-spline near-field softening + subsystem partner exclusion (min_far_sep guarantees near-field exclusion)
    {
        Kokkos::View<int*> sid("sid", N);
        auto hsid = Kokkos::create_mirror_view(sid);
        auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
        auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
        auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), z);
        for (int i = 0; i < N; i++) hsid(i) = -1;
        // Put two close pairs into subsystems 0 and 1
        hx(1) = hx(0) + 1e-3; hy(1) = hy(0) - 5e-4; hz(1) = hz(0) + 2e-4;
        hsid(0) = hsid(1) = 0;
        hx(3) = hx(2) - 8e-4; hy(3) = hy(2) + 6e-4; hz(3) = hz(2) - 3e-4;
        hsid(2) = hsid(3) = 1;
        Kokkos::deep_copy(x, hx);
        Kokkos::deep_copy(y, hy);
        Kokkos::deep_copy(z, hz);
        Kokkos::deep_copy(sid, hsid);

        FmmParams prm;
        prm.p = 10;
        prm.theta = 0.4;
        prm.n_leaf = 32;
        prm.kernel = 2;          // cubic spline (h = 2.8 * eps)
        prm.eps = 0.02;
        prm.min_far_sep = 0.1;   // > max(2.8*eps, subsystem pair sep) so near-field handles spline & sid exclusion
        const FmmMetrics r = evaluate_fmm(x, y, z, m, sid, prm, N, true);
        std::printf("FMM spline + sid exclusion: rms=%.3e max=%.3e dP=%.2e\n", r.rms, r.max_err, r.dP);
        check("spline + subsystem exclusion: rms error <= 2e-6", r.rms <= 2e-6, r.rms, 2e-6);
        check("spline + subsystem exclusion: max error <= 5e-5", r.max_err <= 5e-5, r.max_err, 5e-5);
        check("spline + subsystem exclusion: momentum dP/Pa <= 1e-14", r.dP <= 1e-14, r.dP, 1e-14);
    }

    // 4. Theorem 3-4: Fixed geometric centres give curl(F_FMM) = 0 to finite-difference precision, whereas CoM
    //    centres have O(theta^{p+1}) curl defect (m_i da_{ia}/dx_{jb} != m_j da_{jb}/dx_{ia})
    {
        const int Nc = 128;
        Kokkos::View<double*> xc, yc, zc, mc;
        make_plummer(Nc, 77, xc, yc, zc, mc);
        Kokkos::View<int*> nosid_c;
        auto measure_curl = [&](bool geom) {
            FmmParams prm;
            prm.p = 4;
            prm.theta = 0.6;
            prm.n_leaf = 8;
            prm.geometric_centers = geom;
            Kokkos::View<double*> ax0("ax0", Nc), ay0("ay0", Nc), az0("az0", Nc);
            fmm_accelerations(xc, yc, zc, mc, nosid_c, 0, Nc, prm, ax0, ay0, az0);
            auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mc);
            const double eps_fd = 1e-6;
            auto partial_col = [&](int j, int comp, std::vector<double>& dfx, std::vector<double>& dfy, std::vector<double>& dfz) {
                Kokkos::View<double*> xp("xp", Nc), yp("yp", Nc), zp("zp", Nc);
                Kokkos::deep_copy(xp, xc); Kokkos::deep_copy(yp, yc); Kokkos::deep_copy(zp, zc);
                auto hxp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xp);
                auto hyp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), yp);
                auto hzp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), zp);
                double* hcoord = (comp == 0 ? &hxp(j) : (comp == 1 ? &hyp(j) : &hzp(j)));
                const double orig = *hcoord;
                Kokkos::View<double*> axp("axp", Nc), ayp("ayp", Nc), azp("azp", Nc);
                Kokkos::View<double*> axm("axm", Nc), aym("aym", Nc), azm("azm", Nc);
                *hcoord = orig + eps_fd;
                Kokkos::deep_copy(xp, hxp); Kokkos::deep_copy(yp, hyp); Kokkos::deep_copy(zp, hzp);
                fmm_accelerations(xp, yp, zp, mc, nosid_c, 0, Nc, prm, axp, ayp, azp);
                *hcoord = orig - eps_fd;
                Kokkos::deep_copy(xp, hxp); Kokkos::deep_copy(yp, hyp); Kokkos::deep_copy(zp, hzp);
                fmm_accelerations(xp, yp, zp, mc, nosid_c, 0, Nc, prm, axm, aym, azm);
                auto haxp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), axp);
                auto hayp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ayp);
                auto hazp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), azp);
                auto haxm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), axm);
                auto haym = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aym);
                auto hazm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), azm);
                dfx.resize(Nc); dfy.resize(Nc); dfz.resize(Nc);
                for (int i = 0; i < Nc; i++) {
                    dfx[i] = hm(i) * (haxp(i) - haxm(i)) / (2.0 * eps_fd);
                    dfy[i] = hm(i) * (hayp(i) - haym(i)) / (2.0 * eps_fd);
                    dfz[i] = hm(i) * (hazp(i) - hazm(i)) / (2.0 * eps_fd);
                }
            };
            // Test 8 diverse pairs (including bounding-box extrema) across M2L interactions
            auto hxc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xc);
            int imin = 0, imax = 0;
            for (int i = 1; i < Nc; i++) {
                if (hxc(i) < hxc(imin)) imin = i;
                if (hxc(i) > hxc(imax)) imax = i;
            }
            const int sample[6] = {imin, imax, 5, 29, 63, 101};
            double max_asym = 0.0, scale = 0.0;
            std::vector<double> d_ix[6][3], d_iy[6][3], d_iz[6][3];
            for (int s = 0; s < 6; s++)
                for (int c = 0; c < 3; c++) partial_col(sample[s], c, d_ix[s][c], d_iy[s][c], d_iz[s][c]);
            for (int a = 0; a < 6; a++)
                for (int b = a; b < 6; b++) {
                    const int i = sample[a], j = sample[b];
                    const double fij[3][3] = {
                        {d_ix[b][0][i], d_ix[b][1][i], d_ix[b][2][i]},
                        {d_iy[b][0][i], d_iy[b][1][i], d_iy[b][2][i]},
                        {d_iz[b][0][i], d_iz[b][1][i], d_iz[b][2][i]},
                    };
                    const double fji[3][3] = {
                        {d_ix[a][0][j], d_ix[a][1][j], d_ix[a][2][j]},
                        {d_iy[a][0][j], d_iy[a][1][j], d_iy[a][2][j]},
                        {d_iz[a][0][j], d_iz[a][1][j], d_iz[a][2][j]},
                    };
                    for (int u = 0; u < 3; u++)
                        for (int v = 0; v < 3; v++) {
                            if (i != j) scale = std::max(scale, 0.5 * (std::abs(fij[u][v]) + std::abs(fji[v][u])));
                            max_asym = std::max(max_asym, std::abs(fij[u][v] - fji[v][u]));
                        }
                }
            return max_asym / std::max(scale, 1e-30);
        };
        const double curl_geom = measure_curl(true);
        const double curl_com  = measure_curl(false);
        std::printf("FMM curl check (p=4, theta=0.6): geometric=%.3e vs CoM=%.3e\n", curl_geom, curl_com);
        check("geometric centres: curl |dF_i/dx_j - dF_j/dx_i| <= 1e-8", curl_geom <= 1e-8, curl_geom, 1e-8);
        check("CoM centres exhibit expected O(theta^{p+1}) curl > 1e-4", curl_com > 1e-4, 1.0 / curl_com, 1e4);
    }

    // 5. Theorem 5: Exact analytical gradient identity g_i == (1/m_i) d/dx_i (1/2 sum_{j in S} m_j |a_j^FMM|^2)
    //    and exact momentum conservation sum_i m_i g_i == 0 for BOTH flat FSI (slow_count = -1) and
    //    Rantala+ (2021) Slow-Fast HHS-FSI (slow_count = Ng / 2), with spline softening + sid exclusion!
    {
        const int Ng = 96;
        Kokkos::View<double*> xg, yg, zg, mg;
        make_plummer(Ng, 123, xg, yg, zg, mg);
        Kokkos::View<int*> sidg("sidg", Ng);
        auto hsidg = Kokkos::create_mirror_view(sidg);
        auto hxg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xg);
        auto hyg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), yg);
        auto hzg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), zg);
        auto hmg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mg);
        for (int i = 0; i < Ng; i++) hsidg(i) = -1;
        hxg(1) = hxg(0) + 2e-3; hyg(1) = hyg(0) - 1e-3; hzg(1) = hzg(0) + 5e-4;
        hsidg(0) = hsidg(1) = 0;
        Kokkos::deep_copy(xg, hxg); Kokkos::deep_copy(yg, hyg); Kokkos::deep_copy(zg, hzg);
        Kokkos::deep_copy(sidg, hsidg);

        FmmParams prm;
        prm.p = 5;              // intentionally moderate p: proves g^FMM differentiates the EXACT discrete U_FMM^(p)!
        prm.theta = 0.55;
        prm.n_leaf = 8;
        prm.kernel = 2;
        prm.eps = 0.02;
        prm.min_far_sep = 0.1;

        for (int slow_count : {-1, Ng / 2}) {
            Kokkos::View<double*> ax("ax", Ng), ay("ay", Ng), az("az", Ng);
            Kokkos::View<double*> gx("gx", Ng), gy("gy", Ng), gz("gz", Ng);
            FmmStats st{};
            fmm_accelerations_and_gradient(xg, yg, zg, mg, sidg, 0, Ng, prm, 1.0, ax, ay, az, gx, gy, gz, slow_count, &st);
            auto hgx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gx);
            auto hgy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gy);
            auto hgz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gz);

            long double GP[3] = {0, 0, 0}, GPa = 0;
            for (int i = 0; i < Ng; i++) {
                GP[0] += hmg(i) * hgx(i); GP[1] += hmg(i) * hgy(i); GP[2] += hmg(i) * hgz(i);
                GPa += hmg(i) * std::sqrt(hgx(i) * hgx(i) + hgy(i) * hgy(i) + hgz(i) * hgz(i));
            }
            const double dPg = (double)(std::sqrt(GP[0] * GP[0] + GP[1] * GP[1] + GP[2] * GP[2]) / GPa);

            auto eval_WS = [&](const Kokkos::View<double*>& xq, const Kokkos::View<double*>& yq, const Kokkos::View<double*>& zq) {
                Kokkos::View<double*> aq_x("aqx", Ng), aq_y("aqy", Ng), aq_z("aqz", Ng);
                fmm_accelerations(xq, yq, zq, mg, sidg, 0, Ng, prm, aq_x, aq_y, aq_z);
                auto hax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aq_x);
                auto hay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aq_y);
                auto haz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aq_z);
                long double ws = 0;
                const int jend = slow_count < 0 ? Ng : slow_count;
                for (int j = 0; j < jend; j++)
                    ws += 0.5L * hmg(j) * ((long double)hax(j) * hax(j) + (long double)hay(j) * hay(j) + (long double)haz(j) * haz(j));
                return (double)ws;
            };
            const double eps_fd = 1e-6;
            const int check_ids[8] = {0, 1, 7, 23, Ng / 2 - 1, Ng / 2, Ng / 2 + 5, Ng - 3};
            double max_rel_fd = 0.0;
            for (int idx : check_ids) {
                double gfd[3] = {0, 0, 0};
                for (int c = 0; c < 3; c++) {
                    Kokkos::View<double*> xp("xp", Ng), yp("yp", Ng), zp("zp", Ng);
                    Kokkos::deep_copy(xp, xg); Kokkos::deep_copy(yp, yg); Kokkos::deep_copy(zp, zg);
                    auto hxp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xp);
                    auto hyp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), yp);
                    auto hzp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), zp);
                    double* hc = (c == 0 ? &hxp(idx) : (c == 1 ? &hyp(idx) : &hzp(idx)));
                    const double orig = *hc;
                    *hc = orig + eps_fd;
                    Kokkos::deep_copy(xp, hxp); Kokkos::deep_copy(yp, hyp); Kokkos::deep_copy(zp, hzp);
                    const double wp = eval_WS(xp, yp, zp);
                    *hc = orig - eps_fd;
                    Kokkos::deep_copy(xp, hxp); Kokkos::deep_copy(yp, hyp); Kokkos::deep_copy(zp, hzp);
                    const double wm = eval_WS(xp, yp, zp);
                    gfd[c] = (wp - wm) / (2.0 * eps_fd * hmg(idx));
                }
                const double err = std::sqrt(std::pow(hgx(idx) - gfd[0], 2) + std::pow(hgy(idx) - gfd[1], 2) + std::pow(hgz(idx) - gfd[2], 2));
                const double ref = std::sqrt(gfd[0] * gfd[0] + gfd[1] * gfd[1] + gfd[2] * gfd[2]);
                max_rel_fd = std::max(max_rel_fd, err / std::max(ref, 1e-20));
            }
            std::printf("FMM analytical gradient FD check (slow_count=%d, m2l=%lld): max_rel_fd=%.3e dP_g=%.2e\n",
                        slow_count, st.n_m2l, max_rel_fd, dPg);
            char lab[96];
            std::snprintf(lab, sizeof lab, "grad (slow_count=%d): momentum sum m_i g_i <= 1e-13", slow_count);
            check(lab, dPg <= 1e-13, dPg, 1e-13);
            std::snprintf(lab, sizeof lab, "grad (slow_count=%d): matches -1/m grad U_tilde FD <= 2e-7", slow_count);
            check(lab, max_rel_fd <= 2e-7, max_rel_fd, 2e-7);
        }
    }

    // 6. Spectral p-convergence of FMM analytical FSI gradient vs exact O(N^2) Rantala GradK
    {
        Kokkos::View<double*> xn, yn, zn, mn;
        make_plummer(N, 99, xn, yn, zn, mn);
        Kokkos::View<double*> d_ax("d_ax", N), d_ay("d_ay", N), d_az("d_az", N);
        Kokkos::View<double*> r_ax("r_ax", N), r_ay("r_ay", N), r_az("r_az", N);
        ForceK<false> fk{{xn.data()}, {yn.data()}, {zn.data()}, {mn.data()}, {d_ax.data()}, {d_ay.data()}, {d_az.data()}, nullptr, 1.0, 0.0};
        run_n2("direct_acc_ref", 0, N, 0, N, fk);
        Kokkos::fence();
        Kokkos::deep_copy(r_ax, d_ax); Kokkos::deep_copy(r_ay, d_ay); Kokkos::deep_copy(r_az, d_az);
        GradK<false> gk{{xn.data()}, {yn.data()}, {zn.data()}, {mn.data()},
                        {r_ax.data()}, {r_ay.data()}, {r_az.data()},
                        {d_ax.data()}, {d_ay.data()}, {d_az.data()},
                        {d_ax.data()}, {d_ay.data()}, {d_az.data()},
                        0, 0, {nullptr}, nullptr, 1.0, 0.0, 1.0};
        run_n2("direct_grad_ref", 0, N, 0, N, gk);
        Kokkos::fence();
        auto hdax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_ax);
        auto hday = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_ay);
        auto hdaz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_az);
        auto hrax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r_ax);
        auto hray = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r_ay);
        auto hraz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r_az);
        std::vector<double> gxref(N), gyref(N), gzref(N);
        for (int i = 0; i < N; i++) {
            gxref[i] = hrax(i) - hdax(i); gyref[i] = hray(i) - hday(i); gzref[i] = hraz(i) - hdaz(i);
        }

        double prev_gl2 = 1e30, prev_gmed = 1e30;
        for (int p : {3, 6, 9, 12}) {
            FmmParams prm;
            prm.p = p;
            prm.theta = 0.5;
            prm.n_leaf = 32;
            Kokkos::View<double*> fax("fax", N), fay("fay", N), faz("faz", N);
            Kokkos::View<double*> fgx("fgx", N), fgy("fgy", N), fgz("fgz", N);
            fmm_accelerations_and_gradient(xn, yn, zn, mn, nosid, 0, N, prm, 1.0, fax, fay, faz, fgx, fgy, fgz);
            auto hgx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fgx);
            auto hgy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fgy);
            auto hgz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fgz);
            double num2 = 0.0, den2 = 0.0;
            std::vector<double> rel(N);
            for (int i = 0; i < N; i++) {
                const double de2 = std::pow(hgx(i) - gxref[i], 2) + std::pow(hgy(i) - gyref[i], 2) + std::pow(hgz(i) - gzref[i], 2);
                const double rf2 = gxref[i] * gxref[i] + gyref[i] * gyref[i] + gzref[i] * gzref[i];
                num2 += de2;
                den2 += rf2;
                rel[i] = std::sqrt(de2 / rf2);
            }
            std::sort(rel.begin(), rel.end());
            const double gl2 = std::sqrt(num2 / den2), gmed = rel[N / 2];
            std::printf("FMM gradient p-sweep vs O(N^2) GradK: p=%2d theta=%.2f | rel_L2=%.3e median=%.3e\n",
                        p, prm.theta, gl2, gmed);
            if (p > 3) {
                char lab[96];
                std::snprintf(lab, sizeof lab, "grad p=%d: median rel error shrinks monotonically (< %.2e)", p, 0.25 * prev_gmed);
                check(lab, gmed < 0.25 * prev_gmed, gmed, 0.25 * prev_gmed);
            }
            if (p == 12) {
                check("grad p=12, theta=0.5: global L2 rel error vs GradK <= 1e-5", gl2 <= 1e-5, gl2, 1e-5);
                check("grad p=12, theta=0.5: median rel error vs GradK <= 2e-5", gmed <= 2e-5, gmed, 2e-5);
            }
            prev_gl2 = gl2;
            prev_gmed = gmed;
            (void)prev_gl2;
        }
    }

    // 7. Randomized Domain Rotations & Octave Shifts (grid_rotations): 1/sqrt(M) static force & torque improvement +
    //    exact conservative gradient identity for rotation-averaged acceleration (M = 4, slow_count = Ng / 2)
    {
        FmmParams p0; p0.p = 5; p0.theta = 0.55; p0.n_leaf = 32;
        FmmParams p8 = p0; p8.grid_rotations = 8; p8.seed = 20260206ULL;
        const FmmMetrics r0 = evaluate_fmm(x, y, z, m, nosid, p0, N, true);
        const FmmMetrics r8 = evaluate_fmm(x, y, z, m, nosid, p8, N, true);
        std::printf("FMM randomized grid rotations (p=5, theta=0.55): M=0 rms=%.3e torque=%.3e | M=8 rms=%.3e torque=%.3e dP=%.2e\n",
                    r0.rms, r0.torque, r8.rms, r8.torque, r8.dP);
        check("grid_rotations M=8: rms force error shrinks vs single lab tree (< 0.55x)", r8.rms < 0.55 * r0.rms, r8.rms, 0.55 * r0.rms);
        check("grid_rotations M=8: momentum conservation dP/Pa <= 1e-14", r8.dP <= 1e-14, r8.dP, 1e-14);

        const int Ng = 64, slow_c = Ng / 2;
        Kokkos::View<double*> xp, yp, zp, mp;
        make_plummer(Ng, 314, xp, yp, zp, mp);
        auto hmp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mp);
        FmmParams prm; prm.p = 4; prm.theta = 0.55; prm.n_leaf = 8; prm.grid_rotations = 4; prm.seed = 99991ULL;
        Kokkos::View<double*> ax("ax", Ng), ay("ay", Ng), az("az", Ng);
        Kokkos::View<double*> gx("gx", Ng), gy("gy", Ng), gz("gz", Ng);
        fmm_accelerations_and_gradient(xp, yp, zp, mp, nosid, 0, Ng, prm, 1.0, ax, ay, az, gx, gy, gz, slow_c);
        auto hgx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gx);
        auto hgy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gy);
        auto hgz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gz);
        long double GP[3] = {0, 0, 0}, GPa = 0;
        for (int i = 0; i < Ng; i++) {
            GP[0] += hmp(i) * hgx(i); GP[1] += hmp(i) * hgy(i); GP[2] += hmp(i) * hgz(i);
            GPa += hmp(i) * std::hypot(hgx(i), std::hypot(hgy(i), hgz(i)));
        }
        const double dPg = (double)(std::hypot(GP[0], std::hypot(GP[1], GP[2])) / GPa);
        auto eval_WS = [&](const Kokkos::View<double*>& xq, const Kokkos::View<double*>& yq, const Kokkos::View<double*>& zq) {
            Kokkos::View<double*> aqx("aqx", Ng), aqy("aqy", Ng), aqz("aqz", Ng);
            fmm_accelerations(xq, yq, zq, mp, nosid, 0, Ng, prm, aqx, aqy, aqz);
            auto hax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aqx);
            auto hay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aqy);
            auto haz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aqz);
            long double ws = 0;
            for (int j = 0; j < slow_c; j++)
                ws += 0.5L * hmp(j) * ((long double)hax(j) * hax(j) + (long double)hay(j) * hay(j) + (long double)haz(j) * haz(j));
            return (double)ws;
        };
        const double eps_fd = 1e-6;
        double max_rel_fd = 0.0;
        for (int idx : {0, 5, slow_c - 1, slow_c, Ng - 2}) {
            double gfd[3] = {0, 0, 0};
            for (int c = 0; c < 3; c++) {
                Kokkos::View<double*> xq("xq", Ng), yq("yq", Ng), zq("zq", Ng);
                Kokkos::deep_copy(xq, xp); Kokkos::deep_copy(yq, yp); Kokkos::deep_copy(zq, zp);
                auto hxq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xq);
                auto hyq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), yq);
                auto hzq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), zq);
                double* hc = (c == 0 ? &hxq(idx) : (c == 1 ? &hyq(idx) : &hzq(idx)));
                const double orig = *hc;
                *hc = orig + eps_fd;
                Kokkos::deep_copy(xq, hxq); Kokkos::deep_copy(yq, hyq); Kokkos::deep_copy(zq, hzq);
                const double wp = eval_WS(xq, yq, zq);
                *hc = orig - eps_fd;
                Kokkos::deep_copy(xq, hxq); Kokkos::deep_copy(yq, hyq); Kokkos::deep_copy(zq, hzq);
                const double wm = eval_WS(xq, yq, zq);
                gfd[c] = (wp - wm) / (2.0 * eps_fd * hmp(idx));
            }
            const double err = std::hypot(hgx(idx) - gfd[0], std::hypot(hgy(idx) - gfd[1], hgz(idx) - gfd[2]));
            const double ref = std::hypot(gfd[0], std::hypot(gfd[1], gfd[2]));
            max_rel_fd = std::max(max_rel_fd, err / std::max(ref, 1e-20));
        }
        std::printf("FMM grid_rotations M=4 Slow-Fast gradient FD check: max_rel_fd=%.3e dP_g=%.2e\n", max_rel_fd, dPg);
        check("grid_rotations M=4 grad: momentum sum m_i g_i <= 1e-13", dPg <= 1e-13, dPg, 1e-13);
        check("grid_rotations M=4 grad: matches -1/m grad W_S FD <= 2e-7", max_rel_fd <= 2e-7, max_rel_fd, 2e-7);
    }

    // 8. Bipartite cross_split mode (HHS-FSI Slow<->Fast cross-force & symmetric cross-gradient):
    //    verify against exact O(N_S * N_F) direct cross-force + GradK
    {
        const int Nx = 256, Ns = 180;
        Kokkos::View<double*> xx, yx, zx, mx;
        make_plummer(Nx, 314, xx, yx, zx, mx);
        Kokkos::View<int*> sidx("sidx", Nx);
        auto hsidx = Kokkos::create_mirror_view(sidx);
        for (int i = 0; i < Nx; i++) hsidx(i) = -1;
        hsidx(4) = 0; hsidx(185) = 0;   // cross-boundary subsystem pair excluded!
        hsidx(10) = 1; hsidx(11) = 1;
        Kokkos::deep_copy(sidx, hsidx);

        FmmParams prm;
        prm.p = 12;
        prm.theta = 0.45;
        prm.n_leaf = 16;
        prm.min_far_sep = 0.15;
        prm.cross_split = Ns;
        Kokkos::View<double*> axf("axf", Nx), ayf("ayf", Nx), azf("azf", Nx);
        Kokkos::View<double*> gxf("gxf", Nx), gyf("gyf", Nx), gzf("gzf", Nx);
        FmmStats stx{};
        fmm_accelerations_and_gradient(xx, yx, zx, mx, sidx, 0, Nx, prm, 1.0,
                                       axf, ayf, azf, gxf, gyf, gzf, -1, &stx);

        auto hxx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xx);
        auto hyx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), yx);
        auto hzx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), zx);
        auto hmx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mx);
        auto hax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), axf);
        auto hay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ayf);
        auto haz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), azf);
        auto hgx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gxf);
        auto hgy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gyf);
        auto hgz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gzf);

        std::vector<double> dax(Nx, 0.0), day(Nx, 0.0), daz(Nx, 0.0);
        for (int i = 0; i < Nx; i++) {
            const int gi = i < Ns ? 0 : 1;
            for (int j = 0; j < Nx; j++) {
                const int gj = j < Ns ? 0 : 1;
                if (gi == gj || (hsidx(i) >= 0 && hsidx(i) == hsidx(j))) continue;
                const double dx = hxx(j) - hxx(i), dy = hyx(j) - hyx(i), dz = hzx(j) - hzx(i);
                const double r2 = dx * dx + dy * dy + dz * dz, ir3 = 1.0 / (r2 * std::sqrt(r2));
                dax[i] += hmx(j) * dx * ir3; day[i] += hmx(j) * dy * ir3; daz[i] += hmx(j) * dz * ir3;
            }
        }
        double err_a2 = 0.0, ref_a2 = 0.0, err_g2 = 0.0, ref_g2 = 0.0;
        std::vector<double> rel_av(Nx), rel_gv(Nx);
        double px_a = 0.0, py_a = 0.0, pz_a = 0.0, pa_s = 0.0;
        double px_g = 0.0, py_g = 0.0, pz_g = 0.0, pg_s = 0.0;
        for (int i = 0; i < Nx; i++) {
            const int gi = i < Ns ? 0 : 1;
            double dgx = 0.0, dgy = 0.0, dgz = 0.0;
            for (int j = 0; j < Nx; j++) {
                const int gj = j < Ns ? 0 : 1;
                if (gi == gj || (hsidx(i) >= 0 && hsidx(i) == hsidx(j))) continue;
                const double dx = hxx(j) - hxx(i), dy = hyx(j) - hyx(i), dz = hzx(j) - hzx(i);
                const double dvx = dax[j] - dax[i], dvy = day[j] - day[i], dvz = daz[j] - daz[i];
                const double r2 = dx * dx + dy * dy + dz * dz, ir5 = 1.0 / (r2 * r2 * std::sqrt(r2));
                const double rda = dx * dvx + dy * dvy + dz * dvz;
                dgx += hmx(j) * ir5 * (r2 * dvx - 3.0 * rda * dx);
                dgy += hmx(j) * ir5 * (r2 * dvy - 3.0 * rda * dy);
                dgz += hmx(j) * ir5 * (r2 * dvz - 3.0 * rda * dz);
            }
            const double ea = std::pow(hax(i) - dax[i], 2) + std::pow(hay(i) - day[i], 2) + std::pow(haz(i) - daz[i], 2);
            const double ra = dax[i] * dax[i] + day[i] * day[i] + daz[i] * daz[i];
            const double eg = std::pow(hgx(i) - dgx, 2) + std::pow(hgy(i) - dgy, 2) + std::pow(hgz(i) - dgz, 2);
            const double rg = dgx * dgx + dgy * dgy + dgz * dgz;
            err_a2 += ea; ref_a2 += ra; err_g2 += eg; ref_g2 += rg;
            rel_av[i] = std::sqrt(ea / std::max(ra, 1e-30));
            rel_gv[i] = std::sqrt(eg / std::max(rg, 1e-30));
            px_a += hmx(i) * hax(i); py_a += hmx(i) * hay(i); pz_a += hmx(i) * haz(i);
            pa_s += hmx(i) * std::hypot(hax(i), std::hypot(hay(i), haz(i)));
            px_g += hmx(i) * hgx(i); py_g += hmx(i) * hgy(i); pz_g += hmx(i) * hgz(i);
            pg_s += hmx(i) * std::hypot(hgx(i), std::hypot(hgy(i), hgz(i)));
        }
        std::sort(rel_av.begin(), rel_av.end());
        std::sort(rel_gv.begin(), rel_gv.end());
        const double rel_a = std::sqrt(err_a2 / ref_a2), rel_g = std::sqrt(err_g2 / ref_g2);
        const double med_a = rel_av[Nx / 2], med_g = rel_gv[Nx / 2];
        const double dPa = std::hypot(px_a, std::hypot(py_a, pz_a)) / pa_s;
        const double dPg = std::hypot(px_g, std::hypot(py_g, pz_g)) / pg_s;
        std::printf("FMM bipartite cross_split (Ns=%d/Nx=%d, m2l=%lld): med_a=%.3e med_g=%.3e L2_a=%.3e L2_g=%.3e dPa=%.2e dPg=%.2e\n",
                    Ns, Nx, stx.n_m2l, med_a, med_g, rel_a, rel_g, dPa, dPg);
        check("cross_split: M2L active (> 0)", stx.n_m2l > 0, (double)stx.n_m2l, 1.0);
        check("cross_split: median rel force error <= 2e-6", med_a <= 2e-6, med_a, 2e-6);
        check("cross_split: global L2 rel grad error <= 2e-5", rel_g <= 2e-5, rel_g, 2e-5);
        check("cross_split: force momentum dP <= 1e-14", dPa <= 1e-14, dPa, 1e-14);
        check("cross_split: grad momentum dP <= 1e-13", dPg <= 1e-13, dPg, 1e-13);
    }

    // 9. Strict 0-ulp multi-slice parity (MPI sink-slice partitioning) for fmm_accelerations,
    //    fmm_accelerations_and_gradient (M=0, M=1, M=4, with sid >= 0, spline/unsoftened, min_far_sep > 0,
    //    offset i0 > 0, and empty c_r = 0 slice), plus dtt::min_pair_dt multi-slice parity!
    {
        const int pad = 17, Ns = 193, tot = pad + Ns + 9;
        Kokkos::View<double*> xs("xs", tot), ys("ys", tot), zs("zs", tot), ms("ms", tot);
        Kokkos::View<double*> vxs("vxs", tot), vys("vys", tot), vzs("vzs", tot);
        Kokkos::View<int*> sids("sids", tot);
        {
            Kokkos::View<double*> xp, yp, zp, mp;
            make_plummer(tot, 20261205ULL, xp, yp, zp, mp);
            Kokkos::deep_copy(xs, xp); Kokkos::deep_copy(ys, yp); Kokkos::deep_copy(zs, zp); Kokkos::deep_copy(ms, mp);
            auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xs);
            auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ys);
            auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), zs);
            auto hvx = Kokkos::create_mirror_view(vxs), hvy = Kokkos::create_mirror_view(vys), hvz = Kokkos::create_mirror_view(vzs);
            auto hsid = Kokkos::create_mirror_view(sids);
            std::mt19937_64 vrng(7717ULL);
            std::normal_distribution<double> N01(0.0, 1.0);
            for (int i = 0; i < tot; i++) {
                hvx(i) = N01(vrng); hvy(i) = N01(vrng); hvz(i) = N01(vrng);
                hsid(i) = -1;
            }
            // Place subsystem partners across slice boundaries!
            hx(pad + 60) = hx(pad + 2) + 8e-4; hy(pad + 60) = hy(pad + 2) - 5e-4; hz(pad + 60) = hz(pad + 2) + 3e-4;
            hsid(pad + 2) = 0; hsid(pad + 60) = 0;
            hx(pad + 140) = hx(pad + 95) - 6e-4; hy(pad + 140) = hy(pad + 95) + 4e-4; hz(pad + 140) = hz(pad + 95) - 2e-4;
            hsid(pad + 95) = 1; hsid(pad + 140) = 1;
            Kokkos::deep_copy(xs, hx); Kokkos::deep_copy(ys, hy); Kokkos::deep_copy(zs, hz);
            Kokkos::deep_copy(vxs, hvx); Kokkos::deep_copy(vys, hvy); Kokkos::deep_copy(vzs, hvz);
            Kokkos::deep_copy(sids, hsid);
        }

        // 4 non-empty disjoint slices covering [pad, pad + Ns) plus an empty c_r = 0 slice in the middle
        const int slice_i0[5] = {pad,      pad + 41, pad + 90, pad + 90, pad + 137};
        const int slice_n[5]  = {41,       49,       0,        47,       Ns - 137};

        auto bit_diff_count = [&](const Kokkos::View<double*>& a, const Kokkos::View<double*>& b, int i0, int n) {
            auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
            auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
            int bad = 0;
            for (int k = 0; k < n; k++) {
                if (std::memcmp(&ha(i0 + k), &hb(i0 + k), sizeof(double)) != 0) bad++;
            }
            return bad;
        };

        for (int grot : {0, 1, 4}) {
            FmmParams prm;
            prm.p = 7;
            prm.theta = 0.5;
            prm.n_leaf = 16;
            prm.kernel = (grot == 4) ? 2 : 0;
            prm.eps = (grot == 4) ? 0.015 : 0.0;
            prm.min_far_sep = 0.12;
            prm.grid_rotations = grot;
            prm.seed = 0x123456789abcdef0ULL + (uint64_t)grot;

            // 9a. fmm_accelerations: full [pad, pad+Ns) vs 5 slices (4 non-empty + 1 empty)
            Kokkos::View<double*> ax_ref("ax_ref", tot), ay_ref("ay_ref", tot), az_ref("az_ref", tot);
            Kokkos::View<double*> ax_sl("ax_sl", tot), ay_sl("ay_sl", tot), az_sl("az_sl", tot);
            Kokkos::deep_copy(ax_ref, -999.0); Kokkos::deep_copy(ay_ref, -999.0); Kokkos::deep_copy(az_ref, -999.0);
            Kokkos::deep_copy(ax_sl,  -777.0); Kokkos::deep_copy(ay_sl,  -777.0); Kokkos::deep_copy(az_sl,  -777.0);
            fmm_accelerations(xs, ys, zs, ms, sids, pad, Ns, prm, ax_ref, ay_ref, az_ref);
            for (int r = 0; r < 5; r++) {
                Kokkos::View<double*> tx("tx", tot), ty("ty", tot), tz("tz", tot);
                Kokkos::deep_copy(tx, 12345.0 + r); Kokkos::deep_copy(ty, -54321.0 - r); Kokkos::deep_copy(tz, 9999.0 + r);
                fmm_accelerations(xs, ys, zs, ms, sids, pad, Ns, prm, tx, ty, tz, nullptr, slice_i0[r], slice_n[r]);
                // Verify non-slice slots were NOT touched!
                auto htx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tx);
                int touched_outside = 0;
                const double sentinel = 12345.0 + r;
                for (int q = 0; q < tot; q++) {
                    if (q < slice_i0[r] || q >= slice_i0[r] + slice_n[r]) {
                        if (std::memcmp(&htx(q), &sentinel, sizeof(double)) != 0) touched_outside++;
                    }
                }
                if (touched_outside > 0) fails++;
                if (slice_n[r] > 0) {
                    const auto rng_pair = Kokkos::make_pair(slice_i0[r], slice_i0[r] + slice_n[r]);
                    Kokkos::deep_copy(Kokkos::subview(ax_sl, rng_pair), Kokkos::subview(tx, rng_pair));
                    Kokkos::deep_copy(Kokkos::subview(ay_sl, rng_pair), Kokkos::subview(ty, rng_pair));
                    Kokkos::deep_copy(Kokkos::subview(az_sl, rng_pair), Kokkos::subview(tz, rng_pair));
                }
            }
            const int bad_a = bit_diff_count(ax_ref, ax_sl, pad, Ns) +
                              bit_diff_count(ay_ref, ay_sl, pad, Ns) +
                              bit_diff_count(az_ref, az_sl, pad, Ns);
            char lab_a[96];
            std::snprintf(lab_a, sizeof lab_a, "0-ulp multi-slice fmm_accelerations (grid_rot=%d)", grot);
            check(lab_a, bad_a == 0, (double)bad_a, 0.0);

            // 9b. fmm_accelerations_and_gradient with 2-phase MPI allgather simulation via sync_pass1_acc:
            //     Rank r evaluates Pass 1 on slice r -> sync_pass1_acc gathers all slices -> Pass 2 evaluates grad on slice r!
            Kokkos::View<double*> gax_ref("gax_ref", tot), gay_ref("gay_ref", tot), gaz_ref("gaz_ref", tot);
            Kokkos::View<double*> ggx_ref("ggx_ref", tot), ggy_ref("ggy_ref", tot), ggz_ref("ggz_ref", tot);
            fmm_accelerations_and_gradient(xs, ys, zs, ms, sids, pad, Ns, prm, 0.25,
                                           gax_ref, gay_ref, gaz_ref, ggx_ref, ggy_ref, ggz_ref, -1);

            // Simulate Pass-1 collective buffer across all 5 ranks first (deterministic replicated state)
            Kokkos::View<double*> pass1_ax("p1_ax", tot), pass1_ay("p1_ay", tot), pass1_az("p1_az", tot);
            for (int r = 0; r < 5; r++) {
                fmm_accelerations(xs, ys, zs, ms, sids, pad, Ns, prm,
                                  pass1_ax, pass1_ay, pass1_az, nullptr, slice_i0[r], slice_n[r]);
            }
            Kokkos::View<double*> gax_sl("gax_sl", tot), gay_sl("gay_sl", tot), gaz_sl("gaz_sl", tot);
            Kokkos::View<double*> ggx_sl("ggx_sl", tot), ggy_sl("ggy_sl", tot), ggz_sl("ggz_sl", tot);
            int sync_calls = 0;
            for (int r = 0; r < 5; r++) {
                Kokkos::View<double*> rx("rx", tot), ry("ry", tot), rz("rz", tot);
                Kokkos::View<double*> rgx("rgx", tot), rgy("rgy", tot), rgz("rgz", tot);
                Kokkos::deep_copy(rx, -1e9); Kokkos::deep_copy(ry, -1e9); Kokkos::deep_copy(rz, -1e9);
                Kokkos::deep_copy(rgx, 7e7); Kokkos::deep_copy(rgy, -7e7); Kokkos::deep_copy(rgz, 3e7);
                auto sync_cb = [&]() {
                    sync_calls++;
                    // Verify this rank's own slice in rx..rz already equals pass1_ax..az BEFORE overwriting other slices!
                    if (slice_n[r] > 0) {
                        const int self_bad = bit_diff_count(rx, pass1_ax, slice_i0[r], slice_n[r]) +
                                             bit_diff_count(ry, pass1_ay, slice_i0[r], slice_n[r]) +
                                             bit_diff_count(rz, pass1_az, slice_i0[r], slice_n[r]);
                        if (self_bad > 0) fails++;
                    }
                    const auto full_rng = Kokkos::make_pair(pad, pad + Ns);
                    Kokkos::deep_copy(Kokkos::subview(rx, full_rng), Kokkos::subview(pass1_ax, full_rng));
                    Kokkos::deep_copy(Kokkos::subview(ry, full_rng), Kokkos::subview(pass1_ay, full_rng));
                    Kokkos::deep_copy(Kokkos::subview(rz, full_rng), Kokkos::subview(pass1_az, full_rng));
                };
                fmm_accelerations_and_gradient(xs, ys, zs, ms, sids, pad, Ns, prm, 0.25,
                                               rx, ry, rz, rgx, rgy, rgz, -1, nullptr,
                                               {}, {}, {}, slice_i0[r], slice_n[r], sync_cb);
                // Verify rgx..rgz outside [slice_i0[r], slice_i0[r]+slice_n[r]) stayed untouched!
                auto hrgx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rgx);
                const double g_sentinel = 7e7;
                for (int q = 0; q < tot; q++) {
                    if (q < slice_i0[r] || q >= slice_i0[r] + slice_n[r]) {
                        if (std::memcmp(&hrgx(q), &g_sentinel, sizeof(double)) != 0) fails++;
                    }
                }
                if (slice_n[r] > 0) {
                    const auto rng_pair = Kokkos::make_pair(slice_i0[r], slice_i0[r] + slice_n[r]);
                    Kokkos::deep_copy(Kokkos::subview(gax_sl, rng_pair), Kokkos::subview(rx, rng_pair));
                    Kokkos::deep_copy(Kokkos::subview(gay_sl, rng_pair), Kokkos::subview(ry, rng_pair));
                    Kokkos::deep_copy(Kokkos::subview(gaz_sl, rng_pair), Kokkos::subview(rz, rng_pair));
                    Kokkos::deep_copy(Kokkos::subview(ggx_sl, rng_pair), Kokkos::subview(rgx, rng_pair));
                    Kokkos::deep_copy(Kokkos::subview(ggy_sl, rng_pair), Kokkos::subview(rgy, rng_pair));
                    Kokkos::deep_copy(Kokkos::subview(ggz_sl, rng_pair), Kokkos::subview(rgz, rng_pair));
                }
            }
            const int bad_ga = bit_diff_count(gax_ref, gax_sl, pad, Ns) +
                               bit_diff_count(gay_ref, gay_sl, pad, Ns) +
                               bit_diff_count(gaz_ref, gaz_sl, pad, Ns);
            const int bad_gg = bit_diff_count(ggx_ref, ggx_sl, pad, Ns) +
                               bit_diff_count(ggy_ref, ggy_sl, pad, Ns) +
                               bit_diff_count(ggz_ref, ggz_sl, pad, Ns);
            char lab_g[96];
            std::snprintf(lab_g, sizeof lab_g, "0-ulp multi-slice fmm_acc_and_grad (grid_rot=%d, sync=%d)", grot, sync_calls);
            check(lab_g, bad_ga == 0 && bad_gg == 0 && sync_calls == 5, (double)(bad_ga + bad_gg), 0.0);
        }

        // 9c. dtt::min_pair_dt 0-ulp multi-slice parity (R = 3 disjoint slices vs full [pad, pad + Ns))
        {
            using Exec = Kokkos::DefaultExecutionSpace;
            dtt::PointTree<Exec> Tpos, Tvel;
            Tpos.build(pad, Ns, xs.data(), ys.data(), zs.data(), vxs.data(), vys.data(), vzs.data(), ms.data(), false, true);
            Tvel.build(pad, Ns, xs.data(), ys.data(), zs.data(), vxs.data(), vys.data(), vzs.data(), ms.data(), true, false);
            dtt::DtParams dprm{1.0, 0.0, 0.2, 0.2, 30.0, nullptr, nullptr};
            Kokkos::View<double*> dt_ref("dt_ref", tot), dt_sl("dt_sl", tot);
            Kokkos::deep_copy(dt_ref, -1.0);
            Kokkos::deep_copy(dt_sl, -2.0);
            dtt::min_pair_dt(Tpos, Tvel, pad, Ns, xs.data(), ys.data(), zs.data(),
                             vxs.data(), vys.data(), vzs.data(), ms.data(), sids.data(), dt_ref.data(), dprm);
            Kokkos::fence();
            const int ds0[3] = {pad, pad + 61, pad + 129};
            const int dsn[3] = {61,  68,       Ns - 129};
            for (int r = 0; r < 3; r++) {
                dtt::min_pair_dt(Tpos, Tvel, ds0[r], dsn[r], xs.data(), ys.data(), zs.data(),
                                 vxs.data(), vys.data(), vzs.data(), ms.data(), sids.data(), dt_sl.data(), dprm);
            }
            Kokkos::fence();
            const int bad_dt = bit_diff_count(dt_ref, dt_sl, pad, Ns);
            check("0-ulp multi-slice dtt::min_pair_dt (R=3 vs full)", bad_dt == 0, (double)bad_dt, 0.0);
        }

        // 10. cid-excluded inter-component FMM (HHS_CC): spanning components across cells + accumulate_ax + pre_ax gradient + 0-ulp multi-slice
        {
            std::mt19937_64 rng(20261205ULL);
            std::uniform_real_distribution<double> U(0.0, 1.0);
            const int Nc = 240;
            const int pad_c = 19, tot_c = pad_c + Nc + 11;
            Kokkos::View<double*> xc("xc", tot_c), yc("yc", tot_c), zc("zc", tot_c), mc("mc", tot_c);
            Kokkos::View<int*> sidc("sidc", tot_c), cidc("cidc", tot_c);
            Kokkos::View<double*> pre_ax("pre_ax", tot_c), pre_ay("pre_ay", tot_c), pre_az("pre_az", tot_c);
            Kokkos::View<double*> base_ax("base_ax", tot_c), base_ay("base_ay", tot_c), base_az("base_az", tot_c);
            auto hxc = Kokkos::create_mirror_view(xc), hyc = Kokkos::create_mirror_view(yc),
                 hzc = Kokkos::create_mirror_view(zc), hmc = Kokkos::create_mirror_view(mc);
            auto hsidc = Kokkos::create_mirror_view(sidc), hcidc = Kokkos::create_mirror_view(cidc);
            auto hpax = Kokkos::create_mirror_view(pre_ax), hpay = Kokkos::create_mirror_view(pre_ay), hpaz = Kokkos::create_mirror_view(pre_az);
            auto hbax = Kokkos::create_mirror_view(base_ax), hbay = Kokkos::create_mirror_view(base_ay), hbaz = Kokkos::create_mirror_view(base_az);
            for (int q = 0; q < tot_c; q++) {
                hxc(q) = 1e6; hyc(q) = -1e6; hzc(q) = 1e6; hmc(q) = 1e9;
                hsidc(q) = -1; hcidc(q) = -1;
                hpax(q) = 0.0; hpay(q) = 0.0; hpaz(q) = 0.0;
                hbax(q) = 0.0; hbay(q) = 0.0; hbaz(q) = 0.0;
            }
            // Place 6 components (each contiguous of size 40), including component 2 stretched across the whole box so
            // its [cmin_cid, cmax_cid] overlaps other cells and forces dual-tree MAC refinement down to P2P!
            const double cx_comp[6] = {-4.0,  4.0,  0.0, -3.5,  3.5,  0.0};
            const double cy_comp[6] = {-3.0,  3.0,  0.0,  3.5, -3.5,  4.5};
            const double cz_comp[6] = { 0.0,  0.0,  0.0, -2.5,  2.5, -4.5};
            for (int c = 0; c < 6; c++) {
                for (int k = 0; k < 40; k++) {
                    const int idx = pad_c + c * 40 + k;
                    const double spread = (c == 2) ? 4.2 : 0.25;
                    hxc(idx) = cx_comp[c] + spread * (2.0 * U(rng) - 1.0);
                    hyc(idx) = cy_comp[c] + spread * (2.0 * U(rng) - 1.0);
                    hzc(idx) = cz_comp[c] + spread * (2.0 * U(rng) - 1.0);
                    hmc(idx) = 0.2 + U(rng);
                    hcidc(idx) = c;
                    if (k < 4 && (k % 2 == 1)) hsidc(idx) = c * 10 + (k / 2);
                    else if (k < 4 && (k % 2 == 0)) hsidc(idx) = c * 10 + (k / 2);
                    hpax(idx) = 0.5 * (2.0 * U(rng) - 1.0);
                    hpay(idx) = 0.5 * (2.0 * U(rng) - 1.0);
                    hpaz(idx) = 0.5 * (2.0 * U(rng) - 1.0);
                    hbax(idx) = 1.3 * (2.0 * U(rng) - 1.0);
                    hbay(idx) = -0.9 * (2.0 * U(rng) - 1.0);
                    hbaz(idx) = 0.7 * (2.0 * U(rng) - 1.0);
                }
            }
            Kokkos::deep_copy(xc, hxc); Kokkos::deep_copy(yc, hyc); Kokkos::deep_copy(zc, hzc); Kokkos::deep_copy(mc, hmc);
            Kokkos::deep_copy(sidc, hsidc); Kokkos::deep_copy(cidc, hcidc);
            Kokkos::deep_copy(pre_ax, hpax); Kokkos::deep_copy(pre_ay, hpay); Kokkos::deep_copy(pre_az, hpaz);
            Kokkos::deep_copy(base_ax, hbax); Kokkos::deep_copy(base_ay, hbay); Kokkos::deep_copy(base_az, hbaz);

            // Direct exact cid + sid excluded reference acceleration and pre_ax-contracted gradient
            std::vector<double> dax(Nc, 0.0), day(Nc, 0.0), daz(Nc, 0.0);
            std::vector<double> dgx(Nc, 0.0), dgy(Nc, 0.0), dgz(Nc, 0.0);
            const double c_dt2 = 0.15;
            for (int a = 0; a < Nc; a++) {
                const int i = pad_c + a;
                for (int b = 0; b < Nc; b++) {
                    const int j = pad_c + b;
                    if (i == j) continue;
                    if (hcidc(i) >= 0 && hcidc(i) == hcidc(j)) continue;
                    if (hsidc(i) >= 0 && hsidc(i) == hsidc(j)) continue;
                    const double dx = hxc(j) - hxc(i), dy = hyc(j) - hyc(i), dz = hzc(j) - hzc(i);
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    const double inv_r = 1.0 / std::sqrt(r2), inv_r3 = inv_r / r2, inv_r5 = inv_r3 / r2;
                    dax[a] += hmc(j) * inv_r3 * dx;
                    day[a] += hmc(j) * inv_r3 * dy;
                    daz[a] += hmc(j) * inv_r3 * dz;
                    const double dvx = hpax(j) - hpax(i), dvy = hpay(j) - hpay(i), dvz = hpaz(j) - hpaz(i);
                    const double rdot = dx * dvx + dy * dvy + dz * dvz;
                    dgx[a] += c_dt2 * hmc(j) * (dvx * inv_r3 - 3.0 * rdot * dx * inv_r5);
                    dgy[a] += c_dt2 * hmc(j) * (dvy * inv_r3 - 3.0 * rdot * dy * inv_r5);
                    dgz[a] += c_dt2 * hmc(j) * (dvz * inv_r3 - 3.0 * rdot * dz * inv_r5);
                }
            }

            FmmParams prmc;
            prmc.p = 10; prmc.theta = 0.4; prmc.n_leaf = 16; prmc.G = 1.0;
            prmc.min_far_sep = 0.3;
            prmc.cid = cidc.data();
            prmc.accumulate_ax = true;
            Kokkos::View<double*> fax("fax", tot_c), fay("fay", tot_c), faz("faz", tot_c);
            Kokkos::deep_copy(fax, base_ax); Kokkos::deep_copy(fay, base_ay); Kokkos::deep_copy(faz, base_az);
            FmmStats st_c{};
            fmm_accelerations(xc, yc, zc, mc, sidc, pad_c, Nc, prmc, fax, fay, faz, &st_c);

            auto hfax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fax);
            auto hfay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fay);
            auto hfaz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), faz);
            double err2_a = 0.0, ref2_a = 0.0, px_c = 0.0, py_c = 0.0, pz_c = 0.0, m_tot_c = 0.0;
            for (int a = 0; a < Nc; a++) {
                const int i = pad_c + a;
                const double got_x = hfax(i) - hbax(i), got_y = hfay(i) - hbay(i), got_z = hfaz(i) - hbaz(i);
                const double ex = got_x - dax[a], ey = got_y - day[a], ez = got_z - daz[a];
                err2_a += ex * ex + ey * ey + ez * ez;
                ref2_a += dax[a] * dax[a] + day[a] * day[a] + daz[a] * daz[a];
                px_c += hmc(i) * got_x; py_c += hmc(i) * got_y; pz_c += hmc(i) * got_z;
                m_tot_c += hmc(i);
            }
            const double rms_cid_a = std::sqrt(err2_a / ref2_a);
            const double dP_cid_a = std::sqrt(px_c * px_c + py_c * py_c + pz_c * pz_c) / m_tot_c;
            check("cid-aware FMM acc + accumulate_ax rms (p=10, theta=0.4)", rms_cid_a < 2e-6 && st_c.n_m2l > 0, rms_cid_a, 2e-6);
            check("cid-aware FMM acc momentum |sum m_i a_i|/M", dP_cid_a < 1e-14, dP_cid_a, 1e-14);

            // Gradient contracted against pre_ax..az + 0-ulp multi-slice parity for both acc+accumulate_ax and grad
            FmmParams prmg = prmc;
            prmg.accumulate_ax = false;
            Kokkos::View<double*> sc_ax("sc_ax", tot_c), sc_ay("sc_ay", tot_c), sc_az("sc_az", tot_c);
            Kokkos::View<double*> fgx("fgx", tot_c), fgy("fgy", tot_c), fgz("fgz", tot_c);
            fmm_accelerations_and_gradient(xc, yc, zc, mc, sidc, pad_c, Nc, prmg, c_dt2,
                                           sc_ax, sc_ay, sc_az, fgx, fgy, fgz, -1, nullptr,
                                           pre_ax, pre_ay, pre_az);
            auto hfgx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fgx);
            auto hfgy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fgy);
            auto hfgz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fgz);
            double err2_g = 0.0, ref2_g = 0.0, gpx = 0.0, gpy = 0.0, gpz = 0.0;
            for (int a = 0; a < Nc; a++) {
                const int i = pad_c + a;
                const double ex = hfgx(i) - dgx[a], ey = hfgy(i) - dgy[a], ez = hfgz(i) - dgz[a];
                err2_g += ex * ex + ey * ey + ez * ez;
                ref2_g += dgx[a] * dgx[a] + dgy[a] * dgy[a] + dgz[a] * dgz[a];
                gpx += hmc(i) * hfgx(i); gpy += hmc(i) * hfgy(i); gpz += hmc(i) * hfgz(i);
            }
            const double rms_cid_g = std::sqrt(err2_g / ref2_g);
            const double dP_cid_g = std::sqrt(gpx * gpx + gpy * gpy + gpz * gpz) / m_tot_c;
            check("cid-aware FMM pre_ax grad rms (p=10, theta=0.4)", rms_cid_g < 1e-5, rms_cid_g, 1e-5);
            check("cid-aware FMM pre_ax grad momentum |sum m_i g_i|/M", dP_cid_g < 1e-14, dP_cid_g, 1e-14);

            // 0-ulp multi-slice parity (R = 4 slices) for cid-aware FMM accumulate_ax and pre_ax gradient
            Kokkos::View<double*> fax_sl("fax_sl", tot_c), fay_sl("fay_sl", tot_c), faz_sl("faz_sl", tot_c);
            Kokkos::View<double*> fgx_sl("fgx_sl", tot_c), fgy_sl("fgy_sl", tot_c), fgz_sl("fgz_sl", tot_c);
            Kokkos::deep_copy(fax_sl, base_ax); Kokkos::deep_copy(fay_sl, base_ay); Kokkos::deep_copy(faz_sl, base_az);
            const int cs0[4] = {pad_c, pad_c + 53, pad_c + 53, pad_c + 167};
            const int csn[4] = {53,    0,          114,        Nc - 167};
            for (int r = 0; r < 4; r++) {
                fmm_accelerations(xc, yc, zc, mc, sidc, pad_c, Nc, prmc,
                                  fax_sl, fay_sl, faz_sl, nullptr, cs0[r], csn[r]);
                Kokkos::View<double*> tmp_a1("ta1", tot_c), tmp_a2("ta2", tot_c), tmp_a3("ta3", tot_c);
                fmm_accelerations_and_gradient(xc, yc, zc, mc, sidc, pad_c, Nc, prmg, c_dt2,
                                               tmp_a1, tmp_a2, tmp_a3, fgx_sl, fgy_sl, fgz_sl, -1, nullptr,
                                               pre_ax, pre_ay, pre_az, cs0[r], csn[r]);
            }
            const int bad_cid_sl = bit_diff_count(fax, fax_sl, pad_c, Nc) +
                                   bit_diff_count(fay, fay_sl, pad_c, Nc) +
                                   bit_diff_count(faz, faz_sl, pad_c, Nc) +
                                   bit_diff_count(fgx, fgx_sl, pad_c, Nc) +
                                   bit_diff_count(fgy, fgy_sl, pad_c, Nc) +
                                   bit_diff_count(fgz, fgz_sl, pad_c, Nc);
            check("0-ulp multi-slice cid-aware FMM acc+grad", bad_cid_sl == 0, (double)bad_cid_sl, 0.0);
        }

        // 11. Conservative O(N) FMM potential (fmm_potential):
        //     - spectral convergence vs exact O(N^2) potential (Newtonian & cubic-spline softening)
        //     - central-difference Hamiltonian consistency: -d U_FMM / d x_i == m_i a_i^FMM
        //     - FMM_GRID_ROTATIONS = 2 frame invariance
        //     - 0-ulp multi-slice [sink_i0, sink_i0 + sink_n) parity
        {
            std::mt19937_64 rng(20261206ULL);
            std::uniform_real_distribution<double> U(0.0, 1.0);
            const int Np = 320, pad_p = 9, tot_p = pad_p + Np;
            Kokkos::View<double*> xp("xp", tot_p), yp("yp", tot_p), zp("zp", tot_p), mp("mp", tot_p);
            auto hxp = Kokkos::create_mirror_view(xp), hyp = Kokkos::create_mirror_view(yp),
                 hzp = Kokkos::create_mirror_view(zp), hmp = Kokkos::create_mirror_view(mp);
            for (int i = 0; i < tot_p; i++) { hxp(i) = -999.0; hyp(i) = 999.0; hzp(i) = -999.0; hmp(i) = 1e6; }
            for (int k = 0; k < Np; k++) {
                const int i = pad_p + k;
                const double r = 0.2 + 4.0 * U(rng);
                const double ct = 2.0 * U(rng) - 1.0, st = std::sqrt(1.0 - ct * ct), ph = 2.0 * M_PI * U(rng);
                hxp(i) = r * st * std::cos(ph);
                hyp(i) = r * st * std::sin(ph);
                hzp(i) = r * ct;
                hmp(i) = 0.3 + U(rng);
            }
            Kokkos::deep_copy(xp, hxp); Kokkos::deep_copy(yp, hyp); Kokkos::deep_copy(zp, hzp); Kokkos::deep_copy(mp, hmp);

            std::vector<double> ref_phi(Np, 0.0), ref_phi_sp(Np, 0.0);
            const double Gp = 1.7, eps_sp = 0.15, h_sp = 2.8 * eps_sp;
            const Softening soft_sp{1, 0.0, h_sp};
            double U_ref = 0.0, U_ref_sp = 0.0;
            for (int a = 0; a < Np; a++) {
                const int i = pad_p + a;
                for (int b = 0; b < Np; b++) {
                    if (a == b) continue;
                    const int j = pad_p + b;
                    const double dx = hxp(j) - hxp(i), dy = hyp(j) - hyp(i), dz = hzp(j) - hzp(i);
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    ref_phi[a] -= Gp * hmp(j) / std::sqrt(r2);
                    ref_phi_sp[a] -= Gp * hmp(j) * soft_sp.spline_w(r2);
                }
                U_ref += 0.5 * hmp(i) * ref_phi[a];
                U_ref_sp += 0.5 * hmp(i) * ref_phi_sp[a];
            }

            double prev_rms = 1.0;
            for (int p_ord : {4, 8, 12}) {
                FmmParams prmp;
                prmp.p = p_ord; prmp.theta = 0.4; prmp.n_leaf = 16; prmp.G = Gp;
                Kokkos::View<double*> phi("phi", tot_p);
                fmm_potential(xp, yp, zp, mp, pad_p, Np, prmp, phi);
                auto hphi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), phi);
                double e2 = 0.0, r2 = 0.0, U_got = 0.0;
                for (int a = 0; a < Np; a++) {
                    const double d = hphi(pad_p + a) - ref_phi[a];
                    e2 += d * d; r2 += ref_phi[a] * ref_phi[a];
                    U_got += 0.5 * hmp(pad_p + a) * hphi(pad_p + a);
                }
                const double rms = std::sqrt(e2 / r2);
                check("fmm_potential spectral decay in p", rms < 0.05 * prev_rms, rms, 0.05 * prev_rms);
                prev_rms = rms;
                if (p_ord == 12) {
                    const double rel_U = std::abs(U_got - U_ref) / std::abs(U_ref);
                    check("fmm_potential total energy rel err (p=12, theta=0.4)", rel_U < 1e-8, rel_U, 1e-8);
                }
            }

            // Spline-softened potential + grid_rotations = 2 + 0-ulp multi-slice parity + central-diff Hamiltonian check
            FmmParams prmsp;
            prmsp.p = 10; prmsp.theta = 0.4; prmsp.n_leaf = 16; prmsp.G = Gp; prmsp.kernel = 2; prmsp.eps = eps_sp;
            Kokkos::View<double*> phi_sp("phi_sp", tot_p), phi_sl("phi_sl", tot_p);
            fmm_potential(xp, yp, zp, mp, pad_p, Np, prmsp, phi_sp);
            const int ps0[4] = {pad_p, pad_p + 71, pad_p + 71, pad_p + 219};
            const int psn[4] = {71,    0,          148,        Np - 219};
            for (int r = 0; r < 4; r++) fmm_potential(xp, yp, zp, mp, pad_p, Np, prmsp, phi_sl, nullptr, ps0[r], psn[r]);
            const int bad_pot_sl = bit_diff_count(phi_sp, phi_sl, pad_p, Np);
            check("0-ulp multi-slice fmm_potential", bad_pot_sl == 0, (double)bad_pot_sl, 0.0);

            auto hphi_sp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), phi_sp);
            double U_sp_got = 0.0;
            for (int a = 0; a < Np; a++) U_sp_got += 0.5 * hmp(pad_p + a) * hphi_sp(pad_p + a);
            const double rel_U_sp = std::abs(U_sp_got - U_ref_sp) / std::abs(U_ref_sp);
            check("fmm_potential spline total energy rel err (p=10)", rel_U_sp < 1e-6, rel_U_sp, 1e-6);

            // Central-difference check at p = 5 on N = 64 (U_FMM ~ O(1) so fp64 subtraction has ~1e-11 precision,
            // while p = 5 truncation error ~1e-3 >> 1e-9, proving F_FMM == -grad U_FMM rather than F_exact!)
            const int Nfd = 64;
            Kokkos::View<double*> xfd, yfd, zfd, mfd;
            make_plummer(Nfd, 271828, xfd, yfd, zfd, mfd);
            auto hxfd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xfd);
            auto hmfd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mfd);
            FmmParams prm_fd;
            prm_fd.p = 5; prm_fd.theta = 0.45; prm_fd.n_leaf = 8; prm_fd.G = 1.0;
            Kokkos::View<int*> empty_sid;
            Kokkos::View<double*> fax_p("fax_p", Nfd), fay_p("fay_p", Nfd), faz_p("faz_p", Nfd);
            FmmStats st_fd0{};
            fmm_accelerations(xfd, yfd, zfd, mfd, empty_sid, 0, Nfd, prm_fd, fax_p, fay_p, faz_p, &st_fd0);
            auto hax_p = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fax_p);
            auto eval_U_fmm = [&](FmmStats* st_out) {
                Kokkos::View<double*> ph("ph", Nfd);
                fmm_potential(xfd, yfd, zfd, mfd, 0, Nfd, prm_fd, ph, st_out);
                auto hph = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ph);
                long double u = 0.0L;
                for (int a = 0; a < Nfd; a++) u += 0.5L * (long double)hmfd(a) * (long double)hph(a);
                return u;
            };
            const double eps_fd = 1e-5;
            double max_fd_err = 0.0;
            int checked_fd = 0;
            for (int probe = 0; probe < Nfd && checked_fd < 5; probe += 7) {
                const double x0 = hxfd(probe);
                FmmStats st_p{}, st_m{};
                hxfd(probe) = x0 + eps_fd; Kokkos::deep_copy(xfd, hxfd); const long double up = eval_U_fmm(&st_p);
                hxfd(probe) = x0 - eps_fd; Kokkos::deep_copy(xfd, hxfd); const long double um = eval_U_fmm(&st_m);
                hxfd(probe) = x0;          Kokkos::deep_copy(xfd, hxfd);
                if (st_p.n_m2l != st_fd0.n_m2l || st_m.n_m2l != st_fd0.n_m2l) continue;
                const double f_fd = (double)(-(up - um) / (2.0L * eps_fd));
                const double f_an = hmfd(probe) * hax_p(probe);
                max_fd_err = std::max(max_fd_err, std::abs(f_fd - f_an) / std::max(1e-30, std::abs(f_an)));
                checked_fd++;
            }
            check("fmm_potential exact conservative gradient (-dU_FMM/dx == m a_FMM)",
                  checked_fd >= 3 && max_fd_err < 1e-8 && st_fd0.n_m2l > 0, max_fd_err, 1e-8);

            // Rotated-grid plural potential check (grid_rotations = 2)
            FmmParams prm_rot = prm_fd;
            prm_rot.p = 8; prm_rot.grid_rotations = 2; prm_rot.seed = 42ULL;
            Kokkos::View<double*> phi_rot("phi_rot", tot_p), phi_rot_sl("phi_rot_sl", tot_p);
            fmm_potential(xp, yp, zp, mp, pad_p, Np, prm_rot, phi_rot);
            for (int r = 0; r < 4; r++) fmm_potential(xp, yp, zp, mp, pad_p, Np, prm_rot, phi_rot_sl, nullptr, ps0[r], psn[r]);
            const int bad_rot_sl = bit_diff_count(phi_rot, phi_rot_sl, pad_p, Np);
            check("0-ulp multi-slice rotated fmm_potential (M=2)", bad_rot_sl == 0, (double)bad_rot_sl, 0.0);
        }

        // 13. Mixed-order Pass-2 FSI gradient (prm.p_grad < prm.p):
        //     - Pass-1 accelerations stay 0-ulp bit-identical to p_grad = -1
        //     - Total Pass-2 gradient momentum |sum_i m_i g_i| == 0 to ~1e-15 (both self and cross_split!)
        //     - Accuracy matches direct O(N^2) FSI gradient to order-p_grad tolerance
        //     - 4th-order FSI integrator step error scales as h^5 locally / h^4 globally
        {
            const int Nm = 240;
            Kokkos::View<double*> xm, ym, zm, mm;
            make_plummer(Nm, 20261207ULL, xm, ym, zm, mm);
            Kokkos::View<int*> empty_sid;
            FmmParams p_full;
            p_full.p = 10; p_full.p_grad = -1; p_full.theta = 0.45; p_full.n_leaf = 16; p_full.min_far_sep = 0.05;
            p_full.kernel = 2; p_full.eps = 0.04;
            FmmParams p_mix = p_full;
            p_mix.p_grad = 5;
            FmmParams p_p5 = p_full;
            p_p5.p = 5; p_p5.p_grad = -1;

            Kokkos::View<double*> ax0("ax0", Nm), ay0("ay0", Nm), az0("az0", Nm);
            Kokkos::View<double*> gx0("gx0", Nm), gy0("gy0", Nm), gz0("gz0", Nm);
            Kokkos::View<double*> ax1("ax1", Nm), ay1("ay1", Nm), az1("az1", Nm);
            Kokkos::View<double*> gx1("gx1", Nm), gy1("gy1", Nm), gz1("gz1", Nm);
            Kokkos::View<double*> ax5("ax5", Nm), ay5("ay5", Nm), az5("az5", Nm);
            Kokkos::View<double*> gx5("gx5", Nm), gy5("gy5", Nm), gz5("gz5", Nm);
            FmmStats st0{}, st1{};
            fmm_accelerations_and_gradient(xm, ym, zm, mm, empty_sid, 0, Nm, p_full, 1.0, ax0, ay0, az0, gx0, gy0, gz0, -1, &st0);
            fmm_accelerations_and_gradient(xm, ym, zm, mm, empty_sid, 0, Nm, p_mix,  1.0, ax1, ay1, az1, gx1, gy1, gz1, -1, &st1);
            fmm_accelerations_and_gradient(xm, ym, zm, mm, empty_sid, 0, Nm, p_p5,   1.0, ax5, ay5, az5, gx5, gy5, gz5, -1);

            const int bad_a = bit_diff_count(ax0, ax1, 0, Nm) + bit_diff_count(ay0, ay1, 0, Nm) + bit_diff_count(az0, az1, 0, Nm);
            check("mixed-order (p=10,p_grad=5) self: 0-ulp Pass-1 accelerations", bad_a == 0, (double)bad_a, 0.0);
            const int bad_g5 = bit_diff_count(gx5, gx1, 0, Nm) + bit_diff_count(gy5, gy1, 0, Nm) + bit_diff_count(gz5, gz1, 0, Nm);
            check("mixed-order (p=10,p_grad=5) self: 0-ulp exact grad W^(5) match", bad_g5 == 0, (double)bad_g5, 0.0);

            // Partial sink slice [40, 150): must also produce 0-ulp exact grad W^(5) on the active slice
            Kokkos::View<double*> sax1("sax1", Nm), say1("say1", Nm), saz1("saz1", Nm);
            Kokkos::View<double*> sgx1("sgx1", Nm), sgy1("sgy1", Nm), sgz1("sgz1", Nm);
            fmm_accelerations_and_gradient(xm, ym, zm, mm, empty_sid, 0, Nm, p_mix, 1.0,
                                           sax1, say1, saz1, sgx1, sgy1, sgz1, -1, nullptr, {}, {}, {}, 40, 110);
            const int bad_slice_a = bit_diff_count(ax0, sax1, 40, 110) + bit_diff_count(ay0, say1, 40, 110) + bit_diff_count(az0, saz1, 40, 110);
            const int bad_slice_g = bit_diff_count(gx5, sgx1, 40, 110) + bit_diff_count(gy5, sgy1, 40, 110) + bit_diff_count(gz5, sgz1, 40, 110);
            check("mixed-order (p=10,p_grad=5) partial sink slice: 0-ulp acc & exact grad W^(5)",
                  bad_slice_a == 0 && bad_slice_g == 0, (double)(bad_slice_a + bad_slice_g), 0.0);

            auto hm_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mm);
            auto hgx0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gx0);
            auto hgy0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gy0);
            auto hgz0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gz0);
            auto hgx1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gx1);
            auto hgy1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gy1);
            auto hgz1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gz1);
            double px = 0.0, py = 0.0, pz = 0.0, ps = 0.0, dg2 = 0.0, g02 = 0.0;
            for (int i = 0; i < Nm; i++) {
                px += hm_h(i) * hgx1(i); py += hm_h(i) * hgy1(i); pz += hm_h(i) * hgz1(i);
                ps += hm_h(i) * std::hypot(hgx1(i), std::hypot(hgy1(i), hgz1(i)));
                dg2 += std::pow(hgx1(i) - hgx0(i), 2) + std::pow(hgy1(i) - hgy0(i), 2) + std::pow(hgz1(i) - hgz0(i), 2);
                g02 += hgx0(i) * hgx0(i) + hgy0(i) * hgy0(i) + hgz0(i) * hgz0(i);
            }
            const double dPg_self = std::hypot(px, std::hypot(py, pz)) / std::max(1e-30, ps);
            const double rel_g_self = std::sqrt(dg2 / std::max(1e-30, g02));
            check("mixed-order (p=10,p_grad=5) self: exact momentum |sum m g| <= 1e-14",
                  st1.n_m2l > 0 && dPg_self <= 1e-14, dPg_self, 1e-14);
            check("mixed-order (p=10,p_grad=5) self: rel L2 grad diff vs p=10 in (0, 2e-3]",
                  rel_g_self > 0.0 && rel_g_self <= 2e-3, rel_g_self, 2e-3);

            // Bipartite cross_split mode with mixed-order p_grad = 5 < p = 10
            FmmParams px_full = p_full; px_full.cross_split = 150;
            FmmParams px_mix  = p_mix;  px_mix.cross_split  = 150;
            FmmParams px_p5   = p_p5;   px_p5.cross_split   = 150;
            Kokkos::View<double*> cax0("cax0", Nm), cay0("cay0", Nm), caz0("caz0", Nm);
            Kokkos::View<double*> cgx0("cgx0", Nm), cgy0("cgy0", Nm), cgz0("cgz0", Nm);
            Kokkos::View<double*> cax1("cax1", Nm), cay1("cay1", Nm), caz1("caz1", Nm);
            Kokkos::View<double*> cgx1("cgx1", Nm), cgy1("cgy1", Nm), cgz1("cgz1", Nm);
            Kokkos::View<double*> cax5("cax5", Nm), cay5("cay5", Nm), caz5("caz5", Nm);
            Kokkos::View<double*> cgx5("cgx5", Nm), cgy5("cgy5", Nm), cgz5("cgz5", Nm);
            fmm_accelerations_and_gradient(xm, ym, zm, mm, empty_sid, 0, Nm, px_full, 1.0, cax0, cay0, caz0, cgx0, cgy0, cgz0);
            fmm_accelerations_and_gradient(xm, ym, zm, mm, empty_sid, 0, Nm, px_mix,  1.0, cax1, cay1, caz1, cgx1, cgy1, cgz1);
            fmm_accelerations_and_gradient(xm, ym, zm, mm, empty_sid, 0, Nm, px_p5,   1.0, cax5, cay5, caz5, cgx5, cgy5, cgz5);
            const int bad_ca = bit_diff_count(cax0, cax1, 0, Nm) + bit_diff_count(cay0, cay1, 0, Nm) + bit_diff_count(caz0, caz1, 0, Nm);
            check("mixed-order (p=10,p_grad=5) cross_split: 0-ulp Pass-1 accelerations", bad_ca == 0, (double)bad_ca, 0.0);
            const int bad_cg5 = bit_diff_count(cgx5, cgx1, 0, Nm) + bit_diff_count(cgy5, cgy1, 0, Nm) + bit_diff_count(cgz5, cgz1, 0, Nm);
            check("mixed-order (p=10,p_grad=5) cross_split: 0-ulp exact grad W^(5) match", bad_cg5 == 0, (double)bad_cg5, 0.0);
            auto hcgx0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cgx0);
            auto hcgy0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cgy0);
            auto hcgz0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cgz0);
            auto hcgx1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cgx1);
            auto hcgy1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cgy1);
            auto hcgz1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cgz1);
            double cpx = 0.0, cpy = 0.0, cpz = 0.0, cps = 0.0, cdg2 = 0.0, cg02 = 0.0;
            for (int i = 0; i < Nm; i++) {
                cpx += hm_h(i) * hcgx1(i); cpy += hm_h(i) * hcgy1(i); cpz += hm_h(i) * hcgz1(i);
                cps += hm_h(i) * std::hypot(hcgx1(i), std::hypot(hcgy1(i), hcgz1(i)));
                cdg2 += std::pow(hcgx1(i) - hcgx0(i), 2) + std::pow(hcgy1(i) - hcgy0(i), 2) + std::pow(hcgz1(i) - hcgz0(i), 2);
                cg02 += hcgx0(i) * hcgx0(i) + hcgy0(i) * hcgy0(i) + hcgz0(i) * hcgz0(i);
            }
            const double dPg_cross = std::hypot(cpx, std::hypot(cpy, cpz)) / std::max(1e-30, cps);
            const double rel_g_cross = std::sqrt(cdg2 / std::max(1e-30, cg02));
            check("mixed-order (p=10,p_grad=5) cross_split: exact momentum |sum m g| <= 1e-14",
                  dPg_cross <= 1e-14, dPg_cross, 1e-14);
            check("mixed-order (p=10,p_grad=5) cross_split: rel L2 grad diff vs p=10 <= 3e-3",
                  rel_g_cross > 0.0 && rel_g_cross <= 3e-3, rel_g_cross, 3e-3);

            // Central-difference Jacobian symmetry of m_i g_i(x) at mixed order (p=8, p_grad=4) in self & cross_split:
            // fails at ~1.3e-4 if Pass 2 contracts the order-p_grad Jacobian with Pass 1's a^(p), passes at ~3e-8 with a^(p_grad).
            const int Ns = 48;
            Kokkos::View<double*> xs("xs", Ns), ys("ys", Ns), zs("zs", Ns), ms("ms", Ns);
            Kokkos::View<double*> axs("axs", Ns), ays("ays", Ns), azs("azs", Ns), gxs("gxs", Ns), gys("gys", Ns), gzs("gzs", Ns);
            auto hxs = Kokkos::create_mirror_view(xs), hys = Kokkos::create_mirror_view(ys),
                 hzs = Kokkos::create_mirror_view(zs), hms = Kokkos::create_mirror_view(ms);
            std::mt19937_64 srng(7);
            std::uniform_real_distribution<double> sU(-1.0, 1.0);
            for (int i = 0; i < Ns; i++) {
                hxs(i) = sU(srng); hys(i) = sU(srng); hzs(i) = sU(srng); hms(i) = (1.5 + sU(srng)) / Ns;
            }
            Kokkos::deep_copy(xs, hxs); Kokkos::deep_copy(ys, hys); Kokkos::deep_copy(zs, hzs); Kokkos::deep_copy(ms, hms);
            for (int csplit : {-1, 24}) {
                FmmParams sprm;
                sprm.p = 8; sprm.p_grad = 4; sprm.theta = 0.5; sprm.n_leaf = 4; sprm.G = 1.0; sprm.cross_split = csplit;
                FmmStats sst{};
                auto eval_field = [&](std::vector<double>& out) {
                    fmm_accelerations_and_gradient(xs, ys, zs, ms, empty_sid, 0, Ns, sprm, 1.0, axs, ays, azs, gxs, gys, gzs, -1, &sst);
                    auto hgxs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gxs);
                    auto hgys = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gys);
                    auto hgzs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gzs);
                    out.resize(3 * Ns);
                    for (int i = 0; i < Ns; i++) {
                        out[3 * i] = hms(i) * hgxs(i);
                        out[3 * i + 1] = hms(i) * hgys(i);
                        out[3 * i + 2] = hms(i) * hgzs(i);
                    }
                };
                std::vector<double> f0; eval_field(f0);
                const long long m2l0 = sst.n_m2l, p2p0 = sst.n_p2p_pairs;
                bool lists_changed = false;
                const int nd = 3 * Ns;
                const double eps_fd = 1e-5;
                std::vector<double> J(nd * nd), fp, fm;
                for (int c = 0; c < nd; c++) {
                    auto& hv = (c % 3 == 0) ? hxs : (c % 3 == 1) ? hys : hzs;
                    auto& dv = (c % 3 == 0) ? xs  : (c % 3 == 1) ? ys  : zs;
                    const int j = c / 3;
                    const double sv = hv(j);
                    hv(j) = sv + eps_fd; Kokkos::deep_copy(dv, hv); eval_field(fp);
                    lists_changed |= (sst.n_m2l != m2l0 || sst.n_p2p_pairs != p2p0);
                    hv(j) = sv - eps_fd; Kokkos::deep_copy(dv, hv); eval_field(fm);
                    lists_changed |= (sst.n_m2l != m2l0 || sst.n_p2p_pairs != p2p0);
                    hv(j) = sv; Kokkos::deep_copy(dv, hv);
                    for (int r = 0; r < nd; r++) J[r * nd + c] = (fp[r] - fm[r]) / (2.0 * eps_fd);
                }
                double asym2 = 0.0, tot2 = 0.0;
                for (int r = 0; r < nd; r++)
                    for (int c = 0; c < nd; c++) {
                        asym2 += std::pow(J[r * nd + c] - J[c * nd + r], 2);
                        tot2 += J[r * nd + c] * J[r * nd + c];
                    }
                const double rel_asym = std::sqrt(asym2 / std::max(1e-30, tot2));
                check(csplit < 0 ? "mixed-order (p=8,p_grad=4) self Jacobian symmetry ||J-J^T||/||J|| < 1e-6"
                                 : "mixed-order (p=8,p_grad=4) cross_split Jacobian symmetry ||J-J^T||/||J|| < 1e-6",
                      !lists_changed && m2l0 > 0 && rel_asym < 1e-6, rel_asym, 1e-6);
            }
        }

        // Exact FMM-jerk verification (Pass-2B dipole/Hessian operator): spectral convergence vs exact O(N^2) jerk,
        // exact momentum conservation |sum m_i j_i| <= 1e-14, and 0-ULP parity with fmm_accelerations_and_gradient
        // plus 0-ULP multi-slice parity.
        {
            const int Nj = 2048;
            Kokkos::View<double*> xj, yj, zj, mj;
            make_plummer(Nj, 777, xj, yj, zj, mj);
            Kokkos::View<double*> vxj("vxj", Nj), vyj("vyj", Nj), vzj("vzj", Nj);
            Kokkos::View<int*> sidj("sidj", Nj);
            auto hxj = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), xj);
            auto hyj = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), yj);
            auto hzj = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), zj);
            auto hmj = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mj);
            auto hvxj = Kokkos::create_mirror_view(vxj), hvyj = Kokkos::create_mirror_view(vyj),
                 hvzj = Kokkos::create_mirror_view(vzj);
            auto hsidj = Kokkos::create_mirror_view(sidj);
            std::mt19937_64 vrng(888);
            std::normal_distribution<double> N01(0.0, 1.0);
            for (int i = 0; i < Nj; i++) {
                hvxj(i) = N01(vrng); hvyj(i) = N01(vrng); hvzj(i) = N01(vrng);
                hsidj(i) = (i < 200) ? (i / 2) : -1;
            }
            for (int k = 0; k < 100; k++) {
                hxj(2 * k + 1) = hxj(2 * k) + 2e-3;
                hyj(2 * k + 1) = hyj(2 * k) - 1e-3;
                hzj(2 * k + 1) = hzj(2 * k) + 5e-4;
            }
            Kokkos::deep_copy(xj, hxj); Kokkos::deep_copy(yj, hyj); Kokkos::deep_copy(zj, hzj);
            Kokkos::deep_copy(vxj, hvxj); Kokkos::deep_copy(vyj, hvyj); Kokkos::deep_copy(vzj, hvzj);
            Kokkos::deep_copy(sidj, hsidj);

            // Exact O(N^2) Newtonian jerk reference with subsystem exclusion
            std::vector<double> ref_jx(Nj, 0.0), ref_jy(Nj, 0.0), ref_jz(Nj, 0.0);
            for (int i = 0; i < Nj; i++) {
                double sx = 0.0, sy = 0.0, sz = 0.0;
                const int si = hsidj(i);
                for (int j = 0; j < Nj; j++) {
                    if (j == i || (si >= 0 && hsidj(j) == si)) continue;
                    const double dx = hxj(j) - hxj(i), dy = hyj(j) - hyj(i), dz = hzj(j) - hzj(i);
                    const double dvx = hvxj(j) - hvxj(i), dvy = hvyj(j) - hvyj(i), dvz = hvzj(j) - hvzj(i);
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    const double ir = 1.0 / std::sqrt(r2);
                    const double ir3 = ir / r2;
                    const double rv_r2 = 3.0 * (dx * dvx + dy * dvy + dz * dvz) / r2;
                    const double gm = hmj(j) * ir3;
                    sx += gm * (dvx - rv_r2 * dx);
                    sy += gm * (dvy - rv_r2 * dy);
                    sz += gm * (dvz - rv_r2 * dz);
                }
                ref_jx[i] = sx; ref_jy[i] = sy; ref_jz[i] = sz;
            }

            Kokkos::View<double*> axj("axj", Nj), ayj("ayj", Nj), azj("azj", Nj);
            Kokkos::View<double*> gxj("gxj", Nj), gyj("gyj", Nj), gzj("gzj", Nj);
            Kokkos::View<double*> jxj("jxj", Nj), jyj("jyj", Nj), jzj("jzj", Nj);
            double prev_err = 1e30;
            const int ps[4] = {3, 6, 8, 12};
            double err_p8 = 1e30, err_p12 = 1e30, dPj_p8 = 1e30;
            for (int pi = 0; pi < 4; pi++) {
                FmmParams jprm;
                jprm.p = ps[pi]; jprm.theta = 0.5; jprm.n_leaf = 32; jprm.G = 1.0; jprm.min_far_sep = 0.1;
                fmm_accelerations_grad_and_jerk(xj, yj, zj, mj, sidj, vxj, vyj, vzj, 0, Nj, jprm, 0.25,
                                                axj, ayj, azj, gxj, gyj, gzj, jxj, jyj, jzj);
                auto hjx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jxj);
                auto hjy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jyj);
                auto hjz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jzj);
                double e2 = 0.0, r2 = 0.0, px = 0.0, py = 0.0, pz = 0.0, ps_sum = 0.0;
                for (int i = 0; i < Nj; i++) {
                    const double ex = hjx(i) - ref_jx[i], ey = hjy(i) - ref_jy[i], ez = hjz(i) - ref_jz[i];
                    e2 += ex * ex + ey * ey + ez * ez;
                    r2 += ref_jx[i] * ref_jx[i] + ref_jy[i] * ref_jy[i] + ref_jz[i] * ref_jz[i];
                    px += hmj(i) * hjx(i); py += hmj(i) * hjy(i); pz += hmj(i) * hjz(i);
                    ps_sum += hmj(i) * std::hypot(hjx(i), std::hypot(hjy(i), hjz(i)));
                }
                const double rel_l2 = std::sqrt(e2 / std::max(1e-30, r2));
                const double dPj = std::hypot(px, std::hypot(py, pz)) / std::max(1e-30, ps_sum);
                char msg[128];
                std::snprintf(msg, sizeof(msg), "fmm-jerk p=%d spectral decay vs previous order", ps[pi]);
                check(msg, rel_l2 < prev_err, rel_l2, prev_err);
                prev_err = rel_l2;
                if (ps[pi] == 8) { err_p8 = rel_l2; dPj_p8 = dPj; }
                if (ps[pi] == 12) err_p12 = rel_l2;
            }
            check("fmm-jerk p=8 theta=0.5 rel L2 error vs exact N^2 <= 3e-5", err_p8 <= 3e-5, err_p8, 3e-5);
            check("fmm-jerk p=12 theta=0.5 rel L2 error vs exact N^2 <= 3e-6", err_p12 <= 3e-6, err_p12, 3e-6);
            check("fmm-jerk p=8 exact momentum |sum m j| <= 1e-14", dPj_p8 <= 1e-14, dPj_p8, 1e-14);
            {
                FmmParams tprm;
                tprm.p = 8; tprm.theta = 0.3; tprm.n_leaf = 32; tprm.G = 1.0; tprm.min_far_sep = 0.1;
                fmm_accelerations_grad_and_jerk(xj, yj, zj, mj, sidj, vxj, vyj, vzj, 0, Nj, tprm, 0.25,
                                                axj, ayj, azj, gxj, gyj, gzj, jxj, jyj, jzj);
                auto hjx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jxj);
                auto hjy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jyj);
                auto hjz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jzj);
                double e2 = 0.0, r2 = 0.0;
                for (int i = 0; i < Nj; i++) {
                    const double ex = hjx(i) - ref_jx[i], ey = hjy(i) - ref_jy[i], ez = hjz(i) - ref_jz[i];
                    e2 += ex * ex + ey * ey + ez * ez;
                    r2 += ref_jx[i] * ref_jx[i] + ref_jy[i] * ref_jy[i] + ref_jz[i] * ref_jz[i];
                }
                const double rel_t03 = std::sqrt(e2 / std::max(1e-30, r2));
                check("fmm-jerk p=8 theta=0.3 rel L2 error vs exact N^2 <= 5e-7", rel_t03 <= 5e-7, rel_t03, 5e-7);
            }

            // 0-ULP multi-slice parity & empty-grad path parity at p=8
            FmmParams jprm;
            jprm.p = 8; jprm.theta = 0.5; jprm.n_leaf = 32; jprm.G = 1.0; jprm.min_far_sep = 0.1;
            fmm_accelerations_grad_and_jerk(xj, yj, zj, mj, sidj, vxj, vyj, vzj, 0, Nj, jprm, 0.25,
                                            axj, ayj, azj, gxj, gyj, gzj, jxj, jyj, jzj);
            Kokkos::View<double*> ax2("ax2", Nj), ay2("ay2", Nj), az2("az2", Nj);
            Kokkos::View<double*> gx2("gx2", Nj), gy2("gy2", Nj), gz2("gz2", Nj);
            Kokkos::View<double*> jx2("jx2", Nj), jy2("jy2", Nj), jz2("jz2", Nj);
            const int mid = Nj / 2;
            fmm_accelerations_grad_and_jerk(xj, yj, zj, mj, sidj, vxj, vyj, vzj, 0, Nj, jprm, 0.25,
                                            ax2, ay2, az2, gx2, gy2, gz2, jx2, jy2, jz2, nullptr, 0, mid,
                                            [&]() {
                                                // copy complete Pass-1 ax from single-shot ref for exact parity test
                                                Kokkos::deep_copy(ax2, axj); Kokkos::deep_copy(ay2, ayj); Kokkos::deep_copy(az2, azj);
                                            });
            fmm_accelerations_grad_and_jerk(xj, yj, zj, mj, sidj, vxj, vyj, vzj, 0, Nj, jprm, 0.25,
                                            ax2, ay2, az2, gx2, gy2, gz2, jx2, jy2, jz2, nullptr, mid, Nj - mid,
                                            [&]() {
                                                Kokkos::deep_copy(ax2, axj); Kokkos::deep_copy(ay2, ayj); Kokkos::deep_copy(az2, azj);
                                            });
            auto hjx1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jxj);
            auto hjy1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jyj);
            auto hjz1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jzj);
            auto hjx2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jx2);
            auto hjy2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jy2);
            auto hjz2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jz2);
            auto hgx1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gxj);
            auto hgx2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gx2);
            int bad_slice = 0;
            for (int i = 0; i < Nj; i++) {
                if (std::memcmp(&hjx1(i), &hjx2(i), sizeof(double)) != 0 ||
                    std::memcmp(&hjy1(i), &hjy2(i), sizeof(double)) != 0 ||
                    std::memcmp(&hjz1(i), &hjz2(i), sizeof(double)) != 0 ||
                    std::memcmp(&hgx1(i), &hgx2(i), sizeof(double)) != 0) bad_slice++;
            }
            check("fmm-jerk multi-slice 0-ULP parity (grad + jerk)", bad_slice == 0, (double)bad_slice, 0.0);

            // Empty-grad (accel + jerk only) 0-ULP parity with full (accel + grad + jerk)
            Kokkos::View<double*> empty_g;
            fmm_accelerations_grad_and_jerk(xj, yj, zj, mj, sidj, vxj, vyj, vzj, 0, Nj, jprm, 0.0,
                                            ax2, ay2, az2, empty_g, empty_g, empty_g, jx2, jy2, jz2);
            hjx2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jx2);
            hjy2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jy2);
            hjz2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), jz2);
            int bad_ng = 0;
            for (int i = 0; i < Nj; i++) {
                if (std::memcmp(&hjx1(i), &hjx2(i), sizeof(double)) != 0 ||
                    std::memcmp(&hjy1(i), &hjy2(i), sizeof(double)) != 0 ||
                    std::memcmp(&hjz1(i), &hjz2(i), sizeof(double)) != 0) bad_ng++;
            }
            check("fmm-jerk empty-grad vs full-grad 0-ULP jerk parity", bad_ng == 0, (double)bad_ng, 0.0);
        }
    }

    fmm_release();
    std::printf("%s (%d failed checks)\n", fails ? "FAILED" : "PASSED", fails);
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    int rc = 0;
    {
        if (argc == 1) {
            rc = run_unit_suite();
        } else if (argc < 4) {
            std::printf("usage: %s [N p theta [n_leaf] [kernel] [eps] [n_sample]]\n", argv[0]);
            rc = 1;
        } else {
            const int N = std::atoi(argv[1]);
            FmmParams prm;
            prm.p = std::atoi(argv[2]);
            prm.theta = std::atof(argv[3]);
            prm.n_leaf = argc > 4 ? std::atoi(argv[4]) : 64;
            prm.kernel = argc > 5 ? std::atoi(argv[5]) : 0;
            prm.eps = argc > 6 ? std::atof(argv[6]) : 0.0;
            const int n_sample = argc > 7 ? std::atoi(argv[7]) : 1000;
            Kokkos::View<double*> x, y, z, m;
            std::mt19937_64 rng(1);
            std::uniform_real_distribution<double> U(0.0, 1.0);
            x = Kokkos::View<double*>("x", N);
            y = Kokkos::View<double*>("y", N);
            z = Kokkos::View<double*>("z", N);
            m = Kokkos::View<double*>("m", N);
            auto hx = Kokkos::create_mirror_view(x), hy = Kokkos::create_mirror_view(y),
                 hz = Kokkos::create_mirror_view(z), hm = Kokkos::create_mirror_view(m);
            for (int i = 0; i < N; i++) {
                double r;
                do { r = 1.0 / std::sqrt(std::pow(std::max(U(rng), 1e-12), -2.0 / 3.0) - 1.0); } while (!(r <= 50.0));
                double ct = 2 * U(rng) - 1, ph = 2 * M_PI * U(rng), st = std::sqrt(1 - ct * ct);
                hx(i) = r * st * std::cos(ph); hy(i) = r * st * std::sin(ph); hz(i) = r * ct; hm(i) = 1.0 / N;
            }
            Kokkos::deep_copy(x, hx); Kokkos::deep_copy(y, hy); Kokkos::deep_copy(z, hz); Kokkos::deep_copy(m, hm);
            Kokkos::View<int*> nosid;
            const FmmMetrics r = evaluate_fmm(x, y, z, m, nosid, prm, n_sample, false);
            std::printf("FMM N=%d p=%d theta=%.2f leaf=%d | err rms=%.2e median=%.2e max=%.2e | dP=%.1e torque=%.1e (direct %.1e) | fmm %.3f s "
                        "(tree %.3f up %.3f lists %.3f m2l %.3f p2p %.3f down %.3f; cells %d leaves %d m2l %lld) | direct %.3f s\n",
                        N, prm.p, prm.theta, prm.n_leaf, r.rms, r.median, r.max_err, r.dP, r.torque, r.direct_torque,
                        r.t_fmm, r.st.t_tree, r.st.t_up, r.st.t_lists, r.st.t_m2l, r.st.t_p2p, r.st.t_down,
                        r.st.n_cells, r.st.n_leaves, r.st.n_m2l, r.t_dir);
            fmm_release();
        }
    }
    Kokkos::finalize();
    return rc;
}
