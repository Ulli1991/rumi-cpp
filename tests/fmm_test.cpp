// FMM check: Plummer sphere, FMM accelerations against direct summation (same kernel), momentum, timings
// against the direct GPU kernel (run_n2).
// - With arguments: benchmark mode `fmm-test N p theta [n_leaf] [kernel 0|2] [eps] [n_sample]`
// - Without arguments (CTest `fmm_unit`): asserting unit suite checking convergence with multipole order p,
//   opening angle theta, momentum conservation to round-off, cubic-spline near-field softening, and subsystem exclusion.
#include "fmm.h"
#include "n2_kernels.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
                do { r = 1.0 / std::sqrt(std::pow(U(rng), -2.0 / 3.0) - 1.0); } while (r > 50.0);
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
