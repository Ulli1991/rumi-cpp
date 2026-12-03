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
            check("p=6, theta=0.3: rms relative force error <= 5e-6", r.rms <= 5e-6, r.rms, 5e-6);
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
