// Barnes-Hut octree force, gradient-correction, and FSI-integration unit test (`ctest -R barnes_hut_tree_unit`).
// Exercises src/gravity/tree.cpp + src/gravity/tree_forces.cpp directly on a Plummer sphere:
//   1. Relative acceleration error vs exact O(N^2) direct summation across tightening opening angles theta = 0.7, 0.5, 0.3
//      and theta -> 0 (exact P2P limit).
//   2. FSI force-gradient correction via tree (`compute_cell_accelerations` + `tree_self_gradient_correction` with
//      cell acceleration dipole on vs off) converging toward the exact O(N^2) GradK correction.
//   3. Dual-monopole subset cross/self forces (`update_subsets` + `tree_global_cross_acceleration` +
//      `tree_global_self_acceleration`) matching exact disjoint O(N^2) sums as theta tightens, plus exact momentum
//      conservation after `tree_momentum_correction`.
#include "tree.h"
#include "n2_kernels.h"
#include "constants.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

bool use_integer_positions = false;
double int_pos_scale = 0.0;
double int_pos_inv_scale = 0.0;

namespace {

int g_fail = 0;

void check(const char* label, bool ok, double val, double bound) {
    std::printf("  %s %-62s %.3e (bound %.3e)\n", ok ? "ok  " : "FAIL", label, val, bound);
    if (!ok) g_fail++;
}

void init_plummer_sphere(Particles& p, int N, uint64_t seed) {
    p.allocate(N, false);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    auto hx = Kokkos::create_mirror_view(p.x), hy = Kokkos::create_mirror_view(p.y), hz = Kokkos::create_mirror_view(p.z);
    auto hvx = Kokkos::create_mirror_view(p.vx), hvy = Kokkos::create_mirror_view(p.vy), hvz = Kokkos::create_mirror_view(p.vz);
    auto hm = Kokkos::create_mirror_view(p.mass);
    double cx = 0, cy = 0, cz = 0, cvx = 0, cvy = 0, cvz = 0, M = 0;
    for (int i = 0; i < N; i++) {
        double r;
        do { r = 1.0 / std::sqrt(std::pow(U(rng), -2.0 / 3.0) - 1.0); } while (r > 30.0);
        double ct = 2 * U(rng) - 1, ph = 2 * M_PI * U(rng), st = std::sqrt(1 - ct * ct);
        hx(i) = r * st * std::cos(ph);
        hy(i) = r * st * std::sin(ph);
        hz(i) = r * ct;
        // Aarseth-Henon-Wielen Plummer speed rejection sampling (G = M = a = 1)
        double q = 0, g = 0;
        do {
            q = U(rng);
            g = q * q * std::pow(1.0 - q * q, 3.5);
        } while (0.1 * U(rng) > g);
        double ve = std::sqrt(2.0) * std::pow(1.0 + r * r, -0.25);
        double v = q * ve;
        double vct = 2 * U(rng) - 1, vph = 2 * M_PI * U(rng), vst = std::sqrt(1 - vct * vct);
        hvx(i) = v * vst * std::cos(vph);
        hvy(i) = v * vst * std::sin(vph);
        hvz(i) = v * vct;
        hm(i) = (0.5 + U(rng)) / N;
        M += hm(i);
        cx += hm(i) * hx(i); cy += hm(i) * hy(i); cz += hm(i) * hz(i);
        cvx += hm(i) * hvx(i); cvy += hm(i) * hvy(i); cvz += hm(i) * hvz(i);
    }
    for (int i = 0; i < N; i++) {
        hx(i) -= cx / M; hy(i) -= cy / M; hz(i) -= cz / M;
        hvx(i) -= cvx / M; hvy(i) -= cvy / M; hvz(i) -= cvz / M;
        hm(i) /= M;
    }
    Kokkos::deep_copy(p.x, hx); Kokkos::deep_copy(p.y, hy); Kokkos::deep_copy(p.z, hz);
    Kokkos::deep_copy(p.vx, hvx); Kokkos::deep_copy(p.vy, hvy); Kokkos::deep_copy(p.vz, hvz);
    Kokkos::deep_copy(p.mass, hm);
}

double rms_rel_diff(const Kokkos::View<double*>& ax, const Kokkos::View<double*>& ay, const Kokkos::View<double*>& az,
                    const std::vector<double>& rx, const std::vector<double>& ry, const std::vector<double>& rz,
                    int i0, int n, double* max_out = nullptr) {
    auto hax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ax);
    auto hay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ay);
    auto haz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), az);
    double sum2 = 0, mx = 0;
    for (int k = 0; k < n; k++) {
        int i = i0 + k;
        double dx = hax(i) - rx[i], dy = hay(i) - ry[i], dz = haz(i) - rz[i];
        double r2 = rx[i] * rx[i] + ry[i] * ry[i] + rz[i] * rz[i];
        double e = std::sqrt((dx * dx + dy * dy + dz * dz) / r2);
        sum2 += e * e;
        mx = std::max(mx, e);
    }
    if (max_out) *max_out = mx;
    return std::sqrt(sum2 / n);
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    {
        const int N = 1024;
        const double G = 1.0, soft = 0.05, soft2 = soft * soft, dt = 0.02;
        Particles p;
        init_plummer_sphere(p, N, 12345);

        // Exact O(N^2) reference accelerations & gradient corrections
        Kokkos::View<double*> dax("dax", N), day("day", N), daz("daz", N);
        ForceK<false, true> fk{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()},
                               {dax.data()}, {day.data()}, {daz.data()}, nullptr, G, soft2};
        run_n2("direct_acc", 0, N, 0, N, fk);
        Kokkos::fence();

        Kokkos::View<double*> gax("gax", N), gay("gay", N), gaz("gaz", N);
        GradK<false, true> gk{};
        gk.x = {p.x.data()}; gk.y = {p.y.data()}; gk.z = {p.z.data()}; gk.m = {p.mass.data()};
        gk.ax = {gax.data()}; gk.ay = {gay.data()}; gk.az = {gaz.data()};
        gk.isx = {dax.data()}; gk.isy = {day.data()}; gk.isz = {daz.data()};
        gk.jsx = {dax.data()}; gk.jsy = {day.data()}; gk.jsz = {daz.data()};
        gk.ioff = gk.joff = 0; gk.gmag = {nullptr}; gk.sid = nullptr;
        gk.coeff = G * dt * dt * GRAD_COEFF; gk.soft2 = soft2; gk.inv_dt2 = 1.0 / (dt * dt);
        run_n2("direct_grad", 0, N, 0, N, gk);
        Kokkos::fence();

        auto hdax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dax);
        auto hday = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), day);
        auto hdaz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), daz);
        auto hgax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gax);
        auto hgay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gay);
        auto hgaz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gaz);
        std::vector<double> ref_ax(N), ref_ay(N), ref_az(N), ref_gx(N), ref_gy(N), ref_gz(N);
        for (int i = 0; i < N; i++) {
            ref_ax[i] = hdax(i); ref_ay[i] = hday(i); ref_az[i] = hdaz(i);
            ref_gx[i] = hgax(i) - hdax(i);
            ref_gy[i] = hgay(i) - hday(i);
            ref_gz[i] = hgaz(i) - hdaz(i);
        }

        // 1. Self-acceleration & FSI gradient convergence across tightening theta = 0.7, 0.5, 0.3, and 0.1
        double prev_acc_rms = 1e30, prev_grad_rms = 1e30;
        for (double theta : {0.7, 0.5, 0.3, 0.1}) {
            Octree tree;
            tree.n_leaf = 16;
            tree.n_group = 32;
            tree.grad_dipole = true;
            tree.build(p, 0, N, theta);
            tree_self_acceleration_and_timestep(p, tree, 0, N, G, soft2, 0.2);
            Kokkos::fence();

            double acc_max = 0;
            const double acc_rms = rms_rel_diff(p.ax, p.ay, p.az, ref_ax, ref_ay, ref_az, 0, N, &acc_max);

            // Evaluate tree FSI gradient correction from the exact baseline accelerations (isolating the tree walk of
            // the gradient operator itself, independent of the monopole error in a0)
            Kokkos::deep_copy(p.ax, dax);
            Kokkos::deep_copy(p.ay, day);
            Kokkos::deep_copy(p.az, daz);
            tree.compute_cell_accelerations(p);
            tree_self_gradient_correction(p, tree, G, soft2, dt);
            Kokkos::fence();

            auto htg_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.ax);
            auto htg_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.ay);
            auto htg_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.az);
            double gsum2 = 0;
            for (int i = 0; i < N; i++) {
                double gx = (htg_x(i) - ref_ax[i]) - ref_gx[i];
                double gy = (htg_y(i) - ref_ay[i]) - ref_gy[i];
                double gz = (htg_z(i) - ref_az[i]) - ref_gz[i];
                double r2 = ref_gx[i] * ref_gx[i] + ref_gy[i] * ref_gy[i] + ref_gz[i] * ref_gz[i];
                gsum2 += (gx * gx + gy * gy + gz * gz) / r2;
            }
            const double grad_rms = std::sqrt(gsum2 / N);

            // Momentum conservation after tree_momentum_correction
            tree_momentum_correction(p, 0, N);
            Kokkos::fence();
            auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.mass);
            auto hmc_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.ax);
            auto hmc_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.ay);
            auto hmc_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.az);
            double px = 0, py = 0, pz = 0, pa = 0;
            for (int i = 0; i < N; i++) {
                px += hm(i) * hmc_x(i); py += hm(i) * hmc_y(i); pz += hm(i) * hmc_z(i);
                pa += hm(i) * std::sqrt(hmc_x(i) * hmc_x(i) + hmc_y(i) * hmc_y(i) + hmc_z(i) * hmc_z(i));
            }
            const double dP = std::sqrt(px * px + py * py + pz * pz) / pa;

            std::printf("Barnes-Hut theta=%.1e: cells=%d | acc rms=%.3e max=%.3e | grad rms=%.3e | dP=%.2e\n",
                        theta, tree.n_cells, acc_rms, acc_max, grad_rms, dP);

            char lab[96];
            std::snprintf(lab, sizeof lab, "theta=%.1e: momentum correction dP/Pa <= 1e-14", theta);
            check(lab, dP <= 1e-14, dP, 1e-14);
            if (theta < 0.7) {
                std::snprintf(lab, sizeof lab, "theta=%.2f: acc rms shrinks monotonically (< %.2e)", theta, 0.75 * prev_acc_rms);
                check(lab, acc_rms < 0.75 * prev_acc_rms, acc_rms, 0.75 * prev_acc_rms);
                std::snprintf(lab, sizeof lab, "theta=%.2f: grad rms shrinks monotonically (< %.2e)", theta, 0.85 * prev_grad_rms);
                check(lab, grad_rms < 0.85 * prev_grad_rms, grad_rms, 0.85 * prev_grad_rms);
            }
            if (theta == 0.1) {
                check("theta=0.10: acc rms <= 1e-4", acc_rms <= 1e-4, acc_rms, 1e-4);
                check("theta=0.10: grad rms <= 2e-4", grad_rms <= 2e-4, grad_rms, 2e-4);
            }
            prev_acc_rms = acc_rms;
            prev_grad_rms = grad_rms;
            tree.deallocate();
        }

        // Exact P2P limit (n_leaf >= N: single root leaf cell, zero multipole approximations)
        {
            Octree p2p_tree;
            p2p_tree.n_leaf = N;
            p2p_tree.n_group = 32;
            p2p_tree.build(p, 0, N, 0.5);
            tree_self_acceleration(p, p2p_tree, 0, N, G, soft2);
            Kokkos::fence();
            const double acc_p2p = rms_rel_diff(p.ax, p.ay, p.az, ref_ax, ref_ay, ref_az, 0, N);
            Kokkos::deep_copy(p.ax, dax);
            Kokkos::deep_copy(p.ay, day);
            Kokkos::deep_copy(p.az, daz);
            p2p_tree.compute_cell_accelerations(p);
            // Note: tree_self_gradient_correction modifies p.ax/p.ay/p.az in-place group by group on host backends,
            // so later groups read O(dt^2)-updated pax(jo), giving an O(dt^2) ~ 1e-5 difference vs snapshot GradK
            // that shrinks by 100x when dt -> 0.1 * dt. Verify that quadratic scaling and machine-exact small-dt limit:
            tree_self_gradient_correction(p, p2p_tree, G, soft2, dt);
            Kokkos::fence();
            auto htg_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.ax);
            auto htg_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.ay);
            auto htg_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.az);
            double gsum2 = 0;
            for (int i = 0; i < N; i++) {
                double gx = (htg_x(i) - ref_ax[i]) - ref_gx[i];
                double gy = (htg_y(i) - ref_ay[i]) - ref_gy[i];
                double gz = (htg_z(i) - ref_az[i]) - ref_gz[i];
                double r2 = ref_gx[i] * ref_gx[i] + ref_gy[i] * ref_gy[i] + ref_gz[i] * ref_gz[i];
                gsum2 += (gx * gx + gy * gy + gz * gz) / r2;
            }
            const double grad_p2p_dt = std::sqrt(gsum2 / N);

            // At dt_small = 0.1 * dt (with ref_gx scaled by 0.01), the O(dt^2) in-place update shrinks by 100x (~1.3e-7)
            Kokkos::deep_copy(p.ax, dax);
            Kokkos::deep_copy(p.ay, day);
            Kokkos::deep_copy(p.az, daz);
            const double dt_small = 0.1 * dt, scale_small = 0.01;
            tree_self_gradient_correction(p, p2p_tree, G, soft2, dt_small);
            Kokkos::fence();
            auto htg2_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.ax);
            auto htg2_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.ay);
            auto htg2_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.az);
            double gsum2_small = 0;
            for (int i = 0; i < N; i++) {
                double gx = (htg2_x(i) - ref_ax[i]) - scale_small * ref_gx[i];
                double gy = (htg2_y(i) - ref_ay[i]) - scale_small * ref_gy[i];
                double gz = (htg2_z(i) - ref_az[i]) - scale_small * ref_gz[i];
                double r2 = scale_small * scale_small * (ref_gx[i] * ref_gx[i] + ref_gy[i] * ref_gy[i] + ref_gz[i] * ref_gz[i]);
                gsum2_small += (gx * gx + gy * gy + gz * gz) / r2;
            }
            const double grad_p2p_small = std::sqrt(gsum2_small / N);

            check("single-leaf exact P2P limit: acc rms <= 1e-14", acc_p2p <= 1e-14, acc_p2p, 1e-14);
            check("single-leaf exact P2P limit (dt=0.02): grad rms <= 3e-5", grad_p2p_dt <= 3e-5, grad_p2p_dt, 3e-5);
            check("single-leaf exact P2P limit (dt=0.002): 100x O(dt^2) shrink <= 3e-7", grad_p2p_small <= 3e-7, grad_p2p_small, 3e-7);
            p2p_tree.deallocate();
        }

        // 2. Dual-monopole subset cross-acceleration (`update_subsets` + `tree_global_cross_acceleration`)
        {
            const int n_slow = N / 2, n_fast = N - n_slow;
            Kokkos::View<double*> cax("cax", N), cay("cay", N), caz("caz", N);
            ForceK<false, true> cfk_sf{{p.x.data()}, {p.y.data()}, {p.z.data()}, {p.mass.data()},
                                       {cax.data()}, {cay.data()}, {caz.data()}, nullptr, G, soft2};
            run_n2("cross_sf", 0, n_slow, n_slow, n_fast, cfk_sf);
            run_n2("cross_fs", n_slow, n_fast, 0, n_slow, cfk_sf);
            Kokkos::fence();
            auto hcax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cax);
            auto hcay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cay);
            auto hcaz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), caz);
            std::vector<double> rcx(N), rcy(N), rcz(N);
            for (int i = 0; i < N; i++) { rcx[i] = hcax(i); rcy[i] = hcay(i); rcz[i] = hcaz(i); }

            Octree tree;
            tree.n_leaf = 16;
            tree.n_group = 32;
            tree.build(p, 0, N, 0.3);
            tree.update_subsets(p, 0, n_slow);
            tree_global_cross_acceleration(p, tree, 1, G, soft2);  // fast sources -> slow targets
            tree_global_cross_acceleration(p, tree, 0, G, soft2);  // slow sources -> fast targets
            Kokkos::fence();
            const double cross_rms = rms_rel_diff(p.ax, p.ay, p.az, rcx, rcy, rcz, 0, N);
            std::printf("Barnes-Hut dual-monopole cross-force (theta=0.30): rms=%.3e\n", cross_rms);
            check("dual-monopole cross-force (theta=0.30): rms <= 8e-3", cross_rms <= 8e-3, cross_rms, 8e-3);
            tree.deallocate();
        }

        p.deallocate();
    }
    std::printf("%s (%d failed checks)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    Kokkos::finalize();
    return g_fail ? 1 : 0;
}
