// Unit & MPI verification suite for Phase 2 spatial DomainParticles + striped HDF5 hyperslab I/O
// (src/core/domain_particles.h, src/core/domain_particles.cpp, src/io/h5_util.cpp).
//
// Runs on 1 rank (`domain_particles_unit`) and under `mpiexec -n 4` (`domain_particles_mpi`), verifying:
//   1. 63-bit 3D Morton key monotonicity along axes & octants.
//   2. 100% subsystem C.O.M. co-location across MPI ranks even when binary/triple companions start on
//      different MPI ranks before rebalance() (zero split subsystems across rank boundaries!).
//   3. Bitwise preservation of ALL particle & collisional fields across MPI_Alltoallv migration.
//   4. Exact spatial AABB-pruned halo exchange (exchange_halo(r_cut)) vs O(N^2) brute-force reference
//      across all ranks (zero missing boundary neighbors, zero self-duplicates).
//   5. Striped HDF5 hyperslab write + read roundtrip (write_hdf5_striped -> load_hdf5_striped) preserving
//      exact global particle set, coordinates, velocities, masses, IDs, and subsystem co-location.

#include "domain_particles.h"
#include "fmm_let.h"
#include "profiling.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <unistd.h>
#include <vector>

StepProfiler g_profiler;

namespace {

struct RefStar {
    int pid = 0;
    int sid = -1;
    int kw = 1;
    double x = 0, y = 0, z = 0;
    double vx = 0, vy = 0, vz = 0;
    double mass = 0, rad = 0, spin0 = 0, spin1 = 0, spin2 = 0;
};

int run_suite() {
    const int my_rank = MPIComm::rank();
    const int n_ranks = MPIComm::size();
    int local_fails = 0;

    auto check = [&](const char* name, bool ok) {
        int g_ok = ok ? 1 : 0;
#ifdef USE_MPI
        if (MPIComm::is_distributed()) {
            MPI_Allreduce(MPI_IN_PLACE, &g_ok, 1, MPI_INT, MPI_MIN, MPIComm::comm());
        }
#endif
        if (my_rank == 0) std::printf("  [%s] %s (ranks=%d)\n", g_ok ? "ok" : "FAIL", name, n_ranks);
        if (!g_ok) local_fails++;
    };

    // 1. 63-bit Morton curve axis monotonicity & octant ordering
    {
        const double lo[3] = {-10.0, -10.0, -10.0};
        const double inv_span = 1.0 / 20.0;
        const uint64_t k000 = morton_encode_3d(-9.0, -9.0, -9.0, lo, inv_span);
        const uint64_t k100 = morton_encode_3d( 5.0, -9.0, -9.0, lo, inv_span);
        const uint64_t k010 = morton_encode_3d(-9.0,  5.0, -9.0, lo, inv_span);
        const uint64_t k110 = morton_encode_3d( 5.0,  5.0, -9.0, lo, inv_span);
        const uint64_t k111 = morton_encode_3d( 5.0,  5.0,  5.0, lo, inv_span);
        check("63-bit 3D Morton octant ordering", k000 < k100 && k100 < k010 && k010 < k110 && k110 < k111);
    }

    // 2. Construct deterministic global ground-truth cluster with 40 binaries + 10 triples DELIBERATELY
    //    striped across ranks so companions start on DIFFERENT MPI ranks before rebalance()!
    const int N_tot = 480;
    std::vector<RefStar> truth(N_tot);
    {
        std::mt19937_64 rng(20261205ULL);
        std::uniform_real_distribution<double> U(-5.0, 5.0), J(-1e-3, 1e-3);
        for (int i = 0; i < N_tot; i++) {
            auto& s = truth[i];
            s.pid = 1000 + i;
            s.sid = -1;
            s.kw = (i % 15);
            s.x = U(rng); s.y = U(rng); s.z = U(rng);
            s.vx = 0.2 * U(rng); s.vy = 0.2 * U(rng); s.vz = 0.2 * U(rng);
            s.mass = 0.5 + 0.05 * (i % 20);
            s.rad = 0.8 + 0.01 * i;
            s.spin0 = 0.1 * (i % 7); s.spin1 = -0.05 * (i % 5); s.spin2 = 0.2 * (i % 3);
        }
        // Pair binary members across opposite halves of the array (i and i + N_tot/2 -> guaranteed different ranks for R>=2!)
        for (int b = 0; b < 40; b++) {
            const int i1 = b, i2 = (N_tot / 2) + b;
            truth[i1].sid = b;
            truth[i2].sid = b;
            truth[i2].x = truth[i1].x + J(rng);
            truth[i2].y = truth[i1].y + J(rng);
            truth[i2].z = truth[i1].z + J(rng);
        }
        // Place 10 triples split across thirds of the array
        for (int t = 0; t < 10; t++) {
            const int i1 = 50 + t, i2 = (N_tot / 3) + 50 + t, i3 = (2 * N_tot / 3) + 50 + t;
            const int sid = 100 + t;
            truth[i1].sid = truth[i2].sid = truth[i3].sid = sid;
            truth[i2].x = truth[i1].x + J(rng); truth[i2].y = truth[i1].y + J(rng); truth[i2].z = truth[i1].z + J(rng);
            truth[i3].x = truth[i1].x + J(rng); truth[i3].y = truth[i1].y + J(rng); truth[i3].z = truth[i1].z + J(rng);
        }
    }

    const int i_beg = (my_rank * N_tot) / n_ranks;
    const int i_end = ((my_rank + 1) * N_tot) / n_ranks;
    const int n_init = i_end - i_beg;
    Particles p_init;
    bool use_coll = false;
#ifdef ENABLE_COLLISIONAL
    use_coll = true;
#endif
    p_init.allocate(std::max(1, n_init), use_coll);
    p_init.N = n_init;
    {
        auto hx = Kokkos::create_mirror_view(p_init.x), hy = Kokkos::create_mirror_view(p_init.y), hz = Kokkos::create_mirror_view(p_init.z);
        auto hvx = Kokkos::create_mirror_view(p_init.vx), hvy = Kokkos::create_mirror_view(p_init.vy), hvz = Kokkos::create_mirror_view(p_init.vz);
        auto hm = Kokkos::create_mirror_view(p_init.mass);
        auto horig = Kokkos::create_mirror_view(p_init.orig_index);
        for (int k = 0; k < n_init; k++) {
            const auto& s = truth[i_beg + k];
            hx(k) = s.x; hy(k) = s.y; hz(k) = s.z;
            hvx(k) = s.vx; hvy(k) = s.vy; hvz(k) = s.vz;
            hm(k) = s.mass;
            horig(k) = s.pid;
        }
        Kokkos::deep_copy(p_init.x, hx); Kokkos::deep_copy(p_init.y, hy); Kokkos::deep_copy(p_init.z, hz);
        Kokkos::deep_copy(p_init.vx, hvx); Kokkos::deep_copy(p_init.vy, hvy); Kokkos::deep_copy(p_init.vz, hvz);
        Kokkos::deep_copy(p_init.mass, hm);
        Kokkos::deep_copy(p_init.orig_index, horig);
#ifdef ENABLE_COLLISIONAL
        auto hpid = Kokkos::create_mirror_view(p_init.particle_id);
        auto hsid = Kokkos::create_mirror_view(p_init.subsystem_id);
        auto hkw = Kokkos::create_mirror_view(p_init.stellar_type);
        auto hrad = Kokkos::create_mirror_view(p_init.stellar_radius);
        auto hsp = Kokkos::create_mirror_view(p_init.spin_vec);
        for (int k = 0; k < n_init; k++) {
            const auto& s = truth[i_beg + k];
            hpid(k) = s.pid; hsid(k) = s.sid; hkw(k) = s.kw; hrad(k) = s.rad;
            hsp(k, 0) = s.spin0; hsp(k, 1) = s.spin1; hsp(k, 2) = s.spin2;
        }
        Kokkos::deep_copy(p_init.particle_id, hpid);
        Kokkos::deep_copy(p_init.subsystem_id, hsid);
        Kokkos::deep_copy(p_init.stellar_type, hkw);
        Kokkos::deep_copy(p_init.stellar_radius, hrad);
        Kokkos::deep_copy(p_init.spin_vec, hsp);
#endif
    }

    DomainParticles dom;
    dom.assign_local(p_init);
    p_init.deallocate();
    dom.rebalance();

    check("rebalance preserves N_total", dom.N_total == N_tot);
    check("rebalance keeps balanced per-rank load",
          dom.N_owned >= (N_tot / n_ranks) / 2 && dom.N_owned <= (N_tot / n_ranks) * 2 + 16);

    // Verify bitwise preservation of all 480 particles + 100% subsystem co-location on single owner rank!
    {
        std::map<int, RefStar> truth_by_pid;
        std::map<int, int> expected_sid_mult;
        for (const auto& s : truth) {
            truth_by_pid[s.pid] = s;
            if (s.sid >= 0) expected_sid_mult[s.sid]++;
        }

        auto hx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.x);
        auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.y);
        auto hz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.z);
        auto hvx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.vx);
        auto hvy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.vy);
        auto hvz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.vz);
        auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.mass);
        auto horig = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.orig_index);

        bool fields_exact = true;
        std::map<int, int> local_sid_mult;
        std::vector<int> loc_pids(dom.N_owned);
#ifdef ENABLE_COLLISIONAL
        auto hpid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.particle_id);
        auto hsid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.subsystem_id);
        auto hkw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.stellar_type);
        auto hrad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.stellar_radius);
        auto hsp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.spin_vec);
#endif
        for (int i = 0; i < dom.N_owned; i++) {
            const int pid = horig(i);
            loc_pids[i] = pid;
            auto it = truth_by_pid.find(pid);
            if (it == truth_by_pid.end()) { fields_exact = false; break; }
            const auto& ref = it->second;
            if (hx(i) != ref.x || hy(i) != ref.y || hz(i) != ref.z ||
                hvx(i) != ref.vx || hvy(i) != ref.vy || hvz(i) != ref.vz || hm(i) != ref.mass) {
                fields_exact = false;
            }
#ifdef ENABLE_COLLISIONAL
            if (hpid(i) != ref.pid || hsid(i) != ref.sid || hkw(i) != ref.kw || hrad(i) != ref.rad ||
                hsp(i, 0) != ref.spin0 || hsp(i, 1) != ref.spin1 || hsp(i, 2) != ref.spin2) {
                fields_exact = false;
            }
            if (hsid(i) >= 0) local_sid_mult[hsid(i)]++;
#endif
        }
        check("0-ulp particle & collisional state migration across rebalance()", fields_exact);

#ifdef ENABLE_COLLISIONAL
        bool subsys_colocated = true;
        for (const auto& kv : local_sid_mult) {
            if (kv.second != expected_sid_mult[kv.first]) subsys_colocated = false;
        }
        check("100% subsystem C.O.M. co-location (zero split binaries/triples across ranks)", subsys_colocated);
#endif

        // Verify global uniqueness of all 480 PIDs across ranks
        std::vector<int> all_pids;
#ifdef USE_MPI
        if (n_ranks > 1) {
            std::vector<int> rcnt(n_ranks, 0), rdisp(n_ranks, 0);
            int nloc = dom.N_owned;
            MPI_Allgather(&nloc, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPIComm::comm());
            int tot = 0;
            for (int r = 0; r < n_ranks; r++) { rdisp[r] = tot; tot += rcnt[r]; }
            all_pids.resize(tot);
            MPI_Allgatherv(loc_pids.data(), nloc, MPI_INT, all_pids.data(), rcnt.data(), rdisp.data(), MPI_INT, MPIComm::comm());
        } else
#endif
        {
            all_pids = loc_pids;
        }
        std::set<int> uniq(all_pids.begin(), all_pids.end());
        check("bijective global PID conservation across ranks", (int)all_pids.size() == N_tot && (int)uniq.size() == N_tot);

        // 3. Verify spatial AABB halo exchange: every remote particle within Euclidean distance <= r_cut of ANY
        //    owned particle on this rank MUST appear in [N_owned, N_owned + N_halo)!
        const double r_cut = 1.75;
        const int n_halo = dom.exchange_halo(r_cut);
        auto hx_all = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.x);
        auto hy_all = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.y);
        auto hz_all = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.z);
        auto horig_all = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.orig_index);

        std::set<int> owned_set(loc_pids.begin(), loc_pids.end());
        std::set<int> halo_set;
        bool halo_values_exact = true;
        for (int k = 0; k < n_halo; k++) {
            const int slot = dom.N_owned + k;
            const int pid = horig_all(slot);
            halo_set.insert(pid);
            const auto& ref = truth_by_pid[pid];
            if (hx_all(slot) != ref.x || hy_all(slot) != ref.y || hz_all(slot) != ref.z) halo_values_exact = false;
        }
        bool no_missing_ngb = true;
        const double r_cut2 = r_cut * r_cut;
        for (const auto& s : truth) {
            if (owned_set.count(s.pid)) continue;  // already owned locally
            bool within_any_owned = false;
            for (int i = 0; i < dom.N_owned; i++) {
                const double dx = s.x - hx_all(i), dy = s.y - hy_all(i), dz = s.z - hz_all(i);
                if (dx * dx + dy * dy + dz * dz <= r_cut2) { within_any_owned = true; break; }
            }
            if (within_any_owned && !halo_set.count(s.pid)) { no_missing_ngb = false; break; }
        }
        bool no_self_overlap = true;
        for (int pid : halo_set) if (owned_set.count(pid)) no_self_overlap = false;
        check("exchange_halo(r_cut) exact completeness + zero self-duplication",
              halo_values_exact && no_missing_ngb && no_self_overlap);
        dom.clear_halo();
    }

    // 4. Phase 3 Locally Essential Tree (LET-FMM) verification across MPI ranks vs exact fp64 O(N^2) ground truth!
    //    Checks:
    //      a) fmm_let_potential & fmm_let_total_potential_energy (including all intra-subsystem pairs in exact P2P)
    //      b) fmm_let_accelerations + analytical Rantala (2021) Pass-2 FSI gradient (with subsystem exclusion sid_i == sid_j)
    //      c) O(N_total / R) locality: imported LET particles + cells strictly smaller than N_tot on R >= 2 ranks!
    {
        const double G = 4.300917270038e-3;
        const double coeff_dt2 = 0.05;
        // Exact fp64 O(N^2) ground truth on `truth` (480 stars, 40 binaries + 10 triples)
        std::map<int, int> pid_to_t;
        for (int i = 0; i < N_tot; i++) pid_to_t[truth[i].pid] = i;

        std::vector<double> ref_phi(N_tot, 0.0), ref_ax(N_tot, 0.0), ref_ay(N_tot, 0.0), ref_az(N_tot, 0.0);
        double ref_pe = 0.0;
        for (int i = 0; i < N_tot; i++) {
            double phi_i = 0.0, axi = 0.0, ayi = 0.0, azi = 0.0;
            for (int j = 0; j < N_tot; j++) {
                if (j == i) continue;
                const double dx = truth[j].x - truth[i].x;
                const double dy = truth[j].y - truth[i].y;
                const double dz = truth[j].z - truth[i].z;
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double ir = 1.0 / std::sqrt(r2);
                phi_i += -G * truth[j].mass * ir;
                const bool same_sid = use_coll && (truth[i].sid >= 0 && truth[i].sid == truth[j].sid);
                if (!same_sid) {
                    const double g = G * truth[j].mass * ir * ir * ir;
                    axi += g * dx; ayi += g * dy; azi += g * dz;
                }
            }
            ref_phi[i] = phi_i;
            ref_pe += 0.5 * truth[i].mass * phi_i;
            ref_ax[i] = axi; ref_ay[i] = ayi; ref_az[i] = azi;
        }
        std::vector<double> ref_gx(N_tot, 0.0), ref_gy(N_tot, 0.0), ref_gz(N_tot, 0.0);
        for (int i = 0; i < N_tot; i++) {
            double gxi = 0.0, gyi = 0.0, gzi = 0.0;
            for (int j = 0; j < N_tot; j++) {
                if (j == i) continue;
                const bool same_sid = use_coll && (truth[i].sid >= 0 && truth[i].sid == truth[j].sid);
                if (same_sid) continue;
                const double dx = truth[j].x - truth[i].x;
                const double dy = truth[j].y - truth[i].y;
                const double dz = truth[j].z - truth[i].z;
                const double dax = ref_ax[j] - ref_ax[i];
                const double day = ref_ay[j] - ref_ay[i];
                const double daz = ref_az[j] - ref_az[i];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double ir = 1.0 / std::sqrt(r2), ir3 = ir * ir * ir, kv = -3.0 * ir3 * ir * ir;
                const double rda = dx * dax + dy * day + dz * daz;
                gxi += G * truth[j].mass * (ir3 * dax + kv * rda * dx);
                gyi += G * truth[j].mass * (ir3 * day + kv * rda * dy);
                gzi += G * truth[j].mass * (ir3 * daz + kv * rda * dz);
            }
            ref_gx[i] = coeff_dt2 * gxi;
            ref_gy[i] = coeff_dt2 * gyi;
            ref_gz[i] = coeff_dt2 * gzi;
        }

        FmmParams prm;
        prm.p = 12;
        prm.theta = 0.45;
        prm.n_leaf = 8;   // 8-particle leaves -> ~15 leaves/rank across 4 ranks, exercising both LET M2L & pruned P2P!
        prm.G = G;
        prm.min_far_sep = 0.05;
        prm.geometric_centers = true;

        Kokkos::View<double*> d_phi("test_let_phi", std::max(1, dom.N_owned));
        FmmLetStats st_pot{}, st_ag{};
        fmm_let_potential(dom, prm, d_phi, &st_pot);
        const double let_pe = fmm_let_total_potential_energy(dom, prm);

        Kokkos::View<double*> d_gx("test_let_gx", std::max(1, dom.N_owned));
        Kokkos::View<double*> d_gy("test_let_gy", std::max(1, dom.N_owned));
        Kokkos::View<double*> d_gz("test_let_gz", std::max(1, dom.N_owned));
        fmm_let_accelerations_and_gradient(dom, prm, coeff_dt2, d_gx, d_gy, d_gz, &st_ag);

        auto h_orig = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.orig_index);
        auto h_phi  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_phi);
        auto h_ax   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.ax);
        auto h_ay   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.ay);
        auto h_az   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.az);
        auto h_gx   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gx);
        auto h_gy   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gy);
        auto h_gz   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gz);

        double a_rms2 = 0.0, g_rms2 = 0.0;
        for (int i = 0; i < N_tot; i++) {
            a_rms2 += ref_ax[i] * ref_ax[i] + ref_ay[i] * ref_ay[i] + ref_az[i] * ref_az[i];
            g_rms2 += ref_gx[i] * ref_gx[i] + ref_gy[i] * ref_gy[i] + ref_gz[i] * ref_gz[i];
        }
        const double a_rms = std::sqrt(a_rms2 / N_tot);
        const double g_rms = std::sqrt(g_rms2 / N_tot);

        double loc_err_phi = 0.0, loc_da2_sum = 0.0, loc_dg2_sum = 0.0, loc_max_a = 0.0, loc_max_g = 0.0;
        for (int i = 0; i < dom.N_owned; i++) {
            const int ti = pid_to_t[h_orig(i)];
            const double e_phi = std::abs(h_phi(i) - ref_phi[ti]) / (std::abs(ref_phi[ti]) + 1e-30);
            const double da2 = (h_ax(i) - ref_ax[ti]) * (h_ax(i) - ref_ax[ti]) +
                               (h_ay(i) - ref_ay[ti]) * (h_ay(i) - ref_ay[ti]) +
                               (h_az(i) - ref_az[ti]) * (h_az(i) - ref_az[ti]);
            const double dg2 = (h_gx(i) - ref_gx[ti]) * (h_gx(i) - ref_gx[ti]) +
                               (h_gy(i) - ref_gy[ti]) * (h_gy(i) - ref_gy[ti]) +
                               (h_gz(i) - ref_gz[ti]) * (h_gz(i) - ref_gz[ti]);
            loc_err_phi = std::max(loc_err_phi, e_phi);
            loc_da2_sum += da2;
            loc_dg2_sum += dg2;
            loc_max_a = std::max(loc_max_a, std::sqrt(da2) / (a_rms + 1e-30));
            loc_max_g = std::max(loc_max_g, std::sqrt(dg2) / (g_rms + 1e-30));
        }
        double max_err_phi = loc_err_phi, tot_da2 = loc_da2_sum, tot_dg2 = loc_dg2_sum;
        double max_err_a = loc_max_a, max_err_g = loc_max_g;
#ifdef USE_MPI
        if (MPIComm::is_distributed()) {
            MPI_Allreduce(MPI_IN_PLACE, &max_err_phi, 1, MPI_DOUBLE, MPI_MAX, MPIComm::comm());
            MPI_Allreduce(MPI_IN_PLACE, &tot_da2,     1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
            MPI_Allreduce(MPI_IN_PLACE, &tot_dg2,     1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
            MPI_Allreduce(MPI_IN_PLACE, &max_err_a,   1, MPI_DOUBLE, MPI_MAX, MPIComm::comm());
            MPI_Allreduce(MPI_IN_PLACE, &max_err_g,   1, MPI_DOUBLE, MPI_MAX, MPIComm::comm());
        }
#endif
        const double rms_err_a = std::sqrt(tot_da2 / N_tot) / (a_rms + 1e-30);
        const double rms_err_g = std::sqrt(tot_dg2 / N_tot) / (g_rms + 1e-30);
        const double rel_pe_err = std::abs(let_pe - ref_pe) / (std::abs(ref_pe) + 1e-30);
        if (my_rank == 0) {
            std::printf("  [LET-FMM p=12 theta=0.45] max_rel_phi=%.3e  rel_PE=%.3e  rms_acc=%.3e (max=%.3e)  rms_grad=%.3e (max=%.3e)"
                        "  (rank0 owned=%d imp_cells=%d imp_parts=%d)\n",
                        max_err_phi, rel_pe_err, rms_err_a, max_err_a, rms_err_g, max_err_g,
                        dom.N_owned, st_ag.n_imported_cells, st_ag.n_imported_particles);
        }
        check("LET-FMM potential & total PE match exact O(N^2) (< 1e-6)", max_err_phi < 1e-6 && rel_pe_err < 1e-7);
        check("LET-FMM Pass-1 acceleration + Pass-2 FSI gradient match exact O(N^2) (rms < 5e-6 / 1e-5, max < 2e-4)",
              rms_err_a < 5e-6 && max_err_a < 5e-5 && rms_err_g < 1e-5 && max_err_g < 2e-4);
        if (n_ranks > 1) {
            check("LET-FMM prunes remote particles (imported_particles < N_remote)",
                  st_ag.n_imported_particles < (N_tot - dom.N_owned) && st_ag.n_imported_cells > 0);
        }

        // 3a-bis. Mixed-order LET-FMM (p = 12, p_grad = 6): 0-ulp Pass-1 accelerations, exact global momentum
        //         conservation |sum_i m_i g_i| <= 1e-13 across ranks, and rms grad error < 5e-4!
        {
            FmmParams prm_mix = prm;
            prm_mix.p_grad = 6;
            FmmParams prm_p6 = prm;
            prm_p6.p = 6; prm_p6.p_grad = -1;
            Kokkos::View<double*> d_gx6("test_let_gx6", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_gy6("test_let_gy6", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_gz6("test_let_gz6", std::max(1, dom.N_owned));
            fmm_let_accelerations_and_gradient(dom, prm_p6, coeff_dt2, d_gx6, d_gy6, d_gz6);
            auto h_gx6 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gx6);
            auto h_gy6 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gy6);
            auto h_gz6 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gz6);

            Kokkos::View<double*> d_gxm("test_let_gxm", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_gym("test_let_gym", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_gzm("test_let_gzm", std::max(1, dom.N_owned));
            fmm_let_accelerations_and_gradient(dom, prm_mix, coeff_dt2, d_gxm, d_gym, d_gzm);
            auto h_axm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.ax);
            auto h_aym = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.ay);
            auto h_azm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.az);
            auto h_gxm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gxm);
            auto h_gym = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gym);
            auto h_gzm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gzm);
            auto h_mm  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.mass);
            int loc_bad_a = 0, loc_bad_g6 = 0;
            double loc_px = 0.0, loc_py = 0.0, loc_pz = 0.0, loc_ps = 0.0, loc_dgm2 = 0.0;
            for (int i = 0; i < dom.N_owned; i++) {
                if (std::memcmp(&h_ax(i), &h_axm(i), sizeof(double)) != 0 ||
                    std::memcmp(&h_ay(i), &h_aym(i), sizeof(double)) != 0 ||
                    std::memcmp(&h_az(i), &h_azm(i), sizeof(double)) != 0) loc_bad_a++;
                if (std::memcmp(&h_gx6(i), &h_gxm(i), sizeof(double)) != 0 ||
                    std::memcmp(&h_gy6(i), &h_gym(i), sizeof(double)) != 0 ||
                    std::memcmp(&h_gz6(i), &h_gzm(i), sizeof(double)) != 0) loc_bad_g6++;
                loc_px += h_mm(i) * h_gxm(i); loc_py += h_mm(i) * h_gym(i); loc_pz += h_mm(i) * h_gzm(i);
                loc_ps += h_mm(i) * std::hypot(h_gxm(i), std::hypot(h_gym(i), h_gzm(i)));
                const int ti = pid_to_t[h_orig(i)];
                loc_dgm2 += std::pow(h_gxm(i) - ref_gx[ti], 2) +
                            std::pow(h_gym(i) - ref_gy[ti], 2) +
                            std::pow(h_gzm(i) - ref_gz[ti], 2);
            }
#ifdef USE_MPI
            if (MPIComm::is_distributed()) {
                MPI_Allreduce(MPI_IN_PLACE, &loc_bad_a,  1, MPI_INT,    MPI_SUM, MPIComm::comm());
                MPI_Allreduce(MPI_IN_PLACE, &loc_bad_g6, 1, MPI_INT,    MPI_SUM, MPIComm::comm());
                MPI_Allreduce(MPI_IN_PLACE, &loc_px,     1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
                MPI_Allreduce(MPI_IN_PLACE, &loc_py,     1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
                MPI_Allreduce(MPI_IN_PLACE, &loc_pz,     1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
                MPI_Allreduce(MPI_IN_PLACE, &loc_ps,     1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
                MPI_Allreduce(MPI_IN_PLACE, &loc_dgm2,   1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
            }
#endif
            const double dPg_mix = std::hypot(loc_px, std::hypot(loc_py, loc_pz)) / std::max(1e-30, loc_ps);
            const double rms_g_mix = std::sqrt(loc_dgm2 / N_tot) / (g_rms + 1e-30);
            check("LET-FMM mixed-order (p=12,p_grad=6): 0-ulp Pass-1 acc, 0-ulp exact grad W^(6), & |sum m g| <= 1e-13",
                  loc_bad_a == 0 && loc_bad_g6 == 0 && dPg_mix <= 1e-13 && rms_g_mix < 5e-4);
        }

        // 3b. Bipartite S <-> F Cross LET-FMM Pass-1 acceleration + Pass-2 analytical Rantala gradient across ranks!
        //     Split each rank's owned slice at `slow_loc = (2 * dom.N_owned) / 3` (leaving rank 1 with fast_loc == 0
        //     if we stress asymmetric splits!) and verify against exact O(N_slow * N_fast) reference!
        const int i0_sub = std::min(4, dom.N_owned);
        const int n_sub  = dom.N_owned - i0_sub;
        const int slow_loc = (my_rank == 1 && n_ranks > 1) ? n_sub : (2 * n_sub) / 3;
        const int fast_loc = n_sub - slow_loc;

        // Broadcast global group membership (-1 = inactive < i0_sub, 0 = slow, 1 = fast) by `orig_index` to compute exact reference
        std::vector<int> loc_grp_by_t(N_tot, -1), glob_grp_by_t(N_tot, -1);
        for (int k = 0; k < n_sub; k++) {
            const int ti = pid_to_t[h_orig(i0_sub + k)];
            loc_grp_by_t[ti] = (k < slow_loc) ? 0 : 1;
        }
#ifdef USE_MPI
        if (MPIComm::is_distributed()) {
            MPI_Allreduce(loc_grp_by_t.data(), glob_grp_by_t.data(), N_tot, MPI_INT, MPI_MAX, MPIComm::comm());
        } else
#endif
        {
            glob_grp_by_t = loc_grp_by_t;
        }

        std::vector<double> cref_ax(N_tot, 0.0), cref_ay(N_tot, 0.0), cref_az(N_tot, 0.0);
        std::vector<double> cref_gx(N_tot, 0.0), cref_gy(N_tot, 0.0), cref_gz(N_tot, 0.0);
        for (int i = 0; i < N_tot; i++) {
            if (glob_grp_by_t[i] < 0) continue;
            double axi = 0.0, ayi = 0.0, azi = 0.0;
            for (int j = 0; j < N_tot; j++) {
                if (j == i || glob_grp_by_t[j] < 0 || glob_grp_by_t[j] == glob_grp_by_t[i]) continue;
                const bool same_sid = use_coll && (truth[i].sid >= 0 && truth[i].sid == truth[j].sid);
                if (same_sid) continue;
                const double dx = truth[j].x - truth[i].x;
                const double dy = truth[j].y - truth[i].y;
                const double dz = truth[j].z - truth[i].z;
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double ir = 1.0 / std::sqrt(r2), ir3 = ir * ir * ir;
                axi += G * truth[j].mass * ir3 * dx;
                ayi += G * truth[j].mass * ir3 * dy;
                azi += G * truth[j].mass * ir3 * dz;
            }
            cref_ax[i] = axi; cref_ay[i] = ayi; cref_az[i] = azi;
        }
        for (int i = 0; i < N_tot; i++) {
            if (glob_grp_by_t[i] < 0) continue;
            double gxi = 0.0, gyi = 0.0, gzi = 0.0;
            for (int j = 0; j < N_tot; j++) {
                if (j == i || glob_grp_by_t[j] < 0 || glob_grp_by_t[j] == glob_grp_by_t[i]) continue;
                const bool same_sid = use_coll && (truth[i].sid >= 0 && truth[i].sid == truth[j].sid);
                if (same_sid) continue;
                const double dx = truth[j].x - truth[i].x;
                const double dy = truth[j].y - truth[i].y;
                const double dz = truth[j].z - truth[i].z;
                const double dax = cref_ax[j] - cref_ax[i];
                const double day = cref_ay[j] - cref_ay[i];
                const double daz = cref_az[j] - cref_az[i];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double ir = 1.0 / std::sqrt(r2), ir3 = ir * ir * ir, kv = -3.0 * ir3 * ir * ir;
                const double rda = dx * dax + dy * day + dz * daz;
                gxi += G * truth[j].mass * (ir3 * dax + kv * rda * dx);
                gyi += G * truth[j].mass * (ir3 * day + kv * rda * dy);
                gzi += G * truth[j].mass * (ir3 * daz + kv * rda * dz);
            }
            cref_gx[i] = coeff_dt2 * gxi;
            cref_gy[i] = coeff_dt2 * gyi;
            cref_gz[i] = coeff_dt2 * gzi;
        }

        Kokkos::deep_copy(d_gx, -999.0); Kokkos::deep_copy(d_gy, -999.0); Kokkos::deep_copy(d_gz, -999.0);
        fmm_let_cross_accelerations_and_gradient(dom, i0_sub, slow_loc, fast_loc, prm, coeff_dt2, d_gx, d_gy, d_gz);

        auto hc_ax = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.ax);
        auto hc_ay = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.ay);
        auto hc_az = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.az);
        auto hc_gx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gx);
        auto hc_gy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gy);
        auto hc_gz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_gz);

        double ca_rms2 = 0.0, cg_rms2 = 0.0;
        int n_act_tot = 0;
        for (int i = 0; i < N_tot; i++) {
            if (glob_grp_by_t[i] < 0) continue;
            n_act_tot++;
            ca_rms2 += cref_ax[i] * cref_ax[i] + cref_ay[i] * cref_ay[i] + cref_az[i] * cref_az[i];
            cg_rms2 += cref_gx[i] * cref_gx[i] + cref_gy[i] * cref_gy[i] + cref_gz[i] * cref_gz[i];
        }
        const double ca_rms = std::sqrt(ca_rms2 / std::max(1, n_act_tot));
        const double cg_rms = std::sqrt(cg_rms2 / std::max(1, n_act_tot));

        double cloc_da2 = 0.0, cloc_dg2 = 0.0, cloc_max_a = 0.0, cloc_max_g = 0.0;
        bool prefix_untouched = true;
        for (int k = 0; k < i0_sub; k++) {
            if (hc_gx(k) != -999.0 || hc_gy(k) != -999.0 || hc_gz(k) != -999.0) prefix_untouched = false;
        }
        for (int k = 0; k < n_sub; k++) {
            const int idx = i0_sub + k;
            const int ti = pid_to_t[h_orig(idx)];
            const double da2 = (hc_ax(idx) - cref_ax[ti]) * (hc_ax(idx) - cref_ax[ti]) +
                               (hc_ay(idx) - cref_ay[ti]) * (hc_ay(idx) - cref_ay[ti]) +
                               (hc_az(idx) - cref_az[ti]) * (hc_az(idx) - cref_az[ti]);
            const double dg2 = (hc_gx(idx) - cref_gx[ti]) * (hc_gx(idx) - cref_gx[ti]) +
                               (hc_gy(idx) - cref_gy[ti]) * (hc_gy(idx) - cref_gy[ti]) +
                               (hc_gz(idx) - cref_gz[ti]) * (hc_gz(idx) - cref_gz[ti]);
            cloc_da2 += da2;
            cloc_dg2 += dg2;
            cloc_max_a = std::max(cloc_max_a, std::sqrt(da2) / (ca_rms + 1e-30));
            cloc_max_g = std::max(cloc_max_g, std::sqrt(dg2) / (cg_rms + 1e-30));
        }
#ifdef USE_MPI
        if (MPIComm::is_distributed()) {
            MPI_Allreduce(MPI_IN_PLACE, &cloc_da2,   1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
            MPI_Allreduce(MPI_IN_PLACE, &cloc_dg2,   1, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
            MPI_Allreduce(MPI_IN_PLACE, &cloc_max_a, 1, MPI_DOUBLE, MPI_MAX, MPIComm::comm());
            MPI_Allreduce(MPI_IN_PLACE, &cloc_max_g, 1, MPI_DOUBLE, MPI_MAX, MPIComm::comm());
        }
#endif
        const double crms_a = std::sqrt(cloc_da2 / std::max(1, n_act_tot)) / (ca_rms + 1e-30);
        const double crms_g = std::sqrt(cloc_dg2 / std::max(1, n_act_tot)) / (cg_rms + 1e-30);
        if (my_rank == 0) {
            std::printf("  [LET-FMM Cross S<->F slice] rms_acc=%.3e (max=%.3e)  rms_grad=%.3e (max=%.3e)\n",
                        crms_a, cloc_max_a, crms_g, cloc_max_g);
        }
        check("LET-FMM bipartite S<->F cross acc + Pass-2 gradient on subrange match exact O(N^2)",
              prefix_untouched && crms_a < 1e-5 && cloc_max_a < 1e-4 && crms_g < 2e-5 && cloc_max_g < 4e-4);

        // 3b-bis. Mixed-order Cross LET-FMM (p = 12, p_grad = 6): 0-ulp Pass-1 cross acc vs p=12 and 0-ulp exact grad W^(6)!
        {
            FmmParams cprm_p6 = prm;  cprm_p6.p = 6; cprm_p6.p_grad = -1;
            FmmParams cprm_mx = prm;  cprm_mx.p_grad = 6;
            Kokkos::View<double*> d_cgx6("test_let_cgx6", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_cgy6("test_let_cgy6", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_cgz6("test_let_cgz6", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_cgxm("test_let_cgxm", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_cgym("test_let_cgym", std::max(1, dom.N_owned));
            Kokkos::View<double*> d_cgzm("test_let_cgzm", std::max(1, dom.N_owned));
            fmm_let_cross_accelerations_and_gradient(dom, i0_sub, slow_loc, fast_loc, cprm_p6, coeff_dt2, d_cgx6, d_cgy6, d_cgz6);
            fmm_let_cross_accelerations_and_gradient(dom, i0_sub, slow_loc, fast_loc, cprm_mx, coeff_dt2, d_cgxm, d_cgym, d_cgzm);
            auto hc_axm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.ax);
            auto hc_aym = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.ay);
            auto hc_azm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom.local.az);
            auto hc_gx6 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cgx6);
            auto hc_gy6 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cgy6);
            auto hc_gz6 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cgz6);
            auto hc_gxm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cgxm);
            auto hc_gym = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cgym);
            auto hc_gzm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cgzm);
            int cbad_a = 0, cbad_g6 = 0;
            for (int k = 0; k < n_sub; k++) {
                const int idx = i0_sub + k;
                if (std::memcmp(&hc_ax(idx), &hc_axm(idx), sizeof(double)) != 0 ||
                    std::memcmp(&hc_ay(idx), &hc_aym(idx), sizeof(double)) != 0 ||
                    std::memcmp(&hc_az(idx), &hc_azm(idx), sizeof(double)) != 0) cbad_a++;
                if (std::memcmp(&hc_gx6(idx), &hc_gxm(idx), sizeof(double)) != 0 ||
                    std::memcmp(&hc_gy6(idx), &hc_gym(idx), sizeof(double)) != 0 ||
                    std::memcmp(&hc_gz6(idx), &hc_gzm(idx), sizeof(double)) != 0) cbad_g6++;
            }
#ifdef USE_MPI
            if (MPIComm::is_distributed()) {
                MPI_Allreduce(MPI_IN_PLACE, &cbad_a,  1, MPI_INT, MPI_SUM, MPIComm::comm());
                MPI_Allreduce(MPI_IN_PLACE, &cbad_g6, 1, MPI_INT, MPI_SUM, MPIComm::comm());
            }
#endif
            check("LET-FMM cross mixed-order (p=12,p_grad=6): 0-ulp Pass-1 acc & 0-ulp exact grad W^(6)",
                  cbad_a == 0 && cbad_g6 == 0);
        }
    }

#ifdef USE_HDF5
    // 4. Striped HDF5 hyperslab write -> read roundtrip across all ranks
    {
        std::string tmp_h5 = "/tmp/rumi_domain_striped_test.h5";
        if (my_rank == 0) {
            tmp_h5 = "/tmp/rumi_domain_striped_" + std::to_string((long long)getpid()) + ".h5";
        }
#ifdef USE_MPI
        if (n_ranks > 1) {
            int len = (int)tmp_h5.size();
            MPI_Bcast(&len, 1, MPI_INT, 0, MPIComm::comm());
            tmp_h5.resize(len);
            MPI_Bcast(tmp_h5.data(), len, MPI_CHAR, 0, MPIComm::comm());
        }
#endif
        dom.write_hdf5_striped(tmp_h5, 0.125);

        DomainParticles dom2;
        const int rc = dom2.load_hdf5_striped(tmp_h5, use_coll, true);
        bool h5_ok = (rc == 0 && dom2.N_total == N_tot);
        std::map<int, RefStar> truth_by_pid;
        std::map<int, int> expected_sid_mult;
        for (const auto& s : truth) {
            truth_by_pid[s.pid] = s;
            if (s.sid >= 0) expected_sid_mult[s.sid]++;
        }
        auto hx2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom2.local.x);
        auto hy2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom2.local.y);
        auto hz2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom2.local.z);
        auto hvx2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom2.local.vx);
        auto hm2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom2.local.mass);
        auto horig2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom2.local.orig_index);
#ifdef ENABLE_COLLISIONAL
        auto hsid2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dom2.local.subsystem_id);
        std::map<int, int> sid_mult2;
#endif
        for (int i = 0; i < dom2.N_owned; i++) {
            const auto& ref = truth_by_pid[horig2(i)];
            if (hx2(i) != ref.x || hy2(i) != ref.y || hz2(i) != ref.z || hvx2(i) != ref.vx || hm2(i) != ref.mass)
                h5_ok = false;
#ifdef ENABLE_COLLISIONAL
            if (hsid2(i) != ref.sid) h5_ok = false;
            if (hsid2(i) >= 0) sid_mult2[hsid2(i)]++;
#endif
        }
#ifdef ENABLE_COLLISIONAL
        for (const auto& kv : sid_mult2) if (kv.second != expected_sid_mult[kv.first]) h5_ok = false;
#endif
        dom2.deallocate();
        if (my_rank == 0) std::filesystem::remove(tmp_h5);
        check("0-ulp striped HDF5 hyperslab write+read roundtrip + subsystem co-location", h5_ok);
    }
#endif

    dom.deallocate();
    fmm_let_release();
    fmm_release();
    return local_fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    MPIComm::init(&argc, &argv);
    Kokkos::initialize(argc, argv);
    int rc = 0;
    {
        rc = run_suite();
    }
    Kokkos::finalize();
    MPIComm::finalize();
    return rc;
}
