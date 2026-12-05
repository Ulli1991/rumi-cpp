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
