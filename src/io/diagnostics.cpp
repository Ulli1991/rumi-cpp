#include <string>
#include <map>
#include <cstdlib>
#include "diagnostics.h"
#include "constants.h"
#include "units.h"
#include "forces.h"
#include "integrator.h"
#include "mpi_comm.h"
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "post_newtonian.h"
#include "subsystem.h"
#include "kepler.h"
#include <unordered_map>
#endif
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>
#ifdef USE_MPI
#include <mpi.h>
#endif

// Global energy bookkeeping instance
EnergyBookkeeping g_energy_books;
EnergyAttribution g_eattr;
int g_step_in_progress = 0;

namespace {
int g_err_step = -1, g_adv_step = -1;
std::map<std::vector<int>, long long> g_err_n, g_adv_n;
std::vector<int> sorted_pids(const std::vector<int>& p) { std::vector<int> q(p); std::sort(q.begin(), q.end()); return q; }
}
bool subsys_err_first(const std::vector<int>& pids) {
    if (g_err_step != g_step_in_progress) {
        long long sup = 0; for (const auto& kv : g_err_n) sup += kv.second - 1;
        if (sup > 0) std::printf("SUBSYS_ERR step %d: %lld more lines of the same subsystems suppressed\n", g_err_step, sup);
        g_err_n.clear(); g_err_step = g_step_in_progress;
    }
    return ++g_err_n[sorted_pids(pids)] == 1;
}
bool subsys_advance_count(const std::vector<int>& pids, double dt, double a, double e, int type) {
#ifdef ENABLE_COLLISIONAL
    if (g_collisional.subsys_advance_limit <= 0) return false;
    if (g_adv_step != g_step_in_progress) { g_adv_n.clear(); g_adv_step = g_step_in_progress; }
    const long long n = ++g_adv_n[sorted_pids(pids)];
    if (n <= g_collisional.subsys_advance_limit) return false;
    std::string ps; for (int q : pids) ps += " " + std::to_string(q);
    std::printf("SUBSYS_ADVANCE_LIMIT: step %d, subsystem type %d pids%s advanced %lld times in one top-level step (limit %lld), "
                "last dt %.3e Myr, a %.4e pc, e %.6f: stopping\n", g_step_in_progress, type, ps.c_str(), n,
                (long long)g_collisional.subsys_advance_limit, dt * TIME_UNIT_MYR, a, e);
    return true;
#else
    (void)pids; (void)dt; (void)a; (void)e; (void)type; (void)g_adv_step; (void)g_adv_n;
    return false;
#endif
}

// ==========================================================================
// Tiled GPU potential energy computation (shared-memory, TILE_SIZE tiles)
// Computes PE for i in [i_start, i_start+i_count) against all j > i. A team starts at the tile holding j = r0 + 1
// (r0 its first row) instead of tile 0: the skipped tiles held only j <= i, which added nothing, so every row's sum
// (same j, same order) and the reduction are bit-identical to the full loop, at half the work (AUDIT G row 3)
// ==========================================================================
namespace {
// One launch of the tiled PE kernel on the instance `ex`, reduced into `result` (a scalar or a rank-0 view).
// The reduction (block partials, inter-block tree) depends only on the launch shape, not on the stream, so a
// launch on any instance gives the same bits for the same rows
template <bool SPLINE = false, class Exec, class Result>
void pe_tiled_launch(const Exec& ex, const Particles& p, double G, double soft2, int i_start, int i_count,
                     Result&& result) {
    const int N = p.N;
    const Softening soft = g_softening;
    auto px = p.x; auto py = p.y; auto pz = p.z;
    auto pm = p.mass;

    if constexpr (std::is_same_v<Exec, Kokkos::DefaultHostExecutionSpace>) {
        // Host / OpenMP fast path: TILE_SIZE == 1 on host backends, so team_barrier() inside an inner j-loop
        // serialized SIMD and added 2N barriers per row. Stream contiguous SoA pointers directly per row i,
        // keeping Kokkos's deterministic static RangePolicy reduction over [0, i_count) for 0-ulp rank parity.
        const double* __restrict__ xp = px.data();
        const double* __restrict__ yp = py.data();
        const double* __restrict__ zp = pz.data();
        const double* __restrict__ mp = pm.data();
        Kokkos::parallel_reduce("pe_host", Kokkos::RangePolicy<Exec>(ex, 0, i_count),
            KOKKOS_LAMBDA(int ii, double& lPE) {
                const int i = i_start + ii;
                (void)soft; (void)soft2; (void)N; (void)G;
                const double xi = xp[i], yi = yp[i], zi = zp[i], gmi = -G * mp[i];
                double row_sum = 0.0;
                if constexpr (SPLINE) {
                    for (int j = i + 1; j < N; j++) {
                        const double dx = xp[j] - xi, dy = yp[j] - yi, dz = zp[j] - zi;
                        row_sum += mp[j] * soft.spline_w(dx * dx + dy * dy + dz * dz);
                    }
                } else {
                    #pragma omp simd reduction(+:row_sum)
                    for (int j = i + 1; j < N; j++) {
                        const double dx = xp[j] - xi, dy = yp[j] - yi, dz = zp[j] - zi;
                        row_sum += mp[j] / std::sqrt(dx * dx + dy * dy + dz * dz + soft2);
                    }
                }
                lPE += gmi * row_sum;
            }, result);
        return;
    }

    using team_policy = Kokkos::TeamPolicy<Exec>;
    using member_type = typename team_policy::member_type;
    using scratch_space = typename Exec::scratch_memory_space;

    // Tile: x,y,z,m per j-particle
    size_t scratch_size = TILE_SIZE * 4 * sizeof(double);
    int num_teams = (i_count + TILE_SIZE - 1) / TILE_SIZE;

    Kokkos::parallel_reduce("pe_tiled",
        team_policy(ex, num_teams, TILE_SIZE).set_scratch_size(0, Kokkos::PerTeam(scratch_size)),
        KOKKOS_LAMBDA(const member_type& team, double& lPE) {
            int i = i_start + team.league_rank() * TILE_SIZE + team.team_rank();
            (void)soft; (void)soft2; (void)N; (void)G;

            Kokkos::View<double*, scratch_space, Kokkos::MemoryUnmanaged>
                tile(team.team_scratch(0), TILE_SIZE * 4);

            double xi = 0, yi = 0, zi = 0, mi = 0;
            if (i < i_start + i_count) {
                xi = px(i); yi = py(i); zi = pz(i); mi = pm(i);
            }

            double pe_i = 0;
            const int r0 = i_start + team.league_rank() * TILE_SIZE;
            for (int tile_start = ((r0 + 1) / TILE_SIZE) * TILE_SIZE; tile_start < N; tile_start += TILE_SIZE) {
                int tile_end = (tile_start + TILE_SIZE < N) ? tile_start + TILE_SIZE : N;
                int tile_count = tile_end - tile_start;

                // Collaborative tile load
                int t = team.team_rank();
                if (t < tile_count) {
                    int idx = tile_start + t;
                    int base = t * 4;
                    tile(base)     = px(idx);
                    tile(base + 1) = py(idx);
                    tile(base + 2) = pz(idx);
                    tile(base + 3) = pm(idx);
                }
                team.team_barrier();

                if (i < i_start + i_count) {
                    for (int jt = 0; jt < tile_count; jt++) {
                        int j = tile_start + jt;
                        if (j <= i) continue;  // unique pairs only (j > i)
                        int jb = jt * 4;
                        double dx = tile(jb)     - xi;
                        double dy = tile(jb + 1) - yi;
                        double dz = tile(jb + 2) - zi;
                        double mj = tile(jb + 3);
                        if constexpr (SPLINE) {
                            pe_i -= G * mi * mj * soft.spline_w(dx*dx + dy*dy + dz*dz);
                        } else {
                            double inv_r = fast_rsqrt(dx*dx + dy*dy + dz*dz + soft2);
                            pe_i -= G * mi * mj * inv_r;
                        }
                    }
                }
                team.team_barrier();
            }
            lPE += pe_i;
        }, result);
}
}  // namespace

double compute_potential_energy_tiled(const Particles& p, double G, double soft2,
                                      int i_start, int i_count) {
    if ((i_count + TILE_SIZE - 1) / TILE_SIZE <= 0) return 0.0;
    double PE = 0;
    if (g_softening.spline && soft2 > 0.0)
        pe_tiled_launch<true>(Kokkos::DefaultExecutionSpace(), p, G, soft2, i_start, i_count, PE);
    else
        pe_tiled_launch(Kokkos::DefaultExecutionSpace(), p, G, soft2, i_start, i_count, PE);
    return PE;
}

// ==========================================================================
// Compute PE distributed across MPI ranks (tiled kernel + allreduce)
// ==========================================================================
// ==========================================================================
// Potential energy as the sum of PE_BLOCKS fixed row blocks of the triangle (about equal pair counts: N - b_k =
// N sqrt(1 - k / PE_BLOCKS)), each block summed by compute_potential_energy_tiled and the block sums added in block
// order. With MPI each rank computes a contiguous range of blocks and the per-block sums are allreduced (one
// nonzero term per block, so the sum is exact) before the ordered addition: every rank count, 1 included, gives
// the same bits (research_notes/rumi-cpp/SCALING_DESIGN.md sec. 6.1). Before 2026-10-12 the partial sums depended on the rank count, so the
// printed |dE/E| differed in the 7th digit between 1 and 4 ranks while the trajectories were identical.
// ==========================================================================
namespace {
constexpr int PE_BLOCKS = 64;
// Concurrent block launches (device backends only; NBODY_PE_STREAMS=0: one after the other on the default stream,
// same bits). On a host backend the reduction order depends on the threads an instance owns, so it stays serial
bool pe_streams_enabled() {
    if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>) {
        return false;
    } else {
        static const bool on = [] { const char* v = std::getenv("NBODY_PE_STREAMS"); return !(v && v[0] == '0'); }();
        return on;
    }
}
// One execution-space instance (stream) per block, created on first use and released before Kokkos::finalize
std::vector<Kokkos::DefaultExecutionSpace>& pe_instances() {
    static std::vector<Kokkos::DefaultExecutionSpace> ex;
    if (ex.empty()) {
        ex = Kokkos::Experimental::partition_space(Kokkos::DefaultExecutionSpace(), std::vector<int>(PE_BLOCKS, 1));
        Kokkos::push_finalize_hook([] { ex.clear(); });
    }
    return ex;
}
Kokkos::View<double*>& pe_block_results() {
    static Kokkos::View<double*> v;
    if (v.extent(0) == 0) {
        v = Kokkos::View<double*>("pe_block_sums", PE_BLOCKS);
        Kokkos::push_finalize_hook([] { v = Kokkos::View<double*>(); });
    }
    return v;
}
int pe_block_bound(int N, int k) {
    if (k <= 0) return 0;
    if (k >= PE_BLOCKS) return N;
    const int b = N - (int)std::lround(N * std::sqrt(1.0 - (double)k / PE_BLOCKS));
    return std::min(std::max(b, 0), N);
}
Kokkos::View<double*>& pe_fmm_phi_buf(int n) {
    static Kokkos::View<double*> v;
    if ((int)v.extent(0) < n) {
        v = Kokkos::View<double*>("pe_fmm_phi", n);
        static bool registered = false;
        if (!registered) {
            Kokkos::push_finalize_hook([] { v = Kokkos::View<double*>(); });
            registered = true;
        }
    }
    return v;
}
double pe_fixed_blocks(const Particles& p, double G, double soft2) {
    const int N = p.N;
    if (N <= 1) return 0.0;
    int k0 = 0, k1 = PE_BLOCKS;
#ifdef USE_MPI
    const int n_ranks = MPIComm::size(), r = MPIComm::rank();
    if (n_ranks > 1) { k0 = (int)((long long)r * PE_BLOCKS / n_ranks); k1 = (int)((long long)(r + 1) * PE_BLOCKS / n_ranks); }
#endif
    std::vector<double> blk(PE_BLOCKS, 0.0);
    if (use_fmm_potential_for(N)) {
        const int s_lo = pe_block_bound(N, k0), s_hi = pe_block_bound(N, k1);
        auto& phi = pe_fmm_phi_buf(N);
        fmm_potential_range(p, 0, N, G, soft2, phi, s_lo, s_hi - s_lo);
        if (s_hi > s_lo) {
            auto h_phi = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), Kokkos::subview(phi, Kokkos::make_pair(s_lo, s_hi)));
            auto h_m = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), Kokkos::subview(p.mass, Kokkos::make_pair(s_lo, s_hi)));
            for (int k = k0; k < k1; k++) {
                const int b0 = pe_block_bound(N, k), b1 = pe_block_bound(N, k + 1);
                double s = 0.0;
                for (int i = b0; i < b1; i++) s += 0.5 * h_m(i - s_lo) * h_phi(i - s_lo);
                blk[k] = s;
            }
        }
#ifdef USE_MPI
        if (n_ranks > 1) {
            std::vector<double> all(PE_BLOCKS, 0.0);
            MPI_Allreduce(blk.data(), all.data(), PE_BLOCKS, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
            blk.swap(all);
        }
#endif
        double PE = 0.0;
        for (double v : blk) PE += v;
        return PE;
    }
    if (pe_streams_enabled()) {
        // Device: the blocks' launches run concurrently, one stream each (a block alone fills ~7 of the 108 A100
        // SMs: 64 launches one after the other took 0.4 s per evaluation at 50k). Each launch is the one above,
        // reduced into its own device slot, so every block sum and the ordered addition keep their bits
        auto& ex = pe_instances();
        auto& d_blk = pe_block_results();
        Kokkos::DefaultExecutionSpace().fence("pe_fixed_blocks: particles ready");
        for (int k = k0; k < k1; k++) {
            const int b0 = pe_block_bound(N, k), b1 = pe_block_bound(N, k + 1);
            if (b1 > b0) {
                if (g_softening.spline && soft2 > 0.0)
                    pe_tiled_launch<true>(ex[k], p, G, soft2, b0, b1 - b0, Kokkos::subview(d_blk, k));
                else
                    pe_tiled_launch(ex[k], p, G, soft2, b0, b1 - b0, Kokkos::subview(d_blk, k));
            }
        }
        for (int k = k0; k < k1; k++) ex[k].fence("pe_fixed_blocks: block sums");
        auto h_blk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_blk);
        for (int k = k0; k < k1; k++)
            if (pe_block_bound(N, k + 1) > pe_block_bound(N, k)) blk[k] = h_blk(k);
    } else {
        for (int k = k0; k < k1; k++) {
            const int b0 = pe_block_bound(N, k), b1 = pe_block_bound(N, k + 1);
            if (b1 > b0) blk[k] = compute_potential_energy_tiled(p, G, soft2, b0, b1 - b0);
        }
    }
#ifdef USE_MPI
    if (n_ranks > 1) {
        std::vector<double> all(PE_BLOCKS, 0.0);
        MPI_Allreduce(blk.data(), all.data(), PE_BLOCKS, MPI_DOUBLE, MPI_SUM, MPIComm::comm());
        blk.swap(all);
    }
#endif
    double PE = 0.0;
    for (double v : blk) PE += v;
    return PE;
}
}  // namespace

static double compute_potential_energy_distributed(const Particles& p, double G, double soft2) {
    return pe_fixed_blocks(p, G, soft2);
}

// PE for the per-step energy check (compute_total_energy): the same fixed blocks, split over the ranks
double compute_potential_energy_split(const Particles& p, double G, double soft2) {
    return pe_fixed_blocks(p, G, soft2);
}

namespace {
struct KPLSum {
    double ke = 0, px = 0, py = 0, pz = 0, lx = 0, ly = 0, lz = 0;
    KOKKOS_INLINE_FUNCTION KPLSum& operator+=(const KPLSum& o) {
        ke += o.ke; px += o.px; py += o.py; pz += o.pz;
        lx += o.lx; ly += o.ly; lz += o.lz;
        return *this;
    }
};
}  // namespace

DiagnosticState compute_diagnostics(const Particles& p, double G, double soft2, const double* pe_known) {
    const int N = p.N;
    auto px = p.x; auto py = p.y; auto pz = p.z;
    auto pvx = p.vx; auto pvy = p.vy; auto pvz = p.vz;
    auto pm = p.mass;

    // Kinetic energy + momentum + angular momentum (fused single O(N) pass instead of 7 separate sweeps)
    KPLSum kpl{};
    Kokkos::parallel_reduce("diag_kpl", N,
        KOKKOS_LAMBDA(int i, KPLSum& s) {
            const double m = pm(i);
            const double x = px(i), y = py(i), z = pz(i);
            const double vx = pvx(i), vy = pvy(i), vz = pvz(i);
            s.ke += 0.5 * m * (vx * vx + vy * vy + vz * vz);
            s.px += m * vx;
            s.py += m * vy;
            s.pz += m * vz;
            s.lx += m * (y * vz - z * vy);
            s.ly += m * (z * vx - x * vz);
            s.lz += m * (x * vy - y * vx);
        }, kpl);
    const double KE = kpl.ke, Px = kpl.px, Py = kpl.py, Pz = kpl.pz;
    const double Lx = kpl.lx, Ly = kpl.ly, Lz = kpl.lz;

    // Potential energy: tiled GPU kernel + MPI-distributed
    double PE = pe_known ? *pe_known : compute_potential_energy_distributed(p, G, soft2);

    Kokkos::fence("diagnostics.cpp:156");

    DiagnosticState d{};
    d.KE = KE; d.PE = PE; d.E_total = KE + PE;
    d.Px = Px; d.Py = Py; d.Pz = Pz;
    d.Lx = Lx; d.Ly = Ly; d.Lz = Lz;

    // Note: PN1 energy diagnostic (pn1_energy) removed — host-side O(N²) is
    // prohibitively slow for large N. PN forces in the integrator are unaffected.

    return d;
}

static double vec_mag(double x, double y, double z) {
    return std::sqrt(x*x + y*y + z*z);
}

static double g_dE_rel_max = 0.0;
void note_dE_rel(double abs_dE) { if (abs_dE > g_dE_rel_max) g_dE_rel_max = abs_dE; }
double dE_rel_max() { return g_dE_rel_max; }

void compute_errors(const DiagnosticState& cur, const DiagnosticState& ini,
                    const Particles& p, bool is_cluster,
                    double& dE, double& dP, double& dL) {
    (void)is_cluster;
    // Conserved quantity: E_total + all energy sinks (GW, mergers, escapers, SSE mass loss)
    double E_cur = cur.E_total;
    double E_ini = ini.E_total;
#ifdef ENABLE_COLLISIONAL
    if (g_collisional.enabled) {
        E_cur += g_energy_books.total_sink();
    }
#endif
    dE = (E_ini != 0.0) ? std::fabs((E_cur - E_ini) / E_ini) : 0.0;
    note_dE_rel(dE);

    // For systems initialized in the COM frame (binary/triple tests), P0 ≈ 0
    // and |dP/P0| is meaningless. Use |dP|/M (absolute drift per unit mass) instead.
    {
        double M_total = 0.0;
        auto pm = p.mass;
        Kokkos::parallel_reduce("diag_mtot", p.N, KOKKOS_LAMBDA(int i, double& s) { s += pm(i); }, M_total);
        double dpx = cur.Px - ini.Px, dpy = cur.Py - ini.Py, dpz = cur.Pz - ini.Pz;
#ifdef ENABLE_COLLISIONAL
        if (g_collisional.enabled) {
            dpx += g_energy_books.P_sink[0]; dpy += g_energy_books.P_sink[1]; dpz += g_energy_books.P_sink[2];
        }
#endif
        dP = vec_mag(dpx, dpy, dpz) / M_total;
    }

    double Lx = cur.Lx, Ly = cur.Ly, Lz = cur.Lz;
#ifdef ENABLE_COLLISIONAL
    if (g_collisional.enabled) {
        Lx += g_energy_books.L_sink[0]; Ly += g_energy_books.L_sink[1]; Lz += g_energy_books.L_sink[2];
    }
#endif
    double L0_mag = vec_mag(ini.Lx, ini.Ly, ini.Lz);
    double L_mag  = vec_mag(Lx, Ly, Lz);
    dL = (L0_mag > 0.0) ? std::fabs((L_mag - L0_mag) / L0_mag) : 0.0;
}

void print_timebin_table(const Particles& p, const std::vector<double>& levels,
                         double dE, double dP, double dL,
                         double t_myr, int step, bool is_cluster) {
    (void)is_cluster;
    int nl = (int)levels.size();

    // Mirror level to host for counting
    auto h_level = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.level);

    std::vector<int> counts(nl, 0);
    for (int i = 0; i < p.N; i++) {
        if (h_level(i) >= 0 && h_level(i) < nl)
            counts[h_level(i)]++;
    }

    const char* p_label = "|dP|/M [km/s]";

    const char* e_label = "|dE/E|";

    const char* dt_label = g_units.dimensionless ? "dt [TU] " : "dt [Myr]";
    const char* t_label  = g_units.dimensionless ? "Time [TU]" : "Time [Myr]";
    std::printf("  %-6s %14s %6s   %12s %14s %12s %14s %8s\n",
                "Level", dt_label, "count", e_label, p_label, "|dL/L|", t_label, "Step");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    // Find last populated level
    int last_pop = 0;
    for (int l = nl - 1; l >= 0; l--) {
        if (counts[l] > 0) { last_pop = l; break; }
    }

    for (int l = 0; l <= last_pop; l++) {
        double dt_myr = levels[l] * g_units.time_unit_myr;
        std::printf("  L%-5d %14.6e %6d", l, dt_myr, counts[l]);
        if (l == 0 && dE >= 0.0) {
            std::printf("   %12.6e %14.6e %12.6e %14.6f %8d", dE, dP, dL, t_myr, step);
        }
        std::printf("\n");
    }
    std::printf("\n");
}

#ifdef ENABLE_COLLISIONAL
// NBODY_ESPLIT=1 (diagnosis of the dense-core energy floor): total energy and the internal energy of a fixed list
// of binaries (the bound two-body subsystems at the first call), both direct sums on the host
static void energy_split(const Particles& p, double G) {
    static std::vector<std::pair<int, int>> fixed;
    auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
    auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
    auto h_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
    auto h_vx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vx);
    auto h_vy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vy);
    auto h_vz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vz);
    auto h_m = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.mass);
    auto h_pid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.particle_id);
    const int N = p.N;
    std::unordered_map<int, int> idx;
    for (int i = 0; i < N; i++) idx[h_pid(i)] = i;
    if (fixed.empty())
        for (const auto& sub : g_subsystem_mgr.active)
            if (sub.n_bodies == 2 && sub.type == SubsystemType::BINARY) fixed.push_back({sub.particle_ids[0], sub.particle_ids[1]});
    long double T = 0, U = 0, Eint = 0;
    for (int i = 0; i < N; i++) {
        T += 0.5L * h_m(i) * (h_vx(i) * h_vx(i) + h_vy(i) * h_vy(i) + h_vz(i) * h_vz(i));
        for (int j = i + 1; j < N; j++) {
            double dx = h_x(j) - h_x(i), dy = h_y(j) - h_y(i), dz = h_z(j) - h_z(i);
            U -= (long double)G * h_m(i) * h_m(j) / std::sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    for (auto [a, b] : fixed) {
        auto ia = idx.find(a), ib = idx.find(b);
        if (ia == idx.end() || ib == idx.end()) continue;
        int i = ia->second, j = ib->second;
        double m1 = h_m(i), m2 = h_m(j), mu = m1 * m2 / (m1 + m2);
        double dvx = h_vx(j) - h_vx(i), dvy = h_vy(j) - h_vy(i), dvz = h_vz(j) - h_vz(i);
        double dx = h_x(j) - h_x(i), dy = h_y(j) - h_y(i), dz = h_z(j) - h_z(i);
        Eint += 0.5L * mu * (dvx * dvx + dvy * dvy + dvz * dvz) - (long double)G * m1 * m2 / std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    std::printf("ESPLIT E_total %.17Le E_int_fixed_binaries %.17Le (%zu binaries)\n", T + U, Eint, fixed.size());
}

void print_subsystem_diagnostics(const Particles& p, double G) {
    if (std::getenv("NBODY_ESPLIT")) energy_split(p, G);
    if (g_subsystem_mgr.active.empty()) return;

    // Mirror particle data to host (once)
    auto h_x  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
    auto h_y  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
    auto h_z  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
    auto h_vx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vx);
    auto h_vy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vy);
    auto h_vz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.vz);
    auto h_m  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.mass);
    auto h_pid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.particle_id);
    auto h_spin = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.spin_vec);
    auto h_stype = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.stellar_type);

    // Build pid -> array index map
    std::unordered_map<int, int> pid_to_idx;
    for (int i = 0; i < p.N; i++) pid_to_idx[h_pid(i)] = i;

    std::printf("  Subsystem orbital elements:\n");
    std::printf("  %-4s %-6s %3s %12s %12s %12s %12s %12s %10s %10s %8s\n",
                "ID", "Type", "N", "a [pc]", "e", "omega [rad]",
                "P [yr]", "r_peri [pc]", "|chi_1|", "|chi_2|", "S.L/|S||L|");
    std::printf("  ");
    for (int i = 0; i < 117; i++) std::printf("-");
    std::printf("\n");

    for (const auto& sub : g_subsystem_mgr.active) {
        // Type label
        const char* type_str = "???";
        switch (sub.type) {
            case SubsystemType::BINARY:          type_str = "BIN"; break;
            case SubsystemType::FLYBY:           type_str = "FLY"; break;
            case SubsystemType::TRIPLE_STABLE:   type_str = "TRI_S"; break;
            case SubsystemType::TRIPLE_UNSTABLE: type_str = "TRI_U"; break;
            case SubsystemType::MULTIPLET:       type_str = "MULTI"; break;
        }

        if (sub.n_bodies < 2 || sub.particle_ids.size() < 2) continue;

        // Identify the inner pair
        int pid0, pid1;
        if (sub.type == SubsystemType::TRIPLE_STABLE && sub.inner_binary_id >= 0 &&
            sub.particle_ids.size() >= 3) {
            // For stable triples, inner binary is particle_ids[0], [1] by convention
            // (set during detection with inner_binary_id)
            pid0 = sub.particle_ids[0];
            pid1 = sub.particle_ids[1];
        } else {
            pid0 = sub.particle_ids[0];
            pid1 = sub.particle_ids[1];
        }

        auto it0 = pid_to_idx.find(pid0);
        auto it1 = pid_to_idx.find(pid1);
        if (it0 == pid_to_idx.end() || it1 == pid_to_idx.end()) continue;
        int i0 = it0->second, i1 = it1->second;

        double m1 = h_m(i0), m2 = h_m(i1);
        double mu = G * (m1 + m2);

        // Relative position and velocity
        double r[3] = { h_x(i1) - h_x(i0), h_y(i1) - h_y(i0), h_z(i1) - h_z(i0) };
        double v[3] = { h_vx(i1) - h_vx(i0), h_vy(i1) - h_vy(i0), h_vz(i1) - h_vz(i0) };

        auto oe = cartesian_to_elements(r, v, mu);

        double r_peri = oe.a * (1.0 - oe.e);
        double P_yr = oe.period * TIME_UNIT_YR;

        // Spin magnitudes for BH-BH pairs (stellar_type == 14)
        double chi1 = -1.0, chi2 = -1.0;
        double sdotl = -99.0;  // sentinel for "not applicable"
        bool is_bh_pair = (h_stype(i0) == 14 && h_stype(i1) == 14);
        if (is_bh_pair) {
            double s1[3] = { h_spin(i0, 0), h_spin(i0, 1), h_spin(i0, 2) };
            double s2[3] = { h_spin(i1, 0), h_spin(i1, 1), h_spin(i1, 2) };
            chi1 = std::sqrt(s1[0]*s1[0] + s1[1]*s1[1] + s1[2]*s1[2]);
            chi2 = std::sqrt(s2[0]*s2[0] + s2[1]*s2[1] + s2[2]*s2[2]);

            // Orbital angular momentum direction L_hat
            double Lx = r[1]*v[2] - r[2]*v[1];
            double Ly = r[2]*v[0] - r[0]*v[2];
            double Lz = r[0]*v[1] - r[1]*v[0];
            double Lmag = std::sqrt(Lx*Lx + Ly*Ly + Lz*Lz);

            // Total spin S = m1^2 * chi1_vec + m2^2 * chi2_vec (dimensionless convention)
            double Sx = m1*m1*s1[0] + m2*m2*s2[0];
            double Sy = m1*m1*s1[1] + m2*m2*s2[1];
            double Sz = m1*m1*s1[2] + m2*m2*s2[2];
            double Smag = std::sqrt(Sx*Sx + Sy*Sy + Sz*Sz);

            if (Lmag > 0 && Smag > 0) {
                sdotl = (Sx*Lx + Sy*Ly + Sz*Lz) / (Smag * Lmag);
            }
        }

        // Print main line
        if (sub.type == SubsystemType::FLYBY) {
            std::printf("  %-4d %-6s %3d %12s %12s %12s %12s %12s %10s %10s %8s\n",
                        sub.id, type_str, sub.n_bodies,
                        "--", "--", "--", "--", "--", "--", "--", "--");
        } else {
            std::printf("  %-4d %-6s %3d %12.4e %12.4e %12.4e %12.4e %12.4e",
                        sub.id, type_str, sub.n_bodies,
                        oe.a, oe.e, oe.omega, P_yr, r_peri);
            if (is_bh_pair) {
                std::printf(" %10.4f %10.4f %8.4f", chi1, chi2, sdotl);
            } else {
                std::printf(" %10s %10s %8s", "--", "--", "--");
            }
            std::printf("\n");
        }

        // For triples: print outer orbit on a second line
        if ((sub.type == SubsystemType::TRIPLE_STABLE ||
             sub.type == SubsystemType::TRIPLE_UNSTABLE) &&
            sub.particle_ids.size() >= 3 && sub.outer_companion_pid >= 0) {
            int pid_out = sub.outer_companion_pid;
            auto it_out = pid_to_idx.find(pid_out);
            if (it_out != pid_to_idx.end()) {
                int i_out = it_out->second;
                // CM of inner binary
                double mtot_in = m1 + m2;
                double cx = (m1*h_x(i0) + m2*h_x(i1)) / mtot_in;
                double cy = (m1*h_y(i0) + m2*h_y(i1)) / mtot_in;
                double cz = (m1*h_z(i0) + m2*h_z(i1)) / mtot_in;
                double cvx = (m1*h_vx(i0) + m2*h_vx(i1)) / mtot_in;
                double cvy = (m1*h_vy(i0) + m2*h_vy(i1)) / mtot_in;
                double cvz = (m1*h_vz(i0) + m2*h_vz(i1)) / mtot_in;

                double r_out[3] = { h_x(i_out) - cx, h_y(i_out) - cy, h_z(i_out) - cz };
                double v_out[3] = { h_vx(i_out) - cvx, h_vy(i_out) - cvy, h_vz(i_out) - cvz };
                double mu_out = G * (mtot_in + h_m(i_out));

                auto oe_out = cartesian_to_elements(r_out, v_out, mu_out);
                std::printf("  %4s outer: %3s %12.4e %12.4e\n",
                            "", "", oe_out.a, oe_out.e);
            }
        }
    }
    std::printf("\n");
    std::fflush(stdout);
}
#endif

void print_final(const DiagnosticState& cur, const DiagnosticState& ini,
                 const Particles& p, const std::vector<double>& /*levels*/,
                 bool is_cluster, double wall_sec, int steps,
                 const char* const* names) {
    double dE, dP, dL;
    compute_errors(cur, ini, p, is_cluster, dE, dP, dL);

    std::printf("\n");
    std::printf("============================================================\n");
    std::printf("RESULTS\n");
    std::printf("============================================================\n");

    std::printf("|dE/E0| = %.15e\n", dE);
    std::printf("max |dE/E0| = %.15e (prints, snapshots, restart checks)\n", dE_rel_max());
    std::printf("|dP|/M  = %.15e km/s\n", dP);
    std::printf("|dL/L0| = %.15e\n", dL);
#ifdef ENABLE_COLLISIONAL
    if (g_collisional.enabled) {
        // E_pn1 computed but not printed (Newtonian E_total only)
        if (g_energy_books.E_gw != 0.0)
            std::printf("E_gw    = %.15e (cumulative GW losses)\n", g_energy_books.E_gw);
        if (g_energy_books.E_merge != 0.0)
            std::printf("E_merge = %.15e (merger dissipation)\n", g_energy_books.E_merge);
        if (g_energy_books.E_escape != 0.0)
            std::printf("E_esc   = %.15e (escaper removal)\n", g_energy_books.E_escape);
        if (g_energy_books.E_sd != 0.0)
            std::printf("E_sd    = %.15e (SDAR slow-down)\n", g_energy_books.E_sd);
        if (g_energy_books.E_sse != 0.0)
            std::printf("E_sse   = %.15e (stellar mass loss)\n", g_energy_books.E_sse);
    }
#endif

    std::printf("\nWall: %.4fs, Steps: %d", wall_sec, steps);
    if (steps > 0) std::printf(", %.4fms/step", wall_sec / steps * 1000.0);
    std::printf("\n");

    // Mirror data to host for printing
    auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.x);
    auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.y);
    auto h_z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.z);
    auto h_orig = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.orig_index);

    if (p.N <= 10 && names != nullptr) {
        std::printf("\nPositions (pc):\n");
        std::vector<int> cur_pos(p.N);
        for (int i = 0; i < p.N; i++) cur_pos[h_orig(i)] = i;
        for (int orig = 0; orig < p.N; orig++) {
            int i = cur_pos[orig];
            double ppx = h_x(i);
            double ppy = h_y(i);
            double ppz = h_z(i);
            double r = std::sqrt(ppx*ppx + ppy*ppy + ppz*ppz);
            std::printf("  %-10s: (%12.6e,%12.6e,%12.6e) r=%.6e\n",
                        names[orig], ppx, ppy, ppz, r);
        }
    } else if (p.N > 10) {
        std::printf("\nPosition statistics (pc):\n");
        double r_min = 1e30, r_max = 0, r_sum = 0;
        for (int i = 0; i < p.N; i++) {
            double ppx = h_x(i);
            double ppy = h_y(i);
            double ppz = h_z(i);
            double r = std::sqrt(ppx*ppx + ppy*ppy + ppz*ppz);
            if (r < r_min) r_min = r;
            if (r > r_max) r_max = r;
            r_sum += r;
        }
        std::printf("  r_min=%.4f, r_max=%.4f, r_mean=%.4f\n",
                    r_min, r_max, r_sum / p.N);
    }

#ifdef ENABLE_COLLISIONAL
    if (g_collisional.enabled && !g_subsystem_mgr.active.empty()) {
        std::printf("\n");
        print_subsystem_diagnostics(p, g_collisional.G);
    }
#endif

    std::printf("\nDone!\n");
}
