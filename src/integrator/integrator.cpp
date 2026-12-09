#include "n2_sinkset.h"
#include "small_for.h"
#include "lean_sync.h"
#include "integrator_internal.h"
#include "hhs_counters.h"
#include "forces.h"
#include "timestep.h"
#include "constants.h"
#include "mpi_comm.h"
#include "profiling.h"
#include "tree.h"
#include "fmm.h"
#include "fmm_let.h"
#include "domain_particles.h"
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "subsystem.h"
#include "stellar_cache.h"
#include "post_newtonian.h"
#include "mergers.h"
#include "diagnostics.h"
#include "stall.h"
#include "cm_tide.h"
#endif
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Global profiler instance
StepProfiler g_profiler;
SubsetHistogram g_subset_hist;

// HHS recursion debug counters
HHSCounters g_hhs_counters;

// Serial N² GPU threshold: skip MPI, compute full N² locally (no tree)
int serial_n2_gpu = 0;

// Serial N² CPU threshold: use CPU serial loops for full N²
int host_subtree_max = 64;

// Fused force+gradient: use stale accelerations to compute gradient in same N² pass as force

bool use_integer_positions = false;
double int_pos_scale = 0.0;
double int_pos_inv_scale = 0.0;

bool use_nonblocking_mpi = false;

// symmetric_timesteps removed — always enabled (hardcoded true)

// Barnes-Hut tree configuration
bool use_tree = false;
bool hhs_cc = false;
int hhs_cc_max = -1;   // -1: SERIAL_N2_GPU
int hhs_cc_min = 0;
int tree_threshold = 10000;
double tree_theta = 0.5;
bool tree_grad_dipole = true;
int tree_n_leaf = 32;
int tree_n_group = 64;

bool use_fmm = false;
int fmm_threshold = 10000;
int fmm_order = 8;
int fmm_grad_order = -1;
double fmm_theta = 0.5;
int fmm_n_leaf = 64;
int fmm_grid_rotations = 0;
int fmm_hhs_mode = 0;
double fmm_min_far_sep = 0.0;
int fmm_potential_mode = 1;   // 0 = off, 1 = auto (N >= 100000), 2 = on (N >= FMM_THRESHOLD)

bool use_fmm_potential_for(int n) {
    if (!use_fmm || fmm_potential_mode <= 0) return false;
    const int min_n = (fmm_potential_mode >= 2) ? std::max(1, fmm_threshold) : std::max(100000, fmm_threshold);
    return n >= min_n;
}

// Global tree instance (rebuilt each top-level step)
Octree g_octree;

bool can_reuse_slow_forces(const Particles& p) {
    if (force_err_enabled()) return false;
#ifdef ENABLE_COLLISIONAL
    if (p.collisional && cm_tide::enabled()) return false;
#else
    (void)p;
#endif
    return true;
}

namespace {

// Per-depth slow-bulk self-acceleration cache across HHS midpoint fast substeps (FROST Algorithm 3/4 Step 2 -> Step 6).
// Between the closing dt/6 kick of Step 2's fsi_step(S) and the opening dt/6 kick of Step 6's fsi_step(S), slow
// positions x_S are completely invariant (Steps 3 & 5 only touch fast particles [fast_start, fast_start+fast_count),
// and Step 4 only kicks velocities while overwriting p.ax..az with S<->F cross-accelerations). Saving p.ax..az on S
// after Step 2 and restoring before Step 6 when no fast mergers removed particles (and when neither force_err nor
// cm_tide mutated accelerations/member positions) eliminates an exact duplicate O(N_slow^2) self-force pass at every
// active HHS depth with 0-ulp bitwise identity.
struct SlowAccSlot {
    Kokkos::View<double*> d_buf;
    std::vector<double> h_buf;
};
std::vector<SlowAccSlot> g_slow_acc_cache;

void slow_acc_cache_release() {
    g_slow_acc_cache.clear();
    g_slow_acc_cache.shrink_to_fit();
}

void save_slow_acc(int depth, const Particles& p, int start, int count) {
    if (count <= 0) return;
    if ((int)g_slow_acc_cache.size() <= depth) g_slow_acc_cache.resize(depth + 1);
    SlowAccSlot& s = g_slow_acc_cache[depth];
    const size_t need = 3 * (size_t)count;
    double* dst = nullptr;
    if (host_exec()) {
        if (s.h_buf.size() < need) s.h_buf.resize(need);
        dst = s.h_buf.data();
    } else {
        if (s.d_buf.extent(0) < need)
            s.d_buf = Kokkos::View<double*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "hhs_slow_acc"), need);
        dst = s.d_buf.data();
    }
    RawView ox{dst}, oy{dst + count}, oz{dst + 2 * (size_t)count};
    RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()};
    small_for("save_slow_acc", count, KOKKOS_LAMBDA(int ii) {
        const int i = start + ii;
        ox(ii) = ax(i); oy(ii) = ay(i); oz(ii) = az(i);
    });
}

void restore_slow_acc(int depth, Particles& p, int start, int count) {
    if (count <= 0) return;
    SlowAccSlot& s = g_slow_acc_cache[depth];
    double* src = host_exec() ? s.h_buf.data() : s.d_buf.data();
    RawView ix{src}, iy{src + count}, iz{src + 2 * (size_t)count};
    RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()};
    small_for("restore_slow_acc", count, KOKKOS_LAMBDA(int ii) {
        const int i = start + ii;
        ax(i) = ix(ii); ay(i) = iy(ii); az(i) = iz(ii);
    });
}

}  // namespace

void release_integrator_globals() { g_octree = Octree(); fmm_release(); fmm_let_release(); slow_acc_cache_release(); }  // before Kokkos::finalize


// ==========================================================================
// Dynamic pivot-based partitioning for HHS (FROST Algorithm 3)
// Partitions particles [start, start+count) into:
//   - slow: dt_adapt >= pivot (at beginning)
//   - fast: dt_adapt < pivot (at end)
// Returns the count of slow particles
//
// IMPORTANT: This must be DETERMINISTIC across MPI ranks! We use prefix sums
// instead of atomics to ensure all ranks produce identical permutations.
// ==========================================================================
static int partition_by_pivot(Particles& p, int start, int count, double pivot) {
    if (count <= 1) return count;

    RawView dt_f{p.dt_adapt.data()};
    auto perm = raw(p.scratch_i);
    auto is_slow = raw(p.scratch_i2);  // temporary: 1 if slow, 0 if fast

    // Fused mark + exclusive prefix sum in single kernel
    // is_slow(ii) = 1 if slow, 0 if fast
    // slow_prefix(ii) = number of slow particles with index < ii
    auto slow_prefix = raw(p.scratch_i3);
    // The scan's total is the slow count: returned by the scan itself (one copy and stream sync instead of two
    // single-element copies, each with its own sync; integer sums, identical result)
    int slow_count = 0;
    xscan("mark_prefix_slow", count,
        KOKKOS_LAMBDA(int ii, int& partial_sum, bool is_final) {
            int val = (dt_f(start + ii) >= pivot) ? 1 : 0;
            if (is_final) {
                is_slow(ii) = val;
                slow_prefix(ii) = partial_sum;
            }
            partial_sum += val;
        }, slow_count);
    lean_fence("integrator.cpp:1514");

    if (slow_count == 0 || slow_count == count) {
        return slow_count;
    }

    // Step 3: Build permutation deterministically
    // - Slow particle at position ii goes to slow_prefix(ii)
    // - Fast particle at position ii goes to slow_count + (ii - slow_prefix(ii) - (1-is_slow(ii)))
    //   = slow_count + (ii - slow_prefix(ii)) for fast particles
    int sc = slow_count;
    xfor("build_perm_deterministic", count, KOKKOS_LAMBDA(int ii) {
        int dest;
        if (is_slow(ii)) {
            dest = slow_prefix(ii);
        } else {
            // Fast particles: position among fast = ii - slow_prefix(ii)
            // (since slow_prefix(ii) counts slow particles before ii)
            dest = sc + (ii - slow_prefix(ii));
        }
        perm(dest) = start + ii;
    });

    p.apply_permutation(start, count);

    return slow_count;
}

// After compact_remove_zero_mass: the cached pid map points at old slots, and in MPI mode the
// per-rank slices still cover the old particle count.
void sync_after_removal(Particles& p, DistributedParticles* dp) {
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) g_subsystem_mgr.rebuild_pid_to_idx(p);
#else
    (void)p;
#endif
    if (dp) dp->sync_count();
}

#ifdef ENABLE_COLLISIONAL
int compact_zero_mass_range(Particles& p, int start, int count) {
    const size_t log_from = p.removed_pid_log.size();
    const int k = p.compact_remove_zero_mass(start, start + count);
    if (k == 0) return 0;
    // Placeholders of bodies merged inside subsystem integrations become removed ids; their subsystems keep the
    // remaining members (strip_removed)
    for (size_t q = log_from; q < p.removed_pid_log.size(); q++) {
        const int pid = p.removed_pid_log[q];
        g_subsystem_mgr.ghost_pids.erase(pid);
        g_subsystem_mgr.removed_pids.insert(pid);
    }
    g_subsystem_mgr.strip_removed();
    return k;
}

// Massless particles in [start, start + count)? (one reduction; only while placeholders exist)
static bool range_has_ghost(const Particles& p, int start, int count) {
    if (g_subsystem_mgr.ghost_pids.empty() || count <= 0) return false;
    auto m = raw(p.mass);
    int n = 0;
    xreduce("ghost_count", start, start + count,
                            KOKKOS_LAMBDA(int i, int& c) { if (m(i) <= 0.0) c++; }, n);
    return n > 0;
}
#endif

#ifdef ENABLE_COLLISIONAL
// Work counters of the step for the profiler (the subsystem manager's per-step statistics)
static void profile_subsystem_counters() {
    const auto& m = g_subsystem_mgr;
    g_profiler.count(StepProfiler::C_SUBSYS_ACTIVE, (double)m.active.size());
    g_profiler.count(StepProfiler::C_LOGH_SUBSYS, m.step_logh_calls);
    g_profiler.count(StepProfiler::C_GBS_STEPS, m.step_logh_gbs_total);
    g_profiler.count(StepProfiler::C_SDAR_CALLS, m.step_sdar_calls);
    g_profiler.count(StepProfiler::C_SECULAR, m.step_secular_evolved);
    g_profiler.count(StepProfiler::C_SEC_SUBSTEPS, (double)m.step_secular_substeps);
    g_profiler.count(StepProfiler::C_KEPLER2, m.step_kepler2);
    g_profiler.count(StepProfiler::C_SEC_TRIPLE, m.step_secular_triples);
    g_profiler.count(StepProfiler::C_MERGERS, m.step_mergers);
}
#endif

void hhs_fsi_step_dynamic(Particles& p, int start, int count, double pivot_dt,
                          double G, double soft2, double dt_min,
                          double eta) {
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) g_subsystem_mgr.reset_step_diagnostics();
    // Global PN1.0 half-kicks around the FSI step (Rantala et al. 2023, Section 3.7), as in hhs_fsi_step_distributed
    bool do_global_pn = p.collisional && (g_collisional.pn_order & 1) && g_collisional.c_code > 0.0;
    if (do_global_pn) {
        StepProfiler::Region r_(g_profiler, StepProfiler::GLOBAL_PN);
        global_pn1_kick(p, start, count, G, g_collisional.c_code, g_collisional.m_pn, pivot_dt * 0.5);
    }
#endif
    if (hhs_cc) g_hhs_counters.reset();
    int n_removed = hhs_fsi_recursive(p, nullptr, start, count, pivot_dt, G, soft2, dt_min, eta, false);
#ifdef ENABLE_COLLISIONAL
    // Placeholders still left (merged in a range not entered again this step) go before the diagnostics
    if (p.collisional && range_has_ghost(p, start, count - n_removed)) {
        StepProfiler::Region r_(g_profiler, StepProfiler::GHOST_COMPACT);
        const int k = compact_zero_mass_range(p, start, count - n_removed);
        if (k > 0) { sync_after_removal(p, nullptr); g_subsystem_mgr.update_particle_flags(p); n_removed += k; }
    }
#endif
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) profile_subsystem_counters();
#endif
    StepProfiler::Region r_print_(g_profiler, StepProfiler::STEP_PRINT);   // to the end: output, and global PN
    if (hhs_cc) {   // component statistics per depth
        std::printf("  HHS_CC components:");
        for (int d = 0; d < HHSCounters::MAX_DEPTH; d++)
            if (g_hhs_counters.cc_calls[d] > 0)
                std::printf(" d%d %lld x %.1f (largest %.0f)", d, g_hhs_counters.cc_calls[d],
                            (double)g_hhs_counters.cc_comps[d] / g_hhs_counters.cc_calls[d],
                            (double)g_hhs_counters.cc_largest[d] / g_hhs_counters.cc_calls[d]);
        std::printf("\n");
    }
#ifdef ENABLE_COLLISIONAL
    if (do_global_pn) {
        StepProfiler::Region r_(g_profiler, StepProfiler::GLOBAL_PN);
        global_pn1_kick(p, start, count - n_removed, G, g_collisional.c_code, g_collisional.m_pn, pivot_dt * 0.5);
    }
    // Per-step subsystem summary, as hhs_fsi_step_distributed prints it (tests read its counters)
    if (p.collisional) g_subsystem_mgr.print_step_summary();
    if (p.collisional && g_subsys_phase.any()) g_subsys_phase.report_and_reset();
#else
    (void)n_removed;
#endif
}

// =============================================================================
// Distributed (Multi-GPU) HHS Integration
// =============================================================================
// NEW DESIGN: Scatter-compute-gather paradigm (matching FROST paper)
//
// All ranks maintain replicated particle data. The HHS recursion runs
// IDENTICALLY on all ranks (partitioning, drifts, kicks). Only force
// computation is distributed:
//   1. Each rank computes forces for its slice of particles
//   2. Allgather accelerations after each force computation
//
// This achieves O(N) communication per step regardless of HHS depth.
// =============================================================================

// =============================================================================
// HHS with connected components (HHS_CC, Janes et al. 2014): the fast set F splits into components (pair time
// step below the pivot, or subsystem partners, connect). Interactions S<->F and between components are kicked at
// this level (with the gradient term in the middle kick); each component recurses alone, so the deep levels become
// independent pieces of work. Same kick-drift structure as FROST Algorithm 3.
// =============================================================================
static int hhs_cc_step(Particles& p, DistributedParticles* dp, int slow_start, int slow_count, int fast_start,
                       std::vector<int> comps, double pivot_dt, double G, double soft2, double dt_min, double eta,
                       int depth) {
    static Kokkos::View<int*> cid("cc_cid", 0);
    static Kokkos::View<double*> snx("cc_snx", 0), sny("cc_sny", 0), snz("cc_snz", 0);
    static bool hook = (Kokkos::push_finalize_hook([] { cid = Kokkos::View<int*>(); snx = sny = snz = Kokkos::View<double*>(); }), true);
    (void)hook;
    int n_removed = 0;
    std::vector<int> h_cid_loc;
    std::vector<double> h_snx_loc, h_sny_loc, h_snz_loc;
    auto fast_count = [&]() { int n = 0; for (int c : comps) n += c; return n; };
    auto set_cid = [&]() -> const int* {   // component index per particle of F (host vector when host_exec(), device View otherwise)
        std::vector<int> h;
        for (size_t c = 0; c < comps.size(); c++) h.insert(h.end(), comps[c], (int)c);
        if (host_exec()) {
            if ((int)h_cid_loc.size() < p.N) h_cid_loc.assign(p.N, 0);
            for (size_t k = 0; k < h.size(); k++) h_cid_loc[fast_start + (int)k] = h[k];
            return h_cid_loc.data();
        }
        if ((int)cid.extent(0) < p.N) Kokkos::realloc(cid, p.N);
        if (h.empty()) return cid.data();
        Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hv(h.data(), h.size());
        dcopy(Kokkos::subview(cid, Kokkos::make_pair(fast_start, fast_start + (int)h.size())), hv);
        return cid.data();
    };
    const bool fmm_here = use_fmm && (depth == 0 || fmm_hhs_mode >= 3);
    const bool fmm_slow_ok = fmm_here && fmm_hhs_mode >= 1 && slow_count >= fmm_threshold;
    const bool fmm_cross_ok = fmm_here && fmm_hhs_mode >= 2 && slow_count > 0 &&
                              (slow_count + fast_count()) >= fmm_threshold;
    auto cross = [&](bool with_grad) {
        const int nf = fast_count();
        const bool use_mpi_cc = dp && (serial_n2_gpu == 0 || (slow_count + nf) > serial_n2_gpu);
        g_profiler.start();
        const bool do_fmm_cross = fmm_cross_ok && nf > 0 && (slow_count + nf) >= fmm_threshold;
        const bool do_fmm_cc = use_fmm && fmm_hhs_mode >= 3 && nf >= fmm_threshold;
        if (do_fmm_cross) {
            if (use_mpi_cc) fmm_cross_acceleration_distributed(*dp, slow_start, slow_count, nf, G, soft2);
            else fmm_cross_acceleration(p, slow_start, slow_count, nf, G, soft2);
        } else if (use_mpi_cc) {
            if (slow_count > 0 && nf > 0) {
                p.pack_pos_range(slow_start, slow_count + nf);
                cross_acceleration_distributed(*dp, slow_start, slow_count, fast_start, nf, G, soft2);
            } else {
                zero_accelerations(p, slow_start, slow_count + nf);
            }
        } else {
            cross_acceleration(p, slow_start, slow_count, fast_start, nf, G, soft2);   // nf = 0 or slow = 0: zero
        }
        const int* cid_ptr = set_cid();
        if (do_fmm_cc) {
            if (use_mpi_cc) fmm_cc_inter_acceleration_distributed(*dp, fast_start, nf, cid_ptr, G, soft2);
            else fmm_cc_inter_acceleration(p, fast_start, nf, cid_ptr, G, soft2);
        } else if (use_mpi_cc && nf > 0) {
            int sf0 = fast_start, sfc = nf;
            dp->get_force_slice(fast_start, nf, sf0, sfc);
            n2_detail::SinkSetScope sc_cc(nf);
            cc_inter_acceleration_range(p, sf0, sfc, fast_start, nf, cid_ptr, G, soft2);
            Kokkos::fence();
            dp->allgather_accelerations_subset(fast_start, nf);
        } else {
            cc_inter_acceleration(p, fast_start, nf, cid_ptr, G, soft2);
        }
        if (with_grad) {
            if (do_fmm_cross) {
                const int tot = slow_count + nf;
                if ((int)snx.extent(0) < slow_start + tot) {
                    Kokkos::realloc(snx, slow_start + tot);
                    Kokkos::realloc(sny, slow_start + tot);
                    Kokkos::realloc(snz, slow_start + tot);
                }
                RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()};
                RawView ox{snx.data()}, oy{sny.data()}, oz{snz.data()};
                const int s0 = slow_start;
                small_for("cc_snap_tot", tot, KOKKOS_LAMBDA(int ii) {
                    const int i = s0 + ii;
                    ox(i) = ax(i); oy(i) = ay(i); oz(i) = az(i);
                });
                if (use_mpi_cc) {
                    fmm_cross_gradient_from_snapshot_distributed(*dp, slow_start, slow_count, nf,
                                                                 snx, sny, snz, G, soft2, pivot_dt);
                    if (do_fmm_cc) {
                        fmm_cc_inter_gradient_from_snapshot_distributed(*dp, fast_start, nf, cid.data(),
                                                                        snx, sny, snz, G, soft2, pivot_dt);
                    } else {
                        int sf0 = fast_start, sfc = nf;
                        dp->get_force_slice(fast_start, nf, sf0, sfc);
                        n2_detail::SinkSetScope sc_ccg(nf);
                        cc_inter_gradient_range(p, sf0, sfc, fast_start, nf, cid.data(),
                                                GradSnapshot{snx.data() + fast_start, sny.data() + fast_start,
                                                             snz.data() + fast_start, fast_start},
                                                G, soft2, pivot_dt);
                        Kokkos::fence();
                        dp->allgather_accelerations_subset(fast_start, nf);
                    }
                } else {
                    fmm_cross_gradient_from_snapshot(p, slow_start, slow_count, nf, snx, sny, snz, G, soft2, pivot_dt);
                    if (do_fmm_cc) {
                        fmm_cc_inter_gradient_from_snapshot(p, fast_start, nf, cid.data(),
                                                            snx, sny, snz, G, soft2, pivot_dt);
                    } else {
                        cc_inter_gradient(p, fast_start, nf, cid.data(),
                                          GradSnapshot{snx.data() + fast_start, sny.data() + fast_start,
                                                       snz.data() + fast_start, fast_start},
                                          G, soft2, pivot_dt);
                    }
                }
            } else if (use_mpi_cc) {
                const int tot = slow_count + nf;
                if ((int)snx.extent(0) < slow_start + tot) {
                    Kokkos::realloc(snx, slow_start + tot);
                    Kokkos::realloc(sny, slow_start + tot);
                    Kokkos::realloc(snz, slow_start + tot);
                }
                dcopy(Kokkos::subview(snx, Kokkos::make_pair(slow_start, slow_start + tot)),
                      Kokkos::subview(p.ax, Kokkos::make_pair(slow_start, slow_start + tot)));
                dcopy(Kokkos::subview(sny, Kokkos::make_pair(slow_start, slow_start + tot)),
                      Kokkos::subview(p.ay, Kokkos::make_pair(slow_start, slow_start + tot)));
                dcopy(Kokkos::subview(snz, Kokkos::make_pair(slow_start, slow_start + tot)),
                      Kokkos::subview(p.az, Kokkos::make_pair(slow_start, slow_start + tot)));
                GradSnapshot snap_f{snx.data() + fast_start, sny.data() + fast_start, snz.data() + fast_start, fast_start};
                if (slow_count > 0 && nf > 0) {
                    GradSnapshot snap_s{snx.data() + slow_start, sny.data() + slow_start, snz.data() + slow_start, slow_start};
                    int ss0 = slow_start, ssc = slow_count;
                    dp->get_force_slice(slow_start, slow_count, ss0, ssc);
                    n2_detail::SinkSetScope sc_s(slow_count);
                    gradient_correction_range(p, ss0, ssc, fast_start, nf, snap_s, snap_f, G, soft2, pivot_dt, p.collisional);
                    int sf0 = fast_start, sfc = nf;
                    dp->get_force_slice(fast_start, nf, sf0, sfc);
                    n2_detail::SinkSetScope sc_f(nf);
                    gradient_correction_range(p, sf0, sfc, slow_start, slow_count, snap_f, snap_s, G, soft2, pivot_dt, p.collisional);
                    Kokkos::fence();
                    dp->allgather_accelerations_two(slow_start, slow_count, fast_start, nf);
                    if (p.collisional) {
                        const int st_arr[2] = {slow_start, fast_start}, ct_arr[2] = {slow_count, nf}, f_arr[1] = {4};
                        dp->allgather_fields(st_arr, ct_arr, 2, f_arr, 1);
                    }
                }
                if (do_fmm_cc) {
                    fmm_cc_inter_gradient_from_snapshot_distributed(*dp, fast_start, nf, cid.data(),
                                                                    snx, sny, snz, G, soft2, pivot_dt);
                } else if (nf > 0) {
                    int sf0 = fast_start, sfc = nf;
                    dp->get_force_slice(fast_start, nf, sf0, sfc);
                    n2_detail::SinkSetScope sc_ccg(nf);
                    cc_inter_gradient_range(p, sf0, sfc, fast_start, nf, cid.data(), snap_f, G, soft2, pivot_dt);
                    Kokkos::fence();
                    dp->allgather_accelerations_subset(fast_start, nf);
                }
            } else if (do_fmm_cc) {
                const int end_f = fast_start + nf;
                if ((int)snx.extent(0) < end_f) {
                    Kokkos::realloc(snx, end_f); Kokkos::realloc(sny, end_f); Kokkos::realloc(snz, end_f);
                }
                RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()}, ox{snx.data()}, oy{sny.data()}, oz{snz.data()};
                const int f0 = fast_start;
                small_for("cc_snap_fmm", nf, KOKKOS_LAMBDA(int ii) {
                    const int i = f0 + ii;
                    ox(i) = ax(i); oy(i) = ay(i); oz(i) = az(i);
                });
                if (slow_count > 0)
                    cross_gradient_correction(p, slow_start, slow_count, fast_start, nf, G, soft2, pivot_dt);
                fmm_cc_inter_gradient_from_snapshot(p, fast_start, nf, cid.data(), snx, sny, snz, G, soft2, pivot_dt);
            } else {
                double *sx_p = nullptr, *sy_p = nullptr, *sz_p = nullptr;
                if (host_exec()) {
                    h_snx_loc.resize(nf); h_sny_loc.resize(nf); h_snz_loc.resize(nf);
                    sx_p = h_snx_loc.data(); sy_p = h_sny_loc.data(); sz_p = h_snz_loc.data();
                } else {
                    if ((int)snx.extent(0) < nf) { Kokkos::realloc(snx, nf); Kokkos::realloc(sny, nf); Kokkos::realloc(snz, nf); }
                    sx_p = snx.data(); sy_p = sny.data(); sz_p = snz.data();
                }
                RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()}, ox{sx_p}, oy{sy_p}, oz{sz_p};
                const int f0 = fast_start;
                small_for("cc_snap", nf, KOKKOS_LAMBDA(int ii) {
                    ox(ii) = ax(f0 + ii); oy(ii) = ay(f0 + ii); oz(ii) = az(f0 + ii);
                });
                if (slow_count > 0)
                    cross_gradient_correction(p, slow_start, slow_count, fast_start, nf, G, soft2, pivot_dt);
                cc_inter_gradient(p, fast_start, nf, cid_ptr, GradSnapshot{sx_p, sy_p, sz_p, fast_start},
                                  G, soft2, pivot_dt);
            }
        }
        g_profiler.stop(with_grad ? StepProfiler::CROSS_GRAD : StepProfiler::CROSS_FORCE);
    };
    auto kick = [&](double f) {
        const int nf = fast_count();
        g_profiler.start();
        force_err_inject(p, slow_start, slow_count + nf, slow_count + nf);
        {
#ifdef ENABLE_COLLISIONAL
            cm_tide::KickSrcScope cmt_src(fast_start, nf, pivot_dt, G);   // cross kicks: sources = the other set
#endif
            kick_velocities(p, slow_start, slow_count, pivot_dt * f);
        }
        {
#ifdef ENABLE_COLLISIONAL
            cm_tide::KickSrcScope cmt_src(slow_start, slow_count, pivot_dt, G);
#endif
            kick_velocities(p, fast_start, nf, pivot_dt * f);
        }
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    };
    auto recurse_all = [&]() {
        int s0 = fast_start;
        for (int& c : comps) {
            if (c == 1) {   // a lone particle has no internal interactions: its own Hamiltonian is a free drift
                g_profiler.start();
                drift(p, s0, 1, pivot_dt * 0.5);
                g_profiler.stop(StepProfiler::DRIFT_KICK);
                s0 += 1;
                continue;
            }
            int k = hhs_fsi_recursive(p, dp, s0, c, pivot_dt * 0.5, G, soft2, dt_min, eta, false, false, depth + 1);
            c -= k;
            n_removed += k;
            s0 += c;
        }
    };
#ifdef ENABLE_COLLISIONAL
    auto saved_active = g_subsystem_mgr.active;
    auto restore = [&]() {
        g_profiler.start();
        g_subsystem_mgr.restore_active(saved_active);
        if (!g_subsystem_mgr.active.empty()) g_subsystem_mgr.rebuild_pid_to_idx(p);
        g_subsystem_mgr.update_particle_flags(p);
        g_profiler.stop(StepProfiler::SUBSYSTEM_BOOKKEEP);
    };
#else
    auto restore = []() {};
#endif
    cross(false); kick(FSI_KICK);
    const bool use_mpi_slow = dp && (serial_n2_gpu == 0 || slow_count > serial_n2_gpu);
    const bool cache_slow = slow_count > 0 && can_reuse_slow_forces(p);
    if (slow_count > 0) {
        if (use_mpi_slow)
            fsi_step_distributed(*dp, slow_start, slow_count, G, soft2, pivot_dt * 0.5, false, false, -1, !fmm_slow_ok);
        else
            fsi_step(p, slow_start, slow_count, G, soft2, pivot_dt * 0.5, false, !fmm_slow_ok);
        if (cache_slow) save_slow_acc(depth, p, slow_start, slow_count);
    }
    recurse_all();
    restore();
    cross(true); kick(FSI_MOD_KICK);
    recurse_all();
    restore();
    if (slow_count > 0) {
        const bool reuse_slow = cache_slow && (n_removed == 0);
        if (reuse_slow) restore_slow_acc(depth, p, slow_start, slow_count);
        if (use_mpi_slow)
            fsi_step_distributed(*dp, slow_start, slow_count, G, soft2, pivot_dt * 0.5, reuse_slow, false, -1, !fmm_slow_ok);
        else
            fsi_step(p, slow_start, slow_count, G, soft2, pivot_dt * 0.5, reuse_slow, !fmm_slow_ok);
    }
    cross(false); kick(FSI_KICK);
    return n_removed;
}

// =============================================================================
// Unified HHS-FSI recursion (FROST Algorithm 3)
//
// Single function handles all GPU paths: MPI-distributed, local GPU, and tree.
// dp == nullptr → single-rank mode (no MPI, no tree).
// dp != nullptr → dispatch MPI vs local GPU based on count vs serial_n2_gpu.
// Tree operations require dp != nullptr (tree_threshold >> serial_n2_gpu).
// Sets of at most host_subtree_max particles run as a host subtree (hhs_fsi_host_subtree).
// =============================================================================
int hhs_fsi_recursive(
    Particles& p,
    DistributedParticles* dp,
    int start, int count,
    double pivot_dt,
    double G, double soft2,
    double dt_min, double eta,
    bool dt_valid,
    bool global_tree_available,
    int depth) {
    static const bool ledger_on = std::getenv("NBODY_ELEDGER") != nullptr;
    if (!ledger_on || count == 0 || dp != nullptr || MPIComm::size() > 1)
        return hhs_fsi_recursive_impl(p, dp, start, count, pivot_dt, G, soft2, dt_min, eta, dt_valid,
                                      global_tree_available, depth);
    return hhs_fsi_recursive_ledger(p, dp, start, count, pivot_dt, G, soft2, dt_min, eta, dt_valid,
                                    global_tree_available, depth);
}

int hhs_fsi_recursive_impl(
    Particles& p,
    DistributedParticles* dp,
    int start, int count,
    double pivot_dt,
    double G, double soft2,
    double dt_min, double eta,
    bool dt_valid,
    bool global_tree_available,
    int depth) {

    if (count == 0) return 0;
    int n_removed = 0;  // merged-away particles; [start, start+count) is always a suffix of [0, N)
#ifdef ENABLE_COLLISIONAL
    // Placeholders of bodies merged inside subsystem integrations (finalize_subsystem_collision) leave before this
    // range computes time steps or detects subsystems. Only [start, start + count) is compacted, the tail shifts
    // down: what the callers expect of a merger in this range (HHS_CC components included)
    if (p.collisional && range_has_ghost(p, start, count)) {
        const int k = compact_zero_mass_range(p, start, count);
        if (k > 0) {
            sync_after_removal(p, dp);
            g_subsystem_mgr.update_particle_flags(p);
            n_removed += k;
            count -= k;
            if (count <= 0) return n_removed;
        }
    }
#endif
    struct DepthScope {   // profiler charges work to this depth until the call returns
        int saved;
        explicit DepthScope(int d) : saved(g_profiler.cur_depth) {
            g_profiler.cur_depth = d;
#if defined(NBODY_NVTX) && defined(KOKKOS_ENABLE_CUDA)
            char nv[16]; std::snprintf(nv, sizeof nv, "D%02d", d); NBODY_NVTX_PUSH(nv);   // per-depth NVTX range
#endif
        }
        ~DepthScope() { NBODY_NVTX_POP(); g_profiler.cur_depth = saved; }
    } depth_scope(depth);

    // HHS_CC splits fast sets into connected components across all execution tiers (MPI-distributed, single-GPU, and
    // host-resident `<= HOST_SUBTREE_MAX` L1 subtrees via `host_exec()` host buffers in `cc_components`/`hhs_cc_step`).
    const bool cc_set = hhs_cc && (hhs_cc_max < 0 || count <= hhs_cc_max);
    // Dispatch flags: MPI for large subsets when distributed
    bool use_mpi = dp && (serial_n2_gpu == 0 || count > serial_n2_gpu);
    bool tree_eligible = dp && use_tree && count >= tree_threshold;

    const bool fmm_depth_ok = use_fmm && fmm_hhs_mode >= 1 && (depth == 0 || fmm_hhs_mode >= 3);
    const bool fmm_d0_eligible = fmm_depth_ok && count >= fmm_threshold;
    // Host-resident subtree (HOST_SUBTREE_MAX): the whole sub-recursion of this set on the host
    if (host_subtree_eligible(p, count, use_mpi, tree_eligible, depth)) {
        g_hhs_counters.cpu++;
        ledger_type(7);
        return n_removed + hhs_fsi_host_subtree(p, dp, start, count, pivot_dt, G, soft2, dt_min, eta, dt_valid, depth);
    }

    // Counters
    g_profiler.record_set(depth, count);
    if (use_mpi) g_hhs_counters.distributed++;
    else g_hhs_counters.local++;
    if (depth > g_hhs_counters.max_depth) g_hhs_counters.max_depth = depth;
    if (depth < HHSCounters::MAX_DEPTH) {
        if (use_mpi) {
            g_hhs_counters.dist_depth_calls[depth]++;
            g_hhs_counters.dist_depth_count[depth] += count;
        } else {
            g_hhs_counters.local_depth_calls[depth]++;
            g_hhs_counters.local_depth_count[depth] += count;
        }
    }
    g_subset_hist.record(use_mpi ? SubsetHistogram::DISTRIBUTED : SubsetHistogram::LOCAL_GPU, count);


    // Base case: at minimum timestep, use FSI on the subset
    if (pivot_dt * 0.5 < dt_min) {
        ledger_type(1);
        if (dp && global_tree_available && tree_eligible) {
            g_profiler.start();
            g_octree.update_subsets(p, start, count);
            g_profiler.stop(StepProfiler::TREE_MAINT);
            fsi_step_distributed(*dp, start, count, G, soft2, pivot_dt, false, false, 0);
        } else if (use_mpi) {
            fsi_step_distributed(*dp, start, count, G, soft2, pivot_dt, false, false, -1, !fmm_d0_eligible);
        } else {
            fsi_step(p, start, count, G, soft2, pivot_dt, false, !fmm_d0_eligible);
        }
        return 0;
    }

    // Rantala et al. 2023, Section 3.5: fresh neighbor search + detection, then timestep
    bool forces_valid = false;
    bool tree_built_for_subset = false;
    // A merger detected below (per-level, Rantala et al. 2023, sec. 3.14) leaves the remnant with the time step of its progenitors
    // although its mass and velocity changed (GW recoil kick, up to ~1e3 km/s): the set's neighbours, subsystems and
    // time steps are computed again with the remnant. With FLYBY_CM_VELOCITY the progenitors' step is the c.o.m.
    // fly-by step (slow set), and a kicked remnant crossed 0.1 pc in one step of the slow set (200k seed 21 step 38:
    // dE/E -1.55e-9, docs/CASES.md C13); with component velocities it was the fast set's, recomputed one depth down.
    if (depth == 0) g_dt_root = pivot_dt;   // NBODY_DT_SCALE deep<L> / shallow<L>, NBODY_DT_ATTR levels
    for (int dt_pass = 0; !dt_valid && count > 1; dt_pass++) {
        bool merged_here = false;
#ifdef ENABLE_COLLISIONAL
        // Step 1: Standalone neighbor search + detection (before timestep)
        if (p.collisional) {
            g_profiler.start();
            PhaseClock det_clock;
            g_subsystem_mgr.reset_ngb_count();
            neighbor_search_subset(p, start, count, G,
                                   g_collisional.r_ngb, g_collisional.r_ngb_max, pivot_dt);
            lean_fence("integrator.cpp:2421");
            g_subsys_phase.add(SubsystemPhaseTimes::DET_NGB, det_clock.lap());
            g_subsystem_mgr.det_start = start; g_subsystem_mgr.det_count = count;
            g_subsystem_mgr.detect_from_pairs(p, G, pivot_dt,
                                               g_collisional.r_ngb, g_collisional.r_ngb_max,
                                               g_collisional.n_orb_secular);
            g_subsystem_mgr.det_count = -1;
            g_subsys_phase.add(SubsystemPhaseTimes::DET_PAIRS, det_clock.lap());
            g_subsystem_mgr.update_particle_flags(p);
            g_subsystem_mgr.accumulate_diagnostics();
            lean_fence("integrator.cpp:2429");
            g_subsys_phase.add(SubsystemPhaseTimes::DET_FLAGS, det_clock.lap());
            if (depth < HHSCounters::MAX_DEPTH)
                g_hhs_counters.dist_depth_ngb_pairs[depth] += g_subsystem_mgr.last_level_pairs;
            g_profiler.stop(StepProfiler::SUBSYSTEM_DETECT);
        }
#endif
        // Step 2: Timestep computation (with subsystem exclusion active)
        g_profiler.start();
        bool fmm_fresh_done = false;
        if (global_tree_available && tree_eligible) {
            g_octree.update_subsets(p, start, count);
            tree_global_self_acceleration_and_timestep(p, g_octree, 0, G, soft2, eta);
            tree_momentum_correction(p, start, count);
            forces_valid = true;
        } else if (!global_tree_available && tree_eligible) {
            g_octree.n_leaf = tree_n_leaf;
            g_octree.grad_dipole = tree_grad_dipole;
            g_octree.n_group = tree_n_group;
            g_octree.build(p, start, count, tree_theta);
            int my_g_off, my_g_cnt;
            get_tree_group_range(g_octree, my_g_off, my_g_cnt);
            zero_accelerations(p, start, count);
            init_timesteps_max(p, start, count);
            tree_self_acceleration_and_timestep(p, g_octree, start, count, G, soft2, eta, my_g_off, my_g_cnt);
            dp->allreduce_accelerations_subset(start, count);
            dp->allreduce_timestep_subset(start, count);
            tree_momentum_correction(p, start, count);
            forces_valid = true;
            tree_built_for_subset = true;
        } else if (fmm_depth_ok && count >= fmm_threshold) {
            bool want_fmm_fresh = false;
            double eta_j_fmm = 0.0;
#ifdef ENABLE_COLLISIONAL
            want_fmm_fresh = (depth == 0 && p.collisional && g_collisional.grad_fresh && g_collisional.eta_grad > 0.0);
            if (p.collisional) eta_j_fmm = g_collisional.eta_jerk;
#endif
            const bool want_fmm_jerk = (eta_j_fmm > 0.0);
            if (use_mpi) {
                if (compute_timestep_min_only_distributed(*dp, start, count, G, soft2, eta, want_fmm_jerk)) {
                    if (want_fmm_jerk) {
                        fmm_self_acceleration_and_jerk_distributed(*dp, start, count, G, soft2, want_fmm_fresh, eta_j_fmm);
                        if (want_fmm_fresh) fmm_fresh_done = true;
                    } else if (want_fmm_fresh) {
                        fmm_self_acceleration_and_grad_mag_distributed(*dp, start, count, G, soft2);
                        fmm_fresh_done = true;
                    } else {
                        fmm_self_acceleration_distributed(*dp, start, count, G, soft2);
                    }
                    forces_valid = can_reuse_slow_forces(p);
                } else {
                    p.pack_pos_range(start, count);
                    p.pack_vel_range(start, count);
                    compute_timestep_distributed(*dp, start, count, G, soft2, eta);
                }
            } else if (compute_timestep_min_only(p, start, count, G, soft2, eta, -1, -1, want_fmm_jerk)) {
                if (want_fmm_jerk) {
                    fmm_self_acceleration_and_jerk(p, start, count, G, soft2, want_fmm_fresh, eta_j_fmm);
                    if (want_fmm_fresh) fmm_fresh_done = true;
                } else if (want_fmm_fresh) {
                    fmm_self_acceleration_and_grad_mag(p, start, count, G, soft2);
                    fmm_fresh_done = true;
                } else {
                    fmm_self_acceleration_range(p, start, count, G, soft2);
                }
                forces_valid = can_reuse_slow_forces(p);
            } else {
                compute_timestep_subset(p, start, count, G, soft2, eta);
            }
        } else if (use_mpi) {
            p.pack_pos_range(start, count);
            p.pack_vel_range(start, count);
            compute_timestep_distributed(*dp, start, count, G, soft2, eta);
        } else {
            compute_timestep_subset(p, start, count, G, soft2, eta);
        }
        if (depth == 0) dt_attr_snap(p, start, count, g_dta_kern);   // NBODY_DT_ATTR (off: no-op)
#ifdef ENABLE_COLLISIONAL
        // Gradient + v/a timestep criteria (Rantala et al. 2023, Section 3.4.4, Eq. 24/26/27), each off at eta = 0
        if (p.collisional && (g_collisional.eta_grad > 0.0 || g_collisional.eta_va > 0.0)) {
            // GRAD_FRESH (fix 3, b7dfabe): |g'| of every particle from the current accelerations at level 0 (the set is
            // every particle, the sum over all j != i of Rantala et al. 2023); deeper levels inherit the step through the level-0
            // clamp (sec. 3.4.1). Off: grad_mag as the last gradient kick left it (partial: self or slow-fast)
            const bool fresh = g_collisional.grad_fresh && g_collisional.eta_grad > 0.0;
            if (fresh && depth == 0 && !fmm_fresh_done) {
                if (fmm_depth_ok && count >= fmm_threshold) {
                    if (use_mpi) fmm_self_acceleration_and_grad_mag_distributed(*dp, start, count, G, soft2);
                    else         fmm_self_acceleration_and_grad_mag(p, start, count, G, soft2);
                    forces_valid = can_reuse_slow_forces(p);
                } else if (use_mpi) {
                    int s0 = start, sc = count;
                    dp->get_force_slice(start, count, s0, sc);
                    n2_detail::SinkSetScope n2_set_gm(count);
                    gradient_magnitude_range(p, s0, sc, start, count, G, soft2);
                    Kokkos::fence();
                    const int f[1] = {4};
                    dp->allgather_fields(&start, &count, 1, f, 1);
                } else {
                    gradient_magnitude_range(p, start, count, start, count, G, soft2);
                }
            }
            auto dt_f = raw(p.dt_adapt);
            auto gm = raw(p.grad_mag);
            RawView agx{p.ax.data()}, agy{p.ay.data()}, agz{p.az.data()};
            RawView vvx{p.vx.data()}, vvy{p.vy.data()}, vvz{p.vz.data()};
            double eta_g = (fresh && depth > 0) ? 0.0 : g_collisional.eta_grad;
            double eta_va = g_collisional.eta_va;   // halved by the restart loop like the other etas
            small_for("dt_grad", count, KOKKOS_LAMBDA(int ii) {
                int i = start + ii;
                double a_mag = Kokkos::sqrt(agx(i)*agx(i) + agy(i)*agy(i) + agz(i)*agz(i));
                double v_mag = Kokkos::sqrt(vvx(i)*vvx(i) + vvy(i)*vvy(i) + vvz(i)*vvz(i));
                double g = gm(i);
                if (eta_g > 0.0 && g > EPS) {
                    if (a_mag > EPS) {
                        double dt_g2 = eta_g * Kokkos::sqrt(a_mag / g);
                        if (dt_g2 < dt_f(i)) dt_f(i) = dt_g2;
                    }
                    if (v_mag > EPS) {
                        double dt_g1 = eta_g * Kokkos::cbrt(v_mag / g);
                        if (dt_g1 < dt_f(i)) dt_f(i) = dt_g1;
                    }
                }
                if (eta_va > 0.0 && a_mag > EPS && v_mag > EPS) {
                    double dt_va = eta_va * v_mag / a_mag;
                    if (dt_va < dt_f(i)) dt_f(i) = dt_va;
                }
            });
        }
        hhs_debug_dt_logs(p, start, count, depth, pivot_dt, G);
        // STALL_FACTOR: the first set at the deepest depth of the step (named if the step stalls)
        if (g_stall.deeper(depth) && count <= StallRecorder::MAX_DEEP && MPIComm::rank() == 0 &&
            (int)p.particle_id.extent(0) >= start + count) {
            auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                          Kokkos::subview(p.particle_id, Kokkos::make_pair(start, start + count)));
            g_stall.note_deep(depth, pivot_dt * TIME_UNIT_MYR, std::vector<int>(hp.data(), hp.data() + count));
        }
        // Level-0 clamping (Rantala et al. 2023, Section 3.4.1)
        if (p.collisional && depth > 0) {
            auto dt_f = raw(p.dt_adapt);
            auto dt_l0 = raw(p.dt_level0);
            int n_clamped = 0;
            xreduce("clamp_dt_level0", count,
                KOKKOS_LAMBDA(int ii, int& cnt) {
                    int i = start + ii;
                    if (dt_f(i) > dt_l0(i)) {
                        dt_f(i) = dt_l0(i);
                        cnt++;
                    }
                }, n_clamped);
            if (depth < HHSCounters::MAX_DEPTH) g_hhs_counters.dist_depth_l0_clamped[depth] += n_clamped;
        }
#endif
        g_profiler.stop(StepProfiler::ADAPTIVE_DT, (long long)count * count);
#ifdef ENABLE_COLLISIONAL
        // Step 3: Subsystem timestep adjustments
        if (p.collisional) {
            g_profiler.start();
            PhaseClock dt_clock;
            if (g_profiler.fence) Kokkos::fence();   // profile: the time-step kernels above are asynchronous
            g_subsys_phase.add(SubsystemPhaseTimes::DT_WAIT, dt_clock.lap());
            slow0_record_pre(p, start, count);
            if (depth == 0) dt_attr_snap(p, start, count, g_dta_pre);   // NBODY_DT_ATTR (off: no-op)
            g_subsystem_mgr.subsystem_timesteps(p, G, g_collisional.eta_pert, depth == 0);
            if (depth == 0) dt_attr_report(p, start, count, G, soft2);   // NBODY_DT_ATTR (off: no-op)
            dt_scale_apply(p, start, count);                            // NBODY_DT_SCALE (unset: no-op)
            g_subsys_phase.add(SubsystemPhaseTimes::DT_SUBSYS, dt_clock.lap());

            // Level-0 store: capture dt AFTER subsystem adjustments
            if (depth == 0) {
                auto dt_f = raw(p.dt_adapt);
                auto dt_l0 = raw(p.dt_level0);
                small_for("copy_dt_level0", count, KOKKOS_LAMBDA(int ii) {
                    int i = start + ii;
                    dt_l0(i) = dt_f(i);
                });
            }

            // Merger detection at every HHS level (Rantala et al. 2023, §3.14)
            if (g_collisional.c_code > 0.0) {
                auto mergers = detect_mergers(g_subsystem_mgr, p, G,
                                               g_collisional.c_code, pivot_dt);
                for (const auto& ev : mergers) {   // execute_merger records the event in the merger tree
                    static const int merge_check = []() {
                        const char* e = std::getenv("NBODY_MERGE_CHECK");
                        return (e && e[0]) ? std::max(1, std::atoi(e)) : (e ? 1 : 0);
                    }();
                    double e_chk0 = 0.0;
                    const int f_idx[2] = {g_subsystem_mgr.safe_pid_to_idx(ev.pid1),
                                          g_subsystem_mgr.safe_pid_to_idx(ev.pid2)};
                    if (merge_check == 1)
                        e_chk0 = compute_pair_focus_energy_for_merge_check(p, f_idx, 2, G, soft2) + g_energy_books.total_sink();
                    else if (merge_check >= 2)
                        e_chk0 = compute_full_system_energy_for_merge_check(p, G, soft2) + g_energy_books.total_sink();
                    execute_merger(ev, p, g_subsystem_mgr, g_energy_books,
                                   G, g_collisional.c_code);
                    if (merge_check && MPIComm::rank() == 0) {
                        const double e_chk1 = ((merge_check == 1)
                            ? compute_pair_focus_energy_for_merge_check(p, f_idx, 2, G, soft2)
                            : compute_full_system_energy_for_merge_check(p, G, soft2)) + g_energy_books.total_sink();
                        std::printf("MERGE_CHECK depth %d pids %d %d dE(total+books) %.6e E_merge %.9e E_pn %.9e\n",
                                    depth, ev.pid1, ev.pid2, e_chk1 - e_chk0, g_energy_books.E_merge,
                                    g_energy_books.E_pn);
                    } else if (merge_check == 1) {
                        compute_pair_focus_energy_for_merge_check(p, f_idx, 2, G, soft2);   // collective under DOMAIN_DECOMP MPI
                    } else if (merge_check >= 2) {
                        compute_full_system_energy_for_merge_check(p, G, soft2);   // collective under MPI
                    }
                }
                g_subsystem_mgr.step_mergers += (int)mergers.size();
                if (!mergers.empty()) {
                    merged_here = true;
                    // Compaction of this range only; the tail shifts down, which callers see as a shorter range
                    int k = compact_zero_mass_range(p, start, count);
                    sync_after_removal(p, dp);
                    n_removed += k;
                    count -= k;
                    if (count <= 0) {
                        g_subsys_phase.add(SubsystemPhaseTimes::DT_MERGE, dt_clock.lap());
                        g_profiler.stop(StepProfiler::SUBSYSTEM_DT);
                        return n_removed;
                    }
                    g_subsystem_mgr.update_particle_flags(p);
                }
            }
            g_subsys_phase.add(SubsystemPhaseTimes::DT_MERGE, dt_clock.lap());
            g_profiler.stop(StepProfiler::SUBSYSTEM_DT);
        }
#endif
        if (!merged_here || dt_pass >= 3) break;
    }

#ifdef ENABLE_COLLISIONAL
    // A set that is one subsystem (or one particle) has no interaction left for the recursion to resolve: the
    // members' mutual force is the subsystem's (LogH), and external perturbations reach it only from the parent
    // levels. Recursing would only cut its LogH integration into 2^d pieces; one FSI step over the pivot (drift and
    // one subsystem advance) is the same Hamiltonian, exact to the GBS tolerance.
    if (p.collisional && count <= LOGH_MAX_BODIES && pivot_dt * 0.5 >= dt_min) {
        bool one_subsystem = (count == 1);
        if (!one_subsystem) {
            int s0 = -2, same = 1;
            auto h_sid = host_copy(Kokkos::subview(p.subsystem_id, Kokkos::make_pair(start, start + count)));
            for (int k = 0; k < count; k++) {
                int sk = h_sid(k);
                if (sk < 0 || (s0 != -2 && sk != s0)) { same = 0; break; }
                s0 = sk;
            }
            // Not for a triple: whether a (stable, re-evaluated in the advance) triple goes secular depends on the
            // step it is advanced with (inner orbits per dt), so the longer pivot would hand it to the orbit-averaged
            // evolution where the recursion uses LogH (200k, 10 % binaries: |dE/E| 5e-10 -> 3e-9 within three steps
            // of the first secular triple)
            one_subsystem = same && count != 3;
        }
        if (one_subsystem) {
            ledger_type(5);
            if (depth < HHSCounters::MAX_DEPTH) g_hhs_counters.isolated_sets[depth]++;
            fsi_step(p, start, count, G, soft2, pivot_dt, false, true);
            return n_removed;
        }
    }
#endif

    // Partition into slow (dt >= pivot) and fast (dt < pivot)
    g_profiler.start();
    int slow_count = partition_by_pivot(p, start, count, pivot_dt);
    g_profiler.stop(StepProfiler::PARTITION);
    int slow_start = start;
    int fast_start = start + slow_count;
    int fast_count = count - slow_count;

    // Tree availability for sub-calls (either built here or inherited)
    bool tree_for_subs = global_tree_available || tree_built_for_subset;

    // Base case: all particles are slow — reuse fused forces for first FSI kick, and FSAL-chain into second half-step
    if (fast_count == 0) {
        ledger_type(2);
        // FROST Algorithm 3 with an empty fast set: fsi(S, tau/2) twice, on every path (one step of tau: 16x the
        // energy error at the same time, 6655494). Between k=0 and k=1, positions are untouched, so k=1 reuses k=0's
        // closing self-acceleration whenever can_reuse_slow_forces(p) holds.
        const double h = pivot_dt * 0.5;
        const bool chain_k1 = can_reuse_slow_forces(p);
        const bool fmm_d0_leaf = fmm_depth_ok && count >= fmm_threshold;
        if (dp && global_tree_available && tree_eligible) {
            for (int k = 0; k < 2; k++)
                fsi_step_distributed(*dp, start, count, G, soft2, h, k == 0 ? forces_valid : chain_k1, false, 0);
        } else if (use_mpi) {
            for (int k = 0; k < 2; k++)
                fsi_step_distributed(*dp, start, count, G, soft2, h, k == 0 ? forces_valid : chain_k1,
                                     k == 0 && tree_built_for_subset, -1, !fmm_d0_leaf);
        } else {
            fsi_step(p, start, count, G, soft2, h, forces_valid, !fmm_d0_leaf);
            fsi_step(p, start, count, G, soft2, h, chain_k1, !fmm_d0_leaf);
        }
        return n_removed;
    }

    // HHS_CC: split the fast set into components when it falls apart (single-rank and MPI-distributed)
    const int cc_fast_cap = hhs_cc_max >= 0 ? hhs_cc_max : std::max(serial_n2_gpu, 65536);
    if (cc_set && !tree_eligible && fast_count >= 2 && fast_count <= cc_fast_cap) {
        g_profiler.start();
        std::vector<int> comps = cc_components(p, fast_start, fast_count, pivot_dt, G, soft2, eta, hhs_cc_min);
        g_profiler.stop(StepProfiler::PARTITION);
        if (!host_exec() && depth < HHSCounters::MAX_DEPTH) {
            g_hhs_counters.cc_calls[depth]++;
            g_hhs_counters.cc_comps[depth] += (long long)comps.size();
            g_hhs_counters.cc_largest[depth] += *std::max_element(comps.begin(), comps.end());
        }
        if (comps.size() > 1) ledger_type(6);
        if (comps.size() > 1)
            return n_removed + hhs_cc_step(p, dp, slow_start, slow_count, fast_start, std::move(comps), pivot_dt,
                                           G, soft2, dt_min, eta, depth);
    }

    // Base case: all particles are fast
    if (slow_count == 0) {
        ledger_type(3);
        if (use_mpi) g_hhs_counters.slow0_dist++;
        else g_hhs_counters.slow0_local++;
#ifdef ENABLE_COLLISIONAL
        if (p.collisional) slow0_record_set(p, start, count, pivot_dt, G);
#endif
        double sub_pivot = pivot_dt * 0.5;
        int k = hhs_fsi_recursive(p, dp, start, count, sub_pivot,
                                  G, soft2, dt_min, eta, true, tree_for_subs, depth + 1);
        n_removed += k;
        count -= k;
        n_removed += hhs_fsi_recursive(p, dp, start, count, sub_pivot,
                                       G, soft2, dt_min, eta, false, tree_for_subs, depth + 1);
        return n_removed;
    }

    ledger_type(4);
    long long cross_pairs = 2LL * slow_count * fast_count;

    // Re-sync packed positions after partition reorder (only needed for MPI)
    if (use_mpi) {
        g_profiler.start();
        p.pack_pos_range(start, count);
        g_profiler.stop(StepProfiler::PACK_DATA);
    }

    // ==========================================================================
    // ALGORITHM 4: HHS-FSI with slow (S) and fast (F) particles
    // ==========================================================================

    // Tree / FMM flags for cross-force and self-force (depth == 0 for modes 1/2; all depths >= 0 for mode 3)
    bool use_tree_cross = tree_for_subs && use_tree && count >= tree_threshold;
    bool use_tree_self = tree_for_subs && use_tree && slow_count >= tree_threshold;
    const bool use_fmm_self = !use_tree_self && fmm_depth_ok && slow_count >= fmm_threshold;
    const bool use_fmm_cross = !use_tree_cross && use_fmm && fmm_hhs_mode >= 2 &&
                               (depth == 0 || fmm_hhs_mode >= 3) && (slow_count + fast_count) >= fmm_threshold;

    // Mark slow/fast/other in global tree
    if (use_tree_cross || use_tree_self) {
        g_profiler.start();
        if (use_tree_cross)
            g_octree.update_subsets_3flag(p, start, count, slow_count);
        else
            g_octree.update_subsets(p, slow_start, slow_count);
        g_profiler.stop(StepProfiler::TREE_MAINT);
    }

#ifdef ENABLE_COLLISIONAL
    // Save subsystem state before recursive calls can overwrite it
    auto saved_active = g_subsystem_mgr.active;
#endif

    // Step 1: Cross-force S<->F then kick (dt/6)
    g_profiler.start();
    if (use_tree_cross) {
        cross_acceleration_global_tree(p, slow_start, slow_count,
                                        fast_start, fast_count, G, soft2);
    } else if (use_fmm_cross) {
        if (use_mpi) {
            fmm_cross_acceleration_distributed(*dp, slow_start, slow_count, fast_count, G, soft2);
        } else {
            fmm_cross_acceleration(p, slow_start, slow_count, fast_count, G, soft2);
        }
    } else if (use_mpi) {
        p.pack_pos_range(slow_start, slow_count + fast_count);
        cross_acceleration_distributed(*dp, slow_start, slow_count, fast_start, fast_count, G, soft2);
    } else {
        cross_acceleration(p, slow_start, slow_count, fast_start, fast_count, G, soft2);
    }
    g_profiler.stop(StepProfiler::CROSS_FORCE, use_fmm_cross ? 0LL : cross_pairs);
    g_profiler.start();
    force_err_inject(p, slow_start, slow_count + fast_count, slow_count + fast_count);
    {
#ifdef ENABLE_COLLISIONAL
        cm_tide::KickSrcScope cmt_src(fast_start, fast_count, pivot_dt, G);   // cross kicks: sources = the other set
#endif
        kick_velocities(p, slow_start, slow_count, pivot_dt * FSI_KICK);
    }
    {
#ifdef ENABLE_COLLISIONAL
        cm_tide::KickSrcScope cmt_src(slow_start, slow_count, pivot_dt, G);
#endif
        kick_velocities(p, fast_start, fast_count, pivot_dt * FSI_KICK);
    }
    g_profiler.stop(StepProfiler::DRIFT_KICK);

    // Step 2: FSI half-step on slow
    const bool cache_slow = !use_tree_self && !use_tree_cross && can_reuse_slow_forces(p);
    if (use_tree_self || use_tree_cross) {
        fsi_step_distributed(*dp, slow_start, slow_count, G, soft2, pivot_dt * 0.5,
                             false, false, 0);
    } else if (use_mpi) {
        fsi_step_distributed(*dp, slow_start, slow_count, G, soft2, pivot_dt * 0.5,
                             false, false, -1, !use_fmm_self);
    } else {
        fsi_step(p, slow_start, slow_count, G, soft2, pivot_dt * 0.5, false, !use_fmm_self);
    }
    if (cache_slow) save_slow_acc(depth, p, slow_start, slow_count);

    // Step 3: Recurse on fast (first half) — always compute fresh timesteps
    int k1 = hhs_fsi_recursive(p, dp, fast_start, fast_count, pivot_dt * 0.5,
                               G, soft2, dt_min, eta, false, tree_for_subs, depth + 1);
    n_removed += k1;
    fast_count -= k1;
    count -= k1;

    // Restore subsystem state after recursion overwrote it
#ifdef ENABLE_COLLISIONAL
    g_profiler.start();
    g_subsystem_mgr.restore_active(saved_active);
    // The flags go by particle id; partitions below moved particles since the map was last built
    if (!g_subsystem_mgr.active.empty()) g_subsystem_mgr.rebuild_pid_to_idx(p);
    g_subsystem_mgr.update_particle_flags(p);
    g_profiler.stop(StepProfiler::SUBSYSTEM_BOOKKEEP);
#endif

    // Restore tree state after steps 2-3
    if (use_tree_cross || use_tree_self) {
        g_profiler.start();
        if (use_tree_cross)
            g_octree.update_subsets_3flag(p, start, count, slow_count);
        else
            g_octree.update_subsets(p, slow_start, slow_count);
        g_profiler.stop(StepProfiler::TREE_MAINT);
    }

    // Step 4: Cross-kick S<->F with gradient (2dt/3)
    // Re-sync packed positions: step 3's recursion may have run locally (use_mpi=false)
    // modifying SoA positions via drifts without updating pos_packed.
    if (use_mpi) {
        g_profiler.start();
        p.pack_pos_range(slow_start, slow_count + fast_count);
        g_profiler.stop(StepProfiler::PACK_DATA);
    }
    g_profiler.start();
    const bool fmm_cross_mid = use_fmm_cross && fast_count > 0 && (slow_count + fast_count) >= fmm_threshold;
    if (use_tree_cross) {
        cross_acceleration_and_gradient_global_tree(p, slow_start, slow_count,
                                                     fast_start, fast_count, G, soft2, pivot_dt);
    } else if (fmm_cross_mid) {
        if (use_mpi) {
            fmm_cross_acceleration_and_gradient_distributed(*dp, slow_start, slow_count,
                                                            fast_count, G, soft2, pivot_dt);
        } else {
            fmm_cross_acceleration_and_gradient(p, slow_start, slow_count, fast_count, G, soft2, pivot_dt);
        }
    } else if (use_mpi) {
        cross_acceleration_and_gradient_distributed(*dp, slow_start, slow_count,
                                                    fast_start, fast_count, G, soft2, pivot_dt);
    } else {
        cross_acceleration(p, slow_start, slow_count, fast_start, fast_count, G, soft2);
        cross_gradient_correction(p, slow_start, slow_count, fast_start, fast_count, G, soft2, pivot_dt);
    }
    g_profiler.stop(StepProfiler::CROSS_GRAD, fmm_cross_mid ? 0LL : cross_pairs * 2);
    g_profiler.start();
    force_err_inject(p, slow_start, slow_count + fast_count, slow_count + fast_count);
    {
#ifdef ENABLE_COLLISIONAL
        cm_tide::KickSrcScope cmt_src(fast_start, fast_count, pivot_dt, G);   // cross kicks: sources = the other set
#endif
        kick_velocities(p, slow_start, slow_count, pivot_dt * FSI_MOD_KICK);
    }
    {
#ifdef ENABLE_COLLISIONAL
        cm_tide::KickSrcScope cmt_src(slow_start, slow_count, pivot_dt, G);
#endif
        kick_velocities(p, fast_start, fast_count, pivot_dt * FSI_MOD_KICK);
    }
    g_profiler.stop(StepProfiler::DRIFT_KICK);

    // Step 5: Recurse on fast (second half)
    int k2 = hhs_fsi_recursive(p, dp, fast_start, fast_count, pivot_dt * 0.5,
                               G, soft2, dt_min, eta, false, tree_for_subs, depth + 1);
    n_removed += k2;
    fast_count -= k2;
    count -= k2;

    // Restore again for the second half-step on slow
#ifdef ENABLE_COLLISIONAL
    g_profiler.start();
    g_subsystem_mgr.restore_active(saved_active);
    // The flags go by particle id; partitions below moved particles since the map was last built
    if (!g_subsystem_mgr.active.empty()) g_subsystem_mgr.rebuild_pid_to_idx(p);
    g_subsystem_mgr.update_particle_flags(p);
    g_profiler.stop(StepProfiler::SUBSYSTEM_BOOKKEEP);
#endif

    // Restore tree state for step 6 and 7
    if (use_tree_cross || use_tree_self) {
        g_profiler.start();
        if (use_tree_cross)
            g_octree.update_subsets_3flag(p, start, count, slow_count);
        else
            g_octree.update_subsets(p, slow_start, slow_count);
        g_profiler.stop(StepProfiler::TREE_MAINT);
    }

    // Step 6: FSI half-step on slow (reuse cached closing self-acceleration of Step 2 when no fast mergers occurred)
    const bool reuse_slow = cache_slow && (k1 + k2 == 0);
    if (reuse_slow) restore_slow_acc(depth, p, slow_start, slow_count);
    if (use_tree_self || use_tree_cross) {
        fsi_step_distributed(*dp, slow_start, slow_count, G, soft2, pivot_dt * 0.5,
                             false, false, 0);
    } else if (use_mpi) {
        fsi_step_distributed(*dp, slow_start, slow_count, G, soft2, pivot_dt * 0.5,
                             reuse_slow, false, -1, !use_fmm_self);
    } else {
        fsi_step(p, slow_start, slow_count, G, soft2, pivot_dt * 0.5, reuse_slow, !use_fmm_self);
    }

    // Refresh tree for step 7 cross-force (step 6 FSI drifted slow particles)
    if (use_tree_cross) {
        g_profiler.start();
        g_octree.update_subsets_3flag(p, start, count, slow_count);
        g_profiler.stop(StepProfiler::TREE_MAINT);
    }

    // Step 7: Cross-force S<->F then kick (dt/6)
    g_profiler.start();
    const bool fmm_cross_end = use_fmm_cross && fast_count > 0 && (slow_count + fast_count) >= fmm_threshold;
    if (use_tree_cross) {
        cross_acceleration_global_tree(p, slow_start, slow_count,
                                        fast_start, fast_count, G, soft2);
    } else if (fmm_cross_end) {
        if (use_mpi) {
            fmm_cross_acceleration_distributed(*dp, slow_start, slow_count, fast_count, G, soft2);
        } else {
            fmm_cross_acceleration(p, slow_start, slow_count, fast_count, G, soft2);
        }
    } else if (use_mpi) {
        p.pack_pos_range(slow_start, slow_count + fast_count);
        cross_acceleration_distributed(*dp, slow_start, slow_count, fast_start, fast_count, G, soft2);
    } else {
        cross_acceleration(p, slow_start, slow_count, fast_start, fast_count, G, soft2);
    }
    g_profiler.stop(StepProfiler::CROSS_FORCE, fmm_cross_end ? 0LL : 2LL * slow_count * fast_count);
    g_profiler.start();
    force_err_inject(p, slow_start, slow_count + fast_count, slow_count + fast_count);
    {
#ifdef ENABLE_COLLISIONAL
        cm_tide::KickSrcScope cmt_src(fast_start, fast_count, pivot_dt, G);   // cross kicks: sources = the other set
#endif
        kick_velocities(p, slow_start, slow_count, pivot_dt * FSI_KICK);
    }
    {
#ifdef ENABLE_COLLISIONAL
        cm_tide::KickSrcScope cmt_src(slow_start, slow_count, pivot_dt, G);
#endif
        kick_velocities(p, fast_start, fast_count, pivot_dt * FSI_KICK);
    }
    g_profiler.stop(StepProfiler::DRIFT_KICK);
    return n_removed;
}

// Distributed HHS-FSI - main entry point
void hhs_fsi_step_distributed(DistributedParticles& dp, double pivot_dt,
                              double G, double soft2, double dt_min,
                              double eta, int global_levels) {
    if (dp.N_total == 0) return;

    (void)global_levels;  // Not used in new implementation

    // Reset debug counters
    g_hhs_counters.reset();

#ifdef ENABLE_COLLISIONAL
    if (dp.local.collisional) g_subsystem_mgr.reset_step_diagnostics();
#endif

#ifdef USE_MPI
    bool is_distributed = MPIComm::size() > 1;
#else
    bool is_distributed = false;
#endif

    // Global PN1.0 half-kick before FSI (Rantala et al. 2023, Section 3.7)
#ifdef ENABLE_COLLISIONAL
    bool do_global_pn = dp.local.collisional && (g_collisional.pn_order & 1) &&
                        g_collisional.c_code > 0.0;
    if (do_global_pn) {
        StepProfiler::Region r_(g_profiler, StepProfiler::GLOBAL_PN);
        global_pn1_kick(dp.local, 0, dp.N_total, G, g_collisional.c_code,
                        g_collisional.m_pn, pivot_dt * 0.5);
    }
#endif

    // Unified recursion: dp != nullptr enables MPI dispatch for large subsets
    // Single-rank mode: MPI allgather is a no-op, all forces use local GPU
    hhs_fsi_recursive(dp.local, is_distributed ? &dp : nullptr,
                      0, dp.N_total, pivot_dt, G, soft2, dt_min, eta, false);
#ifdef ENABLE_COLLISIONAL
    // Placeholders still left (merged in a range not entered again this step) go before the diagnostics
    if (dp.local.collisional && range_has_ghost(dp.local, 0, dp.local.N)) {
        StepProfiler::Region r_(g_profiler, StepProfiler::GHOST_COMPACT);
        if (compact_zero_mass_range(dp.local, 0, dp.local.N) > 0) {
            sync_after_removal(dp.local, &dp);
            g_subsystem_mgr.update_particle_flags(dp.local);
        }
    }
#endif

    // Global PN1.0 half-kick after FSI (Rantala et al. 2023, Section 3.7)
#ifdef ENABLE_COLLISIONAL
    if (do_global_pn) {
        StepProfiler::Region r_(g_profiler, StepProfiler::GLOBAL_PN);
        global_pn1_kick(dp.local, 0, dp.N_total, G, g_collisional.c_code,
                        g_collisional.m_pn, pivot_dt * 0.5);
    }
    // print_step_summary moved into unified block below
#endif

#ifdef ENABLE_COLLISIONAL
    if (dp.local.collisional) profile_subsystem_counters();
#endif
    // Unified post-step summary: HHS hierarchy + subsystem stats
    StepProfiler::Region r_print_(g_profiler, StepProfiler::STEP_PRINT);
#ifdef USE_MPI
    if (MPIComm::rank() == 0)
#endif
    {
        // --- HHS Hierarchy ---
        std::printf("\n  --- HHS Hierarchy (mpi=%d gpu=%d cpu=%d) ",
                    g_hhs_counters.distributed, g_hhs_counters.local, g_hhs_counters.cpu);
        for (int i = 0; i < 40; i++) std::printf("-");
        std::printf("\n");

        // Find last populated depth (across all paths: distributed, local GPU, CPU serial)
        int last_depth = -1;
        for (int d = HHSCounters::MAX_DEPTH - 1; d >= 0; d--) {
            if (g_hhs_counters.dist_depth_calls[d] > 0 || g_hhs_counters.local_depth_calls[d] > 0 || g_hhs_counters.cpu_depth_calls[d] > 0) {
                last_depth = d;
                break;
            }
        }
        for (int d = 0; d <= last_depth; d++) {
            int dc = g_hhs_counters.dist_depth_calls[d];
            int lc = g_hhs_counters.local_depth_calls[d];
            int cc = g_hhs_counters.cpu_depth_calls[d];
            int total_calls = dc + lc + cc;
            long long total_count = g_hhs_counters.dist_depth_count[d] + g_hhs_counters.local_depth_count[d] + g_hhs_counters.cpu_depth_count[d];
            long long avg_n = total_calls > 0 ? total_count / total_calls : 0;
            std::printf("    L%d: %3d calls", d, total_calls);
            if (dc > 0 || lc > 0 || cc > 0) {
                std::printf(" [");
                bool first = true;
                if (dc > 0) { std::printf("mpi=%d", dc); first = false; }
                if (lc > 0) { std::printf("%sgpu=%d", first ? "" : " ", lc); first = false; }
                if (cc > 0) { std::printf("%scpu=%d", first ? "" : " ", cc); first = false; }
                std::printf("]");
            }
            std::printf("  avg_n=%5lld", avg_n);
            if (g_hhs_counters.dist_depth_ngb_pairs[d] > 0)
                std::printf("  ngb=%d", g_hhs_counters.dist_depth_ngb_pairs[d]);
            if (g_hhs_counters.dist_depth_l0_clamped[d] > 0)
                std::printf("  l0_clamp=%d", g_hhs_counters.dist_depth_l0_clamped[d]);
            if (g_hhs_counters.isolated_sets[d] > 0) std::printf("  isolated=%lld", g_hhs_counters.isolated_sets[d]);
            if (g_hhs_counters.cc_calls[d] > 0)
                std::printf("  cc: %lld calls, %.1f comps, largest %.0f", g_hhs_counters.cc_calls[d],
                            (double)g_hhs_counters.cc_comps[d] / g_hhs_counters.cc_calls[d],
                            (double)g_hhs_counters.cc_largest[d] / g_hhs_counters.cc_calls[d]);
            if (g_hhs_counters.local_depth_time[d] > 0.001)
                std::printf("  time=%.3fs", g_hhs_counters.local_depth_time[d]);
            std::printf("\n");
        }

#ifdef ENABLE_COLLISIONAL
        if (dp.local.collisional) {
            g_subsystem_mgr.print_step_summary();
            g_subsys_phase.report_and_reset();
        }
#endif
    }
}

// =============================================================================
// Phase 3 Domain-Decomposed Multi-Depth Collisional HHS-FSI over LET-FMM
// (FROST Algorithm 3/4, Rantala et al. 2023, over DomainParticles in O(N_total / R) RAM)
//
// Design & Collective Invariants:
//   1. Every MPI rank owns `dom.local[0..dom.N_owned)` (100% subsystem C.O.M. co-located!).
//   2. At each HHS depth `d` with `pivot_dt`, all ranks collectively exchange `N_set_glob` (`int64_t`).
//   3. When `N_set_glob <= max(fmm_threshold - 1, 2048)` (or when `use_fmm` is not active at depth `d`),
//      the active fast set across ALL ranks is tiny (`O(N_fast_glob) << O(N_total / R)`!). We gather ONLY
//      that tiny active subset `[start_loc, start_loc + count_loc)` into a compact temporary `Particles`
//      buffer, run exact `fp64` `hhs_fsi_recursive` (including `HHS_CC`, `LogH+SDAR`, `Secular`, `MSTAR`,
//      `PN`, and mergers), and scatter the updated active subset back onto each rank's owned slots!
//   4. When `N_set_glob >= fmm_threshold` (depth 0 and any large multi-rank fast set), EVERY operator stays
//      strictly rank-local + demand-driven `LET-FMM` + spatial `exchange_halo`:
//        - Neighbor detection + subsystem formation on `[start_loc, start_loc + count_loc)` (100% co-located!)
//        - Adaptive pair `dt` via local + boundary halo `compute_timestep_min_only` + `fmm_let_subset_*` (`GRAD_FRESH`)
//        - Collective `(N_slow_glob, N_fast_glob)` pivot split so every rank takes the exact same recursion branch
//        - `fsi_step_domain_let_subset` on `S` (with cached closing accelerations across fast substeps!)
//        - `fmm_let_cross_accelerations` & `fmm_let_cross_accelerations_and_gradient` for `S <-> F` kicks!
// =============================================================================
namespace {

FmmParams make_let_hhs_fmm_params(Particles& p, double G, double soft2) {
    FmmParams prm;
    prm.p = fmm_order;
    prm.p_grad = fmm_grad_order;
    prm.theta = fmm_theta;
    prm.n_leaf = fmm_n_leaf;
    prm.grid_rotations = fmm_grid_rotations;
    prm.kernel = (g_softening.spline && soft2 > 0.0) ? 2 : 0;
    prm.eps = prm.kernel == 2 ? std::sqrt(soft2) : 0.0;
    prm.G = G;
    prm.min_far_sep = std::max(prm.min_far_sep, fmm_min_far_sep);
#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        double sub_sep = 1.05 * g_subsystem_mgr.max_member_separation(p);
#ifdef USE_MPI
        if (MPIComm::is_distributed()) {
            double glob_sep = sub_sep;
            MPI_CHECK(MPI_Allreduce(&sub_sep, &glob_sep, 1, MPI_DOUBLE, MPI_MAX, MPIComm::comm()));
            sub_sep = glob_sep;
        }
#endif
        prm.min_far_sep = std::max(prm.min_far_sep, sub_sep);
    }
#else
    (void)p;
#endif
    return prm;
}

struct DomSubPod {
    int owner_rank = 0;
    double x = 0, y = 0, z = 0;
    int64_t ix = 0, iy = 0, iz = 0;
    double vx = 0, vy = 0, vz = 0;
    double cvx = 0, cvy = 0, cvz = 0;
    double ax = 0, ay = 0, az = 0;
    double mass = 0, dt_adapt = 0;
    int level = 0, orig_index = 0;
    int particle_id = 0, subsystem_id = -1, stellar_type = 1;
    double m_zams = 0, stellar_age = 0, stellar_radius = 0, luminosity = 0, core_mass = 0;
    double spin[3] = {0, 0, 0};
    double spin_mag = 0, dt_level0 = 0, grad_mag = 0;
};

// Gather a small active subset `dom.local[start_loc .. start_loc + count_loc)` across ranks, run exact `hhs_fsi_recursive`
// on rank 0 (with persistent LogH/SDAR state transferred from each rank's co-located subsystems!), and scatter back!
int run_small_active_subset_exact(DomainParticles& dom, int start_loc, int& count_loc,
                                  double pivot_dt, double G, double soft2, double dt_min, double eta,
                                  bool dt_valid, int depth) {
    Particles& p_loc = dom.local;
    if (!MPIComm::is_distributed() || MPIComm::size() <= 1) {
        const int rem = hhs_fsi_recursive(p_loc, nullptr, start_loc, count_loc, pivot_dt, G, soft2, dt_min, eta, dt_valid, false, depth);
        count_loc -= rem;
        dom.N_owned -= rem;
        dom.N_total = dom.N_owned;
        return rem;
    }
#ifdef USE_MPI
    const int R = MPIComm::size();
    const int my_rank = MPIComm::rank();
    const bool coll = p_loc.collisional;

    std::vector<DomSubPod> send_pod(count_loc);
    if (count_loc > 0) {
        auto sub = [&](auto v) {
            return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, Kokkos::make_pair(start_loc, start_loc + count_loc)));
        };
        auto hx = sub(p_loc.x), hy = sub(p_loc.y), hz = sub(p_loc.z);
        const bool has_ip = p_loc.has_int_pos();
        Kokkos::View<int64_t*, Kokkos::HostSpace> hix, hiy, hiz;
        if (has_ip) { hix = sub(p_loc.ix); hiy = sub(p_loc.iy); hiz = sub(p_loc.iz); }
        auto hvx = sub(p_loc.vx), hvy = sub(p_loc.vy), hvz = sub(p_loc.vz);
        auto hcvx = sub(p_loc.cvx), hcvy = sub(p_loc.cvy), hcvz = sub(p_loc.cvz);
        auto hax = sub(p_loc.ax), hay = sub(p_loc.ay), haz = sub(p_loc.az);
        auto hm = sub(p_loc.mass), hdt = sub(p_loc.dt_adapt);
        auto hlev = sub(p_loc.level), horig = sub(p_loc.orig_index);
        for (int i = 0; i < count_loc; i++) {
            auto& q = send_pod[i];
            q.owner_rank = my_rank;
            q.x = hx(i); q.y = hy(i); q.z = hz(i);
            if (has_ip) { q.ix = hix(i); q.iy = hiy(i); q.iz = hiz(i); }
            else { q.ix = 0; q.iy = 0; q.iz = 0; }
            q.vx = hvx(i); q.vy = hvy(i); q.vz = hvz(i);
            q.cvx = hcvx(i); q.cvy = hcvy(i); q.cvz = hcvz(i);
            q.ax = hax(i); q.ay = hay(i); q.az = haz(i);
            q.mass = hm(i); q.dt_adapt = hdt(i);
            q.level = hlev(i); q.orig_index = horig(i);
        }
#ifdef ENABLE_COLLISIONAL
        if (coll) {
            auto hpid = sub(p_loc.particle_id), hsid = sub(p_loc.subsystem_id), hkw = sub(p_loc.stellar_type);
            auto hmz = sub(p_loc.m_zams), hage = sub(p_loc.stellar_age), hrad = sub(p_loc.stellar_radius);
            auto hlum = sub(p_loc.luminosity), hcore = sub(p_loc.core_mass);
            auto hsm = sub(p_loc.spin_mag), hdt0 = sub(p_loc.dt_level0), hgm = sub(p_loc.grad_mag);
            auto hsp = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), Kokkos::subview(p_loc.spin_vec, Kokkos::make_pair(start_loc, start_loc + count_loc), Kokkos::ALL));
            for (int i = 0; i < count_loc; i++) {
                auto& q = send_pod[i];
                q.particle_id = hpid(i); q.subsystem_id = hsid(i); q.stellar_type = hkw(i);
                q.m_zams = hmz(i); q.stellar_age = hage(i); q.stellar_radius = hrad(i);
                q.luminosity = hlum(i); q.core_mass = hcore(i);
                q.spin[0] = hsp(i, 0); q.spin[1] = hsp(i, 1); q.spin[2] = hsp(i, 2);
                q.spin_mag = hsm(i); q.dt_level0 = hdt0(i); q.grad_mag = hgm(i);
            }
        }
#endif
    }

    std::vector<int> cnts(R, 0), byte_cnts(R, 0), byte_disp(R, 0);
    MPI_CHECK(MPI_Allgather(&count_loc, 1, MPI_INT, cnts.data(), 1, MPI_INT, MPIComm::comm()));
    int tot_sub = 0;
    for (int r = 0; r < R; r++) {
        byte_disp[r] = tot_sub * (int)sizeof(DomSubPod);
        byte_cnts[r] = cnts[r] * (int)sizeof(DomSubPod);
        tot_sub += cnts[r];
    }
    if (tot_sub <= 0) return 0;

    const bool dist_subset = (R > 1) && (serial_n2_gpu == 0 || tot_sub > serial_n2_gpu);

    std::vector<DomSubPod> all_pod((dist_subset || my_rank == 0) ? tot_sub : 0);
    if (dist_subset) {
        MPI_CHECK(MPI_Allgatherv(send_pod.data(), byte_cnts[my_rank], MPI_BYTE,
                                 all_pod.data(), byte_cnts.data(), byte_disp.data(), MPI_BYTE, MPIComm::comm()));
    } else if (my_rank == 0) {
        if (count_loc > 0) std::memcpy(all_pod.data(), send_pod.data(), (size_t)count_loc * sizeof(DomSubPod));
        std::vector<MPI_Request> g_reqs;
        for (int r = 1; r < R; r++) {
            if (cnts[r] > 0) {
                MPI_Request rq;
                MPI_CHECK(MPI_Irecv(reinterpret_cast<char*>(all_pod.data()) + byte_disp[r], byte_cnts[r], MPI_BYTE, r, 610, MPIComm::comm(), &rq));
                g_reqs.push_back(rq);
            }
        }
        if (!g_reqs.empty()) MPI_CHECK(MPI_Waitall((int)g_reqs.size(), g_reqs.data(), MPI_STATUSES_IGNORE));
    } else if (count_loc > 0) {
        MPI_CHECK(MPI_Send(send_pod.data(), count_loc * (int)sizeof(DomSubPod), MPI_BYTE, 0, 610, MPIComm::comm()));
    }

    auto populate_p_sub = [&](Particles& p_sub) {
        p_sub.allocate(tot_sub, coll);
        p_sub.N = tot_sub;
        auto hx = Kokkos::create_mirror_view(p_sub.x), hy = Kokkos::create_mirror_view(p_sub.y), hz = Kokkos::create_mirror_view(p_sub.z);
        const bool has_ip = p_sub.has_int_pos();
        decltype(Kokkos::create_mirror_view(p_sub.ix)) hix, hiy, hiz;
        if (has_ip) { hix = Kokkos::create_mirror_view(p_sub.ix); hiy = Kokkos::create_mirror_view(p_sub.iy); hiz = Kokkos::create_mirror_view(p_sub.iz); }
        auto hvx = Kokkos::create_mirror_view(p_sub.vx), hvy = Kokkos::create_mirror_view(p_sub.vy), hvz = Kokkos::create_mirror_view(p_sub.vz);
        auto hcvx = Kokkos::create_mirror_view(p_sub.cvx), hcvy = Kokkos::create_mirror_view(p_sub.cvy), hcvz = Kokkos::create_mirror_view(p_sub.cvz);
        auto hax = Kokkos::create_mirror_view(p_sub.ax), hay = Kokkos::create_mirror_view(p_sub.ay), haz = Kokkos::create_mirror_view(p_sub.az);
        auto hm = Kokkos::create_mirror_view(p_sub.mass), hdt = Kokkos::create_mirror_view(p_sub.dt_adapt);
        auto hlev = Kokkos::create_mirror_view(p_sub.level), horig = Kokkos::create_mirror_view(p_sub.orig_index);
        for (int i = 0; i < tot_sub; i++) {
            const auto& q = all_pod[i];
            hx(i) = q.x; hy(i) = q.y; hz(i) = q.z;
            if (has_ip) { hix(i) = q.ix; hiy(i) = q.iy; hiz(i) = q.iz; }
            hvx(i) = q.vx; hvy(i) = q.vy; hvz(i) = q.vz;
            hcvx(i) = q.cvx; hcvy(i) = q.cvy; hcvz(i) = q.cvz;
            hax(i) = q.ax; hay(i) = q.ay; haz(i) = q.az;
            hm(i) = q.mass; hdt(i) = q.dt_adapt;
            hlev(i) = q.level; horig(i) = q.orig_index;
        }
        Kokkos::deep_copy(p_sub.x, hx); Kokkos::deep_copy(p_sub.y, hy); Kokkos::deep_copy(p_sub.z, hz);
        if (has_ip) { Kokkos::deep_copy(p_sub.ix, hix); Kokkos::deep_copy(p_sub.iy, hiy); Kokkos::deep_copy(p_sub.iz, hiz); }
        Kokkos::deep_copy(p_sub.vx, hvx); Kokkos::deep_copy(p_sub.vy, hvy); Kokkos::deep_copy(p_sub.vz, hvz);
        Kokkos::deep_copy(p_sub.cvx, hcvx); Kokkos::deep_copy(p_sub.cvy, hcvy); Kokkos::deep_copy(p_sub.cvz, hcvz);
        Kokkos::deep_copy(p_sub.ax, hax); Kokkos::deep_copy(p_sub.ay, hay); Kokkos::deep_copy(p_sub.az, haz);
        Kokkos::deep_copy(p_sub.mass, hm); Kokkos::deep_copy(p_sub.dt_adapt, hdt);
        Kokkos::deep_copy(p_sub.level, hlev); Kokkos::deep_copy(p_sub.orig_index, horig);
#ifdef ENABLE_COLLISIONAL
        if (coll) {
            auto hpid = Kokkos::create_mirror_view(p_sub.particle_id), hsid = Kokkos::create_mirror_view(p_sub.subsystem_id), hkw = Kokkos::create_mirror_view(p_sub.stellar_type);
            auto hmz = Kokkos::create_mirror_view(p_sub.m_zams), hage = Kokkos::create_mirror_view(p_sub.stellar_age), hrad = Kokkos::create_mirror_view(p_sub.stellar_radius);
            auto hlum = Kokkos::create_mirror_view(p_sub.luminosity), hcore = Kokkos::create_mirror_view(p_sub.core_mass);
            auto hsm = Kokkos::create_mirror_view(p_sub.spin_mag), hdt0 = Kokkos::create_mirror_view(p_sub.dt_level0), hgm = Kokkos::create_mirror_view(p_sub.grad_mag);
            auto hsp = Kokkos::create_mirror_view(p_sub.spin_vec);
            for (int i = 0; i < tot_sub; i++) {
                const auto& q = all_pod[i];
                hpid(i) = q.particle_id; hsid(i) = -1; hkw(i) = q.stellar_type;
                hmz(i) = q.m_zams; hage(i) = q.stellar_age; hrad(i) = q.stellar_radius;
                hlum(i) = q.luminosity; hcore(i) = q.core_mass;
                hsp(i, 0) = q.spin[0]; hsp(i, 1) = q.spin[1]; hsp(i, 2) = q.spin[2];
                hsm(i) = q.spin_mag; hdt0(i) = q.dt_level0; hgm(i) = q.grad_mag;
            }
            Kokkos::deep_copy(p_sub.particle_id, hpid); Kokkos::deep_copy(p_sub.subsystem_id, hsid); Kokkos::deep_copy(p_sub.stellar_type, hkw);
            Kokkos::deep_copy(p_sub.m_zams, hmz); Kokkos::deep_copy(p_sub.stellar_age, hage); Kokkos::deep_copy(p_sub.stellar_radius, hrad);
            Kokkos::deep_copy(p_sub.luminosity, hlum); Kokkos::deep_copy(p_sub.core_mass, hcore);
            Kokkos::deep_copy(p_sub.spin_vec, hsp); Kokkos::deep_copy(p_sub.spin_mag, hsm);
            Kokkos::deep_copy(p_sub.dt_level0, hdt0); Kokkos::deep_copy(p_sub.grad_mag, hgm);
        }
#endif
        p_sub.pack_pos_range(0, tot_sub);
        p_sub.pack_vel_range(0, tot_sub);
    };

    std::vector<DomSubPod> my_ret;
    int new_count_loc = 0;

    if (dist_subset) {
        // Large fast subset (`tot_sub > serial_n2_gpu`, e.g. `depth0_slow` depth>=1 at N=1M): run replicated
        // multi-GPU `DistributedParticles` across all R ranks/APUs in parallel instead of serializing onto Rank 0!
        DistributedParticles dp_sub;
        populate_p_sub(dp_sub.local);
        dp_sub.sync_count();
        const int max_per_rank = (tot_sub + R - 1) / R;
        dp_sub.mpi_acc_send_buf = Kokkos::View<double*>("sub_mpi_acc_send", 3 * max_per_rank);
        dp_sub.mpi_acc_recv_buf = Kokkos::View<double*>("sub_mpi_acc_recv", 3 * tot_sub);
        dp_sub.mpi_counts.resize(R);
        dp_sub.mpi_displs.resize(R);
        dp_sub.host_send_dt.resize(max_per_rank + 1);
        dp_sub.host_recv_dt.resize(tot_sub);

        std::unordered_map<int, int> uid_to_owner;
        uid_to_owner.reserve(tot_sub * 2);
        for (const auto& q : all_pod) {
            const int uid = coll ? q.particle_id : q.orig_index;
            uid_to_owner[uid] = q.owner_rank;
        }

#ifdef ENABLE_COLLISIONAL
        std::vector<Subsystem> saved_loc_subs;
        EnergyBookkeeping saved_books;
        if (coll) {
            saved_loc_subs = g_subsystem_mgr.active;
            saved_books = g_energy_books;
            StellarPropsCache::get().invalidate();
            g_subsystem_mgr.allocate_ngb_buffers(std::max(1000, tot_sub));
            g_subsystem_mgr.rebuild_pid_to_idx(dp_sub.local);
        }
#endif
        struct ScopedReplMode {
            bool prev;
            ScopedReplMode() : prev(MPIComm::domain_local_mode()) { MPIComm::set_domain_local_mode(false); }
            ~ScopedReplMode() { MPIComm::set_domain_local_mode(prev); }
        } repl_mode_guard_;

#ifdef ENABLE_COLLISIONAL
        SubtreeExternalScope ext_scope(p_loc, start_loc, count_loc, true);
#endif
        const int n_rem_sub = hhs_fsi_recursive(dp_sub.local, &dp_sub, 0, tot_sub, pivot_dt, G, soft2, dt_min, eta, false, false, depth);
        int n_after = tot_sub - n_rem_sub;
#ifdef ENABLE_COLLISIONAL
        if (coll && range_has_ghost(dp_sub.local, 0, n_after)) {
            const int kg = compact_zero_mass_range(dp_sub.local, 0, n_after);
            dp_sub.sync_count();
            n_after -= kg;
        }
        if (coll) {
            // Replicated `dp_sub` booked identical energy/P/L deltas on all R ranks; keep the delta on Rank 0 only
            // because `DOMAIN_DECOMP` diagnostics sum `g_energy_books` across all ranks (`MPI_Allreduce(MPI_SUM)`).
            if (my_rank != 0) g_energy_books = saved_books;
            StellarPropsCache::get().invalidate();
            g_subsystem_mgr.restore_active(saved_loc_subs);
        }
#endif
        Particles& p_sub = dp_sub.local;
        auto sub = [&](auto v) {
            return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, Kokkos::make_pair(0, n_after)));
        };
        auto hx = sub(p_sub.x), hy = sub(p_sub.y), hz = sub(p_sub.z);
        const bool has_ip = p_sub.has_int_pos();
        Kokkos::View<int64_t*, Kokkos::HostSpace> hix, hiy, hiz;
        if (has_ip) { hix = sub(p_sub.ix); hiy = sub(p_sub.iy); hiz = sub(p_sub.iz); }
        auto hvx = sub(p_sub.vx), hvy = sub(p_sub.vy), hvz = sub(p_sub.vz);
        auto hcvx = sub(p_sub.cvx), hcvy = sub(p_sub.cvy), hcvz = sub(p_sub.cvz);
        auto hax = sub(p_sub.ax), hay = sub(p_sub.ay), haz = sub(p_sub.az);
        auto hm = sub(p_sub.mass), hdt = sub(p_sub.dt_adapt);
        auto hlev = sub(p_sub.level), horig = sub(p_sub.orig_index);
#ifdef ENABLE_COLLISIONAL
        Kokkos::View<int*, Kokkos::HostSpace> hpid, hsid, hkw;
        Kokkos::View<double*, Kokkos::HostSpace> hmz, hage, hrad, hlum, hcore, hsm, hdt0, hgm;
        Kokkos::View<double*[3], Kokkos::LayoutRight, Kokkos::HostSpace> hsp;
        if (coll) {
            hpid = sub(p_sub.particle_id); hsid = sub(p_sub.subsystem_id); hkw = sub(p_sub.stellar_type);
            hmz = sub(p_sub.m_zams); hage = sub(p_sub.stellar_age); hrad = sub(p_sub.stellar_radius);
            hlum = sub(p_sub.luminosity); hcore = sub(p_sub.core_mass);
            hsm = sub(p_sub.spin_mag); hdt0 = sub(p_sub.dt_level0); hgm = sub(p_sub.grad_mag);
            hsp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p_sub.spin_vec, Kokkos::make_pair(0, n_after), Kokkos::ALL));
        }
#endif
        for (int i = 0; i < n_after; i++) {
            const int uid = coll ? hpid(i) : horig(i);
            auto it = uid_to_owner.find(uid);
            const int dst_r = (it != uid_to_owner.end()) ? it->second : 0;
            if (dst_r != my_rank) continue;
            DomSubPod q{};
            q.x = hx(i); q.y = hy(i); q.z = hz(i);
            if (has_ip) { q.ix = hix(i); q.iy = hiy(i); q.iz = hiz(i); }
            q.vx = hvx(i); q.vy = hvy(i); q.vz = hvz(i);
            q.cvx = hcvx(i); q.cvy = hcvy(i); q.cvz = hcvz(i);
            q.ax = hax(i); q.ay = hay(i); q.az = haz(i);
            q.mass = hm(i); q.dt_adapt = hdt(i);
            q.level = hlev(i); q.orig_index = horig(i);
#ifdef ENABLE_COLLISIONAL
            if (coll) {
                q.particle_id = hpid(i); q.subsystem_id = hsid(i); q.stellar_type = hkw(i);
                q.m_zams = hmz(i); q.stellar_age = hage(i); q.stellar_radius = hrad(i);
                q.luminosity = hlum(i); q.core_mass = hcore(i);
                q.spin[0] = hsp(i, 0); q.spin[1] = hsp(i, 1); q.spin[2] = hsp(i, 2);
                q.spin_mag = hsm(i); q.dt_level0 = hdt0(i); q.grad_mag = hgm(i);
            }
#endif
            q.owner_rank = dst_r;
            my_ret.push_back(q);
        }
        new_count_loc = (int)my_ret.size();
        dp_sub.free_shm_gather();
        dp_sub.local.deallocate();
    } else {
        std::vector<std::vector<DomSubPod>> ret_by_rank(R);
        std::vector<SubtreeExternalPod> r0_ext_pods;
#ifdef ENABLE_COLLISIONAL
        if (coll) {
            std::vector<SubtreeExternalPod> my_ext;
            if (p_loc.N > count_loc) {
                my_ext.reserve((size_t)(p_loc.N - count_loc));
                auto hx  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.x);
                auto hy  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.y);
                auto hz  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.z);
                auto hvx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.vx);
                auto hvy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.vy);
                auto hvz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.vz);
                auto hm  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_loc.mass);
                for (int k = 0; k < p_loc.N; k++) {
                    if (k >= start_loc && k < start_loc + count_loc) continue;
                    if (hm(k) <= 0.0) continue;
                    my_ext.push_back({hx(k), hy(k), hz(k), hvx(k), hvy(k), hvz(k), hm(k)});
                }
            }
            int my_b = (int)(my_ext.size() * sizeof(SubtreeExternalPod));
            std::vector<int> eb_cnt(R, 0), eb_dsp(R, 0);
            MPI_CHECK(MPI_Gather(&my_b, 1, MPI_INT, eb_cnt.data(), 1, MPI_INT, 0, MPIComm::comm()));
            int tot_eb = 0;
            if (my_rank == 0) {
                for (int r = 0; r < R; r++) { eb_dsp[r] = tot_eb; tot_eb += eb_cnt[r]; }
                r0_ext_pods.resize((size_t)tot_eb / sizeof(SubtreeExternalPod));
            }
            MPI_CHECK(MPI_Gatherv(my_ext.data(), my_b, MPI_BYTE,
                                  r0_ext_pods.data(), eb_cnt.data(), eb_dsp.data(), MPI_BYTE, 0, MPIComm::comm()));
        }
#endif
        if (my_rank == 0) {
            Particles p_sub;
            populate_p_sub(p_sub);
            Particles p_ext_r0;
#ifdef ENABLE_COLLISIONAL
            if (coll && !r0_ext_pods.empty()) {
                const int ne = (int)r0_ext_pods.size();
                p_ext_r0.allocate(ne, false);
                p_ext_r0.N = ne;
                auto hx  = Kokkos::create_mirror_view(p_ext_r0.x);
                auto hy  = Kokkos::create_mirror_view(p_ext_r0.y);
                auto hz  = Kokkos::create_mirror_view(p_ext_r0.z);
                auto hvx = Kokkos::create_mirror_view(p_ext_r0.vx);
                auto hvy = Kokkos::create_mirror_view(p_ext_r0.vy);
                auto hvz = Kokkos::create_mirror_view(p_ext_r0.vz);
                auto hm  = Kokkos::create_mirror_view(p_ext_r0.mass);
                for (int i = 0; i < ne; i++) {
                    hx(i) = r0_ext_pods[(size_t)i].x; hy(i) = r0_ext_pods[(size_t)i].y; hz(i) = r0_ext_pods[(size_t)i].z;
                    hvx(i) = r0_ext_pods[(size_t)i].vx; hvy(i) = r0_ext_pods[(size_t)i].vy; hvz(i) = r0_ext_pods[(size_t)i].vz;
                    hm(i) = r0_ext_pods[(size_t)i].m;
                }
                Kokkos::deep_copy(p_ext_r0.x, hx); Kokkos::deep_copy(p_ext_r0.y, hy); Kokkos::deep_copy(p_ext_r0.z, hz);
                Kokkos::deep_copy(p_ext_r0.vx, hvx); Kokkos::deep_copy(p_ext_r0.vy, hvy); Kokkos::deep_copy(p_ext_r0.vz, hvz);
                Kokkos::deep_copy(p_ext_r0.mass, hm);
            }
#endif

            std::unordered_map<int, int> uid_to_owner;
            uid_to_owner.reserve(tot_sub * 2);
            for (const auto& q : all_pod) {
                const int uid = coll ? q.particle_id : q.orig_index;
                uid_to_owner[uid] = q.owner_rank;
            }

#ifdef ENABLE_COLLISIONAL
            std::vector<Subsystem> saved_r0_subs;
            if (coll) {
                saved_r0_subs = g_subsystem_mgr.active;
                StellarPropsCache::get().invalidate();
                g_subsystem_mgr.allocate_ngb_buffers(std::max(1000, tot_sub));
                g_subsystem_mgr.rebuild_pid_to_idx(p_sub);
            }
            SubtreeExternalScope ext_scope_r0(p_ext_r0, 0, 0);
#endif
            // Run exact single-rank HHS recursion on `p_sub` (`dt_valid = false` recomputes fresh subsystems + exact dt on `p_sub`!)
            const int n_rem_sub = hhs_fsi_recursive(p_sub, nullptr, 0, tot_sub, pivot_dt, G, soft2, dt_min, eta, false, false, depth);
            int n_after = tot_sub - n_rem_sub;
#ifdef ENABLE_COLLISIONAL
            if (coll && range_has_ghost(p_sub, 0, n_after)) {
                const int kg = compact_zero_mass_range(p_sub, 0, n_after);
                n_after -= kg;
            }
            if (coll) {
                StellarPropsCache::get().invalidate();
                g_subsystem_mgr.restore_active(saved_r0_subs);
            }
#endif
            // Unpack `p_sub[0..n_after)` back into `ret_by_rank[owner]`
            {
                auto sub = [&](auto v) {
                    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(v, Kokkos::make_pair(0, n_after)));
                };
                auto hx = sub(p_sub.x), hy = sub(p_sub.y), hz = sub(p_sub.z);
                const bool has_ip = p_sub.has_int_pos();
                Kokkos::View<int64_t*, Kokkos::HostSpace> hix, hiy, hiz;
                if (has_ip) { hix = sub(p_sub.ix); hiy = sub(p_sub.iy); hiz = sub(p_sub.iz); }
                auto hvx = sub(p_sub.vx), hvy = sub(p_sub.vy), hvz = sub(p_sub.vz);
                auto hcvx = sub(p_sub.cvx), hcvy = sub(p_sub.cvy), hcvz = sub(p_sub.cvz);
                auto hax = sub(p_sub.ax), hay = sub(p_sub.ay), haz = sub(p_sub.az);
                auto hm = sub(p_sub.mass), hdt = sub(p_sub.dt_adapt);
                auto hlev = sub(p_sub.level), horig = sub(p_sub.orig_index);
#ifdef ENABLE_COLLISIONAL
                Kokkos::View<int*, Kokkos::HostSpace> hpid, hsid, hkw;
                Kokkos::View<double*, Kokkos::HostSpace> hmz, hage, hrad, hlum, hcore, hsm, hdt0, hgm;
                Kokkos::View<double*[3], Kokkos::LayoutRight, Kokkos::HostSpace> hsp;
                if (coll) {
                    hpid = sub(p_sub.particle_id); hsid = sub(p_sub.subsystem_id); hkw = sub(p_sub.stellar_type);
                    hmz = sub(p_sub.m_zams); hage = sub(p_sub.stellar_age); hrad = sub(p_sub.stellar_radius);
                    hlum = sub(p_sub.luminosity); hcore = sub(p_sub.core_mass);
                    hsm = sub(p_sub.spin_mag); hdt0 = sub(p_sub.dt_level0); hgm = sub(p_sub.grad_mag);
                    hsp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(p_sub.spin_vec, Kokkos::make_pair(0, n_after), Kokkos::ALL));
                }
#endif
                for (int i = 0; i < n_after; i++) {
                    DomSubPod q{};
                    q.x = hx(i); q.y = hy(i); q.z = hz(i);
                    if (has_ip) { q.ix = hix(i); q.iy = hiy(i); q.iz = hiz(i); }
                    q.vx = hvx(i); q.vy = hvy(i); q.vz = hvz(i);
                    q.cvx = hcvx(i); q.cvy = hcvy(i); q.cvz = hcvz(i);
                    q.ax = hax(i); q.ay = hay(i); q.az = haz(i);
                    q.mass = hm(i); q.dt_adapt = hdt(i);
                    q.level = hlev(i); q.orig_index = horig(i);
#ifdef ENABLE_COLLISIONAL
                    if (coll) {
                        q.particle_id = hpid(i); q.subsystem_id = hsid(i); q.stellar_type = hkw(i);
                        q.m_zams = hmz(i); q.stellar_age = hage(i); q.stellar_radius = hrad(i);
                        q.luminosity = hlum(i); q.core_mass = hcore(i);
                        q.spin[0] = hsp(i, 0); q.spin[1] = hsp(i, 1); q.spin[2] = hsp(i, 2);
                        q.spin_mag = hsm(i); q.dt_level0 = hdt0(i); q.grad_mag = hgm(i);
                    }
#endif
                    const int uid = coll ? q.particle_id : q.orig_index;
                    auto it = uid_to_owner.find(uid);
                    const int dst_r = (it != uid_to_owner.end()) ? it->second : 0;
                    q.owner_rank = dst_r;
                    ret_by_rank[dst_r].push_back(q);
                }
            }
            p_sub.deallocate();
        }

        std::vector<int> ret_cnts(R, 0);
        if (my_rank == 0) {
            for (int r = 0; r < R; r++) ret_cnts[r] = (int)ret_by_rank[r].size();
        }
        MPI_CHECK(MPI_Bcast(ret_cnts.data(), R, MPI_INT, 0, MPIComm::comm()));
        new_count_loc = ret_cnts[my_rank];

        my_ret.resize(new_count_loc);
        if (my_rank == 0) {
            my_ret = std::move(ret_by_rank[0]);
            std::vector<MPI_Request> s_reqs;
            for (int r = 1; r < R; r++) {
                if (ret_cnts[r] > 0) {
                    MPI_Request sq;
                    MPI_CHECK(MPI_Isend(ret_by_rank[r].data(), ret_cnts[r] * (int)sizeof(DomSubPod), MPI_BYTE, r, 611, MPIComm::comm(), &sq));
                    s_reqs.push_back(sq);
                }
            }
            if (!s_reqs.empty()) MPI_CHECK(MPI_Waitall((int)s_reqs.size(), s_reqs.data(), MPI_STATUSES_IGNORE));
        } else if (new_count_loc > 0) {
            MPI_CHECK(MPI_Recv(my_ret.data(), new_count_loc * (int)sizeof(DomSubPod), MPI_BYTE, 0, 611, MPIComm::comm(), MPI_STATUS_IGNORE));
        }
    }

    // Write returned active subset `[start_loc, start_loc + new_count_loc)` back into `dom.local`!
    // Note: in HHS recursion, `[start_loc, start_loc + count_loc)` is ALWAYS the suffix `[start_loc, dom.N_owned)`!
    const int delta_loc = count_loc - new_count_loc;
    const int need_cap = start_loc + new_count_loc;
    if ((int)p_loc.x.extent(0) < need_cap) {
        // Grow `dom.local` if a cross-rank merger somehow added a remnant here (normally new_count_loc <= count_loc)
        Particles grown;
        grown.allocate(std::max(need_cap, dom.local_capacity * 3 / 2), coll);
        // Copy prefix [0, start_loc)
        if (start_loc > 0) {
            auto cp = [&](auto dst, auto src) {
                Kokkos::deep_copy(Kokkos::subview(dst, Kokkos::make_pair(0, start_loc)),
                                  Kokkos::subview(src, Kokkos::make_pair(0, start_loc)));
            };
            cp(grown.x, p_loc.x); cp(grown.y, p_loc.y); cp(grown.z, p_loc.z);
            if (p_loc.has_int_pos()) { grown.ensure_int_pos(); cp(grown.ix, p_loc.ix); cp(grown.iy, p_loc.iy); cp(grown.iz, p_loc.iz); }
            cp(grown.vx, p_loc.vx); cp(grown.vy, p_loc.vy); cp(grown.vz, p_loc.vz);
            cp(grown.cvx, p_loc.cvx); cp(grown.cvy, p_loc.cvy); cp(grown.cvz, p_loc.cvz);
            cp(grown.ax, p_loc.ax); cp(grown.ay, p_loc.ay); cp(grown.az, p_loc.az);
            cp(grown.mass, p_loc.mass); cp(grown.dt_adapt, p_loc.dt_adapt);
            cp(grown.level, p_loc.level); cp(grown.orig_index, p_loc.orig_index);
#ifdef ENABLE_COLLISIONAL
            if (coll) {
                cp(grown.particle_id, p_loc.particle_id); cp(grown.subsystem_id, p_loc.subsystem_id); cp(grown.stellar_type, p_loc.stellar_type);
                cp(grown.m_zams, p_loc.m_zams); cp(grown.stellar_age, p_loc.stellar_age); cp(grown.stellar_radius, p_loc.stellar_radius);
                cp(grown.luminosity, p_loc.luminosity); cp(grown.core_mass, p_loc.core_mass);
                cp(grown.spin_mag, p_loc.spin_mag); cp(grown.dt_level0, p_loc.dt_level0); cp(grown.grad_mag, p_loc.grad_mag);
                Kokkos::deep_copy(Kokkos::subview(grown.spin_vec, Kokkos::make_pair(0, start_loc), Kokkos::ALL),
                                  Kokkos::subview(p_loc.spin_vec, Kokkos::make_pair(0, start_loc), Kokkos::ALL));
            }
#endif
        }
        p_loc.deallocate();
        p_loc = grown;
        dom.local_capacity = (int)p_loc.x.extent(0);
    }

    if (new_count_loc > 0) {
        auto rng = Kokkos::make_pair(start_loc, start_loc + new_count_loc);
        auto sub = [&](auto v) { return Kokkos::subview(v, rng); };
        auto hx = Kokkos::create_mirror_view(sub(p_loc.x)), hy = Kokkos::create_mirror_view(sub(p_loc.y)), hz = Kokkos::create_mirror_view(sub(p_loc.z));
        const bool has_ip = p_loc.has_int_pos();
        decltype(Kokkos::create_mirror_view(sub(p_loc.ix))) hix, hiy, hiz;
        if (has_ip) { hix = Kokkos::create_mirror_view(sub(p_loc.ix)); hiy = Kokkos::create_mirror_view(sub(p_loc.iy)); hiz = Kokkos::create_mirror_view(sub(p_loc.iz)); }
        auto hvx = Kokkos::create_mirror_view(sub(p_loc.vx)), hvy = Kokkos::create_mirror_view(sub(p_loc.vy)), hvz = Kokkos::create_mirror_view(sub(p_loc.vz));
        auto hcvx = Kokkos::create_mirror_view(sub(p_loc.cvx)), hcvy = Kokkos::create_mirror_view(sub(p_loc.cvy)), hcvz = Kokkos::create_mirror_view(sub(p_loc.cvz));
        auto hax = Kokkos::create_mirror_view(sub(p_loc.ax)), hay = Kokkos::create_mirror_view(sub(p_loc.ay)), haz = Kokkos::create_mirror_view(sub(p_loc.az));
        auto hm = Kokkos::create_mirror_view(sub(p_loc.mass)), hdt = Kokkos::create_mirror_view(sub(p_loc.dt_adapt));
        auto hlev = Kokkos::create_mirror_view(sub(p_loc.level)), horig = Kokkos::create_mirror_view(sub(p_loc.orig_index));
        for (int i = 0; i < new_count_loc; i++) {
            const auto& q = my_ret[i];
            hx(i) = q.x; hy(i) = q.y; hz(i) = q.z;
            if (has_ip) { hix(i) = q.ix; hiy(i) = q.iy; hiz(i) = q.iz; }
            hvx(i) = q.vx; hvy(i) = q.vy; hvz(i) = q.vz;
            hcvx(i) = q.cvx; hcvy(i) = q.cvy; hcvz(i) = q.cvz;
            hax(i) = q.ax; hay(i) = q.ay; haz(i) = q.az;
            hm(i) = q.mass; hdt(i) = q.dt_adapt;
            hlev(i) = q.level; horig(i) = q.orig_index;
        }
        Kokkos::deep_copy(sub(p_loc.x), hx); Kokkos::deep_copy(sub(p_loc.y), hy); Kokkos::deep_copy(sub(p_loc.z), hz);
        if (has_ip) { Kokkos::deep_copy(sub(p_loc.ix), hix); Kokkos::deep_copy(sub(p_loc.iy), hiy); Kokkos::deep_copy(sub(p_loc.iz), hiz); }
        Kokkos::deep_copy(sub(p_loc.vx), hvx); Kokkos::deep_copy(sub(p_loc.vy), hvy); Kokkos::deep_copy(sub(p_loc.vz), hvz);
        Kokkos::deep_copy(sub(p_loc.cvx), hcvx); Kokkos::deep_copy(sub(p_loc.cvy), hcvy); Kokkos::deep_copy(sub(p_loc.cvz), hcvz);
        Kokkos::deep_copy(sub(p_loc.ax), hax); Kokkos::deep_copy(sub(p_loc.ay), hay); Kokkos::deep_copy(sub(p_loc.az), haz);
        Kokkos::deep_copy(sub(p_loc.mass), hm); Kokkos::deep_copy(sub(p_loc.dt_adapt), hdt);
        Kokkos::deep_copy(sub(p_loc.level), hlev); Kokkos::deep_copy(sub(p_loc.orig_index), horig);
#ifdef ENABLE_COLLISIONAL
        if (coll) {
            auto hpid = Kokkos::create_mirror_view(sub(p_loc.particle_id)), hsid = Kokkos::create_mirror_view(sub(p_loc.subsystem_id)), hkw = Kokkos::create_mirror_view(sub(p_loc.stellar_type));
            auto hmz = Kokkos::create_mirror_view(sub(p_loc.m_zams)), hage = Kokkos::create_mirror_view(sub(p_loc.stellar_age)), hrad = Kokkos::create_mirror_view(sub(p_loc.stellar_radius));
            auto hlum = Kokkos::create_mirror_view(sub(p_loc.luminosity)), hcore = Kokkos::create_mirror_view(sub(p_loc.core_mass));
            auto hsm = Kokkos::create_mirror_view(sub(p_loc.spin_mag)), hdt0 = Kokkos::create_mirror_view(sub(p_loc.dt_level0)), hgm = Kokkos::create_mirror_view(sub(p_loc.grad_mag));
            auto sp_sub = Kokkos::subview(p_loc.spin_vec, rng, Kokkos::ALL);
            auto hsp = Kokkos::create_mirror_view(sp_sub);
            for (int i = 0; i < new_count_loc; i++) {
                const auto& q = my_ret[i];
                hpid(i) = q.particle_id; hsid(i) = q.subsystem_id; hkw(i) = q.stellar_type;
                hmz(i) = q.m_zams; hage(i) = q.stellar_age; hrad(i) = q.stellar_radius;
                hlum(i) = q.luminosity; hcore(i) = q.core_mass;
                hsp(i, 0) = q.spin[0]; hsp(i, 1) = q.spin[1]; hsp(i, 2) = q.spin[2];
                hsm(i) = q.spin_mag; hdt0(i) = q.dt_level0; hgm(i) = q.grad_mag;
            }
            Kokkos::deep_copy(sub(p_loc.particle_id), hpid); Kokkos::deep_copy(sub(p_loc.subsystem_id), hsid); Kokkos::deep_copy(sub(p_loc.stellar_type), hkw);
            Kokkos::deep_copy(sub(p_loc.m_zams), hmz); Kokkos::deep_copy(sub(p_loc.stellar_age), hage); Kokkos::deep_copy(sub(p_loc.stellar_radius), hrad);
            Kokkos::deep_copy(sub(p_loc.luminosity), hlum); Kokkos::deep_copy(sub(p_loc.core_mass), hcore);
            Kokkos::deep_copy(sp_sub, hsp); Kokkos::deep_copy(sub(p_loc.spin_mag), hsm);
            Kokkos::deep_copy(sub(p_loc.dt_level0), hdt0); Kokkos::deep_copy(sub(p_loc.grad_mag), hgm);
        }
#endif
        p_loc.pack_pos_range(start_loc, new_count_loc);
        p_loc.pack_vel_range(start_loc, new_count_loc);
    }
    p_loc.layout_dirty_lo = 0;
    p_loc.layout_dirty_hi = INT_MAX;
    p_loc.layout_version++;

    count_loc = new_count_loc;
    dom.N_owned = start_loc + new_count_loc;
    p_loc.N = dom.N_owned;
#ifdef ENABLE_COLLISIONAL
    if (coll) g_subsystem_mgr.rebuild_pid_to_idx(p_loc);
#endif
    int64_t nloc64 = dom.N_owned;
    MPI_CHECK(MPI_Allreduce(&nloc64, &dom.N_total, 1, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
    dom.update_rank_boxes();
    return delta_loc;
#else
    return 0;
#endif
}

int hhs_fsi_domain_let_recursive(DomainParticles& dom, int start_loc, int& count_loc,
                                 double pivot_dt, double G, double soft2, double dt_min, double eta,
                                 bool dt_valid, int depth) {
    Particles& p = dom.local;
    int64_t loc_cnt64 = count_loc, glob_cnt = count_loc;
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        MPI_CHECK(MPI_Allreduce(&loc_cnt64, &glob_cnt, 1, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
    }
#endif
    if (glob_cnt <= 0) return 0;

    // Respect `FMM_HHS_MODE` (`depth0_slow` = 2 uses FMM strictly at `depth == 0` and exact N^2 at `depth >= 1`,
    // whereas `all_depths` = 3 allows LET-FMM at `depth >= 1` while `glob_cnt >= exact_gather_max`).
    // Inside `run_small_active_subset_exact`, subsets with `glob_cnt > serial_n2_gpu` run across ALL R ranks/GPUs
    // in parallel via `DistributedParticles`, while tiny subsets (`<= serial_n2_gpu`) run on Rank 0 + HostSubtree.
    const bool fmm_depth_ok = use_fmm && (fmm_hhs_mode >= 1 || depth == 0) && (depth == 0 || fmm_hhs_mode >= 3);
    const int64_t exact_gather_max = std::min<int64_t>(std::max<int64_t>(1, fmm_threshold), 4096);
    if (!fmm_depth_ok || glob_cnt < exact_gather_max) {
        return run_small_active_subset_exact(dom, start_loc, count_loc, pivot_dt, G, soft2, dt_min, eta, dt_valid, depth);
    }

    int n_removed_loc = 0;
#ifdef ENABLE_COLLISIONAL
    if (p.collisional && count_loc > 0 && range_has_ghost(p, start_loc, count_loc)) {
        const int k = compact_zero_mass_range(p, start_loc, count_loc);
        if (k > 0) {
            g_subsystem_mgr.rebuild_pid_to_idx(p);
            g_subsystem_mgr.update_particle_flags(p);
            n_removed_loc += k;
            count_loc -= k;
            dom.N_owned -= k;
            p.N = dom.N_owned;
        }
    }
    if (MPIComm::is_distributed()) {
#ifdef USE_MPI
        int64_t nl64 = dom.N_owned;
        MPI_CHECK(MPI_Allreduce(&nl64, &dom.N_total, 1, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
        loc_cnt64 = count_loc;
        MPI_CHECK(MPI_Allreduce(&loc_cnt64, &glob_cnt, 1, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
#endif
        if (glob_cnt <= 0) return n_removed_loc;
    }
#endif

    g_profiler.record_set(depth, (int)std::min<int64_t>(glob_cnt, INT_MAX));
    g_hhs_counters.distributed++;
    if (depth > g_hhs_counters.max_depth) g_hhs_counters.max_depth = depth;
    if (depth < HHSCounters::MAX_DEPTH) {
        g_hhs_counters.dist_depth_calls[depth]++;
        g_hhs_counters.dist_depth_count[depth] += glob_cnt;
    }

    // Base case 1: minimum timestep floor
    if (pivot_dt * 0.5 < dt_min) {
        fsi_step_domain_let_subset(dom, start_loc, count_loc, G, soft2, pivot_dt, false);
        return n_removed_loc;
    }

    if (depth == 0) g_dt_root = pivot_dt;
    bool forces_valid = false;

    // Compute adaptive timesteps + subsystem detection on `[start_loc, start_loc + count_loc)`
    if (!dt_valid) {
#ifdef ENABLE_COLLISIONAL
        if (p.collisional && count_loc > 0) {
            g_profiler.start();
            g_subsystem_mgr.allocate_ngb_buffers(std::max(1000, count_loc / 4 + 256));
            g_subsystem_mgr.reset_ngb_count();
            if (count_loc > 1) {
                neighbor_search_subset(p, start_loc, count_loc, G,
                                       g_collisional.r_ngb, g_collisional.r_ngb_max, pivot_dt);
            }
            g_subsystem_mgr.det_start = start_loc;
            g_subsystem_mgr.det_count = count_loc;
            g_subsystem_mgr.detect_from_pairs(p, G, pivot_dt,
                                              g_collisional.r_ngb, g_collisional.r_ngb_max,
                                              g_collisional.n_orb_secular);
            g_subsystem_mgr.det_count = -1;
            g_subsystem_mgr.update_particle_flags(p);
            g_subsystem_mgr.accumulate_diagnostics();
            g_profiler.stop(StepProfiler::SUBSYSTEM_DETECT);
        }
#endif
        g_profiler.start();
        double let_eta_j = 0.0;
#ifdef ENABLE_COLLISIONAL
        if (p.collisional) let_eta_j = g_collisional.eta_jerk;
#endif
        bool let_used_min_only = false;
        // Import spatial boundary halo when computing depth-0 pair dt so boundary close encounters across ranks are exact!
        if (depth == 0 && start_loc == 0 && MPIComm::is_distributed()) {
            double r_halo = 0.05 * dom.domain_span;
#ifdef ENABLE_COLLISIONAL
            if (p.collisional) r_halo = std::max(r_halo, 2.5 * g_collisional.r_ngb_max);
#endif
            const int n_halo = dom.exchange_halo(r_halo);
            const int src_tot = count_loc + n_halo;
            // Note: leave `p.N == dom.N_owned`! Owned subsystems are 100% co-located on `[0, dom.N_owned)`, and
            // setting `p.N = src_tot` would let `rebuild_pid_to_idx` map halo ghosts onto `pid_to_idx_`!
            if (count_loc > 0) {
                let_used_min_only = compute_timestep_min_only(p, 0, src_tot, G, soft2, eta, 0, count_loc, let_eta_j > 0.0);
                if (!let_used_min_only) {
                    timestep_range(p, 0, count_loc, 0, src_tot, G, soft2, eta);
                }
            }
            dom.clear_halo();
        } else if (count_loc > 1) {
            let_used_min_only = compute_timestep_min_only(p, start_loc, count_loc, G, soft2, eta, -1, -1, let_eta_j > 0.0);
            if (!let_used_min_only) {
                compute_timestep_subset(p, start_loc, count_loc, G, soft2, eta);
            }
        } else if (count_loc == 1) {
            init_timesteps_max(p, start_loc, 1);
        }

        // Collective LET-FMM Pass-1 acceleration (+ Pass-2 `GRAD_FRESH` at depth == 0 + exact FMM-jerk when enabled!)
        const FmmParams prm_dt = make_let_hhs_fmm_params(p, G, soft2);
        bool want_fresh = false;
#ifdef ENABLE_COLLISIONAL
        want_fresh = (depth == 0 && p.collisional && g_collisional.grad_fresh && g_collisional.eta_grad > 0.0);
#endif
        int any_need_let_jerk = (let_used_min_only && let_eta_j > 0.0) ? 1 : 0;
#ifdef USE_MPI
        if (MPIComm::is_distributed()) {
            int g_need = 0;
            MPI_CHECK(MPI_Allreduce(&any_need_let_jerk, &g_need, 1, MPI_INT, MPI_MAX, MPIComm::comm()));
            any_need_let_jerk = g_need;
        }
#endif
        if (any_need_let_jerk) {
            Kokkos::View<double*> empty_v;
            fmm_let_subset_accelerations_grad_and_jerk(dom, start_loc, count_loc, prm_dt, GRAD_COEFF,
                                                       want_fresh ? p.scratch1 : empty_v,
                                                       want_fresh ? p.scratch2 : empty_v,
                                                       want_fresh ? p.scratch3 : empty_v,
                                                       p.scratch4, p.scratch5, p.scratch6);
#ifdef ENABLE_COLLISIONAL
            if (p.collisional && count_loc > 0) {
                RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()};
                RawView jx{p.scratch4.data()}, jy{p.scratch5.data()}, jz{p.scratch6.data()};
                RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
                RawView gm{p.grad_mag.data()}, pdt{p.dt_adapt.data()};
                const double ej = let_eta_j;
                small_for("let_grad_jerk_clamp", count_loc, KOKKOS_LAMBDA(int ii) {
                    const int i = start_loc + ii;
                    if (want_fresh) {
                        const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
                        gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz);
                    }
                    if (ej > 0.0) {
                        const double a_mag = Kokkos::sqrt(ax(i) * ax(i) + ay(i) * ay(i) + az(i) * az(i));
                        const double j_mag = Kokkos::sqrt(jx(i) * jx(i) + jy(i) * jy(i) + jz(i) * jz(i));
                        if (j_mag > EPS && a_mag > EPS) pdt(i) = Kokkos::fmin(pdt(i), ej * a_mag / j_mag);
                    }
                });
            }
#endif
        } else if (want_fresh) {
            fmm_let_subset_accelerations_and_gradient(dom, start_loc, count_loc, prm_dt, GRAD_COEFF,
                                                      p.scratch1, p.scratch2, p.scratch3);
#ifdef ENABLE_COLLISIONAL
            if (p.collisional && count_loc > 0) {
                RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
                RawView gm{p.grad_mag.data()};
                small_for("let_grad_mag_fresh", count_loc, KOKKOS_LAMBDA(int ii) {
                    const int i = start_loc + ii;
                    const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
                    gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz);
                });
            }
#endif
        } else {
            fmm_let_subset_accelerations(dom, start_loc, count_loc, prm_dt);
        }
        forces_valid = can_reuse_slow_forces(p);

#ifdef ENABLE_COLLISIONAL
        if (p.collisional && count_loc > 0 && (g_collisional.eta_grad > 0.0 || g_collisional.eta_va > 0.0)) {
            const bool fresh = g_collisional.grad_fresh && g_collisional.eta_grad > 0.0;
            auto dt_f = raw(p.dt_adapt);
            auto gm = raw(p.grad_mag);
            RawView agx{p.ax.data()}, agy{p.ay.data()}, agz{p.az.data()};
            RawView vvx{p.vx.data()}, vvy{p.vy.data()}, vvz{p.vz.data()};
            const double eta_g = (fresh && depth > 0) ? 0.0 : g_collisional.eta_grad;
            const double eta_va = g_collisional.eta_va;
            small_for("let_dt_grad", count_loc, KOKKOS_LAMBDA(int ii) {
                const int i = start_loc + ii;
                const double a_mag = Kokkos::sqrt(agx(i)*agx(i) + agy(i)*agy(i) + agz(i)*agz(i));
                const double v_mag = Kokkos::sqrt(vvx(i)*vvx(i) + vvy(i)*vvy(i) + vvz(i)*vvz(i));
                const double g = gm(i);
                if (eta_g > 0.0 && g > EPS) {
                    if (a_mag > EPS) {
                        const double dt_g2 = eta_g * Kokkos::sqrt(a_mag / g);
                        if (dt_g2 < dt_f(i)) dt_f(i) = dt_g2;
                    }
                    if (v_mag > EPS) {
                        const double dt_g1 = eta_g * Kokkos::cbrt(v_mag / g);
                        if (dt_g1 < dt_f(i)) dt_f(i) = dt_g1;
                    }
                }
                if (eta_va > 0.0 && a_mag > EPS && v_mag > EPS) {
                    const double dt_va = eta_va * v_mag / a_mag;
                    if (dt_va < dt_f(i)) dt_f(i) = dt_va;
                }
            });
        }
        if (p.collisional && depth > 0 && count_loc > 0) {
            auto dt_f = raw(p.dt_adapt);
            auto dt_l0 = raw(p.dt_level0);
            small_for("let_clamp_l0", count_loc, KOKKOS_LAMBDA(int ii) {
                const int i = start_loc + ii;
                if (dt_f(i) > dt_l0(i)) dt_f(i) = dt_l0(i);
            });
        }
#endif
        g_profiler.stop(StepProfiler::ADAPTIVE_DT);

#ifdef ENABLE_COLLISIONAL
        if (p.collisional && count_loc > 0) {
            g_profiler.start();
            g_subsystem_mgr.subsystem_timesteps(p, G, g_collisional.eta_pert, depth == 0);
            if (depth == 0) {
                auto dt_f = raw(p.dt_adapt);
                auto dt_l0 = raw(p.dt_level0);
                small_for("let_copy_dt_l0", count_loc, KOKKOS_LAMBDA(int ii) {
                    const int i = start_loc + ii;
                    dt_l0(i) = dt_f(i);
                });
            }
            if (g_collisional.c_code > 0.0) {
                auto mergers = detect_mergers(g_subsystem_mgr, p, G, g_collisional.c_code, pivot_dt);
                for (const auto& ev : mergers) {
                    execute_merger(ev, p, g_subsystem_mgr, g_energy_books, G, g_collisional.c_code);
                }
                g_subsystem_mgr.step_mergers += (int)mergers.size();
                if (!mergers.empty()) {
                    const int k = compact_zero_mass_range(p, start_loc, count_loc);
                    n_removed_loc += k;
                    count_loc -= k;
                    dom.N_owned -= k;
                    p.N = dom.N_owned;
                    g_subsystem_mgr.rebuild_pid_to_idx(p);
                    g_subsystem_mgr.update_particle_flags(p);
                    forces_valid = false;
                }
            }
            g_profiler.stop(StepProfiler::SUBSYSTEM_DT);
        }
#endif
    }

    // Partition rank-local active slice `[start_loc, start_loc + count_loc)` into `slow` (`dt >= pivot_dt`) and `fast` (`dt < pivot_dt`)
    g_profiler.start();
    const int slow_loc = (count_loc > 0) ? partition_by_pivot(p, start_loc, count_loc, pivot_dt) : 0;
    g_profiler.stop(StepProfiler::PARTITION);
    const int slow_start_loc = start_loc;
    const int fast_start_loc = start_loc + slow_loc;
    int fast_loc = count_loc - slow_loc;

    int64_t sf_loc[2] = {slow_loc, fast_loc}, sf_glob[2] = {slow_loc, fast_loc};
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        MPI_CHECK(MPI_Allreduce(sf_loc, sf_glob, 2, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
    }
#endif
    const int64_t N_slow_glob = sf_glob[0];
    int64_t N_fast_glob = sf_glob[1];

    // Base case 2: globally empty fast set -> two half-steps of FSI on S (FSAL-chained)
    if (N_fast_glob == 0) {
        const double h = pivot_dt * 0.5;
        const bool chain_k1 = can_reuse_slow_forces(p);
        fsi_step_domain_let_subset(dom, start_loc, count_loc, G, soft2, h, forces_valid);
        fsi_step_domain_let_subset(dom, start_loc, count_loc, G, soft2, h, chain_k1);
        return n_removed_loc;
    }

    // Base case 3: globally empty slow set -> two recursive half-steps on F (`dt_valid = true` on first half)
    if (N_slow_glob == 0) {
        const double sub_pivot = pivot_dt * 0.5;
        n_removed_loc += hhs_fsi_domain_let_recursive(dom, start_loc, count_loc, sub_pivot, G, soft2, dt_min, eta, true, depth + 1);
        n_removed_loc += hhs_fsi_domain_let_recursive(dom, start_loc, count_loc, sub_pivot, G, soft2, dt_min, eta, false, depth + 1);
        return n_removed_loc;
    }

    // =========================================================================
    // FROST Algorithm 3/4: Split Slow (S) & Fast (F) over Collective LET-FMM
    // =========================================================================
#ifdef ENABLE_COLLISIONAL
    auto saved_active = g_subsystem_mgr.active;
#endif

    // Step 1: Cross-force S <-> F then kick (dt / 6)
    const FmmParams prm1 = make_let_hhs_fmm_params(p, G, soft2);
    g_profiler.start();
    fmm_let_cross_accelerations(dom, slow_start_loc, slow_loc, fast_loc, prm1);
    g_profiler.stop(StepProfiler::CROSS_FORCE);
    if (count_loc > 0) {
        g_profiler.start();
        if (slow_loc > 0) kick_velocities(p, slow_start_loc, slow_loc, pivot_dt * FSI_KICK);
        if (fast_loc > 0) kick_velocities(p, fast_start_loc, fast_loc, pivot_dt * FSI_KICK);
        g_profiler.stop(StepProfiler::DRIFT_KICK);
    }

    // Step 2: FSI half-step on slow S (`pivot_dt / 2`)
    const bool cache_slow = can_reuse_slow_forces(p);
    fsi_step_domain_let_subset(dom, slow_start_loc, slow_loc, G, soft2, pivot_dt * 0.5, false);
    if (cache_slow && slow_loc > 0) save_slow_acc(depth, p, slow_start_loc, slow_loc);

    // Step 3: Recurse on fast F (first half)
    const int k1_loc = hhs_fsi_domain_let_recursive(dom, fast_start_loc, fast_loc, pivot_dt * 0.5, G, soft2, dt_min, eta, false, depth + 1);
    n_removed_loc += k1_loc;
    count_loc = slow_loc + fast_loc;

#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        g_profiler.start();
        g_subsystem_mgr.restore_active(saved_active);
        if (!g_subsystem_mgr.active.empty()) g_subsystem_mgr.rebuild_pid_to_idx(p);
        g_subsystem_mgr.update_particle_flags(p);
        g_profiler.stop(StepProfiler::SUBSYSTEM_BOOKKEEP);
    }
#endif

    // Check global fast count after Step 3 (in case mergers removed fast bodies)
    N_fast_glob = fast_loc;
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        int64_t fl64 = fast_loc;
        MPI_CHECK(MPI_Allreduce(&fl64, &N_fast_glob, 1, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
    }
#endif

    // Step 4: Midpoint modified cross-kick S <-> F with Pass-2 analytical Rantala gradient (2 dt / 3)
    if (N_fast_glob > 0) {
        const FmmParams prm4 = make_let_hhs_fmm_params(p, G, soft2);
        g_profiler.start();
        fmm_let_cross_accelerations_and_gradient(dom, slow_start_loc, slow_loc, fast_loc, prm4,
                                                 pivot_dt * pivot_dt * GRAD_COEFF,
                                                 p.scratch1, p.scratch2, p.scratch3);
        if (count_loc > 0) {
            RawView pax{p.ax.data()}, pay{p.ay.data()}, paz{p.az.data()};
            RawView gx{p.scratch1.data()}, gy{p.scratch2.data()}, gz{p.scratch3.data()};
#ifdef ENABLE_COLLISIONAL
            RawView gm{p.collisional ? p.grad_mag.data() : nullptr};
            const double inv_dt2 = 1.0 / (pivot_dt * pivot_dt);
            small_for("let_cross_grad_apply", count_loc, KOKKOS_LAMBDA(int ii) {
                const int i = slow_start_loc + ii;
                const double dgx = gx(i), dgy = gy(i), dgz = gz(i);
                pax(i) += dgx; pay(i) += dgy; paz(i) += dgz;
                if (gm.ptr) gm(i) = Kokkos::sqrt(dgx * dgx + dgy * dgy + dgz * dgz) * inv_dt2;
            });
#else
            small_for("let_cross_grad_apply", count_loc, KOKKOS_LAMBDA(int ii) {
                const int i = slow_start_loc + ii;
                pax(i) += gx(i); pay(i) += gy(i); paz(i) += gz(i);
            });
#endif
        }
        g_profiler.stop(StepProfiler::CROSS_GRAD);
        if (count_loc > 0) {
            g_profiler.start();
            if (slow_loc > 0) kick_velocities(p, slow_start_loc, slow_loc, pivot_dt * FSI_MOD_KICK);
            if (fast_loc > 0) kick_velocities(p, fast_start_loc, fast_loc, pivot_dt * FSI_MOD_KICK);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        }
    }

    // Step 5: Recurse on fast F (second half)
    const int k2_loc = hhs_fsi_domain_let_recursive(dom, fast_start_loc, fast_loc, pivot_dt * 0.5, G, soft2, dt_min, eta, false, depth + 1);
    n_removed_loc += k2_loc;
    count_loc = slow_loc + fast_loc;

#ifdef ENABLE_COLLISIONAL
    if (p.collisional) {
        g_profiler.start();
        g_subsystem_mgr.restore_active(saved_active);
        if (!g_subsystem_mgr.active.empty()) g_subsystem_mgr.rebuild_pid_to_idx(p);
        g_subsystem_mgr.update_particle_flags(p);
        g_profiler.stop(StepProfiler::SUBSYSTEM_BOOKKEEP);
    }
#endif

    int64_t rem_fast_glob = k1_loc + k2_loc;
    N_fast_glob = fast_loc;
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        int64_t rf_in[2] = {rem_fast_glob, fast_loc}, rf_out[2] = {0, 0};
        MPI_CHECK(MPI_Allreduce(rf_in, rf_out, 2, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
        rem_fast_glob = rf_out[0];
        N_fast_glob = rf_out[1];
    }
#endif

    // Step 6: Second FSI half-step on slow S (reusing cached closing self-accelerations from Step 2 when no fast mergers occurred!)
    const bool reuse_slow = cache_slow && (rem_fast_glob == 0);
    if (reuse_slow && slow_loc > 0) restore_slow_acc(depth, p, slow_start_loc, slow_loc);
    fsi_step_domain_let_subset(dom, slow_start_loc, slow_loc, G, soft2, pivot_dt * 0.5, reuse_slow);

    // Step 7: Closing cross-force S <-> F then kick (dt / 6)
    if (N_fast_glob > 0) {
        const FmmParams prm7 = make_let_hhs_fmm_params(p, G, soft2);
        g_profiler.start();
        fmm_let_cross_accelerations(dom, slow_start_loc, slow_loc, fast_loc, prm7);
        g_profiler.stop(StepProfiler::CROSS_FORCE);
        if (count_loc > 0) {
            g_profiler.start();
            if (slow_loc > 0) kick_velocities(p, slow_start_loc, slow_loc, pivot_dt * FSI_KICK);
            if (fast_loc > 0) kick_velocities(p, fast_start_loc, fast_loc, pivot_dt * FSI_KICK);
            g_profiler.stop(StepProfiler::DRIFT_KICK);
        }
    }

    return n_removed_loc;
}

}  // namespace

void hhs_fsi_step_domain_let(DomainParticles& dom, double pivot_dt,
                             double G, double soft2, double dt_min, double eta) {
    if (dom.N_total <= 0) return;
    struct ScopedDomLocal {
        bool prev;
        ScopedDomLocal() : prev(MPIComm::domain_local_mode()) { MPIComm::set_domain_local_mode(true); }
        ~ScopedDomLocal() { MPIComm::set_domain_local_mode(prev); }
    } dom_local_guard_;
    g_hhs_counters.reset();
#ifdef ENABLE_COLLISIONAL
    if (dom.local.collisional) g_subsystem_mgr.reset_step_diagnostics();
#endif

    int count_loc = dom.N_owned;
    hhs_fsi_domain_let_recursive(dom, 0, count_loc, pivot_dt, G, soft2, dt_min, eta, false, 0);

#ifdef ENABLE_COLLISIONAL
    if (dom.local.collisional && dom.N_owned > 0 && range_has_ghost(dom.local, 0, dom.N_owned)) {
        const int k = compact_zero_mass_range(dom.local, 0, dom.N_owned);
        if (k > 0) {
            dom.N_owned -= k;
            dom.local.N = dom.N_owned;
            g_subsystem_mgr.rebuild_pid_to_idx(dom.local);
            g_subsystem_mgr.update_particle_flags(dom.local);
        }
    }
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        int64_t nl64 = dom.N_owned;
        MPI_CHECK(MPI_Allreduce(&nl64, &dom.N_total, 1, MPI_INT64_T, MPI_SUM, MPIComm::comm()));
    } else
#endif
    {
        dom.N_total = dom.N_owned;
    }
    dom.update_rank_boxes();
    if (dom.local.collisional) profile_subsystem_counters();
#endif
}

