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
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "subsystem.h"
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
    auto fast_count = [&]() { int n = 0; for (int c : comps) n += c; return n; };
    auto set_cid = [&]() {   // component index per particle of F (nested levels reuse the array)
        if ((int)cid.extent(0) < p.N) Kokkos::realloc(cid, p.N);
        std::vector<int> h;
        for (size_t c = 0; c < comps.size(); c++) h.insert(h.end(), comps[c], (int)c);
        if (h.empty()) return;
        Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hv(h.data(), h.size());
        dcopy(Kokkos::subview(cid, Kokkos::make_pair(fast_start, fast_start + (int)h.size())), hv);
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
        set_cid();
        if (do_fmm_cc) {
            if (use_mpi_cc) fmm_cc_inter_acceleration_distributed(*dp, fast_start, nf, cid.data(), G, soft2);
            else fmm_cc_inter_acceleration(p, fast_start, nf, cid.data(), G, soft2);
        } else if (use_mpi_cc && nf > 0) {
            int sf0 = fast_start, sfc = nf;
            dp->get_force_slice(fast_start, nf, sf0, sfc);
            n2_detail::SinkSetScope sc_cc(nf);
            cc_inter_acceleration_range(p, sf0, sfc, fast_start, nf, cid.data(), G, soft2);
            Kokkos::fence();
            dp->allgather_accelerations_subset(fast_start, nf);
        } else {
            cc_inter_acceleration(p, fast_start, nf, cid.data(), G, soft2);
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
                if ((int)snx.extent(0) < nf) { Kokkos::realloc(snx, nf); Kokkos::realloc(sny, nf); Kokkos::realloc(snz, nf); }
                RawView ax{p.ax.data()}, ay{p.ay.data()}, az{p.az.data()}, ox{snx.data()}, oy{sny.data()}, oz{snz.data()};
                const int f0 = fast_start;
                small_for("cc_snap", nf, KOKKOS_LAMBDA(int ii) {
                    ox(ii) = ax(f0 + ii); oy(ii) = ay(f0 + ii); oz(ii) = az(f0 + ii);
                });
                if (slow_count > 0)
                    cross_gradient_correction(p, slow_start, slow_count, fast_start, nf, G, soft2, pivot_dt);
                cc_inter_gradient(p, fast_start, nf, cid.data(), GradSnapshot{snx.data(), sny.data(), snz.data(), fast_start},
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

    // HHS_CC splits fast sets into connected components (both single-rank and MPI-distributed); when hhs_cc_max < 0
    // (default), any fast set up to max(serial_n2_gpu, 65536) is eligible even at depth 0 when count = N > 65536.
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
#ifdef ENABLE_COLLISIONAL
            want_fmm_fresh = (depth == 0 && p.collisional && g_collisional.grad_fresh && g_collisional.eta_grad > 0.0);
#endif
            if (use_mpi) {
                if (compute_timestep_min_only_distributed(*dp, start, count, G, soft2, eta)) {
                    if (want_fmm_fresh) {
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
            } else if (compute_timestep_min_only(p, start, count, G, soft2, eta)) {
                if (want_fmm_fresh) {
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
                    static const bool merge_check = std::getenv("NBODY_MERGE_CHECK") != nullptr;   // debug
                    double e_chk0 = 0.0;
                    if (merge_check)
                        e_chk0 = compute_diagnostics(p, G, soft2).E_total + g_energy_books.total_sink();
                    execute_merger(ev, p, g_subsystem_mgr, g_energy_books,
                                   G, g_collisional.c_code);
                    if (merge_check && MPIComm::rank() == 0) {
                        const double e_chk1 = compute_diagnostics(p, G, soft2).E_total + g_energy_books.total_sink();
                        std::printf("MERGE_CHECK depth %d pids %d %d dE(total+books) %.6e E_merge %.9e E_pn %.9e\n",
                                    depth, ev.pid1, ev.pid2, e_chk1 - e_chk0, g_energy_books.E_merge,
                                    g_energy_books.E_pn);
                    } else if (merge_check) {
                        compute_diagnostics(p, G, soft2);   // collective under MPI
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
        if (depth < HHSCounters::MAX_DEPTH) {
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

