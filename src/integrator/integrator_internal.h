#pragma once

// Internal declarations shared exclusively across translation units in src/integrator/.
// Do NOT include this header outside src/integrator/.

#include "integrator.h"
#include "profiling.h"
#include "tree.h"
#ifdef ENABLE_COLLISIONAL
#include "logh_batch.h"
#include "subsystem.h"
#endif
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

// Global octree instance (rebuilt at top-level step; cleared in release_integrator_globals)
extern Octree g_octree;

struct PhaseClock {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double lap() {
        auto t1 = std::chrono::steady_clock::now();
        double d = std::chrono::duration<double>(t1 - t0).count();
        t0 = t1;
        return d;
    }
};

// =============================================================================
// Synthetic force-error injection (src/integrator/force_err_inject.cpp)
// =============================================================================
bool force_err_enabled();
void force_err_inject(Particles& p, int start, int count, int set_count);

// =============================================================================
// Distributed FSI step (src/integrator/fsi_step.cpp)
// =============================================================================
void fsi_step_distributed(DistributedParticles& dp, int start, int count,
                          double G, double soft2, double dt,
                          bool forces_valid = false,
                          bool tree_prebuilt = false,
                          int global_tree_subset = -1,
                          bool force_direct_n2 = false);

// =============================================================================
// Distributed and global-tree force / gradient / timestep wrappers
// (src/integrator/distributed_forces.cpp)
// =============================================================================
void self_acceleration_distributed(DistributedParticles& dp, int start, int count,
                                   double G, double soft2);
void self_gradient_correction_distributed(DistributedParticles& dp, int start, int count,
                                          double G, double soft2, double grad_dt);
void get_tree_group_range(const Octree& tree, int& g_offset, int& g_count);
void zero_accelerations(Particles& p, int start, int count);
void init_timesteps_max(Particles& p, int start, int count);
void cross_acceleration_distributed(DistributedParticles& dp,
                                    int slow_start, int slow_count,
                                    int fast_start, int fast_count,
                                    double G, double soft2);
void cross_acceleration_and_gradient_distributed(DistributedParticles& dp,
                                                 int slow_start, int slow_count,
                                                 int fast_start, int fast_count,
                                                 double G, double soft2, double dt);
void compute_timestep_distributed(DistributedParticles& dp, int start, int count,
                                  double G, double soft2, double eta);
bool compute_timestep_min_only_distributed(DistributedParticles& dp, int start, int count,
                                           double G, double soft2, double eta, bool allow_jerk = false);
void cross_acceleration_global_tree(Particles& p,
                                    int slow_start, int slow_count,
                                    int fast_start, int fast_count,
                                    double G, double soft2);
void cross_acceleration_and_gradient_global_tree(Particles& p,
                                                 int slow_start, int slow_count,
                                                 int fast_start, int fast_count,
                                                 double G, double soft2, double dt);

// FMM self & bipartite cross wrappers (src/integrator/fsi_step.cpp)
void fmm_self_acceleration_range(Particles& p, int start, int count, double G, double soft2);
void fmm_self_acceleration_distributed(DistributedParticles& dp, int start, int count, double G, double soft2);
void fmm_self_acceleration_and_grad_mag(Particles& p, int start, int count, double G, double soft2);
void fmm_self_acceleration_and_grad_mag_distributed(DistributedParticles& dp, int start, int count,
                                                    double G, double soft2);
void fmm_self_acceleration_and_jerk(Particles& p, int start, int count, double G, double soft2,
                                    bool want_grad_mag, double eta_jerk);
void fmm_self_acceleration_and_jerk_distributed(DistributedParticles& dp, int start, int count, double G, double soft2,
                                                bool want_grad_mag, double eta_jerk);
void fmm_self_acceleration_and_gradient_distributed(DistributedParticles& dp, int start, int count,
                                                    double G, double soft2, double dt);
void fmm_cross_acceleration(Particles& p, int slow_start, int slow_count, int fast_count, double G, double soft2);
void fmm_cross_acceleration_distributed(DistributedParticles& dp, int slow_start, int slow_count, int fast_count,
                                        double G, double soft2);
void fmm_cross_acceleration_and_gradient(Particles& p, int slow_start, int slow_count, int fast_count,
                                         double G, double soft2, double dt);
void fmm_cross_acceleration_and_gradient_distributed(DistributedParticles& dp, int slow_start, int slow_count,
                                                     int fast_count, double G, double soft2, double dt);
void fmm_cross_gradient_from_snapshot(Particles& p, int slow_start, int slow_count, int fast_count,
                                      const Kokkos::View<double*>& snap_ax, const Kokkos::View<double*>& snap_ay,
                                      const Kokkos::View<double*>& snap_az, double G, double soft2, double dt);
void fmm_cross_gradient_from_snapshot_distributed(DistributedParticles& dp, int slow_start, int slow_count,
                                                  int fast_count, const Kokkos::View<double*>& snap_ax,
                                                  const Kokkos::View<double*>& snap_ay,
                                                  const Kokkos::View<double*>& snap_az,
                                                  double G, double soft2, double dt);
void fmm_cc_inter_acceleration(Particles& p, int fast_start, int fast_count, const int* cid, double G, double soft2);
void fmm_cc_inter_acceleration_distributed(DistributedParticles& dp, int fast_start, int fast_count, const int* cid,
                                           double G, double soft2);
void fmm_cc_inter_gradient_from_snapshot(Particles& p, int fast_start, int fast_count, const int* cid,
                                         const Kokkos::View<double*>& snap_ax, const Kokkos::View<double*>& snap_ay,
                                         const Kokkos::View<double*>& snap_az, double G, double soft2, double dt);
void fmm_cc_inter_gradient_from_snapshot_distributed(DistributedParticles& dp, int fast_start, int fast_count,
                                                     const int* cid, const Kokkos::View<double*>& snap_ax,
                                                     const Kokkos::View<double*>& snap_ay,
                                                     const Kokkos::View<double*>& snap_az,
                                                     double G, double soft2, double dt);

// =============================================================================
// Host-resident subtrees (src/integrator/host_subtree.cpp)
// =============================================================================
bool host_subtree_eligible(const Particles& p, int count, bool use_mpi, bool tree_eligible, int depth = -1);
int hhs_fsi_host_subtree(Particles& p, DistributedParticles* dp, int start, int count, double pivot_dt,
                         double G, double soft2, double dt_min, double eta, bool dt_valid, int depth);

// =============================================================================
// Core HHS recursion internal entry points (src/integrator/integrator.cpp)
// =============================================================================
void sync_after_removal(Particles& p, DistributedParticles* dp);
int hhs_fsi_recursive(Particles& p, DistributedParticles* dp,
                      int start, int count, double pivot_dt,
                      double G, double soft2, double dt_min, double eta,
                      bool dt_valid, bool global_tree_available = false, int depth = 0);
int hhs_fsi_recursive_impl(Particles& p, DistributedParticles* dp,
                           int start, int count, double pivot_dt,
                           double G, double soft2, double dt_min, double eta,
                           bool dt_valid, bool global_tree_available, int depth);

// =============================================================================
// Collisional subsystem advance & phase timing (src/integrator/subsystem_advance.cpp)
// =============================================================================
#ifdef ENABLE_COLLISIONAL
struct SubsystemPhaseTimes {
    enum { MIRROR, MAP, SECULAR, SEC_TRIPLE, LOGH_PREP, LOGH_PACK, LOGH_RUN, LOGH_UNPACK, LOGH_RETRY,
           PACK_XFER, RUN_XFER, INTEG, CRIT, WORK, UNPACK_XFER,
           DET_NGB, DET_PAIRS, DET_FLAGS, DT_WAIT, DT_SUBSYS, DT_MERGE, N };
    enum { C_CALLS, C_WORK, C_ELIG, C_SEC, C_LOGH, NC };
    static constexpr int MAXD = 40;
    double t[N] = {};
    double td[MAXD][N] = {};   // the same per HHS depth
    long long calls[MAXD] = {};
    long long cnt[MAXD][NC] = {};
    static int depth() { return std::min(g_profiler.cur_depth, MAXD - 1); }
    void add(int phase, double dt) {
        t[phase] += dt;
        td[depth()][phase] += dt;
        // the wall-time phases (not the batch split *_xfer, integ, crit, work) are buckets of the step profiler
        static constexpr int bucket[N] = {
            StepProfiler::SUBSYS_MIRROR, StepProfiler::SUBSYS_MAP, StepProfiler::SUBSYS_SECULAR,
            StepProfiler::SUBSYS_SEC_TRIPLE, StepProfiler::SUBSYS_LOGH_PREP, StepProfiler::SUBSYS_LOGH_PACK,
            StepProfiler::SUBSYS_LOGH, StepProfiler::SUBSYS_LOGH_UNPACK, StepProfiler::SUBSYS_LOGH_POST,
            -1, -1, -1, -1, -1, -1,
            StepProfiler::DET_NGB, StepProfiler::DET_PAIRS, StepProfiler::DET_FLAGS,
            StepProfiler::DT_WAIT, StepProfiler::DT_SUBSYS, StepProfiler::DT_MERGE};
        if (bucket[phase] >= 0) g_profiler.add_child_time((StepProfiler::Timer)bucket[phase], dt);
    }
    void count(int c, long long n) { cnt[depth()][c] += n; }
    void take_batch_prof() {   // the batch calls' split since the last take
        add(PACK_XFER, g_logh_prof.pack_xfer); add(RUN_XFER, g_logh_prof.run_xfer);
        add(INTEG, g_logh_prof.integ); add(CRIT, g_logh_prof.crit); add(WORK, g_logh_prof.work);
        add(UNPACK_XFER, g_logh_prof.unpack_xfer);
        g_logh_prof = LoghBatchProf();
    }
    bool any() const { for (double v : t) if (v > 0.0) return true; return false; }
    void report_and_reset();
};

extern SubsystemPhaseTimes g_subsys_phase;
extern double g_led_sec2, g_led_sec2_pn, g_led_sec3;
extern int g_led_n_sec2, g_led_n_sec3;

void advance_subsystems_in_range_impl(Particles& p, int start, int count, double G, double dt);

struct SubsysAdvanceCheck {
    bool on = false;
    double dt = 0.0;
    std::vector<int> owned;           // indices into g_subsystem_mgr.active this call must advance
    std::vector<int> n_adv;           // per active index: number of advances
    std::vector<double> t_adv;        // per active index: time advanced
    std::vector<const char*> path;    // per active index: last path that advanced it

    static bool enabled();
    void begin(int n_active, double dt_);
    void own(int s) { if (on) owned.push_back(s); }
    void advanced(int s, double t, const char* via) {
        if (!on) return;
        n_adv[s]++;
        t_adv[s] += t;
        path[s] = via;
    }
    void set_time(int s, double t) { if (on) t_adv[s] = t; }   // LogH retry replaces the first attempt
    void verify(int start, int count) const;
};
#endif

// =============================================================================
// Energy ledger, timestep scaling/attribution & debug diagnostics
// (src/integrator/integrator_diagnostics.cpp)
// =============================================================================
extern double g_dt_root;
extern Kokkos::View<double*> g_dta_kern, g_dta_pre;

void ledger_type(int t);
bool ledger_has_active_frame();
int hhs_fsi_recursive_ledger(Particles& p, DistributedParticles* dp,
                             int start, int count, double pivot_dt,
                             double G, double soft2, double dt_min, double eta,
                             bool dt_valid, bool global_tree_available, int depth);
double set_energy(const Particles& p, int s, int n, double G);
void dt_scale_apply(Particles& p, int start, int count);
void dt_attr_snap(Particles& p, int start, int count, Kokkos::View<double*>& dst);
void dt_attr_report(Particles& p, int start, int count, double G, double soft2);

#ifdef ENABLE_COLLISIONAL
void ledger_advance_subsystems_in_range(Particles& p, int start, int count, double G, double dt);
void slow0_record_pre(const Particles& p, int start, int count);
void slow0_record_set(const Particles& p, int start, int count, double pivot, double G);
void hhs_debug_dt_logs(const Particles& p, int start, int count, int depth, double pivot_dt, double G);
#endif
