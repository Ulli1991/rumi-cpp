#include "n2_sinkset.h"
#include "small_for.h"
#include "lean_sync.h"
#include "integrator_internal.h"
#include "forces.h"
#include "constants.h"
#include "mpi_comm.h"
#include "tree.h"
#include <Kokkos_Core.hpp>

// =============================================================================
// Distributed force computation: scatter-compute-gather with tiled GPU kernels
// Each rank computes forces for particles in its slice FROM ALL particles
// in the working set [start, start+count). Then allgather accelerations.
// Uses shared memory tiling per FROST paper.
// =============================================================================
void self_acceleration_distributed(DistributedParticles& dp, int start, int count,
                                          double G, double soft2) {
    if (count <= 0) return;


    int slice_start, slice_count;
    dp.get_force_slice(start, count, slice_start, slice_count);
    n2_detail::SinkSetScope n2_set_1(count);   // chunking of the whole set (rank-count independent)
    if (slice_count == 0) {
        dp.allgather_accelerations_subset(start, count);
        return;
    }

    acceleration_range(dp.local, slice_start, slice_count, start, count, G, soft2);
    Kokkos::fence("integrator.cpp:1678");

    if (use_nonblocking_mpi) {
        dp.iallgather_accelerations_subset(start, count, 0);
        dp.wait_and_unpack_accelerations(start, count, 0);
    } else {
        dp.allgather_accelerations_subset(start, count);
    }
}

// =============================================================================
// Distributed gradient correction: computes gradient correction for my slice,
// applies it to accelerations, then allgather corrected accelerations.
// =============================================================================
void self_gradient_correction_distributed(DistributedParticles& dp, int start, int count,
                                                  double G, double soft2, double grad_dt) {
    if (count <= 0) return;

    // Snapshot pre-correction accelerations for the full range.
    // The gradient kernel reads j-particle accelerations while writing corrected
    // i-particle accelerations to the same array — without a snapshot, j-particles
    // in the local MPI slice can read partially-corrected values (data race),
    // breaking the antisymmetry corr_ij = -corr_ji and violating momentum conservation.
    static Kokkos::View<double*> ax_save("ax_save_grad", 0);
    static Kokkos::View<double*> ay_save("ay_save_grad", 0);
    static Kokkos::View<double*> az_save("az_save_grad", 0);
    static bool released_at_finalize = (Kokkos::push_finalize_hook([] {
        ax_save = {}; ay_save = {}; az_save = {};
    }), true);
    (void)released_at_finalize;
    if ((int)ax_save.extent(0) < count) {
        Kokkos::realloc(ax_save, count);
        Kokkos::realloc(ay_save, count);
        Kokkos::realloc(az_save, count);
    }
    dcopy(Kokkos::subview(ax_save, Kokkos::make_pair(0, count)),
                      Kokkos::subview(dp.local.ax, Kokkos::make_pair(start, start + count)));
    dcopy(Kokkos::subview(ay_save, Kokkos::make_pair(0, count)),
                      Kokkos::subview(dp.local.ay, Kokkos::make_pair(start, start + count)));
    dcopy(Kokkos::subview(az_save, Kokkos::make_pair(0, count)),
                      Kokkos::subview(dp.local.az, Kokkos::make_pair(start, start + count)));

    int slice_start, slice_count;
    dp.get_force_slice(start, count, slice_start, slice_count);
    n2_detail::SinkSetScope n2_set_2(count);   // chunking of the whole set (rank-count independent)

    if (slice_count > 0) {
        GradSnapshot snap{ax_save.data(), ay_save.data(), az_save.data(), start};
        // grad_mag in the kernel for the slice, as on one rank (it was |a_after - a_before| / dt^2 from the gathered
        // accelerations: other rounding, so the gradient time step depended on the rank count)
        gradient_correction_range(dp.local, slice_start, slice_count, start, count, snap, snap, G, soft2, grad_dt,
                                  dp.local.collisional);
        Kokkos::fence();
    }

    // Allgather corrected accelerations
    if (use_nonblocking_mpi) {
        dp.iallgather_accelerations_subset(start, count, 0);
        dp.wait_and_unpack_accelerations(start, count, 0);
    } else {
        dp.allgather_accelerations_subset(start, count);
    }

#ifdef ENABLE_COLLISIONAL
    // grad_mag of the other ranks' slices
    if (dp.local.collisional) {
        const int f[1] = {4};
        dp.allgather_fields(&start, &count, 1, f, 1);
    }
#endif
}


// =============================================================================
// Tree MPI distribution helpers: divide tree groups across MPI ranks
// Each rank computes forces for its subset of groups, then allreduce(SUM)
// =============================================================================
void get_tree_group_range(const Octree& tree, int& g_offset, int& g_count) {
    int rank = MPIComm::rank();
    int size = MPIComm::size();
    int total_groups = tree.n_groups;
    g_offset = rank * total_groups / size;
    int g_end = (rank + 1) * total_groups / size;
    g_count = g_end - g_offset;
}

void zero_accelerations(Particles& p, int start, int count) {
    auto ax = raw(p.ax); auto ay = raw(p.ay); auto az = raw(p.az);
    small_for("zero_acc", count, KOKKOS_LAMBDA(int ii) {
        int i = start + ii;
        ax(i) = 0.0; ay(i) = 0.0; az(i) = 0.0;
    });
}

void init_timesteps_max(Particles& p, int start, int count) {
    auto dt_f = raw(p.dt_adapt);
    small_for("init_dt_max", count, KOKKOS_LAMBDA(int ii) {
        dt_f(start + ii) = 1e30;
    });
}

// =============================================================================
// Distributed cross-acceleration between slow and fast particles
// Tiled GPU kernel per FROST paper
// =============================================================================
void cross_acceleration_distributed(DistributedParticles& dp,
                                           int slow_start, int slow_count,
                                           int fast_start, int fast_count,
                                           double G, double soft2) {
    if (slow_count <= 0 || fast_count <= 0) return;


    // Slow particles from fast, fast from slow: each rank its slice of the sinks
    int slice_start, slice_count;
    dp.get_force_slice(slow_start, slow_count, slice_start, slice_count);
    n2_detail::SinkSetScope n2_set_3(slow_count);   // chunking of the whole set (rank-count independent)
    acceleration_range(dp.local, slice_start, slice_count, fast_start, fast_count, G, soft2);
    int slice_start_f, slice_count_f;
    dp.get_force_slice(fast_start, fast_count, slice_start_f, slice_count_f);
    n2_detail::SinkSetScope n2_set_4(fast_count);   // chunking of the whole set (rank-count independent)
    acceleration_range(dp.local, slice_start_f, slice_count_f, slow_start, slow_count, G, soft2);
    Kokkos::fence("integrator.cpp:2061");

    // Each rank computed its slice of slow and its slice of fast: one gather of both slices (AUDIT G row 5)
    if (use_nonblocking_mpi) {
        dp.iallgather_accelerations_subset(slow_start, slow_count, 0);
        dp.iallgather_accelerations_subset(fast_start, fast_count, 1);
        dp.wait_and_unpack_accelerations(slow_start, slow_count, 0);
        dp.wait_and_unpack_accelerations(fast_start, fast_count, 1);
    } else {
        dp.allgather_accelerations_two(slow_start, slow_count, fast_start, fast_count);   // one collective
    }
}

// Cross-acceleration with gradient correction - tiled GPU kernel
void cross_acceleration_and_gradient_distributed(DistributedParticles& dp,
                                                        int slow_start, int slow_count,
                                                        int fast_start, int fast_count,
                                                        double G, double soft2, double dt) {
    // First compute cross-accelerations (already tiled)
    cross_acceleration_distributed(dp, slow_start, slow_count,
                                   fast_start, fast_count, G, soft2);


    RawView pax{dp.local.ax.data()}, pay{dp.local.ay.data()}, paz{dp.local.az.data()};

    // Snapshot accelerations for both slow and fast ranges BEFORE gradient kernels.
    // The slow-from-fast kernel modifies slow accelerations; without a snapshot the
    // fast-from-slow kernel would read corrected (not original) slow values, breaking
    // the antisymmetry corr_ij = -corr_ji and violating momentum conservation.
    static Kokkos::View<double*> ax_snap_s("ax_snap_cross_s", 0);
    static Kokkos::View<double*> ay_snap_s("ay_snap_cross_s", 0);
    static Kokkos::View<double*> az_snap_s("az_snap_cross_s", 0);
    static Kokkos::View<double*> ax_snap_f("ax_snap_cross_f", 0);
    static Kokkos::View<double*> ay_snap_f("ay_snap_cross_f", 0);
    static Kokkos::View<double*> az_snap_f("az_snap_cross_f", 0);
    static bool released_at_finalize = (Kokkos::push_finalize_hook([] {
        ax_snap_s = {}; ay_snap_s = {}; az_snap_s = {}; ax_snap_f = {}; ay_snap_f = {}; az_snap_f = {};
    }), true);
    (void)released_at_finalize;
    if ((int)ax_snap_s.extent(0) < slow_count) {
        Kokkos::realloc(ax_snap_s, slow_count);
        Kokkos::realloc(ay_snap_s, slow_count);
        Kokkos::realloc(az_snap_s, slow_count);
    }
    if ((int)ax_snap_f.extent(0) < fast_count) {
        Kokkos::realloc(ax_snap_f, fast_count);
        Kokkos::realloc(ay_snap_f, fast_count);
        Kokkos::realloc(az_snap_f, fast_count);
    }
    RawView sax_s{ax_snap_s.data()}, say_s{ay_snap_s.data()}, saz_s{az_snap_s.data()};
    RawView sax_f{ax_snap_f.data()}, say_f{ay_snap_f.data()}, saz_f{az_snap_f.data()};
    small_for("snap_cross_slow", slow_count, KOKKOS_LAMBDA(int ii) {
        sax_s(ii) = pax(slow_start + ii);
        say_s(ii) = pay(slow_start + ii);
        saz_s(ii) = paz(slow_start + ii);
    });
    small_for("snap_cross_fast", fast_count, KOKKOS_LAMBDA(int ii) {
        sax_f(ii) = pax(fast_start + ii);
        say_f(ii) = pay(fast_start + ii);
        saz_f(ii) = paz(fast_start + ii);
    });

    GradSnapshot snap_s{ax_snap_s.data(), ay_snap_s.data(), az_snap_s.data(), slow_start};
    GradSnapshot snap_f{ax_snap_f.data(), ay_snap_f.data(), az_snap_f.data(), fast_start};
    int slice_start, slice_count;
    dp.get_force_slice(slow_start, slow_count, slice_start, slice_count);
    n2_detail::SinkSetScope n2_set_5(slow_count);   // chunking of the whole set (rank-count independent)
    // grad_mag written as by cross_gradient_correction on one rank (rank-count independence), gathered below
    const bool gm_on = dp.local.collisional;
    gradient_correction_range(dp.local, slice_start, slice_count, fast_start, fast_count, snap_s, snap_f,
                              G, soft2, dt, gm_on);
    int slice_start_f, slice_count_f;
    dp.get_force_slice(fast_start, fast_count, slice_start_f, slice_count_f);
    n2_detail::SinkSetScope n2_set_6(fast_count);   // chunking of the whole set (rank-count independent)
    gradient_correction_range(dp.local, slice_start_f, slice_count_f, slow_start, slow_count, snap_f, snap_s,
                              G, soft2, dt, gm_on);
    Kokkos::fence();

    // Slices of slow and fast computed independently: one gather of both (AUDIT G row 5)
    if (use_nonblocking_mpi) {
        dp.iallgather_accelerations_subset(slow_start, slow_count, 0);
        dp.iallgather_accelerations_subset(fast_start, fast_count, 1);
        dp.wait_and_unpack_accelerations(slow_start, slow_count, 0);
        dp.wait_and_unpack_accelerations(fast_start, fast_count, 1);
    } else {
        dp.allgather_accelerations_two(slow_start, slow_count, fast_start, fast_count);   // one collective
    }
    if (gm_on) {
        const int st[2] = {slow_start, fast_start}, ct[2] = {slow_count, fast_count}, f[1] = {4};
        dp.allgather_fields(st, ct, 2, f, 1);
    }
}

// Distributed adaptive timestep computation - tiled GPU kernel
void compute_timestep_distributed(DistributedParticles& dp, int start, int count,
                                      double G, double soft2, double eta) {
    (void)eta;
    if (count <= 1) return;


    int slice_start, slice_count;
    dp.get_force_slice(start, count, slice_start, slice_count);
    n2_detail::SinkSetScope n2_set_7(count);   // chunking of the whole set (rank-count independent)

    if (slice_count > 0) {
        timestep_range(dp.local, slice_start, slice_count, start, count, G, soft2, eta);
        Kokkos::fence();
    }

    // dt_adapt, and in collisional mode the partner-free accelerations, in one collective (AUDIT G row 5)
#ifdef ENABLE_COLLISIONAL
    if (dp.local.collisional) {
        dp.allgather_dt_acc_subset(start, count);
        return;
    }
#endif
    dp.allgather_timestep_subset(start, count);
}

bool compute_timestep_min_only_distributed(DistributedParticles& dp, int start, int count,
                                           double G, double soft2, double eta, bool allow_jerk) {
    if (count <= 1) return true;
    int slice_start, slice_count;
    dp.get_force_slice(start, count, slice_start, slice_count);
    if (!compute_timestep_min_only(dp.local, start, count, G, soft2, eta, slice_start, slice_count, allow_jerk))
        return false;
    Kokkos::fence();
    dp.allgather_timestep_subset(start, count);
    return true;
}

// hhs_fsi_recursive_local removed — merged into hhs_fsi_recursive

// =============================================================================
// Tree-based cross-force using global tree with dual monopoles
// One global tree (g_octree) built at top of step; dual monopoles recomputed
// at each HHS level after partition. No separate tree builds needed.
// =============================================================================

// Cross-force via global tree: both directions (slow←fast, fast←slow)
void cross_acceleration_global_tree(Particles& p,
                                            int slow_start, int slow_count,
                                            int fast_start, int fast_count,
                                            double G, double soft2) {
    (void)fast_start;
    if (slow_count <= 0 || fast_count <= 0) return;

    // slow ← fast (source_flag=1 means fast sources, target=slow)
    tree_global_cross_acceleration(p, g_octree, 1, G, soft2);
    // fast ← slow (source_flag=0 means slow sources, target=fast)
    tree_global_cross_acceleration(p, g_octree, 0, G, soft2);

    // Momentum correction on combined range
    tree_momentum_correction(p, slow_start, slow_count + fast_count);
}

// Cross-force + gradient via global tree
void cross_acceleration_and_gradient_global_tree(Particles& p,
                                                         int slow_start, int slow_count,
                                                         int fast_start, int fast_count,
                                                         double G, double soft2, double dt) {
    (void)fast_start;
    if (slow_count <= 0 || fast_count <= 0) return;

    // Cross-forces (overwrites ax/ay/az for both subsets)
    tree_global_cross_acceleration(p, g_octree, 1, G, soft2);
    tree_global_cross_acceleration(p, g_octree, 0, G, soft2);
    tree_momentum_correction(p, slow_start, slow_count + fast_count);

    // Compute dual cell accelerations for gradient correction
    g_octree.compute_dual_cell_accelerations(p);

    // Gradient correction: slow from fast, fast from slow
    tree_global_cross_gradient_correction(p, g_octree, 1, G, soft2, dt);
    tree_global_cross_gradient_correction(p, g_octree, 0, G, soft2, dt);
    tree_momentum_correction(p, slow_start, slow_count + fast_count);
}
