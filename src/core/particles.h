#pragma once

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <climits>
#include <vector>

extern bool g_particles_int_pos;

struct Particles {
    int N = 0;
    bool collisional = false;  // whether collisional fields are allocated

    // SoA using Kokkos Views (default memory space)
    Kokkos::View<double*> x, y, z;
    Kokkos::View<int64_t*> ix, iy, iz;   // Integer positions (lazily allocated only when INTEGER_POSITIONS=true)
    Kokkos::View<double*> vx, vy, vz;
    Kokkos::View<double*> cvx, cvy, cvz;  // Kahan compensation of the kicks (0 is always valid)
    Kokkos::View<double*> ax, ay, az;
    Kokkos::View<double*> mass;
    Kokkos::View<double*> dt_adapt;
    Kokkos::View<int*> level;
    Kokkos::View<int*> orig_index;

    // Level partitioning (host-side)
    std::vector<int> level_start;
    std::vector<int> level_count;
    int n_levels = 0;

    // Cached device View for level timesteps (avoids reallocation every step)
    Kokkos::View<double*> d_level_dts;

    // Scratch buffers (6 doubles + 3 ints; scratch1..6 also serve as FMM/GradK acceleration snapshots)
    Kokkos::View<double*> scratch1, scratch2, scratch3;
    Kokkos::View<double*> scratch4, scratch5, scratch6;
    Kokkos::View<int*> scratch_i;   // used for permutation
    Kokkos::View<int*> scratch_i2, scratch_i3;

    // =========================================================================
    // Collisional fields (allocated only when collisional=true)
    // =========================================================================

    // Permanent unique ID (survives mergers, removals — distinct from orig_index)
    Kokkos::View<int*> particle_id;

    // Subsystem membership (-1 = field particle, >= 0 = subsystem index)
    Kokkos::View<int*> subsystem_id;

    // Stellar properties (for runtime SSE)
    Kokkos::View<int*>    stellar_type;    // kw: 0-15 (Hurley classification)
    Kokkos::View<double*> m_zams;          // ZAMS mass (M_sun)
    Kokkos::View<double*> stellar_age;     // age (Myr)
    Kokkos::View<double*> stellar_radius;  // radius (R_sun)
    Kokkos::View<double*> luminosity;      // L_sun
    Kokkos::View<double*> core_mass;       // core mass (M_sun)

    // Post-Newtonian spin (for BHs)
    Kokkos::View<double*[3], Kokkos::LayoutRight> spin_vec;
    Kokkos::View<double*> spin_mag;        // |chi| dimensionless parameter

    // Level-0 clamping
    Kokkos::View<double*> dt_level0;       // timestep from top level, never increases

    // Gradient timestep criterion
    Kokkos::View<double*> grad_mag;        // |gradient correction| from previous step (stale)

    // Slots whose particle may have changed since the pid -> index map was last built (permutations,
    // compactions, restores); lets SubsystemManager::rebuild_pid_to_idx update only that range
    mutable int layout_dirty_lo = 0, layout_dirty_hi = INT_MAX;
    mutable std::vector<int> removed_pid_log;   // ids removed since the last map build
    // Counts the reorderings (every one marks its slots dirty); unchanged: every particle is in the same slot
    mutable unsigned long long layout_version = 0;
    void mark_layout_dirty(int lo, int hi) const {
        layout_version++;
        layout_dirty_lo = std::min(layout_dirty_lo, lo);
        layout_dirty_hi = std::max(layout_dirty_hi, hi);
    }

    bool has_int_pos() const { return ix.extent(0) > 0; }
    void ensure_int_pos();

    void allocate(int n, bool collisional_mode = false);
    void deallocate();
    void partition_by_level();
    void pack_pos_range(int, int) {}
    void pack_vel_range(int, int) {}

    // Reorder [start, start+count): slot start+ii receives the particle at global index scratch_i(ii).
    // Every per-particle field moves, so identities and stellar properties stay with their particle.
    void apply_permutation(int start, int count);

    // Remove particles with mass==0 at index >= from, compact remaining, update N. Slots below `from` keep
    // their place (inside the HHS recursion they belong to the callers' ranges).
    // Returns number of particles removed
    // Remove massless particles from [from, to) (to < 0: N), shifting the tail down; returns how many
    int compact_remove_zero_mass(int from = 0, int to = -1);
    void zero_kick_compensation(int start = 0, int count = -1);  // after velocities are overwritten
};
