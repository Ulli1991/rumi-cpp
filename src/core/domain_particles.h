#pragma once

#include "particles.h"
#include "mpi_comm.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

// =============================================================================
// Phase 2 Spatial Domain Decomposition & Striped Parallel HDF5 I/O
// (docs/VIPER_1E8_ARCHITECTURE.md, Phase 2)
//
// Memory footprint per MPI rank: O(N_total / R + N_halo) — never allocates O(N_total).
// Key invariants:
//   1. 63-bit 3D Morton (Z-order) space-filling curve with work-weighted quantile splitters.
//   2. 100% subsystem C.O.M. co-location: every member of subsystem_id >= 0 receives the
//      exact 128-bit composite key (morton(x_com), sid), even if initially split across
//      ranks during striped file reading, so subsystems are NEVER split across MPI ranks.
//   3. Symmetric AABB-pruned non-blocking halo exchange (exchange_halo) imports remote
//      particles within distance <= r_cut of this rank's tight bounding box into slots
//      [N_owned, N_owned + N_halo) of `local`.
//   4. Striped HDF5 hyperslab I/O (load_hdf5_striped / write_hdf5_striped) reads and writes
//      [my_file_off, my_file_off + my_file_cnt) in O(N_total / R) peak host RAM on both
//      parallel MPIO HDF5 (H5_HAVE_PARALLEL) and serial HDF5 builds.
// =============================================================================

struct MortonKey128 {
    uint64_t hi = 0;   // 63-bit 3D Morton code
    uint64_t lo = 0;   // sid (for subsystem_id >= 0) or ((1ULL << 62) | unique_tiebreak) for field stars

    constexpr bool operator<(const MortonKey128& o) const noexcept {
        return (hi < o.hi) || (hi == o.hi && lo < o.lo);
    }
    constexpr bool operator<=(const MortonKey128& o) const noexcept { return !(o < *this); }
    constexpr bool operator==(const MortonKey128& o) const noexcept { return hi == o.hi && lo == o.lo; }
};

struct RankAABB {
    double lo[3] = {0.0, 0.0, 0.0};
    double hi[3] = {0.0, 0.0, 0.0};
    int count = 0;
};

// Encode normalized coordinates in [lo, lo + span] into a 63-bit 3D Morton code (21 bits/axis)
uint64_t morton_encode_3d(double x, double y, double z, const double lo[3], double inv_span) noexcept;

// Squared Euclidean distance from point (x, y, z) to axis-aligned box b (0 if inside)
double point_aabb_dist2(double x, double y, double z, const RankAABB& b) noexcept;

// Squared Euclidean distance between two axis-aligned boxes a and b (0 if overlapping)
double aabb_aabb_dist2(const RankAABB& a, const RankAABB& b) noexcept;

struct DomainParticles {
    Particles local;                         // Owned [0, N_owned) + halo ghosts [N_owned, N_owned + N_halo)
    int N_owned = 0;                         // Particles owned by this MPI rank (local.N == N_owned)
    int N_halo = 0;                          // Imported ghost particles in [N_owned, N_owned + N_halo)
    int local_capacity = 0;                  // Allocated slot count in `local` (>= N_owned + N_halo)
    int64_t N_total = 0;                     // Global sum of N_owned across all MPI ranks

    double domain_lo[3] = {0.0, 0.0, 0.0};   // Global domain lower corner from last rebalance()
    double domain_span = 1.0;                // Global cube edge length from last rebalance()

    std::vector<MortonKey128> splitters;     // Size R + 1: rank r owns [splitters[r], splitters[r + 1])
    std::vector<RankAABB> rank_boxes;        // Size R: tight AABB of owned particles on each rank
    std::vector<int> halo_source_rank;       // Size N_halo: owning MPI rank of ghost slot N_owned + k

    // Initialize directly from rank-local Particles `src` (consumes/copies `src` as this rank's initial owned slice)
    void assign_local(const Particles& src);

    // Recompute global Morton curve, co-locate subsystems at their C.O.M., migrate owned particles across MPI ranks,
    // sort local owned particles in Morton order, and update `rank_boxes`. Optional `weights` has length `N_owned`.
    void rebalance(const double* weights = nullptr);

    // Import remote owned particles within Euclidean distance <= r_cut of this rank's tight AABB into
    // `local` slots [N_owned, N_owned + N_halo). Leaves `local.N == N_owned` and returns `N_halo`.
    int exchange_halo(double r_cut);

    // Clear imported halo slots (sets N_halo = 0, keeps capacity)
    void clear_halo() noexcept {
        N_halo = 0;
        halo_source_rank.clear();
        local.N = N_owned;
    }

    // Recompute tight per-rank AABBs without migrating particles (e.g. after a local drift)
    void update_rank_boxes();

    // Owner rank lookup for an arbitrary 128-bit Morton key using `splitters`
    int owner_rank(const MortonKey128& key) const noexcept;

#ifdef USE_HDF5
    // Read GADGET-4 / GIZMO / RUMI++ HDF5 snapshot or IC file in rank-striped hyperslabs (O(N_total / R) RAM),
    // optionally rebalancing immediately onto the 3D Morton domain decomposition. Returns 0 on success.
    int load_hdf5_striped(const std::string& path, bool collisional_mode = false, bool auto_rebalance = true);

    // Write owned particles [0, N_owned) across all MPI ranks to a GADGET-4/RUMI++ HDF5 file using striped
    // hyperslabs (collective MPIO when H5_HAVE_PARALLEL is available, or rank-0 streaming hyperslabs with
    // O(N_total / R) peak host RAM on serial HDF5).
    void write_hdf5_striped(const std::string& path, double time_code = 0.0) const;
#endif

    void deallocate();
};
