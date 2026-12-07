#pragma once

#include "particles.h"
#include <vector>
#include <string>

// Serial N² GPU threshold: below this particle count, skip MPI distribution
// and compute full N² forces locally on each rank (no tree, no MPI)
extern int serial_n2_gpu;              // 0 = disabled (always distributed)

// Serial N² CPU threshold: below this particle count, use CPU serial loops
// for full N² instead of GPU kernels (eliminates kernel launch overhead)
extern int host_subtree_max;           // HOST_SUBTREE_MAX: sets up to this size run their sub-recursion on the host (0: off)

extern bool use_integer_positions;      // INTEGER_POSITIONS config toggle
extern double int_pos_scale;            // physical_pos = int_pos * scale
extern double int_pos_inv_scale;        // 1.0 / scale (for drift)

extern bool use_nonblocking_mpi;        // MPI_NON_BLOCKING config toggle

// symmetric_timesteps removed — always enabled (hardcoded true)

// Barnes-Hut tree configuration
extern bool use_tree;                   // USE_TREE config toggle
extern bool hhs_cc;                     // HHS_CC: fast sets split into connected components (Janes et al. 2014)
extern int hhs_cc_min;                  // HHS_CC_MIN: components smaller than this recurse together as one group (0: off)
extern int hhs_cc_max;                  // HHS_CC_MAX: largest set split (-1: fast_count <= max(SERIAL_N2_GPU, 65536))
extern int tree_threshold;              // Particle count above which tree is used (default: 10000)
extern double tree_theta;               // Opening angle (default: 0.5)
extern bool tree_grad_dipole;            // FSI gradient: cell acceleration dipole on accepted cells
extern int tree_n_leaf;                 // Max particles per leaf (default: 32)
extern int tree_n_group;                // Particles per traversal group (default: 64)

// Fast Multipole Method configuration (collisionless FSI + optional depth-0 hybrid HHS-FSI)
extern bool use_fmm;                    // USE_FMM config toggle
extern int fmm_threshold;               // Particle count above which FMM is used
extern int fmm_order;                   // Solid-harmonic expansion order p (1..20)
extern int fmm_grad_order;              // FMM_GRAD_ORDER: Pass-2 dipole gradient order (-1: full FMM_ORDER; 1..FMM_ORDER: mixed order)
extern double fmm_theta;                // Opening angle
extern int fmm_n_leaf;                  // Max particles per leaf
extern int fmm_grid_rotations;          // FMM_GRID_ROTATIONS: randomized domain rotations/shifts per evaluation (0: off)
extern int fmm_hhs_mode;                // FMM_HHS_MODE: 0 = off, 1 = depth0_slow, 2 = depth0_all, 3 = all_depths
extern double fmm_min_far_sep;          // FMM_MIN_FAR_SEP_PC in code units (>= 0)
extern int fmm_potential_mode;          // FMM_POTENTIAL: 0 = off, 1 = auto (N >= 100000), 2 = on (N >= FMM_THRESHOLD)

// True when O(N) conservative FMM potential is active for a set of size n
bool use_fmm_potential_for(int n);

// Evaluate gravitational potential phi(i) via conservative solid-harmonic FMM for i in [sink_i0, sink_i0 + sink_n)
// (defaults to full [start, start + count) when sink_i0 < 0). Includes all j != i (intra-subsystem pairs in exact P2P).
void fmm_potential_range(const Particles& p, int start, int count, double G, double soft2,
                         Kokkos::View<double*> phi, int sink_i0 = -1, int sink_n = -1);

// Unsoftened gravitational potential phi(i) = -G sum_{j != i} mbar(j) / r_ij via conservative solid-harmonic FMM
void fmm_potential_mbar_range(const Particles& p, const Kokkos::View<double*>& mbar, int start, int count, double G,
                              Kokkos::View<double*> phi, int sink_i0 = -1, int sink_n = -1);
// Forward declaration for distributed & domain-decomposed particles
struct DistributedParticles;
struct DomainParticles;

// Single-level FSI step on [start, start+count)
// forces_valid: if true, skip first force computation (accelerations already in ax/ay/az)
void fsi_step(Particles& p, int start, int count,
              double G, double soft2, double dt, bool forces_valid = false,
              bool force_direct_n2 = false);

// HHS-FSI recursive step with dynamic pivot-based partitioning (FROST Algorithm 3)
// Partitions particles [start, start+count) into slow (dt >= pivot) and fast (dt < pivot)
// Recomputes adaptive timesteps for the current subset at each level
void hhs_fsi_step_dynamic(Particles& p, int start, int count, double pivot_dt,
                          double G, double soft2, double dt_min,
                          double eta);

// =============================================================================
// Distributed (Multi-GPU) HHS Integration
// =============================================================================
// NEW DESIGN: Scatter-compute-gather paradigm
//
// All ranks maintain replicated particle data in dp.local. The HHS recursion
// runs IDENTICALLY on all ranks. Only force computation is distributed
// (each rank computes for its slice, then Allgather accelerations).
//
// This achieves O(N) communication per step regardless of HHS depth.
// =============================================================================

// Distributed HHS-FSI using scatter-compute-gather
// dp: distributed particles manager with replicated particle data
// All ranks execute identical HHS recursion; only force computation is distributed
void hhs_fsi_step_distributed(DistributedParticles& dp, double pivot_dt,
                              double G, double soft2, double dt_min,
                              double eta, int global_levels = 2);

// Kick velocities using forces (for distributed case where force already computed)
void kick_velocities(Particles& p, int start, int count, double dt);

// Drift positions
void drift(Particles& p, int start, int count, double dt);

// Drift field particles only (skip subsystem members with subsystem_id >= 0)
// Falls through to standard drift() when !p.collisional
void drift_field_only(Particles& p, int start, int count, double dt);

// Advance subsystems whose members are all in [start, start+count) via LogH
void advance_subsystems_in_range(Particles& p, int start, int count, double G, double dt);

// Full-set force + timestep computation for startup and between-step diagnostics (uses FMM + PointTree when USE_FMM && N >= FMM_THRESHOLD)
void compute_global_acceleration_and_timestep(Particles& p, double G, double soft2, double eta);

// Distributed force + timestep computation for between-step updates
// Each rank computes for its slice, then allgather accelerations and timesteps
void compute_acceleration_and_timestep_distributed(DistributedParticles& dp,
                                                 double G, double soft2, double eta);

// Phase 3 DomainParticles + LET-FMM 4th-order symplectic FSI & multi-depth collisional HHS-FSI steps (O(N_total / R) RAM per rank)
void fsi_step_domain_let(DomainParticles& dom, double G, double soft2, double dt, bool forces_valid = false);
void fsi_step_domain_let_subset(DomainParticles& dom, int start_loc, int count_loc,
                                double G, double soft2, double dt, bool forces_valid = false);
void hhs_fsi_step_domain_let(DomainParticles& dom, double pivot_dt,
                             double G, double soft2, double dt_min, double eta);
double compute_domain_let_total_energy(DomainParticles& dom, double G, double soft2, double* ke_out = nullptr, double* pe_out = nullptr);

// Release global Kokkos Views held by the integrator (call before Kokkos::finalize)
void release_integrator_globals();

// True when closing self-accelerations in p.ax..az from one fsi_step can be reused directly by the next fsi_step
bool can_reuse_slow_forces(const Particles& p);

#ifdef ENABLE_COLLISIONAL
// Remove massless particles from [start, start + count) (merger remnants' partners; placeholders of bodies merged
// inside subsystem integrations become removed ids); the tail shifts down. Returns how many; the caller rebuilds the
// pid map (and MPI slices) and the subsystem flags
int compact_zero_mass_range(Particles& p, int start, int count);
#endif
