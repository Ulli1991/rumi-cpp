#pragma once
// Phase 3 Locally Essential Tree (LET) distributed solid-harmonic FMM over DomainParticles
// (docs/VIPER_1E8_ARCHITECTURE.md, Phase 3).
//
// Memory & MPI scaling per rank:
//   - Peak memory per rank: O(N_total / R + N_LET_cells + N_LET_particles) — NEVER allocates O(N_total)!
//   - Two-round demand-driven MPI exchange (Alltoall + non-blocking Isend/Irecv):
//       1. Each rank builds its local radix octree + upward solid-harmonic multipoles M_A on [0, N_owned).
//       2. Ranks exchange coarse top-tree cells (depth <= let_top_depth, ~64-512 cells/rank) via MPI_Allgatherv,
//          prune remote trees against local octree bounding spheres, and send exact lists of unresolved remote
//          cells to expand + unaccepted remote leaves whose raw particles are needed for near-field P2P.
//       3. Remote multipole cells and remote leaf particles are appended to a combined local+LET octree,
//          then evaluated through the exact same Kokkos Wigner-Chebyshev O(p^3) M2L, L2L, L2P, and leaf P2P
//          kernels as single-rank FMM (Host OpenMP SIMD + GPU CUDA/HIP TeamPolicy).
//       4. For conservative Rantala et al. (2021) Pass-2 FSI gradients, Pass-1 accelerations of exported near-field
//          leaf particles and Pass-2 acceleration-weighted dipoles M^{dip}_A of exported LET cells are exchanged
//          over the cached communication pattern (zero tree-walk or discovery overhead on Pass 2!).

#include "domain_particles.h"
#include "fmm.h"

struct FmmLetStats {
    FmmStats local_fmm{};
    int n_local_cells = 0;
    int n_imported_cells = 0;
    int n_imported_particles = 0;
    int n_neighbor_ranks = 0;
    double t_local_up = 0.0;
    double t_let_exchange = 0.0;
    double t_eval = 0.0;
    double t_pass2_exchange = 0.0;
};

// Distributed LET-FMM accelerations on dom.local.{ax, ay, az}[0..dom.N_owned)
void fmm_let_accelerations(DomainParticles& dom, const FmmParams& prm, FmmLetStats* stats = nullptr);

// Distributed LET-FMM accelerations + analytical Rantala (2021) Pass-2 FSI gradient on [0..dom.N_owned):
//   dom.local.{ax, ay, az}[0..N_owned) <- Pass-1 FMM accelerations
//   gx, gy, gz[0..N_owned)             <- coeff_dt2 * (1 / m_i) d/dx_i (1/2 sum_j m_j |a_j|^2)
void fmm_let_accelerations_and_gradient(DomainParticles& dom, const FmmParams& prm, double coeff_dt2,
                                        Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
                                        FmmLetStats* stats = nullptr);

// Collective subset & bipartite S <-> F cross LET-FMM operators for multi-depth HHS-FSI over DomainParticles:
//   Each rank passes its local active slice [i0_loc, i0_loc + n_loc) inside [0, dom.N_owned).
//   - Self-force / self-gradient: pass cross_split_loc = -1 (default via prm.cross_split < 0).
//   - Bipartite cross S <-> F: S_loc = [i0_loc, i0_loc + slow_count_loc), F_loc = [i0_loc + slow_count_loc, i0_loc + n_loc).
//     Slow sinks receive forces/gradients exclusively from global F, and fast sinks exclusively from global S!
void fmm_let_subset_accelerations(DomainParticles& dom, int i0_loc, int n_loc, const FmmParams& prm,
                                  FmmLetStats* stats = nullptr);
void fmm_let_subset_accelerations_and_gradient(DomainParticles& dom, int i0_loc, int n_loc, const FmmParams& prm,
                                               double coeff_dt2,
                                               Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
                                               FmmLetStats* stats = nullptr);
// Fused Pass-1 LET-FMM accelerations + optional Pass-2A gradient (if gx non-empty) + Pass-2B Newtonian jerk (from dom.local.vx..vz)
void fmm_let_subset_accelerations_grad_and_jerk(DomainParticles& dom, int i0_loc, int n_loc, const FmmParams& prm,
                                                double coeff_dt2,
                                                Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
                                                Kokkos::View<double*> jx, Kokkos::View<double*> jy, Kokkos::View<double*> jz,
                                                FmmLetStats* stats = nullptr);
void fmm_let_cross_accelerations(DomainParticles& dom, int slow_start_loc, int slow_count_loc, int fast_count_loc,
                                 const FmmParams& prm, FmmLetStats* stats = nullptr);
void fmm_let_cross_accelerations_and_gradient(DomainParticles& dom, int slow_start_loc, int slow_count_loc, int fast_count_loc,
                                              const FmmParams& prm, double coeff_dt2,
                                              Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
                                              FmmLetStats* stats = nullptr);

// Distributed LET-FMM scalar gravitational potential phi[0..dom.N_owned)
void fmm_let_potential(DomainParticles& dom, const FmmParams& prm, Kokkos::View<double*> phi,
                       FmmLetStats* stats = nullptr);

// Distributed LET-FMM total potential energy 1/2 sum_{i in global} m_i phi_i (collective MPI_Allreduce)
double fmm_let_total_potential_energy(DomainParticles& dom, const FmmParams& prm, FmmLetStats* stats = nullptr);

void fmm_let_release();   // release persistent Kokkos workspaces before Kokkos::finalize
