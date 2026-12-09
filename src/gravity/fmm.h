#pragma once

// Fast multipole method for the far field (research_notes/rumi-cpp/DEV_NOTES.md item 7; derivations & Lean 4 proofs in fmm-fsi-lean).
// Solid-harmonic expansions to order p about cell centres of mass, mutual-orientation M2L by rotation to the
// z axis (O(p^3), real form), exact Newtonian far field. Near field: direct sums with the selected softening
// kernel, which must be exactly Newtonian beyond its support (none or spline), and subsystem exclusion.
// Momentum is conserved to round-off: both directions of a cell pair use the same rotation.

#include <Kokkos_Core.hpp>
#include <functional>

struct FmmParams {
    int p = 12;            // expansion order
    int p_grad = -1;       // Pass-2 dipole gradient expansion order (-1 or 0 or >= p: full p; 1 <= p_grad < p: mixed-order Pass 2)
    double theta = 0.5;    // opening angle: cells interact through expansions when r_A + r_B < theta |z_A - z_B|
    int n_leaf = 64;       // particles per leaf
    int kernel = 0;        // near-field softening: 0 none, 2 cubic spline (h = 2.8 eps)
    double eps = 0.0;
    double G = 1.0;
    double min_far_sep = 0.0;   // far pairs need |z_A - z_B| - r_A - r_B > this: closer particle pairs (subsystem
                                // partners, within r_ngb) always go through the near field, where exclusion applies
    int cross_split = -1;       // < 0: all-to-all self interactions on [i0, i0+n);
                                // 0 <= cross_split <= n: bipartite cross interactions ONLY between
                                //   S = [i0, i0 + cross_split) and F = [i0 + cross_split, i0 + n)
                                // (disjoint subsets receive forces exclusively from the opposite subset)
    bool geometric_centers = true;   // true: fixed octree box centres (conservative curl = 0, F = -grad U_FMM);
                                     // false: cell centres of mass (Dehnen 2002; curl = O(theta^{p+1}))
    int grid_rotations = 0;          // randomized domain rotations + octave box shifts (0 = fixed lab octree;
                                     // M >= 1 = average over M random Haar-SO(3) rotated, octave-scaled, shifted trees)
    uint64_t seed = 0x9e3779b97f4a7c15ULL;   // deterministic PRNG seed for grid_rotations >= 1
    const int* cid = nullptr;        // optional HHS_CC component IDs per particle slot i: excludes cid[i] == cid[j] >= 0
    bool accumulate_ax = false;      // when true, Pass 1 ADDS onto ax..az instead of overwriting (for cc_inter after S<->F)
};

struct FmmStats {
    int n_cells = 0, n_leaves = 0;
    long long n_m2l = 0, n_p2p_pairs = 0;
    double t_tree = 0, t_up = 0, t_lists = 0, t_m2l = 0, t_p2p = 0, t_down = 0, t_grad = 0;
};

// Accelerations of particles [i0, i0+n) from each other (or restricted to sink slice [sink_i0, sink_i0+sink_n)
// when sink_i0 >= 0; overwrites ax, ay, az on the active sink range). sid: subsystem ids (members of one subsystem
// do not interact) or empty.
void fmm_accelerations(const Kokkos::View<double*>& x, const Kokkos::View<double*>& y, const Kokkos::View<double*>& z,
                       const Kokkos::View<double*>& m, const Kokkos::View<int*>& sid, int i0, int n,
                       const FmmParams& prm, Kokkos::View<double*> ax, Kokkos::View<double*> ay,
                       Kokkos::View<double*> az, FmmStats* stats = nullptr,
                       int sink_i0 = -1, int sink_n = -1);

// Conservative FMM accelerations + exact Rantala et al. (2021) analytical FSI gradient on the same frozen tree/MAC
// lists (fmm-fsi-lean Theorem 5):
//   ax, ay, az <- Pass-1 FMM accelerations on [sink_i0, sink_i0+sink_n) (or [i0, i0+n) when sink_i0 < 0)
//   gx, gy, gz <- coeff_dt2 * (1 / m_i) d/dx_i (1/2 sum_{j in S} m_j |a_j|^2) on [sink_i0, sink_i0+sink_n)
//   slow_count < 0 includes all n particles (flat FSI or symmetric cross). Optional pre_ax..az: external accelerations
//   contracted into the analytical Jacobian instead of Pass 1's own oax..oaz (e.g. when HHS_CC adds component-inter forces).
//   sync_pass1_acc: optional MPI allgather callback invoked after Pass-1 writes ax..az on [sink_i0, sink_i0+sink_n)
//   so Pass-2 reads complete accelerations on all sources [i0, i0+n).
void fmm_accelerations_and_gradient(
    const Kokkos::View<double*>& x, const Kokkos::View<double*>& y, const Kokkos::View<double*>& z,
    const Kokkos::View<double*>& m, const Kokkos::View<int*>& sid, int i0, int n,
    const FmmParams& prm, double coeff_dt2,
    Kokkos::View<double*> ax, Kokkos::View<double*> ay, Kokkos::View<double*> az,
    Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
    int slow_count = -1, FmmStats* stats = nullptr,
    const Kokkos::View<double*>& pre_ax = {}, const Kokkos::View<double*>& pre_ay = {},
    const Kokkos::View<double*>& pre_az = {},
    int sink_i0 = -1, int sink_n = -1,
    const std::function<void()>& sync_pass1_acc = {});

// Fused Pass-1 FMM accelerations + optional Pass-2A analytical gradient + Pass-2B exact Newtonian jerk
// (j_i = da_i/dt = G H_i v_i + G grad Phi_{dipole(m_j v_j)}) on the SAME frozen tree & MAC lists:
//   - If ogx is non-empty: computes Pass-2A gradient (scaled by coeff_dt2) into ogx..ogz.
//   - Always computes Pass-2B Newtonian jerk (j_i, unscaled) from vx..vz into ojx..ojz.
void fmm_accelerations_grad_and_jerk(
    const Kokkos::View<double*>& x, const Kokkos::View<double*>& y, const Kokkos::View<double*>& z,
    const Kokkos::View<double*>& m, const Kokkos::View<int*>& sid,
    const Kokkos::View<double*>& vx, const Kokkos::View<double*>& vy, const Kokkos::View<double*>& vz,
    int i0, int n, const FmmParams& prm, double coeff_dt2,
    Kokkos::View<double*> ax, Kokkos::View<double*> ay, Kokkos::View<double*> az,
    Kokkos::View<double*> ogx, Kokkos::View<double*> ogy, Kokkos::View<double*> ogz,
    Kokkos::View<double*> ojx, Kokkos::View<double*> ojy, Kokkos::View<double*> ojz,
    FmmStats* stats = nullptr, int sink_i0 = -1, int sink_n = -1,
    const std::function<void()>& sync_pass1_acc = {});

// Conservative FMM gravitational potential phi(i) = -G sum_{j != i} m_j w(|x_i - x_j|) on [sink_i0, sink_i0+sink_n)
// (or [i0, i0+n) when sink_i0 < 0). Near-field pairs (including all pairs within min_far_sep and all binaries/subsystems)
// use exact fp64 (-G m_j / r_ij or -G m_j spline_w(r_ij^2)); far-field cells use the degree-p solid-harmonic local
// expansion L_k^l conj(Y_k^l(y_i)), which is the exact scalar potential of fmm_accelerations when geometric_centers=true.
void fmm_potential(const Kokkos::View<double*>& x, const Kokkos::View<double*>& y, const Kokkos::View<double*>& z,
                   const Kokkos::View<double*>& m, int i0, int n, const FmmParams& prm,
                   Kokkos::View<double*> phi, FmmStats* stats = nullptr,
                   int sink_i0 = -1, int sink_n = -1);

void fmm_release();   // before Kokkos::finalize
