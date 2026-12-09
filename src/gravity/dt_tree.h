#pragma once

// Exact phase-space tree searches for HHS time steps & HHS_CC fast edges (`PointTree`), plus O(N) CSR 14-cell
// half-shell spatial hash for fixed-cutoff neighbour searches (`HashCellList`). Forces stay direct.
//
// FROST-CLUSTERS II (Rantala et al. 2025, arXiv:2506.04330, sec. 2.1) added an octree for the time-step and
// neighbour searches. PeTar (Wang et al. 2020, arXiv:2006.16560, sec. 2.3) finds neighbour candidates with a
// particle tree inside a radius and then applies the Kepler pericentre test pair by pair; GADGET-4 (Springel et al.
// 2021, arXiv:2010.03567, sec. 5) keeps min/max coordinates and velocities per node for conservative search bounds.
// Here the same per-node bounds drive a branch-and-bound minimum search (Friedman, Bentley & Finkel 1977; Gray &
// Moore 2000, "N-body problems in statistical learning"): a node is skipped only when a rigorous lower bound of the
// pair step over all its members is >= the running minimum, and leaves evaluate exactly the expression of DtK
// (n2_kernels.h). The minimum is therefore bit-identical to the O(N^2) kernel (min is order independent).
//
// Tree: the source points are sorted by a Morton key; leaves are runs of LEAF consecutive points; an implicit
// binary tree (heap order, node 1 the root, leaves P..2P-1) is built bottom-up over the leaves. Each node keeps the
// box of the positions, the box of the pair-step velocities and the min/max mass of its members.
//
// Lower bound of the pair step (core/constants.h symmetrized_timestep; pair_dt = min(eta_ff t_ff', eta_fb t_fb')).
// With d = c t eta, eta t' = eta t f(d), f(d) = 1 + d / (1 + s), s = sqrt(1 + d^2). f is increasing (f' = 1/(s(1+s))),
// so |d| <= D gives f(d) >= f(-D) = (1 + 1/(s + D)) / (1 + s) (stable form). r is the softened distance, v = |dv|,
// v_e = sqrt(v^2 + EPS), m = m_i + m_j, and |r.dv| <= r v:
//   ff: t = r^1.5 / sqrt(G m), |d| <= x = 1.5 eta v t / r.  eta t f(-x) = (r / (1.5 v)) x f(-x), and x f(-x) increases
//       with x ((x f(-x))' = [(1 + 1/(s+x))^2 - x^2/(s(s+x))] / (1+s)^2 > 0), so the bound increases with r and decreases
//       with v and m: take r_min, v_max, m_max.
//   fb: t = r / v_e, |d| <= D = eta (1 + G m / (r v_e^2)). H(v_e) = eta (r / v_e) f(-D) increases with r, decreases with
//       m, and is unimodal in v_e: with u = 1/v_e^2, d ln H / du = 1/(2u) - eta G m / r * f'(-D)/f(-D) vanishes where
//       g(w) = 2(w - eta) - s - s/(s + w) = 0 (w = D), and g' = 2 - w/s + 1/(s (s+w)^2) > 0, a single root (the maximum,
//       H -> 0 at both ends). Over [v_min, v_max] the minimum is at an end: min(H(v_min), H(v_max)).
// The computed t' = t + c t^2 eta / (u + 1) carries an absolute round-off of ~20 eps t (cancellation for d << 0), so
// 1e-13 eta t_max is subtracted, and the result is scaled by (1 - 1e-6) for the relative round-off of t and the bound.
//
// Tidal-sampling pair step (FLYBY_CM_EPS, n2_kernels.h tidal_sampling_dt): t = max(min(k_i / m_j, k_j / m_i) r^3,
// max(f_i, f_j)) enters the minimum next to pair_dt. Over a node (k_j >= k_min, m_j <= m_max, r >= r_min, f_j >= 0):
// t >= max(min(k_i / m_max, k_min / m_i) r_min^3, f_i). fmin, fmax and the f floor are exact; the product and r^3
// carry a few ulp, covered by the factor (1 - 1e-6). The node bound is the smaller of the two bounds, so a pruned
// node holds no pair whose min(pair_dt, t) is below the running minimum, and leaves evaluate DtK's expression: the
// minimum stays bit-identical to the O(N^2) kernel with the tidal step too.
//
// Low relative velocities: H -> r^2 v / (G m) -> 0 for v -> 0 (an approaching pair at rest has a vanishing fly-by step),
// and a spatial node's velocity box almost always contains the sink velocity, so v_min = 0 would block all pruning.
// Each sink therefore picks a speed V_c: members with |dv| < V_c are found in a second tree over the velocities (its
// nodes' velocity boxes are small), and the position tree assumes v >= V_c. Every pair is covered by one of the two
// searches, so the minimum stays exact for any V_c; V_c only moves work between them.

#include "n2_kernels.h"
#include "scratch_arena.h"
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cub/device/device_radix_sort.cuh>
#endif
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <type_traits>

namespace dtt {

constexpr int LEAF = 8;           // points per leaf
constexpr int NB = 14;            // node record: pos lo[3], hi[3], vel lo[3], hi[3], m_max, m_min (56 B/node)
constexpr int NB_TID = 8;         // tidal source tree node: pos lo[3], hi[3], k_min, f_min (32 B/node)
constexpr int NB_MASS = 7;        // mass-classed spatial tree node: pos lo[3], hi[3], m_max (28 B/node)
constexpr int STACK = 32;         // max DFS stack depth (binary tree of up to 2^31 * LEAF particles)
// node record layout (outward-rounded FP32, 56 B/node): [0..2] position lo, [3..5] position hi,
// [6..8] velocity lo, [9..11] velocity hi, [12] m max, [13] m min
// (empty node: lo = +FLT_MAX, hi = -FLT_MAX, m_max = -1.0f)

KOKKOS_INLINE_FUNCTION float d2f_dn(double x) {
#if defined(__CUDA_ARCH__)
    return __double2float_rd(x);
#else
    float f = (float)x;
    if ((double)f > x) f = std::nextafter(f, -INFINITY);
    return f;
#endif
}

KOKKOS_INLINE_FUNCTION float d2f_up(double x) {
#if defined(__CUDA_ARCH__)
    return __double2float_ru(x);
#else
    float f = (float)x;
    if ((double)f < x) f = std::nextafter(f, INFINITY);
    return f;
#endif
}

KOKKOS_INLINE_FUNCTION uint64_t spread21(uint64_t v) {
    v &= 0x1fffffULL;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8) & 0x100f00f00f00f00fULL;
    v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2) & 0x1249249249249249ULL;
    return v;
}

KOKKOS_INLINE_FUNCTION uint64_t spread20(uint64_t v) {
    return spread21(v & 0xfffffULL);
}

KOKKOS_INLINE_FUNCTION uint64_t spread19(uint64_t v) {
    return spread21(v & 0x7ffffULL);
}

// Optional arena allocator helpers (uses ScratchArena on default device space when arena != nullptr)
template <class Exec, class T>
inline void arena_or_alloc_1d(Kokkos::View<T*, typename Exec::memory_space>& v, size_t n, const char* name,
                              ScratchArena* arena, size_t grow_pad = 0) {
    if constexpr (std::is_same_v<typename Exec::memory_space, Kokkos::DefaultExecutionSpace::memory_space>) {
        if (arena) { v = arena->view_1d<T>(n); return; }
    }
    if (v.extent(0) < n) v = Kokkos::View<T*, typename Exec::memory_space>(name, n + grow_pad);
}

template <class Exec, class T>
inline void arena_or_alloc_2d(Kokkos::View<T**, Kokkos::LayoutRight, typename Exec::memory_space>& v, size_t n0,
                              size_t n1, const char* name, ScratchArena* arena) {
    if constexpr (std::is_same_v<typename Exec::memory_space, Kokkos::DefaultExecutionSpace::memory_space>) {
        if (arena) { v = arena->view_2d<T>(n0, n1); return; }
    }
    if (v.extent(0) < n0 || v.extent(1) != n1)
        v = Kokkos::View<T**, Kokkos::LayoutRight, typename Exec::memory_space>(name, n0, n1);
}

// Fast radix sort helper (CUB DeviceRadixSort on CUDA, Kokkos::Experimental::sort_by_key otherwise)
template <class Exec>
inline void sort_pairs_u64_i32(int n,
                               Kokkos::View<uint64_t*, typename Exec::memory_space>& key,
                               Kokkos::View<int*, typename Exec::memory_space>& perm,
                               Kokkos::View<uint64_t*, typename Exec::memory_space>& key_alt,
                               Kokkos::View<int*, typename Exec::memory_space>& perm_alt,
                               Kokkos::View<unsigned char*, typename Exec::memory_space>& tmp,
                               ScratchArena* arena = nullptr) {
    if (n <= 1) return;
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<Exec, Kokkos::Cuda>) {
        arena_or_alloc_1d<Exec>(key_alt, (size_t)n, "dtt_kalt", arena);
        arena_or_alloc_1d<Exec>(perm_alt, (size_t)n, "dtt_palt", arena);
        cudaStream_t stream = Exec().cuda_stream();
        size_t bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, bytes, key.data(), key_alt.data(), perm.data(), perm_alt.data(), n, 0, 64, stream);
        if (bytes < 16) bytes = 16;
        arena_or_alloc_1d<Exec>(tmp, bytes, "dtt_cub_tmp", arena);
        cub::DeviceRadixSort::SortPairs(tmp.data(), bytes, key.data(), key_alt.data(), perm.data(), perm_alt.data(), n, 0, 64, stream);
        std::swap(key, key_alt);
        std::swap(perm, perm_alt);
        return;
    }
#endif
    (void)key_alt; (void)perm_alt; (void)tmp; (void)arena;
    auto ks = Kokkos::subview(key, Kokkos::make_pair(0, n));
    auto ps = Kokkos::subview(perm, Kokkos::make_pair(0, n));
    Kokkos::Experimental::sort_by_key(Exec(), ks, ps);
}

// Node merge ops for fused bottom-up tree reduction
struct MergePointNode {
    static constexpr int W = NB;
    KOKKOS_INLINE_FUNCTION static void merge(float* __restrict__ dst, const float* __restrict__ L, const float* __restrict__ R) {
        for (int d = 0; d < 3; d++) {
            dst[d]     = Kokkos::fmin(L[d],     R[d]);
            dst[3 + d] = Kokkos::fmax(L[3 + d], R[3 + d]);
            dst[6 + d] = Kokkos::fmin(L[6 + d], R[6 + d]);
            dst[9 + d] = Kokkos::fmax(L[9 + d], R[9 + d]);
        }
        dst[12] = Kokkos::fmax(L[12], R[12]);
        dst[13] = Kokkos::fmin(L[13], R[13]);
    }
};

struct MergeTidNode {
    static constexpr int W = NB_TID;
    KOKKOS_INLINE_FUNCTION static void merge(float* __restrict__ dst, const float* __restrict__ L, const float* __restrict__ R) {
        for (int d = 0; d < 3; d++) {
            dst[d]     = Kokkos::fmin(L[d],     R[d]);
            dst[3 + d] = Kokkos::fmax(L[3 + d], R[3 + d]);
        }
        if (L[6] < 0.0f) {
            dst[6] = R[6]; dst[7] = R[7];
        } else if (R[6] < 0.0f) {
            dst[6] = L[6]; dst[7] = L[7];
        } else {
            dst[6] = Kokkos::fmin(L[6], R[6]);
            dst[7] = Kokkos::fmin(L[7], R[7]);
        }
    }
};

struct MergeMassNode {
    static constexpr int W = NB_MASS;
    KOKKOS_INLINE_FUNCTION static void merge(float* __restrict__ dst, const float* __restrict__ L, const float* __restrict__ R) {
        for (int d = 0; d < 3; d++) {
            dst[d]     = Kokkos::fmin(L[d],     R[d]);
            dst[3 + d] = Kokkos::fmax(L[3 + d], R[3 + d]);
        }
        dst[6] = Kokkos::fmax(L[6], R[6]);
    }
};

#if defined(KOKKOS_ENABLE_CUDA)
namespace cuda_detail {
template <class MergeOp>
__global__ void dtt_up_3lev_kernel(float* __restrict__ nd, int b_top) {
    constexpr int W = MergeOp::W;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= b_top) return;
    const int g = b_top + tid;
    // Level lev (4 nodes)
    for (int k = 0; k < 4; k++) {
        const int c = 4 * g + k;
        MergeOp::merge(nd + (size_t)c * W, nd + (size_t)(2 * c) * W, nd + (size_t)(2 * c + 1) * W);
    }
    // Level lev - 1 (2 nodes)
    for (int k = 0; k < 2; k++) {
        const int p = 2 * g + k;
        MergeOp::merge(nd + (size_t)p * W, nd + (size_t)(2 * p) * W, nd + (size_t)(2 * p + 1) * W);
    }
    // Level lev - 2 (1 node)
    MergeOp::merge(nd + (size_t)g * W, nd + (size_t)(2 * g) * W, nd + (size_t)(2 * g + 1) * W);
}

template <class MergeOp>
__global__ void dtt_up_top_cta_kernel(float* __restrict__ nd, int top_lev) {
    constexpr int W = MergeOp::W;
    const int tr = threadIdx.x;
    for (int lev = top_lev; lev >= 0; lev--) {
        const int b = 1 << lev;
        for (int k = tr; k < b; k += blockDim.x) {
            const int c = b + k;
            MergeOp::merge(nd + (size_t)c * W, nd + (size_t)(2 * c) * W, nd + (size_t)(2 * c + 1) * W);
        }
        __syncthreads();
    }
}
}  // namespace cuda_detail
#endif

template <class Exec, class MergeOp>
inline void build_tree_up(Kokkos::View<float**, Kokkos::LayoutRight, typename Exec::memory_space>& node, int nlev) {
    if (nlev <= 0) return;
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<Exec, Kokkos::Cuda>) {
        cudaStream_t stream = Exec().cuda_stream();
        float* nd = node.data();
        int lev = nlev - 1;
        while (lev >= 10) {
            const int b_top = 1 << (lev - 2);
            const int blk = 128;
            const int grd = (b_top + blk - 1) / blk;
            cuda_detail::dtt_up_3lev_kernel<MergeOp><<<grd, blk, 0, stream>>>(nd, b_top);
            lev -= 3;
        }
        if (lev >= 0) {
            const int nthr = (lev >= 8) ? 512 : ((lev >= 6) ? 256 : 64);
            cuda_detail::dtt_up_top_cta_kernel<MergeOp><<<1, nthr, 0, stream>>>(nd, lev);
        }
        return;
    }
#endif
    auto nd = node;
    for (int lev = nlev - 1; lev >= 0; lev--) {
        const int b = 1 << lev;
        Kokkos::parallel_for("dtt_up", Kokkos::RangePolicy<Exec>(b, 2 * b), KOKKOS_LAMBDA(int c) {
            MergeOp::merge(&nd(c, 0), &nd(2 * c, 0), &nd(2 * c + 1, 0));
        });
    }
}

// Squared distance from a point to a box, and to the box's farthest corner (FP64 / mixed overloads for diag & descent)
KOKKOS_INLINE_FUNCTION void box_dist2(const double* lo, const double* hi, double px, double py, double pz, double& dmin2,
                                      double& dmax2) {
    const double p[3] = {px, py, pz};
    dmin2 = 0.0; dmax2 = 0.0;
    for (int d = 0; d < 3; d++) {
        const double a = lo[d] - p[d], b = p[d] - hi[d];
        const double g = Kokkos::fmax(Kokkos::fmax(a, b), 0.0);
        const double f = Kokkos::fmax(Kokkos::fabs(a), Kokkos::fabs(b));
        dmin2 += g * g; dmax2 += f * f;
    }
}

KOKKOS_INLINE_FUNCTION void box_dist2(const float* lo, const float* hi, double px, double py, double pz, double& dmin2,
                                      double& dmax2) {
    const double p[3] = {px, py, pz};
    dmin2 = 0.0; dmax2 = 0.0;
    for (int d = 0; d < 3; d++) {
        const double a = (double)lo[d] - p[d], b = p[d] - (double)hi[d];
        const double g = Kokkos::fmax(Kokkos::fmax(a, b), 0.0);
        const double f = Kokkos::fmax(Kokkos::fabs(a), Kokkos::fabs(b));
        dmin2 += g * g; dmax2 += f * f;
    }
}

// Conservative FP32 squared distance from sink interval [p_lo, p_hi] to outward-rounded FP32 box [lo, hi]
KOKKOS_INLINE_FUNCTION void box_dist2_f32(const float* __restrict__ lo, const float* __restrict__ hi,
                                          const float* __restrict__ p_lo, const float* __restrict__ p_hi,
                                          float& dmin2, float& dmax2) {
    float mn2 = 0.0f, mx2 = 0.0f;
    for (int d = 0; d < 3; d++) {
        const float a_lo = lo[d] - p_hi[d], b_lo = p_lo[d] - hi[d];
        const float g = Kokkos::fmax(Kokkos::fmax(a_lo, b_lo), 0.0f);
        const float f = Kokkos::fmax(Kokkos::fabs(p_hi[d] - lo[d]), Kokkos::fabs(hi[d] - p_lo[d]));
        mn2 += g * g;
        mx2 += f * f;
    }
    dmin2 = mn2 * (1.0f - 1e-5f);
    dmax2 = mx2 * (1.0f + 1e-5f);
}

KOKKOS_INLINE_FUNCTION float box_dmin2_f32(const float* __restrict__ lo, const float* __restrict__ hi,
                                           const float* __restrict__ p_lo, const float* __restrict__ p_hi) {
    float mn2 = 0.0f;
    for (int d = 0; d < 3; d++) {
        const float g = Kokkos::fmax(Kokkos::fmax(lo[d] - p_hi[d], p_lo[d] - hi[d]), 0.0f);
        mn2 += g * g;
    }
    return mn2;
}

// f(-x) = 1 - x / (1 + sqrt(1 + x^2)) for x >= 0, without cancellation
KOKKOS_INLINE_FUNCTION double fneg(double x) {
    const double s = Kokkos::sqrt(1.0 + x * x);
    return (1.0 + 1.0 / (s + x)) / (1.0 + s);
}

// Lower bound of pair_dt over pairs with softened distance in [sqrt(r2lo + soft2), sqrt(r2hi + soft2)], mass sum in
// [mlo, mhi] and relative speed in [vlo, vhi] (derivation at the top of this file); 0 when nothing can be said
KOKKOS_INLINE_FUNCTION double dt_lower_bound(double r2lo, double r2hi, double soft2, double mlo, double mhi, double vlo,
                                             double vhi, double G, double eta_ff, double eta_fb) {
    const double rs = Kokkos::sqrt(r2lo + soft2);
    if (!(rs > 0.0) || !(vhi >= vlo)) return 0.0;
    const double rh = Kokkos::sqrt(r2hi + soft2);
    const double gmh = G * mhi + EPS, gml = G * mlo + EPS;
    const double vle = Kokkos::sqrt(vlo * vlo + EPS), vhe = Kokkos::sqrt(vhi * vhi + EPS);
    const double T = rs * Kokkos::sqrt(rs) / Kokkos::sqrt(gmh);
    double lb_ff = eta_ff * T * fneg(1.5 * eta_ff * vhi * T / rs);
    lb_ff -= 1e-13 * eta_ff * rh * Kokkos::sqrt(rh) / Kokkos::sqrt(gml);
    const double c = eta_fb * gmh / rs;
    const double h_lo = eta_fb * rs / vle * fneg(eta_fb + c / (vle * vle));
    const double h_hi = eta_fb * rs / vhe * fneg(eta_fb + c / (vhe * vhe));
    const double lb_fb = Kokkos::fmin(h_lo, h_hi) - 1e-13 * eta_fb * rh / vle;
    return (1.0 - 1e-6) * Kokkos::fmin(lb_ff, lb_fb);
}

// Conservative FP32 fneg(x) and dt_lower_bound using fast rsqrt_f32_normal (leaves remain exact FP64 -> 0-ULP).
KOKKOS_INLINE_FUNCTION float fneg_f32(float x) {
    if (!(x >= 0.0f)) return 0.0f;
    if (x > 1e8f) return 1.0f / (1.0f + x);   // strictly <= fneg(x) for all x > 0, avoids x*x overflow
    const float x2p1 = 1.0f + x * x;
    const float s = x2p1 * rsqrt_f32_normal(x2p1);
    return (1.0f + 1.0f / (s + x)) / (1.0f + s);
}

KOKKOS_INLINE_FUNCTION float dt_lower_bound_f32(float r2lo, float r2hi, float soft2, float mlo, float mhi,
                                                float vlo, float vhi, float G, float eta_ff, float eta_fb) {
    const float r2ls = r2lo + soft2;
    const float r2hs = r2hi + soft2;
    if (!(r2ls > 1e-34f) || !(vhi >= vlo) || !(r2hs < 1e34f)) return 0.0f;
    const float irs = rsqrt_f32_normal(r2ls);
    const float rs = r2ls * irs;
    const float rh = r2hs * rsqrt_f32_normal(r2hs);
    const float gmh = G * mhi + 1e-30f;
    const float gml = G * mlo + 1e-30f;
    const float v2le = vlo * vlo + 1e-30f;
    const float v2he = vhi * vhi + 1e-30f;
    const float ivle = rsqrt_f32_normal(v2le);
    const float ivhe = rsqrt_f32_normal(v2he);
    const float rsgmh = rs * gmh;
    const float rhgml = rh * gml;
    if (!(rsgmh > 1e-36f) || !(rhgml > 1e-36f)) return 0.0f;
    const float T = r2ls * rsqrt_f32_normal(rsgmh);
    float lb_ff = eta_ff * T * fneg_f32(1.5f * eta_ff * vhi * T * irs);
    lb_ff -= 1e-12f * eta_ff * (r2hs * rsqrt_f32_normal(rhgml));
    const float c = eta_fb * gmh * irs;
    const float h_lo = eta_fb * rs * ivle * fneg_f32(eta_fb + c * (ivle * ivle));
    const float h_hi = eta_fb * rs * ivhe * fneg_f32(eta_fb + c * (ivhe * ivhe));
    const float lb_fb = Kokkos::fmin(h_lo, h_hi) - 1e-12f * eta_fb * rh * ivle;
    const float lb = (1.0f - 1e-4f) * Kokkos::fmin(lb_ff, lb_fb);
    return (lb > 0.0f) ? lb : 0.0f;
}

// Lower bound of the tidal-sampling step of sink (k_i, m_i, f_i) over sources with k >= kmin, m <= mmax at softened
// distance >= sqrt(r2lo + soft2) (derivation at the top of this file)
KOKKOS_INLINE_FUNCTION double tidal_lower_bound(double r2lo, double soft2, double ki, double mi, double fi, double kmin,
                                                double mmax) {
    const double r2 = r2lo + soft2;
    return Kokkos::fmax((1.0 - 1e-6) * Kokkos::fmin(ki / mmax, kmin / mi) * r2 * Kokkos::sqrt(r2), fi);
}

KOKKOS_INLINE_FUNCTION float tidal_lower_bound_f32(float r2lo, float soft2, float ki_dn, float mi_up, float fi_dn,
                                                   float kmin, float mmax) {
    const float r2 = r2lo + soft2;
    if (!(r2 > 1e-34f)) return fi_dn;
    const float r3 = r2 * (r2 * rsqrt_f32_normal(r2));
    return Kokkos::fmax((1.0f - 1e-4f) * Kokkos::fmin(ki_dn / mmax, kmin / mi_up) * r3, fi_dn);
}

// Source set of one tree: points sorted by the Morton key of (kx, ky, kz) = positions (position tree) or pair
// velocities (velocity tree). Positions, velocities, masses and subsystem ids are copied in sorted order (bitwise copies).
template <class Exec>
struct PointTree {
    using Mem = typename Exec::memory_space;
    int n = 0, P = 1, nlev = 0, j0 = 0;   // j0: first particle index of the source range
    double vmean[3] = {0, 0, 0}, vsig = 0;   // mean and rms deviation of the velocities (vx, vy, vz)
    Kokkos::View<double*, Mem> px, py, pz, vx, vy, vz, m;
    Kokkos::View<int*, Mem> idx, sid;     // sorted position -> particle index & subsystem id
    bool has_sid = false;
    Kokkos::View<float**, Kokkos::LayoutRight, Mem> node;
    Kokkos::View<uint64_t*, Mem> key, key_alt;
    Kokkos::View<int*, Mem> perm, perm_alt;
    Kokkos::View<unsigned char*, Mem> sort_tmp;

    void release() {
        px = py = pz = vx = vy = vz = m = Kokkos::View<double*, Mem>();
        idx = sid = perm = perm_alt = Kokkos::View<int*, Mem>();
        node = Kokkos::View<float**, Kokkos::LayoutRight, Mem>();
        key = key_alt = Kokkos::View<uint64_t*, Mem>();
        sort_tmp = Kokkos::View<unsigned char*, Mem>();
        n = 0; P = 1; nlev = 0; has_sid = false;
    }

    void reserve(int nn, ScratchArena* arena = nullptr) {
        const size_t pad = (size_t)(nn / 8);
        for (auto* v : {&px, &py, &pz, &vx, &vy, &vz, &m}) arena_or_alloc_1d<Exec>(*v, (size_t)nn, "dtt_pt", arena, pad);
        arena_or_alloc_1d<Exec>(idx, (size_t)nn, "dtt_idx", arena, pad);
        arena_or_alloc_1d<Exec>(sid, (size_t)nn, "dtt_sid", arena, pad);
        arena_or_alloc_2d<Exec>(node, (size_t)(2 * P), NB, "dtt_node", arena);
    }

    // Points j0 .. j0 + nj - 1 of the particle arrays (pointers accessible from Exec); by_velocity: key on (vx, vy, vz).
    // vclass (position tree of the time-step search): the top 3 key bits are a speed class of u = |v - <v>|, class 0
    // for u < 3 sigma_core (sigma_core: rms of the particles within 3 rms), class k for u in [3 sigma_core 2^(k-1),
    // 3 sigma_core 2^k), above a 60-bit position Morton key.
    void build(int j0, int nj, const double* X, const double* Y, const double* Z, const double* VX, const double* VY,
               const double* VZ, const double* M, bool by_velocity, bool vclass = false, const double* K = nullptr,
               const double* KF = nullptr, const int* SID = nullptr, ScratchArena* arena = nullptr) {
        (void)K; (void)KF;
        n = nj; this->j0 = j0;
        has_sid = SID != nullptr;
        const int nleaf = (n + LEAF - 1) / LEAF;
        P = 1; nlev = 0;
        while (P < nleaf) { P *= 2; nlev++; }
        reserve(n, arena);
        if (n <= 0) return;
        const auto sort_mark = arena ? arena->mark() : ScratchArena::Mark{};
        arena_or_alloc_1d<Exec>(perm, (size_t)n, "dtt_perm", arena, (size_t)(n / 8));
        arena_or_alloc_1d<Exec>(key, (size_t)n, "dtt_key", arena, (size_t)(n / 8));
        const double* KX = by_velocity ? VX : X;
        const double* KY = by_velocity ? VY : Y;
        const double* KZ = by_velocity ? VZ : Z;
        double lo[3], hi[3];
        double mv[3] = {0, 0, 0}, s2 = 0, s2c = 0, ncore = 0;
        double logm_s = 0, logm_c = 0, m_min_g = 1e300, m_max_g = 0.0;
        if (vclass) {
            // Fused 1-pass bbox + velocity mean/variance reduction
            Kokkos::parallel_reduce("dtt_bbox_vmean", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(int k, double& a0, double& a1, double& a2, double& b0, double& b1, double& b2,
                              double& m0, double& m1, double& m2, double& q) {
                    const int j = j0 + k;
                    a0 = Kokkos::fmin(a0, KX[j]); a1 = Kokkos::fmin(a1, KY[j]); a2 = Kokkos::fmin(a2, KZ[j]);
                    b0 = Kokkos::fmax(b0, KX[j]); b1 = Kokkos::fmax(b1, KY[j]); b2 = Kokkos::fmax(b2, KZ[j]);
                    const double vxj = VX[j], vyj = VY[j], vzj = VZ[j];
                    m0 += vxj; m1 += vyj; m2 += vzj; q += vxj * vxj + vyj * vyj + vzj * vzj;
                }, Kokkos::Min<double>(lo[0]), Kokkos::Min<double>(lo[1]), Kokkos::Min<double>(lo[2]),
                   Kokkos::Max<double>(hi[0]), Kokkos::Max<double>(hi[1]), Kokkos::Max<double>(hi[2]),
                   mv[0], mv[1], mv[2], s2);
            for (double& v : mv) v /= n;
            s2 = std::fmax(0.0, s2 / n - (mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]));
            const double cut2 = 9.0 * s2, c0 = mv[0], c1 = mv[1], c2 = mv[2];
            // Fused core velocity dispersion + geometric-mean mass & mass span for 0-ULP mass-class separation
            Kokkos::parallel_reduce("dtt_vcore", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(int k, double& q, double& c, double& lms, double& lmc, double& mlo, double& mhi) {
                    const int j = j0 + k;
                    const double ux = VX[j] - c0, uy = VY[j] - c1, uz = VZ[j] - c2, u2 = ux * ux + uy * uy + uz * uz;
                    if (u2 <= cut2) { q += u2; c += 1.0; }
                    const double mj = M[j];
                    if (mj > 0.0) {
                        lms += Kokkos::log(mj);
                        lmc += 1.0;
                        if (mj < mlo) mlo = mj;
                        if (mj > mhi) mhi = mj;
                    }
                }, s2c, ncore, logm_s, logm_c, Kokkos::Min<double>(m_min_g), Kokkos::Max<double>(m_max_g));
        } else {
            Kokkos::parallel_reduce("dtt_bbox", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(int k, double& a0, double& a1, double& a2, double& b0, double& b1, double& b2) {
                    const int j = j0 + k;
                    a0 = Kokkos::fmin(a0, KX[j]); a1 = Kokkos::fmin(a1, KY[j]); a2 = Kokkos::fmin(a2, KZ[j]);
                    b0 = Kokkos::fmax(b0, KX[j]); b1 = Kokkos::fmax(b1, KY[j]); b2 = Kokkos::fmax(b2, KZ[j]);
                }, Kokkos::Min<double>(lo[0]), Kokkos::Min<double>(lo[1]), Kokkos::Min<double>(lo[2]),
                   Kokkos::Max<double>(hi[0]), Kokkos::Max<double>(hi[1]), Kokkos::Max<double>(hi[2]));
        }
        for (int d = 0; d < 3; d++) vmean[d] = mv[d];
        vsig = std::sqrt(s2);
        const double m0 = mv[0], m1 = mv[1], m2 = mv[2];
        const double inv_core = s2c > 0 ? 1.0 / (3.0 * std::sqrt(s2c / ncore)) : 0.0;
        const bool use_mclass = vclass && (logm_c > 0.0) && (m_max_g > 4.0 * m_min_g);
        const double inv_mgeo = use_mclass ? std::exp(-logm_s / logm_c) : 0.0;
        // Layout when vclass=true:
        //   top 4 bits (bits 60..63):
        //     vcls == 0 (bulk/slow stars): 4 mass classes (0..3) at [0, 4), [4, 24), [24, 120), >= 120 * m_geo
        //       -> ~88% of Kroupa stars stay in one spatially-coherent class 0 (m <= ~1 Msun, 150x tighter m_max!)
        //     vcls >= 1 (fast stars, 1..7): unfragmented speed classes 4..10 (preserves BENCH_CM=0 coherence!)
        //   bottom 60 bits (bits 0..59): full 20-bit spatial Morton key
        const double kmax = vclass ? 1048575.0 : 2097151.0;
        double sc[3];
        for (int d = 0; d < 3; d++) sc[d] = hi[d] > lo[d] ? kmax / (hi[d] - lo[d]) : 0.0;
        const double l0 = lo[0], l1 = lo[1], l2 = lo[2], s0 = sc[0], s1 = sc[1], sz = sc[2];
        auto key_ = key; auto perm_ = perm;
        Kokkos::parallel_for("dtt_keys", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int k) {
            const int j = j0 + k;
            const uint64_t a = (uint64_t)Kokkos::fmin(kmax, (KX[j] - l0) * s0);
            const uint64_t b = (uint64_t)Kokkos::fmin(kmax, (KY[j] - l1) * s1);
            const uint64_t c = (uint64_t)Kokkos::fmin(kmax, (KZ[j] - l2) * sz);
            uint64_t kk = vclass ? (spread20(a) | (spread20(b) << 1) | (spread20(c) << 2))
                                 : (spread21(a) | (spread21(b) << 1) | (spread21(c) << 2));
            if (vclass) {
                const double ux = VX[j] - m0, uy = VY[j] - m1, uz = VZ[j] - m2;
                const double q = Kokkos::sqrt(ux * ux + uy * uy + uz * uz) * inv_core;
                uint64_t vcls = 0;
                for (double t = 1.0; vcls < 7 && q >= t; t *= 2.0) vcls++;
                uint64_t top_cls = 0;
                if (vcls > 0) {
                    top_cls = 3 + vcls;   // 4..10
                } else if (use_mclass && M[j] > 0.0) {
                    const double mr = M[j] * inv_mgeo;
                    if (mr >= 120.0)     top_cls = 3;
                    else if (mr >= 24.0) top_cls = 2;
                    else if (mr >= 4.0)  top_cls = 1;
                    else                 top_cls = 0;
                }
                kk |= top_cls << 60;
            }
            key_(k) = kk;
            perm_(k) = k;
        });
        sort_pairs_u64_i32<Exec>(n, key, perm, key_alt, perm_alt, sort_tmp, arena);
        auto px_ = px, py_ = py, pz_ = pz, vx_ = vx, vy_ = vy, vz_ = vz, m_ = m;
        auto idx_ = idx, sid_ = sid, perm_s = perm;
        Kokkos::parallel_for("dtt_gather", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int q) {
            const int j = j0 + perm_s(q);
            idx_(q) = j;
            sid_(q) = SID ? SID[j] : -1;
            px_(q) = X[j]; py_(q) = Y[j]; pz_(q) = Z[j]; vx_(q) = VX[j]; vy_(q) = VY[j]; vz_(q) = VZ[j]; m_(q) = M[j];
        });
        if (arena) {
            key = key_alt = Kokkos::View<uint64_t*, Mem>();
            perm = perm_alt = Kokkos::View<int*, Mem>();
            sort_tmp = Kokkos::View<unsigned char*, Mem>();
            arena->rewind(sort_mark);
        }
        auto nd = node;
        const int nn = n, PP = P;
        Kokkos::parallel_for("dtt_leaves", Kokkos::RangePolicy<Exec>(0, P), KOKKOS_LAMBDA(int l) {
            const int k0 = l * LEAF;
            const int k1 = Kokkos::min(nn, (l + 1) * LEAF);
            if (k1 <= k0) {
                for (int d = 0; d < 3; d++) {
                    nd(PP + l, d) = FLT_MAX; nd(PP + l, 3 + d) = -FLT_MAX;
                    nd(PP + l, 6 + d) = FLT_MAX; nd(PP + l, 9 + d) = -FLT_MAX;
                }
                nd(PP + l, 12) = -1.0f; nd(PP + l, 13) = FLT_MAX;
                return;
            }
            double r[NB];
            for (int d = 0; d < 3; d++) { r[d] = r[6 + d] = 1e300; r[3 + d] = r[9 + d] = -1e300; }
            r[12] = -1e300; r[13] = 1e300;
            for (int k = k0; k < k1; k++) {
                const double q[6] = {px_(k), py_(k), pz_(k), vx_(k), vy_(k), vz_(k)};
                for (int d = 0; d < 3; d++) {
                    r[d] = Kokkos::fmin(r[d], q[d]); r[3 + d] = Kokkos::fmax(r[3 + d], q[d]);
                    r[6 + d] = Kokkos::fmin(r[6 + d], q[3 + d]); r[9 + d] = Kokkos::fmax(r[9 + d], q[3 + d]);
                }
                r[12] = Kokkos::fmax(r[12], m_(k)); r[13] = Kokkos::fmin(r[13], m_(k));
            }
            for (int d = 0; d < 3; d++) {
                nd(PP + l, d)     = d2f_dn(r[d]);
                nd(PP + l, 3 + d) = d2f_up(r[3 + d]);
                nd(PP + l, 6 + d) = d2f_dn(r[6 + d]);
                nd(PP + l, 9 + d) = d2f_up(r[9 + d]);
            }
            nd(PP + l, 12) = d2f_up(r[12]);
            nd(PP + l, 13) = d2f_dn(r[13]);
        });
        build_tree_up<Exec, MergePointNode>(node, nlev);
    }
};

// =============================================================================
// Decoupled Exact 0-ULP Spatial Tidal-Sampling Trees (`TidalTrees`):
//   Since tidal_sampling_dt(i, j) = max(min(k_i/m_j, k_j/m_i) r_s^3, max(f_i, f_j))
//     = min( max((k_j/m_i) r_s^3, max(f_i, f_j)),   // T_2: handled by compact k-classed tree T_tid (only k_j < 1e29!)
//            max((k_i/m_j) r_s^3, max(f_i, f_j)) )  // T_1: handled by mass-classed tree T_mass (only active sinks!)
//   Separating tidal_sampling_dt from the velocity-dependent PointTree (T.pos/T.vel):
//     1. Eliminates k_min poisoning of T.pos (where 10% binaries poisoned 90% single-star nodes)
//     2. Eliminates r2lo == 0 tidal pruning failure inside T.vel
//     3. Adds per-node f_min = min(kf_j) pruning on T_tid (pruning at r=0 whenever f_min >= mn!)
//     4. Separates 4-bit log2(k_j) classes in T_tid and 3-bit log2(m_j) classes in T_mass
//   Strict 0-ULP bitwise identity with O(N^2) DtK is preserved mathematically!
// =============================================================================
template <class Exec>
struct TidalTrees {
    using Mem = typename Exec::memory_space;
    // T_tid: compact spatial + 4-bit k-class tree over sources with K[j] < k_cut
    int j0 = 0, nj = 0;
    int n_tid = 0, P_tid = 1, nlev_tid = 0;
    double k_cut_built = 0.0;
    bool built = false;
    Kokkos::View<double*, Mem> tpx, tpy, tpz, tm, tk, tkf;
    Kokkos::View<int*, Mem> tidx, tsid;
    Kokkos::View<float**, Kokkos::LayoutRight, Mem> tnode;

    // T_mass: spatial + 3-bit mass-class tree over all nj sources (built lazily only when active sinks need T_1!)
    int n_m = 0, P_m = 1, nlev_m = 0;
    bool mass_built = false;
    Kokkos::View<double*, Mem> mpx, mpy, mpz, mm;
    Kokkos::View<int*, Mem> midx, msid;
    Kokkos::View<float**, Kokkos::LayoutRight, Mem> mnode;

    // Shared build & sink-compaction scratch
    Kokkos::View<uint64_t*, Mem> key, key_alt;
    Kokkos::View<int*, Mem> perm, perm_alt, src_list, act_sinks;
    Kokkos::View<unsigned char*, Mem> sort_tmp;

    void release() {
        tpx = tpy = tpz = tm = tk = tkf = Kokkos::View<double*, Mem>();
        mpx = mpy = mpz = mm = Kokkos::View<double*, Mem>();
        tidx = tsid = midx = msid = perm = perm_alt = src_list = act_sinks = Kokkos::View<int*, Mem>();
        tnode = Kokkos::View<float**, Kokkos::LayoutRight, Mem>();
        mnode = Kokkos::View<float**, Kokkos::LayoutRight, Mem>();
        key = key_alt = Kokkos::View<uint64_t*, Mem>();
        sort_tmp = Kokkos::View<unsigned char*, Mem>();
        n_tid = 0; P_tid = 1; nlev_tid = 0; n_m = 0; P_m = 1; nlev_m = 0; mass_built = false; built = false;
    }

    void invalidate() { built = false; mass_built = false; k_cut_built = 0.0; }

    void build_tid(int j0_, int nj_, const double* X, const double* Y, const double* Z, const double* M,
                   const int* SID, const double* K, const double* KF, double k_cut = 1e29,
                   ScratchArena* arena = nullptr) {
        j0 = j0_; nj = nj_; k_cut_built = k_cut; mass_built = false; built = true;
        n_tid = 0;
        if (!K || nj <= 0) return;
        arena_or_alloc_1d<Exec>(src_list, (size_t)nj, "tid_src", arena);
        auto sl = src_list;
        int nfound = 0;
        Kokkos::parallel_scan("dtt_tid_compact", Kokkos::RangePolicy<Exec>(0, nj),
            KOKKOS_LAMBDA(int q, int& upd, const bool final_pass) {
                const int j = j0_ + q;
                const int keep = (K[j] < k_cut) ? 1 : 0;
                if (final_pass && keep) sl(upd) = j;
                upd += keep;
            }, nfound);
        n_tid = nfound;
        if (n_tid <= 0) return;

        const int nleaf = (n_tid + LEAF - 1) / LEAF;
        P_tid = 1; nlev_tid = 0;
        while (P_tid < nleaf) { P_tid *= 2; nlev_tid++; }
        const size_t tpad = (size_t)(n_tid / 8);
        for (auto* v : {&tpx, &tpy, &tpz, &tm, &tk, &tkf}) arena_or_alloc_1d<Exec>(*v, (size_t)n_tid, "tid_pt", arena, tpad);
        arena_or_alloc_1d<Exec>(tidx, (size_t)n_tid, "tid_idx", arena, tpad);
        arena_or_alloc_1d<Exec>(tsid, (size_t)n_tid, "tid_sid", arena, tpad);
        arena_or_alloc_2d<Exec>(tnode, (size_t)(2 * P_tid), NB_TID, "tid_node", arena);
        const auto sort_mark = arena ? arena->mark() : ScratchArena::Mark{};
        arena_or_alloc_1d<Exec>(key, (size_t)n_tid, "tid_key", arena);
        arena_or_alloc_1d<Exec>(perm, (size_t)n_tid, "tid_perm", arena);

        double lo[3], hi[3], kmin_g = 1e300;
        Kokkos::parallel_reduce("dtt_tid_bbox", Kokkos::RangePolicy<Exec>(0, n_tid),
            KOKKOS_LAMBDA(int q, double& a0, double& a1, double& a2, double& b0, double& b1, double& b2, double& km) {
                const int j = sl(q);
                a0 = Kokkos::fmin(a0, X[j]); a1 = Kokkos::fmin(a1, Y[j]); a2 = Kokkos::fmin(a2, Z[j]);
                b0 = Kokkos::fmax(b0, X[j]); b1 = Kokkos::fmax(b1, Y[j]); b2 = Kokkos::fmax(b2, Z[j]);
                if (K[j] > 0.0) km = Kokkos::fmin(km, K[j]);
            }, Kokkos::Min<double>(lo[0]), Kokkos::Min<double>(lo[1]), Kokkos::Min<double>(lo[2]),
               Kokkos::Max<double>(hi[0]), Kokkos::Max<double>(hi[1]), Kokkos::Max<double>(hi[2]),
               Kokkos::Min<double>(kmin_g));
        const double inv_kmin = (kmin_g > 0.0 && kmin_g < 1e299) ? (1.0 / kmin_g) : 0.0;
        const double kmax = 1048575.0;   // 20-bit spatial Morton (60 bits) + 4-bit k_class
        double sc[3];
        for (int d = 0; d < 3; d++) sc[d] = hi[d] > lo[d] ? kmax / (hi[d] - lo[d]) : 0.0;
        const double l0 = lo[0], l1 = lo[1], l2 = lo[2], s0 = sc[0], s1 = sc[1], sz = sc[2];
        auto key_ = key; auto perm_ = perm;
        Kokkos::parallel_for("dtt_tid_keys", Kokkos::RangePolicy<Exec>(0, n_tid), KOKKOS_LAMBDA(int q) {
            const int j = sl(q);
            const uint64_t a = (uint64_t)Kokkos::fmin(kmax, (X[j] - l0) * s0);
            const uint64_t b = (uint64_t)Kokkos::fmin(kmax, (Y[j] - l1) * s1);
            const uint64_t c = (uint64_t)Kokkos::fmin(kmax, (Z[j] - l2) * sz);
            uint64_t kk = spread20(a) | (spread20(b) << 1) | (spread20(c) << 2);
            uint64_t cls = 0;
            if (inv_kmin > 0.0 && K[j] > 0.0) {
                const double ratio = K[j] * inv_kmin;
                for (double t = 4.0; cls < 15 && ratio >= t; t *= 4.0) cls++;
            }
            kk |= cls << 60;
            key_(q) = kk;
            perm_(q) = q;
        });
        sort_pairs_u64_i32<Exec>(n_tid, key, perm, key_alt, perm_alt, sort_tmp, arena);
        auto px_ = tpx, py_ = tpy, pz_ = tpz, m_ = tm, k_ = tk, kf_ = tkf;
        auto idx_ = tidx, sid_ = tsid, perm_s = perm;
        Kokkos::parallel_for("dtt_tid_gather", Kokkos::RangePolicy<Exec>(0, n_tid), KOKKOS_LAMBDA(int q) {
            const int j = sl(perm_s(q));
            idx_(q) = j;
            sid_(q) = SID ? SID[j] : -1;
            px_(q) = X[j]; py_(q) = Y[j]; pz_(q) = Z[j]; m_(q) = M[j]; k_(q) = K[j]; kf_(q) = KF[j];
        });
        if (arena) {
            key = key_alt = Kokkos::View<uint64_t*, Mem>();
            perm = perm_alt = Kokkos::View<int*, Mem>();
            sort_tmp = Kokkos::View<unsigned char*, Mem>();
            arena->rewind(sort_mark);
        }
        auto nd = tnode;
        const int nn = n_tid, PP = P_tid;
        Kokkos::parallel_for("dtt_tid_leaves", Kokkos::RangePolicy<Exec>(0, P_tid), KOKKOS_LAMBDA(int l) {
            const int k0 = l * LEAF;
            const int k1 = Kokkos::min(nn, (l + 1) * LEAF);
            if (k1 <= k0) {
                for (int d = 0; d < 3; d++) { nd(PP + l, d) = FLT_MAX; nd(PP + l, 3 + d) = -FLT_MAX; }
                nd(PP + l, 6) = -1.0f; nd(PP + l, 7) = FLT_MAX;
                return;
            }
            double r[NB_TID];
            for (int d = 0; d < 3; d++) { r[d] = 1e300; r[3 + d] = -1e300; }
            r[6] = 1e300; r[7] = 1e300;
            for (int q = k0; q < k1; q++) {
                r[0] = Kokkos::fmin(r[0], px_(q)); r[3] = Kokkos::fmax(r[3], px_(q));
                r[1] = Kokkos::fmin(r[1], py_(q)); r[4] = Kokkos::fmax(r[4], py_(q));
                r[2] = Kokkos::fmin(r[2], pz_(q)); r[5] = Kokkos::fmax(r[5], pz_(q));
                r[6] = Kokkos::fmin(r[6], k_(q));
                r[7] = Kokkos::fmin(r[7], kf_(q));
            }
            for (int d = 0; d < 3; d++) {
                nd(PP + l, d)     = d2f_dn(r[d]);
                nd(PP + l, 3 + d) = d2f_up(r[3 + d]);
            }
            nd(PP + l, 6) = d2f_dn(r[6]);
            nd(PP + l, 7) = d2f_dn(r[7]);
        });
        build_tree_up<Exec, MergeTidNode>(tnode, nlev_tid);
    }

    void ensure_mass_tree(const double* X, const double* Y, const double* Z, const double* M, const int* SID,
                          ScratchArena* arena = nullptr) {
        if (mass_built || nj <= 0) return;
        mass_built = true;
        n_m = nj;
        const int nleaf = (n_m + LEAF - 1) / LEAF;
        P_m = 1; nlev_m = 0;
        while (P_m < nleaf) { P_m *= 2; nlev_m++; }
        const size_t mpad = (size_t)(n_m / 8);
        for (auto* v : {&mpx, &mpy, &mpz, &mm}) arena_or_alloc_1d<Exec>(*v, (size_t)n_m, "tm_pt", arena, mpad);
        arena_or_alloc_1d<Exec>(midx, (size_t)n_m, "tm_idx", arena, mpad);
        arena_or_alloc_1d<Exec>(msid, (size_t)n_m, "tm_sid", arena, mpad);
        arena_or_alloc_2d<Exec>(mnode, (size_t)(2 * P_m), NB_MASS, "tm_node", arena);
        const auto sort_mark = arena ? arena->mark() : ScratchArena::Mark{};
        arena_or_alloc_1d<Exec>(key, (size_t)n_m, "tid_key", arena);
        arena_or_alloc_1d<Exec>(perm, (size_t)n_m, "tid_perm", arena);

        const int j0_ = j0;
        double lo[3], hi[3], mmin_g = 1e300;
        Kokkos::parallel_reduce("dtt_mass_bbox", Kokkos::RangePolicy<Exec>(0, n_m),
            KOKKOS_LAMBDA(int q, double& a0, double& a1, double& a2, double& b0, double& b1, double& b2, double& mm_) {
                const int j = j0_ + q;
                a0 = Kokkos::fmin(a0, X[j]); a1 = Kokkos::fmin(a1, Y[j]); a2 = Kokkos::fmin(a2, Z[j]);
                b0 = Kokkos::fmax(b0, X[j]); b1 = Kokkos::fmax(b1, Y[j]); b2 = Kokkos::fmax(b2, Z[j]);
                if (M[j] > 0.0) mm_ = Kokkos::fmin(mm_, M[j]);
            }, Kokkos::Min<double>(lo[0]), Kokkos::Min<double>(lo[1]), Kokkos::Min<double>(lo[2]),
               Kokkos::Max<double>(hi[0]), Kokkos::Max<double>(hi[1]), Kokkos::Max<double>(hi[2]),
               Kokkos::Min<double>(mmin_g));
        const double inv_mmin = (mmin_g > 0.0 && mmin_g < 1e299) ? (1.0 / mmin_g) : 0.0;
        const double kmax = 1048575.0;   // 20-bit spatial Morton (60 bits) + 3-bit mass class
        double sc[3];
        for (int d = 0; d < 3; d++) sc[d] = hi[d] > lo[d] ? kmax / (hi[d] - lo[d]) : 0.0;
        const double l0 = lo[0], l1 = lo[1], l2 = lo[2], s0 = sc[0], s1 = sc[1], sz = sc[2];
        auto key_ = key; auto perm_ = perm;
        Kokkos::parallel_for("dtt_mass_keys", Kokkos::RangePolicy<Exec>(0, n_m), KOKKOS_LAMBDA(int q) {
            const int j = j0_ + q;
            const uint64_t a = (uint64_t)Kokkos::fmin(kmax, (X[j] - l0) * s0);
            const uint64_t b = (uint64_t)Kokkos::fmin(kmax, (Y[j] - l1) * s1);
            const uint64_t c = (uint64_t)Kokkos::fmin(kmax, (Z[j] - l2) * sz);
            uint64_t kk = spread20(a) | (spread20(b) << 1) | (spread20(c) << 2);
            uint64_t cls = 0;
            if (inv_mmin > 0.0 && M[j] > 0.0) {
                const double ratio = M[j] * inv_mmin;
                for (double t = 2.0; cls < 7 && ratio >= t; t *= 2.0) cls++;
            }
            kk |= cls << 60;
            key_(q) = kk;
            perm_(q) = q;
        });
        sort_pairs_u64_i32<Exec>(n_m, key, perm, key_alt, perm_alt, sort_tmp, arena);
        auto px_ = mpx, py_ = mpy, pz_ = mpz, m_ = mm;
        auto idx_ = midx, sid_ = msid, perm_s = perm;
        Kokkos::parallel_for("dtt_mass_gather", Kokkos::RangePolicy<Exec>(0, n_m), KOKKOS_LAMBDA(int q) {
            const int j = j0_ + perm_s(q);
            idx_(q) = j;
            sid_(q) = SID ? SID[j] : -1;
            px_(q) = X[j]; py_(q) = Y[j]; pz_(q) = Z[j]; m_(q) = M[j];
        });
        if (arena) {
            key = key_alt = Kokkos::View<uint64_t*, Mem>();
            perm = perm_alt = Kokkos::View<int*, Mem>();
            sort_tmp = Kokkos::View<unsigned char*, Mem>();
            arena->rewind(sort_mark);
        }
        auto nd = mnode;
        const int nn = n_m, PP = P_m;
        Kokkos::parallel_for("dtt_mass_leaves", Kokkos::RangePolicy<Exec>(0, P_m), KOKKOS_LAMBDA(int l) {
            const int k0 = l * LEAF;
            const int k1 = Kokkos::min(nn, (l + 1) * LEAF);
            if (k1 <= k0) {
                for (int d = 0; d < 3; d++) { nd(PP + l, d) = FLT_MAX; nd(PP + l, 3 + d) = -FLT_MAX; }
                nd(PP + l, 6) = -1.0f;
                return;
            }
            double r[NB_MASS];
            for (int d = 0; d < 3; d++) { r[d] = 1e300; r[3 + d] = -1e300; }
            r[6] = -1e300;
            for (int q = k0; q < k1; q++) {
                r[0] = Kokkos::fmin(r[0], px_(q)); r[3] = Kokkos::fmax(r[3], px_(q));
                r[1] = Kokkos::fmin(r[1], py_(q)); r[4] = Kokkos::fmax(r[4], py_(q));
                r[2] = Kokkos::fmin(r[2], pz_(q)); r[5] = Kokkos::fmax(r[5], pz_(q));
                r[6] = Kokkos::fmax(r[6], m_(q));
            }
            for (int d = 0; d < 3; d++) {
                nd(PP + l, d)     = d2f_dn(r[d]);
                nd(PP + l, 3 + d) = d2f_up(r[3 + d]);
            }
            nd(PP + l, 6) = d2f_up(r[6]);
        });
        build_tree_up<Exec, MergeMassNode>(mnode, nlev_m);
    }
};

// Parameters of the time-step search (the DtK constants)
struct DtParams {
    double G, soft2, eta_ff, eta_fb;
    double vc_fac;   // V_c = min(sigma, vc_fac * 2 G m mn / R_c^2): split between the velocity and position searches
    const double* k = nullptr;    // tidal-sampling step of the sinks (PairVelocities::k, kf)
    const double* kf = nullptr;
};

// Minimum pair step of each sink i in [i0, i0 + ni) over the sources of the trees, written to dt(i). sid: subsystem
// ids (nullptr: no exclusion). X..CVZ, M: particle arrays accessible from Exec. Counts visited pairs into *npairs if set.
template <class Exec>
void min_pair_dt(const PointTree<Exec>& T, const PointTree<Exec>& V, int i0, int ni, const double* X, const double* Y,
                 const double* Z, const double* CVX, const double* CVY, const double* CVZ, const double* M, const int* sid,
                 double* dt, const DtParams& prm, long long* npairs = nullptr, long long* npairsB = nullptr,
                 TidalTrees<Exec>* tid_opt = nullptr, ScratchArena* arena = nullptr) {
    if (ni <= 0) return;
    auto tn = T.node; auto tpx = T.px, tpy = T.py, tpz = T.pz, tvx = T.vx, tvy = T.vy, tvz = T.vz, tm = T.m;
    auto tidx = T.idx, tsid_v = T.sid;
    const double* K = prm.k;
    const double* KF = prm.kf;
    auto vn = V.node; auto vpx = V.px, vpy = V.py, vpz = V.pz, vvx = V.vx, vvy = V.vy, vvz = V.vz, vm = V.m;
    auto vidx = V.idx, vsid_v = V.sid;
    const int TP = T.P, VP = V.P, Tn = T.n, Vn = V.n;
    const bool same = i0 == T.j0 && ni == T.n;
    const bool use_tsid = T.has_sid && sid != nullptr;
    const bool use_vsid = V.has_sid && sid != nullptr;
    const double G = prm.G, soft2 = prm.soft2, eff = prm.eta_ff, efb = prm.eta_fb, vcf = prm.vc_fac;
    const double vmx = T.vmean[0], vmy = T.vmean[1], vmz = T.vmean[2], vsig = T.vsig;
    const double tiny_k_thr = (G > 0.0) ? (4.0 * eff * eff / (G * 1e29) * 2.0) : 1e30;
    long long cnt = 0, cntB = 0;
    int any_tiny_mn = 0;
    using TreeSched = std::conditional_t<std::is_same_v<Exec, Kokkos::DefaultHostExecutionSpace>,
                                         Kokkos::Schedule<Kokkos::Dynamic>, Kokkos::Schedule<Kokkos::Static>>;

    // Phase 1: Pure pair_dt branch-and-bound search over T.pos & T.vel (unpoisoned by tidal k_min!)
    // Uses sorted sid, FP32 leaf pre-reject (pair_dt_reject_f32), and test-before-push direct-descent with stack_lb.
    Kokkos::parallel_reduce("dtt_min_dt", Kokkos::RangePolicy<Exec, TreeSched>(0, ni),
        KOKKOS_LAMBDA(int ii, long long& npair, long long& npairB, int& tiny_cnt) {
        const int i = same ? tidx(ii) : i0 + ii;   // sinks in Morton order when they are the sources (coherent walks)
        const double xi = X[i], yi = Y[i], zi = Z[i], ui = CVX[i], vi = CVY[i], wi = CVZ[i], mi = M[i];
        const int si = sid ? sid[i] : -1;
        const double ki = K ? K[i] : 1e30, fi = K ? KF[i] : 0.0;
        const float mi_f = (float)mi;
        const float Gf = (float)G, soft2_f = d2f_dn(soft2), eff_f = (float)eff, efb_f = (float)efb;
        double mn = 1e30;
        float cur3 = 1e30f * N2_DT_REJECT_MARGIN_F;

        auto eval_pair = [&](const double* __restrict__ qx, const double* __restrict__ qy, const double* __restrict__ qz,
                             const double* __restrict__ qu, const double* __restrict__ qv, const double* __restrict__ qw,
                             const double* __restrict__ qm, const int* __restrict__ qi, const int* __restrict__ qsid,
                             bool has_qsid, int k0, int k1, bool also_tidal) {
            for (int k = k0; k < k1; k++) {
                const int j = qi[k];
                const int sj = sid ? (has_qsid ? qsid[k] : sid[j]) : -1;
                if (!pair_weight(i, j, si, sj)) continue;
                const double dx = qx[k] - xi, dy = qy[k] - yi, dz = qz[k] - zi;
                const double dvx = qu[k] - ui, dvy = qv[k] - vi, dvz = qw[k] - wi;
                const double r2s = dx * dx + dy * dy + dz * dz + soft2;
                const double mj = qm[k];
                bool rp = false;
#ifdef N2_DT_F32
                {
                    const float r2f = (float)r2s, irf = rsqrt_f32_normal(r2f);
                    rp = pair_dt_reject_f32(cur3, r2f, irf, dvx * dvx + dvy * dvy + dvz * dvz,
                                            dx * dvx + dy * dvy + dz * dvz, Gf * (mi_f + (float)mj), eff_f, efb_f);
                }
#endif
                if (!rp) {
                    const double ir = fast_rsqrt(r2s);
                    const double t = pair_dt_below(mn, r2s, ir, dx, dy, dz, dvx, dvy, dvz, G, mi + mj, eff, efb);
                    if (t < mn) {
                        mn = t;
                        cur3 = (float)mn * N2_DT_REJECT_MARGIN_F;
                    }
                }
                if (also_tidal && K) {
                    const double tt = tidal_sampling_dt(ki, K[j], mi, mj, r2s, fi, KF[j]);
                    if (tt < mn) {
                        mn = tt;
                        cur3 = (float)mn * N2_DT_REJECT_MARGIN_F;
                    }
                }
            }
            npair += k1 - k0;
        };

        const float px_lo[3] = {d2f_dn(xi), d2f_dn(yi), d2f_dn(zi)};
        const float px_hi[3] = {d2f_up(xi), d2f_up(yi), d2f_up(zi)};
        const float pv_lo[3] = {d2f_dn(ui), d2f_dn(vi), d2f_dn(wi)};
        const float pv_hi[3] = {d2f_up(ui), d2f_up(vi), d2f_up(wi)};
        const float mi_dn = d2f_dn(mi), mi_up = d2f_up(mi);
        const float* __restrict__ tn_p = tn.data();
        const float* __restrict__ vn_p = vn.data();

        // 1. Nearest spatial leaf in T.pos (top_cls=0, ~88% of stars): gives cluster-scale mn for V_c without
        //    binary-scale mn collapsing rc and inflating V_c into V.vel!
        int c = 1;
        while (c < TP) {
            const float* cL = tn_p + (size_t)(2 * c) * NB;
            const float* cR = tn_p + (size_t)(2 * c + 1) * NB;
            const float a2 = box_dmin2_f32(cL, cL + 3, px_lo, px_hi);
            const float b2 = box_dmin2_f32(cR, cR + 3, px_lo, px_hi);
            c = (b2 < a2) ? 2 * c + 1 : 2 * c;
        }
        const int leaf0 = c;
        {
            const int l = leaf0 - TP;
            eval_pair(tpx.data(), tpy.data(), tpz.data(), tvx.data(), tvy.data(), tvz.data(), tm.data(),
                      tidx.data(), tsid_v.data(), use_tsid, l * LEAF, Kokkos::min(Tn, (l + 1) * LEAF), K != nullptr);
        }

        // 2. V_c split between velocity tree and position tree:
        //    Clamp V_c to [0.05*vsig, 0.35*vsig] (strict 0-ULP exact for any V_c >= 0):
        //      - floor prevents halo/large-mn outlier sinks from collapsing V_c -> 0 and stalling T.pos via h_lo ~ V_c
        //      - cap prevents tight-binary/small-mn sinks from inflating V_c -> vsig and flooding V.vel
        const double ux = ui - vmx, uy = vi - vmy, uz = wi - vmz;
        const double vtyp = Kokkos::sqrt(ux * ux + uy * uy + uz * uz) + 2.0 * vsig;
        double Vc = 0.35 * vsig;
        if (mn < 1e29 && vtyp > 0.0) {
            const double rc = mn * (2.0 + efb) * vtyp / efb;
            Vc = Kokkos::fmin(Vc, vcf * 2.0 * G * (mi + (double)tn_p[NB + 12]) * mn / (rc * rc));
        }
        Vc = Kokkos::fmax(Vc, 0.05 * vsig);
        const float Vc_f = d2f_dn(Vc);
        const float VcB_f = d2f_up(Vc * (1.0 + 1e-5));

        // Now tighten mn with own leaf (if distinct from leaf0) before descending V.vel and T.pos
        const int leaf1 = same ? (TP + ii / LEAF) : leaf0;
        if (leaf1 != leaf0) {
            const int l = leaf1 - TP;
            eval_pair(tpx.data(), tpy.data(), tpz.data(), tvx.data(), tvy.data(), tvz.data(), tm.data(),
                      tidx.data(), tsid_v.data(), use_tsid, l * LEAF, Kokkos::min(Tn, (l + 1) * LEAF), K != nullptr);
        }
        int stack[STACK];
        float stack_lb[STACK];

        // 3. Velocity tree: members with |dv| < V_c (test-before-push + direct-descent)
        if (Vc > 0.0 && Vn > 0) {
            auto lb_vel = [&](const float* nd) -> float {
                if (nd[12] < 0.0f) return FLT_MAX;
                float v2lo, v2hi, r2lo, r2hi;
                box_dist2_f32(nd + 6, nd + 9, pv_lo, pv_hi, v2lo, v2hi);
                const float vlo = (v2lo > 1e-36f) ? (v2lo * rsqrt_f32_normal(v2lo)) : 0.0f;
                if (!(vlo < VcB_f)) return FLT_MAX;
                box_dist2_f32(nd, nd + 3, px_lo, px_hi, r2lo, r2hi);
                const float vhi_raw = (v2hi > 1e-36f) ? (v2hi * rsqrt_f32_normal(v2hi)) : Kokkos::sqrt(v2hi);
                const float mlo = mi_dn + nd[13];
                const float mhi = (mi_up + nd[12]) * (1.0f + 1e-6f);
                return dt_lower_bound_f32(r2lo, r2hi, soft2_f, mlo, mhi, vlo, Kokkos::fmin(vhi_raw, VcB_f), Gf, eff_f, efb_f);
            };
            int sp = 0;
            int c2 = ((double)lb_vel(vn_p + (size_t)1 * NB) < mn) ? 1 : 0;
            while (c2 > 0) {
                if (c2 >= VP) {
                    const int l = c2 - VP;
                    const int k0 = l * LEAF, k1 = Kokkos::min(Vn, (l + 1) * LEAF);
                    eval_pair(vpx.data(), vpy.data(), vpz.data(), vvx.data(), vvy.data(), vvz.data(), vm.data(),
                              vidx.data(), vsid_v.data(), use_vsid, k0, k1, false);
                    npairB += k1 - k0;
                    c2 = 0;
                    while (sp > 0) {
                        --sp;
                        if ((double)stack_lb[sp] < mn) { c2 = stack[sp]; break; }
                    }
                    continue;
                }
                const int cL = 2 * c2, cR = cL + 1;
                const float lbL = lb_vel(vn_p + (size_t)cL * NB);
                const float lbR = lb_vel(vn_p + (size_t)cR * NB);
                const bool okL = (double)lbL < mn;
                const bool okR = (double)lbR < mn;
                if (okL && okR) {
                    if (sp >= STACK) Kokkos::abort("dt_tree: stack overflow");
                    if (lbL <= lbR) { stack[sp] = cR; stack_lb[sp] = lbR; sp++; c2 = cL; }
                    else            { stack[sp] = cL; stack_lb[sp] = lbL; sp++; c2 = cR; }
                } else if (okL) {
                    c2 = cL;
                } else if (okR) {
                    c2 = cR;
                } else {
                    c2 = 0;
                    while (sp > 0) {
                        --sp;
                        if ((double)stack_lb[sp] < mn) { c2 = stack[sp]; break; }
                    }
                }
            }
        }

        // 4. Position tree: members with |dv| >= V_c, nearer child first (test-before-push + direct-descent)
        {
            auto lb_pos = [&](const float* nd, float& out_r2lo) -> float {
                if (nd[12] < 0.0f) { out_r2lo = FLT_MAX; return FLT_MAX; }
                float v2lo, v2hi, r2lo, r2hi;
                box_dist2_f32(nd, nd + 3, px_lo, px_hi, r2lo, r2hi);
                out_r2lo = r2lo;
                box_dist2_f32(nd + 6, nd + 9, pv_lo, pv_hi, v2lo, v2hi);
                const float vlo_raw = (v2lo > 1e-36f) ? (v2lo * rsqrt_f32_normal(v2lo)) : 0.0f;
                const float vlo = Kokkos::fmax(vlo_raw, Vc_f);
                const float vhi = (v2hi > 1e-36f) ? (v2hi * rsqrt_f32_normal(v2hi)) : Kokkos::sqrt(v2hi);
                if (vlo > vhi) return FLT_MAX;
                const float mlo = mi_dn + nd[13];
                const float mhi = (mi_up + nd[12]) * (1.0f + 1e-6f);
                return dt_lower_bound_f32(r2lo, r2hi, soft2_f, mlo, mhi, vlo, vhi, Gf, eff_f, efb_f);
            };
            int sp = 0;
            float r_root;
            int c2 = (1 != leaf0 && 1 != leaf1 && (double)lb_pos(tn_p + (size_t)1 * NB, r_root) < mn) ? 1 : 0;
            while (c2 > 0) {
                if (c2 >= TP) {
                    const int l = c2 - TP;
                    eval_pair(tpx.data(), tpy.data(), tpz.data(), tvx.data(), tvy.data(), tvz.data(), tm.data(),
                              tidx.data(), tsid_v.data(), use_tsid, l * LEAF, Kokkos::min(Tn, (l + 1) * LEAF), false);
                    c2 = 0;
                    while (sp > 0) {
                        --sp;
                        if ((double)stack_lb[sp] < mn) { c2 = stack[sp]; break; }
                    }
                    continue;
                }
                const int cL = 2 * c2, cR = cL + 1;
                float rL = FLT_MAX, rR = FLT_MAX;
                const float lbL = (cL == leaf0 || cL == leaf1) ? FLT_MAX : lb_pos(tn_p + (size_t)cL * NB, rL);
                const float lbR = (cR == leaf0 || cR == leaf1) ? FLT_MAX : lb_pos(tn_p + (size_t)cR * NB, rR);
                const bool okL = (double)lbL < mn;
                const bool okR = (double)lbR < mn;
                if (okL && okR) {
                    if (sp >= STACK) Kokkos::abort("dt_tree: stack overflow");
                    if (rL < rR || (rL == rR && lbL <= lbR)) { stack[sp] = cR; stack_lb[sp] = lbR; sp++; c2 = cL; }
                    else                                     { stack[sp] = cL; stack_lb[sp] = lbL; sp++; c2 = cR; }
                } else if (okL) {
                    c2 = cL;
                } else if (okR) {
                    c2 = cR;
                } else {
                    c2 = 0;
                    while (sp > 0) {
                        --sp;
                        if ((double)stack_lb[sp] < mn) { c2 = stack[sp]; break; }
                    }
                }
            }
        }
        dt[i] = mn;
        if (K && mn < tiny_k_thr) tiny_cnt += 1;
    }, cnt, cntB, any_tiny_mn);

    // Phase 2: Exact decoupled 0-ULP spatial tidal-sampling step (ONLY when K != nullptr)
    if (K) {
        TidalTrees<Exec> local_tid;
        TidalTrees<Exec>* TT = tid_opt ? tid_opt : &local_tid;
        const double req_k_cut = (any_tiny_mn > 0) ? 1e300 : 1e29;
        if (!TT->built || TT->j0 != T.j0 || TT->nj != T.n || TT->k_cut_built < req_k_cut) {
            TT->build_tid(T.j0, T.n, X, Y, Z, M, sid, K, KF, req_k_cut, arena);
        }

        // 2A: Compact k-classed tree T_tid (handles T_2 = max((k_j/m_i) r_s^3, max(f_i, f_j)))
        if (TT->n_tid > 0) {
            auto tnd = TT->tnode;
            auto qpx = TT->tpx, qpy = TT->tpy, qpz = TT->tpz, qm = TT->tm, qk = TT->tk, qkf = TT->tkf;
            auto qidx = TT->tidx, qsid = TT->tsid;
            const int PT = TT->P_tid, NT = TT->n_tid;
            long long cnt_t2 = 0;
            Kokkos::parallel_reduce("dtt_tidal_tid", Kokkos::RangePolicy<Exec, TreeSched>(0, ni),
                KOKKOS_LAMBDA(int ii, long long& npair) {
                const int i = same ? tidx(ii) : i0 + ii;
                double mn = dt[i];
                const double fi = KF[i];
                if (fi >= mn) return;
                const double xi = X[i], yi = Y[i], zi = Z[i], mi = M[i], ki = K[i];
                const int si = sid ? sid[i] : -1;
                const float px_lo[3] = {d2f_dn(xi), d2f_dn(yi), d2f_dn(zi)};
                const float px_hi[3] = {d2f_up(xi), d2f_up(yi), d2f_up(zi)};
                const float mi_up = d2f_up(mi), fi_dn = d2f_dn(fi), soft2_f = d2f_dn(soft2);
                const float ki_f = (float)ki, rmi_f = 1.0f / (float)mi;
                float curt = (float)mn * (1.0f + 4e-5f);
                const float* __restrict__ nd_p = tnd.data();
                const double* __restrict__ qpx_p = qpx.data(), * __restrict__ qpy_p = qpy.data(), * __restrict__ qpz_p = qpz.data();
                const double* __restrict__ qm_p = qm.data(), * __restrict__ qk_p = qk.data(), * __restrict__ qkf_p = qkf.data();
                const int* __restrict__ qidx_p = qidx.data(), * __restrict__ qsid_p = qsid.data();

                auto lb_tid = [&](const float* nd, float& out_r2lo) -> float {
                    if (nd[6] < 0.0f) { out_r2lo = FLT_MAX; return FLT_MAX; }
                    const float ffloor = Kokkos::fmax(fi_dn, nd[7]);
                    if ((double)ffloor >= mn) { out_r2lo = FLT_MAX; return FLT_MAX; }
                    const float r2lo = box_dmin2_f32(nd, nd + 3, px_lo, px_hi) * (1.0f - 1e-5f);
                    out_r2lo = r2lo;
                    const float r2 = r2lo + soft2_f;
                    if (!(r2 > 1e-34f)) return ffloor;
                    const float r3 = r2 * (r2 * rsqrt_f32_normal(r2));
                    return Kokkos::fmax((1.0f - 1e-4f) * (nd[6] / mi_up) * r3, ffloor);
                };

                int stack[STACK];
                float stack_lb[STACK];
                int sp = 0;
                float r_root;
                int c2 = ((double)lb_tid(nd_p + (size_t)1 * NB_TID, r_root) < mn) ? 1 : 0;
                while (c2 > 0) {
                    if (c2 >= PT) {
                        const int l = c2 - PT;
                        const int k0 = l * LEAF, k1 = Kokkos::min(NT, (l + 1) * LEAF);
                        for (int k = k0; k < k1; k++) {
                            const int j = qidx_p[k];
                            if (!pair_weight(i, j, si, sid ? qsid_p[k] : -1)) continue;
                            const double dx = qpx_p[k] - xi, dy = qpy_p[k] - yi, dz = qpz_p[k] - zi;
                            const double r2s = dx * dx + dy * dy + dz * dz + soft2;
                            const double mj = qm_p[k], kj = qk_p[k];
                            bool rt = false;
#ifdef N2_DT_F32
                            {
                                const float r2f = (float)r2s, irf = rsqrt_f32_normal(r2f);
                                rt = tidal_dt_reject_f32(curt, r2f, r2f * irf, ki_f, 1.0f / (float)mj, (float)kj, rmi_f);
                            }
#endif
                            if (!rt) {
                                const double t = tidal_sampling_dt(ki, kj, mi, mj, r2s, fi, qkf_p[k]);
                                if (t < mn) {
                                    mn = t;
                                    curt = (float)mn * (1.0f + 4e-5f);
                                }
                            }
                        }
                        npair += k1 - k0;
                        c2 = 0;
                        while (sp > 0) {
                            --sp;
                            if ((double)stack_lb[sp] < mn) { c2 = stack[sp]; break; }
                        }
                        continue;
                    }
                    const int cL = 2 * c2, cR = cL + 1;
                    float rL = FLT_MAX, rR = FLT_MAX;
                    const float lbL = lb_tid(nd_p + (size_t)cL * NB_TID, rL);
                    const float lbR = lb_tid(nd_p + (size_t)cR * NB_TID, rR);
                    const bool okL = (double)lbL < mn;
                    const bool okR = (double)lbR < mn;
                    if (okL && okR) {
                        if (sp >= STACK) Kokkos::abort("dt_tree: stack overflow");
                        if (rL <= rR) { stack[sp] = cR; stack_lb[sp] = lbR; sp++; c2 = cL; }
                        else          { stack[sp] = cL; stack_lb[sp] = lbL; sp++; c2 = cR; }
                    } else if (okL) {
                        c2 = cL;
                    } else if (okR) {
                        c2 = cR;
                    } else {
                        c2 = 0;
                        while (sp > 0) {
                            --sp;
                            if ((double)stack_lb[sp] < mn) { c2 = stack[sp]; break; }
                        }
                    }
                }
                dt[i] = mn;
            }, cnt_t2);
            cnt += cnt_t2;
        }

        // 2B: Mass-classed spatial tree T_mass (handles T_1 = max((k_i/m_j) r_s^3, max(f_i, f_j)))
        // Only sinks with fi < mn AND mn < 4 * eta_ff^2 / (G * k_i) can ever lower mn via T_1 (exact theorem!).
        arena_or_alloc_1d<Exec>(TT->act_sinks, (size_t)ni, "tid_act", arena);
        auto acts = TT->act_sinks;
        const double four_eff2 = 4.0 * eff * eff * (1.0 + 1e-6);
        int n_act = 0;
        Kokkos::parallel_scan("dtt_tidal_act", Kokkos::RangePolicy<Exec>(0, ni),
            KOKKOS_LAMBDA(int ii, int& upd, const bool final_pass) {
                const int i = same ? tidx(ii) : i0 + ii;
                const double mn = dt[i];
                const double ki = K[i], fi = KF[i];
                const bool need = (fi < mn) && ((ki <= 0.0 || G <= 0.0) ? true : (mn < four_eff2 / (G * ki)));
                if (final_pass && need) acts(upd) = i;
                upd += need ? 1 : 0;
            }, n_act);
        if (n_act > 0) {
            TT->ensure_mass_tree(X, Y, Z, M, sid, arena);
            auto mnd = TT->mnode;
            auto qpx = TT->mpx, qpy = TT->mpy, qpz = TT->mpz, qm = TT->mm;
            auto qidx = TT->midx, qsid = TT->msid;
            const int PM = TT->P_m, NM = TT->n_m;
            long long cnt_t1 = 0;
            Kokkos::parallel_reduce("dtt_tidal_mass", Kokkos::RangePolicy<Exec, TreeSched>(0, n_act),
                KOKKOS_LAMBDA(int a, long long& npair) {
                const int i = acts(a);
                double mn = dt[i];
                const double fi = KF[i];
                if (fi >= mn) return;
                const double xi = X[i], yi = Y[i], zi = Z[i], mi = M[i], ki = K[i];
                const int si = sid ? sid[i] : -1;
                const float px_lo[3] = {d2f_dn(xi), d2f_dn(yi), d2f_dn(zi)};
                const float px_hi[3] = {d2f_up(xi), d2f_up(yi), d2f_up(zi)};
                const float ki_dn = d2f_dn(ki), fi_dn = d2f_dn(fi), soft2_f = d2f_dn(soft2);
                const float ki_f = (float)ki;
                float curt = (float)mn * (1.0f + 4e-5f);
                const float* __restrict__ nd_p = mnd.data();
                const double* __restrict__ qpx_p = qpx.data(), * __restrict__ qpy_p = qpy.data(), * __restrict__ qpz_p = qpz.data();
                const double* __restrict__ qm_p = qm.data();
                const int* __restrict__ qidx_p = qidx.data(), * __restrict__ qsid_p = qsid.data();

                auto lb_mass = [&](const float* nd, float& out_r2lo) -> float {
                    if (nd[6] <= 0.0f) { out_r2lo = FLT_MAX; return FLT_MAX; }
                    const float r2lo = box_dmin2_f32(nd, nd + 3, px_lo, px_hi) * (1.0f - 1e-5f);
                    out_r2lo = r2lo;
                    const float r2 = r2lo + soft2_f;
                    if (!(r2 > 1e-34f)) return fi_dn;
                    const float r3 = r2 * (r2 * rsqrt_f32_normal(r2));
                    return Kokkos::fmax((1.0f - 1e-4f) * (ki_dn / nd[6]) * r3, fi_dn);
                };

                int stack[STACK];
                float stack_lb[STACK];
                int sp = 0;
                float r_root;
                int c2 = ((double)lb_mass(nd_p + (size_t)1 * NB_MASS, r_root) < mn) ? 1 : 0;
                while (c2 > 0) {
                    if (c2 >= PM) {
                        const int l = c2 - PM;
                        const int k0 = l * LEAF, k1 = Kokkos::min(NM, (l + 1) * LEAF);
                        for (int k = k0; k < k1; k++) {
                            const int j = qidx_p[k];
                            if (!pair_weight(i, j, si, sid ? qsid_p[k] : -1)) continue;
                            const double dx = qpx_p[k] - xi, dy = qpy_p[k] - yi, dz = qpz_p[k] - zi;
                            const double r2s = dx * dx + dy * dy + dz * dz + soft2;
                            const double mj = qm_p[k];
                            bool rt = false;
#ifdef N2_DT_F32
                            {
                                const float r2f = (float)r2s;
                                if (r2f >= 1e-30f) {
                                    const float rf = r2f * rsqrt_f32_normal(r2f);
                                    rt = ((ki_f * (1.0f / (float)mj)) * r2f * rf * (1.0f - 4e-5f) >= curt);
                                }
                            }
#endif
                            if (!rt) {
                                const double t = tidal_sampling_dt(ki, K[j], mi, mj, r2s, fi, KF[j]);
                                if (t < mn) {
                                    mn = t;
                                    curt = (float)mn * (1.0f + 4e-5f);
                                }
                            }
                        }
                        npair += k1 - k0;
                        c2 = 0;
                        while (sp > 0) {
                            --sp;
                            if ((double)stack_lb[sp] < mn) { c2 = stack[sp]; break; }
                        }
                        continue;
                    }
                    const int cL = 2 * c2, cR = cL + 1;
                    float rL = FLT_MAX, rR = FLT_MAX;
                    const float lbL = lb_mass(nd_p + (size_t)cL * NB_MASS, rL);
                    const float lbR = lb_mass(nd_p + (size_t)cR * NB_MASS, rR);
                    const bool okL = (double)lbL < mn;
                    const bool okR = (double)lbR < mn;
                    if (okL && okR) {
                        if (sp >= STACK) Kokkos::abort("dt_tree: stack overflow");
                        if (rL <= rR) { stack[sp] = cR; stack_lb[sp] = lbR; sp++; c2 = cL; }
                        else          { stack[sp] = cL; stack_lb[sp] = lbL; sp++; c2 = cR; }
                    } else if (okL) {
                        c2 = cL;
                    } else if (okR) {
                        c2 = cR;
                    } else {
                        c2 = 0;
                        while (sp > 0) {
                            --sp;
                            if ((double)stack_lb[sp] < mn) { c2 = stack[sp]; break; }
                        }
                    }
                }
                dt[i] = mn;
            }, cnt_t1);
            cnt += cnt_t1;
        }
    }

    if (npairs) *npairs += cnt;
    if (npairsB) *npairsB += cntB;
}

// Emit candidate fast pairs (min(i,j), max(i,j)) among [i0, i0 + ni) whose pair time step against sink i is
// < pivot OR <= dmin[i] (matching EdgeK in n2_kernels.h; directed sinks i and j together cover t <= dmin[j] by
// symmetry; duplicates are harmless to union-find and deduplicated in CSR construction). Reuses already-built T, V.
template <class Exec>
void fast_pair_edges(const PointTree<Exec>& T, const PointTree<Exec>& V, int i0, int ni, const double* X, const double* Y,
                     const double* Z, const double* CVX, const double* CVY, const double* CVZ, const double* M,
                     const int* sid, const double* dmin, double pivot, int* ei, int* ej, int* cnt_out, int max_edges,
                     const DtParams& prm, TidalTrees<Exec>* tid_opt = nullptr, ScratchArena* arena = nullptr) {
    if (ni <= 0) return;
    auto tn = T.node; auto tpx = T.px, tpy = T.py, tpz = T.pz, tvx = T.vx, tvy = T.vy, tvz = T.vz, tm = T.m;
    auto tidx = T.idx, tsid_v = T.sid;
    const double* K = prm.k;
    const double* KF = prm.kf;
    auto vn = V.node; auto vpx = V.px, vpy = V.py, vpz = V.pz, vvx = V.vx, vvy = V.vy, vvz = V.vz, vm = V.m;
    auto vidx = V.idx, vsid_v = V.sid;
    const int TP = T.P, VP = V.P, Tn = T.n, Vn = V.n;
    const bool same = i0 == T.j0 && ni == T.n;
    const bool use_tsid = T.has_sid && sid != nullptr;
    const bool use_vsid = V.has_sid && sid != nullptr;
    const double G = prm.G, soft2 = prm.soft2, eff = prm.eta_ff, efb = prm.eta_fb, vcf = prm.vc_fac;
    const double vmx = T.vmean[0], vmy = T.vmean[1], vmz = T.vmean[2], vsig = T.vsig;
    using TreeSched = std::conditional_t<std::is_same_v<Exec, Kokkos::DefaultHostExecutionSpace>,
                                         Kokkos::Schedule<Kokkos::Dynamic>, Kokkos::Schedule<Kokkos::Static>>;

    // Phase 1: Pure pair_dt edge search over T.pos & T.vel (unpoisoned by tidal k_min!)
    Kokkos::parallel_for("dtt_fast_edges", Kokkos::RangePolicy<Exec, TreeSched>(0, ni),
        KOKKOS_LAMBDA(int ii) {
        const int i = same ? tidx(ii) : i0 + ii;
        const double xi = X[i], yi = Y[i], zi = Z[i], ui = CVX[i], vi = CVY[i], wi = CVZ[i], mi = M[i];
        const int si = sid ? sid[i] : -1;
        const double ki = K ? K[i] : 1e30, fi = K ? KF[i] : 0.0;
        const double dmi = dmin[i];
        const double thr = Kokkos::fmax(pivot, dmi < 1e29 ? dmi * (1.0 + 1e-12) : 0.0);
        if (thr <= 0.0) return;

        auto eval_leaf = [&](const double* __restrict__ qx, const double* __restrict__ qy, const double* __restrict__ qz,
                             const double* __restrict__ qu, const double* __restrict__ qv, const double* __restrict__ qw,
                             const double* __restrict__ qm, const int* __restrict__ qi, const int* __restrict__ qsid,
                             bool has_qsid, int k0, int k1) {
            for (int k = k0; k < k1; k++) {
                const int j = qi[k];
                if (j == i) continue;
                const int sj = sid ? (has_qsid ? qsid[k] : sid[j]) : -1;
                if (si >= 0 && sj == si) continue;   // subsystem internal edges are added deterministically in O(N)
                const double dx = qx[k] - xi, dy = qy[k] - yi, dz = qz[k] - zi;
                const double r2s = dx * dx + dy * dy + dz * dz + soft2;
                const double ir = fast_rsqrt(r2s);
                double t = pair_dt(r2s, ir, dx, dy, dz, qu[k] - ui, qv[k] - vi, qw[k] - wi, G, mi + qm[k], eff, efb);
                if (K) t = Kokkos::fmin(t, tidal_sampling_dt(ki, K[j], mi, qm[k], r2s, fi, KF[j]));
                const double dmj = dmin[j];
                const bool is_edge = (t < pivot) || (t <= dmi) || (t <= dmj);
                if (!is_edge) continue;
                if (i < j) {
                    const int slot = Kokkos::atomic_fetch_add(cnt_out, 1);
                    if (slot < max_edges) { ei[slot] = i; ej[slot] = j; }
                } else {
                    const double thr_j = Kokkos::fmax(pivot, dmj < 1e29 ? dmj * (1.0 + 1e-12) : 0.0);
                    if (t > thr_j) {
                        const int slot = Kokkos::atomic_fetch_add(cnt_out, 1);
                        if (slot < max_edges) { ei[slot] = j; ej[slot] = i; }
                    }
                }
            }
        };

        const float px_lo[3] = {d2f_dn(xi), d2f_dn(yi), d2f_dn(zi)};
        const float px_hi[3] = {d2f_up(xi), d2f_up(yi), d2f_up(zi)};
        const float pv_lo[3] = {d2f_dn(ui), d2f_dn(vi), d2f_dn(wi)};
        const float pv_hi[3] = {d2f_up(ui), d2f_up(vi), d2f_up(wi)};
        const float mi_dn = d2f_dn(mi), mi_up = d2f_up(mi);
        const float Gf = (float)G, soft2_f = d2f_dn(soft2), eff_f = (float)eff, efb_f = (float)efb;
        const float* __restrict__ tn_p = tn.data();
        const float* __restrict__ vn_p = vn.data();

        const double ux = ui - vmx, uy = vi - vmy, uz = wi - vmz;
        const double vtyp = Kokkos::sqrt(ux * ux + uy * uy + uz * uz) + 2.0 * vsig;
        double Vc = vsig;
        if (thr < 1e29 && vtyp > 0.0) {
            const double rc = thr * (2.0 + efb) * vtyp / efb;
            if (rc > 0.0) Vc = Kokkos::fmin(Vc, vcf * 2.0 * G * (mi + (double)tn_p[NB + 12]) * thr / (rc * rc));
        }
        const float Vc_f = d2f_dn(Vc);
        const float VcB_f = d2f_up(Vc * (1.0 + 1e-5));
        int stack[STACK];
        if (Vc > 0.0 && Vn > 0) {
            int sp = 0;
            stack[sp++] = 1;
            while (sp > 0) {
                const int c2 = stack[--sp];
                const float* nd = vn_p + (size_t)c2 * NB;
                if (nd[12] < 0.0f) continue;
                float v2lo, v2hi, r2lo, r2hi;
                box_dist2_f32(nd + 6, nd + 9, pv_lo, pv_hi, v2lo, v2hi);
                const float vlo = (v2lo > 1e-36f) ? (v2lo * rsqrt_f32_normal(v2lo)) : 0.0f;
                if (!(vlo < VcB_f)) continue;
                box_dist2_f32(nd, nd + 3, px_lo, px_hi, r2lo, r2hi);
                const float vhi_raw = (v2hi > 1e-36f) ? (v2hi * rsqrt_f32_normal(v2hi)) : Kokkos::sqrt(v2hi);
                const float mlo = mi_dn + nd[13];
                const float mhi = (mi_up + nd[12]) * (1.0f + 1e-6f);
                const float lb = dt_lower_bound_f32(r2lo, r2hi, soft2_f, mlo, mhi, vlo, Kokkos::fmin(vhi_raw, VcB_f), Gf, eff_f, efb_f);
                if ((double)lb > thr) continue;
                if (c2 >= VP) {
                    const int l = c2 - VP;
                    eval_leaf(vpx.data(), vpy.data(), vpz.data(), vvx.data(), vvy.data(), vvz.data(), vm.data(),
                              vidx.data(), vsid_v.data(), use_vsid, l * LEAF, Kokkos::min(Vn, (l + 1) * LEAF));
                } else if (sp + 2 <= STACK) {
                    stack[sp++] = 2 * c2; stack[sp++] = 2 * c2 + 1;
                } else {
                    Kokkos::abort("dt_tree: stack overflow");
                }
            }
        }
        {
            int sp = 0;
            stack[sp++] = 1;
            while (sp > 0) {
                const int c2 = stack[--sp];
                const float* nd = tn_p + (size_t)c2 * NB;
                if (nd[12] < 0.0f) continue;
                float v2lo, v2hi, r2lo, r2hi;
                box_dist2_f32(nd, nd + 3, px_lo, px_hi, r2lo, r2hi);
                box_dist2_f32(nd + 6, nd + 9, pv_lo, pv_hi, v2lo, v2hi);
                const float vlo_raw = (v2lo > 1e-36f) ? (v2lo * rsqrt_f32_normal(v2lo)) : 0.0f;
                const float vlo = Kokkos::fmax(vlo_raw, Vc_f);
                const float vhi = (v2hi > 1e-36f) ? (v2hi * rsqrt_f32_normal(v2hi)) : Kokkos::sqrt(v2hi);
                if (vlo > vhi) continue;
                const float mlo = mi_dn + nd[13];
                const float mhi = (mi_up + nd[12]) * (1.0f + 1e-6f);
                const float lb = dt_lower_bound_f32(r2lo, r2hi, soft2_f, mlo, mhi, vlo, vhi, Gf, eff_f, efb_f);
                if ((double)lb > thr) continue;
                if (c2 >= TP) {
                    const int l = c2 - TP;
                    eval_leaf(tpx.data(), tpy.data(), tpz.data(), tvx.data(), tvy.data(), tvz.data(), tm.data(),
                              tidx.data(), tsid_v.data(), use_tsid, l * LEAF, Kokkos::min(Tn, (l + 1) * LEAF));
                } else if (sp + 2 <= STACK) {
                    stack[sp++] = 2 * c2; stack[sp++] = 2 * c2 + 1;
                } else {
                    Kokkos::abort("dt_tree: stack overflow");
                }
            }
        }
    });

    // Phase 2: Tidal-triggered fast edges via decoupled TidalTrees (ONLY when K != nullptr)
    if (K) {
        TidalTrees<Exec> local_tid;
        TidalTrees<Exec>* TT = tid_opt ? tid_opt : &local_tid;
        if (!TT->built || TT->j0 != T.j0 || TT->nj != T.n || TT->k_cut_built < 1e29) {
            TT->build_tid(T.j0, T.n, X, Y, Z, M, sid, K, KF, 1e29, arena);
        }
        if (TT->n_tid > 0) {
            auto tnd = TT->tnode;
            auto qpx = TT->tpx, qpy = TT->tpy, qpz = TT->tpz, qm = TT->tm, qk = TT->tk, qkf = TT->tkf;
            auto qidx = TT->tidx, qsid = TT->tsid;
            const int PT = TT->P_tid, NT = TT->n_tid;
            Kokkos::parallel_for("dtt_fast_edges_tid", Kokkos::RangePolicy<Exec, TreeSched>(0, ni), KOKKOS_LAMBDA(int ii) {
                const int i = same ? tidx(ii) : i0 + ii;
                const double dmi = dmin[i];
                const double thr = Kokkos::fmax(pivot, dmi < 1e29 ? dmi * (1.0 + 1e-12) : 0.0);
                const double fi = KF[i];
                if (thr <= 0.0 || fi > thr) return;
                const double xi = X[i], yi = Y[i], zi = Z[i], mi = M[i], ki = K[i];
                const int si = sid ? sid[i] : -1;
                const float px_lo[3] = {d2f_dn(xi), d2f_dn(yi), d2f_dn(zi)};
                const float px_hi[3] = {d2f_up(xi), d2f_up(yi), d2f_up(zi)};
                const float mi_up = d2f_up(mi), fi_dn = d2f_dn(fi), soft2_f = d2f_dn(soft2);
                const float* __restrict__ nd_p = tnd.data();
                int stack[STACK];
                int sp = 0;
                stack[sp++] = 1;
                while (sp > 0) {
                    const int c2 = stack[--sp];
                    const float* nd = nd_p + (size_t)c2 * NB_TID;
                    if (nd[6] < 0.0f) continue;
                    const float ffloor = Kokkos::fmax(fi_dn, nd[7]);
                    if ((double)ffloor > thr) continue;
                    const float r2lo = box_dmin2_f32(nd, nd + 3, px_lo, px_hi) * (1.0f - 1e-5f);
                    const float r2 = r2lo + soft2_f;
                    float lb = ffloor;
                    if (r2 > 1e-34f) {
                        const float r3 = r2 * (r2 * rsqrt_f32_normal(r2));
                        lb = Kokkos::fmax((1.0f - 1e-4f) * (nd[6] / mi_up) * r3, ffloor);
                    }
                    if ((double)lb > thr) continue;
                    if (c2 >= PT) {
                        const int l = c2 - PT;
                        const int k0 = l * LEAF, k1 = Kokkos::min(NT, (l + 1) * LEAF);
                        for (int k = k0; k < k1; k++) {
                            const int j = qidx(k);
                            if (j == i) continue;
                            const int sj = sid ? qsid(k) : -1;
                            if (si >= 0 && sj == si) continue;
                            const double dx = qpx(k) - xi, dy = qpy(k) - yi, dz = qpz(k) - zi;
                            const double r2s = dx * dx + dy * dy + dz * dz + soft2;
                            const double tt = tidal_sampling_dt(ki, qk(k), mi, qm(k), r2s, fi, qkf(k));
                            const double dmj = dmin[j];
                            if (!(tt < pivot || tt <= dmi || tt <= dmj)) continue;
                            const double ir = fast_rsqrt(r2s);
                            const double tp = pair_dt(r2s, ir, dx, dy, dz, CVX[j] - CVX[i], CVY[j] - CVY[i], CVZ[j] - CVZ[i],
                                                      G, mi + qm(k), eff, efb);
                            if (tp < pivot || tp <= dmi || tp <= dmj) continue;   // already emitted in Phase 1
                            if (i < j) {
                                const int slot = Kokkos::atomic_fetch_add(cnt_out, 1);
                                if (slot < max_edges) { ei[slot] = i; ej[slot] = j; }
                            } else {
                                const double thr_j = Kokkos::fmax(pivot, dmj < 1e29 ? dmj * (1.0 + 1e-12) : 0.0);
                                if (tt > thr_j) {
                                    const int slot = Kokkos::atomic_fetch_add(cnt_out, 1);
                                    if (slot < max_edges) { ei[slot] = j; ej[slot] = i; }
                                }
                            }
                        }
                    } else if (sp + 2 <= STACK) {
                        stack[sp++] = 2 * c2; stack[sp++] = 2 * c2 + 1;
                    } else {
                        Kokkos::abort("dt_tree: stack overflow");
                    }
                }
            });
        }
        // 2B: active tidal sinks (K[i] < 1e29 && KF[i] <= thr) on T_mass
        arena_or_alloc_1d<Exec>(TT->act_sinks, (size_t)ni, "tid_act", arena);
        auto acts = TT->act_sinks;
        int n_act = 0;
        Kokkos::parallel_scan("dtt_fe_act", Kokkos::RangePolicy<Exec>(0, ni),
            KOKKOS_LAMBDA(int ii, int& upd, const bool final_pass) {
                const int i = same ? tidx(ii) : i0 + ii;
                const double dmi = dmin[i];
                const double thr = Kokkos::fmax(pivot, dmi < 1e29 ? dmi * (1.0 + 1e-12) : 0.0);
                const bool need = (thr > 0.0) && (K[i] < 1e29) && (KF[i] <= thr);
                if (final_pass && need) acts(upd) = i;
                upd += need ? 1 : 0;
            }, n_act);
        if (n_act > 0) {
            TT->ensure_mass_tree(X, Y, Z, M, sid, arena);
            auto mnd = TT->mnode;
            auto qpx = TT->mpx, qpy = TT->mpy, qpz = TT->mpz, qm = TT->mm;
            auto qidx = TT->midx, qsid = TT->msid;
            const int PM = TT->P_m, NM = TT->n_m;
            Kokkos::parallel_for("dtt_fast_edges_mass", Kokkos::RangePolicy<Exec, TreeSched>(0, n_act), KOKKOS_LAMBDA(int a) {
                const int i = acts(a);
                const double dmi = dmin[i];
                const double thr = Kokkos::fmax(pivot, dmi < 1e29 ? dmi * (1.0 + 1e-12) : 0.0);
                const double xi = X[i], yi = Y[i], zi = Z[i], mi = M[i], ki = K[i], fi = KF[i];
                const int si = sid ? sid[i] : -1;
                const float px_lo[3] = {d2f_dn(xi), d2f_dn(yi), d2f_dn(zi)};
                const float px_hi[3] = {d2f_up(xi), d2f_up(yi), d2f_up(zi)};
                const float ki_dn = d2f_dn(ki), fi_dn = d2f_dn(fi), soft2_f = d2f_dn(soft2);
                const float* __restrict__ nd_p = mnd.data();
                int stack[STACK];
                int sp = 0;
                stack[sp++] = 1;
                while (sp > 0) {
                    const int c2 = stack[--sp];
                    const float* nd = nd_p + (size_t)c2 * NB_MASS;
                    if (nd[6] <= 0.0f) continue;
                    const float r2lo = box_dmin2_f32(nd, nd + 3, px_lo, px_hi) * (1.0f - 1e-5f);
                    const float r2 = r2lo + soft2_f;
                    float lb = fi_dn;
                    if (r2 > 1e-34f) {
                        const float r3 = r2 * (r2 * rsqrt_f32_normal(r2));
                        lb = Kokkos::fmax((1.0f - 1e-4f) * (ki_dn / nd[6]) * r3, fi_dn);
                    }
                    if ((double)lb > thr) continue;
                    if (c2 >= PM) {
                        const int l = c2 - PM;
                        const int k0 = l * LEAF, k1 = Kokkos::min(NM, (l + 1) * LEAF);
                        for (int k = k0; k < k1; k++) {
                            const int j = qidx(k);
                            if (j == i) continue;
                            const int sj = sid ? qsid(k) : -1;
                            if (si >= 0 && sj == si) continue;
                            const double dx = qpx(k) - xi, dy = qpy(k) - yi, dz = qpz(k) - zi;
                            const double r2s = dx * dx + dy * dy + dz * dz + soft2;
                            const double tt = tidal_sampling_dt(ki, K[j], mi, qm(k), r2s, fi, KF[j]);
                            const double dmj = dmin[j];
                            if (!(tt < pivot || tt <= dmi || tt <= dmj)) continue;
                            const double ir = fast_rsqrt(r2s);
                            const double tp = pair_dt(r2s, ir, dx, dy, dz, CVX[j] - CVX[i], CVY[j] - CVY[i], CVZ[j] - CVZ[i],
                                                      G, mi + qm(k), eff, efb);
                            if (tp < pivot || tp <= dmi || tp <= dmj) continue;   // already emitted in Phase 1
                            if (i < j) {
                                const int slot = Kokkos::atomic_fetch_add(cnt_out, 1);
                                if (slot < max_edges) { ei[slot] = i; ej[slot] = j; }
                            } else {
                                const double thr_j = Kokkos::fmax(pivot, dmj < 1e29 ? dmj * (1.0 + 1e-12) : 0.0);
                                if (tt > thr_j) {
                                    const int slot = Kokkos::atomic_fetch_add(cnt_out, 1);
                                    if (slot < max_edges) { ei[slot] = j; ej[slot] = i; }
                                }
                            }
                        }
                    } else if (sp + 2 <= STACK) {
                        stack[sp++] = 2 * c2; stack[sp++] = 2 * c2 + 1;
                    } else {
                        Kokkos::abort("dt_tree: stack overflow");
                    }
                }
            });
        }
    }
}

// Neighbour pairs (i < j, array indices) with r2 < r_ngb_max^2 and the criteria of NgbK (ngb_pair_test), appended
// through the atomic counter cnt as NgbK does
struct NgbOut {
    int *pi, *pj, *pb, *cnt;
    double *pa, *pe, *pE;
    int max_ngb;
};

// =============================================================================
// RUMI-Specific O(N) CSR Spatial-Hash 14-Cell Half-Shell Cell List (`HashCellList`)
//   1. Known cutoff r_ngb_max up front -> fixed cell width w = 1.005 * r_ngb_max,
//      built in two O(N) linear passes into H = 2^ceil(log2(2N)) hash buckets
//      (zero O(N log N) sort_by_key, zero binary search, zero empty-halo memory).
//   2. Cell-centric 14-cell forward half-shell walk ((dx,dy,dz) == 0 self-pairs +
//      13 lexicographically positive neighbour cells): cuts stencil lookups and
//      pair distance checks strictly in half vs a 27-cell ball, skips empty
//      neighbour buckets in 1 load per occupied cell, and evaluates canonical
//      (i_lo < j_hi) operands for 0-ulp bitwise identity with O(N^2) NgbK.
// =============================================================================
// =============================================================================
// Cell-centric / Particle-centric Exact 3D Spatial Hash Cell List (`HashCellList`)
//   O(n) build + 1-thread-per-particle 27-cell neighbour search (zero cell-leader
//   serialization in dense cluster cores!) — 0-ulp identical to O(N^2) `NgbK`!
// =============================================================================
KOKKOS_INLINE_FUNCTION uint64_t pack_cell63(uint32_t ix, uint32_t iy, uint32_t iz) {
    return ((uint64_t)ix << 42) | ((uint64_t)iy << 21) | (uint64_t)iz;
}

KOKKOS_INLINE_FUNCTION int hash_cell3d(uint32_t ix, uint32_t iy, uint32_t iz, uint32_t mask) {
    return (int)(((ix * 73856093u) ^ (iy * 19349663u) ^ (iz * 83492791u)) & mask);
}

template <class Exec>
struct HashCellList {
    using Mem = typename Exec::memory_space;
    Kokkos::View<uint64_t*, Mem> s_cid;
    Kokkos::View<int*, Mem> b_cnt, b_ptr, slot_off, idx;
    Kokkos::View<double*, Mem> px, py, pz, vx, vy, vz, m;
    int j0 = 0, n = 0, H = 64, reach = 1;
    uint32_t side_max = 1;
    double lo[3] = {0, 0, 0}, w = 1.0, inv_w = 1.0, r_eff_sq = 0.0;

    void release() {
        s_cid = Kokkos::View<uint64_t*, Mem>();
        b_cnt = b_ptr = slot_off = idx = Kokkos::View<int*, Mem>();
        px = py = pz = vx = vy = vz = m = Kokkos::View<double*, Mem>();
        n = 0;
    }

    void build(int start, int count, double r_max, const double* X, const double* Y, const double* Z,
               const double* VX, const double* VY, const double* VZ, const double* M,
               double r_ngb = 0.0, double pivot_dt = 0.0, double inv_mref = 0.0, double r_wide = 0.0,
               ScratchArena* arena = nullptr) {
        j0 = start; n = count;
        if (n <= 0) return;
        int h_pow = 64;
        while (h_pow < 4 * n && h_pow < (1 << 24)) h_pow <<= 1;
        H = h_pow;
        const size_t pad = (size_t)(n / 8);
        arena_or_alloc_1d<Exec>(s_cid, (size_t)n, "hcl_cid", arena, pad);
        arena_or_alloc_1d<Exec>(slot_off, (size_t)n, "hcl_soff", arena, pad);
        arena_or_alloc_1d<Exec>(idx, (size_t)n, "hcl_idx", arena, pad);
        arena_or_alloc_1d<Exec>(px, (size_t)n, "hcl_px", arena, pad);
        arena_or_alloc_1d<Exec>(py, (size_t)n, "hcl_py", arena, pad);
        arena_or_alloc_1d<Exec>(pz, (size_t)n, "hcl_pz", arena, pad);
        arena_or_alloc_1d<Exec>(vx, (size_t)n, "hcl_vx", arena, pad);
        arena_or_alloc_1d<Exec>(vy, (size_t)n, "hcl_vy", arena, pad);
        arena_or_alloc_1d<Exec>(vz, (size_t)n, "hcl_vz", arena, pad);
        arena_or_alloc_1d<Exec>(m,  (size_t)n, "hcl_m",  arena, pad);
        arena_or_alloc_1d<Exec>(b_cnt, (size_t)H, "hcl_bcnt", arena);
        arena_or_alloc_1d<Exec>(b_ptr, (size_t)(H + 1), "hcl_bptr", arena);

        double bx0, bx1, bx2, hx0, hx1, hx2, mvx, mvy, mvz, hvx, hvy, hvz, mmax;
        Kokkos::parallel_reduce("hcl_bbox", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(int k, double& a0, double& a1, double& a2, double& b0, double& b1, double& b2,
                          double& va0, double& va1, double& va2, double& vb0, double& vb1, double& vb2, double& mm) {
                const int j = start + k;
                a0 = Kokkos::fmin(a0, X[j]); a1 = Kokkos::fmin(a1, Y[j]); a2 = Kokkos::fmin(a2, Z[j]);
                b0 = Kokkos::fmax(b0, X[j]); b1 = Kokkos::fmax(b1, Y[j]); b2 = Kokkos::fmax(Z[j], b2);
                va0 = Kokkos::fmin(va0, VX[j]); va1 = Kokkos::fmin(va1, VY[j]); va2 = Kokkos::fmin(va2, VZ[j]);
                vb0 = Kokkos::fmax(vb0, VX[j]); vb1 = Kokkos::fmax(vb1, VY[j]); vb2 = Kokkos::fmax(VZ[j], vb2);
                mm = Kokkos::fmax(mm, M[j]);
            }, Kokkos::Min<double>(bx0), Kokkos::Min<double>(bx1), Kokkos::Min<double>(bx2),
               Kokkos::Max<double>(hx0), Kokkos::Max<double>(hx1), Kokkos::Max<double>(hx2),
               Kokkos::Min<double>(mvx), Kokkos::Min<double>(mvy), Kokkos::Min<double>(mvz),
               Kokkos::Max<double>(hvx), Kokkos::Max<double>(hvy), Kokkos::Max<double>(hvz),
               Kokkos::Max<double>(mmax));
        lo[0] = bx0; lo[1] = bx1; lo[2] = bx2;
        const double span = std::max({hx0 - bx0, hx1 - bx1, hx2 - bx2});

        // Exact conservative spatial cutoff `r_eff <= r_max` (0-ulp identical to testing all r < r_max!):
        //   - Bound pair with `a < max(r_ngb_max_m, r_wide)` requires `r <= 2 a < 2 max(r_ngb_max_m, r_wide)`!
        //   - Unbound pair with `r < r_ngb_max_m` or `0.5 r / |dv| < pivot_dt` requires `r < 2 v_rel_max * pivot_dt`,
        //     where `v_rel_max <= sqrt((hvx - mvx)^2 + (hvy - mvy)^2 + (hvz - mvz)^2)` across all pairs in [start, start+n)!
        double r_eff = r_max;
        if (r_ngb > 0.0 && pivot_dt > 0.0) {
            const double r_ngb_m = r_ngb * std::max(1.0, std::cbrt(std::max(0.0, mmax) * std::max(0.0, inv_mref)));
            const double r_bound_max = 2.0 * std::max(r_ngb_m, r_wide);
            const double dvx = std::max(0.0, hvx - mvx), dvy = std::max(0.0, hvy - mvy), dvz = std::max(0.0, hvz - mvz);
            const double v_rel_max = std::sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
            const double r_flyby_max = 2.0 * v_rel_max * pivot_dt;
            const double r_tight = 1.001 * std::max(r_bound_max, r_flyby_max) + 1e-15;
            if (r_tight < r_eff) r_eff = r_tight;
        }
        r_eff_sq = std::min(r_max * r_max, r_eff * r_eff);

        const double r_pad = std::max(r_eff * 1.005, 1e-30);
        // Ensure 21-bit cell coordinates never overflow even if r_eff is tiny relative to span:
        w = std::max(r_pad, span / 2097140.0 + 1e-300);
        inv_w = 1.0 / w;
        reach = std::max(1, (int)std::ceil(r_pad * inv_w));
        side_max = (uint32_t)std::min<int64_t>(2097150, (int64_t)(span * inv_w) + 1);

        Kokkos::deep_copy(Kokkos::subview(b_cnt, Kokkos::make_pair(0, H)), 0);
        auto bcnt = b_cnt, soff = slot_off;
        const double l0 = lo[0], l1 = lo[1], l2 = lo[2], iw = inv_w;
        const uint32_t hmask = (uint32_t)(H - 1), smax = side_max;
        Kokkos::parallel_for("hcl_count", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int k) {
            const int j = start + k;
            auto qc = [&](double v, double lv) -> uint32_t {
                int64_t iv = (int64_t)((v - lv) * iw);
                return iv < 0 ? 0u : (iv > (int64_t)smax ? smax : (uint32_t)iv);
            };
            const int h = hash_cell3d(qc(X[j], l0), qc(Y[j], l1), qc(Z[j], l2), hmask);
            soff(k) = Kokkos::atomic_fetch_add(&bcnt(h), 1);
        });
        auto bptr = b_ptr;
        const int HH = H;
        Kokkos::parallel_scan("hcl_scan", Kokkos::RangePolicy<Exec>(0, HH),
            KOKKOS_LAMBDA(int h, int& upd, const bool final_pass) {
                const int c = bcnt(h);
                if (final_pass) {
                    bptr(h) = upd;
                    if (h + 1 == HH) bptr(HH) = upd + c;
                }
                upd += c;
            });
        auto scid = s_cid;
        auto idx_ = idx;
        auto px_ = px, py_ = py, pz_ = pz, vx_ = vx, vy_ = vy, vz_ = vz, m_ = m;
        Kokkos::parallel_for("hcl_scatter", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int k) {
            const int j = start + k;
            auto qc = [&](double v, double lv) -> uint32_t {
                int64_t iv = (int64_t)((v - lv) * iw);
                return iv < 0 ? 0u : (iv > (int64_t)smax ? smax : (uint32_t)iv);
            };
            const uint32_t ix = qc(X[j], l0), iy = qc(Y[j], l1), iz = qc(Z[j], l2);
            const int h = hash_cell3d(ix, iy, iz, hmask);
            const int dst = bptr(h) + soff(k);
            scid(dst) = pack_cell63(ix, iy, iz);
            idx_(dst) = j;
            px_(dst) = X[j]; py_(dst) = Y[j]; pz_(dst) = Z[j];
            vx_(dst) = VX[j]; vy_(dst) = VY[j]; vz_(dst) = VZ[j]; m_(dst) = M[j];
        });
    }
};

// Particle-parallel 27-cell neighbour search over `HashCellList` (0-ulp identical to O(N^2) NgbK).
// Every sorted slot `a in [0, n)` runs on its own thread/lane (no cell-leader serialization even when
// a dense cluster core places 1000+ stars in one cell!) and emits pairs strictly with `ia < jb`.
template <class Exec>
void ngb_pairs_hash_cell_list(const HashCellList<Exec>& G_hcl, double G, double r_ngb, double r_ngb_max_sq,
                              double pivot_dt, const NgbOut& o, double inv_mref = 0.0, double r_wide = 0.0) {
    if (G_hcl.n <= 1) return;
    auto scid = G_hcl.s_cid;
    auto bptr = G_hcl.b_ptr;
    auto idx_ = G_hcl.idx;
    auto gpx = G_hcl.px, gpy = G_hcl.py, gpz = G_hcl.pz;
    auto gvx = G_hcl.vx, gvy = G_hcl.vy, gvz = G_hcl.vz, gm = G_hcl.m;
    const uint32_t hmask = (uint32_t)(G_hcl.H - 1), smax = G_hcl.side_max;
    const int reach = G_hcl.reach, nn = G_hcl.n;
    const double r_cut2 = G_hcl.r_eff_sq > 0.0 ? std::min(r_ngb_max_sq, G_hcl.r_eff_sq) : r_ngb_max_sq;
    const double r_ngb_hi_base = std::max(r_ngb, r_wide);
    const double two_dt = 2.0 * pivot_dt;

    Kokkos::parallel_for("hcl_ngb_particle", Kokkos::RangePolicy<Exec>(0, nn), KOKKOS_LAMBDA(int a) {
        const uint64_t cid_c = scid(a);
        const uint32_t ix = (uint32_t)((cid_c >> 42) & 2097151ULL);
        const uint32_t iy = (uint32_t)((cid_c >> 21) & 2097151ULL);
        const uint32_t iz = (uint32_t)(cid_c & 2097151ULL);
        const int ia = idx_(a);
        const double xa = gpx(a), ya = gpy(a), za = gpz(a);
        const double vxa = gvx(a), vya = gvy(a), vza = gvz(a), ma = gm(a);

        for (int dx = -reach; dx <= reach; dx++) {
            const int64_t nx = (int64_t)ix + dx;
            if (nx < 0 || nx > (int64_t)smax) continue;
            for (int dy = -reach; dy <= reach; dy++) {
                const int64_t ny = (int64_t)iy + dy;
                if (ny < 0 || ny > (int64_t)smax) continue;
                for (int dz = -reach; dz <= reach; dz++) {
                    const int64_t nz = (int64_t)iz + dz;
                    if (nz < 0 || nz > (int64_t)smax) continue;
                    const int h_nb = hash_cell3d((uint32_t)nx, (uint32_t)ny, (uint32_t)nz, hmask);
                    const int n0 = bptr(h_nb), n1 = bptr(h_nb + 1);
                    if (n0 == n1) continue;
                    const uint64_t cid_nb = pack_cell63((uint32_t)nx, (uint32_t)ny, (uint32_t)nz);
                    for (int b = n0; b < n1; b++) {
                        if (scid(b) != cid_nb) continue;
                        const int jb = idx_(b);
                        if (jb <= ia) continue;   // exact upper-triangle `ia < jb` (0-ulp identical operand order to NgbK!)
                        const double rx = gpx(b) - xa, ry = gpy(b) - ya, rz = gpz(b) - za;
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= r_cut2) continue;
                        const double mb = gm(b);
                        const double dvx = gvx(b) - vxa, dvy = gvy(b) - vya, dvz = gvz(b) - vza;
                        const double v2 = dvx * dvx + dvy * dvy + dvz * dvz;
                        // Exact multiplication-only pre-reject before sqrt & divisions:
                        // If pair is outside `2 * max(r_ngb_ij, r_wide)` AND `r^2 > (2 * pivot_dt)^2 * v^2 * 1.0001`
                        // AND unbound (`0.5 * v^2 * r >= G * (ma + mb)`, i.e. `0.25 * v^4 * r^2 >= (G * (ma + mb))^2`),
                        // it CANNOT pass `ngb_pair_test`!
                        if (inv_mref <= 0.0) {
                            const double r_b2 = 4.0004 * r_ngb_hi_base * r_ngb_hi_base;
                            if (r2 > r_b2 && r2 > (two_dt * two_dt * 1.0004) * v2) {
                                const double mu = G * (ma + mb);
                                if (0.25 * v2 * v2 * r2 > (1.0004 * mu) * mu) continue;
                            }
                        }
                        double a_val, e_val, E_orb;
                        bool is_bound;
                        if (ngb_pair_test(rx, ry, rz, r2, dvx, dvy, dvz,
                                          G * (ma + mb), ngb_radius(r_ngb, ma, mb, inv_mref), pivot_dt,
                                          a_val, e_val, E_orb, is_bound, r_wide)) {
                            const int q = Kokkos::atomic_fetch_add(o.cnt, 1);
                            if (q < o.max_ngb) {
                                o.pi[q] = ia; o.pj[q] = jb; o.pa[q] = a_val; o.pe[q] = e_val; o.pE[q] = E_orb;
                                o.pb[q] = is_bound ? 1 : 0;
                            }
                        }
                    }
                }
            }
        }
    });
}

}  // namespace dtt
