#pragma once
// Unified host-SIMD & Kokkos-device near-field P2P kernels for conservative FMM potential,
// acceleration, and Rantala (2021) Pass-2 FSI gradient Jacobian contraction.

#include "fmm_harmonics.h"
#include <type_traits>

namespace fmm_detail {

// Single-sink P2P potential accumulation (host fallback; sums all j != i)
KOKKOS_INLINE_FUNCTION double p2p_sink_pot(
    int i, int c, double G, double h, double h2, bool is_spline,
    const Kokkos::View<double*>& sx, const Kokkos::View<double*>& sy, const Kokkos::View<double*>& sz,
    const Kokkos::View<double*>& sm, const Kokkos::View<int*>& cbeg, const Kokkos::View<int*>& cend,
    const Kokkos::View<int*>& near_ptr, const Kokkos::View<int*>& near_idx) {
    const Softening soft{1, 0.0, h};
    double spa = 0.0, cpa = 0.0;
    const double xi = sx(i), yi = sy(i), zi = sz(i);
    for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
        const int sc = near_idx(q);
        double bp = 0.0;
        for (int j = cbeg(sc); j < cend(sc); j++) {
            const bool w = (j != i);
            const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
            const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
            const double wpot = (!is_spline || r2 >= h2) ? fast_rsqrt(r2) : soft.spline_w(r2);
            bp += (w ? sm(j) : 0.0) * wpot;
        }
        double yv = bp - cpa, tv = spa + yv; cpa = (tv - spa) - yv; spa = tv;
    }
    return -G * (spa - cpa);
}

// Single-sink general P2P acceleration accumulation (host fallback)
KOKKOS_INLINE_FUNCTION void p2p_sink_acc(
    int i, int c, double G, int ktype, double h, double h2, bool is_spline, bool cross_mode,
    const Kokkos::View<double*>& sx, const Kokkos::View<double*>& sy, const Kokkos::View<double*>& sz,
    const Kokkos::View<double*>& sm, const Kokkos::View<int*>& ssid, const Kokkos::View<int*>& scid,
    const Kokkos::View<int*>& sgrp, const Kokkos::View<int*>& cbeg, const Kokkos::View<int*>& cend,
    const Kokkos::View<int*>& near_ptr, const Kokkos::View<int*>& near_idx,
    double& out_ax, double& out_ay, double& out_az) {
    double sxa = 0.0, sya = 0.0, sza = 0.0, cx = 0.0, cy = 0.0, cz2 = 0.0;
    const double xi = sx(i), yi = sy(i), zi = sz(i);
    const int si = ssid(i), ci = scid(i), gi = sgrp(i);
    for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
        const int sc = near_idx(q);
        double bx = 0.0, by = 0.0, bz = 0.0;
        for (int j = cbeg(sc); j < cend(sc); j++) {
            const bool w = (j != i) && (!cross_mode || (sgrp(j) != gi)) &&
                           !((si >= 0) && (ssid(j) == si)) && !((ci >= 0) && (scid(j) == ci));
            const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
            const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
            double g;
            if (!is_spline || r2 >= h2) {
                const double ir = fast_rsqrt(r2);
                g = (w ? sm(j) : 0.0) * (ir * ir * ir);
            } else {
                g = (w ? sm(j) : 0.0) * kernel_g(r2, ktype, h);
            }
            bx += g * dx; by += g * dy; bz += g * dz;
        }
        double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
        yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
        yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
    }
    out_ax = G * (sxa - cx);
    out_ay = G * (sya - cy);
    out_az = G * (sza - cz2);
}

// Single-sink general Pass-2 P2P Hessian contraction (host fallback)
KOKKOS_INLINE_FUNCTION void p2p_sink_grad_pair(
    int i, int c, int sc, int ktype, double h, double h2, bool is_spline, bool cross_mode,
    double xi, double yi, double zi, double axi, double ayi, double azi, int si, int ci, int gi,
    const Kokkos::View<double*>& sx, const Kokkos::View<double*>& sy, const Kokkos::View<double*>& sz,
    const Kokkos::View<double*>& sm, const Kokkos::View<double*>& sw,
    const Kokkos::View<double*>& sax, const Kokkos::View<double*>& say, const Kokkos::View<double*>& saz,
    const Kokkos::View<int*>& ssid, const Kokkos::View<int*>& scid, const Kokkos::View<int*>& sgrp,
    const Kokkos::View<int*>& cbeg, const Kokkos::View<int*>& cend,
    double& bx, double& by, double& bz) {
    (void)c;
    // fmm_grad_p2p_pair_body
    for (int j = cbeg(sc); j < cend(sc); j++) {
        const bool w = (j != i) && (!cross_mode || (sgrp(j) != gi)) &&
                       !((si >= 0) && (ssid(j) == si)) && !((ci >= 0) && (scid(j) == ci));
        const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
        const double wj = sw(j);
        const double dax = w ? (wj * sax(j) - axi) : 0.0;
        const double day = w ? (wj * say(j) - ayi) : 0.0;
        const double daz = w ? (wj * saz(j) - azi) : 0.0;
        const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
        double g = 0.0, kv = 0.0;
        if (!is_spline || r2 >= h2) {
            const double ir = fast_rsqrt(r2), ir2 = ir * ir;
            g = ir2 * ir; kv = -3.0 * g * ir2;
        } else {
            kernel_gk(r2, ktype, h, g, kv);
        }
        const double mj = w ? sm(j) : 0.0;
        const double rda = dx * dax + dy * day + dz * daz;
        bx += mj * (g * dax + kv * rda * dx);
        by += mj * (g * day + kv * rda * dy);
        bz += mj * (g * daz + kv * rda * dz);
    }
}

// =============================================================================
// GPU Sink-Strip 2-Sink/Thread Register-Tiled LDS P2P Kernels (handles ALL ni!)
//   - TEAM_SZ = 64, CHUNK = 64, 2 sinks/thread => 128 sinks/strip (FMM_N_LEAF=128
//     fits in ONE single strip with zero global-memory fallback!)
//   - SoA LDS tiles (broadcast reads, zero bank conflicts) + raw __restrict__ ptrs
//   - fast_rsqrt(r2) (~0.5 ulp, matches ForceK/GradK) + exact per-near-cell Kahan
//   - Compile-time <SPLINE, HAS_SID, HAS_CROSS, HAS_CID> specialization
// =============================================================================

template <bool SPLINE>
inline void launch_fmm_p2p_pot_gpu(
    int nl, int s_i0, int s_i1, double G, double h, double h2,
    const int* __restrict__ leaves_p, const int* __restrict__ cbeg_p, const int* __restrict__ cend_p,
    const int* __restrict__ near_ptr_p, const int* __restrict__ near_idx_p, const int* __restrict__ sorig_p,
    const double* __restrict__ sx_p, const double* __restrict__ sy_p, const double* __restrict__ sz_p,
    const double* __restrict__ sm_p, double* __restrict__ sphi_p) {
    constexpr int TEAM_SZ = 64;
    constexpr int CHUNK = 64;
    using team_policy = Kokkos::TeamPolicy<>;
    using member = team_policy::member_type;
    using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
    using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
    using SI = Kokkos::View<int*, scratch, Kokkos::MemoryUnmanaged>;
    const size_t shmem = 4 * SD::shmem_size(CHUNK) + SI::shmem_size(2 * TEAM_SZ + 1);
    const Softening soft{1, 0.0, h};
    Kokkos::parallel_for("fmm_p2p_pot",
        team_policy(nl, TEAM_SZ).set_scratch_size(0, Kokkos::PerTeam(shmem)),
        KOKKOS_LAMBDA(const member& t) {
        (void)soft; (void)h2;
        const int c = leaves_p[t.league_rank()];
        const int ib0 = cbeg_p[c], ib1 = cend_p[c];
        const int tr = t.team_rank();
        SD tx_v(t.team_scratch(0), CHUNK), ty_v(t.team_scratch(0), CHUNK);
        SD tz_v(t.team_scratch(0), CHUNK), tm_v(t.team_scratch(0), CHUNK);
        SI s_buf(t.team_scratch(0), 2 * TEAM_SZ + 1);
        double* __restrict__ tx = tx_v.data();
        double* __restrict__ ty = ty_v.data();
        double* __restrict__ tz = tz_v.data();
        double* __restrict__ tm = tm_v.data();
        int* __restrict__ s_act = s_buf.data();
        int* __restrict__ s_cnt = s_act + 2 * TEAM_SZ;
        const int nq0 = near_ptr_p[c], nq1 = near_ptr_p[c + 1];

        for (int sub0 = ib0; sub0 < ib1; sub0 += 2 * TEAM_SZ) {
            // Compact active sinks of this strip into s_act[0..nact-1] so multi-GPU slices pack active warps tightly!
            const int r0 = sub0 + tr;
            const int r1 = sub0 + TEAM_SZ + tr;
            const bool a0 = (r0 < ib1) && (sorig_p[r0] >= s_i0) && (sorig_p[r0] < s_i1);
            const bool a1 = (r1 < ib1) && (sorig_p[r1] >= s_i0) && (sorig_p[r1] < s_i1);
            if (tr == 0) s_cnt[0] = 0;
            t.team_barrier();
            if (a0) { const int pos = Kokkos::atomic_fetch_add(s_cnt, 1); s_act[pos] = r0; }
            if (a1) { const int pos = Kokkos::atomic_fetch_add(s_cnt, 1); s_act[pos] = r1; }
            t.team_barrier();
            const int nact = s_cnt[0];
            if (nact == 0) continue;

            const bool act0 = (tr < nact);
            const bool has_s1 = (nact > TEAM_SZ);
            const bool act1 = (TEAM_SZ + tr < nact);
            const int i0 = act0 ? s_act[tr] : ib0;
            const int i1 = act1 ? s_act[TEAM_SZ + tr] : ib0;
            const double x0 = act0 ? sx_p[i0] : 0.0, y0 = act0 ? sy_p[i0] : 0.0, z0 = act0 ? sz_p[i0] : 0.0;
            const double x1 = act1 ? sx_p[i1] : 0.0, y1 = act1 ? sy_p[i1] : 0.0, z1 = act1 ? sz_p[i1] : 0.0;
            double spa0 = 0.0, cpa0 = 0.0, spa1 = 0.0, cpa1 = 0.0;

            for (int q = nq0; q < nq1; q++) {
                const int sc = near_idx_p[q], jb0 = cbeg_p[sc], jb1 = cend_p[sc];
                const bool self_c = (sc == c);
                double bp0 = 0.0, bp1 = 0.0;
                for (int base = jb0; base < jb1; base += CHUNK) {
                    const int cnt = (jb1 - base < CHUNK) ? (jb1 - base) : CHUNK;
                    if (tr < cnt) {
                        const int j = base + tr;
                        tx[tr] = sx_p[j]; ty[tr] = sy_p[j]; tz[tr] = sz_p[j]; tm[tr] = sm_p[j];
                    }
                    t.team_barrier();
                    if (act0) {
                        if (!has_s1) {
                            for (int k = 0; k < cnt; k++) {
                                const int j = base + k;
                                const bool w = !self_c || (j != i0);
                                const double dx = tx[k] - x0, dy = ty[k] - y0, dz = tz[k] - z0;
                                const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                double wpot;
                                if constexpr (SPLINE) wpot = (r2 >= h2) ? fast_rsqrt(r2) : soft.spline_w(r2);
                                else wpot = fast_rsqrt(r2);
                                bp0 += (w ? tm[k] : 0.0) * wpot;
                            }
                        } else {
                            for (int k = 0; k < cnt; k++) {
                                const int j = base + k;
                                const double xj = tx[k], yj = ty[k], zj = tz[k], mj = tm[k];
                                {
                                    const bool w = !self_c || (j != i0);
                                    const double dx = xj - x0, dy = yj - y0, dz = zj - z0;
                                    const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                    double wpot;
                                    if constexpr (SPLINE) wpot = (r2 >= h2) ? fast_rsqrt(r2) : soft.spline_w(r2);
                                    else wpot = fast_rsqrt(r2);
                                    bp0 += (w ? mj : 0.0) * wpot;
                                }
                                if (act1) {
                                    const bool w = !self_c || (j != i1);
                                    const double dx = xj - x1, dy = yj - y1, dz = zj - z1;
                                    const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                    double wpot;
                                    if constexpr (SPLINE) wpot = (r2 >= h2) ? fast_rsqrt(r2) : soft.spline_w(r2);
                                    else wpot = fast_rsqrt(r2);
                                    bp1 += (w ? mj : 0.0) * wpot;
                                }
                            }
                        }
                    }
                    t.team_barrier();
                }
                if (act0) { double yv = bp0 - cpa0, tv = spa0 + yv; cpa0 = (tv - spa0) - yv; spa0 = tv; }
                if (act1) { double yv = bp1 - cpa1, tv = spa1 + yv; cpa1 = (tv - spa1) - yv; spa1 = tv; }
            }
            if (act0) sphi_p[i0] = -G * (spa0 - cpa0);
            if (act1) sphi_p[i1] = -G * (spa1 - cpa1);
        }
    });
}

template <bool SPLINE, bool HAS_SID, bool HAS_CROSS, bool HAS_CID>
inline void launch_fmm_p2p_acc_gpu(
    int nl, int s_i0, int s_i1, double G, int ktype, double h, double h2, bool cross_rt,
    const int* __restrict__ leaves_p, const int* __restrict__ cbeg_p, const int* __restrict__ cend_p,
    const int* __restrict__ near_ptr_p, const int* __restrict__ near_idx_p, const int* __restrict__ sorig_p,
    const double* __restrict__ sx_p, const double* __restrict__ sy_p, const double* __restrict__ sz_p,
    const double* __restrict__ sm_p, const int* __restrict__ ssid_p, const int* __restrict__ scid_p,
    const int* __restrict__ sgrp_p, double* __restrict__ ax_p, double* __restrict__ ay_p, double* __restrict__ az_p) {
    constexpr int TEAM_SZ = 64;
    constexpr int CHUNK = 64;
    using team_policy = Kokkos::TeamPolicy<>;
    using member = team_policy::member_type;
    using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
    using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
    using SI = Kokkos::View<int*, scratch, Kokkos::MemoryUnmanaged>;
    constexpr int N_INT_TILES = (HAS_SID ? 1 : 0) + (HAS_CID ? 1 : 0) + (HAS_CROSS ? 1 : 0);
    const size_t shmem = 4 * SD::shmem_size(CHUNK) + SI::shmem_size(N_INT_TILES * CHUNK + 2 * TEAM_SZ + 1);
    Kokkos::parallel_for("fmm_p2p",
        team_policy(nl, TEAM_SZ).set_scratch_size(0, Kokkos::PerTeam(shmem)),
        KOKKOS_LAMBDA(const member& t) {
        (void)ktype; (void)h; (void)h2; (void)cross_rt; (void)ssid_p; (void)scid_p; (void)sgrp_p;
        const int c = leaves_p[t.league_rank()];
        const int ib0 = cbeg_p[c], ib1 = cend_p[c];
        const int tr = t.team_rank();
        SD tx_v(t.team_scratch(0), CHUNK), ty_v(t.team_scratch(0), CHUNK);
        SD tz_v(t.team_scratch(0), CHUNK), tm_v(t.team_scratch(0), CHUNK);
        SI ibuf(t.team_scratch(0), N_INT_TILES * CHUNK + 2 * TEAM_SZ + 1);
        double* __restrict__ tx = tx_v.data();
        double* __restrict__ ty = ty_v.data();
        double* __restrict__ tz = tz_v.data();
        double* __restrict__ tm = tm_v.data();
        int* __restrict__ ib = ibuf.data();
        int* __restrict__ s_act = ib + N_INT_TILES * CHUNK;
        int* __restrict__ s_cnt = s_act + 2 * TEAM_SZ;
        int* __restrict__ tsid = HAS_SID ? ib : nullptr;
        int* __restrict__ tcid = HAS_CID ? (ib + (HAS_SID ? CHUNK : 0)) : nullptr;
        int* __restrict__ tgrp = HAS_CROSS ? (ib + ((HAS_SID ? 1 : 0) + (HAS_CID ? 1 : 0)) * CHUNK) : nullptr;
        const int nq0 = near_ptr_p[c], nq1 = near_ptr_p[c + 1];

        for (int sub0 = ib0; sub0 < ib1; sub0 += 2 * TEAM_SZ) {
            const int r0 = sub0 + tr;
            const int r1 = sub0 + TEAM_SZ + tr;
            const bool a0 = (r0 < ib1) && (sorig_p[r0] >= s_i0) && (sorig_p[r0] < s_i1);
            const bool a1 = (r1 < ib1) && (sorig_p[r1] >= s_i0) && (sorig_p[r1] < s_i1);
            if (tr == 0) s_cnt[0] = 0;
            t.team_barrier();
            if (a0) { const int pos = Kokkos::atomic_fetch_add(s_cnt, 1); s_act[pos] = r0; }
            if (a1) { const int pos = Kokkos::atomic_fetch_add(s_cnt, 1); s_act[pos] = r1; }
            t.team_barrier();
            const int nact = s_cnt[0];
            if (nact == 0) continue;

            const bool act0 = (tr < nact);
            const bool has_s1 = (nact > TEAM_SZ);
            const bool act1 = (TEAM_SZ + tr < nact);
            const int i0 = act0 ? s_act[tr] : ib0;
            const int i1 = act1 ? s_act[TEAM_SZ + tr] : ib0;
            const double x0 = act0 ? sx_p[i0] : 0.0, y0 = act0 ? sy_p[i0] : 0.0, z0 = act0 ? sz_p[i0] : 0.0;
            const double x1 = act1 ? sx_p[i1] : 0.0, y1 = act1 ? sy_p[i1] : 0.0, z1 = act1 ? sz_p[i1] : 0.0;
            const int si0 = (HAS_SID && act0) ? ssid_p[i0] : -1, si1 = (HAS_SID && act1) ? ssid_p[i1] : -1;
            const int ci0 = (HAS_CID && act0) ? scid_p[i0] : -1, ci1 = (HAS_CID && act1) ? scid_p[i1] : -1;
            const int gi0 = (HAS_CROSS && act0) ? sgrp_p[i0] : 0, gi1 = (HAS_CROSS && act1) ? sgrp_p[i1] : 0;

            double sxa0 = 0.0, sya0 = 0.0, sza0 = 0.0, cx0 = 0.0, cy0 = 0.0, cz0 = 0.0;
            double sxa1 = 0.0, sya1 = 0.0, sza1 = 0.0, cx1 = 0.0, cy1 = 0.0, cz1 = 0.0;

            for (int q = nq0; q < nq1; q++) {
                const int sc = near_idx_p[q], jb0 = cbeg_p[sc], jb1 = cend_p[sc];
                const bool self_c = (sc == c);
                double bx0 = 0.0, by0 = 0.0, bz0 = 0.0;
                double bx1 = 0.0, by1 = 0.0, bz1 = 0.0;
                for (int base = jb0; base < jb1; base += CHUNK) {
                    const int cnt = (jb1 - base < CHUNK) ? (jb1 - base) : CHUNK;
                    if (tr < cnt) {
                        const int j = base + tr;
                        tx[tr] = sx_p[j]; ty[tr] = sy_p[j]; tz[tr] = sz_p[j]; tm[tr] = sm_p[j];
                        if constexpr (HAS_SID)   tsid[tr] = ssid_p[j];
                        if constexpr (HAS_CID)   tcid[tr] = scid_p[j];
                        if constexpr (HAS_CROSS) tgrp[tr] = sgrp_p[j];
                    }
                    t.team_barrier();
                    if (act0) {
                        if constexpr (!SPLINE && !HAS_SID && !HAS_CROSS && !HAS_CID) {
                            if (!self_c && act1) {
                                // Fast branch-free dual-sink Newtonian inner loop (other-cell collisionless)
                                for (int k = 0; k < cnt; k++) {
                                    const double xj = tx[k], yj = ty[k], zj = tz[k], mj = tm[k];
                                    const double dx0 = xj - x0, dy0 = yj - y0, dz0 = zj - z0;
                                    const double ir0 = fast_rsqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
                                    const double g0 = mj * (ir0 * ir0 * ir0);
                                    bx0 += g0 * dx0; by0 += g0 * dy0; bz0 += g0 * dz0;

                                    const double dx1 = xj - x1, dy1 = yj - y1, dz1 = zj - z1;
                                    const double ir1 = fast_rsqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
                                    const double g1 = mj * (ir1 * ir1 * ir1);
                                    bx1 += g1 * dx1; by1 += g1 * dy1; bz1 += g1 * dz1;
                                }
                            } else if (!has_s1) {
                                for (int k = 0; k < cnt; k++) {
                                    const int j = base + k;
                                    const bool w = !self_c || (j != i0);
                                    const double dx = tx[k] - x0, dy = ty[k] - y0, dz = tz[k] - z0;
                                    const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                    const double ir = fast_rsqrt(r2);
                                    const double g = (w ? tm[k] : 0.0) * (ir * ir * ir);
                                    bx0 += g * dx; by0 += g * dy; bz0 += g * dz;
                                }
                            } else {
                                for (int k = 0; k < cnt; k++) {
                                    const int j = base + k;
                                    const double xj = tx[k], yj = ty[k], zj = tz[k], mj = tm[k];
                                    {
                                        const bool w = !self_c || (j != i0);
                                        const double dx = xj - x0, dy = yj - y0, dz = zj - z0;
                                        const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                        const double ir = fast_rsqrt(r2);
                                        const double g = (w ? mj : 0.0) * (ir * ir * ir);
                                        bx0 += g * dx; by0 += g * dy; bz0 += g * dz;
                                    }
                                    if (act1) {
                                        const bool w = !self_c || (j != i1);
                                        const double dx = xj - x1, dy = yj - y1, dz = zj - z1;
                                        const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                        const double ir = fast_rsqrt(r2);
                                        const double g = (w ? mj : 0.0) * (ir * ir * ir);
                                        bx1 += g * dx; by1 += g * dy; bz1 += g * dz;
                                    }
                                }
                            }
                        } else if (!has_s1) {
                            for (int k = 0; k < cnt; k++) {
                                const int j = base + k;
                                const double xj = tx[k], yj = ty[k], zj = tz[k], mj = tm[k];
                                const int sj = HAS_SID ? tsid[k] : -1;
                                const int cj = HAS_CID ? tcid[k] : -1;
                                const int gj = HAS_CROSS ? tgrp[k] : 0;
                                bool w = !self_c || (j != i0);
                                if constexpr (HAS_CROSS) w = w && (!cross_rt || (gj != gi0));
                                if constexpr (HAS_SID)   w = w && !((si0 >= 0) && (sj == si0));
                                if constexpr (HAS_CID)   w = w && !((ci0 >= 0) && (cj == ci0));
                                const double dx = xj - x0, dy = yj - y0, dz = zj - z0;
                                const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                double g;
                                if constexpr (SPLINE) {
                                    if (r2 >= h2) { const double ir = fast_rsqrt(r2); g = (w ? mj : 0.0) * (ir * ir * ir); }
                                    else          { g = (w ? mj : 0.0) * kernel_g(r2, ktype, h); }
                                } else {
                                    const double ir = fast_rsqrt(r2);
                                    g = (w ? mj : 0.0) * (ir * ir * ir);
                                }
                                bx0 += g * dx; by0 += g * dy; bz0 += g * dz;
                            }
                        } else {
                            for (int k = 0; k < cnt; k++) {
                                const int j = base + k;
                                const double xj = tx[k], yj = ty[k], zj = tz[k], mj = tm[k];
                                const int sj = HAS_SID ? tsid[k] : -1;
                                const int cj = HAS_CID ? tcid[k] : -1;
                                const int gj = HAS_CROSS ? tgrp[k] : 0;
                                {
                                    bool w = !self_c || (j != i0);
                                    if constexpr (HAS_CROSS) w = w && (!cross_rt || (gj != gi0));
                                    if constexpr (HAS_SID)   w = w && !((si0 >= 0) && (sj == si0));
                                    if constexpr (HAS_CID)   w = w && !((ci0 >= 0) && (cj == ci0));
                                    const double dx = xj - x0, dy = yj - y0, dz = zj - z0;
                                    const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                    double g;
                                    if constexpr (SPLINE) {
                                        if (r2 >= h2) { const double ir = fast_rsqrt(r2); g = (w ? mj : 0.0) * (ir * ir * ir); }
                                        else          { g = (w ? mj : 0.0) * kernel_g(r2, ktype, h); }
                                    } else {
                                        const double ir = fast_rsqrt(r2);
                                        g = (w ? mj : 0.0) * (ir * ir * ir);
                                    }
                                    bx0 += g * dx; by0 += g * dy; bz0 += g * dz;
                                }
                                if (act1) {
                                    bool w = !self_c || (j != i1);
                                    if constexpr (HAS_CROSS) w = w && (!cross_rt || (gj != gi1));
                                    if constexpr (HAS_SID)   w = w && !((si1 >= 0) && (sj == si1));
                                    if constexpr (HAS_CID)   w = w && !((ci1 >= 0) && (cj == ci1));
                                    const double dx = xj - x1, dy = yj - y1, dz = zj - z1;
                                    const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                    double g;
                                    if constexpr (SPLINE) {
                                        if (r2 >= h2) { const double ir = fast_rsqrt(r2); g = (w ? mj : 0.0) * (ir * ir * ir); }
                                        else          { g = (w ? mj : 0.0) * kernel_g(r2, ktype, h); }
                                    } else {
                                        const double ir = fast_rsqrt(r2);
                                        g = (w ? mj : 0.0) * (ir * ir * ir);
                                    }
                                    bx1 += g * dx; by1 += g * dy; bz1 += g * dz;
                                }
                            }
                        }
                    }
                    t.team_barrier();
                }
                if (act0) {
                    double yv = bx0 - cx0, tv = sxa0 + yv; cx0 = (tv - sxa0) - yv; sxa0 = tv;
                    yv = by0 - cy0; tv = sya0 + yv; cy0 = (tv - sya0) - yv; sya0 = tv;
                    yv = bz0 - cz0; tv = sza0 + yv; cz0 = (tv - sza0) - yv; sza0 = tv;
                }
                if (act1) {
                    double yv = bx1 - cx1, tv = sxa1 + yv; cx1 = (tv - sxa1) - yv; sxa1 = tv;
                    yv = by1 - cy1; tv = sya1 + yv; cy1 = (tv - sya1) - yv; sya1 = tv;
                    yv = bz1 - cz1; tv = sza1 + yv; cz1 = (tv - sza1) - yv; sza1 = tv;
                }
            }
            if (act0) { ax_p[i0] = G * (sxa0 - cx0); ay_p[i0] = G * (sya0 - cy0); az_p[i0] = G * (sza0 - cz0); }
            if (act1) { ax_p[i1] = G * (sxa1 - cx1); ay_p[i1] = G * (sya1 - cy1); az_p[i1] = G * (sza1 - cz1); }
        }
    });
}

template <bool SPLINE, bool HAS_SID, bool HAS_CROSS, bool HAS_CID>
inline void launch_fmm_p2p_grad_gpu(
    int nl, int s_i0, int s_i1, double G, int ktype, double h, double h2, bool cross_rt,
    const int* __restrict__ leaves_p, const int* __restrict__ cbeg_p, const int* __restrict__ cend_p,
    const int* __restrict__ near_ptr_p, const int* __restrict__ near_idx_p, const int* __restrict__ sorig_p,
    const double* __restrict__ sx_p, const double* __restrict__ sy_p, const double* __restrict__ sz_p,
    const double* __restrict__ sm_p, const double* __restrict__ sw_p,
    const double* __restrict__ sax_p, const double* __restrict__ say_p, const double* __restrict__ saz_p,
    const int* __restrict__ ssid_p, const int* __restrict__ scid_p, const int* __restrict__ sgrp_p,
    double* __restrict__ gx_p, double* __restrict__ gy_p, double* __restrict__ gz_p) {
    constexpr int TEAM_SZ = 64;
    constexpr int CHUNK = 64;
    using team_policy = Kokkos::TeamPolicy<>;
    using member = team_policy::member_type;
    using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
    using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
    using SI = Kokkos::View<int*, scratch, Kokkos::MemoryUnmanaged>;
    constexpr int N_INT_TILES = (HAS_SID ? 1 : 0) + (HAS_CID ? 1 : 0) + (HAS_CROSS ? 1 : 0);
    const size_t shmem = 7 * SD::shmem_size(CHUNK) + SI::shmem_size(N_INT_TILES * CHUNK + 2 * TEAM_SZ + 1);
    Kokkos::parallel_for("fmm_grad_p2p",
        team_policy(nl, TEAM_SZ).set_scratch_size(0, Kokkos::PerTeam(shmem)),
        KOKKOS_LAMBDA(const member& t) {
        (void)ktype; (void)h; (void)h2; (void)cross_rt; (void)ssid_p; (void)scid_p; (void)sgrp_p;
        const int c = leaves_p[t.league_rank()];
        const int ib0 = cbeg_p[c], ib1 = cend_p[c];
        const int tr = t.team_rank();
        SD tx_v(t.team_scratch(0), CHUNK), ty_v(t.team_scratch(0), CHUNK);
        SD tz_v(t.team_scratch(0), CHUNK), tm_v(t.team_scratch(0), CHUNK);
        SD twax_v(t.team_scratch(0), CHUNK), tway_v(t.team_scratch(0), CHUNK), twaz_v(t.team_scratch(0), CHUNK);
        SI ibuf(t.team_scratch(0), N_INT_TILES * CHUNK + 2 * TEAM_SZ + 1);
        double* __restrict__ tx = tx_v.data();
        double* __restrict__ ty = ty_v.data();
        double* __restrict__ tz = tz_v.data();
        double* __restrict__ tm = tm_v.data();
        double* __restrict__ twax = twax_v.data();
        double* __restrict__ tway = tway_v.data();
        double* __restrict__ twaz = twaz_v.data();
        int* __restrict__ ib = ibuf.data();
        int* __restrict__ s_act = ib + N_INT_TILES * CHUNK;
        int* __restrict__ s_cnt = s_act + 2 * TEAM_SZ;
        int* __restrict__ tsid = HAS_SID ? ib : nullptr;
        int* __restrict__ tcid = HAS_CID ? (ib + (HAS_SID ? CHUNK : 0)) : nullptr;
        int* __restrict__ tgrp = HAS_CROSS ? (ib + ((HAS_SID ? 1 : 0) + (HAS_CID ? 1 : 0)) * CHUNK) : nullptr;
        const int nq0 = near_ptr_p[c], nq1 = near_ptr_p[c + 1];

        for (int sub0 = ib0; sub0 < ib1; sub0 += 2 * TEAM_SZ) {
            const int r0 = sub0 + tr;
            const int r1 = sub0 + TEAM_SZ + tr;
            const bool a0 = (r0 < ib1) && (sorig_p[r0] >= s_i0) && (sorig_p[r0] < s_i1);
            const bool a1 = (r1 < ib1) && (sorig_p[r1] >= s_i0) && (sorig_p[r1] < s_i1);
            if (tr == 0) s_cnt[0] = 0;
            t.team_barrier();
            if (a0) { const int pos = Kokkos::atomic_fetch_add(s_cnt, 1); s_act[pos] = r0; }
            if (a1) { const int pos = Kokkos::atomic_fetch_add(s_cnt, 1); s_act[pos] = r1; }
            t.team_barrier();
            const int nact = s_cnt[0];
            if (nact == 0) continue;

            const bool act0 = (tr < nact);
            const bool has_s1 = (nact > TEAM_SZ);
            const bool act1 = (TEAM_SZ + tr < nact);
            const int i0 = act0 ? s_act[tr] : ib0;
            const int i1 = act1 ? s_act[TEAM_SZ + tr] : ib0;
            const double x0 = act0 ? sx_p[i0] : 0.0, y0 = act0 ? sy_p[i0] : 0.0, z0 = act0 ? sz_p[i0] : 0.0;
            const double w0 = act0 ? sw_p[i0] : 0.0;
            const double ax0 = act0 ? w0 * sax_p[i0] : 0.0, ay0 = act0 ? w0 * say_p[i0] : 0.0, az0 = act0 ? w0 * saz_p[i0] : 0.0;
            const double x1 = act1 ? sx_p[i1] : 0.0, y1 = act1 ? sy_p[i1] : 0.0, z1 = act1 ? sz_p[i1] : 0.0;
            const double w1 = act1 ? sw_p[i1] : 0.0;
            const double ax1 = act1 ? w1 * sax_p[i1] : 0.0, ay1 = act1 ? w1 * say_p[i1] : 0.0, az1 = act1 ? w1 * saz_p[i1] : 0.0;
            const int si0 = (HAS_SID && act0) ? ssid_p[i0] : -1, si1 = (HAS_SID && act1) ? ssid_p[i1] : -1;
            const int ci0 = (HAS_CID && act0) ? scid_p[i0] : -1, ci1 = (HAS_CID && act1) ? scid_p[i1] : -1;
            const int gi0 = (HAS_CROSS && act0) ? sgrp_p[i0] : 0, gi1 = (HAS_CROSS && act1) ? sgrp_p[i1] : 0;

            double sxa0 = 0.0, sya0 = 0.0, sza0 = 0.0, cx0 = 0.0, cy0 = 0.0, cz0 = 0.0;
            double sxa1 = 0.0, sya1 = 0.0, sza1 = 0.0, cx1 = 0.0, cy1 = 0.0, cz1 = 0.0;

            for (int q = nq0; q < nq1; q++) {
                const int sc = near_idx_p[q], jb0 = cbeg_p[sc], jb1 = cend_p[sc];
                const bool self_c = (sc == c);
                double bx0 = 0.0, by0 = 0.0, bz0 = 0.0;
                double bx1 = 0.0, by1 = 0.0, bz1 = 0.0;
                for (int base = jb0; base < jb1; base += CHUNK) {
                    const int cnt = (jb1 - base < CHUNK) ? (jb1 - base) : CHUNK;
                    if (tr < cnt) {
                        const int j = base + tr;
                        const double wj = sw_p[j];
                        tx[tr] = sx_p[j]; ty[tr] = sy_p[j]; tz[tr] = sz_p[j]; tm[tr] = sm_p[j];
                        twax[tr] = wj * sax_p[j]; tway[tr] = wj * say_p[j]; twaz[tr] = wj * saz_p[j];
                        if constexpr (HAS_SID)   tsid[tr] = ssid_p[j];
                        if constexpr (HAS_CID)   tcid[tr] = scid_p[j];
                        if constexpr (HAS_CROSS) tgrp[tr] = sgrp_p[j];
                    }
                    t.team_barrier();
                    if (act0) {
                        if (!has_s1) {
                            for (int k = 0; k < cnt; k++) {
                                const int j = base + k;
                                const double xj = tx[k], yj = ty[k], zj = tz[k], mj = tm[k];
                                const double waxj = twax[k], wayj = tway[k], wazj = twaz[k];
                                const int sj = HAS_SID ? tsid[k] : -1;
                                const int cj = HAS_CID ? tcid[k] : -1;
                                const int gj = HAS_CROSS ? tgrp[k] : 0;
                                bool w = !self_c || (j != i0);
                                if constexpr (HAS_CROSS) w = w && (!cross_rt || (gj != gi0));
                                if constexpr (HAS_SID)   w = w && !((si0 >= 0) && (sj == si0));
                                if constexpr (HAS_CID)   w = w && !((ci0 >= 0) && (cj == ci0));
                                const double dx = xj - x0, dy = yj - y0, dz = zj - z0;
                                const double dax = w ? (waxj - ax0) : 0.0;
                                const double day = w ? (wayj - ay0) : 0.0;
                                const double daz = w ? (wazj - az0) : 0.0;
                                const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                double g = 0.0, kv = 0.0;
                                if constexpr (SPLINE) {
                                    if (r2 >= h2) { const double ir = fast_rsqrt(r2), ir2 = ir * ir; g = ir2 * ir; kv = -3.0 * g * ir2; }
                                    else          { kernel_gk(r2, ktype, h, g, kv); }
                                } else {
                                    const double ir = fast_rsqrt(r2), ir2 = ir * ir;
                                    g = ir2 * ir; kv = -3.0 * g * ir2;
                                }
                                const double mjw = w ? mj : 0.0;
                                const double rda = dx * dax + dy * day + dz * daz;
                                bx0 += mjw * (g * dax + kv * rda * dx);
                                by0 += mjw * (g * day + kv * rda * dy);
                                bz0 += mjw * (g * daz + kv * rda * dz);
                            }
                        } else {
                            for (int k = 0; k < cnt; k++) {
                                const int j = base + k;
                                const double xj = tx[k], yj = ty[k], zj = tz[k], mj = tm[k];
                                const double waxj = twax[k], wayj = tway[k], wazj = twaz[k];
                                const int sj = HAS_SID ? tsid[k] : -1;
                                const int cj = HAS_CID ? tcid[k] : -1;
                                const int gj = HAS_CROSS ? tgrp[k] : 0;
                                {
                                    bool w = !self_c || (j != i0);
                                    if constexpr (HAS_CROSS) w = w && (!cross_rt || (gj != gi0));
                                    if constexpr (HAS_SID)   w = w && !((si0 >= 0) && (sj == si0));
                                    if constexpr (HAS_CID)   w = w && !((ci0 >= 0) && (cj == ci0));
                                    const double dx = xj - x0, dy = yj - y0, dz = zj - z0;
                                    const double dax = w ? (waxj - ax0) : 0.0;
                                    const double day = w ? (wayj - ay0) : 0.0;
                                    const double daz = w ? (wazj - az0) : 0.0;
                                    const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                    double g = 0.0, kv = 0.0;
                                    if constexpr (SPLINE) {
                                        if (r2 >= h2) { const double ir = fast_rsqrt(r2), ir2 = ir * ir; g = ir2 * ir; kv = -3.0 * g * ir2; }
                                        else          { kernel_gk(r2, ktype, h, g, kv); }
                                    } else {
                                        const double ir = fast_rsqrt(r2), ir2 = ir * ir;
                                        g = ir2 * ir; kv = -3.0 * g * ir2;
                                    }
                                    const double mjw = w ? mj : 0.0;
                                    const double rda = dx * dax + dy * day + dz * daz;
                                    bx0 += mjw * (g * dax + kv * rda * dx);
                                    by0 += mjw * (g * day + kv * rda * dy);
                                    bz0 += mjw * (g * daz + kv * rda * dz);
                                }
                                if (act1) {
                                    bool w = !self_c || (j != i1);
                                    if constexpr (HAS_CROSS) w = w && (!cross_rt || (gj != gi1));
                                    if constexpr (HAS_SID)   w = w && !((si1 >= 0) && (sj == si1));
                                    if constexpr (HAS_CID)   w = w && !((ci1 >= 0) && (cj == ci1));
                                    const double dx = xj - x1, dy = yj - y1, dz = zj - z1;
                                    const double dax = w ? (waxj - ax1) : 0.0;
                                    const double day = w ? (wayj - ay1) : 0.0;
                                    const double daz = w ? (wazj - az1) : 0.0;
                                    const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                    double g = 0.0, kv = 0.0;
                                    if constexpr (SPLINE) {
                                        if (r2 >= h2) { const double ir = fast_rsqrt(r2), ir2 = ir * ir; g = ir2 * ir; kv = -3.0 * g * ir2; }
                                        else          { kernel_gk(r2, ktype, h, g, kv); }
                                    } else {
                                        const double ir = fast_rsqrt(r2), ir2 = ir * ir;
                                        g = ir2 * ir; kv = -3.0 * g * ir2;
                                    }
                                    const double mjw = w ? mj : 0.0;
                                    const double rda = dx * dax + dy * day + dz * daz;
                                    bx1 += mjw * (g * dax + kv * rda * dx);
                                    by1 += mjw * (g * day + kv * rda * dy);
                                    bz1 += mjw * (g * daz + kv * rda * dz);
                                }
                            }
                        }
                    }
                    t.team_barrier();
                }
                if (act0) {
                    double yv = bx0 - cx0, tv = sxa0 + yv; cx0 = (tv - sxa0) - yv; sxa0 = tv;
                    yv = by0 - cy0; tv = sya0 + yv; cy0 = (tv - sya0) - yv; sya0 = tv;
                    yv = bz0 - cz0; tv = sza0 + yv; cz0 = (tv - sza0) - yv; sza0 = tv;
                }
                if (act1) {
                    double yv = bx1 - cx1, tv = sxa1 + yv; cx1 = (tv - sxa1) - yv; sxa1 = tv;
                    yv = by1 - cy1; tv = sya1 + yv; cy1 = (tv - sya1) - yv; sya1 = tv;
                    yv = bz1 - cz1; tv = sza1 + yv; cz1 = (tv - sza1) - yv; sza1 = tv;
                }
            }
            if (act0) { gx_p[i0] += G * (sxa0 - cx0); gy_p[i0] += G * (sya0 - cy0); gz_p[i0] += G * (sza0 - cz0); }
            if (act1) { gx_p[i1] += G * (sxa1 - cx1); gy_p[i1] += G * (sya1 - cy1); gz_p[i1] += G * (sza1 - cz1); }
        }
    });
}

inline void launch_fmm_p2p_pot(
    int nl, int s_i0, int s_i1, double G, double h, bool is_spline,
    const Kokkos::View<int*>& leaves, const Kokkos::View<int*>& cbeg, const Kokkos::View<int*>& cend,
    const Kokkos::View<int*>& near_ptr, const Kokkos::View<int*>& near_idx, const Kokkos::View<int*>& sorig,
    const Kokkos::View<double*>& sx, const Kokkos::View<double*>& sy, const Kokkos::View<double*>& sz,
    const Kokkos::View<double*>& sm, Kokkos::View<double*> sphi) {
    const double h2 = h * h;
    constexpr bool host_space = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
    if constexpr (host_space) {
        Kokkos::parallel_for("fmm_p2p_pot_host", Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>>(0, nl),
            KOKKOS_LAMBDA(int q_leaf) {
            const int c = leaves(q_leaf), ib0 = cbeg(c), ib1 = cend(c);
            bool any_active = false;
            for (int i = ib0; i < ib1; i++) if (sorig(i) >= s_i0 && sorig(i) < s_i1) { any_active = true; break; }
            if (!any_active) return;
            constexpr int LC = 128;
            if (ib1 - ib0 <= LC && !is_spline) {
                double spa[LC], cpa[LC];
                const int ni = ib1 - ib0;
                for (int u = 0; u < ni; u++) spa[u] = cpa[u] = 0.0;
                for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                    const int sc = near_idx(q), jb0 = cbeg(sc), jb1 = cend(sc);
                    for (int u = 0; u < ni; u++) {
                        const int i = ib0 + u;
                        if (sorig(i) < s_i0 || sorig(i) >= s_i1) continue;
                        const double xi = sx(i), yi = sy(i), zi = sz(i);
                        double bp = 0.0;
                        if (sc == c) {
                            for (int j = jb0; j < jb1; j++) {
                                const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                                const double r2 = (j != i) ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                bp += ((j != i) ? sm(j) : 0.0) / Kokkos::sqrt(r2);
                            }
                        } else {
                            #pragma omp simd reduction(+:bp)
                            for (int j = jb0; j < jb1; j++) {
                                const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                                bp += sm(j) / Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
                            }
                        }
                        double yv = bp - cpa[u], tv = spa[u] + yv; cpa[u] = (tv - spa[u]) - yv; spa[u] = tv;
                    }
                }
                for (int u = 0; u < ni; u++) {
                    const int i = ib0 + u;
                    if (sorig(i) >= s_i0 && sorig(i) < s_i1) sphi(i) = -G * (spa[u] - cpa[u]);
                }
                return;
            }
            for (int i = ib0; i < ib1; i++) {
                if (sorig(i) < s_i0 || sorig(i) >= s_i1) continue;
                sphi(i) = p2p_sink_pot(i, c, G, h, h2, is_spline, sx, sy, sz, sm, cbeg, cend, near_ptr, near_idx);
            }
        });
    } else {
        if (is_spline) {
            launch_fmm_p2p_pot_gpu<true>(nl, s_i0, s_i1, G, h, h2,
                leaves.data(), cbeg.data(), cend.data(), near_ptr.data(), near_idx.data(), sorig.data(),
                sx.data(), sy.data(), sz.data(), sm.data(), sphi.data());
        } else {
            launch_fmm_p2p_pot_gpu<false>(nl, s_i0, s_i1, G, h, h2,
                leaves.data(), cbeg.data(), cend.data(), near_ptr.data(), near_idx.data(), sorig.data(),
                sx.data(), sy.data(), sz.data(), sm.data(), sphi.data());
        }
    }
}

inline void launch_fmm_p2p_acc(
    int nl, int s_i0, int s_i1, double G, int ktype, double h, bool is_spline, bool cross_mode, bool has_sid, bool has_cid,
    const Kokkos::View<int*>& leaves, const Kokkos::View<int*>& cbeg, const Kokkos::View<int*>& cend,
    const Kokkos::View<int*>& near_ptr, const Kokkos::View<int*>& near_idx, const Kokkos::View<int*>& sorig,
    const Kokkos::View<double*>& sx, const Kokkos::View<double*>& sy, const Kokkos::View<double*>& sz,
    const Kokkos::View<double*>& sm, const Kokkos::View<int*>& ssid, const Kokkos::View<int*>& scid,
    const Kokkos::View<int*>& sgrp, Kokkos::View<double*> ax, Kokkos::View<double*> ay, Kokkos::View<double*> az) {
    const double h2 = h * h;
    constexpr bool host_space = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
    if constexpr (host_space) {
        Kokkos::parallel_for("fmm_p2p_host", Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>>(0, nl),
            KOKKOS_LAMBDA(int q_leaf) {
            const int c = leaves(q_leaf), ib0 = cbeg(c), ib1 = cend(c);
            bool any_active = false;
            for (int i = ib0; i < ib1; i++) if (sorig(i) >= s_i0 && sorig(i) < s_i1) { any_active = true; break; }
            if (!any_active) return;
            constexpr int LC = 128;
            if (ib1 - ib0 <= LC && !is_spline && !cross_mode && !has_sid && !has_cid) {
                double sxa[LC], sya[LC], sza[LC], cx[LC], cy[LC], cz2[LC];
                const int ni = ib1 - ib0;
                for (int u = 0; u < ni; u++) sxa[u] = sya[u] = sza[u] = cx[u] = cy[u] = cz2[u] = 0.0;
                for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                    const int sc = near_idx(q), jb0 = cbeg(sc), jb1 = cend(sc);
                    for (int u = 0; u < ni; u++) {
                        const int i = ib0 + u;
                        if (sorig(i) < s_i0 || sorig(i) >= s_i1) continue;
                        const double xi = sx(i), yi = sy(i), zi = sz(i);
                        double bx = 0.0, by = 0.0, bz = 0.0;
                        if (sc == c) {
                            for (int j = jb0; j < jb1; j++) {
                                const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                                const double r2 = (j != i) ? (dx * dx + dy * dy + dz * dz) : 1.0;
                                const double ir = 1.0 / Kokkos::sqrt(r2);
                                const double g = ((j != i) ? sm(j) : 0.0) * (ir * ir * ir);
                                bx += g * dx; by += g * dy; bz += g * dz;
                            }
                        } else {
                            #pragma omp simd reduction(+:bx,by,bz)
                            for (int j = jb0; j < jb1; j++) {
                                const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                                const double r2 = dx * dx + dy * dy + dz * dz;
                                const double ir = 1.0 / std::sqrt(r2);
                                const double g = sm(j) * (ir * ir * ir);
                                bx += g * dx; by += g * dy; bz += g * dz;
                            }
                        }
                        double yv = bx - cx[u], tv = sxa[u] + yv; cx[u] = (tv - sxa[u]) - yv; sxa[u] = tv;
                        yv = by - cy[u]; tv = sya[u] + yv; cy[u] = (tv - sya[u]) - yv; sya[u] = tv;
                        yv = bz - cz2[u]; tv = sza[u] + yv; cz2[u] = (tv - sza[u]) - yv; sza[u] = tv;
                    }
                }
                for (int u = 0; u < ni; u++) {
                    const int i = ib0 + u;
                    if (sorig(i) >= s_i0 && sorig(i) < s_i1) {
                        ax(i) = G * (sxa[u] - cx[u]); ay(i) = G * (sya[u] - cy[u]); az(i) = G * (sza[u] - cz2[u]);
                    }
                }
                return;
            }
            for (int i = ib0; i < ib1; i++) {
                if (sorig(i) < s_i0 || sorig(i) >= s_i1) continue;
                p2p_sink_acc(i, c, G, ktype, h, h2, is_spline, cross_mode, sx, sy, sz, sm, ssid, scid, sgrp,
                             cbeg, cend, near_ptr, near_idx, ax(i), ay(i), az(i));
            }
        });
    } else {
        auto run = [&](auto spl_tag, auto sid_tag, auto crs_tag, auto cid_tag) {
            launch_fmm_p2p_acc_gpu<decltype(spl_tag)::value, decltype(sid_tag)::value,
                                   decltype(crs_tag)::value, decltype(cid_tag)::value>(
                nl, s_i0, s_i1, G, ktype, h, h2, cross_mode,
                leaves.data(), cbeg.data(), cend.data(), near_ptr.data(), near_idx.data(), sorig.data(),
                sx.data(), sy.data(), sz.data(), sm.data(), ssid.data(), scid.data(), sgrp.data(),
                ax.data(), ay.data(), az.data());
        };
        std::false_type F; std::true_type T;
        if (!is_spline && !has_sid && !cross_mode && !has_cid)      run(F, F, F, F);
        else if (!is_spline && has_sid && !cross_mode && !has_cid)  run(F, T, F, F);
        else if (!is_spline && has_sid && cross_mode && !has_cid)   run(F, T, T, F);
        else if (!is_spline && !has_sid && cross_mode && !has_cid)  run(F, F, T, F);
        else if (!is_spline)                                        run(F, T, T, T);
        else                                                        run(T, T, T, T);
    }
}

inline void launch_fmm_p2p_grad(
    int nl, int s_i0, int s_i1, double G, int ktype, double h, bool is_spline, bool cross_mode, bool has_sid, bool has_cid,
    const Kokkos::View<int*>& leaves, const Kokkos::View<int*>& cbeg, const Kokkos::View<int*>& cend,
    const Kokkos::View<int*>& near_ptr, const Kokkos::View<int*>& near_idx, const Kokkos::View<int*>& sorig,
    const Kokkos::View<double*>& sx, const Kokkos::View<double*>& sy, const Kokkos::View<double*>& sz,
    const Kokkos::View<double*>& sm, const Kokkos::View<double*>& sw,
    const Kokkos::View<double*>& sax, const Kokkos::View<double*>& say, const Kokkos::View<double*>& saz,
    const Kokkos::View<int*>& ssid, const Kokkos::View<int*>& scid, const Kokkos::View<int*>& sgrp,
    Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz) {
    const double h2 = h * h;
    constexpr bool host_space = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
    if constexpr (host_space) {
        Kokkos::parallel_for("fmm_grad_p2p_host", Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>>(0, nl),
            KOKKOS_LAMBDA(int q_leaf) {
            const int c = leaves(q_leaf), ib0 = cbeg(c), ib1 = cend(c);
            for (int i = ib0; i < ib1; i++) {
                if (sorig(i) < s_i0 || sorig(i) >= s_i1) continue;
                double sxa = 0.0, sya = 0.0, sza = 0.0, cx = 0.0, cy = 0.0, cz2 = 0.0;
                const double xi = sx(i), yi = sy(i), zi = sz(i);
                const double wi = sw(i), axi = wi * sax(i), ayi = wi * say(i), azi = wi * saz(i);
                const int si = ssid(i), ci = scid(i), gi = sgrp(i);
                for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                    const int sc = near_idx(q);
                    double bx = 0.0, by = 0.0, bz = 0.0;
                    if (sc != c && !is_spline && !cross_mode && !has_sid && !has_cid) {
                        #pragma omp simd reduction(+:bx,by,bz)
                        for (int j = cbeg(sc); j < cend(sc); j++) {
                            const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                            const double wj = sw(j);
                            const double dax = wj * sax(j) - axi, day = wj * say(j) - ayi, daz = wj * saz(j) - azi;
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            const double ir = 1.0 / std::sqrt(r2), ir2 = ir * ir, g = ir2 * ir, kv = -3.0 * g * ir2;
                            const double mj = sm(j), rda = dx * dax + dy * day + dz * daz;
                            bx += mj * (g * dax + kv * rda * dx);
                            by += mj * (g * day + kv * rda * dy);
                            bz += mj * (g * daz + kv * rda * dz);
                        }
                    } else {
                        p2p_sink_grad_pair(i, c, sc, ktype, h, h2, is_spline, cross_mode, xi, yi, zi, axi, ayi, azi,
                                           si, ci, gi, sx, sy, sz, sm, sw, sax, say, saz, ssid, scid, sgrp, cbeg, cend, bx, by, bz);
                    }
                    double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
                    yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
                    yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
                }
                gx(i) += G * (sxa - cx); gy(i) += G * (sya - cy); gz(i) += G * (sza - cz2);
            }
        });
    } else {
        auto run = [&](auto spl_tag, auto sid_tag, auto crs_tag, auto cid_tag) {
            launch_fmm_p2p_grad_gpu<decltype(spl_tag)::value, decltype(sid_tag)::value,
                                    decltype(crs_tag)::value, decltype(cid_tag)::value>(
                nl, s_i0, s_i1, G, ktype, h, h2, cross_mode,
                leaves.data(), cbeg.data(), cend.data(), near_ptr.data(), near_idx.data(), sorig.data(),
                sx.data(), sy.data(), sz.data(), sm.data(), sw.data(), sax.data(), say.data(), saz.data(),
                ssid.data(), scid.data(), sgrp.data(), gx.data(), gy.data(), gz.data());
        };
        std::false_type F; std::true_type T;
        if (!is_spline && !has_sid && !cross_mode && !has_cid)      run(F, F, F, F);
        else if (!is_spline && has_sid && !cross_mode && !has_cid)  run(F, T, F, F);
        else if (!is_spline && has_sid && cross_mode && !has_cid)   run(F, T, T, F);
        else if (!is_spline && !has_sid && cross_mode && !has_cid)  run(F, F, T, F);
        else if (!is_spline)                                        run(F, T, T, T);
        else                                                        run(T, T, T, T);
    }
}

}  // namespace fmm_detail
