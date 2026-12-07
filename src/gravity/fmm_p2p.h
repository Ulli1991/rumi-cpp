#pragma once
// Unified host-SIMD & Kokkos-device near-field P2P kernels for conservative FMM potential,
// acceleration, and Rantala (2021) Pass-2 FSI gradient Jacobian contraction.

#include "fmm_harmonics.h"
#include <type_traits>

namespace fmm_detail {

// Single-sink P2P potential accumulation (shared between host spline path and GPU TeamPolicy; sums all j != i)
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
            const double wpot = (!is_spline || r2 >= h2) ? (1.0 / Kokkos::sqrt(r2)) : soft.spline_w(r2);
            bp += (w ? sm(j) : 0.0) * wpot;
        }
        double yv = bp - cpa, tv = spa + yv; cpa = (tv - spa) - yv; spa = tv;
    }
    return -G * (spa - cpa);
}

// Single-sink general P2P acceleration accumulation (shared between host general path and GPU TeamPolicy)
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
            const double g = (w ? sm(j) : 0.0) * ((!is_spline || r2 >= h2) ? (1.0 / (r2 * Kokkos::sqrt(r2))) : kernel_g(r2, ktype, h));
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

// Single-sink general Pass-2 P2P Hessian contraction (shared between host and GPU TeamPolicy)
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
            const double ir = 1.0 / Kokkos::sqrt(r2), ir2 = ir * ir;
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
        constexpr int TEAM_SZ = 64;
        constexpr int CHUNK = 64;
        using team_policy = Kokkos::TeamPolicy<>;
        using member = team_policy::member_type;
        using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
        using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
        const size_t shmem = 4 * SD::shmem_size(CHUNK);
        const Softening soft{1, 0.0, h};
        Kokkos::parallel_for("fmm_p2p_pot",
            team_policy(nl, TEAM_SZ).set_scratch_size(0, Kokkos::PerTeam(shmem)),
            KOKKOS_LAMBDA(const member& t) {
            const int c = leaves(t.league_rank());
            const int ib0 = cbeg(c), ib1 = cend(c), ni = ib1 - ib0;
            const int tr = t.team_rank();
            if (ni > TEAM_SZ) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, ib0, ib1), [&](int i) {
                    if (sorig(i) < s_i0 || sorig(i) >= s_i1) return;
                    sphi(i) = p2p_sink_pot(i, c, G, h, h2, is_spline, sx, sy, sz, sm, cbeg, cend, near_ptr, near_idx);
                });
                return;
            }
            const int i = ib0 + tr;
            const bool active = (tr < ni) && (sorig(i) >= s_i0) && (sorig(i) < s_i1);
            const double xi = active ? sx(i) : 0.0;
            const double yi = active ? sy(i) : 0.0;
            const double zi = active ? sz(i) : 0.0;
            double spa = 0.0, cpa = 0.0;
            SD tx(t.team_scratch(0), CHUNK), ty(t.team_scratch(0), CHUNK);
            SD tz(t.team_scratch(0), CHUNK), tm(t.team_scratch(0), CHUNK);
            for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                const int sc = near_idx(q), jb0 = cbeg(sc), jb1 = cend(sc);
                double bp = 0.0;
                for (int base = jb0; base < jb1; base += CHUNK) {
                    const int cnt = (jb1 - base < CHUNK) ? (jb1 - base) : CHUNK;
                    if (tr < cnt) {
                        const int j = base + tr;
                        tx(tr) = sx(j); ty(tr) = sy(j); tz(tr) = sz(j); tm(tr) = sm(j);
                    }
                    t.team_barrier();
                    if (active) {
                        for (int k = 0; k < cnt; k++) {
                            const int j = base + k;
                            const bool w = (j != i);
                            const double dx = tx(k) - xi, dy = ty(k) - yi, dz = tz(k) - zi;
                            const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                            const double wpot = (!is_spline || r2 >= h2) ? (1.0 / Kokkos::sqrt(r2)) : soft.spline_w(r2);
                            bp += (w ? tm(k) : 0.0) * wpot;
                        }
                    }
                    t.team_barrier();
                }
                if (active) {
                    double yv = bp - cpa, tv = spa + yv; cpa = (tv - spa) - yv; spa = tv;
                }
            }
            if (active) sphi(i) = -G * (spa - cpa);
        });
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
                    if (sorig(i) < s_i0 || sorig(i) >= s_i1) continue;
                    ax(i) = G * (sxa[u] - cx[u]); ay(i) = G * (sya[u] - cy[u]); az(i) = G * (sza[u] - cz2[u]);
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
        constexpr int TEAM_SZ = 64;
        constexpr int CHUNK = 64;
        using team_policy = Kokkos::TeamPolicy<>;
        using member = team_policy::member_type;
        using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
        using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
        using SI = Kokkos::View<int*, scratch, Kokkos::MemoryUnmanaged>;
        const size_t shmem = 4 * SD::shmem_size(CHUNK) + 3 * SI::shmem_size(CHUNK);
        Kokkos::parallel_for("fmm_p2p",
            team_policy(nl, TEAM_SZ).set_scratch_size(0, Kokkos::PerTeam(shmem)),
            KOKKOS_LAMBDA(const member& t) {
            const int c = leaves(t.league_rank());
            const int ib0 = cbeg(c), ib1 = cend(c), ni = ib1 - ib0;
            const int tr = t.team_rank();
            if (ni > TEAM_SZ) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, ib0, ib1), [&](int i) {
                    if (sorig(i) < s_i0 || sorig(i) >= s_i1) return;
                    p2p_sink_acc(i, c, G, ktype, h, h2, is_spline, cross_mode, sx, sy, sz, sm, ssid, scid, sgrp,
                                 cbeg, cend, near_ptr, near_idx, ax(i), ay(i), az(i));
                });
                return;
            }
            const int i = ib0 + tr;
            const bool active = (tr < ni) && (sorig(i) >= s_i0) && (sorig(i) < s_i1);
            const double xi = active ? sx(i) : 0.0;
            const double yi = active ? sy(i) : 0.0;
            const double zi = active ? sz(i) : 0.0;
            const int si = active ? ssid(i) : -1;
            const int ci = active ? scid(i) : -1;
            const int gi = active ? sgrp(i) : 0;
            double sxa = 0.0, sya = 0.0, sza = 0.0, cx = 0.0, cy = 0.0, cz2 = 0.0;
            SD tx(t.team_scratch(0), CHUNK), ty(t.team_scratch(0), CHUNK);
            SD tz(t.team_scratch(0), CHUNK), tm(t.team_scratch(0), CHUNK);
            SI tsid(t.team_scratch(0), CHUNK), tcid(t.team_scratch(0), CHUNK), tgrp(t.team_scratch(0), CHUNK);
            for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                const int sc = near_idx(q), jb0 = cbeg(sc), jb1 = cend(sc);
                double bx = 0.0, by = 0.0, bz = 0.0;
                for (int base = jb0; base < jb1; base += CHUNK) {
                    const int cnt = (jb1 - base < CHUNK) ? (jb1 - base) : CHUNK;
                    if (tr < cnt) {
                        const int j = base + tr;
                        tx(tr) = sx(j); ty(tr) = sy(j); tz(tr) = sz(j); tm(tr) = sm(j);
                        tsid(tr) = has_sid ? ssid(j) : -1;
                        tcid(tr) = has_cid ? scid(j) : -1;
                        tgrp(tr) = cross_mode ? sgrp(j) : 0;
                    }
                    t.team_barrier();
                    if (active) {
                        for (int k = 0; k < cnt; k++) {
                            const int j = base + k;
                            const bool w = (j != i) && (!cross_mode || (tgrp(k) != gi)) &&
                                           !((si >= 0) && (tsid(k) == si)) && !((ci >= 0) && (tcid(k) == ci));
                            const double dx = tx(k) - xi, dy = ty(k) - yi, dz = tz(k) - zi;
                            const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                            const double g = (w ? tm(k) : 0.0) * ((!is_spline || r2 >= h2) ? (1.0 / (r2 * Kokkos::sqrt(r2)))
                                                                                           : kernel_g(r2, ktype, h));
                            bx += g * dx; by += g * dy; bz += g * dz;
                        }
                    }
                    t.team_barrier();
                }
                if (active) {
                    double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
                    yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
                    yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
                }
            }
            if (active) {
                ax(i) = G * (sxa - cx); ay(i) = G * (sya - cy); az(i) = G * (sza - cz2);
            }
        });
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
        constexpr int TEAM_SZ = 64;
        constexpr int CHUNK = 64;
        using team_policy = Kokkos::TeamPolicy<>;
        using member = team_policy::member_type;
        using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
        using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
        using SI = Kokkos::View<int*, scratch, Kokkos::MemoryUnmanaged>;
        const size_t shmem = 7 * SD::shmem_size(CHUNK) + 3 * SI::shmem_size(CHUNK);
        Kokkos::parallel_for("fmm_grad_p2p",
            team_policy(nl, TEAM_SZ).set_scratch_size(0, Kokkos::PerTeam(shmem)),
            KOKKOS_LAMBDA(const member& t) {
            const int c = leaves(t.league_rank());
            const int ib0 = cbeg(c), ib1 = cend(c), ni = ib1 - ib0;
            const int tr = t.team_rank();
            if (ni > TEAM_SZ) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, ib0, ib1), [&](int i) {
                    if (sorig(i) < s_i0 || sorig(i) >= s_i1) return;
                    double sxa = 0.0, sya = 0.0, sza = 0.0, cx = 0.0, cy = 0.0, cz2 = 0.0;
                    const double xi = sx(i), yi = sy(i), zi = sz(i);
                    const double wi = sw(i), axi = wi * sax(i), ayi = wi * say(i), azi = wi * saz(i);
                    const int si = ssid(i), ci = scid(i), gi = sgrp(i);
                    for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                        const int sc = near_idx(q);
                        double bx = 0.0, by = 0.0, bz = 0.0;
                        p2p_sink_grad_pair(i, c, sc, ktype, h, h2, is_spline, cross_mode, xi, yi, zi, axi, ayi, azi,
                                           si, ci, gi, sx, sy, sz, sm, sw, sax, say, saz, ssid, scid, sgrp, cbeg, cend, bx, by, bz);
                        double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
                        yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
                        yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
                    }
                    gx(i) += G * (sxa - cx); gy(i) += G * (sya - cy); gz(i) += G * (sza - cz2);
                });
                return;
            }
            const int i = ib0 + tr;
            const bool active = (tr < ni) && (sorig(i) >= s_i0) && (sorig(i) < s_i1);
            const double xi = active ? sx(i) : 0.0;
            const double yi = active ? sy(i) : 0.0;
            const double zi = active ? sz(i) : 0.0;
            const double wi = active ? sw(i) : 0.0;
            const double axi = active ? wi * sax(i) : 0.0;
            const double ayi = active ? wi * say(i) : 0.0;
            const double azi = active ? wi * saz(i) : 0.0;
            const int si = active ? ssid(i) : -1;
            const int ci = active ? scid(i) : -1;
            const int gi = active ? sgrp(i) : 0;
            double sxa = 0.0, sya = 0.0, sza = 0.0, cx = 0.0, cy = 0.0, cz2 = 0.0;
            SD tx(t.team_scratch(0), CHUNK), ty(t.team_scratch(0), CHUNK), tz(t.team_scratch(0), CHUNK), tm(t.team_scratch(0), CHUNK);
            SD twax(t.team_scratch(0), CHUNK), tway(t.team_scratch(0), CHUNK), twaz(t.team_scratch(0), CHUNK);
            SI tsid(t.team_scratch(0), CHUNK), tcid(t.team_scratch(0), CHUNK), tgrp(t.team_scratch(0), CHUNK);
            for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                const int sc = near_idx(q), jb0 = cbeg(sc), jb1 = cend(sc);
                double bx = 0.0, by = 0.0, bz = 0.0;
                for (int base = jb0; base < jb1; base += CHUNK) {
                    const int cnt = (jb1 - base < CHUNK) ? (jb1 - base) : CHUNK;
                    if (tr < cnt) {
                        const int j = base + tr;
                        const double wj = sw(j);
                        tx(tr) = sx(j); ty(tr) = sy(j); tz(tr) = sz(j); tm(tr) = sm(j);
                        twax(tr) = wj * sax(j); tway(tr) = wj * say(j); twaz(tr) = wj * saz(j);
                        tsid(tr) = has_sid ? ssid(j) : -1;
                        tcid(tr) = has_cid ? scid(j) : -1;
                        tgrp(tr) = cross_mode ? sgrp(j) : 0;
                    }
                    t.team_barrier();
                    if (active) {
                        for (int k = 0; k < cnt; k++) {
                            const int j = base + k;
                            const bool w = (j != i) && (!cross_mode || (tgrp(k) != gi)) &&
                                           !((si >= 0) && (tsid(k) == si)) && !((ci >= 0) && (tcid(k) == ci));
                            const double dx = tx(k) - xi, dy = ty(k) - yi, dz = tz(k) - zi;
                            const double dax = w ? (twax(k) - axi) : 0.0;
                            const double day = w ? (tway(k) - ayi) : 0.0;
                            const double daz = w ? (twaz(k) - azi) : 0.0;
                            const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                            double g = 0.0, kv = 0.0;
                            if (!is_spline || r2 >= h2) {
                                const double ir = 1.0 / Kokkos::sqrt(r2), ir2 = ir * ir;
                                g = ir2 * ir; kv = -3.0 * g * ir2;
                            } else {
                                kernel_gk(r2, ktype, h, g, kv);
                            }
                            const double mj = w ? tm(k) : 0.0;
                            const double rda = dx * dax + dy * day + dz * daz;
                            bx += mj * (g * dax + kv * rda * dx);
                            by += mj * (g * day + kv * rda * dy);
                            bz += mj * (g * daz + kv * rda * dz);
                        }
                    }
                    t.team_barrier();
                }
                if (active) {
                    double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
                    yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
                    yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
                }
            }
            if (active) {
                gx(i) += G * (sxa - cx); gy(i) += G * (sya - cy); gz(i) += G * (sza - cz2);
            }
        });
    }
}

}  // namespace fmm_detail
