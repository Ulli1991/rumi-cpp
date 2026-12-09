// Phase 3 Locally Essential Tree (LET) distributed solid-harmonic FMM over DomainParticles.
// See src/gravity/fmm_let.h and docs/VIPER_1E8_ARCHITECTURE.md.

#include "fmm_let.h"
#include "fmm_harmonics.h"
#include "fmm_p2p.h"
#include "scratch_arena.h"
#include <Kokkos_Sort.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using namespace fmm_detail;

double let_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T>
void let_ensure(Kokkos::View<T*>& v, size_t n, const char*) {
    const size_t sz = std::max<size_t>(1, n);
    if (v.extent(0) < sz) v = ScratchArena::global().view_1d<T>(sz);
}

struct LetParticlePkt {
    double x = 0.0, y = 0.0, z = 0.0, m = 0.0;
    int sid = -1;
    int grp = 0;
};

struct LetAccPkt {
    double ax = 0.0, ay = 0.0, az = 0.0;
};

struct LetCellHdr {
    int orig_id = 0;        // cell index on owning rank
    int parent_orig = -1;   // parent cell index on owning rank (-1 for rank root)
    int n_children = 0;     // 0 if true leaf on owning rank, >0 if internal cell
    int is_leaf = 0;        // 1 if true leaf on owning rank
    double cz[4] = {0.0, 0.0, 0.0, 0.0};   // (zx, zy, zz, rmax)
};

struct LetWorkspace {
    int p = -1;
    DevCSR fx90, fxm90, bx90, bxm90;
    Kokkos::View<double*> fact;
    Kokkos::View<int*> pair_n, pair_m, tri_k, tri_l;

    // Combined local + imported LET arrays on device
    Kokkos::View<uint64_t*> keys;
    Kokkos::View<int*> perm, inv_perm, sorig, leaf_of;
    Kokkos::View<double*> sx, sy, sz, sm;
    Kokkos::View<int*> ssid, scid, sgrp;
    Kokkos::View<double*> ax, ay, az, sphi;
    Kokkos::View<double*> sax, say, saz, sw, gx, gy, gz;

    Kokkos::View<int*> cbeg, cend, cparent, cfirst, cnchild, cmin_cid, cmax_cid, leaves;
    Kokkos::View<double*[4], Kokkos::LayoutRight> gbox, cz;
    Kokkos::View<int*[8]> oct_end;
    Kokkos::View<int*> child_off;
    Kokkos::View<double**, Kokkos::LayoutRight> M, M1, L;
    Kokkos::View<int*> far_cnt, near_cnt, far_ptr, far_idx, near_ptr, near_idx;

    void release_scratch() {
        keys = Kokkos::View<uint64_t*>();
        perm = inv_perm = sorig = leaf_of = ssid = scid = sgrp = Kokkos::View<int*>();
        sx = sy = sz = sm = ax = ay = az = sphi = sax = say = saz = sw = gx = gy = gz = Kokkos::View<double*>();
        cbeg = cend = cparent = cfirst = cnchild = cmin_cid = cmax_cid = leaves = child_off = Kokkos::View<int*>();
        gbox = cz = Kokkos::View<double*[4], Kokkos::LayoutRight>();
        oct_end = Kokkos::View<int*[8]>();
        M = M1 = L = Kokkos::View<double**, Kokkos::LayoutRight>();
        far_cnt = near_cnt = far_ptr = far_idx = near_ptr = near_idx = Kokkos::View<int*>();
    }
};

LetWorkspace* g_let = nullptr;

void setup_let_tables(LetWorkspace& W, int p) {
    if (W.p == p) return;
    W.p = p;
    std::vector<std::vector<sc>> Sx(p + 1), Sxm(p + 1);
    for (int n = 0; n <= p; n++) {
        Sx[n] = rotation_x(n, M_PI / 2.0);
        Sxm[n] = rotation_x(n, -M_PI / 2.0);
    }
    W.fx90 = to_dev(real_map(p, Sx, false), "let_fx90");
    W.fxm90 = to_dev(real_map(p, Sxm, false), "let_fxm90");
    W.bx90 = to_dev(real_map(p, Sx, true), "let_bx90");
    W.bxm90 = to_dev(real_map(p, Sxm, true), "let_bxm90");
    W.fact = Kokkos::View<double*>("let_fact", 2 * p + 2);
    auto hf = Kokkos::create_mirror_view(W.fact);
    hf(0) = 1.0;
    for (int j = 1; j < 2 * p + 2; j++) hf(j) = hf(j - 1) * j;
    Kokkos::deep_copy(W.fact, hf);

    std::vector<int> pn, pm, tk, tl;
    for (int n = 1; n <= p; n++) for (int m = 1; m <= n; m++) { pn.push_back(n); pm.push_back(m); }
    for (int k = 0; k <= p; k++) for (int l = 0; l <= k; l++) { tk.push_back(k); tl.push_back(l); }
    auto up = [](const std::vector<int>& v, const char* nm) {
        Kokkos::View<int*> d(nm, std::max<size_t>(1, v.size()));
        auto h = Kokkos::create_mirror_view(d);
        for (size_t i = 0; i < v.size(); i++) h(i) = v[i];
        Kokkos::deep_copy(d, h);
        return d;
    };
    W.pair_n = up(pn, "let_pn"); W.pair_m = up(pm, "let_pm");
    W.tri_k = up(tk, "let_tk");  W.tri_l = up(tl, "let_tl");
}

// Compute canonical quantized global root cube [glo, glo + gsize]^3 across all MPI ranks for slice [i0_loc, i0_loc + n_loc)
void compute_global_fmm_box(const DomainParticles& dom, int i0_loc, int n_loc, bool geometric_centers, double glo[3], double& gsize) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    if (n_loc > 0) {
        const double* __restrict__ xp = dom.local.x.data();
        const double* __restrict__ yp = dom.local.y.data();
        const double* __restrict__ zp = dom.local.z.data();
        Kokkos::parallel_reduce("let_bbox", n_loc,
            KOKKOS_LAMBDA(int ii, double& a0, double& a1, double& a2, double& b0, double& b1, double& b2) {
                const int j = i0_loc + ii;
                const double qx = xp[j], qy = yp[j], qz = zp[j];
                a0 = Kokkos::fmin(a0, qx); a1 = Kokkos::fmin(a1, qy); a2 = Kokkos::fmin(a2, qz);
                b0 = Kokkos::fmax(b0, qx); b1 = Kokkos::fmax(b1, qy); b2 = Kokkos::fmax(b2, qz);
            }, Kokkos::Min<double>(lo[0]), Kokkos::Min<double>(lo[1]), Kokkos::Min<double>(lo[2]),
               Kokkos::Max<double>(hi[0]), Kokkos::Max<double>(hi[1]), Kokkos::Max<double>(hi[2]));
    }
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        double g_lo[3], g_hi[3];
        MPI_CHECK(MPI_Allreduce(lo, g_lo, 3, MPI_DOUBLE, MPI_MIN, MPIComm::comm()));
        MPI_CHECK(MPI_Allreduce(hi, g_hi, 3, MPI_DOUBLE, MPI_MAX, MPIComm::comm()));
        for (int d = 0; d < 3; d++) { lo[d] = g_lo[d]; hi[d] = g_hi[d]; }
    }
#endif
    if (lo[0] > hi[0]) {
        glo[0] = glo[1] = glo[2] = 0.0;
        gsize = 1.0;
        return;
    }
    const double raw_span = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    double size = raw_span * (1.0 + 1e-9) + 1e-300;
    if (geometric_centers && raw_span > 0.0) {
        int exp_q = 0;
        std::frexp(raw_span, &exp_q);
        const double q_box = std::ldexp(1.0, exp_q - 5);
        for (int d = 0; d < 3; d++) {
            lo[d] = std::floor(lo[d] / q_box - 1.0) * q_box;
            hi[d] = std::ceil(hi[d] / q_box + 1.0) * q_box;
        }
        const double sp = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
        const int k2 = (int)std::ceil(std::log2(std::max(1.0, sp / q_box)));
        size = std::ldexp(q_box, k2);
    }
    glo[0] = lo[0]; glo[1] = lo[1]; glo[2] = lo[2];
    gsize = size;
}

// Dual-tree MAC test: returns true if ALL pairs between local tree `loc` (rooted at 0) and remote cell `rc`
// are well-separated (accepted by MAC), false if `rc` must be opened (or its leaf particles imported if `rc` is a leaf).
// Also marks `need_multipole = true` if at least one local cell accepted `rc` via MAC!
struct RemoteCellHost {
    int orig_id = 0;
    int parent_idx = -1;
    int first_child = -1;
    int n_children = 0;
    bool is_true_leaf = false;
    double cz[4] = {0.0, 0.0, 0.0, 0.0};
};

struct LocalCellHost {
    int first_child = -1;
    int n_children = 0;
    double cz[4] = {0.0, 0.0, 0.0, 0.0};
};

// Traverse local tree vs remote cell `rc` to decide:
//   - `must_open_remote`: at least one local cell could NOT accept `rc` via MAC (and if `rc` is a leaf, local leaf needs P2P)
//   - `used_as_multipole`: at least one local cell ACCEPTED `rc` via MAC
void classify_remote_cell_vs_local_tree(const std::vector<LocalCellHost>& loc_cells,
                                        const double rc_cz[4], bool rc_is_leaf,
                                        double theta_mac, double min_sep,
                                        bool& must_open_remote, bool& used_as_multipole) {
    must_open_remote = false;
    used_as_multipole = false;
    if (loc_cells.empty()) return;

    // Triangle-inequality pruned walk over `loc_cells`: if every possible subcell inside sphere (L.cz, rl)
    // satisfies MAC against `rc` (`2*rl + rr < theta_mac*(dist - rl)` and `dist - 2*rl - rr > min_sep`), prune the
    // entire local subtree in O(1); otherwise descend to test local children accurately.
    std::vector<int> stack;
    stack.reserve(128);
    stack.push_back(0);
    const double rx = rc_cz[0], ry = rc_cz[1], rz = rc_cz[2], rr = rc_cz[3];

    while (!stack.empty()) {
        const int lc = stack.back();
        stack.pop_back();
        const auto& L = loc_cells[lc];
        const double dx = L.cz[0] - rx, dy = L.cz[1] - ry, dz = L.cz[2] - rz;
        const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double rl = L.cz[3];
        const bool mac_here = (rl + rr < theta_mac * dist && dist - rl - rr > min_sep);
        if (mac_here) {
            used_as_multipole = true;
            if ((dist > rl) && (2.0 * rl + rr < theta_mac * (dist - rl)) && (dist - 2.0 * rl - rr > min_sep)) continue;
        } else if (L.n_children == 0 || !rc_is_leaf) {
            must_open_remote = true;
        }
        for (int k = 0; k < L.n_children; k++) {
            stack.push_back(L.first_child + k);
        }
    }
}

struct LetDualCount {
    int nf = 0, nn = 0;
    KOKKOS_INLINE_FUNCTION LetDualCount& operator+=(const LetDualCount& o) { nf += o.nf; nn += o.nn; return *this; }
};

template <int P_CAP>
void fmm_let_run_core_p(DomainParticles& dom, int i0_loc, int n_loc, int cross_split_loc,
                        const FmmParams& prm,
                        bool want_acc, bool want_grad, bool want_pot, double coeff_dt2,
                        Kokkos::View<double*> ogx, Kokkos::View<double*> ogy, Kokkos::View<double*> ogz,
                        Kokkos::View<double*> ophi, FmmLetStats* out_stats,
                        bool want_jerk = false,
                        Kokkos::View<double*> ojx = {}, Kokkos::View<double*> ojy = {},
                        Kokkos::View<double*> ojz = {}) {
    constexpr int TRI_CAP = (P_CAP + 1) * (P_CAP + 2) / 2;
    const int n_owned = std::max(0, n_loc);
    const bool cross_mode = (cross_split_loc >= 0);
    if (prm.p > PMAX) Kokkos::abort("fmm_let: p > PMAX");

    // Single-rank fast path: delegate directly to local FMM with zero MPI/packing overhead!
    if (!MPIComm::is_distributed() || MPIComm::size() <= 1) {
        const double t0 = let_now();
        FmmStats fst{};
        FmmParams loc_prm = prm;
        loc_prm.cross_split = cross_mode ? cross_split_loc : -1;
        Kokkos::View<int*> sid_v;
#ifdef ENABLE_COLLISIONAL
        if (dom.local.collisional) sid_v = dom.local.subsystem_id;
#endif
        if (n_owned > 0) {
            if (want_pot && !want_acc && !want_grad && !want_jerk) {
                fmm_potential(dom.local.x, dom.local.y, dom.local.z, dom.local.mass,
                              i0_loc, n_owned, loc_prm, ophi, &fst, i0_loc, n_owned);
            } else if (want_jerk) {
                fmm_accelerations_grad_and_jerk(dom.local.x, dom.local.y, dom.local.z, dom.local.mass, sid_v,
                                                dom.local.vx, dom.local.vy, dom.local.vz,
                                                i0_loc, n_owned, loc_prm, coeff_dt2,
                                                dom.local.ax, dom.local.ay, dom.local.az,
                                                want_grad ? ogx : Kokkos::View<double*>(),
                                                want_grad ? ogy : Kokkos::View<double*>(),
                                                want_grad ? ogz : Kokkos::View<double*>(),
                                                ojx, ojy, ojz, &fst, i0_loc, n_owned);
            } else if (want_grad) {
                fmm_accelerations_and_gradient(dom.local.x, dom.local.y, dom.local.z, dom.local.mass, sid_v,
                                               i0_loc, n_owned, loc_prm, coeff_dt2,
                                               dom.local.ax, dom.local.ay, dom.local.az,
                                               ogx, ogy, ogz, -1, &fst, {}, {}, {}, i0_loc, n_owned);
            } else if (want_acc) {
                fmm_accelerations(dom.local.x, dom.local.y, dom.local.z, dom.local.mass, sid_v,
                                  i0_loc, n_owned, loc_prm, dom.local.ax, dom.local.ay, dom.local.az, &fst, i0_loc, n_owned);
            }
        }
        if (out_stats) {
            out_stats->local_fmm = fst;
            out_stats->n_local_cells = fst.n_cells;
            out_stats->t_eval = let_now() - t0;
        }
        return;
    }

#ifdef USE_MPI
    if (!g_let) g_let = new LetWorkspace;
    LetWorkspace& W = *g_let;
    setup_let_tables(W, prm.p);

    const int p = prm.p;
    const int pg = (prm.p_grad > 0 && prm.p_grad < p) ? prm.p_grad : p;
    const int NR = (p + 1) * (p + 1);
    const int NR_PG = (pg + 1) * (pg + 1);
    const int NT = (p + 1) * (p + 2) / 2;
    const int R = MPIComm::size();
    const int my_rank = MPIComm::rank();
    const double h_soft = (prm.kernel == 2) ? 2.8 * prm.eps : 0.0;
    const double min_sep = std::max(h_soft, prm.min_far_sep);
    const double theta_mac = prm.theta;

    FmmLetStats lst{};
    const double t_start = let_now();
    ScratchArena::ScopedGuard arena_guard(ScratchArena::global(), "fmm_let");
    struct LetScratchReset { LetWorkspace& w; ~LetScratchReset() { w.release_scratch(); } } scratch_reset{W};
    W.release_scratch();

    // =========================================================================
    // PHASE 1: Global root box + rank-local octree & upward Pass-1 multipoles
    // =========================================================================
    double glo[3] = {0.0, 0.0, 0.0}, gsize = 1.0;
    compute_global_fmm_box(dom, i0_loc, n_owned, prm.geometric_centers, glo, gsize);
    const double scale = (double)(1u << MORTON_BITS) / gsize;
    const double lx = glo[0], ly = glo[1], lz = glo[2];

    let_ensure(W.keys, n_owned, "let_keys");
    let_ensure(W.perm, n_owned, "let_perm");
    let_ensure(W.inv_perm, n_owned, "let_inv_perm");
    let_ensure(W.sx, n_owned, "let_sx"); let_ensure(W.sy, n_owned, "let_sy");
    let_ensure(W.sz, n_owned, "let_sz"); let_ensure(W.sm, n_owned, "let_sm");
    let_ensure(W.ssid, n_owned, "let_ssid");
    let_ensure(W.sgrp, n_owned, "let_sgrp");

    bool has_sid = false;
    Kokkos::View<int*> d_sid;
#ifdef ENABLE_COLLISIONAL
    if (dom.local.collisional && dom.local.subsystem_id.extent(0) >= (size_t)(i0_loc + n_owned)) {
        has_sid = true;
        d_sid = dom.local.subsystem_id;
    }
#endif

    if (n_owned > 0) {
        auto px = dom.local.x, py = dom.local.y, pz = dom.local.z, pm = dom.local.mass;
        auto keys = W.keys;
        auto perm = W.perm, inv_perm = W.inv_perm;
        constexpr bool host_exec = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
        if constexpr (host_exec) {
            auto h_px = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(px, Kokkos::make_pair(i0_loc, i0_loc + n_owned)));
            auto h_py = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(py, Kokkos::make_pair(i0_loc, i0_loc + n_owned)));
            auto h_pz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(pz, Kokkos::make_pair(i0_loc, i0_loc + n_owned)));
            auto h_keys = Kokkos::create_mirror_view(Kokkos::subview(keys, Kokkos::make_pair(0, n_owned)));
            auto h_perm = Kokkos::create_mirror_view(Kokkos::subview(perm, Kokkos::make_pair(0, n_owned)));
            std::vector<std::pair<uint64_t, int>> kp(n_owned);
            for (int i = 0; i < n_owned; i++) {
                auto q = [&](double v, double l) {
                    int64_t k = (int64_t)((v - l) * scale);
                    return (uint64_t)(k < 0 ? 0 : (k > (1 << MORTON_BITS) - 1 ? (1 << MORTON_BITS) - 1 : k));
                };
                kp[i] = {spread3(q(h_px(i), lx)) | (spread3(q(h_py(i), ly)) << 1) | (spread3(q(h_pz(i), lz)) << 2), i};
            }
            std::sort(kp.begin(), kp.end());
            for (int i = 0; i < n_owned; i++) {
                h_keys(i) = kp[i].first;
                h_perm(i) = kp[i].second;
            }
            Kokkos::deep_copy(Kokkos::subview(keys, Kokkos::make_pair(0, n_owned)), h_keys);
            Kokkos::deep_copy(Kokkos::subview(perm, Kokkos::make_pair(0, n_owned)), h_perm);
        } else {
            Kokkos::parallel_for("let_loc_keys", n_owned, KOKKOS_LAMBDA(int i) {
                auto q = [&](double v, double l) {
                    int64_t k = (int64_t)((v - l) * scale);
                    return (uint64_t)(k < 0 ? 0 : (k > (1 << MORTON_BITS) - 1 ? (1 << MORTON_BITS) - 1 : k));
                };
                const int gi = i0_loc + i;
                keys(i) = spread3(q(px(gi), lx)) | (spread3(q(py(gi), ly)) << 1) | (spread3(q(pz(gi), lz)) << 2);
                perm(i) = i;
            });
            auto keys_n = Kokkos::subview(keys, Kokkos::make_pair(0, n_owned));
            auto perm_n = Kokkos::subview(perm, Kokkos::make_pair(0, n_owned));
            Kokkos::Experimental::sort_by_key(Kokkos::DefaultExecutionSpace(), keys_n, perm_n);
        }

        auto sx = W.sx, sy = W.sy, sz = W.sz, sm = W.sm;
        auto ssid = W.ssid, sgrp = W.sgrp;
        Kokkos::parallel_for("let_loc_gather", n_owned, KOKKOS_LAMBDA(int k) {
            const int rel = perm(k);
            const int gi = i0_loc + rel;
            inv_perm(rel) = k;
            sx(k) = px(gi); sy(k) = py(gi); sz(k) = pz(gi); sm(k) = pm(gi);
            ssid(k) = has_sid ? d_sid(gi) : -1;
            sgrp(k) = (cross_mode && rel >= cross_split_loc) ? 1 : 0;
        });
    }

    // Build local BFS octree on [0, n_owned)
    int loc_nc = 0, loc_nl = 0;
    std::vector<int> loc_level_start;
    if (n_owned > 0) {
        const size_t init_cap = std::max<size_t>(256, (size_t)(8 * (n_owned / std::max(1, prm.n_leaf)) + 256));
        let_ensure(W.cbeg, init_cap, "let_cbeg"); let_ensure(W.cend, init_cap, "let_cend");
        let_ensure(W.cparent, init_cap, "let_cpar"); let_ensure(W.cfirst, init_cap, "let_cfirst");
        let_ensure(W.cnchild, init_cap, "let_cnch");
        if (W.gbox.extent(0) < init_cap) W.gbox = ScratchArena::global().view_2d_fixed<double, 4>(init_cap);
        {
            auto d_cbeg = W.cbeg, d_cend = W.cend, d_cpar = W.cparent, d_cfirst = W.cfirst, d_cnch = W.cnchild;
            auto d_gbox = W.gbox;
            const double h0 = 0.5 * gsize;
            Kokkos::parallel_for("let_loc_root", 1, KOKKOS_LAMBDA(int) {
                d_cbeg(0) = 0; d_cend(0) = n_owned; d_cpar(0) = -1; d_cfirst(0) = -1; d_cnch(0) = 0;
                d_gbox(0, 0) = lx + h0; d_gbox(0, 1) = ly + h0; d_gbox(0, 2) = lz + h0; d_gbox(0, 3) = h0;
            });
        }
        loc_level_start = {0, 1};
        int c0 = 0, c1 = 1;
        const int leaf_cap = prm.n_leaf;
        auto keys = W.keys;
        for (int lev = 0; lev < MORTON_BITS && c1 > c0; lev++) {
            const int n_cur = c1 - c0;
            if (W.oct_end.extent(0) < (size_t)n_cur) W.oct_end = ScratchArena::global().view_2d_fixed_default<int, 8>(n_cur);
            let_ensure(W.child_off, (size_t)(n_cur + 1), "let_child_off");
            auto d_cbeg = W.cbeg, d_cend = W.cend, d_cfirst = W.cfirst, d_cnch = W.cnchild;
            auto d_oct = W.oct_end;
            auto d_off = W.child_off;
            const int shift = 3 * (MORTON_BITS - 1 - lev);
            int n_next = 0;
            Kokkos::parallel_scan("let_loc_scan", n_cur, KOKKOS_LAMBDA(int i, int& upd, const bool final_pass) {
                const int c = c0 + i;
                const int qb = d_cbeg(c), qe = d_cend(c);
                int cnt = 0;
                if (qe - qb > leaf_cap) {
                    int b = qb;
                    for (int o = 0; o < 8; o++) {
                        int lo_i = b, hi_i = qe;
                        while (lo_i < hi_i) {
                            const int mid = lo_i + ((hi_i - lo_i) >> 1);
                            if (((keys(mid) >> shift) & 7ULL) <= (uint64_t)o) lo_i = mid + 1;
                            else hi_i = mid;
                        }
                        if (final_pass) d_oct(i, o) = lo_i;
                        if (lo_i > b) cnt++;
                        b = lo_i;
                    }
                }
                if (final_pass) {
                    d_off(i) = upd;
                    d_cfirst(c) = cnt > 0 ? (c1 + upd) : -1;
                    d_cnch(c) = cnt;
                    if (i + 1 == n_cur) d_off(n_cur) = upd + cnt;
                }
                upd += cnt;
            }, n_next);
            if (n_next == 0) break;
            const int c2 = c1 + n_next;
            if (W.cbeg.extent(0) < (size_t)c2) {
                const size_t grow = std::max<size_t>((size_t)c2 * 2, 256);
                auto grow1 = [&](Kokkos::View<int*>& v) {
                    auto nv = ScratchArena::global().view_1d<int>(grow);
                    Kokkos::deep_copy(Kokkos::subview(nv, Kokkos::make_pair(0, c1)), Kokkos::subview(v, Kokkos::make_pair(0, c1)));
                    v = nv;
                };
                grow1(W.cbeg); grow1(W.cend); grow1(W.cparent); grow1(W.cfirst); grow1(W.cnchild);
                auto ng = ScratchArena::global().view_2d_fixed<double, 4>(grow);
                Kokkos::deep_copy(Kokkos::subview(ng, Kokkos::make_pair(0, c1), Kokkos::ALL),
                                  Kokkos::subview(W.gbox, Kokkos::make_pair(0, c1), Kokkos::ALL));
                W.gbox = ng;
            }
            auto w_cbeg = W.cbeg, w_cend = W.cend, w_cpar = W.cparent, w_cfirst = W.cfirst, w_cnch = W.cnchild;
            auto w_gbox = W.gbox;
            Kokkos::parallel_for("let_loc_emit", n_cur, KOKKOS_LAMBDA(int i) {
                const int c = c0 + i;
                const int cnt = w_cnch(c);
                if (cnt == 0) return;
                const double cx = w_gbox(c, 0), cy = w_gbox(c, 1), cz0 = w_gbox(c, 2), nh = 0.5 * w_gbox(c, 3);
                int b = w_cbeg(c);
                int ch = c1 + d_off(i);
                for (int o = 0; o < 8; o++) {
                    const int e = d_oct(i, o);
                    if (e > b) {
                        w_cbeg(ch) = b; w_cend(ch) = e; w_cpar(ch) = c;
                        w_cfirst(ch) = -1; w_cnch(ch) = 0;
                        w_gbox(ch, 0) = cx + ((o & 1) ? nh : -nh);
                        w_gbox(ch, 1) = cy + ((o & 2) ? nh : -nh);
                        w_gbox(ch, 2) = cz0 + ((o & 4) ? nh : -nh);
                        w_gbox(ch, 3) = nh;
                        ch++;
                    }
                    b = e;
                }
            });
            c0 = c1; c1 = c2;
            loc_level_start.push_back(c1);
        }
        loc_nc = c1;
        let_ensure(W.leaves, std::max(1, loc_nc), "let_leaves");
        auto d_cnch = W.cnchild, d_leaves = W.leaves;
        Kokkos::parallel_scan("let_loc_leaves", loc_nc, KOKKOS_LAMBDA(int c, int& upd, const bool final_pass) {
            const int is_lf = (d_cnch(c) == 0) ? 1 : 0;
            if (final_pass && is_lf) d_leaves(upd) = c;
            upd += is_lf;
        }, loc_nl);

        if (W.cz.extent(0) < (size_t)loc_nc) W.cz = ScratchArena::global().view_2d_fixed<double, 4>(loc_nc);
        if (W.M.extent(0) < (size_t)loc_nc || (int)W.M.extent(1) != NR) {
            W.M = ScratchArena::global().view_2d<double>(loc_nc, NR);
            W.L = ScratchArena::global().view_2d<double>(loc_nc, NR);
        }
        if (cross_mode && (W.M1.extent(0) < (size_t)loc_nc || (int)W.M1.extent(1) != NR)) {
            W.M1 = ScratchArena::global().view_2d<double>(loc_nc, NR);
        }
        using team_policy = Kokkos::TeamPolicy<>;
        using member = team_policy::member_type;
        auto cbeg = W.cbeg, cend = W.cend, cfirst = W.cfirst, cnch = W.cnchild, leaves = W.leaves;
        auto gbox = W.gbox, cz = W.cz;
        auto sx = W.sx, sy = W.sy, sz = W.sz, sm = W.sm;
        auto sgrp = W.sgrp;
        auto M = W.M, M1 = W.M1;
        if (prm.geometric_centers) {
            Kokkos::parallel_for("let_loc_geom_fixed", team_policy(loc_nc, Kokkos::AUTO), KOKKOS_LAMBDA(const member& t) {
                const int c = t.league_rank(), b = cbeg(c), e = cend(c);
                double mn_x = 1e300, mx_x = -1e300, mn_y = 1e300, mx_y = -1e300, mn_z = 1e300, mx_z = -1e300;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e),
                    [&](int k, double& lx0, double& hx0, double& ly0, double& hy0, double& lz0, double& hz0) {
                        const double xk = sx(k), yk = sy(k), zk = sz(k);
                        if (xk < lx0) lx0 = xk; if (xk > hx0) hx0 = xk;
                        if (yk < ly0) ly0 = yk; if (yk > hy0) hy0 = yk;
                        if (zk < lz0) lz0 = zk; if (zk > hz0) hz0 = zk;
                    },
                    Kokkos::Min<double>(mn_x), Kokkos::Max<double>(mx_x),
                    Kokkos::Min<double>(mn_y), Kokkos::Max<double>(mx_y),
                    Kokkos::Min<double>(mn_z), Kokkos::Max<double>(mx_z));
                const double bx = gbox(c, 0), by = gbox(c, 1), bz = gbox(c, 2), bh = gbox(c, 3);
                const double span_p = Kokkos::fmax(mx_x - mn_x, Kokkos::fmax(mx_y - mn_y, mx_z - mn_z));
                // Snap to tightest enclosing power-of-2 sub-octant when single-child / rank-owned subset occupies < 1/2 of box!
                double zx = bx, zy = by, zz = bz, zh = bh;
                while (zh > 1e-12 * gsize && span_p < 0.999999 * zh) {
                    const double nh = 0.5 * zh;
                    const double nx = zx + ((0.5 * (mn_x + mx_x) >= zx) ? nh : -nh);
                    const double ny = zy + ((0.5 * (mn_y + mx_y) >= zy) ? nh : -nh);
                    const double nz = zz + ((0.5 * (mn_z + mx_z) >= zz) ? nh : -nh);
                    if (mn_x >= nx - nh && mx_x <= nx + nh &&
                        mn_y >= ny - nh && mx_y <= ny + nh &&
                        mn_z >= nz - nh && mx_z <= nz + nh) {
                        zx = nx; zy = ny; zz = nz; zh = nh;
                    } else {
                        break;
                    }
                }
                double r2 = 0.0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e), [&](int k, double& v) {
                    const double dx = sx(k) - zx, dy = sy(k) - zy, dz = sz(k) - zz;
                    const double q = dx * dx + dy * dy + dz * dz;
                    if (q > v) v = q;
                }, Kokkos::Max<double>(r2));
                Kokkos::single(Kokkos::PerTeam(t), [&]() {
                    cz(c, 0) = zx; cz(c, 1) = zy; cz(c, 2) = zz; cz(c, 3) = Kokkos::sqrt(r2);
                });
            });
        } else {
            Kokkos::parallel_for("let_loc_geom_com", team_policy(loc_nc, Kokkos::AUTO), KOKKOS_LAMBDA(const member& t) {
                const int c = t.league_rank(), b = cbeg(c), e = cend(c);
                double mt = 0, mx = 0, my = 0, mz = 0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e), [&](int k, double& a, double& bx, double& by, double& bz) {
                    a += sm(k); bx += sm(k) * sx(k); by += sm(k) * sy(k); bz += sm(k) * sz(k);
                }, mt, mx, my, mz);
                const double zx = mx / mt, zy = my / mt, zz = mz / mt;
                double r2 = 0.0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e), [&](int k, double& v) {
                    const double dx = sx(k) - zx, dy = sy(k) - zy, dz = sz(k) - zz;
                    const double q = dx * dx + dy * dy + dz * dz;
                    if (q > v) v = q;
                }, Kokkos::Max<double>(r2));
                Kokkos::single(Kokkos::PerTeam(t), [&]() {
                    cz(c, 0) = zx; cz(c, 1) = zy; cz(c, 2) = zz; cz(c, 3) = Kokkos::sqrt(r2);
                });
            });
        }

        // Local P2M + M2M upward pass (1 group when !cross_mode, 2 disjoint groups S=0 & F=1 when cross_mode)
        const int n_grp_up = cross_mode ? 2 : 1;
        auto tri_k = W.tri_k, tri_l = W.tri_l;
        constexpr bool host_space_up = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
        for (int grp = 0; grp < n_grp_up; grp++) {
            auto Mg = (grp == 0) ? M : M1;
            Kokkos::deep_copy(Kokkos::subview(Mg, Kokkos::make_pair(0, loc_nc), Kokkos::ALL), 0.0);
            Kokkos::parallel_for("let_loc_p2m", loc_nl, KOKKOS_LAMBDA(int q) {
                const int c = leaves(q);
                kc Y[TRI_CAP];
                double* Mc = &Mg(c, 0);
                for (int k = cbeg(c); k < cend(c); k++) {
                    if (cross_mode && sgrp(k) != grp) continue;
                    reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                    for (int nn = 0; nn <= p; nn++)
                        for (int mm = 0; mm <= nn; mm++) addR(Mc, nn, mm, sm(k) * Kokkos::conj(Y[tri(nn, mm)]));
                }
            });
            const int n_levs = (int)loc_level_start.size() - 1;
            for (int lev = n_levs - 2; lev >= 0; lev--) {
                const int l0 = loc_level_start[lev], l1 = loc_level_start[lev + 1];
                if constexpr (host_space_up) {
                    Kokkos::parallel_for("let_loc_m2m", Kokkos::RangePolicy<>(l0, l1), KOKKOS_LAMBDA(int c) {
                        if (cnch(c) == 0) return;
                        double* Mp = &Mg(c, 0);
                        kc Y[TRI_CAP];
                        for (int q = 0; q < cnch(c); q++) {
                            const int ch = cfirst(c) + q;
                            reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);
                            const double* Mc = &Mg(ch, 0);
                            for (int nn = 0; nn <= p; nn++)
                                for (int mm = 0; mm <= nn; mm++) {
                                    kc v(0.0);
                                    for (int k = 0; k <= nn; k++)
                                        for (int l = -k; l <= k; l++) {
                                            const int ml = mm - l;
                                            if (ml > nn - k || -ml > nn - k) continue;
                                            v += Kokkos::conj(getY(Y, k, l)) * getR(Mc, nn - k, ml);
                                        }
                                    addR(Mp, nn, mm, v);
                                }
                        }
                    });
                } else {
                    using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
                    using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
                    using SC = Kokkos::View<kc*, scratch, Kokkos::MemoryUnmanaged>;
                    const size_t shmem = 2 * SD::shmem_size(NR) + SC::shmem_size(NT);
                    Kokkos::parallel_for("let_loc_m2m",
                        team_policy(l1 - l0, 64).set_scratch_size(0, Kokkos::PerTeam(shmem)),
                        KOKKOS_LAMBDA(const member& t) {
                        const int c = l0 + t.league_rank();
                        const int nch = cnch(c);
                        if (nch == 0) return;
                        SD sMp(t.team_scratch(0), NR), sMc(t.team_scratch(0), NR);
                        SC sY(t.team_scratch(0), NT);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { sMp(i) = Mg(c, i); });
                        t.team_barrier();
                        for (int q = 0; q < nch; q++) {
                            const int ch = cfirst(c) + q;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { sMc(i) = Mg(ch, i); });
                            Kokkos::single(Kokkos::PerTeam(t), [&]() {
                                reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, sY.data());
                            });
                            t.team_barrier();
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NT), [&](int idx_t) {
                                const int nn = tri_k(idx_t), mm = tri_l(idx_t);
                                kc v(0.0);
                                for (int k = 0; k <= nn; k++)
                                    for (int l = -k; l <= k; l++) {
                                        const int ml = mm - l;
                                        if (ml > nn - k || -ml > nn - k) continue;
                                        v += Kokkos::conj(getY(sY.data(), k, l)) * getR(sMc.data(), nn - k, ml);
                                    }
                                addR(sMp.data(), nn, mm, v);
                            });
                            t.team_barrier();
                        }
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { Mg(c, i) = sMp(i); });
                    });
                }
            }
        }
        Kokkos::fence();
    }
    lst.n_local_cells = loc_nc;
    const double t_up_done = let_now();
    lst.t_local_up = t_up_done - t_start;

        // Copy compact local tree metadata + multipoles + sorted particles to host for MPI LET discovery
        // IMPORTANT: take DEEP COPIES (`HostSpace()`), NOT aliases (`create_mirror_view` on OpenMP aliases `W.cbeg` etc.!),
        // because Phase 3 overwrites `W.cbeg..W.M` with the combined tree!
        Kokkos::View<int*, Kokkos::HostSpace> h_cbeg("h_cbeg", loc_nc), h_cend("h_cend", loc_nc);
        Kokkos::View<int*, Kokkos::HostSpace> h_cpar("h_cpar", loc_nc), h_cfirst("h_cfirst", loc_nc), h_cnch("h_cnch", loc_nc);
        Kokkos::View<double*[4], Kokkos::LayoutRight, Kokkos::HostSpace> h_cz("h_cz", loc_nc);
        Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> h_M("h_M", loc_nc, NR);
        Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> h_M1("h_M1", cross_mode ? loc_nc : 0, NR);
        Kokkos::deep_copy(h_cbeg, Kokkos::subview(W.cbeg, Kokkos::make_pair(0, loc_nc)));
        Kokkos::deep_copy(h_cend, Kokkos::subview(W.cend, Kokkos::make_pair(0, loc_nc)));
        Kokkos::deep_copy(h_cpar, Kokkos::subview(W.cparent, Kokkos::make_pair(0, loc_nc)));
        Kokkos::deep_copy(h_cfirst, Kokkos::subview(W.cfirst, Kokkos::make_pair(0, loc_nc)));
        Kokkos::deep_copy(h_cnch, Kokkos::subview(W.cnchild, Kokkos::make_pair(0, loc_nc)));
        Kokkos::deep_copy(h_cz, Kokkos::subview(W.cz, Kokkos::make_pair(0, loc_nc), Kokkos::ALL));
        Kokkos::deep_copy(h_M, Kokkos::subview(W.M, Kokkos::make_pair(0, loc_nc), Kokkos::ALL));
        if (cross_mode && loc_nc > 0)
            Kokkos::deep_copy(h_M1, Kokkos::subview(W.M1, Kokkos::make_pair(0, loc_nc), Kokkos::ALL));

    Kokkos::View<double*, Kokkos::HostSpace> h_sx("h_sx", n_owned), h_sy("h_sy", n_owned), h_sz("h_sz", n_owned), h_sm("h_sm", n_owned);
    Kokkos::View<int*, Kokkos::HostSpace> h_ssid("h_ssid", n_owned), h_sgrp("h_sgrp", n_owned);
    if (n_owned > 0) {
        Kokkos::deep_copy(h_sx, Kokkos::subview(W.sx, Kokkos::make_pair(0, n_owned)));
        Kokkos::deep_copy(h_sy, Kokkos::subview(W.sy, Kokkos::make_pair(0, n_owned)));
        Kokkos::deep_copy(h_sz, Kokkos::subview(W.sz, Kokkos::make_pair(0, n_owned)));
        Kokkos::deep_copy(h_sm, Kokkos::subview(W.sm, Kokkos::make_pair(0, n_owned)));
        Kokkos::deep_copy(h_ssid, Kokkos::subview(W.ssid, Kokkos::make_pair(0, n_owned)));
        Kokkos::deep_copy(h_sgrp, Kokkos::subview(W.sgrp, Kokkos::make_pair(0, n_owned)));
    }

    std::vector<LocalCellHost> loc_host(loc_nc);
    for (int c = 0; c < loc_nc; c++) {
        loc_host[c].first_child = h_cfirst(c);
        loc_host[c].n_children = h_cnch(c);
        for (int d = 0; d < 4; d++) loc_host[c].cz[d] = h_cz(c, d);
    }

    // =========================================================================
    // PHASE 2: Demand-Driven Locally Essential Tree (LET) MPI Exchange
    //   - Top-tree broadcast (depth <= 3, <= 73 cells/rank: tiny O(R) KB!)
    //   - Iterative level-by-level remote cell expansion ONLY between pairs of
    //     ranks that still have unresolved boundary cells (point-to-point!)
    //   - Exact multipole M_A shipping ONLY for MAC-accepted cells + exact
    //     particle shipping ONLY for unaccepted remote leaves!
    // =========================================================================
    const int top_levels = std::min<int>(4, (int)loc_level_start.size() - 1);
    const int top_nc = (loc_nc > 0 && top_levels > 0) ? loc_level_start[top_levels] : loc_nc;

    std::vector<LetCellHdr> my_top(top_nc);
    for (int c = 0; c < top_nc; c++) {
        my_top[c].orig_id = c;
        my_top[c].parent_orig = h_cpar(c);
        my_top[c].n_children = h_cnch(c);
        my_top[c].is_leaf = (h_cnch(c) == 0) ? 1 : 0;
        for (int d = 0; d < 4; d++) my_top[c].cz[d] = h_cz(c, d);
    }

    std::vector<int> top_cnt(R, 0), top_off(R, 0), top_bytes(R, 0), top_disp(R, 0);
    int my_top_n = top_nc;
    MPI_CHECK(MPI_Allgather(&my_top_n, 1, MPI_INT, top_cnt.data(), 1, MPI_INT, MPIComm::comm()));
    int tot_top = 0;
    for (int r = 0; r < R; r++) {
        top_off[r] = tot_top;
        tot_top += top_cnt[r];
        top_bytes[r] = top_cnt[r] * (int)sizeof(LetCellHdr);
        top_disp[r] = top_off[r] * (int)sizeof(LetCellHdr);
    }
    std::vector<LetCellHdr> all_top(tot_top);
    MPI_CHECK(MPI_Allgatherv(my_top.data(), my_top_n * (int)sizeof(LetCellHdr), MPI_BYTE,
                             all_top.data(), top_bytes.data(), top_disp.data(), MPI_BYTE, MPIComm::comm()));

    // Per-remote-rank reconstructed pruned LET subtree on this rank
    struct RemoteRankLET {
        std::vector<RemoteCellHost> cells;
        std::vector<int> frontier;             // indices in `cells` at current frontier to test
        std::vector<int> wanted_multipoles;    // orig_id on remote rank whose M_A we need
        std::vector<int> wanted_leaves;        // orig_id on remote rank whose particles we need
        std::vector<int> cell_slot_of_wanted_M; // index in `cells` receiving each wanted M_A
    };
    std::vector<RemoteRankLET> rem(R);

    for (int r = 0; r < R; r++) {
        if (r == my_rank || top_cnt[r] == 0) continue;
        auto& RR = rem[r];
        RR.cells.resize(top_cnt[r]);
        // Map orig_id -> index in RR.cells (for top_cnt, orig_id == 0..top_cnt[r]-1!)
        for (int i = 0; i < top_cnt[r]; i++) {
            const auto& h = all_top[top_off[r] + i];
            auto& node = RR.cells[i];
            node.orig_id = h.orig_id;
            node.parent_idx = h.parent_orig;
            node.n_children = 0;
            node.first_child = -1;
            node.is_true_leaf = (h.is_leaf != 0);
            for (int d = 0; d < 4; d++) node.cz[d] = h.cz[d];
        }
        // Wire top-tree children locally
        for (int i = 1; i < top_cnt[r]; i++) {
            const int p_idx = RR.cells[i].parent_idx;
            if (p_idx >= 0 && p_idx < top_cnt[r]) {
                if (RR.cells[p_idx].first_child < 0) RR.cells[p_idx].first_child = i;
                RR.cells[p_idx].n_children++;
            }
        }
        RR.frontier.push_back(0);
    }

    // Walk top-tree locally first, then issue demand-driven P2P child requests for deeper boundary cells!
    while (true) {
        std::vector<std::vector<int>> req_expand_to(R);  // remote cell orig_ids whose children we need
        int local_unresolved = 0;

        for (int r = 0; r < R; r++) {
            if (r == my_rank) continue;
            auto& RR = rem[r];
            std::vector<int> stack = std::move(RR.frontier);
            RR.frontier.clear();
            while (!stack.empty()) {
                const int idx = stack.back();
                stack.pop_back();
                const auto node = RR.cells[idx];
                bool must_open = false, used_m = false;
                classify_remote_cell_vs_local_tree(loc_host, node.cz, node.is_true_leaf, theta_mac, min_sep, must_open, used_m);
                if (used_m) {
                    RR.wanted_multipoles.push_back(node.orig_id);
                    RR.cell_slot_of_wanted_M.push_back(idx);
                }
                if (must_open) {
                    if (node.is_true_leaf) {
                        RR.wanted_leaves.push_back(node.orig_id);
                    } else if (node.n_children > 0) {
                        for (int k = 0; k < node.n_children; k++) stack.push_back(node.first_child + k);
                    } else {
                        req_expand_to[r].push_back(node.orig_id);
                        RR.frontier.push_back(idx);   // remember parent idx in same order as req_expand_to[r]!
                        local_unresolved++;
                    }
                }
            }
        }

        int global_unresolved = 0;
        MPI_CHECK(MPI_Allreduce(&local_unresolved, &global_unresolved, 1, MPI_INT, MPI_SUM, MPIComm::comm()));
        if (global_unresolved == 0) break;

        // Exchange request counts via Alltoall (4*R bytes total) + P2P only for non-zero pairs
        std::vector<int> s_cnt(R, 0), r_cnt(R, 0);
        for (int r = 0; r < R; r++) s_cnt[r] = (int)req_expand_to[r].size();
        MPI_CHECK(MPI_Alltoall(s_cnt.data(), 1, MPI_INT, r_cnt.data(), 1, MPI_INT, MPIComm::comm()));

        std::vector<std::vector<int>> recv_req_from(R);
        std::vector<MPI_Request> mpi_reqs;
        for (int r = 0; r < R; r++) {
            if (r_cnt[r] > 0) {
                recv_req_from[r].resize(r_cnt[r]);
                MPI_Request rq;
                MPI_CHECK(MPI_Irecv(recv_req_from[r].data(), r_cnt[r], MPI_INT, r, 510, MPIComm::comm(), &rq));
                mpi_reqs.push_back(rq);
            }
            if (s_cnt[r] > 0) {
                MPI_Request sq;
                MPI_CHECK(MPI_Isend(req_expand_to[r].data(), s_cnt[r], MPI_INT, r, 510, MPIComm::comm(), &sq));
                mpi_reqs.push_back(sq);
            }
        }
        if (!mpi_reqs.empty()) MPI_CHECK(MPI_Waitall((int)mpi_reqs.size(), mpi_reqs.data(), MPI_STATUSES_IGNORE));

        // Pack child headers for each rank that asked us to expand local cells
        std::vector<std::vector<LetCellHdr>> reply_hdrs(R);
        std::vector<int> rep_s_cnt(R, 0), rep_r_cnt(R, 0);
        for (int r = 0; r < R; r++) {
            if (r_cnt[r] <= 0) continue;
            auto& out = reply_hdrs[r];
            for (int cid_orig : recv_req_from[r]) {
                const int f0 = h_cfirst(cid_orig), kn = h_cnch(cid_orig);
                for (int k = 0; k < kn; k++) {
                    const int ch = f0 + k;
                    LetCellHdr hdr{};
                    hdr.orig_id = ch;
                    hdr.parent_orig = cid_orig;
                    hdr.n_children = h_cnch(ch);
                    hdr.is_leaf = (h_cnch(ch) == 0) ? 1 : 0;
                    for (int d = 0; d < 4; d++) hdr.cz[d] = h_cz(ch, d);
                    out.push_back(hdr);
                }
            }
            rep_s_cnt[r] = (int)out.size();
        }
        for (int r = 0; r < R; r++) {
            if (r_cnt[r] > 0 || s_cnt[r] > 0) {
                // Exchange reply child counts only with active peers
            }
        }
        mpi_reqs.clear();
        for (int r = 0; r < R; r++) {
            if (s_cnt[r] > 0) {
                MPI_Request rq;
                MPI_CHECK(MPI_Irecv(&rep_r_cnt[r], 1, MPI_INT, r, 511, MPIComm::comm(), &rq));
                mpi_reqs.push_back(rq);
            }
            if (r_cnt[r] > 0) {
                MPI_Request sq;
                MPI_CHECK(MPI_Isend(&rep_s_cnt[r], 1, MPI_INT, r, 511, MPIComm::comm(), &sq));
                mpi_reqs.push_back(sq);
            }
        }
        if (!mpi_reqs.empty()) MPI_CHECK(MPI_Waitall((int)mpi_reqs.size(), mpi_reqs.data(), MPI_STATUSES_IGNORE));

        std::vector<std::vector<LetCellHdr>> recv_hdrs(R);
        mpi_reqs.clear();
        for (int r = 0; r < R; r++) {
            if (rep_r_cnt[r] > 0) {
                recv_hdrs[r].resize(rep_r_cnt[r]);
                MPI_Request rq;
                MPI_CHECK(MPI_Irecv(recv_hdrs[r].data(), rep_r_cnt[r] * (int)sizeof(LetCellHdr), MPI_BYTE,
                                    r, 512, MPIComm::comm(), &rq));
                mpi_reqs.push_back(rq);
            }
            if (rep_s_cnt[r] > 0) {
                MPI_Request sq;
                MPI_CHECK(MPI_Isend(reply_hdrs[r].data(), rep_s_cnt[r] * (int)sizeof(LetCellHdr), MPI_BYTE,
                                    r, 512, MPIComm::comm(), &sq));
                mpi_reqs.push_back(sq);
            }
        }
        if (!mpi_reqs.empty()) MPI_CHECK(MPI_Waitall((int)mpi_reqs.size(), mpi_reqs.data(), MPI_STATUSES_IGNORE));

        // Attach received child cells onto RR.cells and advance RR.frontier to the new children!
        for (int r = 0; r < R; r++) {
            if (s_cnt[r] <= 0) continue;
            auto& RR = rem[r];
            const auto parent_slots = std::move(RR.frontier);
            RR.frontier.clear();
            size_t cur = 0;
            const auto& vec = recv_hdrs[r];
            for (size_t q = 0; q < parent_slots.size(); q++) {
                const int p_slot = parent_slots[q];
                const int p_orig = RR.cells[p_slot].orig_id;
                const int f_child = (int)RR.cells.size();
                int cnt = 0;
                while (cur < vec.size() && vec[cur].parent_orig == p_orig) {
                    RemoteCellHost rc{};
                    rc.orig_id = vec[cur].orig_id;
                    rc.parent_idx = p_slot;
                    rc.first_child = -1;
                    rc.n_children = 0;
                    rc.is_true_leaf = (vec[cur].is_leaf != 0);
                    for (int d = 0; d < 4; d++) rc.cz[d] = vec[cur].cz[d];
                    const int new_slot = (int)RR.cells.size();
                    RR.cells.push_back(rc);
                    RR.frontier.push_back(new_slot);
                    cnt++;
                    cur++;
                }
                RR.cells[p_slot].first_child = cnt > 0 ? f_child : -1;
                RR.cells[p_slot].n_children = cnt;
            }
        }
    }

    // Now exchange ONLY the requested multipole vectors M_A and leaf particle slices!
    struct PeerPlan {
        int rank = -1;
        // Outgoing requests (what WE want from `rank`)
        std::vector<int> req_M_cells;
        std::vector<int> req_P_leaves;
        // Incoming requests (what `rank` wants from US — cached for Pass-2!)
        std::vector<int> srv_M_cells;
        std::vector<int> srv_P_leaves;
        std::vector<int> srv_P_sorted_idx;   // flattened local sorted particle indices k sent to `rank`
        // Received counts & offsets in combined arrays
        int recv_n_M = 0;
        int recv_n_P = 0;
        std::vector<int> recv_leaf_sizes;
        int imp_part_offset = 0;
    };

    std::vector<int> want_counts(2 * R, 0), srv_counts(2 * R, 0);
    for (int r = 0; r < R; r++) {
        if (r == my_rank) continue;
        want_counts[2 * r + 0] = (int)rem[r].wanted_multipoles.size();
        want_counts[2 * r + 1] = (int)rem[r].wanted_leaves.size();
    }
    MPI_CHECK(MPI_Alltoall(want_counts.data(), 2, MPI_INT, srv_counts.data(), 2, MPI_INT, MPIComm::comm()));

    std::vector<PeerPlan> peers;
    for (int r = 0; r < R; r++) {
        if (r == my_rank) continue;
        if (want_counts[2 * r] > 0 || want_counts[2 * r + 1] > 0 ||
            srv_counts[2 * r] > 0  || srv_counts[2 * r + 1] > 0) {
            PeerPlan pp;
            pp.rank = r;
            pp.req_M_cells = rem[r].wanted_multipoles;
            pp.req_P_leaves = rem[r].wanted_leaves;
            pp.srv_M_cells.resize(srv_counts[2 * r]);
            pp.srv_P_leaves.resize(srv_counts[2 * r + 1]);
            pp.recv_n_M = want_counts[2 * r];
            peers.push_back(std::move(pp));
        }
    }
    lst.n_neighbor_ranks = (int)peers.size();

    // Send cell/leaf ID lists to peers
    std::vector<MPI_Request> mpi_reqs;
    for (auto& pp : peers) {
        if (!pp.srv_M_cells.empty()) {
            MPI_Request rq;
            MPI_CHECK(MPI_Irecv(pp.srv_M_cells.data(), (int)pp.srv_M_cells.size(), MPI_INT, pp.rank, 520, MPIComm::comm(), &rq));
            mpi_reqs.push_back(rq);
        }
        if (!pp.srv_P_leaves.empty()) {
            MPI_Request rq;
            MPI_CHECK(MPI_Irecv(pp.srv_P_leaves.data(), (int)pp.srv_P_leaves.size(), MPI_INT, pp.rank, 521, MPIComm::comm(), &rq));
            mpi_reqs.push_back(rq);
        }
        if (!pp.req_M_cells.empty()) {
            MPI_Request sq;
            MPI_CHECK(MPI_Isend(pp.req_M_cells.data(), (int)pp.req_M_cells.size(), MPI_INT, pp.rank, 520, MPIComm::comm(), &sq));
            mpi_reqs.push_back(sq);
        }
        if (!pp.req_P_leaves.empty()) {
            MPI_Request sq;
            MPI_CHECK(MPI_Isend(pp.req_P_leaves.data(), (int)pp.req_P_leaves.size(), MPI_INT, pp.rank, 521, MPIComm::comm(), &sq));
            mpi_reqs.push_back(sq);
        }
    }
    if (!mpi_reqs.empty()) MPI_CHECK(MPI_Waitall((int)mpi_reqs.size(), mpi_reqs.data(), MPI_STATUSES_IGNORE));

    // Exchange leaf particle counts per requested leaf + pack multipoles & particles
    std::vector<std::vector<int>> send_leaf_sizes(peers.size());
    std::vector<std::vector<double>> send_M_buf(peers.size()), recv_M_buf(peers.size());
    std::vector<std::vector<LetParticlePkt>> send_P_buf(peers.size()), recv_P_buf(peers.size());

    const int n_mul_per_cell = cross_mode ? (2 * NR) : NR;
    mpi_reqs.clear();
    for (size_t q = 0; q < peers.size(); q++) {
        auto& pp = peers[q];
        // Pack requested multipoles M_A (1 vector per cell, or (M_S, M_F) when cross_mode)
        if (!pp.srv_M_cells.empty()) {
            send_M_buf[q].resize(pp.srv_M_cells.size() * (size_t)n_mul_per_cell);
            for (size_t i = 0; i < pp.srv_M_cells.size(); i++) {
                const int c = pp.srv_M_cells[i];
                for (int m = 0; m < NR; m++) send_M_buf[q][i * (size_t)n_mul_per_cell + m] = h_M(c, m);
                if (cross_mode)
                    for (int m = 0; m < NR; m++) send_M_buf[q][i * (size_t)n_mul_per_cell + NR + m] = h_M1(c, m);
            }
        }
        if (pp.recv_n_M > 0) {
            recv_M_buf[q].resize((size_t)pp.recv_n_M * (size_t)n_mul_per_cell);
            MPI_Request rq;
            MPI_CHECK(MPI_Irecv(recv_M_buf[q].data(), pp.recv_n_M * n_mul_per_cell, MPI_DOUBLE, pp.rank, 522, MPIComm::comm(), &rq));
            mpi_reqs.push_back(rq);
        }
        if (!send_M_buf[q].empty()) {
            MPI_Request sq;
            MPI_CHECK(MPI_Isend(send_M_buf[q].data(), (int)send_M_buf[q].size(), MPI_DOUBLE, pp.rank, 522, MPIComm::comm(), &sq));
            mpi_reqs.push_back(sq);
        }

        // Pack leaf particle counts
        if (!pp.srv_P_leaves.empty()) {
            send_leaf_sizes[q].resize(pp.srv_P_leaves.size());
            for (size_t i = 0; i < pp.srv_P_leaves.size(); i++) {
                const int lc = pp.srv_P_leaves[i];
                const int b = h_cbeg(lc), e = h_cend(lc);
                send_leaf_sizes[q][i] = e - b;
                for (int k = b; k < e; k++) {
                    pp.srv_P_sorted_idx.push_back(k);
                    LetParticlePkt pkt{};
                    pkt.x = h_sx(k); pkt.y = h_sy(k); pkt.z = h_sz(k); pkt.m = h_sm(k);
                    pkt.sid = h_ssid(k);
                    pkt.grp = h_sgrp(k);
                    send_P_buf[q].push_back(pkt);
                }
            }
        }
        if (!pp.req_P_leaves.empty()) {
            pp.recv_leaf_sizes.resize(pp.req_P_leaves.size(), 0);
            MPI_Request rq;
            MPI_CHECK(MPI_Irecv(pp.recv_leaf_sizes.data(), (int)pp.recv_leaf_sizes.size(), MPI_INT, pp.rank, 523, MPIComm::comm(), &rq));
            mpi_reqs.push_back(rq);
        }
        if (!send_leaf_sizes[q].empty()) {
            MPI_Request sq;
            MPI_CHECK(MPI_Isend(send_leaf_sizes[q].data(), (int)send_leaf_sizes[q].size(), MPI_INT, pp.rank, 523, MPIComm::comm(), &sq));
            mpi_reqs.push_back(sq);
        }
    }
    if (!mpi_reqs.empty()) MPI_CHECK(MPI_Waitall((int)mpi_reqs.size(), mpi_reqs.data(), MPI_STATUSES_IGNORE));

    // Exchange raw leaf particle packets
    mpi_reqs.clear();
    int total_imp_particles = 0;
    for (size_t q = 0; q < peers.size(); q++) {
        auto& pp = peers[q];
        int np = 0;
        for (int sz : pp.recv_leaf_sizes) np += sz;
        pp.recv_n_P = np;
        pp.imp_part_offset = n_owned + total_imp_particles;
        total_imp_particles += np;
        if (np > 0) {
            recv_P_buf[q].resize(np);
            MPI_Request rq;
            MPI_CHECK(MPI_Irecv(recv_P_buf[q].data(), np * (int)sizeof(LetParticlePkt), MPI_BYTE, pp.rank, 524, MPIComm::comm(), &rq));
            mpi_reqs.push_back(rq);
        }
        if (!send_P_buf[q].empty()) {
            MPI_Request sq;
            MPI_CHECK(MPI_Isend(send_P_buf[q].data(), (int)send_P_buf[q].size() * (int)sizeof(LetParticlePkt), MPI_BYTE, pp.rank, 524, MPIComm::comm(), &sq));
            mpi_reqs.push_back(sq);
        }
    }
    if (!mpi_reqs.empty()) MPI_CHECK(MPI_Waitall((int)mpi_reqs.size(), mpi_reqs.data(), MPI_STATUSES_IGNORE));

    const double t_exch_done = let_now();
    lst.t_let_exchange = t_exch_done - t_up_done;
    lst.n_imported_particles = total_imp_particles;

    // =========================================================================
    // PHASE 3: Assemble Unified Local + Imported LET Forest on Device
    //   - Node 0: Synthetic Super-Root whose children are:
    //       * Local rank root (if loc_nc > 0)
    //       * Each active remote rank's pruned LET root
    //   - Local cells keep their exact particles [0, n_owned) and multipoles M_A.
    //   - Imported LET cells carry received M_A (for MAC-accepted cells) and
    //     imported P2P leaf ranges [cbeg, cend) inside [n_owned, n_owned + total_imp_particles).
    //     Any imported MAC-only leaf (no raw particles imported) has cbeg == cend
    //     and cnchild == 0, and NEVER fails MAC against any local cell by construction!
    // =========================================================================
    // Count active subtrees under super-root
    std::vector<int> active_rem_ranks;
    for (int r = 0; r < R; r++) {
        if (r == my_rank) continue;
        if (!rem[r].cells.empty() && (!rem[r].wanted_multipoles.empty() || !rem[r].wanted_leaves.empty())) {
            active_rem_ranks.push_back(r);
        }
    }

    // Build combined cell table on host, then upload once to device
    // Layout:
    //   cell 0: super-root (children are contiguous in [1, 1 + n_root_children)!)
    //   Wait: fmm_dual_lists_count requires EVERY cell's children to be CONTIGUOUS at [cfirst(c), cfirst(c) + cnchild(c))!
    //   In local tree, children of every local cell `c` are ALREADY contiguous (`cfirst(c) .. cfirst(c) + cnchild(c)`).
    //   In each `rem[r].cells`, children of every remote cell are ALSO contiguous except top-tree cells if siblings had grandchildren?
    //   Wait: in `my_top`, `loc_nc` is in BFS order, so children of every top-tree cell ARE contiguous in `all_top`!
    //   And when we expanded deeper cells in Phase 2, we appended all `kn` children of each `p_slot` contiguously!
    //   AND to make the super-root's children contiguous at `[1, 1 + n_subtrees)`, we place all subtree roots at `1 .. n_subtrees`
    //   and shift their descendants right after!
    struct CombCell {
        int beg = 0, end = 0, par = -1, first = -1, nch = 0;
        double cz[4] = {0.0, 0.0, 0.0, 0.0};
        int src_kind = 0;   // 0 = super-root, 1 = local cell `src_idx`, 2 = remote rank `src_rank` slot `src_idx`
        int src_rank = -1;
        int src_idx = -1;
    };

    const int has_local_root = (loc_nc > 0) ? 1 : 0;
    const int n_subtrees = has_local_root + (int)active_rem_ranks.size();

    std::vector<CombCell> comb;
    if (n_subtrees > 0) {
        comb.resize(1 + n_subtrees);
        comb[0].beg = 0;
        comb[0].end = n_owned + total_imp_particles;
        comb[0].par = -1;
        comb[0].first = 1;
        comb[0].nch = n_subtrees;
        comb[0].cz[0] = lx + 0.5 * gsize;
        comb[0].cz[1] = ly + 0.5 * gsize;
        comb[0].cz[2] = lz + 0.5 * gsize;
        comb[0].cz[3] = 0.87 * gsize;

        int root_cursor = 1;
        std::vector<int> loc_to_comb(loc_nc, -1);
        if (has_local_root) {
            const int rslot = root_cursor++;
            loc_to_comb[0] = rslot;
            for (int c = 1; c < loc_nc; c++) {
                loc_to_comb[c] = (int)comb.size() + (c - 1);
            }
            comb.resize(comb.size() + (size_t)(loc_nc - 1));
            for (int c = 0; c < loc_nc; c++) {
                const int dst = loc_to_comb[c];
                comb[dst].beg = h_cbeg(c);
                comb[dst].end = h_cend(c);
                comb[dst].par = (c == 0) ? 0 : loc_to_comb[h_cpar(c)];
                comb[dst].first = (h_cnch(c) > 0) ? loc_to_comb[h_cfirst(c)] : -1;
                comb[dst].nch = h_cnch(c);
                for (int d = 0; d < 4; d++) comb[dst].cz[d] = h_cz(c, d);
                comb[dst].src_kind = 1;
                comb[dst].src_idx = c;
            }
        }

        // Map PeerPlan lookup by rank
        std::vector<int> peer_of_rank(R, -1);
        for (size_t q = 0; q < peers.size(); q++) peer_of_rank[peers[q].rank] = (int)q;

        // Track where each remote cell lands in `comb` so Pass-1 & Pass-2 multipoles map in O(1)!
        std::vector<std::vector<int>> rem_to_comb(R);
        for (int r : active_rem_ranks) {
            auto& RR = rem[r];
            const int r_nc = (int)RR.cells.size();
            rem_to_comb[r].assign(r_nc, -1);
            const int rslot = root_cursor++;
            rem_to_comb[r][0] = rslot;
            for (int i = 1; i < r_nc; i++) {
                rem_to_comb[r][i] = (int)comb.size() + (i - 1);
            }
            comb.resize(comb.size() + (size_t)(r_nc - 1));

            // Map imported leaf particle ranges [beg, end) onto RR.cells
            // First assign leaf particle ranges on leaves in `wanted_leaves`, then propagate [beg, end) bottom-up
            // so `cbeg(ch) <= ba && ba < cend(ch)` spine navigation works if needed (note: we ONLY evaluate sinks
            // in local cells [0, n_owned), so `a` in dual-tree walk only needs remote cells as `other`, which uses
            // `cfirst(other)..cfirst(other)+cnchild(other)` and NEVER spine-searches inside remote subtrees!).
            // Still, giving every remote cell a clean disjoint `beg..end` >= n_owned keeps `cbeg(my_anc) < cbeg(other)`
            // 100% consistent (`my_anc` for any local cell has `cbeg < n_owned`, while every remote cell has `cbeg >= n_owned`)!
            const int pq = peer_of_rank[r];
            std::vector<int> leaf_beg(r_nc, -1), leaf_end(r_nc, -1);
            if (pq >= 0) {
                const auto& pp = peers[pq];
                // Map orig_id -> slot in RR.cells
                std::vector<std::pair<int, int>> orig_to_slot(r_nc);
                for (int i = 0; i < r_nc; i++) orig_to_slot[i] = {RR.cells[i].orig_id, i};
                std::sort(orig_to_slot.begin(), orig_to_slot.end());
                int p_cur = pp.imp_part_offset;
                for (size_t li = 0; li < pp.req_P_leaves.size(); li++) {
                    const int orig_leaf = pp.req_P_leaves[li];
                    const int lsz = pp.recv_leaf_sizes[li];
                    auto it = std::lower_bound(orig_to_slot.begin(), orig_to_slot.end(), std::make_pair(orig_leaf, -1));
                    if (it != orig_to_slot.end() && it->first == orig_leaf) {
                        leaf_beg[it->second] = p_cur;
                        leaf_end[it->second] = p_cur + lsz;
                    }
                    p_cur += lsz;
                }
            }
            const int fallback_idx = n_owned + total_imp_particles + r;  // strictly >= n_owned so local < remote!
            for (int i = r_nc - 1; i >= 0; i--) {
                const auto& rc = RR.cells[i];
                int b = leaf_beg[i], e = leaf_end[i];
                if (rc.n_children > 0) {
                    for (int k = 0; k < rc.n_children; k++) {
                        const int ch = rc.first_child + k;
                        if (leaf_beg[ch] >= 0 && leaf_end[ch] > leaf_beg[ch]) {
                            if (b < 0 || leaf_beg[ch] < b) b = leaf_beg[ch];
                            if (e < 0 || leaf_end[ch] > e) e = leaf_end[ch];
                        }
                    }
                }
                if (b < 0) { b = fallback_idx; e = fallback_idx; }
                leaf_beg[i] = b; leaf_end[i] = e;
            }

            for (int i = 0; i < r_nc; i++) {
                const int dst = rem_to_comb[r][i];
                const auto& rc = RR.cells[i];
                comb[dst].beg = leaf_beg[i];
                comb[dst].end = leaf_end[i];
                comb[dst].par = (i == 0) ? 0 : rem_to_comb[r][rc.parent_idx];
                comb[dst].first = (rc.n_children > 0) ? rem_to_comb[r][rc.first_child] : -1;
                comb[dst].nch = rc.n_children;
                for (int d = 0; d < 4; d++) comb[dst].cz[d] = rc.cz[d];
                comb[dst].src_kind = 2;
                comb[dst].src_rank = r;
                comb[dst].src_idx = i;
            }
        }

        const int tot_nc = (int)comb.size();
        const int tot_np = n_owned + total_imp_particles;
        lst.n_imported_cells = tot_nc - 1 - loc_nc;

        // Upload combined particles [n_owned, tot_np) and combined cells [0, tot_nc) to device
        let_ensure(W.scid, tot_np, "let_scid");
        Kokkos::deep_copy(Kokkos::subview(W.scid, Kokkos::make_pair(0, tot_np)), -1);
        if ((int)W.sgrp.extent(0) < tot_np) {
            auto ngrp = ScratchArena::global().view_1d<int>(std::max(1, tot_np));
            if (n_owned > 0)
                Kokkos::deep_copy(Kokkos::subview(ngrp, Kokkos::make_pair(0, n_owned)),
                                  Kokkos::subview(W.sgrp, Kokkos::make_pair(0, n_owned)));
            W.sgrp = ngrp;
        }
        if (!cross_mode && tot_np > 0)
            Kokkos::deep_copy(Kokkos::subview(W.sgrp, Kokkos::make_pair(0, tot_np)), 0);

        if (tot_np > n_owned) {
            if ((int)W.sx.extent(0) < tot_np) {
                auto grow_preserve = [&](Kokkos::View<double*>& v) {
                    auto nv = ScratchArena::global().view_1d<double>(tot_np);
                    if (n_owned > 0)
                        Kokkos::deep_copy(Kokkos::subview(nv, Kokkos::make_pair(0, n_owned)),
                                          Kokkos::subview(v, Kokkos::make_pair(0, n_owned)));
                    v = nv;
                };
                grow_preserve(W.sx); grow_preserve(W.sy);
                grow_preserve(W.sz); grow_preserve(W.sm);
                auto nsid = ScratchArena::global().view_1d<int>(tot_np);
                if (n_owned > 0)
                    Kokkos::deep_copy(Kokkos::subview(nsid, Kokkos::make_pair(0, n_owned)),
                                      Kokkos::subview(W.ssid, Kokkos::make_pair(0, n_owned)));
                W.ssid = nsid;
            }
            auto irange = Kokkos::make_pair(n_owned, tot_np);
            auto dx = Kokkos::subview(W.sx, irange), dy = Kokkos::subview(W.sy, irange);
            auto dz = Kokkos::subview(W.sz, irange), dm = Kokkos::subview(W.sm, irange);
            auto dsid = Kokkos::subview(W.ssid, irange);
            auto dgrp = Kokkos::subview(W.sgrp, irange);
            auto mx = Kokkos::create_mirror_view(dx), my = Kokkos::create_mirror_view(dy);
            auto mz = Kokkos::create_mirror_view(dz), mm = Kokkos::create_mirror_view(dm);
            auto msid = Kokkos::create_mirror_view(dsid);
            auto mgrp = Kokkos::create_mirror_view(dgrp);
            for (size_t q = 0; q < peers.size(); q++) {
                const int base = peers[q].imp_part_offset - n_owned;
                const auto& rbuf = recv_P_buf[q];
                for (size_t i = 0; i < rbuf.size(); i++) {
                    mx(base + i) = rbuf[i].x; my(base + i) = rbuf[i].y;
                    mz(base + i) = rbuf[i].z; mm(base + i) = rbuf[i].m;
                    msid(base + i) = rbuf[i].sid;
                    mgrp(base + i) = cross_mode ? rbuf[i].grp : 0;
                }
            }
            Kokkos::deep_copy(dx, mx); Kokkos::deep_copy(dy, my);
            Kokkos::deep_copy(dz, mz); Kokkos::deep_copy(dm, mm);
            Kokkos::deep_copy(dsid, msid);
            Kokkos::deep_copy(dgrp, mgrp);
        }

        let_ensure(W.sorig, std::max(1, tot_np), "let_sorig");
        let_ensure(W.leaf_of, std::max(1, n_owned), "let_leaf_of");
        if (tot_np > 0) {
            auto sorig = W.sorig, perm = W.perm;
            Kokkos::parallel_for("let_sorig", tot_np, KOKKOS_LAMBDA(int k) {
                sorig(k) = (k < n_owned) ? perm(k) : k;  // imported particles have sorig >= n_owned (excluded as sinks!)
            });
        }

        // Upload combined tree topology + multipoles M (and M1 when cross_mode)
        let_ensure(W.cbeg, tot_nc, "let_cbeg"); let_ensure(W.cend, tot_nc, "let_cend");
        let_ensure(W.cparent, tot_nc, "let_cpar"); let_ensure(W.cfirst, tot_nc, "let_cfirst");
        let_ensure(W.cnchild, tot_nc, "let_cnch");
        let_ensure(W.cmin_cid, tot_nc, "let_cmin"); let_ensure(W.cmax_cid, tot_nc, "let_cmax");
        if (W.cz.extent(0) < (size_t)tot_nc) W.cz = ScratchArena::global().view_2d_fixed<double, 4>(tot_nc);
        if (W.M.extent(0) < (size_t)tot_nc || (int)W.M.extent(1) != NR) {
            W.M = ScratchArena::global().view_2d<double>(tot_nc, NR);
            W.L = ScratchArena::global().view_2d<double>(tot_nc, NR);
        }
        if (cross_mode && (W.M1.extent(0) < (size_t)tot_nc || (int)W.M1.extent(1) != NR)) {
            W.M1 = ScratchArena::global().view_2d<double>(tot_nc, NR);
        }

        auto m_cbeg = Kokkos::create_mirror_view(Kokkos::subview(W.cbeg, Kokkos::make_pair(0, tot_nc)));
        auto m_cend = Kokkos::create_mirror_view(Kokkos::subview(W.cend, Kokkos::make_pair(0, tot_nc)));
        auto m_cpar = Kokkos::create_mirror_view(Kokkos::subview(W.cparent, Kokkos::make_pair(0, tot_nc)));
        auto m_cfirst = Kokkos::create_mirror_view(Kokkos::subview(W.cfirst, Kokkos::make_pair(0, tot_nc)));
        auto m_cnch = Kokkos::create_mirror_view(Kokkos::subview(W.cnchild, Kokkos::make_pair(0, tot_nc)));
        auto m_cz = Kokkos::create_mirror_view(Kokkos::subview(W.cz, Kokkos::make_pair(0, tot_nc), Kokkos::ALL));
        auto m_M = Kokkos::create_mirror_view(Kokkos::subview(W.M, Kokkos::make_pair(0, tot_nc), Kokkos::ALL));
        Kokkos::deep_copy(m_M, 0.0);
        Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> h_comb_M1("h_comb_M1", cross_mode ? tot_nc : 0, NR);
        Kokkos::deep_copy(h_comb_M1, 0.0);

        for (int c = 0; c < tot_nc; c++) {
            m_cbeg(c) = comb[c].beg;
            m_cend(c) = comb[c].end;
            m_cpar(c) = comb[c].par;
            m_cfirst(c) = comb[c].first;
            m_cnch(c) = comb[c].nch;
            for (int d = 0; d < 4; d++) m_cz(c, d) = comb[c].cz[d];
            if (comb[c].src_kind == 1) {
                const int lc = comb[c].src_idx;
                for (int m = 0; m < NR; m++) m_M(c, m) = h_M(lc, m);
                if (cross_mode)
                    for (int m = 0; m < NR; m++) h_comb_M1(c, m) = h_M1(lc, m);
            }
        }
        // Scatter received remote multipoles into `m_M` (and `h_comb_M1` when cross_mode)
        for (size_t q = 0; q < peers.size(); q++) {
            const int r = peers[q].rank;
            if (rem_to_comb[r].empty()) continue;
            const auto& slots = rem[r].cell_slot_of_wanted_M;
            for (size_t i = 0; i < slots.size(); i++) {
                const int comb_c = rem_to_comb[r][slots[i]];
                for (int m = 0; m < NR; m++) m_M(comb_c, m) = recv_M_buf[q][i * (size_t)n_mul_per_cell + m];
                if (cross_mode)
                    for (int m = 0; m < NR; m++) h_comb_M1(comb_c, m) = recv_M_buf[q][i * (size_t)n_mul_per_cell + NR + m];
            }
        }

        Kokkos::deep_copy(Kokkos::subview(W.cbeg, Kokkos::make_pair(0, tot_nc)), m_cbeg);
        Kokkos::deep_copy(Kokkos::subview(W.cend, Kokkos::make_pair(0, tot_nc)), m_cend);
        Kokkos::deep_copy(Kokkos::subview(W.cparent, Kokkos::make_pair(0, tot_nc)), m_cpar);
        Kokkos::deep_copy(Kokkos::subview(W.cfirst, Kokkos::make_pair(0, tot_nc)), m_cfirst);
        Kokkos::deep_copy(Kokkos::subview(W.cnchild, Kokkos::make_pair(0, tot_nc)), m_cnch);
        Kokkos::deep_copy(Kokkos::subview(W.cz, Kokkos::make_pair(0, tot_nc), Kokkos::ALL), m_cz);
        Kokkos::deep_copy(Kokkos::subview(W.M, Kokkos::make_pair(0, tot_nc), Kokkos::ALL), m_M);
        if (cross_mode)
            Kokkos::deep_copy(Kokkos::subview(W.M1, Kokkos::make_pair(0, tot_nc), Kokkos::ALL), h_comb_M1);
        Kokkos::deep_copy(Kokkos::subview(W.cmin_cid, Kokkos::make_pair(0, tot_nc)), -1);
        Kokkos::deep_copy(Kokkos::subview(W.cmax_cid, Kokkos::make_pair(0, tot_nc)), -1);

        // Build local cell list & local leaf list in combined-cell indices!
        // Only local cells (comb[c].src_kind == 1) need interaction lists, M2L, L2L, L2P, and P2P!
        std::vector<int> h_loc_comb_cells(loc_nc), h_loc_comb_leaves;
        std::vector<int> loc_comb_level_start = loc_level_start;
        for (int lc = 0; lc < loc_nc; lc++) {
            const int cc = loc_to_comb[lc];
            h_loc_comb_cells[lc] = cc;
            if (h_cnch(lc) == 0) h_loc_comb_leaves.push_back(cc);
        }
        const int nl_eval = (int)h_loc_comb_leaves.size();
        Kokkos::View<int*> d_loc_cells("let_loc_cells", std::max(1, loc_nc));
        let_ensure(W.leaves, std::max(1, nl_eval), "let_eval_leaves");
        {
            auto mc = Kokkos::create_mirror_view(d_loc_cells);
            for (int i = 0; i < loc_nc; i++) mc(i) = h_loc_comb_cells[i];
            Kokkos::deep_copy(d_loc_cells, mc);
            auto ml = Kokkos::create_mirror_view(Kokkos::subview(W.leaves, Kokkos::make_pair(0, nl_eval)));
            for (int i = 0; i < nl_eval; i++) ml(i) = h_loc_comb_leaves[i];
            Kokkos::deep_copy(Kokkos::subview(W.leaves, Kokkos::make_pair(0, nl_eval)), ml);
        }
        if (n_owned > 0) {
            auto leaves = W.leaves, cbeg = W.cbeg, cend = W.cend, leaf_of = W.leaf_of;
            Kokkos::parallel_for("let_leaf_of", nl_eval, KOKKOS_LAMBDA(int q) {
                const int c = leaves(q);
                for (int k = cbeg(c); k < cend(c); k++) leaf_of(k) = c;
            });
        }

        // =========================================================================
        // PHASE 4: Dual-Tree Interaction Lists (ONLY for local cells `d_loc_cells`!)
        //          + Kokkos Wigner-Chebyshev O(p^3) M2L + L2L + L2P + P2P
        // =========================================================================
        let_ensure(W.far_cnt, (size_t)std::max(1, tot_nc), "let_fc");
        let_ensure(W.near_cnt, (size_t)std::max(1, tot_nc), "let_ncnt");
        let_ensure(W.far_ptr, (size_t)(tot_nc + 1), "let_fp");
        let_ensure(W.near_ptr, (size_t)(tot_nc + 1), "let_np");
        Kokkos::deep_copy(Kokkos::subview(W.far_cnt, Kokkos::make_pair(0, std::max(1, tot_nc))), 0);
        Kokkos::deep_copy(Kokkos::subview(W.near_cnt, Kokkos::make_pair(0, std::max(1, tot_nc))), 0);
        Kokkos::deep_copy(Kokkos::subview(W.far_ptr, Kokkos::make_pair(0, tot_nc + 1)), 0);
        Kokkos::deep_copy(Kokkos::subview(W.near_ptr, Kokkos::make_pair(0, tot_nc + 1)), 0);

        auto cbeg = W.cbeg, cend = W.cend, cpar = W.cparent, cfirst = W.cfirst, cnch = W.cnchild;
        auto cz = W.cz;
        auto far_cnt = W.far_cnt, near_cnt = W.near_cnt;
        auto far_ptr = W.far_ptr, near_ptr = W.near_ptr;

        // Single-pass count ONLY on `loc_nc` local cells (remote cells keep 0 count), followed by a trivial integer scan
        // over `[0, tot_nc)` so `near_ptr(c)..near_ptr(c+1)` is a true prefix CSR!
        LetDualCount tot_lists{};
        if (tot_nc > 0 && loc_nc > 0) {
            Kokkos::parallel_for("let_dual_count", loc_nc, KOKKOS_LAMBDA(int idx) {
                const int a = d_loc_cells(idx);
                constexpr int ST_CAP = 256;
                int stk_m[ST_CAP], stk_o[ST_CAP];
                int sp = 0;
                const int loc_root = d_loc_cells(0);
                const int sr_f0 = cfirst(0), sr_kn = cnch(0);
                for (int k = 0; k < sr_kn; k++) {
                    stk_m[sp] = loc_root;
                    stk_o[sp] = sr_f0 + k;
                    sp++;
                }
                const int ba = cbeg(a);
                int nf = 0, nn_near = 0;
                while (sp > 0) {
                    sp--;
                    const int my_anc = stk_m[sp], other = stk_o[sp];
                    if (my_anc == other) {
                        const int kn = cnch(my_anc);
                        if (kn == 0) {
                            if (my_anc == a) nn_near++;
                            continue;
                        }
                        if (my_anc == a) continue;
                        const int f0 = cfirst(my_anc);
                        int ch_a = f0;
                        for (int k = 0; k < kn; k++) {
                            const int ch = f0 + k;
                            if (cbeg(ch) <= ba && ba < cend(ch)) { ch_a = ch; break; }
                        }
                        for (int k = 0; k < kn; k++) {
                            stk_m[sp] = ch_a; stk_o[sp] = f0 + k; sp++;
                        }
                        continue;
                    }
                    const bool my_first = cbeg(my_anc) < cbeg(other);
                    const int u = my_first ? my_anc : other;
                    const int v = my_first ? other  : my_anc;
                    const double dx = cz(u, 0) - cz(v, 0), dy = cz(u, 1) - cz(v, 1), dz = cz(u, 2) - cz(v, 2);
                    const double dist = Kokkos::sqrt(dx * dx + dy * dy + dz * dz), ru = cz(u, 3), rv = cz(v, 3);
                    if (ru + rv < theta_mac * dist && dist - ru - rv > min_sep) {
                        if (my_anc == a) nf++;
                        continue;
                    }
                    const bool ul = (cnch(u) == 0), vl = (cnch(v) == 0);
                    if (ul && vl) {
                        if (my_anc == a) nn_near++;
                        continue;
                    }
                    const bool split_u = !ul && (vl || ru >= rv);
                    const bool split_my = my_first ? split_u : !split_u;
                    if (split_my) {
                        if (my_anc == a) continue;
                        const int f0 = cfirst(my_anc), kn = cnch(my_anc);
                        int ch_a = f0;
                        for (int k = 0; k < kn; k++) {
                            const int ch = f0 + k;
                            if (cbeg(ch) <= ba && ba < cend(ch)) { ch_a = ch; break; }
                        }
                        stk_m[sp] = ch_a; stk_o[sp] = other; sp++;
                    } else {
                        const int fo = cfirst(other), ko = cnch(other);
                        for (int k = 0; k < ko; k++) {
                            stk_m[sp] = my_anc; stk_o[sp] = fo + k; sp++;
                        }
                    }
                }
                far_cnt(a) = nf;
                near_cnt(a) = nn_near;
            });
            Kokkos::parallel_scan("let_dual_scan", tot_nc, KOKKOS_LAMBDA(int a, LetDualCount& upd, const bool final_pass) {
                const int nf = far_cnt(a), nn_near = near_cnt(a);
                if (final_pass) {
                    far_ptr(a) = upd.nf;
                    near_ptr(a) = upd.nn;
                    if (a + 1 == tot_nc) {
                        far_ptr(tot_nc) = upd.nf + nf;
                        near_ptr(tot_nc) = upd.nn + nn_near;
                    }
                }
                upd.nf += nf;
                upd.nn += nn_near;
            }, tot_lists);
        }

        let_ensure(W.far_idx, std::max<size_t>(1, (size_t)tot_lists.nf), "let_fi");
        let_ensure(W.near_idx, std::max<size_t>(1, (size_t)tot_lists.nn), "let_ni");
        auto far_idx = W.far_idx, near_idx = W.near_idx;

        if (loc_nc > 0) {
            Kokkos::parallel_for("let_dual_fill_lists", loc_nc, KOKKOS_LAMBDA(int idx) {
                const int a = d_loc_cells(idx);
                if (far_ptr(a) == far_ptr(a + 1) && near_ptr(a) == near_ptr(a + 1)) return;
                constexpr int ST_CAP = 256;
                int stk_m[ST_CAP], stk_o[ST_CAP];
                int sp = 0;
                const int loc_root = d_loc_cells(0);
                const int sr_f0 = cfirst(0), sr_kn = cnch(0);
                for (int k = 0; k < sr_kn; k++) {
                    stk_m[sp] = loc_root;
                    stk_o[sp] = sr_f0 + k;
                    sp++;
                }
                const int ba = cbeg(a);
                int wf = far_ptr(a), wn = near_ptr(a);
                while (sp > 0) {
                    sp--;
                    const int my_anc = stk_m[sp], other = stk_o[sp];
                    if (my_anc == other) {
                        const int kn = cnch(my_anc);
                        if (kn == 0) {
                            if (my_anc == a) near_idx(wn++) = a;
                            continue;
                        }
                        if (my_anc == a) continue;
                        const int f0 = cfirst(my_anc);
                        int ch_a = f0;
                        for (int k = 0; k < kn; k++) {
                            const int ch = f0 + k;
                            if (cbeg(ch) <= ba && ba < cend(ch)) { ch_a = ch; break; }
                        }
                        for (int k = 0; k < kn; k++) {
                            stk_m[sp] = ch_a; stk_o[sp] = f0 + k; sp++;
                        }
                        continue;
                    }
                    const bool my_first = cbeg(my_anc) < cbeg(other);
                    const int u = my_first ? my_anc : other;
                    const int v = my_first ? other  : my_anc;
                    const double dx = cz(u, 0) - cz(v, 0), dy = cz(u, 1) - cz(v, 1), dz = cz(u, 2) - cz(v, 2);
                    const double dist = Kokkos::sqrt(dx * dx + dy * dy + dz * dz), ru = cz(u, 3), rv = cz(v, 3);
                    if (ru + rv < theta_mac * dist && dist - ru - rv > min_sep) {
                        if (my_anc == a) far_idx(wf++) = other;
                        continue;
                    }
                    const bool ul = (cnch(u) == 0), vl = (cnch(v) == 0);
                    if (ul && vl) {
                        if (my_anc == a) near_idx(wn++) = other;
                        continue;
                    }
                    const bool split_u = !ul && (vl || ru >= rv);
                    const bool split_my = my_first ? split_u : !split_u;
                    if (split_my) {
                        if (my_anc == a) continue;
                        const int f0 = cfirst(my_anc), kn = cnch(my_anc);
                        int ch_a = f0;
                        for (int k = 0; k < kn; k++) {
                            const int ch = f0 + k;
                            if (cbeg(ch) <= ba && ba < cend(ch)) { ch_a = ch; break; }
                        }
                        stk_m[sp] = ch_a; stk_o[sp] = other; sp++;
                    } else {
                        const int fo = cfirst(other), ko = cnch(other);
                        for (int k = 0; k < ko; k++) {
                            stk_m[sp] = my_anc; stk_o[sp] = fo + k; sp++;
                        }
                    }
                }
            });
        }

        auto M = W.M, M1 = W.M1, L = W.L;
        using team_policy = Kokkos::TeamPolicy<>;
        using member = team_policy::member_type;

        auto run_let_m2l_from_ord = [&](const Kokkos::View<double**, Kokkos::LayoutRight>& Msrc, int p_ord) {
            const int nr_ord = (p_ord + 1) * (p_ord + 1);
            const int nt_ord = (p_ord + 1) * (p_ord + 2) / 2;
            const int np_ord = p_ord * (p_ord + 1) / 2;
            Kokkos::deep_copy(Kokkos::subview(L, Kokkos::make_pair(0, tot_nc), Kokkos::make_pair(0, nr_ord)), 0.0);
            if (loc_nc <= 0) return;
            auto fx90 = W.fx90, fxm90 = W.fxm90, bx90 = W.bx90, bxm90 = W.bxm90;
            auto fact = W.fact;
            auto pair_n = W.pair_n, pair_m = W.pair_m, tri_k = W.tri_k, tri_l = W.tri_l;
            const int NP = np_ord, NR = nr_ord, NT = nt_ord, p = p_ord;
            constexpr bool host_space = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
            if constexpr (host_space) {
                Kokkos::parallel_for("let_m2l_host", Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>>(0, loc_nc),
                    KOKKOS_LAMBDA(int idx) {
                    const int c = d_loc_cells(idx);
                    const int f0 = far_ptr(c), f1 = far_ptr(c + 1);
                    if (f0 == f1) return;
                    constexpr int NR_MAX = (PMAX + 1) * (PMAX + 1);
                    double A[NR_MAX], B[NR_MAX], Cw[NR_MAX], Lacc[NR_MAX], Tz[2 * PMAX + 2];
                    double cs_ph[PMAX + 1], sn_ph[PMAX + 1], cs_th[PMAX + 1], sn_th[PMAX + 1];
                    for (int i = 0; i < NR; i++) Lacc[i] = 0.0;
                    for (int f = f0; f < f1; f++) {
                        const int s = far_idx(f);
                        // Canonical symmetric orientation by spatial centre (rank-independent orientation!)
                        const bool c_before_s = (cz(c, 0) < cz(s, 0)) ||
                                                (cz(c, 0) == cz(s, 0) && (cz(c, 1) < cz(s, 1) ||
                                                (cz(c, 1) == cz(s, 1) && cz(c, 2) < cz(s, 2))));
                        const int lo = c_before_s ? c : s, hi = c_before_s ? s : c;
                        const double Rx = cz(lo, 0) - cz(hi, 0), Ry = cz(lo, 1) - cz(hi, 1), Rz = cz(lo, 2) - cz(hi, 2);
                        const double r = Kokkos::sqrt(Rx * Rx + Ry * Ry + Rz * Rz), inv_r = 1.0 / r;
                        double ct = Rz * inv_r;
                        ct = ct > 1.0 ? 1.0 : (ct < -1.0 ? -1.0 : ct);
                        const double st_th = Kokkos::sqrt(Kokkos::fmax(0.0, 1.0 - ct * ct));
                        const double r_xy = Kokkos::sqrt(Rx * Rx + Ry * Ry);
                        const double c1_ph = r_xy > 0.0 ? (Rx / r_xy) : 1.0;
                        const double s1_ph = r_xy > 0.0 ? (Ry / r_xy) : 0.0;
                        cs_ph[0] = 1.0; sn_ph[0] = 0.0;
                        cs_th[0] = 1.0; sn_th[0] = 0.0;
                        for (int m = 1; m <= p; m++) {
                            cs_ph[m] = cs_ph[m - 1] * c1_ph - sn_ph[m - 1] * s1_ph;
                            sn_ph[m] = sn_ph[m - 1] * c1_ph + cs_ph[m - 1] * s1_ph;
                            cs_th[m] = cs_th[m - 1] * ct    - sn_th[m - 1] * st_th;
                            sn_th[m] = sn_th[m - 1] * ct    + cs_th[m - 1] * st_th;
                        }
                        const bool c_is_lo = c_before_s;
                        for (int i = 0; i < NR; i++) A[i] = Msrc(s, i);
                        double rpow = inv_r;
                        for (int j = 0; j <= p; j++) { Tz[j] = fact(j) * rpow; rpow *= inv_r; }

                        auto rz_tab = [&](double* v, const double* cs, const double* sn) {
                            for (int nn = 1; nn <= p; nn++) {
                                double* vn = v + nn * nn;
                                for (int mm = 1; mm <= nn; mm++) {
                                    const double a = vn[2 * mm - 1], b = vn[2 * mm];
                                    vn[2 * mm - 1] = a * cs[mm] - b * sn[mm];
                                    vn[2 * mm]     = a * sn[mm] + b * cs[mm];
                                }
                            }
                        };
                        auto rx_csr = [&](const double* in, double* out, const DevCSR& Rm) {
                            const int* rp = Rm.ptr.data();
                            const int* rc = Rm.col.data();
                            const double* rv = Rm.val.data();
                            for (int row = 0; row < NR; row++) {
                                double acc = 0.0;
                                for (int k = rp[row]; k < rp[row + 1]; k++) acc += rv[k] * in[rc[k]];
                                out[row] = acc;
                            }
                        };

                        rz_tab(A, cs_ph, sn_ph); rx_csr(A, B, fx90); rz_tab(B, cs_th, sn_th); rx_csr(B, A, fxm90);
                        for (int k = 0; k <= p; k++) {
                            for (int l = 0; l <= k; l++) {
                                double sre = 0.0, sim = 0.0;
                                for (int nn = l; nn + k <= p; nn++) {
                                    const double tt = Tz[nn + k];
                                    const double re = l ? A[nn * nn + 2 * l - 1] : A[nn * nn];
                                    const double im = l ? A[nn * nn + 2 * l] : 0.0;
                                    const double sg = (!c_is_lo && (nn & 1)) ? -1.0 : 1.0;
                                    sre += sg * re * tt; sim += sg * im * tt;
                                }
                                const double fs = c_is_lo ? (((k + l) & 1) ? -1.0 : 1.0) : ((l & 1) ? -1.0 : 1.0);
                                if (l == 0) B[k * k] = fs * sre;
                                else { B[k * k + 2 * l - 1] = fs * sre; B[k * k + 2 * l] = -fs * sim; }
                            }
                        }
                        rx_csr(B, Cw, bxm90); rz_tab(Cw, cs_th, sn_th); rx_csr(Cw, B, bx90); rz_tab(B, cs_ph, sn_ph);
                        for (int i = 0; i < NR; i++) Lacc[i] += B[i];
                    }
                    for (int i = 0; i < NR; i++) L(c, i) = Lacc[i];
                });
                return;
            }
            using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
            using SV = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
#if defined(KOKKOS_ENABLE_HIP)
            constexpr int M2L_TEAM_SZ = 64;
#else
            constexpr int M2L_TEAM_SZ = 32;
#endif
            const size_t bytes = 3 * SV::shmem_size(NR) + SV::shmem_size(2 * p + 2) + 4 * SV::shmem_size(p + 1);
            const int* __restrict__ loc_p = d_loc_cells.data();
            const int* __restrict__ fp_p = far_ptr.data();
            const int* __restrict__ fi_p = far_idx.data();
            const int* __restrict__ pn_p = pair_n.data();
            const int* __restrict__ pm_p = pair_m.data();
            const int* __restrict__ tk_p = tri_k.data();
            const int* __restrict__ tl_p = tri_l.data();
            const double* __restrict__ fact_p = fact.data();
            const int* __restrict__ fx90_ptr = fx90.ptr.data(), * __restrict__ fx90_col = fx90.col.data();
            const double* __restrict__ fx90_val = fx90.val.data();
            const int* __restrict__ fxm90_ptr = fxm90.ptr.data(), * __restrict__ fxm90_col = fxm90.col.data();
            const double* __restrict__ fxm90_val = fxm90.val.data();
            const int* __restrict__ bxm90_ptr = bxm90.ptr.data(), * __restrict__ bxm90_col = bxm90.col.data();
            const double* __restrict__ bxm90_val = bxm90.val.data();
            const int* __restrict__ bx90_ptr = bx90.ptr.data(), * __restrict__ bx90_col = bx90.col.data();
            const double* __restrict__ bx90_val = bx90.val.data();
            const int M_stride = (int)Msrc.extent(1);
            const int L_stride = (int)L.extent(1);
            const double* __restrict__ M_p = Msrc.data();
            double* __restrict__ L_p = L.data();
            Kokkos::parallel_for("let_m2l_gpu", team_policy(loc_nc, M2L_TEAM_SZ).set_scratch_size(0, Kokkos::PerTeam(bytes)),
                KOKKOS_LAMBDA(const member& t) {
                const int idx = t.league_rank();
                const int c = loc_p[idx];
                const int f0 = fp_p[c], f1 = fp_p[c + 1];
                if (f0 == f1) return;
                SV A_v(t.team_scratch(0), NR), B_v(t.team_scratch(0), NR), Lacc_v(t.team_scratch(0), NR);
                SV Tz_v(t.team_scratch(0), 2 * p + 2);
                SV cs_ph_v(t.team_scratch(0), p + 1), sn_ph_v(t.team_scratch(0), p + 1);
                SV cs_th_v(t.team_scratch(0), p + 1), sn_th_v(t.team_scratch(0), p + 1);
                double* __restrict__ A = A_v.data();
                double* __restrict__ B = B_v.data();
                double* __restrict__ Lacc = Lacc_v.data();
                double* __restrict__ Tz = Tz_v.data();
                double* __restrict__ cs_ph = cs_ph_v.data();
                double* __restrict__ sn_ph = sn_ph_v.data();
                double* __restrict__ cs_th = cs_th_v.data();
                double* __restrict__ sn_th = sn_th_v.data();
                const int tr = t.team_rank();
                for (int i = tr; i < NR; i += M2L_TEAM_SZ) Lacc[i] = 0.0;
                for (int f = f0; f < f1; f++) {
                    const int s = fi_p[f];
                    const bool c_before_s = (cz(c, 0) < cz(s, 0)) ||
                                            (cz(c, 0) == cz(s, 0) && (cz(c, 1) < cz(s, 1) ||
                                            (cz(c, 1) == cz(s, 1) && cz(c, 2) < cz(s, 2))));
                    const int lo = c_before_s ? c : s, hi = c_before_s ? s : c;
                    const bool c_is_lo = c_before_s;
                    const double* __restrict__ Ms = M_p + (size_t)s * M_stride;
                    for (int i = tr; i < NR; i += M2L_TEAM_SZ) A[i] = Ms[i];
                    if (tr == 0) {
                        const double Rx = cz(lo, 0) - cz(hi, 0), Ry = cz(lo, 1) - cz(hi, 1), Rz = cz(lo, 2) - cz(hi, 2);
                        const double r_xy2 = Rx * Rx + Ry * Ry;
                        const double r2 = r_xy2 + Rz * Rz;
                        const double inv_r = fast_rsqrt(r2);
                        double ct = Rz * inv_r;
                        ct = ct > 1.0 ? 1.0 : (ct < -1.0 ? -1.0 : ct);
                        double c1_ph = 1.0, s1_ph = 0.0, st_th = 0.0;
                        if (r_xy2 > 0.0) {
                            const double inv_rxy = fast_rsqrt(r_xy2);
                            c1_ph = Rx * inv_rxy;
                            s1_ph = Ry * inv_rxy;
                            st_th = (r_xy2 * inv_rxy) * inv_r;
                        }
                        cs_ph[0] = 1.0; sn_ph[0] = 0.0; cs_th[0] = 1.0; sn_th[0] = 0.0;
                        for (int m = 1; m <= p; m++) {
                            cs_ph[m] = cs_ph[m - 1] * c1_ph - sn_ph[m - 1] * s1_ph;
                            sn_ph[m] = sn_ph[m - 1] * c1_ph + cs_ph[m - 1] * s1_ph;
                            cs_th[m] = cs_th[m - 1] * ct    - sn_th[m - 1] * st_th;
                            sn_th[m] = sn_th[m - 1] * ct    + cs_th[m - 1] * st_th;
                        }
                        double rpow = inv_r;
                        for (int j = 0; j <= p; j++) { Tz[j] = fact_p[j] * rpow; rpow *= inv_r; }
                        for (int j = p + 1; j < 2 * p + 2; j++) Tz[j] = 0.0;
                    }
                    t.team_barrier();
                    auto rz = [&](double* __restrict__ v, const double* __restrict__ cs_tab, const double* __restrict__ sn_tab) {
                        for (int q = tr; q < NP; q += M2L_TEAM_SZ) {
                            const int nn = pn_p[q], mm = pm_p[q];
                            const double cs = cs_tab[mm], sn = sn_tab[mm];
                            double* vn = v + nn * nn;
                            const double a = vn[2 * mm - 1], b = vn[2 * mm];
                            vn[2 * mm - 1] = a * cs - b * sn; vn[2 * mm] = a * sn + b * cs;
                        }
                        t.team_barrier();
                    };
                    auto rx = [&](const double* __restrict__ in, double* __restrict__ out,
                                  const int* __restrict__ rp, const int* __restrict__ rc, const double* __restrict__ rv) {
                        for (int row = tr; row < NR; row += M2L_TEAM_SZ) {
                            double acc = 0.0;
                            const int k0 = rp[row], k1 = rp[row + 1];
                            for (int k = k0; k < k1; k++) acc += rv[k] * in[rc[k]];
                            out[row] = acc;
                        }
                        t.team_barrier();
                    };
                    rz(A, cs_ph, sn_ph);
                    rx(A, B, fx90_ptr, fx90_col, fx90_val);
                    rz(B, cs_th, sn_th);
                    rx(B, A, fxm90_ptr, fxm90_col, fxm90_val);
                    for (int q = tr; q < NT; q += M2L_TEAM_SZ) {
                        const int k = tk_p[q], l = tl_p[q];
                        double sre = 0.0, sim = 0.0;
                        for (int nn = l; nn + k <= p; nn++) {
                            const double tt = Tz[nn + k];
                            const double re = l ? A[nn * nn + 2 * l - 1] : A[nn * nn];
                            const double im = l ? A[nn * nn + 2 * l] : 0.0;
                            const double sg = (!c_is_lo && (nn & 1)) ? -1.0 : 1.0;
                            sre += sg * re * tt; sim += sg * im * tt;
                        }
                        const double fs = c_is_lo ? (((k + l) & 1) ? -1.0 : 1.0) : ((l & 1) ? -1.0 : 1.0);
                        if (l == 0) B[k * k] = fs * sre;
                        else { B[k * k + 2 * l - 1] = fs * sre; B[k * k + 2 * l] = -fs * sim; }
                    }
                    t.team_barrier();
                    rx(B, A, bxm90_ptr, bxm90_col, bxm90_val);
                    rz(A, cs_th, sn_th);
                    rx(A, B, bx90_ptr, bx90_col, bx90_val);
                    rz(B, cs_ph, sn_ph);
                    for (int i = tr; i < NR; i += M2L_TEAM_SZ) Lacc[i] += B[i];
                    t.team_barrier();
                }
                double* __restrict__ Lc = L_p + (size_t)c * L_stride;
                for (int i = tr; i < NR; i += M2L_TEAM_SZ) Lc[i] = Lacc[i];
            });
        };
        auto run_let_m2l_from = [&](const Kokkos::View<double**, Kokkos::LayoutRight>& Msrc) {
            run_let_m2l_from_ord(Msrc, p);
        };

        auto run_let_l2l_ord = [&](int p_ord) {
            const int NR = (p_ord + 1) * (p_ord + 1);
            const int NT = (p_ord + 1) * (p_ord + 2) / 2;
            const int p = p_ord;
            const int n_levs = (int)loc_comb_level_start.size() - 1;
            auto tri_k = W.tri_k, tri_l = W.tri_l;
            constexpr bool host_space = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
            for (int lev = 1; lev < n_levs; lev++) {
                const int l0 = loc_comb_level_start[lev], l1 = loc_comb_level_start[lev + 1];
                if constexpr (host_space) {
                    Kokkos::parallel_for("let_l2l", Kokkos::RangePolicy<>(l0, l1), KOKKOS_LAMBDA(int idx) {
                        const int c = d_loc_cells(idx);
                        const int pa = cpar(c);
                        if (pa <= 0) return;   // pa == 0 is the synthetic super-root (L(0) == 0; local root starts its own L)!
                        kc Y[TRI_CAP];
                        reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, Y);
                        const double* Lp = &L(pa, 0);
                        double* Lc = &L(c, 0);
                        for (int qn = 0; qn <= p; qn++)
                            for (int r = 0; r <= qn; r++) {
                                kc v(0.0);
                                for (int j = 0; j + qn <= p; j++)
                                    for (int i = -j; i <= j; i++) {
                                        const int ri = r + i;
                                        if (ri > qn + j || -ri > qn + j) continue;
                                        v += Kokkos::conj(getY(Y, j, i)) * getR(Lp, qn + j, ri);
                                    }
                                addR(Lc, qn, r, v);
                            }
                    });
                } else {
                    using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
                    using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
                    using SC = Kokkos::View<kc*, scratch, Kokkos::MemoryUnmanaged>;
                    const size_t shmem = 2 * SD::shmem_size(NR) + SC::shmem_size(NT);
                    Kokkos::parallel_for("let_l2l",
                        team_policy(l1 - l0, 64).set_scratch_size(0, Kokkos::PerTeam(shmem)),
                        KOKKOS_LAMBDA(const member& t) {
                        const int c = d_loc_cells(l0 + t.league_rank());
                        const int pa = cpar(c);
                        if (pa <= 0) return;
                        SD sLp(t.team_scratch(0), NR), sLc(t.team_scratch(0), NR);
                        SC sY(t.team_scratch(0), NT);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) {
                            sLp(i) = L(pa, i);
                            sLc(i) = L(c, i);
                        });
                        Kokkos::single(Kokkos::PerTeam(t), [&]() {
                            reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, sY.data());
                        });
                        t.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NT), [&](int idx_t) {
                            const int qn = tri_k(idx_t), r = tri_l(idx_t);
                            kc v(0.0);
                            for (int j = 0; j + qn <= p; j++)
                                for (int i = -j; i <= j; i++) {
                                    const int ri = r + i;
                                    if (ri > qn + j || -ri > qn + j) continue;
                                    v += Kokkos::conj(getY(sY.data(), j, i)) * getR(sLp.data(), qn + j, ri);
                                }
                            addR(sLc.data(), qn, r, v);
                        });
                        t.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { L(c, i) = sLc(i); });
                    });
                }
            }
        };
        auto run_let_l2l = [&]() { run_let_l2l_ord(p); };

        // Pass 1: M2L + near-field P2P + L2L + L2P onto local slice [i0_loc, i0_loc + n_owned)
        let_ensure(W.ax, std::max(1, n_owned), "let_ax");
        let_ensure(W.ay, std::max(1, n_owned), "let_ay");
        let_ensure(W.az, std::max(1, n_owned), "let_az");
        if (want_pot) let_ensure(W.sphi, std::max(1, n_owned), "let_sphi");
        if (want_grad || want_jerk) {
            let_ensure(W.gx, std::max(1, n_owned), "let_gx");
            let_ensure(W.gy, std::max(1, n_owned), "let_gy");
            let_ensure(W.gz, std::max(1, n_owned), "let_gz");
        }

        auto ax = W.ax, ay = W.ay, az = W.az, sphi = W.sphi;
        auto gx_pre = W.gx, gy_pre = W.gy, gz_pre = W.gz;
        auto leaves = W.leaves, sorig = W.sorig, leaf_of = W.leaf_of, perm = W.perm;
        auto sx = W.sx, sy = W.sy, sz = W.sz, sm = W.sm;
        auto ssid = W.ssid, scid = W.scid, sgrp = W.sgrp;

        if (n_owned > 0) {
            const bool is_spline = (prm.kernel == 2 && h_soft > 0.0);
            if (want_pot && !want_acc && !want_grad) {
                launch_fmm_p2p_pot(nl_eval, 0, n_owned, prm.G, h_soft, is_spline,
                                   leaves, cbeg, cend, near_ptr, near_idx, sorig, sx, sy, sz, sm, sphi);
            } else {
                launch_fmm_p2p_acc(nl_eval, 0, n_owned, prm.G, prm.kernel, h_soft, is_spline, cross_mode, has_sid, false,
                                   leaves, cbeg, cend, near_ptr, near_idx, sorig, sx, sy, sz, sm, ssid, scid, sgrp, ax, ay, az);
            }
        }

        auto oax = dom.local.ax, oay = dom.local.ay, oaz = dom.local.az;
        if (!cross_mode) {
            run_let_m2l_from(M);
            run_let_l2l();
            if (n_owned > 0) {
                const double G = prm.G;
                const bool do_acc = (want_acc || want_grad);
                Kokkos::parallel_for("let_l2p", n_owned, KOKKOS_LAMBDA(int k) {
                    const int i = i0_loc + perm(k);
                    const int c = leaf_of(k);
                    kc Y[TRI_CAP];
                    reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                    const double* Lc = &L(c, 0);
                    if (want_pot) {
                        double pot = 0.0;
                        for (int kk = 0; kk <= p; kk++) {
                            pot += (getR(Lc, kk, 0) * Kokkos::conj(Y[tri(kk, 0)])).real();
                            for (int l = 1; l <= kk; l++)
                                pot += 2.0 * (getR(Lc, kk, l) * Kokkos::conj(Y[tri(kk, l)])).real();
                        }
                        ophi(i) = sphi(k) - G * pot;
                    }
                    if (do_acc) {
                        double fx, fy, fz;
                        l2p_grad_eval(Lc, Y, p, fx, fy, fz);
                        oax(i) = ax(k) + G * fx;
                        oay(i) = ay(k) + G * fy;
                        oaz(i) = az(k) + G * fz;
                    }
                });
            }
        } else {
            const double G = prm.G;
            for (int src_grp = 0; src_grp < 2; src_grp++) {
                const int sink_grp = 1 - src_grp;
                run_let_m2l_from(src_grp == 0 ? M : M1);
                run_let_l2l();
                if (n_owned > 0) {
                    Kokkos::parallel_for("let_cross_l2p", n_owned, KOKKOS_LAMBDA(int k) {
                        if (sgrp(k) != sink_grp) return;
                        const int i = i0_loc + perm(k);
                        const int c = leaf_of(k);
                        kc Y[TRI_CAP];
                        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                        const double* Lc = &L(c, 0);
                        double fx, fy, fz;
                        l2p_grad_eval(Lc, Y, p, fx, fy, fz);
                        const double akx = ax(k) + G * fx, aky = ay(k) + G * fy, akz = az(k) + G * fz;
                        oax(i) = akx; oay(i) = aky; oaz(i) = akz;
                        // Precompute fast-sink (sgrp == 1) diagonal Hessian contraction against slow sources (src_grp == 0)
                        // before src_grp == 1 overwrites `L` with fast-source local expansions!
                        if (want_grad && pg == p && src_grp == 0) {
                            if (p < 2) { gx_pre(k) = 0.0; gy_pre(k) = 0.0; gz_pre(k) = 0.0; return; }
                            double hxx, hxy, hxz, hyy, hyz, hzz;
                            l2p_hess_eval(Lc, Y, p, hxx, hxy, hxz, hyy, hyz, hzz);
                            gx_pre(k) = G * (hxx * akx + hxy * aky + hxz * akz);
                            gy_pre(k) = G * (hxy * akx + hyy * aky + hyz * akz);
                            gz_pre(k) = G * (hxz * akx + hyz * aky + hzz * akz);
                        }
                    });
                }
            }
        }
        Kokkos::fence();
        const double t_pass1_done = let_now();

        // =========================================================================
        // PHASE 5: Analytical Rantala (2021) Pass-2 FSI Gradient + Optional Exact FMM-Jerk over Cached LET!
        // =========================================================================
        if (want_grad || (want_jerk && !cross_mode)) {
            const int p_pass1 = p;
            const int p = pg;
            const int NR = NR_PG;
            const int NT = (pg + 1) * (pg + 2) / 2;
            let_ensure(W.sax, std::max(1, tot_np), "let_sax");
            let_ensure(W.say, std::max(1, tot_np), "let_say");
            let_ensure(W.saz, std::max(1, tot_np), "let_saz");
            let_ensure(W.sw,  std::max(1, tot_np), "let_sw");
            auto sax = W.sax, say = W.say, saz = W.saz, sw = W.sw;
            auto gx = W.gx, gy = W.gy, gz = W.gz;
            Kokkos::deep_copy(Kokkos::subview(sw, Kokkos::make_pair(0, tot_np)), 1.0);

            const bool do_jerk = (want_jerk && !cross_mode);
            Kokkos::View<double*> jx_d, jy_d, jz_d;
            if (do_jerk) {
                jx_d = ScratchArena::global().view_1d<double>(std::max(1, n_owned));
                jy_d = ScratchArena::global().view_1d<double>(std::max(1, n_owned));
                jz_d = ScratchArena::global().view_1d<double>(std::max(1, n_owned));
            }

            const bool mixed_pg = (pg < p_pass1 && pg >= 1);
            if (pg < p_pass1) {
                if (!cross_mode) {
                    if (pg >= 1) {
                        run_let_m2l_from_ord(M, pg);
                        run_let_l2l_ord(pg);
                    }
                } else {
                    const double G = prm.G;
                    for (int src_grp = 0; src_grp < 2; src_grp++) {
                        const int sink_grp = 1 - src_grp;
                        if (pg >= 1) {
                            run_let_m2l_from_ord(src_grp == 0 ? M : M1, pg);
                            run_let_l2l_ord(pg);
                        }
                        if (src_grp == 0 && n_owned > 0) {
                            Kokkos::parallel_for("let_cross_diag_pg", n_owned, KOKKOS_LAMBDA(int k) {
                                if (sgrp(k) != sink_grp) return;
                                const int c = leaf_of(k);
                                const double* Lc = &L(c, 0);
                                kc Y[TRI_CAP];
                                reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), pg, Y);
                                double fx, fy, fz;
                                l2p_grad_eval(Lc, Y, pg, fx, fy, fz);
                                const double akx = ax(k) + G * fx;
                                const double aky = ay(k) + G * fy;
                                const double akz = az(k) + G * fz;
                                sax(k) = akx; say(k) = aky; saz(k) = akz;
                                if (pg < 2) { gx(k) = 0.0; gy(k) = 0.0; gz(k) = 0.0; return; }
                                double hxx, hxy, hxz, hyy, hyz, hzz;
                                l2p_hess_eval(Lc, Y, pg, hxx, hxy, hxz, hyy, hyz, hzz);
                                gx(k) = G * (hxx * akx + hxy * aky + hxz * akz);
                                gy(k) = G * (hxy * akx + hyy * aky + hyz * akz);
                                gz(k) = G * (hxz * akx + hyz * aky + hzz * akz);
                            });
                        }
                    }
                }
            }

            auto invx = dom.local.vx, invy = dom.local.vy, invz = dom.local.vz;
            if (n_owned > 0) {
                const double G = prm.G;
                Kokkos::parallel_for("let_grad_diag", n_owned, KOKKOS_LAMBDA(int k) {
                    if (cross_mode && mixed_pg && sgrp(k) != 0) return;
                    const int i = i0_loc + perm(k);
                    const int c = leaf_of(k);
                    const double* Lc = &L(c, 0);
                    kc Y[TRI_CAP];
                    double akx = 0.0, aky = 0.0, akz = 0.0;
                    if (want_grad) {
                        if (mixed_pg) {
                            reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                            double fx, fy, fz;
                            l2p_grad_eval(Lc, Y, p, fx, fy, fz);
                            akx = ax(k) + G * fx;
                            aky = ay(k) + G * fy;
                            akz = az(k) + G * fz;
                        } else {
                            akx = oax(i); aky = oay(i); akz = oaz(i);
                        }
                        sax(k) = akx; say(k) = aky; saz(k) = akz;
                    }
                    if (cross_mode && sgrp(k) != 0) {
                        if (p < 2) { gx(k) = 0.0; gy(k) = 0.0; gz(k) = 0.0; }
                        return;
                    }
                    if (p < 2) {
                        if (want_grad) { gx(k) = 0.0; gy(k) = 0.0; gz(k) = 0.0; }
                        if (do_jerk) { jx_d(k) = 0.0; jy_d(k) = 0.0; jz_d(k) = 0.0; }
                        return;
                    }
                    if (!(want_grad && mixed_pg)) {
                        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p - 2, Y);
                    }
                    double hxx, hxy, hxz, hyy, hyz, hzz;
                    l2p_hess_eval(Lc, Y, p, hxx, hxy, hxz, hyy, hyz, hzz);
                    if (want_grad) {
                        gx(k) = G * (hxx * akx + hxy * aky + hxz * akz);
                        gy(k) = G * (hxy * akx + hyy * aky + hyz * akz);
                        gz(k) = G * (hxz * akx + hyz * aky + hzz * akz);
                    }
                    if (do_jerk) {
                        const double vkx = invx(i), vky = invy(i), vkz = invz(i);
                        jx_d(k) = G * (hxx * vkx + hxy * vky + hxz * vkz);
                        jy_d(k) = G * (hxy * vkx + hyy * vky + hyz * vkz);
                        jz_d(k) = G * (hxz * vkx + hyz * vky + hzz * vkz);
                    }
                });
            }

            auto run_let_pass2_dipole = [&](bool is_jerk_pass, double out_scale,
                                            Kokkos::View<double*> diag_x, Kokkos::View<double*> diag_y, Kokkos::View<double*> diag_z,
                                            Kokkos::View<double*> out_x, Kokkos::View<double*> out_y, Kokkos::View<double*> out_z) {
                const bool cm = is_jerk_pass ? false : cross_mode;
                const int n_dip_grps = cm ? 2 : 1;
                if (is_jerk_pass && n_owned > 0) {
                    Kokkos::parallel_for("let_jerk_gather", n_owned, KOKKOS_LAMBDA(int k) {
                        const int i = i0_loc + perm(k);
                        sax(k) = invx(i); say(k) = invy(i); saz(k) = invz(i);
                    });
                }
                auto tri_k = W.tri_k, tri_l = W.tri_l;
                constexpr bool host_space_dip = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
                for (int grp = 0; grp < n_dip_grps; grp++) {
                    auto Mg = (grp == 0) ? M : M1;
                    Kokkos::deep_copy(Kokkos::subview(Mg, Kokkos::make_pair(0, tot_nc), Kokkos::make_pair(0, NR)), 0.0);
                    if (loc_nc > 0) {
                        Kokkos::parallel_for("let_dip_p2m", nl_eval, KOKKOS_LAMBDA(int q) {
                            const int c = leaves(q);
                            kc Y[TRI_CAP];
                            double* Mc = &Mg(c, 0);
                            for (int k = cbeg(c); k < cend(c); k++) {
                                if (cm && sgrp(k) != grp) continue;
                                const double d0 = sm(k) * sax(k), d1 = sm(k) * say(k), d2 = sm(k) * saz(k);
                                reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                                for (int nn = 1; nn <= p; nn++)
                                    for (int mm = 0; mm <= nn; mm++) {
                                        kc dxY, dyY, dzY;
                                        grad_conjY(Y, nn, mm, dxY, dyY, dzY);
                                        addR(Mc, nn, mm, d0 * dxY + d1 * dyY + d2 * dzY);
                                    }
                            }
                        });
                        const int n_levs = (int)loc_comb_level_start.size() - 1;
                        for (int lev = n_levs - 2; lev >= 0; lev--) {
                            const int l0 = loc_comb_level_start[lev], l1 = loc_comb_level_start[lev + 1];
                            if constexpr (host_space_dip) {
                                Kokkos::parallel_for("let_dip_m2m", Kokkos::RangePolicy<>(l0, l1), KOKKOS_LAMBDA(int idx) {
                                    const int c = d_loc_cells(idx);
                                    if (cnch(c) == 0) return;
                                    double* Mp = &Mg(c, 0);
                                    kc Y[TRI_CAP];
                                    for (int q = 0; q < cnch(c); q++) {
                                        const int ch = cfirst(c) + q;
                                        reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);
                                        const double* Mc = &Mg(ch, 0);
                                        for (int nn = 0; nn <= p; nn++)
                                            for (int mm = 0; mm <= nn; mm++) {
                                                kc v(0.0);
                                                for (int k = 0; k <= nn; k++)
                                                    for (int l = -k; l <= k; l++) {
                                                        const int ml = mm - l;
                                                        if (ml > nn - k || -ml > nn - k) continue;
                                                        v += Kokkos::conj(getY(Y, k, l)) * getR(Mc, nn - k, ml);
                                                    }
                                                addR(Mp, nn, mm, v);
                                            }
                                    }
                                });
                            } else {
                                using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
                                using SD = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
                                using SC = Kokkos::View<kc*, scratch, Kokkos::MemoryUnmanaged>;
                                const size_t shmem = 2 * SD::shmem_size(NR) + SC::shmem_size(NT);
                                Kokkos::parallel_for("let_dip_m2m",
                                    team_policy(l1 - l0, 64).set_scratch_size(0, Kokkos::PerTeam(shmem)),
                                    KOKKOS_LAMBDA(const member& t) {
                                    const int c = d_loc_cells(l0 + t.league_rank());
                                    const int nch = cnch(c);
                                    if (nch == 0) return;
                                    SD sMp(t.team_scratch(0), NR), sMc(t.team_scratch(0), NR);
                                    SC sY(t.team_scratch(0), NT);
                                    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { sMp(i) = Mg(c, i); });
                                    t.team_barrier();
                                    for (int q = 0; q < nch; q++) {
                                        const int ch = cfirst(c) + q;
                                        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { sMc(i) = Mg(ch, i); });
                                        Kokkos::single(Kokkos::PerTeam(t), [&]() {
                                            reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, sY.data());
                                        });
                                        t.team_barrier();
                                        Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NT), [&](int idx_t) {
                                            const int nn = tri_k(idx_t), mm = tri_l(idx_t);
                                            kc v(0.0);
                                            for (int k = 0; k <= nn; k++)
                                                for (int l = -k; l <= k; l++) {
                                                    const int ml = mm - l;
                                                    if (ml > nn - k || -ml > nn - k) continue;
                                                    v += Kokkos::conj(getY(sY.data(), k, l)) * getR(sMc.data(), nn - k, ml);
                                                }
                                            addR(sMp.data(), nn, mm, v);
                                        });
                                        t.team_barrier();
                                    }
                                    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { Mg(c, i) = sMp(i); });
                                });
                            }
                        }
                    }
                }
                Kokkos::fence();

                const double t_p2_ex0 = let_now();
                Kokkos::View<double*, Kokkos::HostSpace> h_sax("h_sax", n_owned), h_say("h_say", n_owned), h_saz("h_saz", n_owned);
                if (n_owned > 0) {
                    Kokkos::deep_copy(h_sax, Kokkos::subview(sax, Kokkos::make_pair(0, n_owned)));
                    Kokkos::deep_copy(h_say, Kokkos::subview(say, Kokkos::make_pair(0, n_owned)));
                    Kokkos::deep_copy(h_saz, Kokkos::subview(saz, Kokkos::make_pair(0, n_owned)));
                }
                Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> h_Mdip("h_Mdip", tot_nc, NR);
                Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> h_Mdip1("h_Mdip1", cm ? tot_nc : 0, NR);
                auto copy_M_to_host = [&](const Kokkos::View<double**, Kokkos::LayoutRight>& src,
                                          Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>& dst) {
                    if ((int)src.extent(1) == NR) {
                        Kokkos::deep_copy(dst, Kokkos::subview(src, Kokkos::make_pair(0, tot_nc), Kokkos::ALL));
                    } else {
                        Kokkos::View<double**, Kokkos::LayoutRight> tmp("let_M_pack", tot_nc, NR);
                        Kokkos::parallel_for("let_M_pack_d2h", tot_nc, KOKKOS_LAMBDA(int c) {
                            for (int m = 0; m < NR; m++) tmp(c, m) = src(c, m);
                        });
                        Kokkos::deep_copy(dst, tmp);
                    }
                };
                copy_M_to_host(M, h_Mdip);
                if (cm) copy_M_to_host(M1, h_Mdip1);

                const int n_mul_p2 = cm ? (2 * NR) : NR;
                const int tag_m = is_jerk_pass ? 532 : 530;
                const int tag_a = is_jerk_pass ? 533 : 531;
                std::vector<std::vector<LetAccPkt>> send_A_buf(peers.size()), recv_A_buf(peers.size());
                mpi_reqs.clear();
                for (size_t q = 0; q < peers.size(); q++) {
                    const auto& pp = peers[q];
                    if (!pp.srv_M_cells.empty()) {
                        send_M_buf[q].resize(pp.srv_M_cells.size() * (size_t)n_mul_p2);
                        for (size_t i = 0; i < pp.srv_M_cells.size(); i++) {
                            const int comb_c = loc_to_comb[pp.srv_M_cells[i]];
                            for (int m = 0; m < NR; m++) send_M_buf[q][i * (size_t)n_mul_p2 + m] = h_Mdip(comb_c, m);
                            if (cm)
                                for (int m = 0; m < NR; m++) send_M_buf[q][i * (size_t)n_mul_p2 + NR + m] = h_Mdip1(comb_c, m);
                        }
                    }
                    if (pp.recv_n_M > 0) {
                        recv_M_buf[q].resize((size_t)pp.recv_n_M * (size_t)n_mul_p2);
                        MPI_Request rq;
                        MPI_CHECK(MPI_Irecv(recv_M_buf[q].data(), pp.recv_n_M * n_mul_p2, MPI_DOUBLE, pp.rank, tag_m, MPIComm::comm(), &rq));
                        mpi_reqs.push_back(rq);
                    }
                    if (!send_M_buf[q].empty()) {
                        MPI_Request sq;
                        MPI_CHECK(MPI_Isend(send_M_buf[q].data(), (int)send_M_buf[q].size(), MPI_DOUBLE, pp.rank, tag_m, MPIComm::comm(), &sq));
                        mpi_reqs.push_back(sq);
                    }
                    if (!pp.srv_P_sorted_idx.empty()) {
                        send_A_buf[q].resize(pp.srv_P_sorted_idx.size());
                        for (size_t i = 0; i < pp.srv_P_sorted_idx.size(); i++) {
                            const int k = pp.srv_P_sorted_idx[i];
                            send_A_buf[q][i] = LetAccPkt{h_sax(k), h_say(k), h_saz(k)};
                        }
                    }
                    if (pp.recv_n_P > 0) {
                        recv_A_buf[q].resize(pp.recv_n_P);
                        MPI_Request rq;
                        MPI_CHECK(MPI_Irecv(recv_A_buf[q].data(), pp.recv_n_P * (int)sizeof(LetAccPkt), MPI_BYTE, pp.rank, tag_a, MPIComm::comm(), &rq));
                        mpi_reqs.push_back(rq);
                    }
                    if (!send_A_buf[q].empty()) {
                        MPI_Request sq;
                        MPI_CHECK(MPI_Isend(send_A_buf[q].data(), (int)send_A_buf[q].size() * (int)sizeof(LetAccPkt), MPI_BYTE, pp.rank, tag_a, MPIComm::comm(), &sq));
                        mpi_reqs.push_back(sq);
                    }
                }
                if (!mpi_reqs.empty()) MPI_CHECK(MPI_Waitall((int)mpi_reqs.size(), mpi_reqs.data(), MPI_STATUSES_IGNORE));

                for (size_t q = 0; q < peers.size(); q++) {
                    const int r = peers[q].rank;
                    if (rem_to_comb[r].empty()) continue;
                    const auto& slots = rem[r].cell_slot_of_wanted_M;
                    for (size_t i = 0; i < slots.size(); i++) {
                        const int comb_c = rem_to_comb[r][slots[i]];
                        for (int m = 0; m < NR; m++) h_Mdip(comb_c, m) = recv_M_buf[q][i * (size_t)n_mul_p2 + m];
                        if (cm)
                            for (int m = 0; m < NR; m++) h_Mdip1(comb_c, m) = recv_M_buf[q][i * (size_t)n_mul_p2 + NR + m];
                    }
                }
                auto copy_M_to_dev = [&](const Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>& src,
                                         Kokkos::View<double**, Kokkos::LayoutRight>& dst) {
                    if ((int)dst.extent(1) == NR) {
                        Kokkos::deep_copy(Kokkos::subview(dst, Kokkos::make_pair(0, tot_nc), Kokkos::ALL), src);
                    } else {
                        Kokkos::View<double**, Kokkos::LayoutRight> tmp("let_M_unpack", tot_nc, NR);
                        Kokkos::deep_copy(tmp, src);
                        Kokkos::parallel_for("let_M_unpack_h2d", tot_nc, KOKKOS_LAMBDA(int c) {
                            for (int m = 0; m < NR; m++) dst(c, m) = tmp(c, m);
                        });
                    }
                };
                copy_M_to_dev(h_Mdip, M);
                if (cm) copy_M_to_dev(h_Mdip1, M1);

                if (tot_np > n_owned) {
                    auto irange = Kokkos::make_pair(n_owned, tot_np);
                    auto dax = Kokkos::subview(sax, irange), day = Kokkos::subview(say, irange), daz = Kokkos::subview(saz, irange);
                    auto max_v = Kokkos::create_mirror_view(dax), may_v = Kokkos::create_mirror_view(day), maz_v = Kokkos::create_mirror_view(daz);
                    for (size_t q = 0; q < peers.size(); q++) {
                        const int base = peers[q].imp_part_offset - n_owned;
                        const auto& abuf = recv_A_buf[q];
                        for (size_t i = 0; i < abuf.size(); i++) {
                            max_v(base + i) = abuf[i].ax;
                            may_v(base + i) = abuf[i].ay;
                            maz_v(base + i) = abuf[i].az;
                        }
                    }
                    Kokkos::deep_copy(dax, max_v);
                    Kokkos::deep_copy(day, may_v);
                    Kokkos::deep_copy(daz, maz_v);
                }
                lst.t_pass2_exchange += let_now() - t_p2_ex0;

                if (n_owned > 0) {
                    const bool is_spline = (prm.kernel == 2 && h_soft > 0.0);
                    launch_fmm_p2p_grad(nl_eval, 0, n_owned, prm.G, prm.kernel, h_soft, is_spline, cm, has_sid, false,
                                        leaves, cbeg, cend, near_ptr, near_idx, sorig,
                                        sx, sy, sz, sm, sw, sax, say, saz, ssid, scid, sgrp, diag_x, diag_y, diag_z);
                }
                for (int dp_pass = 0; dp_pass < n_dip_grps; dp_pass++) {
                    run_let_m2l_from_ord(dp_pass == 0 ? M : M1, pg);
                    run_let_l2l_ord(pg);
                    if (n_owned > 0) {
                        const double G = prm.G;
                        Kokkos::parallel_for("let_dip_l2p", n_owned, KOKKOS_LAMBDA(int k) {
                            const int i = i0_loc + perm(k);
                            const bool take = !cm || (sgrp(k) == (1 - dp_pass));
                            if (dp_pass == 0) {
                                double addx = 0.0, addy = 0.0, addz = 0.0;
                                if (take) {
                                    const int c = leaf_of(k);
                                    kc Y[TRI_CAP];
                                    reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                                    const double* Lc = &L(c, 0);
                                    double fx, fy, fz;
                                    l2p_grad_eval(Lc, Y, p, fx, fy, fz);
                                    addx = G * fx; addy = G * fy; addz = G * fz;
                                }
                                out_x(i) = out_scale * (diag_x(k) + addx);
                                out_y(i) = out_scale * (diag_y(k) + addy);
                                out_z(i) = out_scale * (diag_z(k) + addz);
                            } else if (take) {
                                const int c = leaf_of(k);
                                kc Y[TRI_CAP];
                                reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                                const double* Lc = &L(c, 0);
                                double fx, fy, fz;
                                l2p_grad_eval(Lc, Y, p, fx, fy, fz);
                                out_x(i) += out_scale * G * fx;
                                out_y(i) += out_scale * G * fy;
                                out_z(i) += out_scale * G * fz;
                            }
                        });
                    }
                }
                Kokkos::fence();
            };

            if (want_grad) run_let_pass2_dipole(false, coeff_dt2, gx, gy, gz, ogx, ogy, ogz);
            if (do_jerk)   run_let_pass2_dipole(true,  1.0,       jx_d, jy_d, jz_d, ojx, ojy, ojz);
        }
        lst.t_eval = (let_now() - t_exch_done) - lst.t_pass2_exchange;
        (void)t_pass1_done;
    }

    if (out_stats) *out_stats = lst;
#endif
}

void fmm_let_run_core(DomainParticles& dom, int i0_loc, int n_loc, int cross_split_loc,
                      const FmmParams& prm,
                      bool want_acc, bool want_grad, bool want_pot, double coeff_dt2,
                      Kokkos::View<double*> ogx, Kokkos::View<double*> ogy, Kokkos::View<double*> ogz,
                      Kokkos::View<double*> ophi, FmmLetStats* out_stats,
                      bool want_jerk = false,
                      Kokkos::View<double*> ojx = {}, Kokkos::View<double*> ojy = {},
                      Kokkos::View<double*> ojz = {}) {
    if (prm.p <= 8) {
        fmm_let_run_core_p<8>(dom, i0_loc, n_loc, cross_split_loc, prm, want_acc, want_grad, want_pot, coeff_dt2,
                              ogx, ogy, ogz, ophi, out_stats, want_jerk, ojx, ojy, ojz);
    } else if (prm.p <= 12) {
        fmm_let_run_core_p<12>(dom, i0_loc, n_loc, cross_split_loc, prm, want_acc, want_grad, want_pot, coeff_dt2,
                               ogx, ogy, ogz, ophi, out_stats, want_jerk, ojx, ojy, ojz);
    } else {
        fmm_let_run_core_p<PMAX>(dom, i0_loc, n_loc, cross_split_loc, prm, want_acc, want_grad, want_pot, coeff_dt2,
                                 ogx, ogy, ogz, ophi, out_stats, want_jerk, ojx, ojy, ojz);
    }
}

}  // namespace

void fmm_let_release() {
    delete g_let;
    g_let = nullptr;
}

void fmm_let_accelerations(DomainParticles& dom, const FmmParams& prm, FmmLetStats* stats) {
    Kokkos::View<double*> empty_v;
    fmm_let_run_core(dom, 0, dom.N_owned, -1, prm, true, false, false, 0.0, empty_v, empty_v, empty_v, empty_v, stats);
}

void fmm_let_accelerations_and_gradient(DomainParticles& dom, const FmmParams& prm, double coeff_dt2,
                                        Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
                                        FmmLetStats* stats) {
    Kokkos::View<double*> empty_v;
    fmm_let_run_core(dom, 0, dom.N_owned, -1, prm, true, true, false, coeff_dt2, gx, gy, gz, empty_v, stats);
}

void fmm_let_subset_accelerations(DomainParticles& dom, int i0_loc, int n_loc, const FmmParams& prm,
                                  FmmLetStats* stats) {
    Kokkos::View<double*> empty_v;
    fmm_let_run_core(dom, i0_loc, n_loc, -1, prm, true, false, false, 0.0, empty_v, empty_v, empty_v, empty_v, stats);
}

void fmm_let_subset_accelerations_and_gradient(DomainParticles& dom, int i0_loc, int n_loc, const FmmParams& prm,
                                               double coeff_dt2,
                                               Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
                                               FmmLetStats* stats) {
    Kokkos::View<double*> empty_v;
    fmm_let_run_core(dom, i0_loc, n_loc, -1, prm, true, true, false, coeff_dt2, gx, gy, gz, empty_v, stats);
}

void fmm_let_subset_accelerations_grad_and_jerk(DomainParticles& dom, int i0_loc, int n_loc, const FmmParams& prm,
                                                double coeff_dt2,
                                                Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
                                                Kokkos::View<double*> jx, Kokkos::View<double*> jy, Kokkos::View<double*> jz,
                                                FmmLetStats* stats) {
    Kokkos::View<double*> empty_v;
    const bool want_g = gx.extent(0) > 0;
    fmm_let_run_core(dom, i0_loc, n_loc, -1, prm, true, want_g, false, coeff_dt2, gx, gy, gz, empty_v, stats,
                     true, jx, jy, jz);
}

void fmm_let_cross_accelerations(DomainParticles& dom, int slow_start_loc, int slow_count_loc, int fast_count_loc,
                                 const FmmParams& prm, FmmLetStats* stats) {
    Kokkos::View<double*> empty_v;
    fmm_let_run_core(dom, slow_start_loc, slow_count_loc + fast_count_loc, slow_count_loc, prm,
                     true, false, false, 0.0, empty_v, empty_v, empty_v, empty_v, stats);
}

void fmm_let_cross_accelerations_and_gradient(DomainParticles& dom, int slow_start_loc, int slow_count_loc, int fast_count_loc,
                                              const FmmParams& prm, double coeff_dt2,
                                              Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
                                              FmmLetStats* stats) {
    Kokkos::View<double*> empty_v;
    fmm_let_run_core(dom, slow_start_loc, slow_count_loc + fast_count_loc, slow_count_loc, prm,
                     true, true, false, coeff_dt2, gx, gy, gz, empty_v, stats);
}

void fmm_let_potential(DomainParticles& dom, const FmmParams& prm, Kokkos::View<double*> phi,
                       FmmLetStats* stats) {
    Kokkos::View<double*> empty_v;
    fmm_let_run_core(dom, 0, dom.N_owned, -1, prm, false, false, true, 0.0, empty_v, empty_v, empty_v, phi, stats);
}

double fmm_let_total_potential_energy(DomainParticles& dom, const FmmParams& prm, FmmLetStats* stats) {
    const int n_owned = dom.N_owned;
    Kokkos::View<double*> phi("let_pe_phi", std::max(1, n_owned));
    fmm_let_potential(dom, prm, phi, stats);
    double loc_pe = 0.0;
    if (n_owned > 0) {
        auto pm = dom.local.mass;
        Kokkos::parallel_reduce("let_pe_sum", n_owned, KOKKOS_LAMBDA(int i, double& s) {
            s += 0.5 * pm(i) * phi(i);
        }, loc_pe);
    }
#ifdef USE_MPI
    if (MPIComm::is_distributed()) {
        double glob_pe = 0.0;
        MPI_CHECK(MPI_Allreduce(&loc_pe, &glob_pe, 1, MPI_DOUBLE, MPI_SUM, MPIComm::comm()));
        return glob_pe;
    }
#endif
    return loc_pe;
}
