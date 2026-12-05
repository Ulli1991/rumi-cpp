// GPU fast multipole method (Kokkos). See fmm.h; derivations, identity checks and the CPU reference in tools/fmm
// (harmonics.h, harm_test.cpp, fmm_sph.cpp). Formulas, with Phi = sum q / |x - x_i|, phi = -G Phi:
//   regular   Y_n^m(x) = r^n / (n+m)! P_n^m(cos t) e^{i m phi}   (no Condon-Shortley phase)
//   P2M  M_n^m = sum q conj(Y_n^m(x_i - z))
//   M2M  M_n^m(parent) += sum_{k,l} conj(Y_k^l(d)) M_{n-k}^{m-l}(child),  d = z_child - z_parent
//   M2L  along z by rotation: Q = Rx(-90) Rz(-theta) Rx(90) Rz(-phi) maps R = z_lo - z_hi to r z^,
//        T_j^0(r z^) = j!/r^{j+1};  L_lo <- (-1)^k sum_n M'_n^{-l} T_{n+k},  L_hi <- sum_n (-1)^n M'_n^{-l} T_{n+k}
//   L2L  L_q^r(child) += sum_{j,i} conj(Y_j^i(s)) L_{q+j}^{r+i},  s = z_child - z_parent
//   L2P  Phi(z + y) = sum L_k^l conj(Y_k^l(y)), a = G grad Phi
// Expansions of real distributions are stored in real form: degree n at offset n^2 as (a_0, a_1, b_1, ..., a_n, b_n),
// v_n^m = a_m + i b_m, v_n^{-m} = (-1)^m conj(v_n^m).
#include "fmm.h"
#include "constants.h"
#include <Kokkos_Complex.hpp>
#include <Kokkos_Sort.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace {

using kc = Kokkos::complex<double>;
constexpr int PMAX = 20;
constexpr int TRI_MAX = (PMAX + 1) * (PMAX + 2) / 2;
constexpr int MORTON_BITS = 21;

KOKKOS_INLINE_FUNCTION int tri(int n, int m) { return n * (n + 1) / 2 + m; }

// Regular solid harmonics, m >= 0 only (recurrences of tools/fmm/harmonics.h)
KOKKOS_INLINE_FUNCTION void reg_pos(double x, double y, double z, int p, kc* Y) {
    const double r2 = x * x + y * y + z * z;
    const kc w(x, y);
    Y[0] = 1.0;
    for (int m = 1; m <= p; m++) Y[tri(m, m)] = Y[tri(m - 1, m - 1)] * w / (2.0 * m);
    for (int m = 0; m < p; m++) Y[tri(m + 1, m)] = z * Y[tri(m, m)];
    for (int m = 0; m <= p; m++)
        for (int n = m + 2; n <= p; n++)
            Y[tri(n, m)] = ((2.0 * n - 1.0) * z * Y[tri(n - 1, m)] - r2 * Y[tri(n - 2, m)]) / ((double)(n + m) * (n - m));
}
KOKKOS_INLINE_FUNCTION kc getY(const kc* Y, int n, int m) {   // any m, 0 outside |m| <= n
    if (n < 0 || m > n || -m > n) return kc(0.0);
    if (m >= 0) return Y[tri(n, m)];
    kc c = Kokkos::conj(Y[tri(n, -m)]);
    return ((-m) & 1) ? -c : c;
}
KOKKOS_INLINE_FUNCTION kc getR(const double* v, int n, int m) {   // real form, any m
    if (n < 0 || m > n || -m > n) return kc(0.0);
    const double* vn = v + n * n;
    int am = m < 0 ? -m : m;
    kc c = am ? kc(vn[2 * am - 1], vn[2 * am]) : kc(vn[0], 0.0);
    if (m < 0) { c = Kokkos::conj(c); if (am & 1) c = -c; }
    return c;
}
KOKKOS_INLINE_FUNCTION void addR(double* v, int n, int m, kc c) {   // m >= 0
    double* vn = v + n * n;
    if (m == 0) vn[0] += c.real();
    else { vn[2 * m - 1] += c.real(); vn[2 * m] += c.imag(); }
}

// Gradient of conj(Y_n^m(y)) wrt y = (x, y, z): exact solid-harmonic lowering identities
KOKKOS_INLINE_FUNCTION void grad_conjY(const kc* Y, int n, int m, kc& dx, kc& dy, kc& dz) {
    dz = Kokkos::conj(getY(Y, n - 1, m));
    const kc ym = Kokkos::conj(getY(Y, n - 1, m - 1)), yp = Kokkos::conj(getY(Y, n - 1, m + 1));
    dx = 0.5 * (ym - yp);
    dy = kc(0.0, -0.5) * (ym + yp);
}

// Near-field kernel: acceleration factor g(r) and radial derivative factor k(r) = g'(r)/r; Newtonian for r >= h
KOKKOS_INLINE_FUNCTION double kernel_g(double r2, int type, double h) {
    double r = Kokkos::sqrt(r2);
    if (type != 2 || r >= h) { double ir = 1.0 / r; return ir * ir * ir; }
    double hinv = 1.0 / h, u = r * hinv;
    return hinv * hinv * hinv * spline_g_inner(u);
}

KOKKOS_INLINE_FUNCTION void kernel_gk(double r2, int type, double h, double& g, double& k) {
    if (type == 2 && h > 0.0) {
        Softening s{1, 0.0, h};
        s.spline_gk(r2, g, k);
        return;
    }
    const double ir = 1.0 / Kokkos::sqrt(r2), ir3 = ir * ir * ir;
    g = ir3;
    k = -3.0 * ir3 * ir * ir;
}

KOKKOS_INLINE_FUNCTION uint64_t spread3(uint64_t v) {   // 21 bits -> every third bit
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8) & 0x100f00f00f00f00fULL;
    v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2) & 0x1249249249249249ULL;
    return v;
}

// ---------------------------------------------------------------------------------------------------------------
// Host: rotation matrices of the +-90 degree x rotations, in real form, sparse (tools/fmm/harmonics.h)
using sc = std::complex<double>;
inline int hidx(int n, int m) { return n * n + n + m; }
void regular_host(const double x[3], int p, std::vector<sc>& Y) {
    Y.assign((p + 1) * (p + 1), 0.0);
    const double r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    const sc w(x[0], x[1]);
    Y[hidx(0, 0)] = 1.0;
    for (int m = 1; m <= p; m++) Y[hidx(m, m)] = Y[hidx(m - 1, m - 1)] * w / (2.0 * m);
    for (int m = 0; m < p; m++) Y[hidx(m + 1, m)] = x[2] * Y[hidx(m, m)];
    for (int m = 0; m <= p; m++)
        for (int n = m + 2; n <= p; n++)
            Y[hidx(n, m)] = ((2.0 * n - 1.0) * x[2] * Y[hidx(n - 1, m)] - r2 * Y[hidx(n - 2, m)]) / ((double)(n + m) * (n - m));
    for (int n = 1; n <= p; n++)
        for (int m = 1; m <= n; m++) Y[hidx(n, -m)] = ((m & 1) ? -1.0 : 1.0) * std::conj(Y[hidx(n, m)]);
}
// S_n of Y_n(Rx(ang) x) = S_n Y_n(x) by an exact Gauss-Legendre x uniform quadrature over the sphere
std::vector<sc> rotation_x(int n, double ang) {
    const int d = 2 * n + 1, nmu = n + 2, nphi = 2 * n + 3;
    std::vector<double> mu(nmu), w(nmu);
    for (int i = 0; i < nmu; i++) {
        double x = std::cos(M_PI * (i + 0.75) / (nmu + 0.5)), dp = 0;
        for (int it = 0; it < 100; it++) {
            double p0 = 1, p1 = x;
            for (int k = 2; k <= nmu; k++) { double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
            dp = nmu * (x * p1 - p0) / (x * x - 1);
            double dx = p1 / dp;
            x -= dx;
            if (std::abs(dx) < 1e-16) break;
        }
        mu[i] = x; w[i] = 2.0 / ((1 - x * x) * dp * dp);
    }
    std::vector<sc> S(d * d, 0.0), Yx, Yq;
    std::vector<double> norm(d, 0.0);
    const double c = std::cos(ang), s = std::sin(ang);
    for (int i = 0; i < nmu; i++)
        for (int j = 0; j < nphi; j++) {
            double st = std::sqrt(std::max(0.0, 1 - mu[i] * mu[i])), ph = 2 * M_PI * j / nphi;
            double x[3] = {st * std::cos(ph), st * std::sin(ph), mu[i]};
            double q[3] = {x[0], c * x[1] - s * x[2], s * x[1] + c * x[2]};
            regular_host(x, n, Yx);
            regular_host(q, n, Yq);
            double wt = w[i] * 2 * M_PI / nphi;
            for (int mp = -n; mp <= n; mp++) {
                sc cy = std::conj(Yx[hidx(n, mp)]) * wt;
                norm[mp + n] += std::norm(Yx[hidx(n, mp)]) * wt;
                for (int m = -n; m <= n; m++) S[(m + n) * d + mp + n] += Yq[hidx(n, m)] * cy;
            }
        }
    for (int m = 0; m < d; m++) for (int mp = 0; mp < d; mp++) S[m * d + mp] /= norm[mp];
    return S;
}
// Sparse real matrix of v -> conj(S) v (or conj(S)^T v) over all degrees: rows r (global index n^2 + local)
struct HostCSR { std::vector<int> ptr, col; std::vector<double> val; };
HostCSR real_map(int p, const std::vector<std::vector<sc>>& S, bool transpose) {
    HostCSR out;
    out.ptr.push_back(0);
    for (int n = 0; n <= p; n++) {
        const int d = 2 * n + 1;
        std::vector<double> Mr(d * d, 0.0);
        for (int c = 0; c < d; c++) {
            std::vector<sc> v(d, 0.0), o(d, 0.0);
            int m = (c + 1) / 2;
            sc unit = (c == 0) ? sc(1, 0) : ((c & 1) ? sc(1, 0) : sc(0, 1));
            v[m + n] = unit;
            if (m > 0) v[-m + n] = ((m & 1) ? -1.0 : 1.0) * std::conj(unit);
            for (int a = 0; a < d; a++) {
                sc acc = 0;
                for (int b = 0; b < d; b++) acc += std::conj(transpose ? S[n][b * d + a] : S[n][a * d + b]) * v[b];
                o[a] = acc;
            }
            for (int r = 0; r < d; r++) {
                int mo = (r + 1) / 2;
                Mr[r * d + c] = (r == 0) ? o[mo + n].real() : ((r & 1) ? o[mo + n].real() : o[mo + n].imag());
            }
        }
        double mx = 0;
        for (double v : Mr) mx = std::max(mx, std::abs(v));
        for (int r = 0; r < d; r++) {
            for (int c = 0; c < d; c++)
                if (std::abs(Mr[r * d + c]) > 1e-14 * mx) { out.col.push_back(n * n + c); out.val.push_back(Mr[r * d + c]); }
            out.ptr.push_back((int)out.col.size());
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
struct DevCSR {
    Kokkos::View<int*> ptr, col;
    Kokkos::View<double*> val;
};
DevCSR to_dev(const HostCSR& h, const char* name) {
    DevCSR d;
    d.ptr = Kokkos::View<int*>(std::string(name) + "_ptr", h.ptr.size());
    d.col = Kokkos::View<int*>(std::string(name) + "_col", std::max<size_t>(1, h.col.size()));
    d.val = Kokkos::View<double*>(std::string(name) + "_val", std::max<size_t>(1, h.val.size()));
    auto hp = Kokkos::create_mirror_view(d.ptr); auto hc = Kokkos::create_mirror_view(d.col);
    auto hv = Kokkos::create_mirror_view(d.val);
    for (size_t i = 0; i < h.ptr.size(); i++) hp(i) = h.ptr[i];
    for (size_t i = 0; i < h.col.size(); i++) { hc(i) = h.col[i]; hv(i) = h.val[i]; }
    Kokkos::deep_copy(d.ptr, hp); Kokkos::deep_copy(d.col, hc); Kokkos::deep_copy(d.val, hv);
    return d;
}

struct State {
    int p = -1;
    DevCSR fx90, fxm90, bx90, bxm90;
    Kokkos::View<double*> fact;                     // j!
    Kokkos::View<int*> pair_n, pair_m;              // (n, m >= 1) pairs for z rotations
    Kokkos::View<int*> tri_k, tri_l;                // (k, l >= 0) for the z translation
    // per call
    Kokkos::View<uint64_t*> keys;
    Kokkos::View<int*> perm, leaf_of;
    Kokkos::View<double*> sx, sy, sz, sm, ax, ay, az;
    Kokkos::View<int*> sorig;                       // i0 + perm(i), precomputed once for P2P/L2P/grad
    Kokkos::View<double*> sax, say, saz, sw, gx, gy, gz;
    Kokkos::View<double*> px, py, pz, pax, pay, paz, pgx, pgy, pgz;
    Kokkos::View<double*> aax, aay, aaz, agx, agy, agz, eax, eay, eaz;
    Kokkos::View<int*> ssid, scid, sgrp;
    Kokkos::View<int*> cbeg, cend, cparent, cfirst, cnchild, cmin_cid, cmax_cid;
    Kokkos::View<double*[4]> gbox;                  // fixed octant box centre (0..2) and half-width (3)
    Kokkos::View<int*[8]> oct_end;                  // per-level octant split indices
    Kokkos::View<int*> child_off;                   // per-level child prefix offsets
    Kokkos::View<double*[4]> cz;                    // centre of mass (or fixed box centre), rmax
    Kokkos::View<double**, Kokkos::LayoutRight> M, L;
    Kokkos::View<int*> far_ptr, far_idx, near_ptr, near_idx, leaves;
};
State* g_state = nullptr;

void setup(State& S, int p) {
    if (S.p == p) return;
    S.p = p;
    std::vector<std::vector<sc>> Sx(p + 1), Sxm(p + 1);
    for (int n = 0; n <= p; n++) { Sx[n] = rotation_x(n, M_PI / 2); Sxm[n] = rotation_x(n, -M_PI / 2); }
    S.fx90 = to_dev(real_map(p, Sx, false), "fx90");
    S.fxm90 = to_dev(real_map(p, Sxm, false), "fxm90");
    S.bx90 = to_dev(real_map(p, Sx, true), "bx90");
    S.bxm90 = to_dev(real_map(p, Sxm, true), "bxm90");
    S.fact = Kokkos::View<double*>("fmm_fact", 2 * p + 2);
    auto hf = Kokkos::create_mirror_view(S.fact);
    hf(0) = 1;
    for (int j = 1; j < 2 * p + 2; j++) hf(j) = hf(j - 1) * j;
    Kokkos::deep_copy(S.fact, hf);
    std::vector<int> pn, pm, tk, tl;
    for (int n = 1; n <= p; n++) for (int m = 1; m <= n; m++) { pn.push_back(n); pm.push_back(m); }
    for (int k = 0; k <= p; k++) for (int l = 0; l <= k; l++) { tk.push_back(k); tl.push_back(l); }
    auto up = [](const std::vector<int>& v, const char* nm) {
        Kokkos::View<int*> d(nm, v.size());
        auto h = Kokkos::create_mirror_view(d);
        for (size_t i = 0; i < v.size(); i++) h(i) = v[i];
        Kokkos::deep_copy(d, h);
        return d;
    };
    S.pair_n = up(pn, "fmm_pn"); S.pair_m = up(pm, "fmm_pm"); S.tri_k = up(tk, "fmm_tk"); S.tri_l = up(tl, "fmm_tl");
}

template <class V>
void ensure(V& v, size_t n, const char* name) { if (v.extent(0) < n) v = V(name, n); }

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

void fmm_release() { delete g_state; g_state = nullptr; }

static void fmm_run_impl(const Kokkos::View<double*>& x, const Kokkos::View<double*>& y, const Kokkos::View<double*>& z,
                         const Kokkos::View<double*>& m, const Kokkos::View<int*>& sid, int i0, int n,
                         int sink_i0, int sink_n,
                         const FmmParams& prm, bool want_grad, double coeff_dt2, int slow_count,
                         double box_scale, const double box_shift[3],
                         const Kokkos::View<double*>& ext_ax, const Kokkos::View<double*>& ext_ay, const Kokkos::View<double*>& ext_az,
                         Kokkos::View<double*> oax, Kokkos::View<double*> oay, Kokkos::View<double*> oaz,
                         Kokkos::View<double*> ogx, Kokkos::View<double*> ogy, Kokkos::View<double*> ogz,
                         FmmStats* stats, const std::function<void()>& sync_pass1_acc = {}) {
    if (n <= 0) return;
    const int s_i0 = sink_i0 < 0 ? i0 : sink_i0;
    const int s_n  = sink_i0 < 0 ? n  : std::max(0, sink_n);
    const int s_i1 = s_i0 + s_n;
    if (prm.p > PMAX) Kokkos::abort("fmm: p > PMAX");
    if (!g_state) g_state = new State;
    State& S = *g_state;
    setup(S, prm.p);
    const int p = prm.p, NR = (p + 1) * (p + 1), NT = (p + 1) * (p + 2) / 2;
    FmmStats st;
    double t0 = now();

    // ---- Morton keys, sort, sorted copies -------------------------------------------------------------------
    ensure(S.keys, n, "fmm_keys"); ensure(S.perm, n, "fmm_perm");
    ensure(S.sx, n, "fmm_sx"); ensure(S.sy, n, "fmm_sy"); ensure(S.sz, n, "fmm_sz"); ensure(S.sm, n, "fmm_sm");
    ensure(S.ax, n, "fmm_ax"); ensure(S.ay, n, "fmm_ay"); ensure(S.az, n, "fmm_az"); ensure(S.ssid, n, "fmm_ssid");
    ensure(S.scid, n, "fmm_scid"); ensure(S.sgrp, n, "fmm_sgrp"); ensure(S.leaf_of, n, "fmm_leaf_of"); ensure(S.sorig, n, "fmm_sorig");
    double lo[3], hi[3];
    {
        Kokkos::MinMaxScalar<double> rx, ry, rz;
        Kokkos::parallel_reduce("fmm_bbox_x", n, KOKKOS_LAMBDA(int i, Kokkos::MinMaxScalar<double>& v) {
            double q = x(i0 + i); if (q < v.min_val) v.min_val = q; if (q > v.max_val) v.max_val = q; }, Kokkos::MinMax<double>(rx));
        Kokkos::parallel_reduce("fmm_bbox_y", n, KOKKOS_LAMBDA(int i, Kokkos::MinMaxScalar<double>& v) {
            double q = y(i0 + i); if (q < v.min_val) v.min_val = q; if (q > v.max_val) v.max_val = q; }, Kokkos::MinMax<double>(ry));
        Kokkos::parallel_reduce("fmm_bbox_z", n, KOKKOS_LAMBDA(int i, Kokkos::MinMaxScalar<double>& v) {
            double q = z(i0 + i); if (q < v.min_val) v.min_val = q; if (q > v.max_val) v.max_val = q; }, Kokkos::MinMax<double>(rz));
        lo[0] = rx.min_val; lo[1] = ry.min_val; lo[2] = rz.min_val; hi[0] = rx.max_val; hi[1] = ry.max_val; hi[2] = rz.max_val;
    }
    const double raw_span = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    double size = raw_span * (1.0 + 1e-9) + 1e-300;
    if (prm.geometric_centers && raw_span > 0.0) {
        // Snap root box to a coarse power-of-2 grid (~span/32) with interior padding so d(lo, size)/dx_i == 0
        // identically for all particles, including the 6 bounding-box extrema (docs/FMM_FSI_MATH.md Theorem 3-4).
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
        if (box_scale > 1.0) {
            // Barnes (2026, arXiv:2602.06295) octave root-box resizing + origin shift, snapped to q_box so d(lo,size)/dx_i == 0
            size = std::max(size, std::floor((2.0 * box_scale * size) / q_box) * q_box);
            for (int d = 0; d < 3; d++) {
                const double slack = std::max(0.0, size - (hi[d] - lo[d]));
                lo[d] -= std::floor((box_shift[d] * slack) / q_box) * q_box;
            }
        }
    }
    const double scale = (double)(1u << MORTON_BITS) / size, lx = lo[0], ly = lo[1], lz = lo[2];
    auto keys = S.keys;
    auto perm = S.perm;
    Kokkos::parallel_for("fmm_keys", n, KOKKOS_LAMBDA(int i) {
        auto q = [&](double v, double l) {
            int64_t k = (int64_t)((v - l) * scale);
            return (uint64_t)(k < 0 ? 0 : (k > (1 << MORTON_BITS) - 1 ? (1 << MORTON_BITS) - 1 : k));
        };
        keys(i) = spread3(q(x(i0 + i), lx)) | (spread3(q(y(i0 + i), ly)) << 1) | (spread3(q(z(i0 + i), lz)) << 2);
        perm(i) = i;
    });
    auto keys_n = Kokkos::subview(keys, Kokkos::make_pair(0, n));
    auto perm_n = Kokkos::subview(perm, Kokkos::make_pair(0, n));
    Kokkos::Experimental::sort_by_key(Kokkos::DefaultExecutionSpace(), keys_n, perm_n);
    auto sx = S.sx, sy = S.sy, sz = S.sz, sm = S.sm;
    auto ssid = S.ssid, scid = S.scid, sgrp = S.sgrp;
    const bool has_sid = sid.extent(0) > 0;
    const int* cid_ptr = prm.cid;
    const bool has_cid = (cid_ptr != nullptr);
    const bool cross_mode = prm.cross_split >= 0 && prm.cross_split <= n;
    const int csplit = prm.cross_split;
    Kokkos::parallel_for("fmm_gather", n, KOKKOS_LAMBDA(int k) {
        const int orig = perm(k), i = i0 + orig;
        sx(k) = x(i); sy(k) = y(i); sz(k) = z(i); sm(k) = m(i);
        ssid(k) = has_sid ? sid(i) : -1;
        scid(k) = has_cid ? cid_ptr[i] : -1;
        sgrp(k) = cross_mode ? (orig < csplit ? 0 : 1) : 0;
    });

    // ---- tree topology on the device from sorted Morton keys (BFS order: levels contiguous, zero host copies) ----
    const size_t init_cap = std::max<size_t>(256, (size_t)(2 * (n / std::max(1, prm.n_leaf)) + 64));
    ensure(S.cbeg, init_cap, "fmm_cbeg"); ensure(S.cend, init_cap, "fmm_cend");
    ensure(S.cparent, init_cap, "fmm_cpar"); ensure(S.cfirst, init_cap, "fmm_cfirst");
    ensure(S.cnchild, init_cap, "fmm_cnch");
    if (S.gbox.extent(0) < init_cap) S.gbox = Kokkos::View<double*[4]>("fmm_gbox", init_cap);
    {
        auto d_cbeg = S.cbeg, d_cend = S.cend, d_cpar = S.cparent, d_cfirst = S.cfirst, d_cnch = S.cnchild;
        auto d_gbox = S.gbox;
        const double h0 = 0.5 * size;
        Kokkos::parallel_for("fmm_tree_root", 1, KOKKOS_LAMBDA(int) {
            d_cbeg(0) = 0; d_cend(0) = n; d_cpar(0) = -1; d_cfirst(0) = -1; d_cnch(0) = 0;
            d_gbox(0, 0) = lx + h0; d_gbox(0, 1) = ly + h0; d_gbox(0, 2) = lz + h0; d_gbox(0, 3) = h0;
        });
    }
    std::vector<int> level_start{0, 1};
    int c0 = 0, c1 = 1;
    const int leaf_cap = prm.n_leaf;
    for (int lev = 0; lev < MORTON_BITS && c1 > c0; lev++) {
        const int n_cur = c1 - c0;
        if (S.oct_end.extent(0) < (size_t)n_cur) S.oct_end = Kokkos::View<int*[8]>("fmm_oct_end", n_cur);
        ensure(S.child_off, (size_t)(n_cur + 1), "fmm_child_off");
        auto d_cbeg = S.cbeg, d_cend = S.cend, d_cfirst = S.cfirst, d_cnch = S.cnchild;
        auto d_oct = S.oct_end;
        auto d_off = S.child_off;
        const int shift = 3 * (MORTON_BITS - 1 - lev);
        int n_next = 0;
        Kokkos::parallel_scan("fmm_tree_scan_level", n_cur, KOKKOS_LAMBDA(int i, int& upd, const bool final_pass) {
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
        if (S.cbeg.extent(0) < (size_t)c2) {
            const size_t grow = std::max<size_t>((size_t)c2 * 2, 256);
            Kokkos::realloc(S.cbeg, grow); Kokkos::realloc(S.cend, grow);
            Kokkos::realloc(S.cparent, grow); Kokkos::realloc(S.cfirst, grow);
            Kokkos::realloc(S.cnchild, grow); Kokkos::realloc(S.gbox, grow);
        }
        auto w_cbeg = S.cbeg, w_cend = S.cend, w_cpar = S.cparent, w_cfirst = S.cfirst, w_cnch = S.cnchild;
        auto w_gbox = S.gbox;
        Kokkos::parallel_for("fmm_tree_emit_level", n_cur, KOKKOS_LAMBDA(int i) {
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
        c0 = c1;
        c1 = c2;
        level_start.push_back(c1);
    }
    const int nc = c1;
    ensure(S.leaves, std::max(1, nc), "fmm_leaves");
    int nl = 0;
    {
        auto d_cnch = S.cnchild, d_leaves = S.leaves;
        Kokkos::parallel_scan("fmm_collect_leaves", nc, KOKKOS_LAMBDA(int c, int& upd, const bool final_pass) {
            const int is_lf = (d_cnch(c) == 0) ? 1 : 0;
            if (final_pass && is_lf) d_leaves(upd) = c;
            upd += is_lf;
        }, nl);
    }
    st.n_cells = nc; st.n_leaves = nl;
    if (S.cz.extent(0) < (size_t)nc) S.cz = Kokkos::View<double*[4]>("fmm_cz", nc);
    ensure(S.cmin_cid, (size_t)nc, "fmm_cmin_cid");
    ensure(S.cmax_cid, (size_t)nc, "fmm_cmax_cid");
    if (S.M.extent(0) < (size_t)nc || (int)S.M.extent(1) != NR) {
        S.M = Kokkos::View<double**, Kokkos::LayoutRight>("fmm_M", nc, NR);
        S.L = Kokkos::View<double**, Kokkos::LayoutRight>("fmm_L", nc, NR);
    }
    auto cbeg = S.cbeg, cend = S.cend, cpar = S.cparent, cfirst = S.cfirst, cnch = S.cnchild, leaves = S.leaves;
    auto cmin_cid = S.cmin_cid, cmax_cid = S.cmax_cid;
    auto gbox = S.gbox;
    auto cz = S.cz;
    auto M = S.M, L = S.L;
    auto leaf_of = S.leaf_of;

    // ---- geometry: fixed octree box centre (or centre of mass), rmax, and cid interval per cell -----------------
    using team_policy = Kokkos::TeamPolicy<>;
    using member = team_policy::member_type;
    if (prm.geometric_centers) {
        Kokkos::parallel_for("fmm_geometry_fixed", team_policy(nc, Kokkos::AUTO), KOKKOS_LAMBDA(const member& t) {
            const int c = t.league_rank(), b = cbeg(c), e = cend(c);
            const double zx = gbox(c, 0), zy = gbox(c, 1), zz = gbox(c, 2);
            double r2 = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e), [&](int k, double& v) {
                double dx = sx(k) - zx, dy = sy(k) - zy, dz = sz(k) - zz, q = dx * dx + dy * dy + dz * dz;
                if (q > v) v = q;
            }, Kokkos::Max<double>(r2));
            int c_lo = 2147483647, c_hi = -1;
            if (has_cid) {
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e), [&](int k, int& mn, int& mx) {
                    const int ck = scid(k);
                    if (ck >= 0) { if (ck < mn) mn = ck; if (ck > mx) mx = ck; }
                }, Kokkos::Min<int>(c_lo), Kokkos::Max<int>(c_hi));
            }
            Kokkos::single(Kokkos::PerTeam(t), [&]() {
                cz(c, 0) = zx; cz(c, 1) = zy; cz(c, 2) = zz; cz(c, 3) = Kokkos::sqrt(r2);
                cmin_cid(c) = c_hi >= 0 ? c_lo : -1;
                cmax_cid(c) = c_hi;
            });
        });
    } else {
        Kokkos::parallel_for("fmm_geometry", team_policy(nc, Kokkos::AUTO), KOKKOS_LAMBDA(const member& t) {
            const int c = t.league_rank(), b = cbeg(c), e = cend(c);
            double mt = 0, mx = 0, my = 0, mz = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e), [&](int k, double& a, double& bx, double& by, double& bz) {
                a += sm(k); bx += sm(k) * sx(k); by += sm(k) * sy(k); bz += sm(k) * sz(k);
            }, mt, mx, my, mz);
            const double zx = mx / mt, zy = my / mt, zz = mz / mt;
            double r2 = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e), [&](int k, double& v) {
                double dx = sx(k) - zx, dy = sy(k) - zy, dz = sz(k) - zz, q = dx * dx + dy * dy + dz * dz;
                if (q > v) v = q;
            }, Kokkos::Max<double>(r2));
            int c_lo = 2147483647, c_hi = -1;
            if (has_cid) {
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, b, e), [&](int k, int& mn, int& mx) {
                    const int ck = scid(k);
                    if (ck >= 0) { if (ck < mn) mn = ck; if (ck > mx) mx = ck; }
                }, Kokkos::Min<int>(c_lo), Kokkos::Max<int>(c_hi));
            }
            Kokkos::single(Kokkos::PerTeam(t), [&]() {
                cz(c, 0) = zx; cz(c, 1) = zy; cz(c, 2) = zz; cz(c, 3) = Kokkos::sqrt(r2);
                cmin_cid(c) = c_hi >= 0 ? c_lo : -1;
                cmax_cid(c) = c_hi;
            });
        });
    }
    Kokkos::parallel_for("fmm_leaf_of", nl, KOKKOS_LAMBDA(int q) {
        int c = leaves(q);
        for (int k = cbeg(c); k < cend(c); k++) leaf_of(k) = c;
    });
    Kokkos::fence();
    double t1 = now();

    // ---- upward pass + downward pass helpers (reused for bipartite cross mode & Rantala Pass-2 dipole) ----------
    const int n_levels = (int)level_start.size() - 1;
    auto run_m2m = [&]() {
        for (int lev = n_levels - 2; lev >= 0; lev--) {
            const int c0 = level_start[lev], c1 = level_start[lev + 1];
            Kokkos::parallel_for("fmm_m2m", Kokkos::RangePolicy<>(c0, c1), KOKKOS_LAMBDA(int c) {
                if (cnch(c) == 0) return;
                double* Mp = &M(c, 0);
                kc Y[TRI_MAX];
                for (int q = 0; q < cnch(c); q++) {
                    const int ch = cfirst(c) + q;
                    reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);
                    const double* Mc = &M(ch, 0);
                    for (int nn = 0; nn <= p; nn++)
                        for (int mm = 0; mm <= nn; mm++) {
                            kc v(0.0);
                            for (int k = 0; k <= nn; k++)
                                for (int l = -k; l <= k; l++) {
                                    int ml = mm - l;
                                    if (ml > nn - k || -ml > nn - k) continue;
                                    v += Kokkos::conj(getY(Y, k, l)) * getR(Mc, nn - k, ml);
                                }
                            addR(Mp, nn, mm, v);
                        }
                }
            });
        }
    };
    double t2 = t1;
    if (!cross_mode) {
        Kokkos::deep_copy(Kokkos::subview(M, Kokkos::make_pair(0, nc), Kokkos::ALL), 0.0);
        Kokkos::parallel_for("fmm_p2m", nl, KOKKOS_LAMBDA(int q) {
            const int c = leaves(q);
            kc Y[TRI_MAX];
            double* Mc = &M(c, 0);
            for (int k = cbeg(c); k < cend(c); k++) {
                reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                for (int nn = 0; nn <= p; nn++)
                    for (int mm = 0; mm <= nn; mm++) addR(Mc, nn, mm, sm(k) * Kokkos::conj(Y[tri(nn, mm)]));
            }
        });
        run_m2m();
        Kokkos::fence();
        t2 = now();
    }

    // ---- interaction lists: parallel spine-pruned dual-tree walk on the device (bit-identical to host dual walk) --
    const double h_soft = prm.kernel == 2 ? 2.8 * prm.eps : 0.0;
    const double min_sep = std::max(h_soft, prm.min_far_sep);
    const double theta_mac = prm.theta;
    ensure(S.far_ptr, (size_t)(nc + 1), "fmm_fp");
    ensure(S.near_ptr, (size_t)(nc + 1), "fmm_np");
    auto far_ptr = S.far_ptr, near_ptr = S.near_ptr;
    struct DualCount {
        int n_far = 0, n_near = 0;
        KOKKOS_INLINE_FUNCTION DualCount& operator+=(const DualCount& o) {
            n_far += o.n_far; n_near += o.n_near; return *this;
        }
    };
    DualCount tot_lists{};
    Kokkos::parallel_scan("fmm_dual_lists_count", nc, KOKKOS_LAMBDA(int a, DualCount& upd, const bool final_pass) {
        constexpr int ST_CAP = 256;
        int stk_m[ST_CAP], stk_o[ST_CAP];
        int sp = 0;
        stk_m[sp] = 0; stk_o[sp] = 0; sp++;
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
            const bool cid_disjoint = !(cmax_cid(u) >= 0 && cmax_cid(v) >= 0 &&
                                        cmin_cid(u) <= cmax_cid(v) && cmin_cid(v) <= cmax_cid(u));
            if (cid_disjoint && ru + rv < theta_mac * dist && dist - ru - rv > min_sep) {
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
        if (final_pass) {
            far_ptr(a) = upd.n_far;
            near_ptr(a) = upd.n_near;
            if (a + 1 == nc) {
                far_ptr(nc) = upd.n_far + nf;
                near_ptr(nc) = upd.n_near + nn_near;
            }
        }
        upd.n_far += nf;
        upd.n_near += nn_near;
    }, tot_lists);

    ensure(S.far_idx, std::max<size_t>(1, (size_t)tot_lists.n_far), "fmm_fi");
    ensure(S.near_idx, std::max<size_t>(1, (size_t)tot_lists.n_near), "fmm_ni");
    auto far_idx = S.far_idx, near_idx = S.near_idx;

    struct DualStats {
        long long n_m2l = 0, n_pp = 0;
        KOKKOS_INLINE_FUNCTION DualStats& operator+=(const DualStats& o) {
            n_m2l += o.n_m2l; n_pp += o.n_pp; return *this;
        }
    };
    DualStats ds{};
    Kokkos::parallel_reduce("fmm_dual_lists_fill", nc, KOKKOS_LAMBDA(int a, DualStats& acc) {
        constexpr int ST_CAP = 256;
        int stk_m[ST_CAP], stk_o[ST_CAP];
        int sp = 0;
        stk_m[sp] = 0; stk_o[sp] = 0; sp++;
        const int ba = cbeg(a);
        int wf = far_ptr(a), wn = near_ptr(a);
        long long loc_m2l = 0, loc_pp = 0;
        while (sp > 0) {
            sp--;
            const int my_anc = stk_m[sp], other = stk_o[sp];
            if (my_anc == other) {
                const int kn = cnch(my_anc);
                if (kn == 0) {
                    if (my_anc == a) {
                        near_idx(wn++) = a;
                        const long long na = cend(a) - cbeg(a);
                        loc_pp += na * (na - 1);
                    }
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
            const bool cid_disjoint = !(cmax_cid(u) >= 0 && cmax_cid(v) >= 0 &&
                                        cmin_cid(u) <= cmax_cid(v) && cmin_cid(v) <= cmax_cid(u));
            if (cid_disjoint && ru + rv < theta_mac * dist && dist - ru - rv > min_sep) {
                if (my_anc == a) {
                    far_idx(wf++) = other;
                    if (my_first) loc_m2l++;
                }
                continue;
            }
            const bool ul = (cnch(u) == 0), vl = (cnch(v) == 0);
            if (ul && vl) {
                if (my_anc == a) {
                    near_idx(wn++) = other;
                    loc_pp += (long long)(cend(a) - cbeg(a)) * (cend(other) - cbeg(other));
                }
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
        acc.n_m2l += loc_m2l;
        acc.n_pp += loc_pp;
    }, ds);
    Kokkos::fence();
    st.n_m2l = ds.n_m2l; st.n_p2p_pairs = ds.n_pp;
    double t3 = now();

    // ---- M2L: 1 thread per target cell on Host (zero barriers, Chebyshev cos/sin), team scratch on GPU ----------
    auto run_m2l = [&]() {
        Kokkos::deep_copy(Kokkos::subview(L, Kokkos::make_pair(0, nc), Kokkos::ALL), 0.0);
        auto fx90 = S.fx90, fxm90 = S.fxm90, bx90 = S.bx90, bxm90 = S.bxm90;
        auto fact = S.fact;
        auto pair_n = S.pair_n, pair_m = S.pair_m, tri_k = S.tri_k, tri_l = S.tri_l;
        const int NP = (int)pair_n.extent(0);
        constexpr bool host_space = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
        if constexpr (host_space) {
            Kokkos::parallel_for("fmm_m2l_host", Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>>(0, nc),
                KOKKOS_LAMBDA(int c) {
                const int f0 = far_ptr(c), f1 = far_ptr(c + 1);
                if (f0 == f1) return;
                constexpr int NR_MAX = (PMAX + 1) * (PMAX + 1);
                double A[NR_MAX], B[NR_MAX], Cw[NR_MAX], Lacc[NR_MAX], Tz[2 * PMAX + 2];
                double cs_ph[PMAX + 1], sn_ph[PMAX + 1], cs_th[PMAX + 1], sn_th[PMAX + 1];
                for (int i = 0; i < NR; i++) Lacc[i] = 0.0;
                for (int f = f0; f < f1; f++) {
                    const int s = far_idx(f);
                    const int lo = c < s ? c : s, hi = c < s ? s : c;
                    const double Rx = cz(lo, 0) - cz(hi, 0), Ry = cz(lo, 1) - cz(hi, 1), Rz = cz(lo, 2) - cz(hi, 2);
                    const double r2 = Rx * Rx + Ry * Ry + Rz * Rz, r = Kokkos::sqrt(r2), inv_r = 1.0 / r;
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
                    const bool c_is_lo = (c == lo);
                    for (int i = 0; i < NR; i++) A[i] = M(s, i);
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
                    auto rx_csr = [&](const double* in, double* out, const DevCSR& R) {
                        const int* rp = R.ptr.data();
                        const int* rc = R.col.data();
                        const double* rv = R.val.data();
                        for (int row = 0; row < NR; row++) {
                            double acc = 0.0;
                            for (int k = rp[row]; k < rp[row + 1]; k++) acc += rv[k] * in[rc[k]];
                            out[row] = acc;
                        }
                    };

                    rz_tab(A, cs_ph, sn_ph);
                    rx_csr(A, B, fx90);
                    rz_tab(B, cs_th, sn_th);
                    rx_csr(B, A, fxm90);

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

                    rx_csr(B, Cw, bxm90);
                    rz_tab(Cw, cs_th, sn_th);
                    rx_csr(Cw, B, bx90);
                    rz_tab(B, cs_ph, sn_ph);
                    for (int i = 0; i < NR; i++) Lacc[i] += B[i];
                }
                for (int i = 0; i < NR; i++) L(c, i) = Lacc[i];
            });
            return;
        }
        using scratch = Kokkos::DefaultExecutionSpace::scratch_memory_space;
        using SV = Kokkos::View<double*, scratch, Kokkos::MemoryUnmanaged>;
        const size_t bytes = 4 * SV::shmem_size(NR) + SV::shmem_size(2 * p + 2);
        Kokkos::parallel_for("fmm_m2l", team_policy(nc, Kokkos::AUTO).set_scratch_size(0, Kokkos::PerTeam(bytes)),
            KOKKOS_LAMBDA(const member& t) {
            const int c = t.league_rank();
            const int f0 = far_ptr(c), f1 = far_ptr(c + 1);
            if (f0 == f1) return;
            SV A(t.team_scratch(0), NR), B(t.team_scratch(0), NR), Lacc(t.team_scratch(0), NR), Tz(t.team_scratch(0), 2 * p + 2);
            SV Cw(t.team_scratch(0), NR);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { Lacc(i) = 0.0; });
            for (int f = f0; f < f1; f++) {
                const int s = far_idx(f);
                const int lo = c < s ? c : s, hi = c < s ? s : c;
                const double Rx = cz(lo, 0) - cz(hi, 0), Ry = cz(lo, 1) - cz(hi, 1), Rz = cz(lo, 2) - cz(hi, 2);
                const double r = Kokkos::sqrt(Rx * Rx + Ry * Ry + Rz * Rz);
                double ct = Rz / r;
                ct = ct > 1 ? 1 : (ct < -1 ? -1 : ct);
                const double th = Kokkos::acos(ct), ph = Kokkos::atan2(Ry, Rx);
                const bool c_is_lo = (c == lo);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { A(i) = M(s, i); });
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, 2 * p + 2), [&](int j) {
                    Tz(j) = j <= p ? fact(j) * Kokkos::pow(1.0 / r, j + 1) : 0.0;
                });
                t.team_barrier();
                // forward rotation of the source multipole: rz(ph), rx(+90), rz(th), rx(-90)
                auto rz = [&](SV v, double alpha) {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NP), [&](int q) {
                        const int nn = pair_n(q), mm = pair_m(q);
                        const double cs = Kokkos::cos(mm * alpha), sn = Kokkos::sin(mm * alpha);
                        double* vn = &v(nn * nn);
                        const double a = vn[2 * mm - 1], b = vn[2 * mm];
                        vn[2 * mm - 1] = a * cs - b * sn; vn[2 * mm] = a * sn + b * cs;
                    });
                    t.team_barrier();
                };
                auto rx = [&](SV in, SV out, const DevCSR& R) {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int row) {
                        double acc = 0;
                        for (int k = R.ptr(row); k < R.ptr(row + 1); k++) acc += R.val(k) * in(R.col(k));
                        out(row) = acc;
                    });
                    t.team_barrier();
                };
                rz(A, ph); rx(A, B, fx90); rz(B, th); rx(B, A, fxm90);
                // translation along z into B
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NT), [&](int q) {
                    const int k = tri_k(q), l = tri_l(q);
                    double sre = 0, sim = 0;
                    for (int nn = l; nn + k <= p; nn++) {
                        const double tt = Tz(nn + k);
                        const double re = l ? A(nn * nn + 2 * l - 1) : A(nn * nn), im = l ? A(nn * nn + 2 * l) : 0.0;
                        const double sg = (!c_is_lo && (nn & 1)) ? -1.0 : 1.0;
                        sre += sg * re * tt; sim += sg * im * tt;
                    }
                    const double fs = c_is_lo ? (((k + l) & 1) ? -1.0 : 1.0) : ((l & 1) ? -1.0 : 1.0);
                    if (l == 0) B(k * k) = fs * sre;
                    else { B(k * k + 2 * l - 1) = fs * sre; B(k * k + 2 * l) = -fs * sim; }
                });
                t.team_barrier();
                // back rotation of the local expansion: rx^T(-90), rz(th), rx^T(+90), rz(ph)
                rx(B, Cw, bxm90); rz(Cw, th); rx(Cw, B, bx90); rz(B, ph);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { Lacc(i) += B(i); });
                t.team_barrier();
            }
            Kokkos::parallel_for(Kokkos::TeamThreadRange(t, NR), [&](int i) { L(c, i) = Lacc(i); });
        });
    };
    auto run_l2l = [&]() {
        for (int lev = 1; lev < n_levels; lev++) {
            const int c0 = level_start[lev], c1 = level_start[lev + 1];
            Kokkos::parallel_for("fmm_l2l", Kokkos::RangePolicy<>(c0, c1), KOKKOS_LAMBDA(int c) {
                const int pa = cpar(c);
                kc Y[TRI_MAX];
                reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, Y);
                const double* Lp = &L(pa, 0);
                double* Lc = &L(c, 0);
                for (int qn = 0; qn <= p; qn++)
                    for (int r = 0; r <= qn; r++) {
                        kc v(0.0);
                        for (int j = 0; j + qn <= p; j++)
                            for (int i = -j; i <= j; i++) {
                                int ri = r + i;
                                if (ri > qn + j || -ri > qn + j) continue;
                                v += Kokkos::conj(getY(Y, j, i)) * getR(Lp, qn + j, ri);
                            }
                        addR(Lc, qn, r, v);
                    }
            });
        }
    };

    double t4 = t3;
    if (!cross_mode) {
        run_m2l();
        Kokkos::fence();
        t4 = now();
    }

    // ---- P2P: tiled leaf-centric pass (loads each source leaf once into L1, splits spline / sid / plain loops) ----
    auto ax = S.ax, ay = S.ay, az = S.az;
    auto sorig = S.sorig;
    Kokkos::parallel_for("fmm_sorig", n, KOKKOS_LAMBDA(int i) { sorig(i) = i0 + perm(i); });
    if (s_n > 0) {
        const double G = prm.G, h = h_soft, h2 = h * h;
        const bool is_spline = (prm.kernel == 2 && h > 0.0);
        constexpr bool host_space = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
        if constexpr (host_space) {
            // Host / OpenMP: 1 thread per target leaf so source leaf arrays stream sequentially from L1 across
            // the leaf's sinks (enabling auto-SIMD rsqrt/FMA without team-barrier overhead).
            Kokkos::parallel_for("fmm_p2p_host", Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>>(0, nl),
                KOKKOS_LAMBDA(int q_leaf) {
                const int c = leaves(q_leaf);
                const int ib0 = cbeg(c), ib1 = cend(c);
                bool any_active = false;
                for (int i = ib0; i < ib1; i++) {
                    if (sorig(i) >= s_i0 && sorig(i) < s_i1) { any_active = true; break; }
                }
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
                    double sxa = 0, sya = 0, sza = 0, cx = 0, cy = 0, cz2 = 0;
                    const double xi = sx(i), yi = sy(i), zi = sz(i);
                    const int si = ssid(i), ci = scid(i), gi = sgrp(i);
                    for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                        const int sc = near_idx(q);
                        double bx = 0, by = 0, bz = 0;
                        for (int j = cbeg(sc); j < cend(sc); j++) {
                            const bool w = (j != i) && (!cross_mode || (sgrp(j) != gi)) &&
                                           !((si >= 0) && (ssid(j) == si)) && !((ci >= 0) && (scid(j) == ci));
                            const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                            const double r2 = w ? (dx * dx + dy * dy + dz * dz) : 1.0;
                            double g = 0.0;
                            if (!is_spline || r2 >= h2) {
                                const double ir = 1.0 / Kokkos::sqrt(r2);
                                g = (w ? sm(j) : 0.0) * (ir * ir * ir);
                            } else {
                                g = (w ? sm(j) : 0.0) * kernel_g(r2, 2, h);
                            }
                            bx += g * dx; by += g * dy; bz += g * dz;
                        }
                        double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
                        yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
                        yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
                    }
                    ax(i) = G * (sxa - cx); ay(i) = G * (sya - cy); az(i) = G * (sza - cz2);
                }
            });
        } else {
            const int ktype = prm.kernel;
            Kokkos::parallel_for("fmm_p2p", team_policy(nl, Kokkos::AUTO), KOKKOS_LAMBDA(const member& t) {
                const int c = leaves(t.league_rank());
                Kokkos::parallel_for(Kokkos::TeamThreadRange(t, cbeg(c), cend(c)), [&](int i) {
                    const int orig_i = sorig(i);
                    if (orig_i < s_i0 || orig_i >= s_i1) return;
                    double sxa = 0, sya = 0, sza = 0, cx = 0, cy = 0, cz2 = 0;
                    const double xi = sx(i), yi = sy(i), zi = sz(i);
                    const int si = ssid(i), ci = scid(i), gi = sgrp(i);
                    for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                        const int sc = near_idx(q);
                        double bx = 0, by = 0, bz = 0;
                        for (int j = cbeg(sc); j < cend(sc); j++) {
                            const bool w = (j != i) && (!cross_mode || (sgrp(j) != gi)) &&
                                           !((si >= 0) && (ssid(j) == si)) && !((ci >= 0) && (scid(j) == ci));
                            double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                            double r2 = w ? dx * dx + dy * dy + dz * dz : 1.0;
                            double g = (w ? sm(j) : 0.0) * ((!is_spline || r2 >= h2) ? (1.0 / (r2 * Kokkos::sqrt(r2))) : kernel_g(r2, ktype, h));
                            bx += g * dx; by += g * dy; bz += g * dz;
                        }
                        double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
                        yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
                        yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
                    }
                    ax(i) = G * (sxa - cx); ay(i) = G * (sya - cy); az(i) = G * (sza - cz2);
                });
            });
        }
    }
    Kokkos::fence();
    double t5 = now();

    // ---- downward pass: L2L level by level, L2P per particle, scatter -------------------------------------------
    if (!cross_mode) {
        run_l2l();
        if (s_n > 0) {
            const double G = prm.G;
            const bool acc_ax = prm.accumulate_ax;
            Kokkos::parallel_for("fmm_l2p", n, KOKKOS_LAMBDA(int k) {
                const int i = i0 + perm(k);
                if (i < s_i0 || i >= s_i1) return;
                const int c = leaf_of(k);
                kc Y[TRI_MAX];
                reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                const double* Lc = &L(c, 0);
                // Pass-1 L2P solid-harmonic gradient contraction
                kc fx(0.0), fy(0.0), fz(0.0);
                for (int kk = 1; kk <= p; kk++)
                    for (int l = -kk; l <= kk; l++) {
                        const kc Lk = getR(Lc, kk, l);
                        kc dxY, dyY, dzY;
                        grad_conjY(Y, kk, l, dxY, dyY, dzY);
                        fx += Lk * dxY; fy += Lk * dyY; fz += Lk * dzY;
                    }
                const double vx = ax(k) + G * fx.real(), vy = ay(k) + G * fy.real(), vz = az(k) + G * fz.real();
                if (acc_ax) { oax(i) += vx; oay(i) += vy; oaz(i) += vz; }
                else        { oax(i) = vx;  oay(i) = vy;  oaz(i) = vz; }
            });
        }
    } else {
        // Bipartite cross-force on one frozen tree:
        //   sub-pass src_grp = 0 (S sources -> F sinks, sgrp == 1) first, then
        //   sub-pass src_grp = 1 (F sources -> S sinks, sgrp == 0) second.
        // If want_grad && slow_count < 0 (FROST symmetric cross gradient), F sinks also need their diagonal Hessian
        // from L^{<-S}_c right after src_grp == 0 before src_grp == 1 overwrites L with L^{<-F}_c (zero extra M2L!).
        if (want_grad) { ensure(S.gx, n, "fmm_gx"); ensure(S.gy, n, "fmm_gy"); ensure(S.gz, n, "fmm_gz"); }
        auto gx_pre = S.gx, gy_pre = S.gy, gz_pre = S.gz;
        const bool use_ext_pre = ext_ax.extent(0) > 0;
        const double G = prm.G;
        for (int src_grp = 0; src_grp < 2; src_grp++) {
            const int sink_grp = 1 - src_grp;
            Kokkos::deep_copy(Kokkos::subview(M, Kokkos::make_pair(0, nc), Kokkos::ALL), 0.0);
            Kokkos::parallel_for("fmm_cross_p2m", nl, KOKKOS_LAMBDA(int q) {
                const int c = leaves(q);
                kc Y[TRI_MAX];
                double* Mc = &M(c, 0);
                for (int k = cbeg(c); k < cend(c); k++) {
                    if (sgrp(k) != src_grp) continue;
                    reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                    for (int nn = 0; nn <= p; nn++)
                        for (int mm = 0; mm <= nn; mm++) addR(Mc, nn, mm, sm(k) * Kokkos::conj(Y[tri(nn, mm)]));
                }
            });
            run_m2m();
            run_m2l();
            run_l2l();
            if (s_n > 0) {
                Kokkos::parallel_for("fmm_cross_l2p", n, KOKKOS_LAMBDA(int k) {
                    if (sgrp(k) != sink_grp) return;
                    const int i = i0 + perm(k);
                    if (i < s_i0 || i >= s_i1) return;
                    const int c = leaf_of(k);
                    kc Y[TRI_MAX];
                    reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                    const double* Lc = &L(c, 0);
                    kc fx(0.0), fy(0.0), fz(0.0);
                    for (int kk = 1; kk <= p; kk++)
                        for (int l = -kk; l <= kk; l++) {
                            const kc Lk = getR(Lc, kk, l);
                            kc dxY, dyY, dzY;
                            grad_conjY(Y, kk, l, dxY, dyY, dzY);
                            fx += Lk * dxY; fy += Lk * dyY; fz += Lk * dzY;
                        }
                    const double akx = ax(k) + G * fx.real(), aky = ay(k) + G * fy.real(), akz = az(k) + G * fz.real();
                    oax(i) = akx; oay(i) = aky; oaz(i) = akz;
                    if (want_grad && src_grp == 0 && slow_count < 0 && p >= 2) {
                        const double qx = use_ext_pre ? ext_ax(i) : akx;
                        const double qy = use_ext_pre ? ext_ay(i) : aky;
                        const double qz = use_ext_pre ? ext_az(i) : akz;
                        kc Y2[TRI_MAX];
                        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p - 2, Y2);
                        double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                        for (int kk = 2; kk <= p; kk++)
                            for (int l = -kk; l <= kk; l++) {
                                const kc Lk = getR(Lc, kk, l);
                                const kc y0  = Kokkos::conj(getY(Y2, kk - 2, l));
                                const kc ym1 = Kokkos::conj(getY(Y2, kk - 2, l - 1)), yp1 = Kokkos::conj(getY(Y2, kk - 2, l + 1));
                                const kc ym2 = Kokkos::conj(getY(Y2, kk - 2, l - 2)), yp2 = Kokkos::conj(getY(Y2, kk - 2, l + 2));
                                hxx += (Lk * 0.25 * (ym2 - 2.0 * y0 + yp2)).real();
                                hyy += (Lk * (-0.25) * (ym2 + 2.0 * y0 + yp2)).real();
                                hzz += (Lk * y0).real();
                                hxy += (Lk * kc(0.0, -0.25) * (ym2 - yp2)).real();
                                hxz += (Lk * 0.5 * (ym1 - yp1)).real();
                                hyz += (Lk * kc(0.0, -0.5) * (ym1 + yp1)).real();
                            }
                        gx_pre(k) = G * (hxx * qx + hxy * qy + hxz * qz);
                        gy_pre(k) = G * (hxy * qx + hyy * qy + hyz * qz);
                        gz_pre(k) = G * (hxz * qx + hyz * qy + hzz * qz);
                    }
                });
            }
        }
    }
    Kokkos::fence();
    if (want_grad && sync_pass1_acc) sync_pass1_acc();
    double t6 = now();

    // ---- Pass 2: Rantala et al. (2021) analytical FSI gradient on the same frozen tree/MAC lists -----------------
    if (want_grad) {
        ensure(S.sax, n, "fmm_sax"); ensure(S.say, n, "fmm_say"); ensure(S.saz, n, "fmm_saz");
        ensure(S.sw, n, "fmm_sw"); ensure(S.gx, n, "fmm_gx"); ensure(S.gy, n, "fmm_gy"); ensure(S.gz, n, "fmm_gz");
        auto sax = S.sax, say = S.say, saz = S.saz, sw = S.sw, gx = S.gx, gy = S.gy, gz = S.gz;
        const double G = prm.G, h = h_soft;
        const int ktype = prm.kernel;

        const bool use_ext_a = ext_ax.extent(0) > 0;
        // 1. Gather Pass-1 total accelerations + S-subset weights for ALL sources k in [0, n); evaluate diagonal Hessian
        //    only for active sink particles i in [s_i0, s_i1).
        Kokkos::parallel_for("fmm_grad_diag", n, KOKKOS_LAMBDA(int k) {
            const int orig = perm(k), i = i0 + orig;
            const double akx = use_ext_a ? ext_ax(i) : oax(i);
            const double aky = use_ext_a ? ext_ay(i) : oay(i);
            const double akz = use_ext_a ? ext_az(i) : oaz(i);
            const double wk = (slow_count < 0 || orig < slow_count) ? 1.0 : 0.0;
            sax(k) = akx; say(k) = aky; saz(k) = akz; sw(k) = wk;
            if (i < s_i0 || i >= s_i1) return;
            if (cross_mode && sgrp(k) != 0) {
                if (wk == 0.0 || p < 2 || slow_count >= 0) { gx(k) = 0.0; gy(k) = 0.0; gz(k) = 0.0; }
                return;   // slow_count < 0 && p >= 2: gx..gz(k) already populated from L^{<-S}_c above
            }
            if (wk == 0.0 || p < 2) { gx(k) = 0.0; gy(k) = 0.0; gz(k) = 0.0; return; }
            const int c = leaf_of(k);
            kc Y[TRI_MAX];
            reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p - 2, Y);
            const double* Lc = &L(c, 0);
            double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
            for (int kk = 2; kk <= p; kk++)
                for (int l = -kk; l <= kk; l++) {
                    const kc Lk = getR(Lc, kk, l);
                    const kc y0  = Kokkos::conj(getY(Y, kk - 2, l));
                    const kc ym1 = Kokkos::conj(getY(Y, kk - 2, l - 1)), yp1 = Kokkos::conj(getY(Y, kk - 2, l + 1));
                    const kc ym2 = Kokkos::conj(getY(Y, kk - 2, l - 2)), yp2 = Kokkos::conj(getY(Y, kk - 2, l + 2));
                    hxx += (Lk * 0.25 * (ym2 - 2.0 * y0 + yp2)).real();
                    hyy += (Lk * (-0.25) * (ym2 + 2.0 * y0 + yp2)).real();
                    hzz += (Lk * y0).real();
                    hxy += (Lk * kc(0.0, -0.25) * (ym2 - yp2)).real();
                    hxz += (Lk * 0.5 * (ym1 - yp1)).real();
                    hyz += (Lk * kc(0.0, -0.5) * (ym1 + yp1)).real();
                }
            const double fac = G * wk;
            gx(k) = fac * (hxx * akx + hxy * aky + hxz * akz);
            gy(k) = fac * (hxy * akx + hyy * aky + hyz * akz);
            gz(k) = fac * (hxz * akx + hyz * aky + hzz * akz);
        });

        // 2. Near-field P2P exact Jacobian contraction (both unsoftened & spline, with subsystem & cross-group exclusion)
        if (s_n > 0) {
            const double h2 = h * h;
            const bool is_spline = (ktype == 2 && h > 0.0);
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
                                        kernel_gk(r2, 2, h, g, kv);
                                    }
                                    const double mj = w ? sm(j) : 0.0;
                                    const double rda = dx * dax + dy * day + dz * daz;
                                    bx += mj * (g * dax + kv * rda * dx);
                                    by += mj * (g * day + kv * rda * dy);
                                    bz += mj * (g * daz + kv * rda * dz);
                                }
                            }
                            double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
                            yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
                            yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
                        }
                        gx(i) += G * (sxa - cx); gy(i) += G * (sya - cy); gz(i) += G * (sza - cz2);
                    }
                });
            } else {
                Kokkos::parallel_for("fmm_grad_p2p", team_policy(nl, Kokkos::AUTO), KOKKOS_LAMBDA(const member& t) {
                    const int c = leaves(t.league_rank());
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(t, cbeg(c), cend(c)), [&](int i) {
                        const int orig_i = sorig(i);
                        if (orig_i < s_i0 || orig_i >= s_i1) return;
                        double sxa = 0.0, sya = 0.0, sza = 0.0, cx = 0.0, cy = 0.0, cz2 = 0.0;
                        const double xi = sx(i), yi = sy(i), zi = sz(i);
                        const double wi = sw(i), axi = wi * sax(i), ayi = wi * say(i), azi = wi * saz(i);
                        const int si = ssid(i), ci = scid(i), gi = sgrp(i);
                        for (int q = near_ptr(c); q < near_ptr(c + 1); q++) {
                            const int sc = near_idx(q);
                            double bx = 0.0, by = 0.0, bz = 0.0;
                            for (int j = cbeg(sc); j < cend(sc); j++) {
                                const bool w = (j != i) && (!cross_mode || (sgrp(j) != gi)) &&
                                               !((si >= 0) && (ssid(j) == si)) && !((ci >= 0) && (scid(j) == ci));
                                const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                                const double wj = sw(j);
                                const double dax = w ? (wj * sax(j) - axi) : 0.0;
                                const double day = w ? (wj * say(j) - ayi) : 0.0;
                                const double daz = w ? (wj * saz(j) - azi) : 0.0;
                                const double r2 = w ? dx * dx + dy * dy + dz * dz : 1.0;
                                double g = 0.0, kv = 0.0;
                                kernel_gk(r2, ktype, h, g, kv);
                                const double mj = w ? sm(j) : 0.0;
                                const double rda = dx * dax + dy * day + dz * daz;
                                bx += mj * (g * dax + kv * rda * dx);
                                by += mj * (g * day + kv * rda * dy);
                                bz += mj * (g * daz + kv * rda * dz);
                            }
                            double yv = bx - cx, tv = sxa + yv; cx = (tv - sxa) - yv; sxa = tv;
                            yv = by - cy; tv = sya + yv; cy = (tv - sya) - yv; sya = tv;
                            yv = bz - cz2; tv = sza + yv; cz2 = (tv - sza) - yv; sza = tv;
                        }
                        gx(i) += G * (sxa - cx); gy(i) += G * (sya - cy); gz(i) += G * (sza - cz2);
                    });
                });
            }
        }

        // 3. Off-diagonal far-field contraction:
        //    - self mode (!cross_mode): S-dipoles d_k = w_k m_k a_k scatter to ALL sinks (k = 0..n-1).
        //    - cross_mode: S-dipoles (sgrp == 0) scatter ONLY to F sinks (sgrp == 1)! S sinks have zero off-diagonal
        //      cross-dipole term because U_SF couples each slow particle i in S only to fast particles j in F (w_j = 0).
        //      Wait: in Rantala+ 2021 Eq. 31-32 vs Eq. 28-30:
        //        - If slow_count == csplit (Rantala Slow-only modified potential 1/2 sum_{j in S} m_j |a_{j,SF}|^2):
        //          only S-dipoles exist (wk=1 iff sgrp==0), and they act ONLY on F sinks (sgrp == 1)!
        //        - If slow_count < 0 (FROST symmetric cross_gradient_correction: 1/2 sum_{j in S} m_j |a_{j,SF}|^2 +
        //          1/2 sum_{j in F} m_j |a_{j,FS}|^2): BOTH S-dipoles -> F sinks AND F-dipoles -> S sinks act!
        const int n_dip_passes = (cross_mode && slow_count < 0) ? 2 : 1;
        for (int dp_pass = 0; dp_pass < n_dip_passes; dp_pass++) {
            Kokkos::deep_copy(Kokkos::subview(M, Kokkos::make_pair(0, nc), Kokkos::ALL), 0.0);
            Kokkos::parallel_for("fmm_dip_p2m", nl, KOKKOS_LAMBDA(int q) {
                const int c = leaves(q);
                kc Y[TRI_MAX];
                double* Mc = &M(c, 0);
                for (int k = cbeg(c); k < cend(c); k++) {
                    if (cross_mode && sgrp(k) != dp_pass) continue;
                    const double wk = sw(k);
                    if (wk == 0.0) continue;
                    const double d0 = wk * sm(k) * sax(k), d1 = wk * sm(k) * say(k), d2 = wk * sm(k) * saz(k);
                    reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                    for (int nn = 1; nn <= p; nn++)
                        for (int mm = 0; mm <= nn; mm++) {
                            kc dxY, dyY, dzY;
                            grad_conjY(Y, nn, mm, dxY, dyY, dzY);
                            addR(Mc, nn, mm, d0 * dxY + d1 * dyY + d2 * dzY);
                        }
                }
            });
            run_m2m();
            run_m2l();
            run_l2l();
            if (s_n > 0) {
                Kokkos::parallel_for("fmm_dip_l2p", n, KOKKOS_LAMBDA(int k) {
                    const int i = i0 + perm(k);
                    if (i < s_i0 || i >= s_i1) return;
                    const bool take = !cross_mode || (sgrp(k) == (1 - dp_pass));
                    if (dp_pass == 0) {
                        double addx = 0.0, addy = 0.0, addz = 0.0;
                        if (take) {
                            const int c = leaf_of(k);
                            kc Y[TRI_MAX];
                            reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                            const double* Lc = &L(c, 0);
                            kc fx(0.0), fy(0.0), fz(0.0);
                            for (int kk = 1; kk <= p; kk++)
                                for (int l = -kk; l <= kk; l++) {
                                    const kc Lk = getR(Lc, kk, l);
                                    kc dxY, dyY, dzY;
                                    grad_conjY(Y, kk, l, dxY, dyY, dzY);
                                    fx += Lk * dxY; fy += Lk * dyY; fz += Lk * dzY;
                                }
                            addx = G * fx.real(); addy = G * fy.real(); addz = G * fz.real();
                        }
                        ogx(i) = coeff_dt2 * (gx(k) + addx);
                        ogy(i) = coeff_dt2 * (gy(k) + addy);
                        ogz(i) = coeff_dt2 * (gz(k) + addz);
                    } else if (take) {
                        const int c = leaf_of(k);
                        kc Y[TRI_MAX];
                        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
                        const double* Lc = &L(c, 0);
                        kc fx(0.0), fy(0.0), fz(0.0);
                        for (int kk = 1; kk <= p; kk++)
                            for (int l = -kk; l <= kk; l++) {
                                const kc Lk = getR(Lc, kk, l);
                                kc dxY, dyY, dzY;
                                grad_conjY(Y, kk, l, dxY, dyY, dzY);
                                fx += Lk * dxY; fy += Lk * dyY; fz += Lk * dzY;
                            }
                        ogx(i) += coeff_dt2 * G * fx.real();
                        ogy(i) += coeff_dt2 * G * fy.real();
                        ogz(i) += coeff_dt2 * G * fz.real();
                    }
                });
            }
        }
        Kokkos::fence();
        st.t_grad = now() - t6;
    }

    st.t_tree = t1 - t0; st.t_up = t2 - t1; st.t_lists = t3 - t2; st.t_m2l = t4 - t3; st.t_p2p = t5 - t4; st.t_down = t6 - t5;
    if (stats) *stats = st;
}

namespace {
struct RotatedFrame {
    double Q[3][3];
    double box_scale = 1.0;
    double box_shift[3] = {0.0, 0.0, 0.0};
};

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
double u01(uint64_t& s) { return (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0); }

// Shoemake (1992) uniform Haar random rotation on SO(3) + octave root-box scale & origin shift
RotatedFrame sample_rotated_frame(uint64_t& s) {
    RotatedFrame f;
    const double u1 = u01(s), u2 = 2.0 * M_PI * u01(s), u3 = 2.0 * M_PI * u01(s);
    const double a = std::sqrt(1.0 - u1), b = std::sqrt(u1);
    const double x = a * std::sin(u2), y = a * std::cos(u2), z = b * std::sin(u3), w = b * std::cos(u3);
    f.Q[0][0] = 1.0 - 2.0 * (y * y + z * z); f.Q[0][1] = 2.0 * (x * y - z * w);       f.Q[0][2] = 2.0 * (x * z + y * w);
    f.Q[1][0] = 2.0 * (x * y + z * w);       f.Q[1][1] = 1.0 - 2.0 * (x * x + z * z); f.Q[1][2] = 2.0 * (y * z - x * w);
    f.Q[2][0] = 2.0 * (x * z - y * w);       f.Q[2][1] = 2.0 * (y * z + x * w);       f.Q[2][2] = 1.0 - 2.0 * (x * x + y * y);
    f.box_scale = std::exp2(u01(s));   // octave resizing in [1, 2)
    f.box_shift[0] = u01(s); f.box_shift[1] = u01(s); f.box_shift[2] = u01(s);
    return f;
}
}  // namespace

static void fmm_dispatch(const Kokkos::View<double*>& x, const Kokkos::View<double*>& y, const Kokkos::View<double*>& z,
                         const Kokkos::View<double*>& m, const Kokkos::View<int*>& sid, int i0, int n,
                         int sink_i0, int sink_n,
                         const FmmParams& prm, bool want_grad, double coeff_dt2, int slow_count,
                         const Kokkos::View<double*>& pre_ax, const Kokkos::View<double*>& pre_ay, const Kokkos::View<double*>& pre_az,
                         Kokkos::View<double*> oax, Kokkos::View<double*> oay, Kokkos::View<double*> oaz,
                         Kokkos::View<double*> ogx, Kokkos::View<double*> ogy, Kokkos::View<double*> ogz,
                         FmmStats* stats, const std::function<void()>& sync_pass1_acc) {
    if (n <= 0) return;
    const int s_i0 = sink_i0 < 0 ? i0 : sink_i0;
    const int s_n  = sink_i0 < 0 ? n  : std::max(0, sink_n);
    Kokkos::View<double*> empty_v;
    const double zero_shift[3] = {0.0, 0.0, 0.0};
    if (prm.grid_rotations <= 0) {
        fmm_run_impl(x, y, z, m, sid, i0, n, s_i0, s_n, prm, want_grad, coeff_dt2, slow_count, 1.0, zero_shift,
                     pre_ax, pre_ay, pre_az, oax, oay, oaz, ogx, ogy, ogz, stats, sync_pass1_acc);
        return;
    }

    if (!g_state) g_state = new State;
    State& S = *g_state;
    const int tot = i0 + n, M = prm.grid_rotations;
    ensure(S.px, tot, "fmm_px"); ensure(S.py, tot, "fmm_py"); ensure(S.pz, tot, "fmm_pz");
    ensure(S.pax, tot, "fmm_pax"); ensure(S.pay, tot, "fmm_pay"); ensure(S.paz, tot, "fmm_paz");
    if (want_grad) { ensure(S.pgx, tot, "fmm_pgx"); ensure(S.pgy, tot, "fmm_pgy"); ensure(S.pgz, tot, "fmm_pgz"); }
    auto px = S.px, py = S.py, pz = S.pz, pax = S.pax, pay = S.pay, paz = S.paz, pgx = S.pgx, pgy = S.pgy, pgz = S.pgz;

    uint64_t rng = prm.seed ? prm.seed : 0x9e3779b97f4a7c15ULL;
    std::vector<RotatedFrame> frames(M);
    for (int r = 0; r < M; r++) frames[r] = sample_rotated_frame(rng);

    auto rot_fwd = [&](const RotatedFrame& f, const Kokkos::View<double*>& vx, const Kokkos::View<double*>& vy,
                       const Kokkos::View<double*>& vz, Kokkos::View<double*> ox, Kokkos::View<double*> oy, Kokkos::View<double*> oz) {
        const double q00 = f.Q[0][0], q01 = f.Q[0][1], q02 = f.Q[0][2];
        const double q10 = f.Q[1][0], q11 = f.Q[1][1], q12 = f.Q[1][2];
        const double q20 = f.Q[2][0], q21 = f.Q[2][1], q22 = f.Q[2][2];
        Kokkos::parallel_for("fmm_rot_fwd", n, KOKKOS_LAMBDA(int k) {
            const int i = i0 + k;
            const double a = vx(i), b = vy(i), c = vz(i);
            ox(i) = q00 * a + q01 * b + q02 * c;
            oy(i) = q10 * a + q11 * b + q12 * c;
            oz(i) = q20 * a + q21 * b + q22 * c;
        });
    };

    const bool has_pre = pre_ax.extent(0) > 0;
    if (M == 1) {
        const RotatedFrame& f = frames[0];
        rot_fwd(f, x, y, z, px, py, pz);
        if (want_grad && has_pre) {
            ensure(S.eax, tot, "fmm_eax"); ensure(S.eay, tot, "fmm_eay"); ensure(S.eaz, tot, "fmm_eaz");
            rot_fwd(f, pre_ax, pre_ay, pre_az, S.eax, S.eay, S.eaz);
        }
        const double q00 = f.Q[0][0], q01 = f.Q[0][1], q02 = f.Q[0][2];
        const double q10 = f.Q[1][0], q11 = f.Q[1][1], q12 = f.Q[1][2];
        const double q20 = f.Q[2][0], q21 = f.Q[2][1], q22 = f.Q[2][2];
        const bool acc_ax = prm.accumulate_ax;
        FmmParams prm_inner = prm;
        prm_inner.accumulate_ax = false;
        std::function<void()> sync_m1;
        if (want_grad) {
            sync_m1 = [&]() {
                if (s_n > 0) {
                    Kokkos::parallel_for("fmm_rot_bwd1_a", s_n, KOKKOS_LAMBDA(int k) {
                        const int i = s_i0 + k;
                        const double axr = pax(i), ayr = pay(i), azr = paz(i);
                        const double vx = q00 * axr + q10 * ayr + q20 * azr;
                        const double vy = q01 * axr + q11 * ayr + q21 * azr;
                        const double vz = q02 * axr + q12 * ayr + q22 * azr;
                        if (acc_ax) { oax(i) += vx; oay(i) += vy; oaz(i) += vz; }
                        else        { oax(i) = vx;  oay(i) = vy;  oaz(i) = vz; }
                    });
                    Kokkos::fence();
                }
                if (sync_pass1_acc) sync_pass1_acc();
                if (!has_pre) {
                    rot_fwd(f, oax, oay, oaz, pax, pay, paz);
                    Kokkos::fence();
                }
            };
        }
        fmm_run_impl(px, py, pz, m, sid, i0, n, s_i0, s_n, prm_inner, want_grad, coeff_dt2, slow_count, f.box_scale, f.box_shift,
                     (want_grad && has_pre) ? S.eax : empty_v,
                     (want_grad && has_pre) ? S.eay : empty_v,
                     (want_grad && has_pre) ? S.eaz : empty_v,
                     pax, pay, paz, pgx, pgy, pgz, stats, sync_m1);
        if (s_n > 0) {
            const bool a_already_synced = static_cast<bool>(sync_m1);
            Kokkos::parallel_for("fmm_rot_bwd1", s_n, KOKKOS_LAMBDA(int k) {
                const int i = s_i0 + k;
                if (!a_already_synced) {
                    const double axr = pax(i), ayr = pay(i), azr = paz(i);
                    const double vx = q00 * axr + q10 * ayr + q20 * azr;
                    const double vy = q01 * axr + q11 * ayr + q21 * azr;
                    const double vz = q02 * axr + q12 * ayr + q22 * azr;
                    if (acc_ax) { oax(i) += vx; oay(i) += vy; oaz(i) += vz; }
                    else        { oax(i) = vx;  oay(i) = vy;  oaz(i) = vz; }
                }
                if (want_grad) {
                    const double gxr = pgx(i), gyr = pgy(i), gzr = pgz(i);
                    ogx(i) = q00 * gxr + q10 * gyr + q20 * gzr;
                    ogy(i) = q01 * gxr + q11 * gyr + q21 * gzr;
                    ogz(i) = q02 * gxr + q12 * gyr + q22 * gzr;
                }
            });
        }
        Kokkos::fence();
        return;
    }

    ensure(S.aax, std::max(1, s_n), "fmm_aax"); ensure(S.aay, std::max(1, s_n), "fmm_aay"); ensure(S.aaz, std::max(1, s_n), "fmm_aaz");
    auto aax = S.aax, aay = S.aay, aaz = S.aaz;
    if (s_n > 0) {
        Kokkos::deep_copy(Kokkos::subview(aax, Kokkos::make_pair(0, s_n)), 0.0);
        Kokkos::deep_copy(Kokkos::subview(aay, Kokkos::make_pair(0, s_n)), 0.0);
        Kokkos::deep_copy(Kokkos::subview(aaz, Kokkos::make_pair(0, s_n)), 0.0);
    }
    FmmStats agg{};
    const double invM = 1.0 / (double)M;
    const bool acc_ax = prm.accumulate_ax;
    FmmParams prm_inner = prm;
    prm_inner.accumulate_ax = false;
    for (int r = 0; r < M; r++) {
        const RotatedFrame& f = frames[r];
        rot_fwd(f, x, y, z, px, py, pz);
        FmmStats st_r{};
        fmm_run_impl(px, py, pz, m, sid, i0, n, s_i0, s_n, prm_inner, false, 0.0, -1, f.box_scale, f.box_shift,
                     empty_v, empty_v, empty_v, pax, pay, paz, empty_v, empty_v, empty_v, &st_r);
        agg.n_cells = st_r.n_cells; agg.n_leaves = st_r.n_leaves;
        agg.n_m2l += st_r.n_m2l; agg.n_p2p_pairs += st_r.n_p2p_pairs;
        agg.t_tree += st_r.t_tree; agg.t_up += st_r.t_up; agg.t_lists += st_r.t_lists;
        agg.t_m2l += st_r.t_m2l; agg.t_p2p += st_r.t_p2p; agg.t_down += st_r.t_down;
        if (s_n > 0) {
            const double q00 = f.Q[0][0], q01 = f.Q[0][1], q02 = f.Q[0][2];
            const double q10 = f.Q[1][0], q11 = f.Q[1][1], q12 = f.Q[1][2];
            const double q20 = f.Q[2][0], q21 = f.Q[2][1], q22 = f.Q[2][2];
            Kokkos::parallel_for("fmm_plural_acc", s_n, KOKKOS_LAMBDA(int k) {
                const int i = s_i0 + k;
                const double axr = pax(i), ayr = pay(i), azr = paz(i);
                aax(k) += invM * (q00 * axr + q10 * ayr + q20 * azr);
                aay(k) += invM * (q01 * axr + q11 * ayr + q21 * azr);
                aaz(k) += invM * (q02 * axr + q12 * ayr + q22 * azr);
            });
        }
    }
    if (s_n > 0) {
        Kokkos::parallel_for("fmm_plural_scatter_a", s_n, KOKKOS_LAMBDA(int k) {
            const int i = s_i0 + k;
            if (acc_ax) { oax(i) += aax(k); oay(i) += aay(k); oaz(i) += aaz(k); }
            else        { oax(i) = aax(k);  oay(i) = aay(k);  oaz(i) = aaz(k); }
        });
    }

    if (want_grad) {
        Kokkos::fence();
        if (sync_pass1_acc) sync_pass1_acc();
        ensure(S.agx, std::max(1, s_n), "fmm_agx"); ensure(S.agy, std::max(1, s_n), "fmm_agy"); ensure(S.agz, std::max(1, s_n), "fmm_agz");
        ensure(S.eax, tot, "fmm_eax"); ensure(S.eay, tot, "fmm_eay"); ensure(S.eaz, tot, "fmm_eaz");
        auto agx = S.agx, agy = S.agy, agz = S.agz, eax = S.eax, eay = S.eay, eaz = S.eaz;
        if (s_n > 0) {
            Kokkos::deep_copy(Kokkos::subview(agx, Kokkos::make_pair(0, s_n)), 0.0);
            Kokkos::deep_copy(Kokkos::subview(agy, Kokkos::make_pair(0, s_n)), 0.0);
            Kokkos::deep_copy(Kokkos::subview(agz, Kokkos::make_pair(0, s_n)), 0.0);
        }
        const auto& src_ax = has_pre ? pre_ax : oax;
        const auto& src_ay = has_pre ? pre_ay : oay;
        const auto& src_az = has_pre ? pre_az : oaz;
        for (int r = 0; r < M; r++) {
            const RotatedFrame& f = frames[r];
            rot_fwd(f, x, y, z, px, py, pz);
            rot_fwd(f, src_ax, src_ay, src_az, eax, eay, eaz);
            FmmStats st_r{};
            fmm_run_impl(px, py, pz, m, sid, i0, n, s_i0, s_n, prm_inner, true, coeff_dt2, slow_count, f.box_scale, f.box_shift,
                         eax, eay, eaz, pax, pay, paz, pgx, pgy, pgz, &st_r);
            agg.t_grad += st_r.t_grad;
            if (s_n > 0) {
                const double q00 = f.Q[0][0], q01 = f.Q[0][1], q02 = f.Q[0][2];
                const double q10 = f.Q[1][0], q11 = f.Q[1][1], q12 = f.Q[1][2];
                const double q20 = f.Q[2][0], q21 = f.Q[2][1], q22 = f.Q[2][2];
                Kokkos::parallel_for("fmm_plural_grad", s_n, KOKKOS_LAMBDA(int k) {
                    const int i = s_i0 + k;
                    const double gxr = pgx(i), gyr = pgy(i), gzr = pgz(i);
                    agx(k) += invM * (q00 * gxr + q10 * gyr + q20 * gzr);
                    agy(k) += invM * (q01 * gxr + q11 * gyr + q21 * gzr);
                    agz(k) += invM * (q02 * gxr + q12 * gyr + q22 * gzr);
                });
            }
        }
        if (s_n > 0) {
            Kokkos::parallel_for("fmm_plural_scatter_g", s_n, KOKKOS_LAMBDA(int k) {
                const int i = s_i0 + k;
                ogx(i) = agx(k); ogy(i) = agy(k); ogz(i) = agz(k);
            });
        }
    }
    Kokkos::fence();
    if (stats) *stats = agg;
}

void fmm_accelerations(const Kokkos::View<double*>& x, const Kokkos::View<double*>& y, const Kokkos::View<double*>& z,
                       const Kokkos::View<double*>& m, const Kokkos::View<int*>& sid, int i0, int n,
                       const FmmParams& prm, Kokkos::View<double*> ax, Kokkos::View<double*> ay,
                       Kokkos::View<double*> az, FmmStats* stats, int sink_i0, int sink_n) {
    Kokkos::View<double*> empty_v;
    fmm_dispatch(x, y, z, m, sid, i0, n, sink_i0, sink_n, prm, false, 0.0, -1, empty_v, empty_v, empty_v,
                 ax, ay, az, empty_v, empty_v, empty_v, stats, {});
}

void fmm_accelerations_and_gradient(
    const Kokkos::View<double*>& x, const Kokkos::View<double*>& y, const Kokkos::View<double*>& z,
    const Kokkos::View<double*>& m, const Kokkos::View<int*>& sid, int i0, int n,
    const FmmParams& prm, double coeff_dt2,
    Kokkos::View<double*> ax, Kokkos::View<double*> ay, Kokkos::View<double*> az,
    Kokkos::View<double*> gx, Kokkos::View<double*> gy, Kokkos::View<double*> gz,
    int slow_count, FmmStats* stats,
    const Kokkos::View<double*>& pre_ax, const Kokkos::View<double*>& pre_ay,
    const Kokkos::View<double*>& pre_az,
    int sink_i0, int sink_n, const std::function<void()>& sync_pass1_acc) {
    fmm_dispatch(x, y, z, m, sid, i0, n, sink_i0, sink_n, prm, true, coeff_dt2, slow_count, pre_ax, pre_ay, pre_az,
                 ax, ay, az, gx, gy, gz, stats, sync_pass1_acc);
}
