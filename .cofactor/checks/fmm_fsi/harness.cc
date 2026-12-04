// cofactor AD verification harness for RUMI++ conservative FMM + Rantala (2021) analytical FSI gradient
// (src/gravity/fmm.cpp & src/core/constants.h, extracted verbatim by spec.py — zero re-typed physics).
//
// Checks 7 exact discretisation identities to IEEE-754 round-off:
//   (a) Solid-harmonic lowering operator: grad_conjY == d conj(Y_n^m)/dy
//   (b) Pass-1 L_c Hessian contraction:   fmm_grad_diag == (da_L2P/dy)^T a and Laplace tr(H) == 0
//   (c) Near-field softening & Jacobian:  kernel_g == -(dw/dr)/r and kernel_gk == g'(r)/r (spline & Newtonian)
//   (d) Conservative FMM potential/curl:  F_i == -d U_FMM/dx_i and m_i da_i/dx_j - m_j da_j/dx_i == 0
//   (e) Rantala (2021) flat FSI grad:     g_i == (1/m_i) d/dx_i (1/2 sum_j m_j |a_j|^2)
//   (f) Rantala (2021) Slow-Fast HHS-FSI: g_i == (1/m_i) d/dx_i (1/2 sum_{j in S} m_j |a_j|^2)
//   (g) Translation invariance/momentum:  sum_i m_i a_i == 0 and sum_i m_i g_i == 0
//
// Compiles natively with Clang + Enzyme (cofactor_enzyme.h) on Linux/Viper, and also supports
// -DCOFACTOR_DUAL_AD for exact forward-mode IEEE-754 dual-number AD on platforms without ClangEnzyme (macOS AppleClang).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cofactor_checks.h"
#include "cofactor_kokkos.h"
#ifndef COFACTOR_DUAL_AD
#include "cofactor_enzyme.h"
#endif

// Host rotation tables extracted verbatim from src/gravity/fmm.cpp
namespace fmm_rot {
#include "ext_rot_host.h"
}  // namespace fmm_rot

// ---------------------------------------------------------------------------------------------------------------------
// Exact IEEE-754 forward-mode dual numbers (used only when -DCOFACTOR_DUAL_AD is set on AppleClang; under ClangEnzyme,
// __enzyme_fwddiff differentiates the double instantiation fmm_d directly).
#ifdef COFACTOR_DUAL_AD
struct Dual {
    double v = 0.0, d = 0.0;
    constexpr Dual() = default;
    constexpr Dual(double v_, double d_ = 0.0) : v(v_), d(d_) {}
    Dual operator+() const { return *this; }
    Dual operator-() const { return {-v, -d}; }
    Dual& operator+=(const Dual& o) { v += o.v; d += o.d; return *this; }
    Dual& operator-=(const Dual& o) { v -= o.v; d -= o.d; return *this; }
    Dual& operator*=(const Dual& o) { d = d * o.v + v * o.d; v *= o.v; return *this; }
    Dual& operator/=(const Dual& o) { d = (d * o.v - v * o.d) / (o.v * o.v); v /= o.v; return *this; }
};
inline Dual operator+(Dual a, Dual b) { return a += b; }
inline Dual operator+(double a, Dual b) { return Dual(a) += b; }
inline Dual operator+(Dual a, double b) { return a += Dual(b); }
inline Dual operator-(Dual a, Dual b) { return a -= b; }
inline Dual operator-(double a, Dual b) { return Dual(a) -= b; }
inline Dual operator-(Dual a, double b) { return a -= Dual(b); }
inline Dual operator*(Dual a, Dual b) { return a *= b; }
inline Dual operator*(double a, Dual b) { return Dual(a) *= b; }
inline Dual operator*(Dual a, double b) { return a *= Dual(b); }
inline Dual operator*(Dual a, int b) { return a *= Dual((double)b); }
inline Dual operator*(int a, Dual b) { return Dual((double)a) *= b; }
inline Dual operator/(Dual a, Dual b) { return a /= b; }
inline Dual operator/(double a, Dual b) { return Dual(a) /= b; }
inline Dual operator/(Dual a, double b) { return a /= Dual(b); }
inline bool operator<(Dual a, Dual b)  { return a.v < b.v; }
inline bool operator<(Dual a, double b) { return a.v < b; }
inline bool operator>(Dual a, Dual b)  { return a.v > b.v; }
inline bool operator>(Dual a, double b) { return a.v > b; }
inline bool operator<=(Dual a, Dual b) { return a.v <= b.v; }
inline bool operator>=(Dual a, Dual b) { return a.v >= b.v; }
inline bool operator>=(Dual a, double b) { return a.v >= b; }
inline bool operator==(Dual a, Dual b) { return a.v == b.v; }
inline bool operator==(Dual a, double b) { return a.v == b; }
inline bool operator!=(Dual a, Dual b) { return a.v != b.v; }

struct DualComplex {
    Dual re = 0.0, im = 0.0;
    constexpr DualComplex() = default;
    constexpr DualComplex(double r_) : re(r_), im(0.0) {}
    constexpr DualComplex(Dual r_, Dual i_ = 0.0) : re(r_), im(i_) {}
    constexpr Dual real() const { return re; }
    constexpr Dual imag() const { return im; }
    DualComplex operator-() const { return {-re, -im}; }
    DualComplex& operator+=(const DualComplex& o) { re += o.re; im += o.im; return *this; }
    DualComplex& operator-=(const DualComplex& o) { re -= o.re; im -= o.im; return *this; }
};
inline DualComplex operator+(DualComplex a, DualComplex b) { return a += b; }
inline DualComplex operator-(DualComplex a, DualComplex b) { return a -= b; }
inline DualComplex operator*(DualComplex a, DualComplex b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
inline DualComplex operator*(Dual s, DualComplex b) { return {s * b.re, s * b.im}; }
inline DualComplex operator*(DualComplex a, Dual s) { return {a.re * s, a.im * s}; }
inline DualComplex operator*(double s, DualComplex b) { return {Dual(s) * b.re, Dual(s) * b.im}; }
inline DualComplex operator*(DualComplex a, double s) { return {a.re * Dual(s), a.im * Dual(s)}; }
inline DualComplex operator/(DualComplex a, Dual s) { return {a.re / s, a.im / s}; }
inline DualComplex operator/(DualComplex a, double s) { return {a.re / Dual(s), a.im / Dual(s)}; }

namespace Kokkos {
inline Dual sqrt(Dual x)  { double s = std::sqrt(x.v); return {s, x.v > 0.0 ? 0.5 * x.d / s : 0.0}; }
inline Dual acos(Dual x)  { double s = std::sqrt(std::max(1e-300, 1.0 - x.v * x.v)); return {std::acos(x.v), -x.d / s}; }
inline Dual atan2(Dual y, Dual x) { double r2 = x.v * x.v + y.v * y.v; return {std::atan2(y.v, x.v), (x.v * y.d - y.v * x.d) / r2}; }
inline Dual cos(Dual x)   { return {std::cos(x.v), -std::sin(x.v) * x.d}; }
inline Dual sin(Dual x)   { return {std::sin(x.v),  std::cos(x.v) * x.d}; }
inline Dual pow(Dual x, int e) {
    if (e == 0) return {1.0, 0.0};
    double pv = std::pow(x.v, e - 1);
    return {pv * x.v, (double)e * pv * x.d};
}
inline DualComplex conj(DualComplex c) { return {c.re, -c.im}; }
}  // namespace Kokkos
#endif

namespace Kokkos {
using std::acos;
using std::atan2;
inline std::complex<double> conj(std::complex<double> c) { return std::conj(c); }
}  // namespace Kokkos

// ---------------------------------------------------------------------------------------------------------------------
// Fixed 2-level octree fixture with both far-field M2L cell pairs and near-field spline + sid-excluded P2P pairs.
struct TreeFixture {
    int N = 0, nc = 0, nl = 0, p = 5, ktype = 2;
    double G = 1.15, h = 0.14;
    std::vector<double> m;
    std::vector<int> sid;
    std::vector<int> cbeg, cend, cpar, cfirst, cnch, leaves, leaf_of;
    std::vector<int> level_start;
    std::vector<double> gcx, gcy, gcz;  // fixed geometric octree box centres
    std::vector<std::pair<int, int>> far_pairs, near_pairs;
    fmm_rot::HostCSR fx90, fxm90, bx90, bxm90;
    std::vector<double> fact;
    std::vector<int> pair_n, pair_m, tri_k, tri_l;
};

static TreeFixture make_fixture(int p) {
    TreeFixture F;
    F.p = p;
    // Root (0) -> 2 level-1 octants (1 at x=-2.0, 2 at x=+2.0) -> 2 leaves each (3,4 under 1; 5,6 under 2), 4 particles/leaf -> N=16
    F.N = 16;
    F.nc = 7;
    F.nl = 4;
    F.cbeg   = {0,  0,  8,  0,  4,  8, 12};
    F.cend   = {16, 8, 16,  4,  8, 12, 16};
    F.cpar   = {-1, 0,  0,  1,  1,  2,  2};
    F.cfirst = {1,  3,  5, -1, -1, -1, -1};
    F.cnch   = {2,  2,  2,  0,  0,  0,  0};
    F.leaves = {3, 4, 5, 6};
    F.level_start = {0, 1, 3, 7};
    F.gcx = {0.0, -2.0,  2.0, -2.3, -1.7,  1.7,  2.3};
    F.gcy = {0.0,  0.1, -0.1, -0.2,  0.4, -0.4,  0.2};
    F.gcz = {0.0, -0.1,  0.1,  0.2, -0.3,  0.3, -0.2};
    F.leaf_of.resize(F.N);
    for (int l : F.leaves)
        for (int k = F.cbeg[l]; k < F.cend[l]; k++) F.leaf_of[k] = l;

    // Cross-branch cell & leaf interactions via M2L; intra-branch leaf interactions via P2P (testing M2M, M2L, L2L, L2P & P2P simultaneously!)
    F.far_pairs = {{1, 2}, {2, 1}};                         // exercises M2M -> M2L -> L2L -> L2P!
    F.far_pairs.push_back({3, 5}); F.far_pairs.push_back({5, 3});  // exercises leaf-level M2L -> L2P too!
    F.near_pairs = {{3, 3}, {3, 4}, {4, 3}, {4, 4}, {5, 5}, {5, 6}, {6, 5}, {6, 6}};

    F.m.resize(F.N);
    F.sid.assign(F.N, -1);
    for (int i = 0; i < F.N; i++) F.m[i] = 0.04 + 0.013 * ((i * 7 + 3) % 11);
    F.sid[0] = F.sid[1] = 0;  // excluded subsystem pair in leaf 3
    F.sid[9] = F.sid[10] = 1; // excluded subsystem pair in leaf 5

    std::vector<std::vector<fmm_rot::sc>> Sx(p + 1), Sxm(p + 1);
    for (int n = 0; n <= p; n++) { Sx[n] = fmm_rot::rotation_x(n, M_PI / 2); Sxm[n] = fmm_rot::rotation_x(n, -M_PI / 2); }
    F.fx90  = fmm_rot::real_map(p, Sx, false);
    F.fxm90 = fmm_rot::real_map(p, Sxm, false);
    F.bx90  = fmm_rot::real_map(p, Sx, true);
    F.bxm90 = fmm_rot::real_map(p, Sxm, true);
    F.fact.resize(2 * p + 2, 1.0);
    for (int j = 1; j < 2 * p + 2; j++) F.fact[j] = F.fact[j - 1] * j;
    for (int n = 1; n <= p; n++) for (int m = 1; m <= n; m++) { F.pair_n.push_back(n); F.pair_m.push_back(m); }
    for (int k = 0; k <= p; k++) for (int l = 0; l <= k; l++) { F.tri_k.push_back(k); F.tri_l.push_back(l); }
    return F;
}

static std::vector<double> make_positions(const TreeFixture& F) {
    std::vector<double> x(3 * F.N);
    const double off[4][3] = {
        {-0.04,  0.03, -0.02},
        { 0.02, -0.03,  0.04},  // close to particle 0 (inside h = 0.14 -> active spline interior!)
        { 0.11,  0.09, -0.08},
        {-0.09, -0.11,  0.07},
    };
    for (int q = 0; q < F.nl; q++) {
        const int c = F.leaves[q];
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            const int loc = k - F.cbeg[c];
            x[3 * k + 0] = F.gcx[c] + off[loc][0] * (1.0 + 0.05 * q);
            x[3 * k + 1] = F.gcy[c] + off[loc][1] * (1.0 - 0.04 * q);
            x[3 * k + 2] = F.gcz[c] + off[loc][2] * (1.0 + 0.03 * q);
        }
    }
    return x;
}

// ---------------------------------------------------------------------------------------------------------------------
// Verbatim FMM + Rantala gradient instantiation (fmm_d in double for Enzyme; fmm_ad in Dual for -DCOFACTOR_DUAL_AD).
namespace fmm_d {
using kc = std::complex<double>;
#include "ext_softening.h"
#include "ext_harmonics.h"

struct Vec1D {
    double* ptr;
    double& operator()(int i) const { return ptr[i]; }
};
struct ConstVec1D {
    const double* ptr;
    double operator()(int i) const { return ptr[i]; }
};
struct IntVec1D {
    const int* ptr;
    int operator()(int i) const { return ptr[i]; }
};
struct Mat2D {
    double* ptr;
    int cols;
    double& operator()(int r, int c) const { return ptr[r * cols + c]; }
};

static void apply_rz(double* v, double alpha, const TreeFixture& F) {
    for (size_t q = 0; q < F.pair_n.size(); q++) {
        const int nn = F.pair_n[q], mm = F.pair_m[q];
        const double cs = Kokkos::cos(mm * alpha), sn = Kokkos::sin(mm * alpha);
        double* vn = v + nn * nn;
        const double a = vn[2 * mm - 1], b = vn[2 * mm];
        vn[2 * mm - 1] = a * cs - b * sn;
        vn[2 * mm]     = a * sn + b * cs;
    }
}

static void apply_rx(const double* in, double* out, int NR, const fmm_rot::HostCSR& R) {
    for (int row = 0; row < NR; row++) {
        double acc = 0.0;
        for (int k = R.ptr[row]; k < R.ptr[row + 1]; k++) acc += R.val[k] * in[R.col[k]];
        out[row] = acc;
    }
}

static void run_m2l_pair(int c, int s, const Mat2D& cz, const Mat2D& M, Mat2D& L, const TreeFixture& F) {
    const int p = F.p, NR = (p + 1) * (p + 1), NT = (int)F.tri_k.size();
    const int lo = c < s ? c : s, hi = c < s ? s : c;
    const double Rx = cz(lo, 0) - cz(hi, 0), Ry = cz(lo, 1) - cz(hi, 1), Rz = cz(lo, 2) - cz(hi, 2);
    const double r = Kokkos::sqrt(Rx * Rx + Ry * Ry + Rz * Rz);
    double ct = Rz / r;
    ct = ct > 1.0 ? 1.0 : (ct < -1.0 ? -1.0 : ct);
    const double th = Kokkos::acos(ct), ph = Kokkos::atan2(Ry, Rx);
    const bool c_is_lo = (c == lo);
    std::vector<double> Av(NR), Bv(NR), Cwv(NR), Tzv(2 * p + 2, 0.0);
    for (int i = 0; i < NR; i++) Av[i] = M(s, i);
    for (int j = 0; j <= p; j++) Tzv[j] = F.fact[j] * Kokkos::pow(1.0 / r, j + 1);
    apply_rz(Av.data(), ph, F);
    apply_rx(Av.data(), Bv.data(), NR, F.fx90);
    apply_rz(Bv.data(), th, F);
    apply_rx(Bv.data(), Av.data(), NR, F.fxm90);
    Vec1D A{Av.data()}, B{Bv.data()}, Tz{Tzv.data()};
    const int* tri_k_p = F.tri_k.data();
    const int* tri_l_p = F.tri_l.data();
    auto tri_k = [&](int q) { return tri_k_p[q]; };
    auto tri_l = [&](int q) { return tri_l_p[q]; };
    for (int q = 0; q < NT; q++) {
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
    }
    apply_rx(Bv.data(), Cwv.data(), NR, F.bxm90);
    apply_rz(Cwv.data(), th, F);
    apply_rx(Cwv.data(), Bv.data(), NR, F.bx90);
    apply_rz(Bv.data(), ph, F);
    for (int i = 0; i < NR; i++) L(c, i) += Bv[i];
}

static void eval_pass1_and_pot(const double* x, const TreeFixture& F, double* out_a, double* out_U,
                               std::vector<double>* saved_cz = nullptr, std::vector<double>* saved_L = nullptr) {
    const int N = F.N, nc = F.nc, p = F.p, NR = (p + 1) * (p + 1);
    const int n_levels = (int)F.level_start.size() - 1;
    std::vector<double> sxv(N), syv(N), szv(N);
    for (int i = 0; i < N; i++) { sxv[i] = x[3 * i]; syv[i] = x[3 * i + 1]; szv[i] = x[3 * i + 2]; }
    ConstVec1D sx{sxv.data()}, sy{syv.data()}, sz{szv.data()}, sm{F.m.data()};
    IntVec1D ssid{F.sid.data()};

    std::vector<double> cz_buf(nc * 4, 0.0);
    Mat2D cz{cz_buf.data(), 4};
    for (int c = 0; c < nc; c++) {
#ifdef PLANT_COM_CURL_BUG
        double mt = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            mt += sm(k); mx += sm(k) * sx(k); my += sm(k) * sy(k); mz += sm(k) * sz(k);
        }
        cz(c, 0) = mx / mt; cz(c, 1) = my / mt; cz(c, 2) = mz / mt;
#else
        cz(c, 0) = F.gcx[c]; cz(c, 1) = F.gcy[c]; cz(c, 2) = F.gcz[c];
#endif
    }

    std::vector<double> M_buf(nc * NR, 0.0), L_buf(nc * NR, 0.0);
    Mat2D M{M_buf.data(), NR}, L{L_buf.data(), NR};

    // P2M
    for (int c : F.leaves) {
        kc Y[TRI_MAX];
        double* Mc = &M(c, 0);
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
            for (int nn = 0; nn <= p; nn++)
                for (int mm = 0; mm <= nn; mm++) addR(Mc, nn, mm, sm(k) * Kokkos::conj(Y[tri(nn, mm)]));
        }
    }
    // M2M (verbatim ext_m2m_body.inc)
    for (int lev = n_levels - 2; lev >= 0; lev--) {
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            if (F.cnch[c] == 0) continue;
            double* Mp = &M(c, 0);
            kc Y[TRI_MAX];
            for (int q = 0; q < F.cnch[c]; q++) {
                const int ch = F.cfirst[c] + q;
                reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);
#include "ext_m2m_body.inc"
            }
        }
    }
    // M2L
    for (auto [c, s] : F.far_pairs) run_m2l_pair(c, s, cz, M, L, F);
    // L2L (verbatim ext_l2l_body.inc)
    for (int lev = 1; lev < n_levels; lev++) {
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            const int pa = F.cpar[c];
            kc Y[TRI_MAX];
            reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, Y);
            const double* Lp = &L(pa, 0);
            double* Lc = &L(c, 0);
#include "ext_l2l_body.inc"
        }
    }

    // P2P + L2P + discrete FMM potential U_FMM
    const double G = F.G, h = F.h;
    const int ktype = F.ktype;
    Softening soft{ktype == 2 ? 1 : 0, 0.0, h};
    double U_tot = 0.0;
    for (int i = 0; i < 3 * N; i++) out_a[i] = 0.0;

    for (auto [c, sc] : F.near_pairs) {
        for (int i = F.cbeg[c]; i < F.cend[c]; i++) {
            const double xi = sx(i), yi = sy(i), zi = sz(i);
            const int si = ssid(i);
            for (int j = F.cbeg[sc]; j < F.cend[sc]; j++) {
                const bool w = (j != i) & !((si >= 0) & (ssid(j) == si));
                if (!w) continue;
                const double dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double g = sm(j) * kernel_g(r2, ktype, h);
                out_a[3 * i + 0] += G * g * dx;
                out_a[3 * i + 1] += G * g * dy;
                out_a[3 * i + 2] += G * g * dz;
                const double wpot = (ktype == 2 && h > 0.0) ? soft.spline_w(r2) : (1.0 / Kokkos::sqrt(r2));
                U_tot += -0.5 * G * sm(i) * sm(j) * wpot;
            }
        }
    }

    for (int k = 0; k < N; k++) {
        const int c = F.leaf_of[k];
        kc Y[TRI_MAX];
        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
        const double* Lc = &L(c, 0);
#include "ext_l2p_body.inc"
        out_a[3 * k + 0] += G * fx.real();
        out_a[3 * k + 1] += G * fy.real();
        out_a[3 * k + 2] += G * fz.real();
        double phi_far = 0.0;
        for (int kk = 0; kk <= p; kk++)
            for (int l = -kk; l <= kk; l++)
                phi_far += (getR(Lc, kk, l) * Kokkos::conj(getY(Y, kk, l))).real();
        U_tot += -0.5 * G * sm(k) * phi_far;
    }
    if (out_U) *out_U = U_tot;
    if (saved_cz) *saved_cz = cz_buf;
    if (saved_L) *saved_L = L_buf;
}

static void eval_pass2_grad(const double* x, const TreeFixture& F, int slow_count, double* out_a, double* out_g) {
    const int N = F.N, nc = F.nc, p = F.p, NR = (p + 1) * (p + 1);
    const int n_levels = (int)F.level_start.size() - 1;
    std::vector<double> cz_buf, L_buf;
    eval_pass1_and_pot(x, F, out_a, nullptr, &cz_buf, &L_buf);

    std::vector<double> sxv(N), syv(N), szv(N), saxv(N), sayv(N), sazv(N), swv(N), gxv(N, 0.0), gyv(N, 0.0), gzv(N, 0.0);
    for (int k = 0; k < N; k++) {
        sxv[k] = x[3 * k]; syv[k] = x[3 * k + 1]; szv[k] = x[3 * k + 2];
        saxv[k] = out_a[3 * k]; sayv[k] = out_a[3 * k + 1]; sazv[k] = out_a[3 * k + 2];
        swv[k] = (slow_count < 0 || k < slow_count) ? 1.0 : 0.0;
    }
    ConstVec1D sx{sxv.data()}, sy{syv.data()}, sz{szv.data()}, sm{F.m.data()};
    ConstVec1D sax{saxv.data()}, say{sayv.data()}, saz{sazv.data()}, sw{swv.data()};
    Vec1D gx{gxv.data()}, gy{gyv.data()}, gz{gzv.data()};
    IntVec1D ssid{F.sid.data()};
    Mat2D cz{cz_buf.data(), 4}, L{L_buf.data(), NR};
    const double G = F.G, h = F.h;
    const int ktype = F.ktype;

    // 1. Diagonal leaf Hessian contraction (verbatim ext_grad_diag.inc)
    for (int k = 0; k < N; k++) {
        const double wk = sw(k), akx = sax(k), aky = say(k), akz = saz(k);
        if (wk == 0.0 || p < 2) continue;
        const int c = F.leaf_of[k];
        kc Y[TRI_MAX];
        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p - 2, Y);
        const double* Lc = &L(c, 0);
#include "ext_grad_diag.inc"
#ifdef PLANT_GRAD_HESSIAN_BUG
        gx(k) = -gx(k);
#endif
    }

    // 2. Near-field Jacobian contraction (verbatim ext_grad_p2p.inc)
    for (auto [c, sc] : F.near_pairs) {
        for (int i = F.cbeg[c]; i < F.cend[c]; i++) {
            const double xi = sx(i), yi = sy(i), zi = sz(i);
            const double wi = sw(i), axi = wi * sax(i), ayi = wi * say(i), azi = wi * saz(i);
            const int si = ssid(i), gi = 0;
            const bool cross_mode = false;
            IntVec1D sgrp{F.sid.data()};   // unused when cross_mode == false
            double bx = 0.0, by = 0.0, bz = 0.0;
            for (int j = F.cbeg[sc]; j < F.cend[sc]; j++) {
#include "ext_grad_p2p.inc"
            }
            gx(i) += G * bx; gy(i) += G * by; gz(i) += G * bz;
        }
    }

    // 3. Off-diagonal Pass-2 dipole FMM (verbatim ext_dip_p2m.inc -> M2M -> M2L -> L2L -> L2P)
    std::vector<double> M_buf(nc * NR, 0.0);
    std::fill(L_buf.begin(), L_buf.end(), 0.0);
    Mat2D M{M_buf.data(), NR};
    for (int c : F.leaves) {
        kc Y[TRI_MAX];
        double* Mc = &M(c, 0);
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            const double wk = sw(k);
            if (wk == 0.0) continue;
#include "ext_dip_p2m.inc"
        }
    }
    for (int lev = n_levels - 2; lev >= 0; lev--) {
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            if (F.cnch[c] == 0) continue;
            double* Mp = &M(c, 0);
            kc Y[TRI_MAX];
            for (int q = 0; q < F.cnch[c]; q++) {
                const int ch = F.cfirst[c] + q;
                reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);
#include "ext_m2m_body.inc"
            }
        }
    }
    for (auto [c, s] : F.far_pairs) run_m2l_pair(c, s, cz, M, L, F);
    for (int lev = 1; lev < n_levels; lev++) {
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            const int pa = F.cpar[c];
            kc Y[TRI_MAX];
            reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, Y);
            const double* Lp = &L(pa, 0);
            double* Lc = &L(c, 0);
#include "ext_l2l_body.inc"
        }
    }
    for (int k = 0; k < N; k++) {
        const int c = F.leaf_of[k];
        kc Y[TRI_MAX];
        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
        const double* Lc = &L(c, 0);
#include "ext_l2p_body.inc"
        out_g[3 * k + 0] = gx(k) + G * fx.real();
        out_g[3 * k + 1] = gy(k) + G * fy.real();
        out_g[3 * k + 2] = gz(k) + G * fz.real();
    }
}

static void conjY_re_im(const double y[3], int n, int m, double out[2]) {
    kc Y[TRI_MAX];
    reg_pos(y[0], y[1], y[2], n, Y);
    kc c = Kokkos::conj(getY(Y, n, m));
    out[0] = c.real();
    out[1] = c.imag();
}

static void l2p_at_y(const double y[3], const double* Lc, int p, double G, double out[3]) {
    kc Y[TRI_MAX];
    reg_pos(y[0], y[1], y[2], p, Y);
#include "ext_l2p_body.inc"
    out[0] = G * fx.real();
    out[1] = G * fy.real();
    out[2] = G * fz.real();
}

static double soft_w_r(double r, int ktype, double h) {
    Softening s{ktype == 2 ? 1 : 0, 0.0, h};
    return (ktype == 2 && h > 0.0) ? s.spline_w(r * r) : (1.0 / r);
}
static double soft_g_r(double r, int ktype, double h) {
    return kernel_g(r * r, ktype, h);
}

static double potential_only(const double* x, const TreeFixture* F) {
    std::vector<double> a(3 * F->N);
    double U = 0.0;
    eval_pass1_and_pot(x, *F, a.data(), &U);
    return U;
}
static void accel_only(const double* x, const TreeFixture* F, double* a) {
    eval_pass1_and_pot(x, *F, a, nullptr);
}
static double ws_functional(const double* x, const TreeFixture* F, int slow_count) {
    std::vector<double> a(3 * F->N);
    eval_pass1_and_pot(x, *F, a.data(), nullptr);
    const int jend = slow_count < 0 ? F->N : slow_count;
    double ws = 0.0;
    for (int j = 0; j < jend; j++)
        ws += 0.5 * F->m[j] * (a[3 * j] * a[3 * j] + a[3 * j + 1] * a[3 * j + 1] + a[3 * j + 2] * a[3 * j + 2]);
    return ws;
}

static void fsi_step_6n(const double* z0, double dt, const TreeFixture* F, double* z1) {
    const int N = F->N;
    std::vector<double> x(z0, z0 + 3 * N), v(z0 + 3 * N, z0 + 6 * N), a(3 * N), g(3 * N);
    eval_pass1_and_pot(x.data(), *F, a.data(), nullptr);
    for (int q = 0; q < 3 * N; q++) v[q] += (dt / 6.0) * a[q];
    for (int q = 0; q < 3 * N; q++) x[q] += (0.5 * dt) * v[q];
#ifdef PLANT_CHIN_SHIFT_BUG
    eval_pass1_and_pot(x.data(), *F, a.data(), nullptr);
    std::vector<double> xs(3 * N);
    const double tau = (dt * dt) / 24.0;
    for (int q = 0; q < 3 * N; q++) xs[q] = x[q] + tau * a[q];
    eval_pass1_and_pot(xs.data(), *F, a.data(), nullptr);
    for (int q = 0; q < 3 * N; q++) v[q] += (2.0 * dt / 3.0) * a[q];
#else
    eval_pass2_grad(x.data(), *F, -1, a.data(), g.data());
    const double tau = (dt * dt) / 24.0;
    for (int q = 0; q < 3 * N; q++) v[q] += (2.0 * dt / 3.0) * (a[q] + tau * g[q]);
#endif
    for (int q = 0; q < 3 * N; q++) x[q] += (0.5 * dt) * v[q];
    eval_pass1_and_pot(x.data(), *F, a.data(), nullptr);
    for (int q = 0; q < 3 * N; q++) v[q] += (dt / 6.0) * a[q];
    for (int q = 0; q < 3 * N; q++) { z1[q] = x[q]; z1[3 * N + q] = v[q]; }
}

}  // namespace fmm_d

// ---------------------------------------------------------------------------------------------------------------------
// Dual-number instantiation of the identical extracted blocks for AppleClang (-DCOFACTOR_DUAL_AD).
#ifdef COFACTOR_DUAL_AD
namespace fmm_ad {
using RawDouble = double;
using kc = DualComplex;
#define double Dual
#include "ext_softening.h"
#include "ext_harmonics.h"
#undef double

struct Vec1D {
    Dual* ptr;
    Dual& operator()(int i) const { return ptr[i]; }
};
struct ConstVec1D {
    const Dual* ptr;
    Dual operator()(int i) const { return ptr[i]; }
};
struct IntVec1D {
    const int* ptr;
    int operator()(int i) const { return ptr[i]; }
};
struct Mat2D {
    Dual* ptr;
    int cols;
    Dual& operator()(int r, int c) const { return ptr[r * cols + c]; }
};

static void apply_rz(Dual* v, Dual alpha, const TreeFixture& F) {
    for (size_t q = 0; q < F.pair_n.size(); q++) {
        const int nn = F.pair_n[q], mm = F.pair_m[q];
        const Dual cs = Kokkos::cos(Dual((double)mm) * alpha), sn = Kokkos::sin(Dual((double)mm) * alpha);
        Dual* vn = v + nn * nn;
        const Dual a = vn[2 * mm - 1], b = vn[2 * mm];
        vn[2 * mm - 1] = a * cs - b * sn;
        vn[2 * mm]     = a * sn + b * cs;
    }
}
static void apply_rx(const Dual* in, Dual* out, int NR, const fmm_rot::HostCSR& R) {
    for (int row = 0; row < NR; row++) {
        Dual acc = 0.0;
        for (int k = R.ptr[row]; k < R.ptr[row + 1]; k++) acc += Dual(R.val[k]) * in[R.col[k]];
        out[row] = acc;
    }
}
static void run_m2l_pair(int c, int s, const Mat2D& cz, const Mat2D& M, Mat2D& L, const TreeFixture& F) {
    const int p = F.p, NR = (p + 1) * (p + 1), NT = (int)F.tri_k.size();
    const int lo = c < s ? c : s, hi = c < s ? s : c;
    const Dual Rx = cz(lo, 0) - cz(hi, 0), Ry = cz(lo, 1) - cz(hi, 1), Rz = cz(lo, 2) - cz(hi, 2);
    const Dual r = Kokkos::sqrt(Rx * Rx + Ry * Ry + Rz * Rz);
    Dual ct = Rz / r;
    ct = ct > Dual(1.0) ? Dual(1.0) : (ct < Dual(-1.0) ? Dual(-1.0) : ct);
    const Dual th = Kokkos::acos(ct), ph = Kokkos::atan2(Ry, Rx);
    const bool c_is_lo = (c == lo);
    std::vector<Dual> Av(NR), Bv(NR), Cwv(NR), Tzv(2 * p + 2, 0.0);
    for (int i = 0; i < NR; i++) Av[i] = M(s, i);
    for (int j = 0; j <= p; j++) Tzv[j] = Dual(F.fact[j]) * Kokkos::pow(Dual(1.0) / r, j + 1);
    apply_rz(Av.data(), ph, F);
    apply_rx(Av.data(), Bv.data(), NR, F.fx90);
    apply_rz(Bv.data(), th, F);
    apply_rx(Bv.data(), Av.data(), NR, F.fxm90);
    Vec1D A{Av.data()}, B{Bv.data()}, Tz{Tzv.data()};
    const int* tri_k_p = F.tri_k.data();
    const int* tri_l_p = F.tri_l.data();
    auto tri_k = [&](int q) { return tri_k_p[q]; };
    auto tri_l = [&](int q) { return tri_l_p[q]; };
#define double Dual
    for (int q = 0; q < NT; q++) {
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
    }
#undef double
    apply_rx(Bv.data(), Cwv.data(), NR, F.bxm90);
    apply_rz(Cwv.data(), th, F);
    apply_rx(Cwv.data(), Bv.data(), NR, F.bx90);
    apply_rz(Bv.data(), ph, F);
    for (int i = 0; i < NR; i++) L(c, i) += Bv[i];
}

static void eval_pass1_and_pot(const Dual* x, const TreeFixture& F, Dual* out_a, Dual* out_U) {
    const int N = F.N, nc = F.nc, p = F.p, NR = (p + 1) * (p + 1);
    const int n_levels = (int)F.level_start.size() - 1;
    std::vector<Dual> sxv(N), syv(N), szv(N), smv(N);
    for (int i = 0; i < N; i++) { sxv[i] = x[3 * i]; syv[i] = x[3 * i + 1]; szv[i] = x[3 * i + 2]; smv[i] = F.m[i]; }
    ConstVec1D sx{sxv.data()}, sy{syv.data()}, sz{szv.data()}, sm{smv.data()};
    IntVec1D ssid{F.sid.data()};

    std::vector<Dual> cz_buf(nc * 4, 0.0);
    Mat2D cz{cz_buf.data(), 4};
    for (int c = 0; c < nc; c++) {
#ifdef PLANT_COM_CURL_BUG
        Dual mt = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            mt += sm(k); mx += sm(k) * sx(k); my += sm(k) * sy(k); mz += sm(k) * sz(k);
        }
        cz(c, 0) = mx / mt; cz(c, 1) = my / mt; cz(c, 2) = mz / mt;
#else
        cz(c, 0) = F.gcx[c]; cz(c, 1) = F.gcy[c]; cz(c, 2) = F.gcz[c];
#endif
    }

    std::vector<Dual> M_buf(nc * NR, 0.0), L_buf(nc * NR, 0.0);
    Mat2D M{M_buf.data(), NR}, L{L_buf.data(), NR};

    for (int c : F.leaves) {
        kc Y[TRI_MAX];
        Dual* Mc = &M(c, 0);
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
            for (int nn = 0; nn <= p; nn++)
                for (int mm = 0; mm <= nn; mm++) addR(Mc, nn, mm, sm(k) * Kokkos::conj(Y[tri(nn, mm)]));
        }
    }
    for (int lev = n_levels - 2; lev >= 0; lev--) {
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            if (F.cnch[c] == 0) continue;
            Dual* Mp = &M(c, 0);
            kc Y[TRI_MAX];
            for (int q = 0; q < F.cnch[c]; q++) {
                const int ch = F.cfirst[c] + q;
                reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);
#define double Dual
#include "ext_m2m_body.inc"
#undef double
            }
        }
    }
    for (auto [c, s] : F.far_pairs) run_m2l_pair(c, s, cz, M, L, F);
    for (int lev = 1; lev < n_levels; lev++) {
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            const int pa = F.cpar[c];
            kc Y[TRI_MAX];
            reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, Y);
            const Dual* Lp = &L(pa, 0);
            Dual* Lc = &L(c, 0);
#define double Dual
#include "ext_l2l_body.inc"
#undef double
        }
    }

    const Dual G = F.G, h = F.h;
    const int ktype = F.ktype;
    Softening soft{ktype == 2 ? 1 : 0, 0.0, h};
    Dual U_tot = 0.0;
    for (int i = 0; i < 3 * N; i++) out_a[i] = 0.0;

    for (auto [c, sc] : F.near_pairs) {
        for (int i = F.cbeg[c]; i < F.cend[c]; i++) {
            const Dual xi = sx(i), yi = sy(i), zi = sz(i);
            const int si = ssid(i);
            for (int j = F.cbeg[sc]; j < F.cend[sc]; j++) {
                const bool w = (j != i) & !((si >= 0) & (ssid(j) == si));
                if (!w) continue;
                const Dual dx = sx(j) - xi, dy = sy(j) - yi, dz = sz(j) - zi;
                const Dual r2 = dx * dx + dy * dy + dz * dz;
                const Dual g = sm(j) * kernel_g(r2, ktype, h);
                out_a[3 * i + 0] += G * g * dx;
                out_a[3 * i + 1] += G * g * dy;
                out_a[3 * i + 2] += G * g * dz;
                const Dual wpot = (ktype == 2 && h > Dual(0.0)) ? soft.spline_w(r2) : (Dual(1.0) / Kokkos::sqrt(r2));
                U_tot += Dual(-0.5) * G * sm(i) * sm(j) * wpot;
            }
        }
    }

    for (int k = 0; k < N; k++) {
        const int c = F.leaf_of[k];
        kc Y[TRI_MAX];
        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
        const Dual* Lc = &L(c, 0);
#define double Dual
#include "ext_l2p_body.inc"
#undef double
        out_a[3 * k + 0] += G * fx.real();
        out_a[3 * k + 1] += G * fy.real();
        out_a[3 * k + 2] += G * fz.real();
        Dual phi_far = 0.0;
        for (int kk = 0; kk <= p; kk++)
            for (int l = -kk; l <= kk; l++)
                phi_far += (getR(Lc, kk, l) * Kokkos::conj(getY(Y, kk, l))).real();
        U_tot += Dual(-0.5) * G * sm(k) * phi_far;
    }
    if (out_U) *out_U = U_tot;
}

static void eval_pass2_grad_ad(const Dual* x, const TreeFixture& F, int slow_count, Dual* out_a, Dual* out_g) {
    const int N = F.N, nc = F.nc, p = F.p, NR = (p + 1) * (p + 1);
    const int n_levels = (int)F.level_start.size() - 1;
    eval_pass1_and_pot(x, F, out_a, nullptr);

    std::vector<Dual> sxv(N), syv(N), szv(N), smv(N), saxv(N), sayv(N), sazv(N), swv(N), gxv(N, 0.0), gyv(N, 0.0), gzv(N, 0.0);
    for (int k = 0; k < N; k++) {
        sxv[k] = x[3 * k]; syv[k] = x[3 * k + 1]; szv[k] = x[3 * k + 2]; smv[k] = F.m[k];
        saxv[k] = out_a[3 * k]; sayv[k] = out_a[3 * k + 1]; sazv[k] = out_a[3 * k + 2];
        swv[k] = (slow_count < 0 || k < slow_count) ? 1.0 : 0.0;
    }
    ConstVec1D sx{sxv.data()}, sy{syv.data()}, sz{szv.data()}, sm{smv.data()};
    ConstVec1D sax{saxv.data()}, say{sayv.data()}, saz{sazv.data()}, sw{swv.data()};
    Vec1D gx{gxv.data()}, gy{gyv.data()}, gz{gzv.data()};
    IntVec1D ssid{F.sid.data()};
    std::vector<Dual> cz_buf(nc * 4, 0.0), M_buf(nc * NR, 0.0), L_buf(nc * NR, 0.0);
    Mat2D cz{cz_buf.data(), 4}, M{M_buf.data(), NR}, L{L_buf.data(), NR};
    for (int c = 0; c < nc; c++) {
#ifdef PLANT_COM_CURL_BUG
        Dual mt = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            mt += sm(k); mx += sm(k) * sx(k); my += sm(k) * sy(k); mz += sm(k) * sz(k);
        }
        cz(c, 0) = mx / mt; cz(c, 1) = my / mt; cz(c, 2) = mz / mt;
#else
        cz(c, 0) = F.gcx[c]; cz(c, 1) = F.gcy[c]; cz(c, 2) = F.gcz[c];
#endif
    }
    // Re-populate Pass-1 L_buf for diagonal Hessian
    for (int c : F.leaves) {
        kc Y[TRI_MAX]; Dual* Mc = &M(c, 0);
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
            for (int nn = 0; nn <= p; nn++)
                for (int mm = 0; mm <= nn; mm++) addR(Mc, nn, mm, sm(k) * Kokkos::conj(Y[tri(nn, mm)]));
        }
    }
    for (int lev = n_levels - 2; lev >= 0; lev--)
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            if (F.cnch[c] == 0) continue;
            Dual* Mp = &M(c, 0); kc Y[TRI_MAX];
            for (int q = 0; q < F.cnch[c]; q++) {
                const int ch = F.cfirst[c] + q;
                reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);
#define double Dual
#include "ext_m2m_body.inc"
#undef double
            }
        }
    for (auto [c, s] : F.far_pairs) run_m2l_pair(c, s, cz, M, L, F);
    for (int lev = 1; lev < n_levels; lev++)
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            const int pa = F.cpar[c]; kc Y[TRI_MAX];
            reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, Y);
            const Dual* Lp = &L(pa, 0); Dual* Lc = &L(c, 0);
#define double Dual
#include "ext_l2l_body.inc"
#undef double
        }

    const Dual G = F.G, h = F.h;
    const int ktype = F.ktype;
    for (int k = 0; k < N; k++) {
        const Dual wk = sw(k), akx = sax(k), aky = say(k), akz = saz(k);
        if (wk == 0.0 || p < 2) continue;
        const int c = F.leaf_of[k]; kc Y[TRI_MAX];
        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p - 2, Y);
        const Dual* Lc = &L(c, 0);
#define double Dual
#include "ext_grad_diag.inc"
#undef double
#ifdef PLANT_GRAD_HESSIAN_BUG
        gx(k) = -gx(k);
#endif
    }
    for (auto [c, sc] : F.near_pairs)
        for (int i = F.cbeg[c]; i < F.cend[c]; i++) {
            const Dual xi = sx(i), yi = sy(i), zi = sz(i), wi = sw(i), axi = wi * sax(i), ayi = wi * say(i), azi = wi * saz(i);
            const int si = ssid(i), gi = 0;
            const bool cross_mode = false;
            IntVec1D sgrp{F.sid.data()};   // unused when cross_mode == false
            Dual bx = 0.0, by = 0.0, bz = 0.0;
            for (int j = F.cbeg[sc]; j < F.cend[sc]; j++) {
#define double Dual
#include "ext_grad_p2p.inc"
#undef double
            }
            gx(i) += G * bx; gy(i) += G * by; gz(i) += G * bz;
        }
    std::fill(M_buf.begin(), M_buf.end(), Dual(0.0));
    std::fill(L_buf.begin(), L_buf.end(), Dual(0.0));
    for (int c : F.leaves) {
        kc Y[TRI_MAX]; Dual* Mc = &M(c, 0);
        for (int k = F.cbeg[c]; k < F.cend[c]; k++) {
            const Dual wk = sw(k);
            if (wk == 0.0) continue;
#define double Dual
#include "ext_dip_p2m.inc"
#undef double
        }
    }
    for (int lev = n_levels - 2; lev >= 0; lev--)
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            if (F.cnch[c] == 0) continue;
            Dual* Mp = &M(c, 0); kc Y[TRI_MAX];
            for (int q = 0; q < F.cnch[c]; q++) {
                const int ch = F.cfirst[c] + q;
                reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);
#define double Dual
#include "ext_m2m_body.inc"
#undef double
            }
        }
    for (auto [c, s] : F.far_pairs) run_m2l_pair(c, s, cz, M, L, F);
    for (int lev = 1; lev < n_levels; lev++)
        for (int c = F.level_start[lev]; c < F.level_start[lev + 1]; c++) {
            const int pa = F.cpar[c]; kc Y[TRI_MAX];
            reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, Y);
            const Dual* Lp = &L(pa, 0); Dual* Lc = &L(c, 0);
#define double Dual
#include "ext_l2l_body.inc"
#undef double
        }
    for (int k = 0; k < N; k++) {
        const int c = F.leaf_of[k]; kc Y[TRI_MAX];
        reg_pos(sx(k) - cz(c, 0), sy(k) - cz(c, 1), sz(k) - cz(c, 2), p, Y);
        const Dual* Lc = &L(c, 0);
#define double Dual
#include "ext_l2p_body.inc"
#undef double
        out_g[3 * k + 0] = gx(k) + G * fx.real();
        out_g[3 * k + 1] = gy(k) + G * fy.real();
        out_g[3 * k + 2] = gz(k) + G * fz.real();
    }
}

static void fsi_step_6n_ad(const Dual* z0, double dt, const TreeFixture& F, Dual* z1) {
    const int N = F.N;
    std::vector<Dual> x(z0, z0 + 3 * N), v(z0 + 3 * N, z0 + 6 * N), a(3 * N), g(3 * N);
    eval_pass1_and_pot(x.data(), F, a.data(), nullptr);
    for (int q = 0; q < 3 * N; q++) v[q] += (dt / 6.0) * a[q];
    for (int q = 0; q < 3 * N; q++) x[q] += (0.5 * dt) * v[q];
#ifdef PLANT_CHIN_SHIFT_BUG
    eval_pass1_and_pot(x.data(), F, a.data(), nullptr);
    std::vector<Dual> xs(3 * N);
    const double tau = (dt * dt) / 24.0;
    for (int q = 0; q < 3 * N; q++) xs[q] = x[q] + tau * a[q];
    eval_pass1_and_pot(xs.data(), F, a.data(), nullptr);
    for (int q = 0; q < 3 * N; q++) v[q] += (2.0 * dt / 3.0) * a[q];
#else
    eval_pass2_grad_ad(x.data(), F, -1, a.data(), g.data());
    const double tau = (dt * dt) / 24.0;
    for (int q = 0; q < 3 * N; q++) v[q] += (2.0 * dt / 3.0) * (a[q] + tau * g[q]);
#endif
    for (int q = 0; q < 3 * N; q++) x[q] += (0.5 * dt) * v[q];
    eval_pass1_and_pot(x.data(), F, a.data(), nullptr);
    for (int q = 0; q < 3 * N; q++) v[q] += (dt / 6.0) * a[q];
    for (int q = 0; q < 3 * N; q++) { z1[q] = x[q]; z1[3 * N + q] = v[q]; }
}
}  // namespace fmm_ad
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Unified AD tangent queries (Enzyme __enzyme_fwddiff by default; exact Dual AD when -DCOFACTOR_DUAL_AD is set)
static void ad_grad_conjY(const double y[3], int n, int m, double d_re[3], double d_im[3]) {
    for (int d = 0; d < 3; d++) {
#ifdef COFACTOR_DUAL_AD
        Dual yd[3] = {y[0], y[1], y[2]};
        yd[d].d = 1.0;
        fmm_ad::kc Y[fmm_ad::TRI_MAX];
        fmm_ad::reg_pos(yd[0], yd[1], yd[2], n, Y);
        fmm_ad::kc c = Kokkos::conj(fmm_ad::getY(Y, n, m));
        d_re[d] = c.real().d;
        d_im[d] = c.imag().d;
#else
        double dy[3] = {0, 0, 0}, out[2] = {0, 0}, dout[2] = {0, 0};
        dy[d] = 1.0;
        __enzyme_fwddiff<void>((void*)fmm_d::conjY_re_im, enzyme_dup, y, dy, enzyme_const, n, enzyme_const, m,
                               enzyme_dup, out, dout);
        d_re[d] = dout[0];
        d_im[d] = dout[1];
#endif
    }
}

static void ad_jacobian_l2p(const double y[3], const double* Lc, int p, double G, double J[3][3]) {
    for (int col = 0; col < 3; col++) {
#ifdef COFACTOR_DUAL_AD
        Dual yd[3] = {y[0], y[1], y[2]};
        yd[col].d = 1.0;
        fmm_ad::kc Y[fmm_ad::TRI_MAX];
        fmm_ad::reg_pos(yd[0], yd[1], yd[2], p, Y);
        std::vector<Dual> Lcd((p + 1) * (p + 1));
        for (size_t i = 0; i < Lcd.size(); i++) Lcd[i] = Lc[i];
        const Dual* Lc_ptr = Lcd.data();
        fmm_ad::kc fx(0.0), fy(0.0), fz(0.0);
        for (int kk = 1; kk <= p; kk++)
            for (int l = -kk; l <= kk; l++) {
                const fmm_ad::kc Lk = fmm_ad::getR(Lc_ptr, kk, l);
                fmm_ad::kc dxY, dyY, dzY;
                fmm_ad::grad_conjY(Y, kk, l, dxY, dyY, dzY);
                fx += Lk * dxY; fy += Lk * dyY; fz += Lk * dzY;
            }
        J[0][col] = G * fx.real().d;
        J[1][col] = G * fy.real().d;
        J[2][col] = G * fz.real().d;
#else
        double dy[3] = {0, 0, 0}, out[3] = {0, 0, 0}, dout[3] = {0, 0, 0};
        dy[col] = 1.0;
        __enzyme_fwddiff<void>((void*)fmm_d::l2p_at_y, enzyme_dup, y, dy, enzyme_const, Lc, enzyme_const, p,
                               enzyme_const, G, enzyme_dup, out, dout);
        J[0][col] = dout[0]; J[1][col] = dout[1]; J[2][col] = dout[2];
#endif
    }
}

static void ad_softening_dr(double r, int ktype, double h, double& dw_dr, double& dg_dr) {
#ifdef COFACTOR_DUAL_AD
    Dual rd(r, 1.0);
    fmm_ad::Softening s{ktype == 2 ? 1 : 0, 0.0, h};
    Dual w = (ktype == 2 && h > 0.0) ? s.spline_w(rd * rd) : (Dual(1.0) / rd);
    Dual g = fmm_ad::kernel_g(rd * rd, ktype, h);
    dw_dr = w.d;
    dg_dr = g.d;
#else
    dw_dr = __enzyme_fwddiff<double>((void*)fmm_d::soft_w_r, enzyme_dup, r, 1.0, enzyme_const, ktype, enzyme_const, h);
    dg_dr = __enzyme_fwddiff<double>((void*)fmm_d::soft_g_r, enzyme_dup, r, 1.0, enzyme_const, ktype, enzyme_const, h);
#endif
}

static void ad_fmm_directional(const std::vector<double>& x, int dir, const TreeFixture& F,
                               double& dU_dxi, std::vector<double>& da_dxi, double& dWS_all, double& dWS_sf, int slow_count) {
    const int N = F.N;
    da_dxi.assign(3 * N, 0.0);
#ifdef COFACTOR_DUAL_AD
    std::vector<Dual> xd(3 * N), ad(3 * N);
    for (int q = 0; q < 3 * N; q++) xd[q] = Dual(x[q], q == dir ? 1.0 : 0.0);
    Dual Ud = 0.0;
    fmm_ad::eval_pass1_and_pot(xd.data(), F, ad.data(), &Ud);
    dU_dxi = Ud.d;
    Dual ws_all = 0.0, ws_sf = 0.0;
    for (int j = 0; j < N; j++) {
        Dual term = Dual(0.5 * F.m[j]) * (ad[3 * j] * ad[3 * j] + ad[3 * j + 1] * ad[3 * j + 1] + ad[3 * j + 2] * ad[3 * j + 2]);
        ws_all += term;
        if (j < slow_count) ws_sf += term;
        for (int c = 0; c < 3; c++) da_dxi[3 * j + c] = ad[3 * j + c].d;
    }
    dWS_all = ws_all.d;
    dWS_sf  = ws_sf.d;
#else
    std::vector<double> dx(3 * N, 0.0), a0(3 * N, 0.0);
    dx[dir] = 1.0;
    dU_dxi = __enzyme_fwddiff<double>((void*)fmm_d::potential_only, enzyme_dup, x.data(), dx.data(), enzyme_const, &F);
    __enzyme_fwddiff<void>((void*)fmm_d::accel_only, enzyme_dup, x.data(), dx.data(), enzyme_const, &F,
                           enzyme_dup, a0.data(), da_dxi.data());
    dWS_all = __enzyme_fwddiff<double>((void*)fmm_d::ws_functional, enzyme_dup, x.data(), dx.data(),
                                       enzyme_const, &F, enzyme_const, -1);
    dWS_sf  = __enzyme_fwddiff<double>((void*)fmm_d::ws_functional, enzyme_dup, x.data(), dx.data(),
                                       enzyme_const, &F, enzyme_const, slow_count);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
int main(int argc, char** argv) {
    const char* cfg = (argc > 1) ? argv[1] : "clean";
    if (!std::getenv("COFACTOR_BARS") || !load_bars(std::getenv("COFACTOR_BARS"), cfg)) return 4;

    // (a) Solid-harmonic lowering operator grad_conjY across degrees 1 <= n <= 10, -n <= m <= n
    {
        const double pts[3][3] = {{0.31, -0.47, 0.23}, {-0.62, 0.19, -0.55}, {0.08, 0.71, 0.12}};
        for (int pi = 0; pi < 3; pi++) {
            fmm_d::kc Y[fmm_d::TRI_MAX];
            fmm_d::reg_pos(pts[pi][0], pts[pi][1], pts[pi][2], 10, Y);
            for (int n = 1; n <= 10; n++) {
                for (int m = -n; m <= n; m++) {
                    fmm_d::kc dx, dy, dz;
                    fmm_d::grad_conjY(Y, n, m, dx, dy, dz);
                    double dre[3], dim[3];
                    ad_grad_conjY(pts[pi], n, m, dre, dim);
                    const double code6[6] = {dx.real(), dy.real(), dz.real(), dx.imag(), dy.imag(), dz.imag()};
                    const double ad6[6]   = {dre[0], dre[1], dre[2], dim[0], dim[1], dim[2]};
                    char where[64];
                    std::snprintf(where, sizeof(where), "pt=%d n=%d m=%d", pi, n, m);
                    rec("(a) solid-harmonic lowering: grad_conjY == d conj(Y_n^m)/dy (AD)", relerr(code6, ad6, 6), where);
                }
            }
        }
    }

    // (b) Pass-1 L_c Hessian contraction (verbatim ext_grad_diag.inc) vs AD of L2P + Laplace trace == 0
    {
        const int p = 8, NR = (p + 1) * (p + 1);
        std::vector<double> Lc_vec(NR);
        for (int i = 0; i < NR; i++) Lc_vec[i] = 0.17 * std::sin(1.3 * (i + 1)) - 0.09 * std::cos(0.7 * (i + 2));
        const double y[3] = {0.27, -0.34, 0.19}, a_in[3] = {1.3, -0.8, 0.55}, G = 1.15, wk = 1.0;
        double J[3][3];
        ad_jacobian_l2p(y, Lc_vec.data(), p, G, J);
        const double tr_err = std::fabs(J[0][0] + J[1][1] + J[2][2]) / (std::fabs(J[0][0]) + std::fabs(J[1][1]) + std::fabs(J[2][2]));
        const double ref_g[3] = {
            J[0][0] * a_in[0] + J[0][1] * a_in[1] + J[0][2] * a_in[2],
            J[1][0] * a_in[0] + J[1][1] * a_in[1] + J[1][2] * a_in[2],
            J[2][0] * a_in[0] + J[2][1] * a_in[1] + J[2][2] * a_in[2],
        };
        fmm_d::kc Y[fmm_d::TRI_MAX];
        fmm_d::reg_pos(y[0], y[1], y[2], p - 2, Y);
        const double* Lc = Lc_vec.data();
        const double akx = a_in[0], aky = a_in[1], akz = a_in[2];
        double gx_buf[1] = {0}, gy_buf[1] = {0}, gz_buf[1] = {0};
        fmm_d::Vec1D gx{gx_buf}, gy{gy_buf}, gz{gz_buf};
        const int k = 0;
        {
            using kc = fmm_d::kc;
            using fmm_d::getR;
            using fmm_d::getY;
#include "ext_grad_diag.inc"
        }
        const double code_g[3] = {gx_buf[0], gy_buf[0], gz_buf[0]};
        rec("(b) Pass-1 L_c Hessian contraction: fmm_grad_diag == (da_L2P/dy)^T a and tr(H) == 0 (AD)",
            std::fmax(relerr(code_g, ref_g, 3), tr_err), "p=8 random L_c");
    }

    // (c) Near-field cubic spline (both inner branches u < 0.5, 0.5 <= u < 1, and outer u >= 1) + Newtonian kernel_gk
    {
        const double h = 0.20;
        const double us[7] = {0.12, 0.37, 0.49, 0.51, 0.78, 0.99, 1.35};
        for (int ktype : {0, 2}) {
            for (double u : us) {
                const double r = u * h, r2 = r * r;
                double g_code = 0.0, k_code = 0.0, dw_dr = 0.0, dg_dr = 0.0;
                fmm_d::kernel_gk(r2, ktype, h, g_code, k_code);
                const double g_only = fmm_d::kernel_g(r2, ktype, h);
                ad_softening_dr(r, ktype, h, dw_dr, dg_dr);
                const double g_ad = -dw_dr / r, k_ad = dg_dr / r;
                const double code2[3] = {g_only, g_code, k_code};
                const double ad2[3]   = {g_ad,   g_ad,   k_ad};
                char where[64];
                std::snprintf(where, sizeof(where), "ktype=%d u=%.2f", ktype, u);
                rec("(c) near-field spline & Newtonian kernel: kernel_g == -dw/dr/r and kernel_gk == g'(r)/r (AD)",
                    relerr(code2, ad2, 3), where);
            }
        }
    }

    // (d)-(g) Full 2-level FMM tree (M2M + rotated M2L + L2L + L2P + spline & sid-excluded P2P) across orders p = 3, 5
    for (int p : {3, 5}) {
        TreeFixture F = make_fixture(p);
        std::vector<double> x = make_positions(F);
        const int N = F.N, slow_count = N / 2;
        std::vector<double> a_code(3 * N), g_all(3 * N), g_sf(3 * N);
        double U0 = 0.0;
        fmm_d::eval_pass1_and_pot(x.data(), F, a_code.data(), &U0);
        fmm_d::eval_pass2_grad(x.data(), F, -1, a_code.data(), g_all.data());
        fmm_d::eval_pass2_grad(x.data(), F, slow_count, a_code.data(), g_sf.data());

        bool fin = std::isfinite(U0);
        for (int q = 0; q < 3 * N; q++) fin = fin && std::isfinite(a_code[q]) && std::isfinite(g_all[q]) && std::isfinite(g_sf[q]);
        char wtag[64];
        std::snprintf(wtag, sizeof(wtag), "p=%d N=%d", p, N);
        rec("0 finite primal FMM force and Rantala gradient", fin ? 0.0 : NAN, wtag);

        std::vector<double> F_code(3 * N), F_ad(3 * N), g_all_ad(3 * N), g_sf_ad(3 * N);
        std::vector<double> J_force(3 * N * 3 * N, 0.0);  // J_force[row, col] = m_i da_{i,c1}/dx_{j,c2}
        for (int col = 0; col < 3 * N; col++) {
            double dU = 0.0, dWS_all = 0.0, dWS_sf = 0.0;
            std::vector<double> da;
            ad_fmm_directional(x, col, F, dU, da, dWS_all, dWS_sf, slow_count);
            const int i = col / 3;
            F_code[col]   = F.m[i] * a_code[col];
            F_ad[col]     = -dU;
            g_all_ad[col] = dWS_all / F.m[i];
            g_sf_ad[col]  = dWS_sf / F.m[i];
            for (int row = 0; row < 3 * N; row++) J_force[row * (3 * N) + col] = F.m[row / 3] * da[row];
        }

        // Check both F_i == -dU_FMM/dx_i AND zero curl (symmetric force Jacobian J_force == J_force^T)
        std::vector<double> J_force_T(3 * N * 3 * N);
        for (int r = 0; r < 3 * N; r++)
            for (int c = 0; c < 3 * N; c++) J_force_T[r * (3 * N) + c] = J_force[c * (3 * N) + r];
        const double err_pot  = relerr(F_code.data(), F_ad.data(), 3 * N);
        const double err_curl = relerr(J_force.data(), J_force_T.data(), 9 * N * N);
        rec("(d) conservative FMM force: F_i == -d U_FMM/dx_i and curl m_i da_i/dx_j - m_j da_j/dx_i == 0 (AD)",
            std::fmax(err_pot, err_curl), wtag);

        rec("(e) Rantala (2021) FSI gradient (full S): g_i == (1/m_i) d/dx_i (1/2 sum m_j |a_j|^2) (AD)",
            relerr(g_all.data(), g_all_ad.data(), 3 * N), wtag);

        rec("(f) Rantala (2021) Slow-Fast HHS-FSI gradient (S subset): g_i == (1/m_i) d W_S/dx_i (AD)",
            relerr(g_sf.data(), g_sf_ad.data(), 3 * N), wtag);

        // (g) Momentum & translation invariance
        double P[3] = {0, 0, 0}, Pa = 0, G1[3] = {0, 0, 0}, G1a = 0, G2[3] = {0, 0, 0}, G2a = 0;
        for (int i = 0; i < N; i++) {
            for (int c = 0; c < 3; c++) {
                P[c]  += F.m[i] * a_code[3 * i + c];
                G1[c] += F.m[i] * g_all[3 * i + c];
                G2[c] += F.m[i] * g_sf[3 * i + c];
            }
            Pa  += F.m[i] * std::hypot(a_code[3 * i], std::hypot(a_code[3 * i + 1], a_code[3 * i + 2]));
            G1a += F.m[i] * std::hypot(g_all[3 * i],  std::hypot(g_all[3 * i + 1],  g_all[3 * i + 2]));
            G2a += F.m[i] * std::hypot(g_sf[3 * i],   std::hypot(g_sf[3 * i + 1],   g_sf[3 * i + 2]));
        }
        const double dP  = std::hypot(P[0],  std::hypot(P[1],  P[2]))  / Pa;
        const double dG1 = std::hypot(G1[0], std::hypot(G1[1], G1[2])) / G1a;
        const double dG2 = std::hypot(G2[0], std::hypot(G2[1], G2[2])) / G2a;
        rec("(g) momentum & translation invariance: sum m_i a_i == 0 and sum m_i g_i == 0",
            std::fmax(dP, std::fmax(dG1, dG2)), wtag);

        // (h) Full 6N x 6N phase-space symplecticity DPhi^T J_m DPhi == J_m (Theorem 4.1 + 4.2 of docs/FMM_FSI_MATH.md)
        {
            const int D = 6 * N;
            const double dt = 0.02;  // physical step (< t_dyn of r~0.08 pairs): exposes Chin (2005) O(dt^5) defect ~1e-5 vs ~1e-15!
            std::vector<double> z0(D, 0.0);
            for (int q = 0; q < 3 * N; q++) {
                z0[q]         = x[q];
                z0[3 * N + q] = 0.15 * std::sin(0.9 * (q + 1));
            }
            std::vector<double> Mjac(D * D, 0.0);
            for (int col = 0; col < D; col++) {
#ifdef COFACTOR_DUAL_AD
                std::vector<Dual> zd0(D), zd1(D);
                for (int q = 0; q < D; q++) zd0[q] = Dual(z0[q], q == col ? 1.0 : 0.0);
                fmm_ad::fsi_step_6n_ad(zd0.data(), dt, F, zd1.data());
                for (int row = 0; row < D; row++) Mjac[row * D + col] = zd1[row].d;
#else
                std::vector<double> dz0(D, 0.0), z1(D, 0.0), dz1(D, 0.0);
                dz0[col] = 1.0;
                __enzyme_fwddiff<void>((void*)fmm_d::fsi_step_6n, enzyme_dup, z0.data(), dz0.data(),
                                       enzyme_const, dt, enzyme_const, &F, enzyme_dup, z1.data(), dz1.data());
                for (int row = 0; row < D; row++) Mjac[row * D + col] = dz1[row];
#endif
            }
            std::vector<double> Jm(D * D, 0.0), MtJM(D * D, 0.0);
            for (int q = 0; q < 3 * N; q++) {
                const double mq = F.m[q / 3];
                Jm[q * D + (3 * N + q)]         =  mq;
                Jm[(3 * N + q) * D + q]         = -mq;
            }
            // (M^T J_m M)_{ij} = sum_{u < 3N} m_u (M_{u,i} M_{3N+u,j} - M_{3N+u,i} M_{u,j})
            for (int i = 0; i < D; i++) {
                for (int j = 0; j < D; j++) {
                    double acc = 0.0;
                    for (int u = 0; u < 3 * N; u++) {
                        const double mu = F.m[u / 3];
                        acc += mu * (Mjac[u * D + i] * Mjac[(3 * N + u) * D + j] -
                                     Mjac[(3 * N + u) * D + i] * Mjac[u * D + j]);
                    }
                    MtJM[i * D + j] = acc;
                }
            }
            rec("(h) symplectic 6N x 6N FMM-FSI map: DPhi^T J_m DPhi == J_m (AD)",
                relerr(MtJM.data(), Jm.data(), D * D), wtag);
        }
    }

    return cofactor_report(cfg);
}
