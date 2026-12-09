#pragma once
// Solid-harmonic basis recurrences, lowering gradients, near-field softening derivatives,
// sparse Wigner +-90-deg x-rotation CSR builders, and Haar SO(3) frame sampling for src/gravity/fmm.cpp.

#include "constants.h"
#include <Kokkos_Complex.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <string>
#include <vector>

namespace fmm_detail {

using kc = Kokkos::complex<double>;
constexpr int PMAX = 20;
constexpr int TRI_MAX = (PMAX + 1) * (PMAX + 2) / 2;
constexpr int MORTON_BITS = 21;

KOKKOS_INLINE_FUNCTION int tri(int n, int m) { return n * (n + 1) / 2 + m; }

// Compile-time reciprocals 1/(2m) and 1/((n+m)(n-m)) for reg_pos (replaces FP64 divisions with multiplies).
struct InvRegTable {
    double inv_2m[PMAX + 1];
    double inv_nm[TRI_MAX];
    constexpr InvRegTable() : inv_2m{}, inv_nm{} {
        inv_2m[0] = 0.0;
        for (int m = 1; m <= PMAX; m++) inv_2m[m] = 1.0 / (2.0 * m);
        for (int m = 0; m <= PMAX; m++)
            for (int n = m + 2; n <= PMAX; n++)
                inv_nm[n * (n + 1) / 2 + m] = 1.0 / ((double)(n + m) * (n - m));
    }
};
inline constexpr InvRegTable kInvRegHost{};
#if defined(__CUDACC__) || defined(__HIPCC__)
static __device__ __constant__ constexpr InvRegTable kInvRegDev{};
#endif

KOKKOS_INLINE_FUNCTION double inv_2m(int m) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return kInvRegDev.inv_2m[m];
#else
    return kInvRegHost.inv_2m[m];
#endif
}

KOKKOS_INLINE_FUNCTION double inv_nm(int idx) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return kInvRegDev.inv_nm[idx];
#else
    return kInvRegHost.inv_nm[idx];
#endif
}

// Regular solid harmonics, m >= 0 only (Cartesian recurrences, fmm-fsi-lean/tools/fmm/harmonics.h)
KOKKOS_INLINE_FUNCTION void reg_pos(double x, double y, double z, int p, kc* Y) {
    const double r2 = x * x + y * y + z * z;
    const kc w(x, y);
    Y[0] = 1.0;
    for (int m = 1; m <= p; m++) Y[tri(m, m)] = Y[tri(m - 1, m - 1)] * w * inv_2m(m);
    for (int m = 0; m < p; m++) Y[tri(m + 1, m)] = z * Y[tri(m, m)];
    for (int m = 0; m <= p; m++)
        for (int n = m + 2; n <= p; n++) {
            const int idx = tri(n, m);
            Y[idx] = ((2.0 * n - 1.0) * z * Y[tri(n - 1, m)] - r2 * Y[tri(n - 2, m)]) * inv_nm(idx);
        }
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

// Half-range (l = 0..kk) real L2P gradient contraction: exact Hermitian pairing T(k,-l) = conj(T(k,l))
// cuts FLOPs and Y/L loads in half compared to summing l = -kk..+kk.
KOKKOS_INLINE_FUNCTION void l2p_grad_eval(const double* __restrict__ Lc, const kc* __restrict__ Y, int p,
                                          double& out_fx, double& out_fy, double& out_fz) {
    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int kk = 1; kk <= p; kk++) {
        const double* vn = Lc + kk * kk;
        const int row_prev = (kk - 1) * kk / 2;
        // l = 0: Lk = (vn[0], 0), dxY = -Re(Y_{k-1}^1), dyY = -Im(Y_{k-1}^1), dzY = Re(Y_{k-1}^0)
        const double a0 = vn[0];
        fz += a0 * Y[row_prev].real();
        if (kk >= 2) {
            const kc y1 = Y[row_prev + 1];
            fx -= a0 * y1.real();
            fy -= a0 * y1.imag();
        }
        // l = 1..kk: combine +l and -l -> 2 * Re(Lk * grad(conj(Y_k^l)))
        for (int l = 1; l <= kk; l++) {
            const double ar = vn[2 * l - 1], ai = vn[2 * l];
            const kc ym = Y[row_prev + (l - 1)];
            const kc yp = (l + 1 <= kk - 1) ? Y[row_prev + (l + 1)] : kc(0.0, 0.0);
            const double ymr = ym.real(), ymi = ym.imag();
            const double ypr = yp.real(), ypi = yp.imag();
            fx += ar * (ymr - ypr) + ai * (ymi - ypi);
            fy += ai * (ymr + ypr) - ar * (ymi + ypi);
            if (l <= kk - 1) {
                const kc y0 = Y[row_prev + l];
                fz += 2.0 * (ar * y0.real() + ai * y0.imag());
            }
        }
    }
    out_fx = fx; out_fy = fy; out_fz = fz;
}

// Half-range (l = 0..kk) real L2P Hessian contraction: exact Hermitian pairing + Laplace trace (hyy = -hxx - hzz).
KOKKOS_INLINE_FUNCTION void l2p_hess_eval(const double* __restrict__ Lc, const kc* __restrict__ Y, int p,
                                          double& hxx, double& hxy, double& hxz,
                                          double& hyy, double& hyz, double& hzz) {
    double xx = 0.0, xy = 0.0, xz = 0.0, yz = 0.0, zz = 0.0;
    for (int kk = 2; kk <= p; kk++) {
        const double* vn = Lc + kk * kk;
        const int n2 = kk - 2;
        const int row2 = n2 * (n2 + 1) / 2;
        // l = 0: Lk = (vn[0], 0); ym1 = -Y(n2,1), yp1 = conj(Y(n2,1)), ym2 = +Y(n2,2), yp2 = conj(Y(n2,2))
        {
            const double a0 = vn[0];
            const double y0r = Y[row2].real();
            zz += a0 * y0r;
            double y2r = 0.0;
            if (n2 >= 2) y2r = Y[row2 + 2].real();
            xx += a0 * 0.5 * (y2r - y0r);
            if (n2 >= 2) xy += a0 * 0.5 * Y[row2 + 2].imag();
            if (n2 >= 1) {
                const kc y1 = Y[row2 + 1];
                xz -= a0 * y1.real();
                yz -= a0 * y1.imag();
            }
        }
        // l = 1..kk: weight 2.0 for +-l pair
        for (int l = 1; l <= kk; l++) {
            const double ar = vn[2 * l - 1], ai = vn[2 * l];
            const kc y0  = (l <= n2) ? Kokkos::conj(Y[row2 + l]) : kc(0.0, 0.0);
            const kc ym1 = (l - 1 <= n2) ? Kokkos::conj(Y[row2 + (l - 1)]) : kc(0.0, 0.0);
            const kc yp1 = (l + 1 <= n2) ? Kokkos::conj(Y[row2 + (l + 1)]) : kc(0.0, 0.0);
            const kc ym2 = Kokkos::conj(getY(Y, n2, l - 2));
            const kc yp2 = (l + 2 <= n2) ? Kokkos::conj(Y[row2 + (l + 2)]) : kc(0.0, 0.0);
            const double t_xx_r = 0.5 * (ym2.real() - 2.0 * y0.real() + yp2.real());
            const double t_xx_i = 0.5 * (ym2.imag() - 2.0 * y0.imag() + yp2.imag());
            xx += ar * t_xx_r - ai * t_xx_i;
            zz += 2.0 * (ar * y0.real() - ai * y0.imag());
            const double d2r = ym2.real() - yp2.real(), d2i = ym2.imag() - yp2.imag();
            xy += 0.5 * (ar * d2i + ai * d2r);
            const double d1r = ym1.real() - yp1.real(), d1i = ym1.imag() - yp1.imag();
            xz += ar * d1r - ai * d1i;
            const double s1r = ym1.real() + yp1.real(), s1i = ym1.imag() + yp1.imag();
            yz += ar * s1i + ai * s1r;
        }
    }
    hxx = xx; hxy = xy; hxz = xz; hyy = -(xx + zz); hyz = yz; hzz = zz;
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
// Host: rotation matrices of the +-90 degree x rotations, in real form, sparse (fmm-fsi-lean/tools/fmm/harmonics.h)
using sc = std::complex<double>;
inline int hidx(int n, int m) { return n * n + n + m; }
inline void regular_host(const double x[3], int p, std::vector<sc>& Y) {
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
inline std::vector<sc> rotation_x(int n, double ang) {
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
inline HostCSR real_map(int p, const std::vector<std::vector<sc>>& S, bool transpose) {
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

struct DevCSR {
    Kokkos::View<int*> ptr, col;
    Kokkos::View<double*> val;
};
inline DevCSR to_dev(const HostCSR& h, const char* name) {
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

struct RotatedFrame {
    double Q[3][3];
    double box_scale = 1.0;
    double box_shift[3] = {0.0, 0.0, 0.0};
};

inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
inline double u01(uint64_t& s) { return (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0); }

// Shoemake (1992) uniform Haar random rotation on SO(3) + octave root-box scale & origin shift
inline RotatedFrame sample_rotated_frame(uint64_t& s) {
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

}  // namespace fmm_detail
