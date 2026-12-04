"""Extract verbatim softening, solid-harmonic, M2M/M2L/L2L/L2P, and Rantala-FSI gradient blocks from RUMI++."""
import sys
import extract


def spec(X, B):
    X.block(
        "ext_softening.h",
        "src/core/constants.h",
        "KOKKOS_INLINE_FUNCTION double spline_g_inner(double u)",
        "// Kahan (compensated) summation",
        include_stop=False,
    )
    X.block(
        "ext_harmonics.h",
        "src/gravity/fmm.cpp",
        "constexpr int PMAX = 20;",
        "KOKKOS_INLINE_FUNCTION uint64_t spread3",
        include_stop=False,
    )
    X.block(
        "ext_rot_host.h",
        "src/gravity/fmm.cpp",
        "using sc = std::complex<double>;",
        "struct DevCSR {",
        include_stop=False,
    )
    X.block(
        "ext_m2m_body.inc",
        "src/gravity/fmm.cpp",
        "const double* Mc = &M(ch, 0);",
        "addR(Mp, nn, mm, v);",
        include_stop=True,
        start_after='Kokkos::parallel_for("fmm_m2m"',
        suffix="}\n",
    )
    X.block(
        "ext_m2l_ztrans.inc",
        "src/gravity/fmm.cpp",
        "// translation along z into B",
        "// back rotation of the local expansion",
        include_stop=False,
        cut_last="t.team_barrier();",
    )
    X.block(
        "ext_l2l_body.inc",
        "src/gravity/fmm.cpp",
        "for (int qn = 0; qn <= p; qn++)",
        "addR(Lc, qn, r, v);",
        include_stop=True,
        start_after='Kokkos::parallel_for("fmm_l2l"',
        suffix="}\n",
    )
    X.block(
        "ext_l2p_body.inc",
        "src/gravity/fmm.cpp",
        "kc fx(0.0), fy(0.0), fz(0.0);",
        "const int i = i0 + perm(k);",
        include_stop=False,
        start_after='Kokkos::parallel_for("fmm_dip_l2p"',
    )
    X.block(
        "ext_grad_diag.inc",
        "src/gravity/fmm.cpp",
        "double hxx = 0.0, hxy = 0.0, hxz = 0.0",
        "gz(k) = fac * (hxz * akx + hyz * aky + hzz * akz);",
        include_stop=True,
        start_after='Kokkos::parallel_for("fmm_grad_diag"',
    )
    X.block(
        "ext_grad_p2p.inc",
        "src/gravity/fmm.cpp",
        "const bool w = (j != i)",
        "bz += mj * (g * daz + kv * rda * dz);",
        include_stop=True,
        start_after='Kokkos::parallel_for("fmm_grad_p2p"',
    )
    X.block(
        "ext_dip_p2m.inc",
        "src/gravity/fmm.cpp",
        "const double d0 = wk * sm(k) * sax(k)",
        "addR(Mc, nn, mm, d0 * dxY + d1 * dyY + d2 * dzY);",
        include_stop=True,
        start_after='Kokkos::parallel_for("fmm_dip_p2m"',
        suffix="}\n",
    )


if __name__ == "__main__":
    extract.run(spec, sys.argv)
