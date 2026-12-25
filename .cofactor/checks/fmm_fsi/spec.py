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
        "src/gravity/fmm_harmonics.h",
        "constexpr int PMAX = 20;",
        "KOKKOS_INLINE_FUNCTION uint64_t spread3",
        include_stop=False,
    )
    X.block(
        "ext_rot_host.h",
        "src/gravity/fmm_harmonics.h",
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
        start_after="reg_pos(cz(ch, 0) - cz(c, 0), cz(ch, 1) - cz(c, 1), cz(ch, 2) - cz(c, 2), p, Y);",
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
        start_after="reg_pos(cz(c, 0) - cz(pa, 0), cz(c, 1) - cz(pa, 1), cz(c, 2) - cz(pa, 2), p, Y);",
        suffix="}\n",
    )
    X.block(
        "ext_l2p_pot.inc",
        "src/gravity/fmm.cpp",
        "// Pass-1 L2P solid-harmonic potential contraction",
        "// end_ext_l2p_pot",
        include_stop=False,
    )
    X.block(
        "ext_l2p_body.inc",
        "src/gravity/fmm.cpp",
        "// Pass-1 L2P half-range real solid-harmonic gradient contraction",
        "// end_ext_l2p_body",
        include_stop=False,
    )
    X.block(
        "ext_grad_diag.inc",
        "src/gravity/fmm.cpp",
        "double hxx, hxy, hxz, hyy, hyz, hzz;",
        "gz(k) = fac * (hxz * akx + hyz * aky + hzz * akz);",
        include_stop=True,
        start_after='Kokkos::parallel_for("fmm_grad_diag"',
    )
    X.block(
        "ext_grad_p2p.inc",
        "src/gravity/fmm_p2p.h",
        "const bool w = (j != i) && (!cross_mode || (sgrp(j) != gi))",
        "bz += mj * (g * daz + kv * rda * dz);",
        include_stop=True,
        start_after="// fmm_grad_p2p_pair_body",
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
