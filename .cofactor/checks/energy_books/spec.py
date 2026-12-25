"""Extract verbatim energy/momentum/angular-momentum bookkeeping blocks across all 7 EnergyBookkeeping sinks in RUMI++."""

import sys
import extract


def spec(X, B):
    # 1. Core EnergyBookkeeping struct (total_sink() + sink_PL)
    X.block(
        "ext_energy_struct.h",
        "src/io/diagnostics.h",
        "struct EnergyBookkeeping {",
        "extern EnergyBookkeeping g_energy_books;",
        include_stop=False,
    )

    # 2. Direct merger booking (E_merge, P_sink, L_sink + HostSubtree external particles)
    X.block(
        "ext_execute_merger.inc",
        "src/collisional/mergers.cpp",
        "auto dist = [&](int k, double px, double py, double pz) {",
        "books.sink_PL(m_rem, rc, u, -1.0);",
        include_stop=True,
        start_after="void execute_merger(",
        suffix="    }\n",
    )

    # 3. Subsystem collision finalization (dE_int, dU_ext, m_rem != M, recoil kick + HostSubtree external particles)
    X.block(
        "ext_subsys_coll_step123.inc",
        "src/collisional/mergers.cpp",
        "const double M = c.m_keep + c.m_gone;",
        "// 4. Remnant physics at the remnant's final state",
        include_stop=False,
        start_after="void finalize_subsystem_collision(",
    )
    X.block(
        "ext_subsys_coll_step4.inc",
        "src/collisional/mergers.cpp",
        "const double u[3] = {vr[0] + kick[0], vr[1] + kick[1], vr[2] + kick[2]};",
        "books.sink_PL(m_rem, xr, u, -1.0);",
        include_stop=True,
        start_after="void finalize_subsystem_collision(",
    )

    # 4. Escaper removal booking (E_escape, P_sink, L_sink)
    X.block(
        "ext_remove_escapers.inc",
        "src/collisional/mergers.cpp",
        "double KE_esc = 0.5 * h_m(i) *",
        "books.sink_PL(h_m(i), ri, vi);",
        include_stop=True,
        start_after="int remove_escapers(",
        suffix="        }\n",
    )

    # 5. Subsystem advance: SDAR (E_sd), LogH-PN & MSTAR-PN (E_pn + coll_J + sd_J), secular binary & triple (E_gw)
    X.block(
        "ext_subsys_esd.inc",
        "src/integrator/subsystem_advance.cpp",
        "for (int si = 0; si < n_sub; si++) g_energy_books.E_sd -= sd_J[si];",
        "const bool pn_on =",
        include_stop=False,
    )
    X.block(
        "ext_subsys_epn.inc",
        "src/integrator/subsystem_advance.cpp",
        "double E_pre = 0.0, E_post = 0.0;",
        "for (int si = 0; si < n_sub; si++)",
        include_stop=False,
        cut_last="                } else {\n",
        suffix="                }\n",
    )
    X.block(
        "ext_secular_bin_gw.inc",
        "src/integrator/subsystem_advance.cpp",
        "auto e_orb = [&](const double* q1",
        "const double eorb_pre = pn_b ? e_orb(p1, v1, p2, v2) : 0.0;",
        include_stop=True,
    )
    X.block(
        "ext_secular_bin_book.inc",
        "src/integrator/subsystem_advance.cpp",
        "if (pn_b) dE_gw[k] = eorb_pre - e_orb(p1, v1, p2, v2);",
        "// Write back to host mirrors",
        include_stop=False,
    )
    X.block(
        "ext_secular_tri_book.inc",
        "src/integrator/subsystem_advance.cpp",
        "if (st.booked_gw != 0.0) g_energy_books.E_gw += st.booked_gw;",
        "if (led_tri)",
        include_stop=False,
    )

    # 6. Global 1PN field kicks (E_pn, P_sink, L_sink)
    X.block(
        "ext_global_pn1.inc",
        "src/collisional/post_newtonian.cpp",
        "for (int ii = 0; ii < n_compact; ii++) {",
        "// Copy velocities back to device",
        include_stop=False,
        start_after="// Apply velocity kicks; the Newtonian E, P, L they change go to the PN sink",
    )

    # 7. Runtime stellar evolution winds & natal kicks (E_sse, P_sink, L_sink)
    X.block(
        "ext_sse_ke_pl.inc",
        "src/collisional/runtime_sse.cpp",
        "double KE_change = 0.0;",
        "// Copy back to device",
        include_stop=False,
    )
    X.block(
        "ext_sse_du_book.inc",
        "src/collisional/runtime_sse.cpp",
        "const double dU = potential_change(p, touched, dmass, mbar_t, G);",
        "if (sse_check",
        include_stop=False,
    )

    # 8. External galactic tidal field kicks (E_tidal, P_sink, L_sink)
    X.block(
        "ext_tidal_body.inc",
        "src/gravity/tidal_field.cpp",
        "if (!(m(i) > 0.0)) return;",
        "vx(i) = ux + dvx; vy(i) = uy + dvy; vz(i) = uz + dvz;",
        include_stop=True,
    )
    X.block(
        "ext_tidal_book.inc",
        "src/gravity/tidal_field.cpp",
        "books.E_tidal -= dE;",
        "for (int k = 0; k < 3; k++) g_tidal.V[k]",
        include_stop=False,
    )


if __name__ == "__main__":
    extract.run(spec, sys.argv)
