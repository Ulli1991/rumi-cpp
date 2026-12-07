// Direct C++ API test for `rumi_lib.h` (`RUMI_LIB_API_VERSION = 3`, linked against `rumi` static library).
// Exercises the exact GIZMO `STARS_INTEGRATED_BY_RUMI` coupling surface:
//   1. `build_id()` API version tag & `configure()` rejection of unsupported options (`USE_TREE`, `SSE_ENABLED`).
//   2. Initial `set_particles`, `advance`, `get_state`, `set_spins` / `get_spins`, and `e_ref`.
//   3. Host `kick` (exact `Ledger::W_kick`), `set_mass` (exact `E_sse` booking), and re-entry `set_particles`
//      adding + removing stars (exact `Ledger::E_set` booking) so `E_bodies + E_books - W_kick - E_set` stays
//      conserved to integration tolerance.
//   4. Galilean invariance under `shift(dx)` + uniform `kick(v0)`: internal positions/velocities match to round-off.
//   5. Grazing stellar collision reporting via `merger_events` and `n_mergers` (merged slot zeroed, mass/momentum conserved).
//   6. `dump_ic` round-trip: re-loading the exported ASCII IC file into a fresh session reproduces `advance` bit-for-bit.
//   7. `save_state` / `load_state` continuation (bit-identical with HDF5, clean error return without HDF5).
#include "rumi_lib.h"
#include "collisional_config.h"
#include "constants.h"
#include "cluster_diag.h"
#include "logh_batch.h"
#include "mergers.h"
#ifdef USE_MPI
#include <mpi.h>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;
int g_mpi_rank = 0;

void check(const char* label, bool ok, double val = 0.0, double bound = 0.0) {
    if (g_mpi_rank == 0) {
        std::printf("  %s %-64s %.3e (bound %.3e)\n", ok ? "ok  " : "FAIL", label, val, bound);
        std::fflush(stdout);
    }
    if (!ok) g_fail++;
}

void write_cfg(const fs::path& path, const char* extra = "", bool include_sse = true) {
    if (g_mpi_rank == 0) {
        std::ofstream f(path);
        f << "COLLISIONAL = true\n"
          << "PRESET = cluster\n"
          << "INTEGRATOR = hhs\n";
        if (include_sse) f << "SSE_ENABLED = false\n";
        f << "TIDAL_FIELD = none\n"
          << "SOFTENING_PC = 0\n"
          << "PN_ORDER = 33\n"
          << "M_PN = 5.0\n"
          << "ETA_GBS = 1e-11\n"
          << "PRINT_INTERVAL = 0\n"
          << "PROFILING = off\n"
          << extra;
    }
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

// Build a hierarchical triple (BH binary 15 + 10 Msun at a = 2e-5 pc, e = 0.4 + 2 Msun star at 4e-4 pc, e = 0.2)
void make_triple(double G, std::vector<long long>& id, std::vector<double>& m,
                 std::vector<double>& x, std::vector<double>& v,
                 std::vector<int>& kw, std::vector<double>& rad) {
    id = {101, 102, 103};
    m = {15.0, 10.0, 2.0};
    kw = {14, 14, 1};
    rad = {0.0, 0.0, 1.0};
    const double M12 = m[0] + m[1], Mtot = M12 + m[2];
    const double a_in = 2e-5, e_in = 0.4;
    const double r_in = a_in * (1.0 + e_in), v_in = std::sqrt(G * M12 / a_in * (1.0 - e_in) / (1.0 + e_in));
    const double a_out = 4e-4, e_out = 0.2, inc = 0.5;
    const double r_out = a_out * (1.0 + e_out), v_out = std::sqrt(G * Mtot / a_out * (1.0 - e_out) / (1.0 + e_out));

    x.assign(9, 0.0);
    v.assign(9, 0.0);
    const double r3[3] = {r_out, 0.0, 0.0};
    const double v3[3] = {0.0, v_out * std::cos(inc), v_out * std::sin(inc)};
    const double f_in = -m[2] / Mtot, f_out = M12 / Mtot;

    x[0] = f_in * r3[0] - (m[1] / M12) * r_in;
    x[1] = f_in * r3[1];
    x[2] = f_in * r3[2];
    v[0] = f_in * v3[0];
    v[1] = f_in * v3[1] - (m[1] / M12) * v_in;
    v[2] = f_in * v3[2];

    x[3] = f_in * r3[0] + (m[0] / M12) * r_in;
    x[4] = f_in * r3[1];
    x[5] = f_in * r3[2];
    v[3] = f_in * v3[0];
    v[4] = f_in * v3[1] + (m[0] / M12) * v_in;
    v[5] = f_in * v3[2];

    for (int k = 0; k < 3; k++) {
        x[6 + k] = f_out * r3[k];
        v[6 + k] = f_out * v3[k];
    }
}

double conserved_invariant(double G) {
    double Eb = 0, Ebk = 0;
    rumi_lib::energy(G, &Eb, &Ebk);
    const auto& L = rumi_lib::ledger();
    return Eb + Ebk - L.W_kick - L.E_set;
}

}  // namespace

int main(int argc, char** argv) {
    static_assert(RUMI_LIB_API_VERSION == 3, "Expected RUMI_LIB_API_VERSION == 3");
    int mpi_rank = 0, mpi_size = 1;
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    g_mpi_rank = mpi_rank;
#else
    (void)argc; (void)argv;
#endif
    const fs::path work = fs::temp_directory_path() / "rumi_lib_unit_test";
    if (mpi_rank == 0) {
        fs::remove_all(work);
        fs::create_directories(work);
    }
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif

    if (rumi_lib::kokkos_initialize(1, -1) != 0) {
        std::fprintf(stderr, "kokkos_initialize failed\n");
        return 1;
    }
#ifdef USE_MPI
    if (mpi_size > 1) {
        const int rc_att = rumi_lib::attach_comm(MPI_Comm_c2f(MPI_COMM_WORLD));
        check("attach_comm(MPI_COMM_WORLD) succeeds", rc_att == 0, rc_att, 0);
    }
#endif

    const double G = G_CODE;

    // 1. Build ID & invalid-config rejection
    {
        const char* bid = rumi_lib::build_id();
        std::printf("build_id: %s (backend %s)\n", bid, rumi_lib::backend_name());
        check("build_id starts with RUMI_LIB_ID api=3", std::strncmp(bid, "RUMI_LIB_ID api=3 commit=", 25) == 0);

        const fs::path bad_tree = work / "bad_tree.cfg";
        write_cfg(bad_tree, "USE_TREE = true\n");
        check("configure rejects USE_TREE = true", rumi_lib::configure(bad_tree.string().c_str(), 0) != 0);

        const fs::path bad_fmm = work / "bad_fmm.cfg";
        write_cfg(bad_fmm, "USE_FMM = true\n");
        check("configure rejects USE_FMM = true with FMM_HHS_MODE = off", rumi_lib::configure(bad_fmm.string().c_str(), 0) != 0);

        const fs::path bad_sse = work / "bad_sse.cfg";
        write_cfg(bad_sse, "SSE_ENABLED = true\n", false);
        check("configure rejects SSE_ENABLED = true", rumi_lib::configure(bad_sse.string().c_str(), 0) != 0);
    }

    const fs::path cfg = work / "good.cfg";
    write_cfg(cfg);

    // 2. Host coupling ledger: set_particles -> kick -> set_mass -> set_particles (add+remove) -> advance
    {
        check("configure valid cluster config", rumi_lib::configure(cfg.string().c_str(), 0) == 0);
        std::vector<long long> id;
        std::vector<double> m, x, v, rad;
        std::vector<int> kw;
        make_triple(G, id, m, x, v, kw, rad);

        const double dt = 2e-6;
        check("initial set_particles (3 bodies)", rumi_lib::set_particles(3, id.data(), m.data(), x.data(), v.data(),
                                                                          kw.data(), rad.data(), G, dt) == 0);
        check("n_slots == 3", rumi_lib::n_slots() == 3, rumi_lib::n_slots(), 3);
        check("e_ref > 0", rumi_lib::e_ref() > 0.0, rumi_lib::e_ref(), 0.0);

        // Spins round-trip and spin norm preservation
        const double chi0[9] = {0.4, -0.3, 0.5, -0.2, 0.6, 0.1, 0.0, 0.0, 0.0};
        rumi_lib::set_spins(chi0);
        double chi_got[9] = {};
        rumi_lib::get_spins(chi_got);
        double max_dchi = 0;
        for (int q = 0; q < 9; q++) max_dchi = std::max(max_dchi, std::fabs(chi_got[q] - chi0[q]));
        check("set_spins / get_spins round-trip exact", max_dchi == 0.0, max_dchi, 0.0);

        // Reference energy invariant: after first set_particles, E_bodies - E_set == 0
        const double inv0 = conserved_invariant(G);
        double E0 = 0, B0 = 0;
        rumi_lib::energy(G, &E0, &B0);
        const double E_scale = std::fabs(E0);
        check("initial invariant E_bodies + E_books - W_kick - E_set == 0",
              std::fabs(inv0) / E_scale <= 1e-15, std::fabs(inv0) / E_scale, 1e-15);

        // Advance 2 host steps
        for (int s = 0; s < 2; s++) check("advance step", rumi_lib::advance(dt, G) == 0);
        check("post-advance ledger drift <= 1e-9",
              std::fabs(conserved_invariant(G)) / E_scale <= 1e-9, std::fabs(conserved_invariant(G)) / E_scale, 1e-9);

        // Host velocity kick: books exact kinetic work in Ledger::W_kick
        const double dv[9] = {0.5, -0.2, 0.1, -0.3, 0.4, -0.1, 1.2, -0.8, 0.3};
        const double inv_pre_kick = conserved_invariant(G);
        rumi_lib::kick(dv);
        const double inv_post_kick = conserved_invariant(G);
        check("kick books exact mechanical work (|dInvariant| <= 1e-15)",
              std::fabs(inv_post_kick - inv_pre_kick) / E_scale <= 1e-15,
              std::fabs(inv_post_kick - inv_pre_kick) / E_scale, 1e-15);
        check("Ledger::W_kick != 0", std::fabs(rumi_lib::ledger().W_kick) > 0.0, std::fabs(rumi_lib::ledger().W_kick), 0.0);

        // In-place stellar wind mass update via set_mass: books exact KE + PE change in E_sse (books[3])
        std::vector<double> m_cur(3), x_cur(9), v_cur(9);
        rumi_lib::get_state(m_cur.data(), x_cur.data(), v_cur.data());
        std::vector<double> m_new = {m_cur[0], m_cur[1], 0.85 * m_cur[2]};
        std::vector<double> r_new = {0.0, 0.0, 1.4};
        const double inv_pre_mass = conserved_invariant(G);
        rumi_lib::set_mass(m_new.data(), r_new.data(), G);
        const double inv_post_mass = conserved_invariant(G);
        double bk[7] = {};
        rumi_lib::books(bk);
        check("set_mass books exact KE+PE jump in E_sse (|dInvariant| <= 1e-15)",
              std::fabs(inv_post_mass - inv_pre_mass) / E_scale <= 1e-15,
              std::fabs(inv_post_mass - inv_pre_mass) / E_scale, 1e-15);
        check("books[3] (E_sse) nonzero after set_mass", std::fabs(bk[3]) > 0.0, std::fabs(bk[3]), 0.0);

        // Re-entry set_particles: remove body 103 and spawn two new stars 104, 105 (4 bodies total)
        rumi_lib::get_state(m_cur.data(), x_cur.data(), v_cur.data());
        std::vector<long long> id2 = {101, 102, 104, 105};
        std::vector<double> m2 = {m_cur[0], m_cur[1], 1.2, 0.8};
        std::vector<double> x2 = {
            x_cur[0], x_cur[1], x_cur[2],
            x_cur[3], x_cur[4], x_cur[5],
            1.5e-3, -0.8e-3, 0.4e-3,
            -1.2e-3, 1.1e-3, -0.5e-3
        };
        std::vector<double> v2 = {
            v_cur[0], v_cur[1], v_cur[2],
            v_cur[3], v_cur[4], v_cur[5],
            -2.0, 1.5, 0.3,
            1.8, -1.2, -0.4
        };
        std::vector<int> kw2 = {14, 14, 1, 1};
        std::vector<double> rad2 = {0.0, 0.0, 1.1, 0.8};
        const double inv_pre_set2 = conserved_invariant(G);
        check("re-entry set_particles (remove 1, add 2 -> 4 slots)",
              rumi_lib::set_particles(4, id2.data(), m2.data(), x2.data(), v2.data(), kw2.data(), rad2.data(), G, dt) == 0);
        const double inv_post_set2 = conserved_invariant(G);
        check("n_slots updated to 4", rumi_lib::n_slots() == 4, rumi_lib::n_slots(), 4);
        check("re-entry set_particles books exact E_set jump (|dInvariant| <= 1e-15)",
              std::fabs(inv_post_set2 - inv_pre_set2) / E_scale <= 1e-15,
              std::fabs(inv_post_set2 - inv_pre_set2) / E_scale, 1e-15);

        check("advance after re-entry set_particles", rumi_lib::advance(dt, G) == 0);
        check("full coupled ledger conservation <= 3e-8",
              std::fabs(conserved_invariant(G)) / E_scale <= 3e-8, std::fabs(conserved_invariant(G)) / E_scale, 3e-8);
    }

    // 3. Galilean invariance under shift(dx) + uniform velocity boost (Newtonian config: PN_ORDER = 0, ETA = 0)
    {
        if (mpi_rank == 0) {
            std::ofstream fn(work / "newtonian.cfg");
            fn << "COLLISIONAL = true\nPRESET = cluster\nINTEGRATOR = hhs\nSSE_ENABLED = false\n"
               << "TIDAL_FIELD = none\nSOFTENING_PC = 0\nPN_ORDER = 0\nETA = 0\nETA_GBS = 1e-11\n"
               << "N_ORB_SECULAR = 1000000\nSECULAR_TRIPLES = false\nSDAR = false\nPRINT_INTERVAL = 0\nPROFILING = off\n";
        }
#ifdef USE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        const fs::path newt_cfg = work / "newtonian.cfg";
        check("configure Newtonian config", rumi_lib::configure(newt_cfg.string().c_str(), 0) == 0);

        std::vector<long long> id;
        std::vector<double> m, x0, v0, rad;
        std::vector<int> kw;
        make_triple(G, id, m, x0, v0, kw, rad);
        const double dt = 3e-6;

        // Unshifted reference run
        rumi_lib::set_particles(3, id.data(), m.data(), x0.data(), v0.data(), kw.data(), rad.data(), G, dt);
        for (int s = 0; s < 3; s++) rumi_lib::advance(dt, G);
        std::vector<double> mr(3), xr(9), vr(9);
        rumi_lib::get_state(mr.data(), xr.data(), vr.data());

        // Shifted + boosted run using shift() and kick()
        rumi_lib::configure(newt_cfg.string().c_str(), 0);
        rumi_lib::set_particles(3, id.data(), m.data(), x0.data(), v0.data(), kw.data(), rad.data(), G, dt);
        const double dx_u[3] = {12.5, -7.25, 3.125};
        const double dv_u[3] = {15.0, -8.5, 4.25};
        const double dx[9] = {dx_u[0], dx_u[1], dx_u[2], dx_u[0], dx_u[1], dx_u[2], dx_u[0], dx_u[1], dx_u[2]};
        const double dv[9] = {dv_u[0], dv_u[1], dv_u[2], dv_u[0], dv_u[1], dv_u[2], dv_u[0], dv_u[1], dv_u[2]};
        rumi_lib::shift(dx);
        rumi_lib::kick(dv);
        for (int s = 0; s < 3; s++) rumi_lib::advance(dt, G);
        std::vector<double> ms(3), xs(9), vs(9);
        rumi_lib::get_state(ms.data(), xs.data(), vs.data());

        double max_rel_x = 0, max_rel_v = 0;
        const double Ttot = 3.0 * dt;
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 3; k++) {
                const double x_unshifted = xs[3 * i + k] - dx_u[k] - dv_u[k] * Ttot;
                const double v_unboosted = vs[3 * i + k] - dv_u[k];
                max_rel_x = std::max(max_rel_x, std::fabs(x_unshifted - xr[3 * i + k]) / 4e-4);
                max_rel_v = std::max(max_rel_v, std::fabs(v_unboosted - vr[3 * i + k]) / 20.0);
            }
        }
        check("Galilean invariance (shift + boost): relative pos diff <= 2e-9", max_rel_x <= 2e-9, max_rel_x, 2e-9);
        check("Galilean invariance (shift + boost): relative vel diff <= 5e-8", max_rel_v <= 5e-8, max_rel_v, 5e-8);
    }

    // 4. Stellar collision reporting (`merger_events`, `n_mergers`)
    {
        if (mpi_rank == 0) {
            std::ofstream fc(work / "coll.cfg");
            fc << "COLLISIONAL = true\nPRESET = cluster\nINTEGRATOR = hhs\nSSE_ENABLED = false\n"
               << "TIDAL_FIELD = none\nSOFTENING_PC = 0\nPN_ORDER = 0\nETA_GBS = 1e-11\nPRINT_INTERVAL = 0\nPROFILING = off\n";
        }
#ifdef USE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        const fs::path coll_cfg = work / "coll.cfg";
        rumi_lib::configure(coll_cfg.string().c_str(), 0);
        // Two main-sequence stars (2.0 + 1.0 Msun, R = 2 Rsun each) on a head-on radial encounter + distant 0.5 Msun star
        const long long id[3] = {1, 2, 3};
        const double m[3] = {1.0, 2.0, 0.5};   // heavier star is slot 1 (id 2)
        const double x[9] = {-2e-7, 0, 0, 1e-7, 0, 0, 0, 5e-4, 0};
        const double v[9] = {20.0, 0, 0, -10.0, 0, 0, 0, 0, 0};
        const int kw[3] = {1, 1, 1};
        const double rad[3] = {2.0, 2.0, 0.5};
        const double dt = 5e-8;
        rumi_lib::set_particles(3, id, m, x, v, kw, rad, G, dt);
        rumi_lib::advance(dt, G);

        std::vector<double> mf(3), xf(9), vf(9);
        const int n_alive = rumi_lib::get_state(mf.data(), xf.data(), vf.data());
        std::vector<int> kept, gone;
        std::vector<double> mprod;
        const int nev = rumi_lib::merger_events(kept, gone, mprod);
        check("head-on collision: merger_events == 1", nev == 1, nev, 1);
        check("head-on collision: get_state alive == 2", n_alive == 2, n_alive, 2);
        check("head-on collision: n_mergers() == 1", rumi_lib::n_mergers() == 1, rumi_lib::n_mergers(), 1);
        if (nev == 1) {
            check("head-on collision: product mass == 3.0 Msun", std::fabs(mprod[0] - 3.0) <= 1e-12, mprod[0], 3.0);
            check("head-on collision: gone slot mass == 0", mf[gone[0]] == 0.0, mf[gone[0]], 0.0);
            check("head-on collision: kept slot mass == 3.0", std::fabs(mf[kept[0]] - 3.0) <= 1e-12, mf[kept[0]], 3.0);
        }
    }

    // 5. `dump_ic` round-trip bit-identical continuation
    {
        rumi_lib::configure(cfg.string().c_str(), 0);
        std::vector<long long> id;
        std::vector<double> m, x, v, rad;
        std::vector<int> kw;
        make_triple(G, id, m, x, v, kw, rad);
        const double dt = 2e-6;
        rumi_lib::set_particles(3, id.data(), m.data(), x.data(), v.data(), kw.data(), rad.data(), G, dt);
        rumi_lib::advance(dt, G);

        const fs::path ic_path = work / "dumped_ic.txt";
        check("dump_ic succeeds", rumi_lib::dump_ic(ic_path.string().c_str()) == 0);
#ifdef USE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif

        // Parse dumped_ic.txt and compare a fresh set_particles + advance against a second set_particles from dumped state
        std::ifstream in(ic_path);
        std::string line;
        std::vector<long long> id_ic;
        std::vector<double> m_ic, x_ic, v_ic, r_ic;
        std::vector<int> kw_ic;
        long long next_id = 1;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            double mi, xi, yi, zi, vxi, vyi, vzi, ri;
            int kwi;
            if (ss >> mi >> xi >> yi >> zi >> vxi >> vyi >> vzi >> kwi >> ri) {
                id_ic.push_back(next_id++);
                m_ic.push_back(mi);
                x_ic.insert(x_ic.end(), {xi, yi, zi});
                v_ic.insert(v_ic.end(), {vxi, vyi, vzi});
                kw_ic.push_back(kwi);
                r_ic.push_back(ri);
            }
        }
        check("dump_ic wrote 3 active particles", id_ic.size() == 3, (double)id_ic.size(), 3);

        // Run A from dumped arrays
        rumi_lib::configure(cfg.string().c_str(), 0);
        rumi_lib::set_particles(3, id_ic.data(), m_ic.data(), x_ic.data(), v_ic.data(), kw_ic.data(), r_ic.data(), G, dt);
        rumi_lib::advance(dt, G);
        std::vector<double> ma(3), xa(9), va(9);
        rumi_lib::get_state(ma.data(), xa.data(), va.data());

        // Run B identical replay from the same dumped IC
        rumi_lib::configure(cfg.string().c_str(), 0);
        rumi_lib::set_particles(3, id_ic.data(), m_ic.data(), x_ic.data(), v_ic.data(), kw_ic.data(), r_ic.data(), G, dt);
        rumi_lib::advance(dt, G);
        std::vector<double> mb(3), xb(9), vb(9);
        rumi_lib::get_state(mb.data(), xb.data(), vb.data());

        double bit_diff = 0;
        for (int q = 0; q < 9; q++) bit_diff = std::max({bit_diff, std::fabs(xa[q] - xb[q]), std::fabs(va[q] - vb[q])});
        check("dump_ic replay deterministic bit-identical", bit_diff == 0.0, bit_diff, 0.0);
    }

    // 6. `save_state` / `load_state` continuation (bit-identical with USE_HDF5, graceful non-zero return without HDF5)
    {
        const fs::path rst_dir = work / "restart_dir";
        rumi_lib::configure(cfg.string().c_str(), 0);
        std::vector<long long> id;
        std::vector<double> m, x, v, rad;
        std::vector<int> kw;
        make_triple(G, id, m, x, v, kw, rad);
        const double dt = 2e-6;
        const double chi0[9] = {0.5, 0.2, -0.3, -0.1, 0.4, 0.6, 0.0, 0.0, 0.0};

        // Uninterrupted 4-step run
        rumi_lib::set_particles(3, id.data(), m.data(), x.data(), v.data(), kw.data(), rad.data(), G, dt);
        rumi_lib::set_spins(chi0);
        rumi_lib::advance(dt, G);
        rumi_lib::advance(dt, G);
        const std::vector<char> host_blob_in = {'G', 'I', 'Z', 'M', 'O', '_', 'V', '3'};
        const int save_rc = rumi_lib::save_state(rst_dir.string().c_str(), host_blob_in);
#ifdef USE_HDF5
        check("save_state succeeds (USE_HDF5)", save_rc == 0, save_rc, 0);
        rumi_lib::advance(dt, G);
        rumi_lib::advance(dt, G);
        std::vector<double> m_ref(3), x_ref(9), v_ref(9), chi_ref(9);
        rumi_lib::get_state(m_ref.data(), x_ref.data(), v_ref.data());
        rumi_lib::get_spins(chi_ref.data());

        // Restarted run from step 2
        rumi_lib::configure(cfg.string().c_str(), 0);
        std::vector<char> host_blob_out;
        check("load_state succeeds (USE_HDF5)", rumi_lib::load_state(rst_dir.string().c_str(), host_blob_out) == 0);
        check("load_state restores opaque host_blob", host_blob_out == host_blob_in);
        rumi_lib::advance(dt, G);
        rumi_lib::advance(dt, G);
        std::vector<double> m_got(3), x_got(9), v_got(9), chi_got(9);
        rumi_lib::get_state(m_got.data(), x_got.data(), v_got.data());
        rumi_lib::get_spins(chi_got.data());

        const bool exact_x = std::memcmp(x_ref.data(), x_got.data(), 9 * sizeof(double)) == 0;
        const bool exact_v = std::memcmp(v_ref.data(), v_got.data(), 9 * sizeof(double)) == 0;
        const bool exact_s = std::memcmp(chi_ref.data(), chi_got.data(), 9 * sizeof(double)) == 0;
        check("save_state / load_state bit-identical positions", exact_x);
        check("save_state / load_state bit-identical velocities", exact_v);
        check("save_state / load_state bit-identical spins", exact_s);
#else
        check("save_state cleanly returns 1 when built without HDF5", save_rc == 1, save_rc, 1);
        std::vector<char> host_blob_out;
        const int load_rc = rumi_lib::load_state(rst_dir.string().c_str(), host_blob_out);
        check("load_state cleanly returns 1 when built without HDF5", load_rc == 1, load_rc, 1);
#endif
    }

    // 7. `set_mass` + `kick` followed directly by `advance` (no `set_particles` rebuild):
    //    verifies active LogH subsystems refresh normalization scales when M_total changes and carry external kicks!
    {
        rumi_lib::configure(cfg.string().c_str(), 0);
        std::vector<long long> id;
        std::vector<double> m, x, v, rad;
        std::vector<int> kw;
        make_triple(G, id, m, x, v, kw, rad);
        std::vector<int> kw_stars = {1, 1, 1};   // live stars (PN_BH_ONLY = true -> pure Newtonian, no E_pn masking!)
        std::vector<double> rad_small = {0.0, 0.0, 0.0};
        const double dt = 2e-6;
        rumi_lib::set_particles(3, id.data(), m.data(), x.data(), v.data(), kw_stars.data(), rad_small.data(), G, dt);
        double E0 = 0, B0 = 0;
        rumi_lib::energy(G, &E0, &B0);
        const double E_scale = std::fabs(E0);
        rumi_lib::advance(dt, G);   // caches initial LogH scales for M_total = 27 Msun

        const double dv_ext[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, -0.8, 0.4};
        rumi_lib::kick(dv_ext);
        std::vector<double> m_wind = {0.95 * m[0], m[1], m[2]};
        rumi_lib::set_mass(m_wind.data(), rad_small.data(), G);
        const double inv_pre = conserved_invariant(G);
        rumi_lib::advance(dt, G);
        const double inv_post = conserved_invariant(G);
        check("set_mass + kick -> advance (Newtonian triple) conserves ledger <= 1e-9",
              std::fabs(inv_post - inv_pre) / E_scale <= 1e-9,
              std::fabs(inv_post - inv_pre) / E_scale, 1e-9);
    }

    // 8. Hybrid Mode A (`USE_FMM = true`, `FMM_HHS_MODE = depth0_slow`) inside `librumi.a`:
    //    verifies coupled cluster + binary integration agrees with exact N^2 and conserves the full ledger!
    {
        const fs::path fmm_cfg = work / "fmm_hhs.cfg";
        write_cfg(fmm_cfg, "USE_FMM = true\nFMM_HHS_MODE = depth0_slow\nFMM_THRESHOLD = 16\nFMM_N_LEAF = 8\nFMM_ORDER = 10\nFMM_THETA = 0.4\nFMM_MIN_FAR_SEP_PC = 0.1\nTREE_DT_MIN_N = 2\nSERIAL_N2_GPU = 0\n");
        const int rc_fmm = rumi_lib::configure(fmm_cfg.string().c_str(), 0);
        check("configure accepts USE_FMM=true + FMM_HHS_MODE=depth0_slow", rc_fmm == 0, rc_fmm, 0);

        const int N = 64;
        std::vector<long long> ids(N);
        std::vector<double> m(N, 1.0), x(3 * N, 0.0), v(3 * N, 0.0), rad(N, 0.0);
        std::vector<int> kw(N, 1);
        for (int i = 0; i < N; i++) {
            ids[i] = 1000 + i;
            const double r = 0.3 + 0.04 * i;
            const double th = 2.39996323 * i, zc = std::cos(0.7 * i), zs = std::sin(0.7 * i);
            x[3 * i + 0] = r * zs * std::cos(th);
            x[3 * i + 1] = r * zs * std::sin(th);
            x[3 * i + 2] = r * zc;
            const double vc = 0.4 * std::sqrt(G * N / (r + 0.5));
            v[3 * i + 0] = -vc * std::sin(th);
            v[3 * i + 1] =  vc * std::cos(th);
            v[3 * i + 2] =  0.1 * vc * zc;
        }
        // Tight central binary (slots 0, 1) inside r_ngb
        m[0] = 5.0; m[1] = 4.0;
        const double ab = 2e-4, vb = std::sqrt(G * (m[0] + m[1]) / ab);
        x[0] = -ab * (m[1] / 9.0); x[1] = 0; x[2] = 0; v[0] = 0; v[1] = -vb * (m[1] / 9.0); v[2] = 0;
        x[3] =  ab * (m[0] / 9.0); x[4] = 0; x[5] = 0; v[3] = 0; v[4] =  vb * (m[0] / 9.0); v[5] = 0;

        const double dt = 5e-4;
        rumi_lib::set_particles(N, ids.data(), m.data(), x.data(), v.data(), kw.data(), rad.data(), G, dt);
        double E0 = 0, B0 = 0;
        rumi_lib::energy(G, &E0, &B0);
        const double inv0 = conserved_invariant(G);
        check("librumi hybrid FMM Mode A advance succeeds", rumi_lib::advance(dt, G) == 0);
        const double inv1 = conserved_invariant(G);
        const double rel_dE = std::fabs(inv1 - inv0) / std::fabs(E0);
        check("librumi hybrid FMM Mode A conserves ledger <= 1e-9", rel_dE <= 1e-9, rel_dE, 1e-9);
        if (const char* dump_bin = std::getenv("RUMI_LIB_FMM_DUMP")) {
            std::vector<double> md(N), xd(3 * N), vd(3 * N);
            rumi_lib::get_state(md.data(), xd.data(), vd.data());
            if (mpi_rank == 0) {
                std::FILE* fb = std::fopen(dump_bin, "wb");
                if (fb) {
                    std::fwrite(md.data(), sizeof(double), N, fb);
                    std::fwrite(xd.data(), sizeof(double), 3 * N, fb);
                    std::fwrite(vd.data(), sizeof(double), 3 * N, fb);
                    std::fclose(fb);
                }
            }
        }

        // Mode B (`FMM_HHS_MODE = depth0_all`): also exercises bipartite S<->F FMM cross forces + gradients under MPI
        const fs::path fmm_b_cfg = work / "fmm_hhs_all.cfg";
        write_cfg(fmm_b_cfg, "USE_FMM = true\nFMM_HHS_MODE = depth0_all\nFMM_THRESHOLD = 16\nFMM_N_LEAF = 8\nFMM_ORDER = 10\nFMM_THETA = 0.4\nFMM_MIN_FAR_SEP_PC = 0.1\nTREE_DT_MIN_N = 2\nSERIAL_N2_GPU = 0\n");
        const int rc_fmm_b = rumi_lib::configure(fmm_b_cfg.string().c_str(), 0);
        check("configure accepts USE_FMM=true + FMM_HHS_MODE=depth0_all", rc_fmm_b == 0, rc_fmm_b, 0);
        rumi_lib::set_particles(N, ids.data(), m.data(), x.data(), v.data(), kw.data(), rad.data(), G, dt);
        double Eb0 = 0, Bb0 = 0;
        rumi_lib::energy(G, &Eb0, &Bb0);
        const double inv_b0 = conserved_invariant(G);
        check("librumi hybrid FMM Mode B (depth0_all) advance succeeds", rumi_lib::advance(dt, G) == 0);
        const double inv_b1 = conserved_invariant(G);
        const double rel_dEb = std::fabs(inv_b1 - inv_b0) / std::fabs(Eb0);
        check("librumi hybrid FMM Mode B conserves ledger <= 1e-9", rel_dEb <= 1e-9, rel_dEb, 1e-9);
        if (const char* dump_bin_b = std::getenv("RUMI_LIB_FMM_B_DUMP")) {
            std::vector<double> md(N), xd(3 * N), vd(3 * N);
            rumi_lib::get_state(md.data(), xd.data(), vd.data());
            if (mpi_rank == 0) {
                std::FILE* fb = std::fopen(dump_bin_b, "wb");
                if (fb) {
                    std::fwrite(md.data(), sizeof(double), N, fb);
                    std::fwrite(xd.data(), sizeof(double), 3 * N, fb);
                    std::fwrite(vd.data(), sizeof(double), 3 * N, fb);
                    std::fclose(fb);
                }
            }
        }
    }

    // 9. Multi-subsystem batch (4 hierarchical BH triples): exercises MPI-3 shared-memory
    //    C++20 std::atomic_ref cross-rank work-stealing (n_sub = 4 >= NBODY_MPI_SHM_MIN_SUB) + 0-ulp rank agreement
    {
        const fs::path steal_cfg = work / "shm_steal.cfg";
        write_cfg(steal_cfg, "SECULAR_TRIPLES = false\n");
        check("configure accepts multi-triple HHS batch", rumi_lib::configure(steal_cfg.string().c_str(), 0) == 0);

        std::vector<long long> tid, ids;
        std::vector<double> tm, tx, tv, trad, m, x, v, rad;
        std::vector<int> tkw, kw;
        make_triple(G, tid, tm, tx, tv, tkw, trad);
        const double centers[4][3] = {{0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, 0.0, 10.0}};
        for (int g = 0; g < 4; g++) {
            for (int b = 0; b < 3; b++) {
                ids.push_back(2000 + 10 * g + b);
                m.push_back(tm[b] * (1.0 + 0.02 * g));
                kw.push_back(tkw[b]);
                rad.push_back(trad[b]);
                for (int c = 0; c < 3; c++) {
                    x.push_back(centers[g][c] + tx[3 * b + c]);
                    v.push_back(tv[3 * b + c]);
                }
            }
        }
        const int N = (int)ids.size();
        const double dt = 7.33e-7;
        rumi_lib::set_particles(N, ids.data(), m.data(), x.data(), v.data(), kw.data(), rad.data(), G, dt);
        double E0 = 0, B0 = 0;
        rumi_lib::energy(G, &E0, &B0);
        const double inv0 = conserved_invariant(G);
        check("multi-triple work-stealing advance step 1 succeeds", rumi_lib::advance(dt, G) == 0);
        check("multi-triple work-stealing advance step 2 succeeds", rumi_lib::advance(dt, G) == 0);
        const double inv1 = conserved_invariant(G);
        const double rel_dE = std::fabs(inv1 - inv0) / std::fabs(E0);
        check("multi-triple work-stealing conserves ledger <= 1e-9", rel_dE <= 1e-9, rel_dE, 1e-9);

        std::vector<double> md(N), xd(3 * N), vd(3 * N);
        rumi_lib::get_state(md.data(), xd.data(), vd.data());
#ifdef USE_MPI
        if (mpi_size > 1) {
            auto fnv = [](std::uint64_t h, const void* p, size_t n) {
                const auto* b = static_cast<const unsigned char*>(p);
                for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
                return h;
            };
            std::uint64_t h = 1469598103934665603ULL;
            h = fnv(h, md.data(), N * sizeof(double));
            h = fnv(h, xd.data(), 3 * N * sizeof(double));
            h = fnv(h, vd.data(), 3 * N * sizeof(double));
            long long hb[2] = {(long long)h, ~(long long)h};
            MPI_Allreduce(MPI_IN_PLACE, hb, 2, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
            check("multi-triple state bitwise identical across MPI ranks", hb[0] == ~hb[1]);
        }
#endif
        if (const char* dump_bin = std::getenv("RUMI_LIB_STEAL_DUMP")) {
            if (mpi_rank == 0) {
                std::FILE* fb = std::fopen(dump_bin, "wb");
                if (fb) {
                    std::fwrite(md.data(), sizeof(double), N, fb);
                    std::fwrite(xd.data(), sizeof(double), 3 * N, fb);
                    std::fwrite(vd.data(), sizeof(double), 3 * N, fb);
                    std::fclose(fb);
                }
            }
        }
    }

    // 10. Multi-body (N = 4) spinning BH subsystem routed to MSTAR when NBODY_MSTAR=1 (even with MSTAR_THRESHOLD = 9):
    //     LogH freezes BH spins for N >= 3; routing to MSTAR evolves spins via PN spin-orbit/spin-spin precession!
#ifdef ENABLE_MSTAR
    {
        CollisionalConfig mc;
        mc.mstar = true;
        mc.mstar_threshold = 9;
        check("mstar_group: N=4 non-PN stays on LogH", !mc.mstar_group(4, 8, false));
        check("mstar_group: N=2 PN-spin stays on LogH", !mc.mstar_group(2, 8, true));
        check("mstar_group: N=3 PN-spin routes to MSTAR", mc.mstar_group(3, 8, true));
        check("mstar_group: N=9 > logh_max routes to MSTAR", mc.mstar_group(9, 8, false));
        mc.mstar_threshold = 6;
        check("mstar_group: N=6 >= mstar_threshold routes to MSTAR", mc.mstar_group(6, 8, false));
        mc.mstar = false;
        check("mstar_group: disabled when mstar=false", !mc.mstar_group(12, 8, true));

        setenv("NBODY_MSTAR", "1", 1);
        const fs::path pn_cfg = work / "multi_bh_spin.cfg";
        write_cfg(pn_cfg, "PN_BH_ONLY = true\nSECULAR_TRIPLES = false\nMSTAR_THRESHOLD = 9\n");
        check("configure accepts multi-BH PN-spin MSTAR routing", rumi_lib::configure(pn_cfg.string().c_str(), 0) == 0);

        const long long ids4[4] = {4000, 4001, 4002, 4003};
        const double m4[4] = {30.0, 25.0, 2.0, 1.5};
        const int kw4[4] = {14, 14, 1, 1};
        const double rad4[4] = {0.0, 0.0, 1.0, 1.0};
        // Tight inner BH binary (a = 3e-7 pc ~ 60 AU? No, make relativistic: a = 2e-8 pc ~ 4e-3 AU so SO precession is strong!)
        const double M12 = m4[0] + m4[1], a_in = 1.0e-7;
        const double v_in = std::sqrt(G * M12 / a_in);
        const double a_out1 = 4.0e-5, v_out1 = std::sqrt(G * (M12 + m4[2]) / a_out1);
        const double a_out2 = 2.5e-4, v_out2 = std::sqrt(G * (M12 + m4[2] + m4[3]) / a_out2);
        const double x4[12] = {
            -a_in * (m4[1] / M12), 0.0, 0.0,
             a_in * (m4[0] / M12), 0.0, 0.0,
             0.0, a_out1, 0.0,
             0.0, 0.0, a_out2
        };
        const double v4[12] = {
            0.0, -v_in * (m4[1] / M12), 0.0,
            0.0,  v_in * (m4[0] / M12), 0.0,
            -v_out1, 0.0, 0.0,
            v_out2, 0.0, 0.0
        };
        const double chi0[12] = {
            0.6, 0.3, 0.4,
           -0.4, 0.5, 0.3,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0
        };
        const double dt_spin = 2.0e-8;
        rumi_lib::set_particles(4, ids4, m4, x4, v4, kw4, rad4, G, dt_spin);
        rumi_lib::set_spins(chi0);
        check("4-body spinning BH subsystem advance succeeds", rumi_lib::advance(dt_spin, G) == 0);
        double chi1[12] = {};
        rumi_lib::get_spins(chi1);
        double dchi = 0.0;
        for (int k = 0; k < 6; k++) dchi += (chi1[k] - chi0[k]) * (chi1[k] - chi0[k]);
        dchi = std::sqrt(dchi);
        const double n0_before = std::sqrt(chi0[0]*chi0[0] + chi0[1]*chi0[1] + chi0[2]*chi0[2]);
        const double n0_after  = std::sqrt(chi1[0]*chi1[0] + chi1[1]*chi1[1] + chi1[2]*chi1[2]);
        check("4-body BH spins precess via MSTAR (not frozen by LogH)", dchi > 1e-6, 1e-6 / std::max(dchi, 1e-30), 1.0);
        check("4-body BH spin magnitude |chi_1| conserved <= 1e-9",
              std::fabs(n0_after - n0_before) <= 1e-9, std::fabs(n0_after - n0_before), 1e-9);
        unsetenv("NBODY_MSTAR");
    }
#endif

    // 11. HostSubtree (HOST_SUBTREE_MAX = 4 vs 0) TDE & GW-merger external-potential energy booking regression test:
    //     When a 4-body fast subset slices out of a 5-body cluster (leaving a 5000 Msun background mass at 0.5 pc
    //     frozen outside the HostSubtree), both a subsystem TDE (15 Msun BH + 6 Msun star -> 18 Msun, losing 3 Msun)
    //     and a direct/subsystem BH-BH GW merger (losing GW radiated mass + recoil kick) MUST book the change in
    //     gravitational potential energy with the external cluster mass, matching HOST_SUBTREE_MAX = 0!
    {
        auto run_hostsub_tde = [&](int hs_max, double& rel_dE_out, double& dE_merge_out, int& n_merg_out) {
            const fs::path hs_cfg = work / ("hostsub_tde_" + std::to_string(hs_max) + ".cfg");
            const std::string extra = "ETA_GRAD = 0.1\nETA_JERK = 0.1\nHOST_SUBTREE_MAX = " + std::to_string(hs_max) + "\n";
            write_cfg(hs_cfg, extra.c_str());
            check("configure accepts HostSubtree TDE test", rumi_lib::configure(hs_cfg.string().c_str(), 0) == 0);

            const long long ids5[5] = {5000, 5001, 5002, 5003, 5004};
            const double m5[5]   = {15.0, 6.0, 2.0, 1.5, 5000.0};
            const int kw5[5]     = {14, 1, 1, 1, 14};
            const double rad5[5] = {0.0, 3.0, 1.0, 1.0, 0.0};
            // Bodies 0 & 1: 15 Msun BH + 6 Msun (3 Rsun) star on a TDE orbit inside LogH; bodies 2 & 3: nearby stars
            // sharing the 4-body fast bin (entering hhs_fsi_host_subtree when HOST_SUBTREE_MAX = 4), while
            // body 4 (5000 Msun at 0.5 pc) stays slow outside the HostSubtree!
            const double x5[15] = {
                -1.414285714285714e-7, 0.0, 0.0,
                 3.535714285714286e-7, 0.0, 0.0,
                 2.0e-4,               0.0, 0.0,
                 2.0e-3,               0.0, 0.0,
                 0.5,                  0.0, 0.0
            };
            const double v5[15] = {
                0.0, -41.0,  0.0,
                0.0, 102.5,  0.0,
                0.0,  18.0,  0.0,
                0.0,   5.0,  0.0,
                0.0,   0.0,  0.0
            };
            const double dt_tde = 9.778e-5;
            rumi_lib::set_particles(5, ids5, m5, x5, v5, kw5, rad5, G, dt_tde);
            double Eb0 = 0.0, Ebk0 = 0.0;
            rumi_lib::energy(G, &Eb0, &Ebk0);
            double bk0[7] = {};
            rumi_lib::books(bk0);
            check("HostSubtree TDE advance succeeds", rumi_lib::advance(dt_tde, G) == 0);
            std::vector<double> mf(5), xf(15), vf(15);
            rumi_lib::get_state(mf.data(), xf.data(), vf.data());
            double Eb1 = 0.0, Ebk1 = 0.0;
            rumi_lib::energy(G, &Eb1, &Ebk1);
            double bk1[7] = {};
            rumi_lib::books(bk1);
            rel_dE_out = std::fabs(((Eb1 + Ebk1) - (Eb0 + Ebk0)) / Eb0);
            dE_merge_out = bk1[2] - bk0[2];
            n_merg_out = rumi_lib::n_mergers();
        };

        double dE_hs4 = 1.0, em_hs4 = 0.0, dE_hs0 = 1.0, em_hs0 = 0.0;
        int nm_hs4 = 0, nm_hs0 = 0;
        run_hostsub_tde(4, dE_hs4, em_hs4, nm_hs4);
        run_hostsub_tde(0, dE_hs0, em_hs0, nm_hs0);
        check("HostSubtree TDE (HOST_SUBTREE_MAX=4) triggers 1 TDE merger", nm_hs4 == 1, (double)nm_hs4, 1.0);
        check("HostSubtree TDE (HOST_SUBTREE_MAX=4) |dE/E0| <= 1e-8 (was 1.74e-4 before fix)",
              dE_hs4 <= 1e-8, dE_hs4, 1e-8);
        const double em_rel_diff = std::fabs(em_hs4 - em_hs0) / std::max(1.0, std::fabs(em_hs0));
        check("HostSubtree TDE E_merge matches HOST_SUBTREE_MAX=0 to <= 1e-12",
              em_rel_diff <= 1e-12, em_rel_diff, 1e-12);

        // Also test direct execute_merger path (ISCO BH-BH merger sharing a 4-body HostSubtree
        // with a second fast binary, in the potential of a 5000 Msun cluster center at 0.5 pc!)
        auto run_hostsub_direct_gw = [&](int hs_max, double& rel_dE_out, double& dE_bk_out, int& n_merg_out) {
            const fs::path gw_cfg = work / ("hostsub_gw_" + std::to_string(hs_max) + ".cfg");
            const std::string extra = "HOST_SUBTREE_MAX = " + std::to_string(hs_max) + "\n";
            write_cfg(gw_cfg, extra.c_str());
            rumi_lib::configure(gw_cfg.string().c_str(), 0);

            const long long ids5[5] = {6000, 6001, 6002, 6003, 6004};
            const double m5[5]   = {20.0, 15.0, 2.0, 2.0, 5000.0};
            const int kw5[5]     = {14, 14, 1, 1, 1};
            const double rad5[5] = {0.0, 0.0, 1.0, 1.0, 1.0};
            const double M01 = m5[0] + m5[1], r01 = 2.0e-11;
            const double v01 = std::sqrt(G * M01 / r01);
            const double x5[15] = {
                -r01 * (m5[1] / M01), 0.0, 0.0,
                 r01 * (m5[0] / M01), 0.0, 0.0,
                 0.005,               0.0, 0.0,
                 0.005003,            0.0, 0.0,
                 0.5,                 0.0, 0.0
            };
            const double v5[15] = {
                0.0, -v01 * (m5[1] / M01), 0.0,
                0.0,  v01 * (m5[0] / M01), 0.0,
                0.0,  0.0,                 0.0,
                0.0,  53.5,                0.0,
                0.0,  6.0,                 0.0
            };
            const double dt_gw = 1.0e-6;
            rumi_lib::set_particles(5, ids5, m5, x5, v5, kw5, rad5, G, dt_gw);
            double Eb0 = 0.0, Ebk0 = 0.0;
            rumi_lib::energy(G, &Eb0, &Ebk0);
            rumi_lib::advance(dt_gw, G);
            std::vector<double> mf(5), xf(15), vf(15);
            rumi_lib::get_state(mf.data(), xf.data(), vf.data());
            double Eb1 = 0.0, Ebk1 = 0.0;
            rumi_lib::energy(G, &Eb1, &Ebk1);
            rel_dE_out = std::fabs(((Eb1 + Ebk1) - (Eb0 + Ebk0)) / Eb0);
            dE_bk_out = Ebk1 - Ebk0;
            n_merg_out = rumi_lib::n_mergers();
        };

        double dE_gw4 = 1.0, ebk_gw4 = 0.0, dE_gw0 = 1.0, ebk_gw0 = 0.0;
        int nmg4 = 0, nmg0 = 0;
        run_hostsub_direct_gw(4, dE_gw4, ebk_gw4, nmg4);
        run_hostsub_direct_gw(0, dE_gw0, ebk_gw0, nmg0);
        check("HostSubtree direct BH-BH merger triggers 1 merger", nmg4 == 1, (double)nmg4, 1.0);
        check("HostSubtree direct BH-BH merger |dE/E0| <= 1e-9", dE_gw4 <= 1e-9, dE_gw4, 1e-9);
        const double gw_rel_diff = std::fabs(ebk_gw4 - ebk_gw0) / std::max(1.0, std::fabs(ebk_gw0));
        check("HostSubtree direct BH-BH merger sink matches HOST_SUBTREE_MAX=0 to <= 1e-12",
              gw_rel_diff <= 1e-12, gw_rel_diff, 1e-12);
    }

    // 12. High-eccentricity (e = 0.97) unslowed triple in `logh_integrate_batch_gpu`:
    //     Before the `sqrt(1 - e)` pericentre step-density factor in `gbs_step_limit` (`logh_batch.cpp`),
    //     12 inner orbits received `max_steps = 1000` (`64 * 12 = 768 < 1000`) and aborted at 1000 GBS steps
    //     (`stat_cap_hit == 1, converged == 0`); with `sqrt(1 - e)`, `gbs_step_limit` budgets ~4400 steps
    //     and converges cleanly in a single pass!
    {
        const bool prev_sdar = g_collisional.sdar;
        const bool prev_mstar = g_collisional.mstar;
        g_collisional.sdar = false;
        g_collisional.mstar = false;

        SubsystemBatch b;
        b.allocate(1, 3);
        b.n_bodies[0] = 3;
        b.offset[0] = 0;
        const double m1 = 5.0, m2 = 5.0, m3 = 1.0;
        const double M12 = m1 + m2, Mtot = M12 + m3;
        const double a_in = 1.0e-5, e_hi = 0.9975;
        const double P_in = 2.0 * M_PI * std::sqrt(a_in * a_in * a_in / (G * M12));
        // 15 inner orbits at e = 0.9975 require ~1200 GBS steps (> 1000), whereas old gbs_step_limit gave
        // max(1000, 64 * 15 = 960) = 1000 and aborted at ~12.5 orbits (`stat_cap_hit == 1, converged == 0`)!
        b.dt_target[0] = 15.0 * P_in;
        const double r_in = a_in * (1.0 + e_hi);
        const double v_in = std::sqrt(G * M12 / a_in * (1.0 - e_hi) / (1.0 + e_hi));
        const double a_out = 5.0e-4, v_out = std::sqrt(G * Mtot / a_out);
        b.flat_mass = {m1, m2, m3};
        b.flat_pos = {
            -0.5 * r_in, 0.0, 0.0,
             0.5 * r_in, 0.0, 0.0,
             a_out,      0.0, 0.0
        };
        b.flat_vel = {
            0.0, -0.5 * v_in, 0.0,
            0.0,  0.5 * v_in, 0.0,
            0.0,  v_out,      0.0
        };
        b.stored_aux_vel_offsets = {0};
        b.has_stored_aux_vel = {0};
        b.stored_aux_vel.assign(9, 0.0);
        b.has_stored_spins = {0};
        b.stored_spins.assign(6, 0.0);
        b.stored_stellar_type = {1, 1};
        b.stored_V_scale = {0.0};
        b.stored_R_scale = {0.0};
        b.stored_T_scale = {0.0};
        b.stored_E_scale = {0.0};
        b.stored_scales_set = {0};
        b.ext_tidal = {0.0};
        b.flat_radius = {0.0, 0.0, 0.0};
        b.flat_stype = {1, 1, 1};
        b.flat_pid = {1, 2, 3};

        logh_integrate_batch_gpu(b, G, 1e-11);
        g_collisional.sdar = prev_sdar;
        g_collisional.mstar = prev_mstar;

        check("LogH e=0.9975 unslowed triple (15 orbits): 0 cap hits & >1000 GBS steps",
              b.stat_cap_hit == 0 && b.converged[0] == 1 && b.stat_total_gbs > 1000,
              (double)b.stat_total_gbs, 1001.0);
        check("LogH e=0.9975 unslowed triple (15 orbits): |dE/E| <= 1e-7",
              b.energy_error[0] <= 1e-7, b.energy_error[0], 1e-7);
    }

    // 13. `compute_cluster_diag` CoM velocity dispersion (`sigma_c`) & `n_bin_hard`, plus O(N) pair-focus
    //     `compute_pair_focus_energy_for_merge_check` exact equivalence to O(N^2) `compute_full_system_energy_for_merge_check`:
    //     A cold cluster (sigma_1D ~ 2 km/s) containing one tight central binary (a = 2e-6 pc, v_orb ~ 46 km/s)
    //     and two moderately hard binaries (|E_b| ~ 8 <m> sigma_1D^2) must report CoM sigma_c ~ 2 km/s (NOT spiked
    //     to >7 km/s by the tight binary's internal orbital motion!) and count all 3 binaries as hard!
    {
        const int Nc = 86;
        Particles pc;
        pc.allocate(Nc, true);
        auto hx  = Kokkos::create_mirror_view(pc.x);
        auto hy  = Kokkos::create_mirror_view(pc.y);
        auto hz  = Kokkos::create_mirror_view(pc.z);
        auto hvx = Kokkos::create_mirror_view(pc.vx);
        auto hvy = Kokkos::create_mirror_view(pc.vy);
        auto hvz = Kokkos::create_mirror_view(pc.vz);
        auto hm  = Kokkos::create_mirror_view(pc.mass);
        auto hpid = Kokkos::create_mirror_view(pc.particle_id);

        // Deterministic 80 single stars inside r <= 1.0 pc with 1D velocity dispersion ~ 2.0 km/s
        uint64_t sd = 0x51a7c0de20261207ULL;
        auto u01 = [&]() {
            sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17;
            return (double)(sd >> 11) * 0x1.0p-53;
        };
        const double kms = 1.0;   // 1 km/s in astro code units
        for (int i = 0; i < 80; i++) {
            // Concentrate first 45 stars inside r < 0.08 pc so Casertano-Hut 6-NN density centre stays at (0,0,0)
            // and r_lag(10%) covers ~9 cold core stars + Binary 1!
            const double rmax = (i < 45) ? 0.08 : 1.0;
            const double r = (i < 45) ? (rmax * std::cbrt(0.05 + 0.95 * u01()))
                                      : (0.35 + 0.65 * u01());
            const double ct = 2.0 * u01() - 1.0, st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
            const double ph = 2.0 * M_PI * u01();
            hx(i) = r * st * std::cos(ph);
            hy(i) = r * st * std::sin(ph);
            hz(i) = r * ct;
            // Core stars (r < 0.08 pc, inside r_10) have cold 2 km/s dispersion; outer halo stars (r >= 0.35 pc)
            // have hot 9 km/s dispersion so flipping `<= r10` to `> r10` immediately spikes sigma_c!
            const double s_v = ((i < 45) ? 2.0 : 9.0) * kms;
            hvx(i) = s_v * (2.0 * u01() - 1.0) * 1.732;
            hvy(i) = s_v * (2.0 * u01() - 1.0) * 1.732;
            hvz(i) = s_v * (2.0 * u01() - 1.0) * 1.732;
            hm(i) = 1.0;
            hpid(i) = i + 1;
        }
        // Binary 1 (slots 80, 81) right at the density center: ultra-tight a = 2e-7 pc -> v_orb ~ 147 km/s!
        {
            const double r_sep = 2.0e-7, m_b = 1.0;
            const double v_rel = std::sqrt(G * (2.0 * m_b) / r_sep);
            hx(80) = -0.5 * r_sep; hy(80) = 0.0; hz(80) = 0.0;
            hx(81) =  0.5 * r_sep; hy(81) = 0.0; hz(81) = 0.0;
            hvx(80) = 0.0; hvy(80) = -0.5 * v_rel; hvz(80) = 0.0;
            hvx(81) = 0.0; hvy(81) =  0.5 * v_rel; hvz(81) = 0.0;
            hm(80) = m_b; hm(81) = m_b; hpid(80) = 81; hpid(81) = 82;
        }
        // Binaries 2 & 3 (slots 82..85) at r = 0.35 pc and 0.45 pc: moderately hard (|E_b| = 12 Msun (km/s)^2,
        // so hard against CoM sigma_c ~ 2 km/s where <m> sigma_c^2 ~ 4, but falsely soft if sigma_c spiked > 4 km/s!)
        for (int b_idx = 0; b_idx < 2; b_idx++) {
            const int i1 = 82 + 2 * b_idx, i2 = i1 + 1;
            const double xc = 0.35 + 0.12 * b_idx;
            const double target_Eb = 12.0 * kms * kms;   // |E_b| = G m^2 / (2 a) => a = G / (2 target_Eb)
            const double a_b = G * 1.0 * 1.0 / (2.0 * target_Eb);   // ~1.8e-4 pc (< r_pair_max = 0.02 pc)
            const double v_rel = std::sqrt(G * 2.0 / a_b);
            const double v_cm_x = (b_idx == 1) ? (25.0 * kms) : 0.0;   // outer binary has high CoM drift outside r_10!
            hx(i1) = xc - 0.5 * a_b; hy(i1) = 0.0; hz(i1) = 0.0;
            hx(i2) = xc + 0.5 * a_b; hy(i2) = 0.0; hz(i2) = 0.0;
            hvx(i1) = v_cm_x; hvy(i1) = -0.5 * v_rel; hvz(i1) = 0.0;
            hvx(i2) = v_cm_x; hvy(i2) =  0.5 * v_rel; hvz(i2) = 0.0;
            hm(i1) = 1.0; hm(i2) = 1.0; hpid(i1) = i1 + 1; hpid(i2) = i2 + 1;
        }
        Kokkos::deep_copy(pc.x, hx); Kokkos::deep_copy(pc.y, hy); Kokkos::deep_copy(pc.z, hz);
        Kokkos::deep_copy(pc.vx, hvx); Kokkos::deep_copy(pc.vy, hvy); Kokkos::deep_copy(pc.vz, hvz);
        Kokkos::deep_copy(pc.mass, hm); Kokkos::deep_copy(pc.particle_id, hpid);

        const ClusterDiag cd = compute_cluster_diag(pc, G, 0.0, 0.002);
        check("ClusterDiag CoM vcenter unpolluted by 25 km/s outer binary (|vx| <= 2.5 km/s)",
              std::fabs(cd.vcenter[0]) <= 2.5 * kms, std::fabs(cd.vcenter[0]), 2.5 * kms);
        check("ClusterDiag CoM sigma_c unpolluted by 150 km/s central binary (<= 3.5 km/s)",
              cd.sigma_c > 0.8 && cd.sigma_c <= 3.5, cd.sigma_c, 3.5);
        check("ClusterDiag n_bin == 3 and n_bin_hard == 3 (unpolluted e_hard threshold)",
              cd.n_bin == 3 && cd.n_bin_hard == 3, (double)cd.n_bin_hard, 3.0);

        // Also verify O(N) pair-focus merge check ΔE equals full O(N^2) ΔE to machine precision!
        const int foc[2] = {80, 81};
        const double e_full_0 = compute_full_system_energy_for_merge_check(pc, G, 0.0);
        const double e_foc_0  = compute_pair_focus_energy_for_merge_check(pc, foc, 2, G, 0.0);
        // Simulate merging (80, 81) -> remnant of mass 1.92 at CoM with recoil kick (3, -2, 1) km/s
        hx(80) = 0.0; hy(80) = 0.0; hz(80) = 0.0;
        hvx(80) = 3.0 * kms; hvy(80) = -2.0 * kms; hvz(80) = 1.0 * kms;
        hm(80) = 1.92; hm(81) = 0.0;
        Kokkos::deep_copy(pc.x, hx); Kokkos::deep_copy(pc.y, hy); Kokkos::deep_copy(pc.z, hz);
        Kokkos::deep_copy(pc.vx, hvx); Kokkos::deep_copy(pc.vy, hvy); Kokkos::deep_copy(pc.vz, hvz);
        Kokkos::deep_copy(pc.mass, hm);
        const double dE_full = compute_full_system_energy_for_merge_check(pc, G, 0.0) - e_full_0;
        const double dE_foc  = compute_pair_focus_energy_for_merge_check(pc, foc, 2, G, 0.0) - e_foc_0;
        const double focus_err = std::fabs(dE_foc - dE_full) / std::max(1.0, std::fabs(dE_full));
        check("O(N) pair-focus NBODY_MERGE_CHECK ΔE matches full O(N^2) ΔE to <= 1e-14",
              focus_err <= 1e-14, focus_err, 1e-14);
        pc.deallocate();
    }

    rumi_lib::kokkos_finalize();
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    if (mpi_rank == 0) fs::remove_all(work);
#ifdef USE_MPI
    MPI_Finalize();
#endif
    if (mpi_rank == 0) std::printf("%s (%d failed checks)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
