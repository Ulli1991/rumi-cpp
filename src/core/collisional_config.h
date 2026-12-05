#pragma once

#include <string>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <initializer_list>
#include "constants.h"
#include "units.h"

// Collisional N-body configuration
// All parameters under "Unsoftened direct N-body options" in config file

struct CollisionalConfig {
    bool enabled = false;               // master toggle (COLLISIONAL)
    double G = G_CODE;                  // gravitational constant of the run (main: G_OVERRIDE or G_CODE; library: the host's)

    // Neighbor search
    double r_ngb = 1e-3;               // neighbor search radius (pc)
    double r_ngb_max = 0.1;            // max distance for orbital element check (pc)

    // Timestep parameters
    double eta_ff = 0.2;               // free-fall timestep parameter
    double eta_fb = 0.2;               // fly-by timestep parameter
    double eta_grad = 0.1;             // gradient timestep parameter
    double eta_jerk = 0.1;             // jerk timestep parameter
    double eta_va = 0.2;               // velocity-per-acceleration timestep parameter (ETA; Rantala et al. 2023, Eq. 24)
    double eta_gbs = 1e-10;            // GBS accuracy for LogH
    double eta_pert = 0.02;            // perturbation timestep for subsystems
    bool secular_triples = true;        // SECULAR_TRIPLES: stable triples with >= N_ORB_SECULAR inner orbits per step use the
                                        // double-averaged secular path; false sends them to LogH (FROST-CLUSTERS I dropped it for SDAR)
    double flyby_cm_eps = 0.0;         // FLYBY_CM_EPS (either fly-by velocity; 0: off): tidal-sampling pair step that bounds the
                                       //   energy a slow particle's kicks put into a subsystem per step by this x |E0|
    double e_ref = 0.0;                //   |E0| of the run
    double tidal_step_res = 1.0;       // TIDAL_STEP_RES: floor of the FLYBY_CM_EPS step, this x P (1 - e)^(3/2) of a bound binary or
                                       // the shortest pair pericentre passage of other subsystems (0: none)
    double tidal_step_pert = 0.0;      // TIDAL_STEP_PERT: floor of the tidal-sampling step of bound 2-body subsystems, this x their external tidal time
    bool tidal_floor_adapt = false;    // TIDAL_FLOOR_ADAPT: floor x sqrt(share / local tidal estimate) for bound binaries above their share (C5)
    bool flyby_ngb_cm = true;
    long long subsys_advance_limit = 0; // SUBSYS_ADVANCE_LIMIT: stop when one subsystem needs more advances in a top-level step (0: off)
    double subsys_err_tol = 1e-11;     // SUBSYS_ERR_TOL: log subsystem advances with unbooked |dE| above this x |E0|
    double weak_split_gamma = 0.0;     // WEAK_SPLIT_GAMMA: tidal ratio below which a fly-by / unstable triple is split (0: off)
    double ngb_mass_gamma = 1e-3;      // NGB_MASS_GAMMA: tidal ratio above which a mass-scaled neighbour joins a binary
    double ngb_inv_mref = 0.0;         // NGB_MASS_SCALING: 1 / mean particle mass (pair neighbour radius r_ngb max(1, m/<m>)^(1/3)), 0: off          // FLYBY_NGB_CM: distant fly-by neighbour test of a binary member against the binary's c.o.m.
    double eta_restart = 1e-6;         // energy error restart threshold

    // SDAR slow-down of weakly perturbed inner binaries in LogH subsystems (Wang, Nitadori & Makino 2020;
    // FROST-CLUSTERS I App. A2, which replaced plain LogH by it). Off: plain LogH (Rantala et al. 2023)
    bool sdar = true;                  // SDAR (env NBODY_SDAR=0/1 overrides)
    double sdar_kref = 1e-6;           // SDAR_KREF: k_ref of the slow-down factor (W20 Eq. 22, FC-I Eq. A8)
    double sdar_c = 0.1;               // SDAR_C: kappa_max coefficient c (W20 Eq. 28, FC-I Eq. A9)

    double r_ngb_wide = 0.0;           // NGB_WIDE_FAC x r_ngb: bound pairs with a below it are neighbours (wide binaries; 0: off)
    bool gbs_deuflhard = false;        // GBS_SEQUENCE = deuflhard (2, 4, 6, ...; MSTAR / FROST-CLUSTERS) instead of bulirsch
    int gbs_kmax = 10;                 // GBS_KMAX: extrapolation stages (FROST-CLUSTERS I: 8)
    bool grad_fresh = false;           // GRAD_FRESH: gradient time step from a fresh |g'| at level 0 (fix 3)
    bool bh_merge_max_single = false;  // BH_MERGE_RADIUS = max_single (FROST-CLUSTERS I) | total (default, 10 R_S of m1 + m2)
    double coll_mass_loss_c = 0.0;     // COLL_MASS_LOSS_C: Glebbeek 2013 stellar-collision mass loss C (FROST-CLUSTERS III: 0.3)
    double tde_accretion = 0.5;        // TDE_ACCRETION_FRACTION: fraction of a disrupted star the BH accretes (FROST-CLUSTERS I, DRAGON-II: 0.5)

    // Secular evolution
    int n_orb_secular = 3;             // orbits/timestep threshold for secular

    // An isolated 2-body subsystem without PN takes the analytic Kepler drift (kepler_drift) at any orbit count, bound
    // or unbound, instead of LogH + GBS below N_ORB_SECULAR orbits per step (KEPLER_2BODY until 2026-10-12, 9efdca7:
    // 12-27 % faster; the LogH alternative is deleted). Exact: with the
    // splitting of the Hamiltonian (Rantala et al. 2023, sec. 3.1) all external forces enter through the FSI kicks,
    // so the internal motion of a 2-body subsystem between kicks is a Kepler orbit; Rantala et al. 2023, sec. 3.10: without PN
    // the secular integrator reduces to a Kepler solver; NBODY6 advances unperturbed binaries analytically (Aarseth
    // 2003). Stays on LogH: PN pairs (a member >= M_PN with PN on), collision candidates whose pericentre falls in
    // the interval (FROST-CLUSTERS I App. B3, decided there), pairs with a merged-away (massless) member, and
    // every subsystem of 3 or more bodies
    bool kepler_2body_pair(double m1, int kw1, double m2, int kw2) const {
        return !(pn_order > 0 && c_code > 0.0 && (pn_body(m1, kw1) || pn_body(m2, kw2)));
    }
    // Post-Newtonian bodies: every body of at least M_PN, or with PN_BH_ONLY only black holes (stellar type 14) of at
    // least M_PN. FROST-CLUSTERS I (Rantala et al. 2024, sec. 1, 2) applies the post-Newtonian equations of motion to
    // the BHs; by mass alone every massive main-sequence star of a young cluster is a PN body (no SDAR slow-down, no
    // Kepler drift). Run B, one step, 5 seeds: 240-490 -> 71-96 s/step, |dE/E| median 1.3e-10 -> 1.5e-10 (better on
    // 1 seed, equal on 1, worse on 3 by 1.4-4.5x), |dL/L| ~1e-14 either way; default since 2026-10-16
    bool pn_body(double m, int kw) const { return m >= m_pn && (!pn_bh_only || kw == 14); }

    // Post-Newtonian
    double m_pn = 5.0;                 // minimum mass (M_sun) for global PN1.0
    bool pn_bh_only = true;            // PN_BH_ONLY: PN terms only for black holes (pn_body)
    int pn_order = 7;                  // bitmask: 1=PN1, 2=PN2, 4=PN2.5, 8=PN3, 16=PN3.5
    bool pn_frame_com = false;         // PN_FRAME = com: PN velocities relative to each LogH call's c.o.m. | lab (default)

    // Escaper removal
    double r_escape_rh = 100.0;        // escape radius in half-mass radii
    double r_escape_rj = 2.0;          // R_ESCAPE_RJ: with TIDAL_FIELD, escape radius in Jacobi radii (NBODY6: 2); 0 = R_ESCAPE_RH

    // MSTAR (optional GPLv3 library extern/mstar, ENABLE_MSTAR builds; switched on at run time by NBODY_MSTAR=1)
    int mstar_threshold = 9;           // MSTAR_THRESHOLD: groups of at least this many bodies go to MSTAR (above
                                       // LOGH_MAX_BODIES = 8 always, when MSTAR is on)
    bool mstar = false;                // NBODY_MSTAR=1 and the module is built in
    int mstar_max = 1024;              // NBODY_MSTAR_MAX: largest group integrated as one subsystem
    bool mstar_tidal_join = true;      // MSTAR_TIDAL_JOIN (C31): MSTAR groups take the bodies that would sample their fast
                                       // internal orbits beyond the FLYBY_CM_EPS budget as members, and no tidal-sampling cap
    bool mstar_tide = false;           // NBODY_MSTAR_TIDE=1: c.o.m. kicks + continuous tide inside MSTAR groups
    // Group size limit of subsystem formation (logh_max: LOGH_MAX_BODIES)
    int subsys_max_bodies(int logh_max) const { return mstar ? (mstar_max > logh_max ? mstar_max : logh_max) : logh_max; }
    // A subsystem of n bodies is integrated by MSTAR (also 3+ body groups with 2+ PN-spin members: LogH evolves spins
    // only for 2-body pairs)
    bool mstar_group(int n, int logh_max, bool multi_body_pn_spin = false) const {
        return mstar && (n > logh_max || n >= mstar_threshold || (n >= 3 && multi_body_pn_spin));
    }

    // Stellar evolution
    bool sse_enabled = true;           // runtime stellar evolution
    double sse_metallicity = 0.02;     // metallicity for SSE
    std::string sse_wind = "HURLEY";            // Wind model
    std::string sse_remnant = "BELCZYNSKI02";   // Remnant model
    std::string sse_ppisn = "NONE";             // PPISN model
    std::string sse_ecsn = "OFF";               // ECSN model
    double sse_mxns = -1.0;                     // Max NS mass (-1 = auto)
    double sse_flbv = 1.5;                      // LBV scaling factor
    std::string sse_natal_kicks = "hobbs";      // NS/BH natal kicks: hobbs / none (runtime_sse.cpp)
    int kick_seed = 42;                         // PLUMMER_SEED: seed of the deterministic natal-kick draws

    // Derived quantities (computed at init)
    double r_ngb_sq = 0.0;            // r_ngb²
    double r_ngb_max_sq = 0.0;        // r_ngb_max²
    double c_code = 0.0;              // speed of light in code units

    void compute_derived() {
        // Validate parameters
        auto check = [](bool cond, const char* msg) {
            if (!cond) { std::fprintf(stderr, "CollisionalConfig error: %s\n", msg); std::exit(1); }
        };
        check(r_ngb > 0, "r_ngb must be > 0");
        check(r_ngb_max >= r_ngb, "r_ngb_max must be >= r_ngb");
        check(eta_gbs > 0, "eta_gbs must be > 0");
        check(eta_ff > 0, "eta_ff must be > 0");
        check(eta_fb > 0, "eta_fb must be > 0");
        check(eta_pert > 0, "eta_pert must be > 0");

        auto one_of = [](const std::string& val, std::initializer_list<const char*> opts, const char* name) {
            for (auto o : opts) if (val == o) return;
            std::fprintf(stderr, "CollisionalConfig error: unknown %s '%s'\n", name, val.c_str());
            std::exit(1);
        };
        one_of(sse_wind, {"HURLEY","HURLEY_LBV","VINK","VINK_NO_BISTAB"}, "SSE_WIND_MODEL");
        one_of(sse_remnant, {"HURLEY","BELCZYNSKI02","BELCZYNSKI08","FRYER_RAPID","FRYER_DELAYED","ELDRIDGE_TOUT"}, "SSE_REMNANT_MODEL");
        one_of(sse_ppisn, {"NONE","STRONG","MODERATE","WEAK"}, "SSE_PPISN_MODEL");
        one_of(sse_ecsn, {"OFF","ON"}, "SSE_ECSN_MODEL");
        one_of(sse_natal_kicks, {"hobbs","none"}, "SSE_NATAL_KICKS");

        r_ngb_sq = r_ngb * r_ngb;
        r_ngb_max_sq = r_ngb_max * r_ngb_max;
        // Speed of light in active code velocity units (299792.458 in astro mode, 0 in scale-free nbody mode)
        c_code = g_units.c_code;
    }
};

// Global collisional config (accessed from integrator, forces, etc.)
extern CollisionalConfig g_collisional;
