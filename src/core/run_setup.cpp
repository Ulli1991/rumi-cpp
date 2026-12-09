#include "run_setup.h"
#include <cstdlib>
#include <type_traits>
#include "particles.h"
#include "forces.h"
#include "integrator.h"
#include "timestep.h"
#include "diagnostics.h"
#include "constants.h"
#include "units.h"
#include "mpi_comm.h"
#include "profiling.h"
#ifdef ENABLE_COLLISIONAL
#include "collisional_config.h"
#include "subsystem.h"
#include "gw_output.h"
#include "mstar_dispatch.h"
#endif

#ifdef ENABLE_COLLISIONAL
CollisionalConfig g_collisional;
#endif

int apply_run_settings(const Config& cfg, RunSettings& rs) {
    {
        const std::string usys = cfg.get_str("UNIT_SYSTEM");
        const double uL = cfg.get_double("UNIT_LENGTH_IN_CM");
        const double uM = cfg.get_double("UNIT_MASS_IN_G");
        const double uV = cfg.get_double("UNIT_VELOCITY_IN_CM_PER_S");
        const std::string err = g_units.configure(usys, uL, uM, uV);
        if (!err.empty()) {
            if (MPIComm::rank() == 0) std::fprintf(stderr, "CONFIG ERROR: %s\n", err.c_str());
            return 1;
        }
        if (g_units.dimensionless && cfg.get_str("TEST_CASE") == "plummer") {
            if (cfg.get_str("PLUMMER_MASS_DIST") == "kroupa_evolved" || cfg.get_str("PLUMMER_R_HALF") == "mass_size") {
                if (MPIComm::rank() == 0)
                    std::fprintf(stderr, "CONFIG ERROR: UNIT_SYSTEM = nbody (scale-free) requires explicit PLUMMER_R_HALF and non-SSE PLUMMER_MASS_DIST (equal or kroupa), or physical CGS scales\n");
                return 1;
            }
        }
    }
    const double soft_override = cfg.get_double("SOFTENING");
    rs.soft_pc = soft_override >= 0.0 ? soft_override : g_units.pc_to_code(rs.soft_pc);

    serial_n2_gpu = cfg.get_int("SERIAL_N2_GPU");
    host_subtree_max = cfg.get_int("HOST_SUBTREE_MAX");
    hhs_cc = cfg.get_bool("HHS_CC");
    hhs_cc_max = cfg.get_int("HHS_CC_MAX");
    hhs_cc_min = cfg.get_int("HHS_CC_MIN");
    rs.ngb_mass_scaling = false;
    rs.ngb_mref = 0.0;
    rs.e_ref_set = 0.0;
    flyby_cm_velocity = cfg.get_bool("FLYBY_CM_VELOCITY");   // FROST-CLUSTERS II sec. 2.1
    g_eattr.on = std::getenv("NBODY_EATTR") != nullptr;   // per-print energy attribution (diagnostics.h)
    use_integer_positions = cfg.get_bool("INTEGER_POSITIONS");
    g_particles_int_pos = use_integer_positions;
    use_nonblocking_mpi = cfg.get_bool("MPI_NON_BLOCKING");
    mpi_transport = parse_mpi_transport(cfg.get_str("MPI_TRANSPORT"));   // AUDIT G row 4

    // Barnes-Hut tree configuration
    use_tree = cfg.get_bool("USE_TREE");
    tree_threshold = cfg.get_int("TREE_THRESHOLD");
    tree_theta = cfg.get_double("TREE_THETA");
    tree_n_leaf = cfg.get_int("TREE_N_LEAF");
    tree_n_group = cfg.get_int("TREE_N_GROUP");
    tree_grad_dipole = cfg.get_bool("TREE_GRAD_DIPOLE");

    // Fast Multipole Method configuration
    use_fmm = cfg.get_bool("USE_FMM");
    fmm_threshold = cfg.get_int("FMM_THRESHOLD");
    fmm_order = cfg.get_int("FMM_ORDER");
    fmm_grad_order = cfg.get_int("FMM_GRAD_ORDER");
    fmm_theta = cfg.get_double("FMM_THETA");
    fmm_n_leaf = cfg.get_int("FMM_N_LEAF");
    fmm_grid_rotations = cfg.get_int("FMM_GRID_ROTATIONS");
    const std::string fmm_hhs_str = cfg.get_str("FMM_HHS_MODE");
    if (fmm_hhs_str == "off") fmm_hhs_mode = 0;
    else if (fmm_hhs_str == "depth0_slow") fmm_hhs_mode = 1;
    else if (fmm_hhs_str == "depth0_all") fmm_hhs_mode = 2;
    else if (fmm_hhs_str == "all_depths") fmm_hhs_mode = 3;
    else {
        if (MPIComm::rank() == 0)
            std::fprintf(stderr, "ERROR: unknown FMM_HHS_MODE '%s' (expected off|depth0_slow|depth0_all|all_depths)\n",
                         fmm_hhs_str.c_str());
        return 1;
    }
    const double fmm_sep_pc = cfg.get_double("FMM_MIN_FAR_SEP_PC");
    fmm_min_far_sep = fmm_sep_pc >= 0.0 ? (fmm_sep_pc * g_units.pc_in_code) : 0.0;
    const std::string fmm_pot_str = cfg.get_str("FMM_POTENTIAL");
    if (fmm_pot_str == "off") fmm_potential_mode = 0;
    else if (fmm_pot_str == "auto") fmm_potential_mode = 1;
    else if (fmm_pot_str == "on") fmm_potential_mode = 2;
    else {
        if (MPIComm::rank() == 0)
            std::fprintf(stderr, "ERROR: unknown FMM_POTENTIAL '%s' (expected off|auto|on)\n", fmm_pot_str.c_str());
        return 1;
    }
    const bool domain_decomp = cfg.get_bool("DOMAIN_DECOMP");
    if (domain_decomp && !use_fmm) {
        if (MPIComm::rank() == 0)
            std::fprintf(stderr, "ERROR: DOMAIN_DECOMP = true requires USE_FMM = true (INTEGRATOR = fsi or hhs)\n");
        return 1;
    }
    if (domain_decomp && cfg.get_str("INTEGRATOR") == "hhs" && fmm_hhs_mode == 0) {
        fmm_hhs_mode = 3;  // default DOMAIN_DECOMP + hhs to all_depths LET-FMM
    }
    if (use_fmm) {
        if (use_tree) {
            if (MPIComm::rank() == 0)
                std::fprintf(stderr, "ERROR: USE_FMM and USE_TREE cannot both be enabled\n");
            return 1;
        }
        if (MPIComm::is_distributed() && !domain_decomp && !(cfg.get_str("INTEGRATOR") == "hhs" && fmm_hhs_mode >= 1)) {
            if (MPIComm::rank() == 0)
                std::fprintf(stderr, "ERROR: USE_FMM under MPI requires DOMAIN_DECOMP = true (INTEGRATOR = fsi) or INTEGRATOR = hhs with FMM_HHS_MODE = depth0_slow|depth0_all|all_depths\n");
            return 1;
        }
        if (cfg.get_str("INTEGRATOR") != "fsi" && fmm_hhs_mode == 0) {
            if (MPIComm::rank() == 0)
                std::fprintf(stderr, "ERROR: USE_FMM requires INTEGRATOR = fsi (or INTEGRATOR = hhs with FMM_HHS_MODE = depth0_slow|depth0_all|all_depths)\n");
            return 1;
        }
        if (fmm_order < 1 || fmm_order > 20 || fmm_grad_order == 0 || fmm_grad_order < -1 || fmm_grad_order > fmm_order ||
            !(fmm_theta > 0.0 && fmm_theta < 1.0) || fmm_n_leaf < 1) {
            if (MPIComm::rank() == 0)
                std::fprintf(stderr, "ERROR: invalid FMM parameters (require 1 <= FMM_ORDER <= 20, FMM_GRAD_ORDER in {-1, 1..FMM_ORDER}, 0 < FMM_THETA < 1, FMM_N_LEAF >= 1)\n");
            return 1;
        }
    }
    // Exact tree searches for the HHS time steps and neighbours (gravity/dt_tree.h); forces stay direct
    // Exact tree searches on by default above the measured break-even set sizes (AUDIT F7; results are
    // bit-identical to O(N^2), so only speed changes). Host builds: ~1000-1500 for both searches (32 threads).
    // GPUs (A100): neighbours ~25k, time steps ~30k with component velocities, ~150k with FLYBY_CM_VELOCITY
    // (fewer prunable pairs). GPU values also serve APUs until measured there. With FLYBY_CM_VELOCITY and the
    // tidal-sampling step the 200k cluster ran 4.12 s/step with the tree against 3.96 s without (verify-gpuopt,
    // 2026-10-11), so the c.o.m. threshold sits above 200k.
    constexpr bool host_build = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
    const int dt_default = host_build ? 2048 : (flyby_cm_velocity ? 300000 : 65536);
    tree_dt_min_n = cfg.get_int("TREE_DT_MIN_N");        // -1: the build's default
    if (tree_dt_min_n < 0) tree_dt_min_n = dt_default;
    tree_ngb_min_n = cfg.get_int("TREE_NGB_MIN_N");
    if (tree_ngb_min_n < 0) tree_ngb_min_n = host_build ? 2048 : 4096;
    tree_dt_cpu_max = cfg.get_int("TREE_DT_CPU_MAX");
    tree_dt_vc_fac = cfg.get_double("TREE_DT_VC_FAC");

#ifdef ENABLE_COLLISIONAL
    // ETA_FF/ETA_FB always parsed (used by force kernels even without subsystems)
    g_collisional.eta_ff          = cfg.get_double("ETA_FF");
    g_collisional.eta_fb          = cfg.get_double("ETA_FB");

    // Collisional (unsoftened direct N-body) configuration
    g_collisional.enabled = cfg.get_bool("COLLISIONAL");
    if (g_collisional.enabled && (use_tree || (use_fmm && fmm_hhs_mode == 0))) {
        // Merger compaction re-indexes particles under a built tree, and approximate multipole forces lose
        // exact collisional two-body semantics unless restricted to depth-0 far-field via FMM_HHS_MODE != off
        if (MPIComm::rank() == 0)
            std::fprintf(stderr, "ERROR: %s is not supported with COLLISIONAL = true\n", use_fmm ? "USE_FMM" : "USE_TREE");
        return 1;
    }
    if (g_collisional.enabled) {
        g_collisional.r_ngb           = cfg.get_double("R_NGB");
        g_collisional.r_ngb_max       = cfg.get_double("R_NGB_MAX");
        if (fmm_sep_pc <= -1.5)
            fmm_min_far_sep = std::max(2.0 * std::max(g_collisional.r_ngb, g_collisional.r_ngb_max),
                                       0.2 * g_units.pc_in_code);
        else if (fmm_sep_pc < 0.0)
            fmm_min_far_sep = 2.0 * g_collisional.r_ngb;
        g_collisional.eta_grad        = cfg.get_double("ETA_GRAD");
        g_collisional.eta_jerk        = cfg.get_double("ETA_JERK");
        g_collisional.eta_va          = cfg.get_double("ETA");
        g_collisional.eta_gbs         = cfg.get_double("ETA_GBS");
        g_collisional.eta_pert        = cfg.get_double("ETA_PERT");
        g_collisional.flyby_ngb_cm    = cfg.get_bool("FLYBY_NGB_CM");
        rs.ngb_mass_scaling           = cfg.get_bool("NGB_MASS_SCALING");
        rs.ngb_mref                   = cfg.get_double("NGB_MREF");   // <m> override [Msun] (tests)
        rs.e_ref_set                  = cfg.get_double("E_REF");      // |E0| override (tests)
        g_collisional.ngb_mass_gamma  = cfg.get_double("NGB_MASS_GAMMA");
        g_collisional.weak_split_gamma = cfg.get_double("WEAK_SPLIT_GAMMA");
        g_collisional.subsys_err_tol = cfg.get_double("SUBSYS_ERR_TOL");
        g_collisional.subsys_advance_limit = cfg.get_int("SUBSYS_ADVANCE_LIMIT");
        g_collisional.tidal_step_res  = cfg.get_double("TIDAL_STEP_RES");
        g_collisional.tidal_floor_adapt = cfg.get_bool("TIDAL_FLOOR_ADAPT");
        g_collisional.tidal_step_pert = cfg.get_double("TIDAL_STEP_PERT");
        g_collisional.secular_triples = cfg.get_bool("SECULAR_TRIPLES");
        g_collisional.sdar            = cfg.get_bool("SDAR");
        if (const char* e = std::getenv("NBODY_SDAR")) g_collisional.sdar = std::atoi(e) != 0;
        g_collisional.sdar_kref       = cfg.get_double("SDAR_KREF");
        g_collisional.sdar_c          = cfg.get_double("SDAR_C");
        g_collisional.tde_accretion = cfg.get_double("TDE_ACCRETION_FRACTION");
        g_collisional.coll_mass_loss_c = cfg.get_double("COLL_MASS_LOSS_C");
        g_collisional.bh_merge_max_single = cfg.get_str("BH_MERGE_RADIUS") == "max_single";
        // Gravitational-wave table gw_events.dat (gw_output.h); NBODY_GW_OUTPUT=0: off (tests: identical dynamics)
        g_gw_log.census_tgw = g_units.myr_to_code(cfg.get_double("GW_CENSUS_TGW_MYR"));
        if (const char* e = std::getenv("NBODY_GW_OUTPUT")) g_gw_log.on = std::atoi(e) != 0;
        g_collisional.grad_fresh = cfg.get_bool("GRAD_FRESH");
        g_collisional.gbs_deuflhard = cfg.get_str("GBS_SEQUENCE") == "deuflhard";
        g_collisional.gbs_kmax = cfg.get_int("GBS_KMAX");
        g_collisional.r_ngb_wide = cfg.get_double("NGB_WIDE_FAC") * g_collisional.r_ngb;
        g_collisional.flyby_cm_eps    = cfg.get_double("FLYBY_CM_EPS");
        g_collisional.eta_restart     = cfg.get_double("ETA_RESTART");
        g_collisional.n_orb_secular   = cfg.get_int("N_ORB_SECULAR");
        g_collisional.m_pn            = cfg.get_double("M_PN");
        g_collisional.pn_bh_only      = cfg.get_bool("PN_BH_ONLY");
        g_collisional.pn_order        = cfg.get_int("PN_ORDER");
        g_collisional.pn_frame_com    = cfg.get_str("PN_FRAME") == "com";
        g_collisional.r_escape_rh     = cfg.get_double("R_ESCAPE_RH");
        g_collisional.r_escape_rj     = cfg.get_double("R_ESCAPE_RJ");
        g_collisional.mstar_threshold = cfg.get_int("MSTAR_THRESHOLD");
        g_collisional.mstar_tidal_join = cfg.get_bool("MSTAR_TIDAL_JOIN");
        {   // MSTAR: runtime switch NBODY_MSTAR (default off); needs a build with ENABLE_MSTAR (GPLv3 module)
            const char* e = std::getenv("NBODY_MSTAR");
            const bool want = e && std::atoi(e) != 0;
            g_collisional.mstar = want && mstar_available();
            if (const char* m = std::getenv("NBODY_MSTAR_MAX")) g_collisional.mstar_max = std::atoi(m);
            const char* td = std::getenv("NBODY_MSTAR_TIDE");
            g_collisional.mstar_tide = g_collisional.mstar && td && std::atoi(td) != 0;
            if (g_collisional.mstar_tide && host_subtree_max > 0) {   // the tides need every particle on the device
                if (MPIComm::rank() == 0) std::printf("NBODY_MSTAR_TIDE: host subtrees off (HOST_SUBTREE_MAX = 0)\n");
                host_subtree_max = 0;
            }
            if (want && !g_collisional.mstar && MPIComm::rank() == 0)
                std::printf("WARNING: NBODY_MSTAR=1 ignored: this build has no MSTAR module (cmake -DENABLE_MSTAR=ON)\n");
            else if (g_collisional.mstar && MPIComm::rank() == 0)
                std::printf("MSTAR: groups of %d..%d bodies by MSTAR (KETJU integrator, Kokkos port; device from %d bodies)\n",
                            g_collisional.mstar_threshold, g_collisional.mstar_max, mstar_crossover_n());
        }
        g_collisional.sse_enabled     = cfg.get_bool("SSE_ENABLED");
        g_collisional.sse_metallicity = cfg.get_double("SSE_METALLICITY");
        g_collisional.sse_wind        = cfg.get_str("SSE_WIND_MODEL");
        g_collisional.sse_remnant     = cfg.get_str("SSE_REMNANT_MODEL");
        g_collisional.sse_ppisn       = cfg.get_str("SSE_PPISN_MODEL");
        g_collisional.sse_ecsn        = cfg.get_str("SSE_ECSN_MODEL");
        g_collisional.sse_mxns        = cfg.get_double("SSE_MXNS");
        g_collisional.sse_flbv        = cfg.get_double("SSE_FLBV");
        g_collisional.sse_natal_kicks = cfg.get_str("SSE_NATAL_KICKS");
        g_collisional.kick_seed       = cfg.get_int("PLUMMER_SEED");
        if (g_units.dimensionless && (g_collisional.sse_enabled || g_collisional.pn_order > 0)) {
            if (MPIComm::rank() == 0)
                std::fprintf(stderr, "CONFIG ERROR: UNIT_SYSTEM = nbody (scale-free) cannot be combined with SSE_ENABLED = true or PN_ORDER > 0; set SSE_ENABLED = false and PN_ORDER = 0, or supply UNIT_LENGTH_IN_CM and UNIT_MASS_IN_G\n");
            return 1;
        }
        g_collisional.G = g_units.G;
        g_collisional.compute_derived();

        // Collisional mode requires zero softening
        if (rs.soft_pc > 0.0 && MPIComm::rank() == 0) {
            std::printf("WARNING: COLLISIONAL=true but SOFTENING_PC=%.2e > 0. "
                        "Setting softening to 0.\n", rs.soft_pc);
        }
        rs.soft_pc = 0.0;
    }
#else
    if (cfg.get_bool("COLLISIONAL")) {
        if (MPIComm::rank() == 0)
            std::fprintf(stderr, "CONFIG ERROR: COLLISIONAL = true requires building with -DENABLE_COLLISIONAL=ON\n");
        return 1;
    }
#endif
    const std::string soft_kernel = cfg.get_str("SOFTENING_KERNEL");
    const bool coll_on = cfg.get_bool("COLLISIONAL");
    if (!coll_on && soft_kernel == "spline" && rs.soft_pc > 0.0) {
        if (use_tree || (MPIComm::is_distributed() && !domain_decomp) || cfg.get_str("INTEGRATOR") != "fsi") {
            if (MPIComm::rank() == 0)
                std::fprintf(stderr, "ERROR: SOFTENING_KERNEL = spline requires INTEGRATOR = fsi without USE_TREE (single-rank or DOMAIN_DECOMP = true)\n");
            return 1;
        }
        g_softening = Softening{1, 0.0, 2.8 * rs.soft_pc};
    } else {
        if (use_fmm && !coll_on && rs.soft_pc > 0.0) {
            if (MPIComm::rank() == 0)
                std::fprintf(stderr, "ERROR: USE_FMM with SOFTENING_PC > 0 requires SOFTENING_KERNEL = spline\n");
            return 1;
        }
        g_softening = Softening{0, rs.soft_pc * rs.soft_pc, 0.0};
    }
    return 0;
}
