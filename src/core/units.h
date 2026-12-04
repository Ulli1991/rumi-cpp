#pragma once
// First-class unit system for RUMI++ (GADGET-4 / GIZMO CGS triplet + Henon N-body preset).
//
// Presets (UNIT_SYSTEM):
//   - "astro" (default): UnitLength = 1 pc (3.08567758e18 cm), UnitMass = 1 M_sun (1.9884099e33 g),
//     UnitVelocity = 1 km/s (1e5 cm/s). Preserves G = G_CODE, c = C_CODE, and time_unit_myr = TIME_UNIT_MYR
//     to the last bit for bitwise backward compatibility with all existing runs and regression pins.
//   - "nbody": dimensionless Henon / N-body units with G = 1. Pure scale-free (dimensionless = true) when
//     no CGS scales are supplied; if two physical CGS scales (e.g. UNIT_LENGTH_IN_CM and UNIT_MASS_IN_G)
//     are supplied, derives the third from G = 1 and enables physical CGS conversions.
//   - "custom": derives G, c, and all astronomical conversions from explicit
//     (UNIT_LENGTH_IN_CM, UNIT_MASS_IN_G, UNIT_VELOCITY_IN_CM_PER_S).

#include "constants.h"
#include <cmath>
#include <string>

// Physical CGS constants consistent with IAU 2015 nominal GM_sun (constants.h)
constexpr double C_CGS       = C_CODE * 1e5;                           // 2.99792458e10 cm/s
constexpr double G_IAU_CGS   = G_CODE * PC_TO_CM * 1e10 / MSUN_IN_G;   // cm^3 g^-1 s^-2 (matches G_CODE at astro defaults)
constexpr double SEC_PER_YR  = 31557600.0;                             // Julian year (365.25 d) in seconds
constexpr double SEC_PER_MYR = 3.15576e13;                             // 1 Myr in seconds
constexpr double RSUN_IN_PC  = 2.254e-8;                               // R_sun in pc (mergers.cpp convention)
constexpr double RSUN_IN_CM  = RSUN_IN_PC * PC_TO_CM;                  // R_sun in cm

struct UnitSystem {
    std::string name = "astro";
    bool dimensionless = false;

    // GADGET-4 / GIZMO CGS base and derived units
    double UnitLength_in_cm         = PC_TO_CM;
    double UnitMass_in_g            = MSUN_IN_G;
    double UnitVelocity_in_cm_per_s = 1e5;
    double UnitTime_in_s            = PC_TO_CM / 1e5;
    double UnitDensity_in_cgs       = MSUN_IN_G / (PC_TO_CM * PC_TO_CM * PC_TO_CM);
    double UnitEnergy_in_cgs        = MSUN_IN_G * 1e5 * 1e5;

    // Code-unit physical constants & astronomical conversion factors
    double G             = G_CODE;
    double c_code        = C_CODE;
    double time_unit_myr = TIME_UNIT_MYR;   // 1 code TU in Myr (1.0 in dimensionless nbody mode)
    double time_unit_yr  = TIME_UNIT_YR;    // 1 code TU in yr  (1.0 in dimensionless nbody mode)
    double pc_in_code    = 1.0;             // 1 pc in code length units
    double au_in_code    = AU_TO_PC;        // 1 AU in code length units
    double msun_in_code  = 1.0;             // 1 M_sun in code mass units
    double rsun_in_code  = RSUN_IN_PC;      // 1 R_sun in code length units (0 in dimensionless nbody mode)
    double kms_in_code   = 1.0;             // 1 km/s in code velocity units

    // Conversions (keep division by time_unit_myr so astro mode is bitwise identical to x / TIME_UNIT_MYR)
    double myr_to_code(double t_myr)  const { return t_myr / time_unit_myr; }
    double code_to_myr(double t_code) const { return t_code * time_unit_myr; }
    double yr_to_code(double t_yr)    const { return t_yr / time_unit_yr; }
    double code_to_yr(double t_code)  const { return t_code * time_unit_yr; }
    double pc_to_code(double x_pc)    const { return pc_in_code == 1.0 ? x_pc : x_pc * pc_in_code; }
    double code_to_pc(double x_code)  const { return pc_in_code == 1.0 ? x_code : x_code / pc_in_code; }
    double au_to_code(double x_au)    const { return x_au * au_in_code; }
    double code_to_au(double x_code)  const { return x_code / au_in_code; }
    double msun_to_code(double m)     const { return msun_in_code == 1.0 ? m : m * msun_in_code; }
    double code_to_msun(double m)     const { return msun_in_code == 1.0 ? m : m / msun_in_code; }
    double rsun_to_code(double r)     const { return r * rsun_in_code; }
    double kms_to_code(double v_kms)  const { return kms_in_code == 1.0 ? v_kms : v_kms * kms_in_code; }

    void set_from_cgs(const std::string& sys_name, double L, double M, double V, double G_override = -1.0) {
        name = sys_name;
        dimensionless = false;
        UnitLength_in_cm = L;
        UnitMass_in_g = M;
        UnitVelocity_in_cm_per_s = V;
        UnitTime_in_s = L / V;
        UnitDensity_in_cgs = M / (L * L * L);
        UnitEnergy_in_cgs = M * V * V;
        G = G_override > 0.0 ? G_override : (G_IAU_CGS * M / (L * V * V));
        c_code = C_CGS / V;
        time_unit_yr = UnitTime_in_s / SEC_PER_YR;
        time_unit_myr = UnitTime_in_s / SEC_PER_MYR;
        pc_in_code = PC_TO_CM / L;
        au_in_code = (AU_TO_PC * PC_TO_CM) / L;
        msun_in_code = MSUN_IN_G / M;
        rsun_in_code = RSUN_IN_CM / L;
        kms_in_code = 1e5 / V;
    }

    // Configure from config parameters; returns "" on success or an error description on invalid combination.
    std::string configure(const std::string& sys, double L_cm, double M_g, double V_cms) {
        if (sys == "astro") {
            if ((L_cm > 0.0 && L_cm != PC_TO_CM) || (M_g > 0.0 && M_g != MSUN_IN_G) ||
                (V_cms > 0.0 && V_cms != 1e5)) {
                return "UNIT_SYSTEM = astro uses fixed (pc, M_sun, km/s); set UNIT_SYSTEM = custom to override UNIT_*_IN_*";
            }
            *this = UnitSystem();
            return "";
        }
        if (sys == "nbody") {
            const int n_set = (L_cm > 0.0 ? 1 : 0) + (M_g > 0.0 ? 1 : 0) + (V_cms > 0.0 ? 1 : 0);
            if (n_set == 0) {
                name = "nbody";
                dimensionless = true;
                UnitLength_in_cm = 1.0;
                UnitMass_in_g = 1.0;
                UnitVelocity_in_cm_per_s = 1.0;
                UnitTime_in_s = 1.0;
                UnitDensity_in_cgs = 1.0;
                UnitEnergy_in_cgs = 1.0;
                G = 1.0;
                c_code = 0.0;
                time_unit_myr = 1.0;
                time_unit_yr = 1.0;
                pc_in_code = 1.0;
                au_in_code = 1.0;
                msun_in_code = 1.0;
                rsun_in_code = 0.0;
                kms_in_code = 1.0;
                return "";
            }
            if (n_set == 1) {
                return "UNIT_SYSTEM = nbody with physical scaling requires two CGS scales (e.g. UNIT_LENGTH_IN_CM and UNIT_MASS_IN_G) to fix V from G = 1";
            }
            if (n_set == 2) {
                if (L_cm > 0.0 && M_g > 0.0) V_cms = std::sqrt(G_IAU_CGS * M_g / L_cm);
                else if (L_cm > 0.0 && V_cms > 0.0) M_g = L_cm * V_cms * V_cms / G_IAU_CGS;
                else L_cm = G_IAU_CGS * M_g / (V_cms * V_cms);
                set_from_cgs("nbody", L_cm, M_g, V_cms, 1.0);
                return "";
            }
            const double G_chk = G_IAU_CGS * M_g / (L_cm * V_cms * V_cms);
            if (std::fabs(G_chk - 1.0) > 1e-6) {
                return "UNIT_SYSTEM = nbody requires G = 1; supply zero CGS scales (scale-free), two CGS scales, or use UNIT_SYSTEM = custom";
            }
            set_from_cgs("nbody", L_cm, M_g, V_cms, 1.0);
            return "";
        }
        if (sys == "custom") {
            if (!(L_cm > 0.0 && M_g > 0.0 && V_cms > 0.0)) {
                return "UNIT_SYSTEM = custom requires positive UNIT_LENGTH_IN_CM, UNIT_MASS_IN_G, and UNIT_VELOCITY_IN_CM_PER_S";
            }
            set_from_cgs("custom", L_cm, M_g, V_cms);
            return "";
        }
        return "unknown UNIT_SYSTEM '" + sys + "' (expected astro, nbody, or custom)";
    }
};

inline UnitSystem g_units;
