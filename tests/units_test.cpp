// Unit tests for UnitSystem (src/core/units.h): bitwise astro compatibility, Henon nbody G=1, custom CGS, error guards.
#include "units.h"
#include <cmath>
#include <cstdio>
#include <cstring>

int main() {
    int bad = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
        if (!ok) bad++;
    };

    // 1. Default astro preset: bitwise identical to constants.h
    {
        UnitSystem u;
        const std::string err = u.configure("astro", 0.0, 0.0, 0.0);
        const double g_ref = G_CODE, c_ref = C_CODE, t_ref = TIME_UNIT_MYR, ty_ref = TIME_UNIT_YR;
        const double au_ref = AU_TO_PC, rs_ref = 2.254e-8;
        check("astro configure succeeds", err.empty() && !u.dimensionless && u.name == "astro");
        check("astro G == G_CODE bitwise", std::memcmp(&u.G, &g_ref, sizeof(double)) == 0);
        check("astro c_code == C_CODE bitwise", std::memcmp(&u.c_code, &c_ref, sizeof(double)) == 0);
        check("astro time_unit_myr == TIME_UNIT_MYR bitwise", std::memcmp(&u.time_unit_myr, &t_ref, sizeof(double)) == 0);
        check("astro time_unit_yr == TIME_UNIT_YR bitwise", std::memcmp(&u.time_unit_yr, &ty_ref, sizeof(double)) == 0);
        check("astro au_in_code == AU_TO_PC bitwise", std::memcmp(&u.au_in_code, &au_ref, sizeof(double)) == 0);
        check("astro rsun_in_code == 2.254e-8 bitwise", std::memcmp(&u.rsun_in_code, &rs_ref, sizeof(double)) == 0);
        const double x = 1.6e-3, d1 = u.myr_to_code(x), d2 = x / TIME_UNIT_MYR;
        check("astro myr_to_code(1.6e-3) == 1.6e-3 / TIME_UNIT_MYR bitwise", std::memcmp(&d1, &d2, sizeof(double)) == 0);
        check("astro rejects custom CGS scales", !u.configure("astro", 1e18, 0.0, 0.0).empty());
    }

    // 2. Scale-free Henon N-body units (G = 1)
    {
        UnitSystem u;
        const std::string err = u.configure("nbody", 0.0, 0.0, 0.0);
        check("nbody scale-free configure succeeds", err.empty() && u.dimensionless && u.name == "nbody");
        check("nbody G == 1.0 exact", u.G == 1.0 && u.c_code == 0.0 && u.rsun_in_code == 0.0);
        check("nbody rejects single CGS scale", !u.configure("nbody", PC_TO_CM, 0.0, 0.0).empty());
    }

    // 3. Physically scaled N-body units (G = 1 with L = 1 pc, M = 1000 M_sun)
    {
        UnitSystem u;
        const std::string err = u.configure("nbody", PC_TO_CM, 1000.0 * MSUN_IN_G, 0.0);
        const double v_exp = std::sqrt(G_IAU_CGS * 1000.0 * MSUN_IN_G / PC_TO_CM);
        check("nbody physical-scale configure succeeds", err.empty() && !u.dimensionless && u.G == 1.0);
        check("nbody derived V matches sqrt(G M / L)", std::fabs(u.UnitVelocity_in_cm_per_s / v_exp - 1.0) < 1e-15);
        check("nbody derived c_code > 0", std::fabs(u.c_code - C_CGS / v_exp) / u.c_code < 1e-15);
    }

    // 4. Custom CGS units (kpc, 1e10 M_sun, km/s — GADGET/GIZMO cosmological units)
    {
        UnitSystem u;
        const double L = 1000.0 * PC_TO_CM, M = 1e10 * MSUN_IN_G, V = 1e5;
        const std::string err = u.configure("custom", L, M, V);
        const double g_exp = G_CODE * 1e10 / 1000.0;
        check("custom GADGET units configure succeeds", err.empty() && !u.dimensionless && u.name == "custom");
        check("custom G == 43009.1727...", std::fabs(u.G / g_exp - 1.0) < 1e-15);
        check("custom pc_in_code == 1e-3", std::fabs(u.pc_in_code - 1e-3) < 1e-18);
        check("custom msun_in_code == 1e-10", std::fabs(u.msun_in_code - 1e-10) < 1e-25);
        check("custom rejects missing V", !u.configure("custom", L, M, 0.0).empty());
    }

    std::printf("%d failures\n", bad);
    return bad ? 1 : 0;
}
