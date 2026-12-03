// IC & runtime stellar evolution prescriptions (src/ic_gen/sse.cpp):
//  1. Very massive stars under Rantala et al. (2023), Fig. 9 settings (Vink winds, Fryer 2012 rapid, strong PPISN,
//     Z = 2e-4, 1 Gyr): 100 Msun -> 41.6 Msun BH; 101-130 Msun -> BH capped at <= 45 Msun; 150 Msun -> PISN (kw 15).
//  2. Remnant prescriptions across HURLEY (2000), BELCZYNSKI02, BELCZYNSKI08, FRYER_RAPID (mass gap ~2-5 Msun),
//     FRYER_DELAYED (continuous no-gap remnants filling 2.5-5 Msun), and ELDRIDGE_TOUT: exact formula/branch checks
//     for NS formation, fallback fraction f_fb, mass-gap vs continuous transition, and direct-collapse BHs.
//  3. Electron-capture supernovae (ECSN = ON vs OFF) producing 1.26 Msun NSs with ecsn = true, and Leung+2019
//     MODERATE (40.5 Msun cap) / WEAK (50.0 Msun cap) PPISN prescriptions.
#include "sse.h"
#include <cmath>
#include <cstdio>

int main() {
    int fail = 0;
    auto check = [&](const char* label, double val, double lo, double hi) {
        const bool ok = val >= lo && val <= hi;
        std::printf("%s %-56s = %.6g (in [%.6g, %.6g])\n", ok ? "ok  " : "FAIL", label, val, lo, hi);
        if (!ok) fail++;
    };

    // 1. Rantala et al. (2023) Fig. 9 VMS + FRYER_RAPID + STRONG PPISN
    {
        SSEContext s(0.0002, make_sse_config("VINK", "FRYER_RAPID", "STRONG", "ON", 2.5, 1.5));
        SSEResult r = s.evolve(100.0, 1000.0);
        check("VMS 100 Msun (FRYER_RAPID+STRONG): kw", r.kw, 14, 14);
        check("VMS 100 Msun (FRYER_RAPID+STRONG): BH mass [Msun]", r.mass, 41.5, 41.7);
        for (double m : {101.0, 110.0, 130.0}) {
            r = s.evolve(m, 1000.0);
            char l[64];
            std::snprintf(l, sizeof l, "VMS %.0f Msun: kw", m);
            check(l, r.kw, 14, 14);
            std::snprintf(l, sizeof l, "VMS %.0f Msun: BH mass [Msun]", m);
            check(l, r.mass, 41.6, 45.0 + 1e-9);
        }
        r = s.evolve(150.0, 1000.0);
        check("VMS 150 Msun (PISN): kw (no remnant)", r.kw, 15, 15);
    }

    // 2. HURLEY (2000) linear remnant law: mt = 1.17 + 0.09 * mc, fbfac = 0, mxns = 1.8 default
    {
        SSEContext s_hur(0.02, make_sse_config("HURLEY", "HURLEY", "NONE", "OFF", -1.0, 1.5));
        SSEResult ns = s_hur.evolve(12.0, 500.0);
        check("HURLEY 12 Msun (Z=0.02): NS kw", ns.kw, 13, 13);
        check("HURLEY 12 Msun (Z=0.02): NS mass > 1.17", ns.mass, 1.25, 1.80);
        check("HURLEY 12 Msun (Z=0.02): fbfac == 0", ns.fbfac, 0.0, 0.0);

        SSEContext s_hur_lowz(0.0002, make_sse_config("HURLEY", "HURLEY", "NONE", "OFF", -1.0, 1.5));
        SSEResult bh = s_hur_lowz.evolve(40.0, 500.0);
        check("HURLEY 40 Msun (Z=2e-4): BH kw (> 1.8 Msun)", bh.kw, 14, 14);
        check("HURLEY 40 Msun (Z=2e-4): linear BH mass", bh.mass, 1.8001, 4.0);
        check("HURLEY 40 Msun (Z=2e-4): fbfac == 0", bh.fbfac, 0.0, 0.0);
    }

    // 3. FRYER_RAPID vs FRYER_DELAYED (Fryer et al. 2012, ApJ 749, 91):
    //    FRYER_RAPID creates the lower mass gap (~2-5 Msun: nothing in [2.0, 5.0] across 10-30 Msun progenitors),
    //    whereas FRYER_DELAYED fills the 2.2-5.0 Msun interval continuously via partial fallback.
    {
        SSEContext s_rap(0.001, make_sse_config("VINK", "FRYER_RAPID", "NONE", "OFF", 2.5, 1.5));
        SSEContext s_del(0.001, make_sse_config("VINK", "FRYER_DELAYED", "NONE", "OFF", 2.5, 1.5));

        int rapid_in_gap = 0, delayed_in_gap = 0;
        for (double m = 11.0; m <= 28.0; m += 0.5) {
            SSEResult rr = s_rap.evolve(m, 500.0);
            SSEResult rd = s_del.evolve(m, 500.0);
            if (rr.mass > 2.0 && rr.mass < 5.0) rapid_in_gap++;
            if (rd.mass > 2.2 && rd.mass < 5.0) delayed_in_gap++;
        }
        check("FRYER_RAPID (Z=1e-3, 11-28 Msun): remnants in [2, 5] Msun mass gap", rapid_in_gap, 0, 0);
        check("FRYER_DELAYED (Z=1e-3, 11-28 Msun): remnants filling (2.2, 5) Msun", delayed_in_gap, 4, 40);

        // Low-mass SN (12 Msun): FRYER_RAPID proto-CO 1.0 + fallback vs FRYER_DELAYED proto-CO 1.2/1.3 + fallback
        SSEResult nr = s_rap.evolve(12.0, 500.0);
        SSEResult nd = s_del.evolve(12.0, 500.0);
        check("FRYER_RAPID 12 Msun: NS kw", nr.kw, 13, 13);
        check("FRYER_RAPID 12 Msun: NS grav mass (~1.21 Msun)", nr.mass, 1.10, 1.30);
        check("FRYER_DELAYED 12 Msun: NS kw", nd.kw, 13, 13);
        check("FRYER_DELAYED 12 Msun: NS grav mass > FRYER_RAPID", nd.mass - nr.mass, 0.10, 0.30);

        // Direct collapse (45 Msun at Z=1e-3, mc > 11): both rapid and delayed have full fallback (fbfac = 1)
        // and give identical 0.9 * M_presn BH mass
        SSEResult br = s_rap.evolve(45.0, 500.0);
        SSEResult bd = s_del.evolve(45.0, 500.0);
        check("FRYER_RAPID 45 Msun: direct-collapse fbfac == 1", br.fbfac, 1.0 - 1e-12, 1.0 + 1e-12);
        check("FRYER_DELAYED 45 Msun: direct-collapse fbfac == 1", bd.fbfac, 1.0 - 1e-12, 1.0 + 1e-12);
        check("FRYER_RAPID vs FRYER_DELAYED 45 Msun: |dM_BH|", std::fabs(br.mass - bd.mass), 0.0, 1e-12);
    }

    // 4. BELCZYNSKI02 vs BELCZYNSKI08:
    //    - Low-mass FeNi core (12 Msun, mc < 4.82): B02 uses linear mcx(mc), B08 uses fixed baryonic mcx = 1.5 Msun
    //      -> Lattimer-Yahil grav mass (-1 + sqrt(1 + 0.3*1.5))/0.15 = 1.36108 Msun.
    //    - Intermediate CO core (5 < mc < 7.6, ~22 Msun at Z=1e-3): partial fallback 0 < fbfac < 1, differing proto-cores.
    //    - High-mass CO core (mc >= 7.6, 40 Msun at Z=1e-3): full fallback fbfac = 1, identical 0.9 * M_presn BHs.
    {
        SSEContext s_b02(0.001, make_sse_config("VINK", "BELCZYNSKI02", "NONE", "OFF", 2.5, 1.5));
        SSEContext s_b08(0.001, make_sse_config("VINK", "BELCZYNSKI08", "NONE", "OFF", 2.5, 1.5));

        SSEResult n02 = s_b02.evolve(12.0, 500.0);
        SSEResult n08 = s_b08.evolve(12.0, 500.0);
        const double b08_expected_ns = (-1.0 + std::sqrt(1.0 + 0.3 * 1.5)) / 0.15;
        check("BELCZYNSKI02 12 Msun: NS kw", n02.kw, 13, 13);
        check("BELCZYNSKI02 12 Msun: NS fbfac == 0", n02.fbfac, 0.0, 0.0);
        check("BELCZYNSKI08 12 Msun: NS exact m_grav(1.5)", n08.mass, b08_expected_ns - 1e-9, b08_expected_ns + 1e-9);
        check("BELCZYNSKI02 vs BELCZYNSKI08 12 Msun: distinct FeNi core mass", std::fabs(n02.mass - n08.mass), 0.02, 0.30);

        SSEResult p02 = s_b02.evolve(22.0, 500.0);
        SSEResult p08 = s_b08.evolve(22.0, 500.0);
        check("BELCZYNSKI02 22 Msun: partial fallback fbfac in (0, 1)", p02.fbfac, 0.05, 0.95);
        check("BELCZYNSKI08 22 Msun: partial fallback fbfac == B02 fbfac", std::fabs(p08.fbfac - p02.fbfac), 0.0, 1e-12);
        check("BELCZYNSKI02 vs BELCZYNSKI08 22 Msun: distinct remnant mass", std::fabs(p08.mass - p02.mass), 0.01, 2.0);

        SSEResult h02 = s_b02.evolve(40.0, 500.0);
        SSEResult h08 = s_b08.evolve(40.0, 500.0);
        check("BELCZYNSKI02 40 Msun: BH kw", h02.kw, 14, 14);
        check("BELCZYNSKI02 40 Msun: full fallback fbfac == 1", h02.fbfac, 1.0 - 1e-12, 1.0 + 1e-12);
        check("BELCZYNSKI02 vs BELCZYNSKI08 40 Msun: identical direct-collapse BH", std::fabs(h02.mass - h08.mass), 0.0, 1e-12);
    }

    // 5. ECSN (ON vs OFF) and PPISN (MODERATE 40.5 Msun vs WEAK 50.0 Msun caps, Leung+2019)
    {
        SSEContext s_ecsn_on(0.02, make_sse_config("HURLEY", "FRYER_RAPID", "NONE", "ON", 2.5, 1.5));
        SSEContext s_ecsn_off(0.02, make_sse_config("HURLEY", "FRYER_RAPID", "NONE", "OFF", 2.5, 1.5));
        int n_ecsn = 0;
        for (double m = 7.5; m <= 9.5; m += 0.1) {
            SSEResult r = s_ecsn_on.evolve(m, 500.0);
            if (r.ecsn) {
                n_ecsn++;
                check("ECSN star: kw == 13 and m == 1.26 Msun", (r.kw == 13 ? r.mass : -1.0), 1.26 - 1e-12, 1.26 + 1e-12);
            }
            SSEResult r_off = s_ecsn_off.evolve(m, 500.0);
            if (r_off.ecsn) fail++;
        }
        check("ECSN window (Z=0.02, 7.5-9.5 Msun): count >= 1", n_ecsn, 1, 25);

        SSEContext s_mod(0.0002, make_sse_config("VINK", "FRYER_DELAYED", "MODERATE", "OFF", 2.5, 1.5));
        SSEContext s_weak(0.0002, make_sse_config("VINK", "FRYER_DELAYED", "WEAK", "OFF", 2.5, 1.5));
        SSEResult r_mod = s_mod.evolve(115.0, 500.0);
        SSEResult r_weak = s_weak.evolve(115.0, 500.0);
        check("PPISN MODERATE 115 Msun: capped at 40.5 Msun", r_mod.mass, 40.5 - 1e-9, 40.5 + 1e-9);
        check("PPISN WEAK 115 Msun: capped at 50.0 Msun", r_weak.mass, 50.0 - 1e-9, 50.0 + 1e-9);
    }

    return fail ? 1 : 0;
}
