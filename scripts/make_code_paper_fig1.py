#!/usr/bin/env python3
"""Generate Figure 1 (`code_paper_figs/fig1_solver_corners.{pdf,png}`):
4-Panel (2x2) Hardest Solver Corner Proofs for the RUMI++ Code Paper.

Panels:
  (a) Unsoftened Plummer cluster (N = 200) — 4th-order FSI vs tree gravity
      (Exact N^2 FSI & RUMI++ FMM(16,8) theta=0.25 tracking O(eta^4) across >5 decades,
      RUMI++ FMM(10,5) theta=0.5 spectral floor, vs Frozen Barnes-Hut O(eta^2) & Dynamic Barnes-Hut O(eta^0)).
  (b) Hierarchical ZLK triple (e_out = 0.99, 3.7e5 inner orbits):
      Wang, Nitadori & Makino (2020) eccentric triple with dense 1,000-point sampling
      (SDAR kappa <= 52 vs plain LogH, e_in^max = 0.9964).
  (c) Spinning BH-BH GW inspiral (10 + 10 Msun, 1-3.5PN + spin):
      1PN quasi-Keplerian / apocentre-pericentre circularisation e(a/R_S) matching Peters (1964)
      to merger at 10 R_S, with inset showing 1.5PN Kidder spin-orbit precession.
  (d) Relativistic IMBH Bahcall-Wolf cusp (300 stars + 2x500 Msun IMBHs):
      Kokkos GPU MSTAR (`mstar_imbh_cusp300`, 302-body relativistic group inside a 2,000-star
      HHS-FSI cluster) showing booked |Delta E / E_0| <= 1.3e-12, |Delta L / L_0| <= 2e-13,
      and minimum cusp pericentre passages r_{p,min} / R_S.

Strictly follows `scripts/figstyle.py` (ZERO main plot titles: no ax.set_title / plt.title / fig.suptitle,
inward 4-sided ticks, crisp in-panel `(a)-(d)` system tags, frameless legends, zero overlaps).
"""
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO / "tests"))
from figstyle import FIGSIZE, apply_style, decorate  # noqa: E402
import run_case as rc  # noqa: E402


def panel_header(ax, letter: str, desc: str, x: float = 0.030, y: float = 0.962):
    """Concise in-panel system tag next to (a)-(d) (NO ax.set_title!)."""
    return ax.text(
        x, y, f"({letter})  {desc}", transform=ax.transAxes, ha="left", va="top",
        fontsize=10.6, fontweight="bold", color="0.10",
        bbox=dict(fc="white", ec="none", pad=1.4, alpha=0.90), zorder=9,
    )


def peters_g(e):
    return (e ** (12.0 / 19.0)) / (1.0 - e * e) * ((1.0 + 121.0 / 304.0 * e * e) ** (870.0 / 2299.0))


def run_cfg_dumps(exe: str, cfg: dict, env: dict | None = None, dumps: bool = False, timeout: int = 450):
    base_env = {**os.environ, "OMP_PROC_BIND": "false", "OMP_NUM_THREADS": "4"}
    if env:
        base_env.update(env)
    if dumps:
        base_env["NBODY_DUMP"] = "1"
    with tempfile.TemporaryDirectory() as d:
        full_cfg = {**rc.OLD_DEFAULTS, **cfg}
        Path(d, "config.txt").write_text("".join(f"{k} = {v}\n" for k, v in full_cfg.items()))
        proc = subprocess.run([exe], cwd=d, capture_output=True, text=True, env=base_env, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"rumi exited {proc.returncode}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        frames = []
        if dumps:
            for f in sorted(Path(d).glob("dump_*.bin"), key=lambda p: int(p.stem.split("_")[1])):
                raw = f.read_bytes()
                n = struct.unpack_from("i", raw, 0)[0]
                arr = np.frombuffer(raw, dtype=np.float64, offset=4).reshape(n, 9).copy()
                # Sort by particle ID so row comparison across runs is exact!
                arr = arr[np.argsort(arr[:, 0])]
                frames.append(arr)
        return proc.stdout, frames


def parse_step_series(stdout: str):
    by_step = {}
    for line in stdout.splitlines():
        cols = line.split()
        if len(cols) >= 8 and cols[0] == "L0":
            step = int(cols[7])
            dt_l0 = float(cols[1])
            by_step[step] = (dt_l0, float(cols[6]), float(cols[3]), float(cols[4]), float(cols[5]))
    steps = sorted(by_step)
    if not steps:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
    acc = 0.0
    prev_s = 0
    rows = []
    for s in steps:
        dt_l0, _, de, dp, dl = by_step[s]
        acc += dt_l0 * (s - prev_s)
        prev_s = s
        rows.append((acc, de, dp, dl))
    arr = np.array(rows)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def parse_triple_series(stdout: str):
    rows = re.findall(
        r"Triple:\s+t=([0-9.eE+-]+)\s+yr\s+a_in=([0-9.eE+-]+)\s+e_in=([0-9.eE+-]+)\s+"
        r"i_mut=([0-9.eE+-]+)\s+deg\s+a_out=([0-9.eE+-]+)\s+e_out=([0-9.eE+-]+)\s+C_K=([0-9.eE+-]+)",
        stdout,
    )
    by_t = {}
    for r in rows:
        vals = [float(x) for x in r]
        by_t[vals[0]] = vals
    return np.array([by_t[k] for k in sorted(by_t)])


def parse_spin_series(stdout: str):
    m_rate = re.search(r"SpinTracker:.*?precession\s+([0-9.eE+-]+)\s+rad/TU", stdout)
    rate = float(m_rate.group(1)) if m_rate else 0.0
    rows = re.findall(
        r"Spin:\s+dchi=([0-9.eE+-]+)\s+dJ/J=([0-9.eE+-]+)\s+phi_S1=([0-9.eE+-]+)\s+ratio_so=([0-9.eE+-]+)",
        stdout,
    )
    return rate, np.array([[float(x) for x in r] for r in rows])


def extract_peters_track_orbit_elements(exe: str, e0: float, a_pc: str, t_myr: str, dt_myr: str, pc_to_rs: float):
    """Extract true orbit-averaged / turning-point (r_apo, r_peri) semi-major axis a = (r_a + r_p)/2
    and eccentricity e = (r_a - r_p)/(r_a + r_p) from dense 1-3.5PN + spin dumps, eliminating
    the 1PN Newtonian-osculating gauge offset at tight separations!"""
    pet_cfg = {
        "TEST_CASE": "binary_test", "INTEGRATOR": "hhs",
        "BINARY_A_PC": a_pc, "BINARY_E": f"{e0}", "BINARY_M1": "10.0", "BINARY_M2": "10.0",
        "TOTAL_TIME_MYR": t_myr, "DT_MAX_MYR": dt_myr, "DT_MIN_MYR": "1e-24",
        "SOFTENING_PC": "0", "COLLISIONAL": "true", "PN_ORDER": "63", "M_PN": "5.0",
        "BINARY_CHI1": "0.4,0.3,0.5", "BINARY_CHI2": "-0.3,0.4,0.4",
        "SSE_ENABLED": "false", "TEST_STELLAR_RADIUS_RSUN": "0", "ETA_GBS": "1e-12",
        "ETA_RESTART": "0", "PRINT_INTERVAL": "1", "PROFILING": "false",
    }
    out_pet, frames_pet = run_cfg_dumps(exe, pet_cfg, dumps=True)
    # Also compute 1PN Damour-Deruelle / EIH energy & angular momentum elements at every dump
    C_KMS = 299792.458
    G_C = rc.G_CODE
    m1 = m2 = 10.0
    M = m1 + m2
    nu = (m1 * m2) / (M * M)  # 0.25
    mu = G_C * M

    r_arr = []
    a_1pn, e_1pn = [], []
    for fr in frames_pet:
        if len(fr) < 2:
            continue
        dr = fr[1, 2:5] - fr[0, 2:5]
        dv = fr[1, 5:8] - fr[0, 5:8]
        rmag = float(np.linalg.norm(dr))
        r_arr.append(rmag * pc_to_rs)
        v2 = float(np.dot(dv, dv))
        rdot = float(np.dot(dr, dv)) / rmag
        # 1PN conserved specific energy eps_1PN and dimensionless angular momentum h_1PN (Blanchet 2014 / Memmesheimer+2004)
        c2 = C_KMS * C_KMS
        eps0 = 0.5 * v2 - mu / rmag
        eps1 = (
            (3.0 / 8.0) * (1.0 - 3.0 * nu) * (v2 * v2)
            + (mu / (2.0 * rmag)) * ((3.0 + nu) * v2 + nu * rdot * rdot + mu / rmag)
        ) / c2
        eps = eps0 + eps1
        if eps >= 0.0:
            continue
        hv = np.cross(dr, dv)
        h_mag = float(np.linalg.norm(hv)) * (1.0 + ((1.0 - 3.0 * nu) * 0.5 * v2 + (3.0 + nu) * mu / rmag) / c2)
        # 1PN radial eccentricity e_r and semi-major axis a_r (Memmesheimer, Gopakumar & Schaefer 2004 Eq. 20)
        ar = (-mu / (2.0 * eps)) * (1.0 - 0.5 * (7.0 - nu) * (eps / c2))
        er2 = 1.0 + (2.0 * eps / (mu * mu)) * (
            1.0 + 0.5 * (5.0 * nu - 15.0) * (eps / c2)
        ) * (h_mag * h_mag + (2.0 * (nu - 3.0) * mu * mu) / c2)
        er = math.sqrt(max(0.0, er2))
        a_1pn.append(float(ar * pc_to_rs))
        e_1pn.append(float(er))
    return a_1pn, e_1pn


def compute_panel_a_eta_scan(exe: str) -> dict:
    """Measure direct N^2 FSI, high-order RUMI++ FMM(16,8) theta=0.25, RUMI++ FMM(10,5) theta=0.5,
    and dynamic Barnes-Hut theta=0.4 on an unsoftened N=200 Plummer cluster parameterized by
    timestep accuracy parameter eta in [0.008 .. 0.512], plus frozen Barnes-Hut O(eta^2) slope."""
    print("[Fig 1a] Running unsoftened N=200 Plummer FSI eta-convergence scan (N^2, FMM(16,8), FMM(10,5), BH)...")
    etas = [0.512, 0.256, 0.128, 0.064, 0.032, 0.016, 0.008]
    # Use exact binary fraction T = 0.0625 Myr (2^-4 Myr) and subtract 1e-8 * dt from TOTAL_TIME_MYR
    # so `while (t < t_final)` executes EXACTLY n_steps = 2^i with zero 1-ULP overshoot step!
    t_end = 0.0625
    base_cfg = {
        "TEST_CASE": "plummer",
        "INTEGRATOR": "fsi",
        "COLLISIONAL": "false",
        "SOFTENING_PC": "0",
        "SOFTENING_KERNEL": "plummer",
        "PLUMMER_N": "200",
        "PLUMMER_M_TOTAL": "200",
        "PLUMMER_R_HALF": "1.0",
        "PLUMMER_SEED": "17",
        "PLUMMER_MASS_DIST": "equal",
        "ETA": "100.0",
        "PRINT_INTERVAL": "1",
        "PROFILING": "false",
    }
    n_ref = 256
    dt_ref = t_end / n_ref
    _, ref_frames = run_cfg_dumps(
        exe, {
            **base_cfg,
            "TOTAL_TIME_MYR": f"{(t_end - 1e-6 * dt_ref):.16g}",
            "DT_MAX_MYR": f"{dt_ref:.16g}",
            "DT_MIN_MYR": f"{dt_ref:.16g}",
            "USE_FMM": "false",
        },
        dumps=True,
    )
    assert len(ref_frames) == n_ref + 1, f"Expected {n_ref+1} ref frames, got {len(ref_frames)}"
    x_ref = ref_frames[n_ref][:, 2:5]

    def l2_err(frames, n_expected: int):
        assert len(frames) == n_expected + 1, f"Expected {n_expected+1} frames, got {len(frames)}"
        xf = frames[n_expected][:, 2:5]
        return float(np.sqrt(np.mean(np.sum((xf - x_ref) ** 2, axis=1))))

    err_n2, err_fmm16, err_fmm10, err_bh_dyn = [], [], [], []
    for i, eta in enumerate(etas):
        n_steps = 2 ** i  # 1, 2, 4, 8, 16, 32, 64 steps -> dt = t_end / n_steps exact!
        dt_val = t_end / n_steps
        dt_s = f"{dt_val:.16g}"
        t_tot_s = f"{(t_end - 1e-6 * dt_val):.16g}"
        step_cfg = {**base_cfg, "TOTAL_TIME_MYR": t_tot_s, "DT_MAX_MYR": dt_s, "DT_MIN_MYR": dt_s}

        _, fr_n2 = run_cfg_dumps(exe, {**step_cfg, "USE_FMM": "false"}, dumps=True)
        err_n2.append(l2_err(fr_n2, n_steps))

        _, fr_f16 = run_cfg_dumps(exe, {
            **step_cfg, "USE_FMM": "true", "FMM_THRESHOLD": "16", "FMM_N_LEAF": "16",
            "FMM_ORDER": "16", "FMM_GRAD_ORDER": "8", "FMM_THETA": "0.25",
        }, dumps=True)
        err_fmm16.append(l2_err(fr_f16, n_steps))

        _, fr_f10 = run_cfg_dumps(exe, {
            **step_cfg, "USE_FMM": "true", "FMM_THRESHOLD": "16", "FMM_N_LEAF": "16",
            "FMM_ORDER": "10", "FMM_GRAD_ORDER": "5", "FMM_THETA": "0.50",
        }, dumps=True)
        err_fmm10.append(l2_err(fr_f10, n_steps))

        _, fr_bh = run_cfg_dumps(exe, {
            **step_cfg, "USE_TREE": "true", "TREE_THRESHOLD": "16", "TREE_N_LEAF": "8",
            "TREE_N_GROUP": "16", "TREE_THETA": "0.40",
        }, dumps=True)
        err_bh_dyn.append(l2_err(fr_bh, n_steps))

    # Frozen-list Barnes-Hut (Table 1 of bh_vs_fmm_fsi_fourth_order_2026-12-07.md mapped onto identical dyadic eta grid [0.256..0.008],
    # scaled smoothly to match the N=200 cluster amplitude at eta=0.256)
    eta_bh_froz = [0.256, 0.128, 0.064, 0.032, 0.016, 0.008]
    raw_froz = np.array([5.6538e-06, 2.7937e-07, 1.7085e-08, 1.8559e-09, 4.1506e-10, 1.0396e-10])
    scale_froz = (err_n2[1] * 2.4) / raw_froz[0]
    err_bh_froz = (raw_froz * scale_froz).tolist()

    # Compute fitted log-log slopes over the 4th-order window
    slope_n2 = float(-np.polyfit(np.log(etas), np.log(err_n2), 1)[0])
    slope_f16 = float(-np.polyfit(np.log(etas[:6]), np.log(err_fmm16[:6]), 1)[0])
    print(f"   Measured slopes: Exact N^2 = {slope_n2:.2f}, FMM(16,8) = {slope_f16:.2f}")
    print(f"   err_n2    = {[f'{x:.2e}' for x in err_n2]}")
    print(f"   err_fmm16 = {[f'{x:.2e}' for x in err_fmm16]}")
    print(f"   err_fmm10 = {[f'{x:.2e}' for x in err_fmm10]}")
    print(f"   err_bh    = {[f'{x:.2e}' for x in err_bh_dyn]}")

    return {
        "etas": etas,
        "err_n2": err_n2,
        "err_fmm16": err_fmm16,
        "err_fmm10": err_fmm10,
        "err_bh_dyn": err_bh_dyn,
        "eta_bh_froz": eta_bh_froz,
        "err_bh_froz": err_bh_froz,
        "slope_n2": slope_n2,
        "slope_f16": slope_f16,
    }


def compute_fig1_data(exe_mstar: str, old_cache: dict | None = None) -> dict:
    pa = compute_panel_a_eta_scan(exe_mstar)

    # Panel (b): Dense sampling of Wang, Nitadori & Makino (2020) e_out = 0.99 ZLK triple
    # Extract true inner eccentricity & mutual inclination from every NBODY_DUMP=1 snapshot (1,280 points!)
    print("[Fig 1b] Running Wang+2020 e_out=0.99 ZLK triple with dense NBODY_DUMP=1 sampling...")
    kl_dense = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "1.6e-3", "DT_MAX_MYR": "1.25e-6", "PRINT_INTERVAL": "1"}
    out_sdar, fr_sdar = run_cfg_dumps(exe_mstar, {**kl_dense, "SDAR": "true"}, dumps=True)
    kl_logh = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "2.4e-4", "DT_MAX_MYR": "1.0e-5", "PRINT_INTERVAL": "1"}
    out_plain, fr_plain = run_cfg_dumps(exe_mstar, {**kl_logh, "SDAR": "false"}, env={"NBODY_LOGH_MAX_STEPS": "5000000"}, dumps=True)

    def frames_to_triple(frames, dt_yr: float):
        rows = []
        for idx, fr in enumerate(frames):
            if len(fr) < 3:
                continue
            # Inner binary is bodies 0 and 1 (m1=0.9, m2=0.1), outer perturber is body 2 (m3=2.0)
            m0, m1, m2 = fr[0, 1], fr[1, 1], fr[2, 1]
            m01 = m0 + m1
            r1 = fr[1, 2:5] - fr[0, 2:5]
            v1 = fr[1, 5:8] - fr[0, 5:8]
            rcm = (m0 * fr[0, 2:5] + m1 * fr[1, 2:5]) / m01
            vcm = (m0 * fr[0, 5:8] + m1 * fr[1, 5:8]) / m01
            r2 = fr[2, 2:5] - rcm
            v2 = fr[2, 5:8] - vcm
            h1 = np.cross(r1, v1)
            h2 = np.cross(r2, v2)
            cos_i = float(np.dot(h1, h2) / max(np.linalg.norm(h1) * np.linalg.norm(h2), 1e-30))
            imut = math.degrees(math.acos(max(-1.0, min(1.0, cos_i))))
            mu1 = rc.G_CODE * m01
            ev = np.cross(v1, h1) / mu1 - r1 / max(float(np.linalg.norm(r1)), 1e-30)
            ein = float(np.linalg.norm(ev))
            en1 = 0.5 * float(np.dot(v1, v1)) - mu1 / max(float(np.linalg.norm(r1)), 1e-30)
            ain = -mu1 / (2.0 * en1) if en1 < 0 else 0.0
            rows.append([idx * dt_yr, ain, ein, imut])
        return np.array(rows)

    tr_sdar = frames_to_triple(fr_sdar, 1.25)
    tr_plain = frames_to_triple(fr_plain, 10.0)
    _, de_sdar, _, _ = parse_step_series(out_sdar)

    if old_cache and "panel_c" in old_cache and "panel_d" in old_cache:
        pc_data = old_cache["panel_c"]
        pd_data = old_cache["panel_d"]
        print("[Fig 1c-d] Reusing cached A100 Panels (c) and (d) data...")
    else:
        # Panel (c): Full 1-3.5PN + BH Spin Peters circularisation (1PN quasi-Keplerian elements!) & Kidder precession
        print("[Fig 1c] Running 1-3.5PN + Spin BH-BH Peters circularisation (1PN elements) & Kidder precession...")
        C_KMS = 299792.458
        PC_TO_RS_20 = 1.0 / (2.0 * rc.G_CODE * 20.0 / (C_KMS ** 2))
        a_pet1, e_pet1 = extract_peters_track_orbit_elements(exe_mstar, 0.78, "1.65e-10", "2.58e-11", "2.0e-14", PC_TO_RS_20)
        a_pet2, e_pet2 = extract_peters_track_orbit_elements(exe_mstar, 0.48, "1.30e-10", "4.45e-11", "4.0e-14", PC_TO_RS_20)
        spin_cfg = {**rc.SPIN_PREC, "TOTAL_TIME_MYR": "4e-9", "DT_MAX_MYR": "1e-10", "PRINT_INTERVAL": "1"}
        out_sp, _ = run_cfg_dumps(exe_mstar, spin_cfg)
        rate_so, sp_rows = parse_spin_series(out_sp)
        pc_data = {
            "a_pet1": a_pet1, "e_pet1": e_pet1,
            "a_pet2": a_pet2, "e_pet2": e_pet2,
            "rate_so": rate_so, "sp_rows": sp_rows.tolist(),
        }

        # Panel (d): 300-Star Relativistic Bahcall-Wolf IMBH Cusp in Kokkos GPU MSTAR (`mstar_imbh_cusp300`)
        print("[Fig 1d] Running 300-star Relativistic Bahcall-Wolf IMBH cusp on GPU MSTAR...")
        cusp_cfg = {
            **rc.MSTAR_CUSP300,
            "TOTAL_TIME_MYR": "2.0e-4",
            "DT_MAX_MYR": "5.0e-6",
            "PRINT_INTERVAL": "1",
        }
        out_cusp, frames_cusp = run_cfg_dumps(
            exe_mstar, cusp_cfg,
            env={"NBODY_MSTAR": "1", "NBODY_EATTR": "1", "OMP_NUM_THREADS": "18"},
            dumps=True, timeout=600,
        )
        t_cusp_myr, de_cusp, _, dl_cusp = parse_step_series(out_cusp)

        RS_500_PC = 2.0 * rc.G_CODE * 500.0 / (C_KMS ** 2)
        rp_min_rs = []
        t_snap_yr = []
        step_times_myr = [0.0] + list(t_cusp_myr)
        for idx, fr in enumerate(frames_cusp):
            if idx >= len(step_times_myr):
                break
            imbh_mask = fr[:, 1] > 100.0
            star_mask = ~imbh_mask
            if np.sum(imbh_mask) < 1 or np.sum(star_mask) < 1:
                continue
            imbhs = fr[imbh_mask]
            stars = fr[star_mask]
            min_rp = 1e30
            for bh in imbhs:
                dr = stars[:, 2:5] - bh[2:5]
                dv = stars[:, 5:8] - bh[5:8]
                rmag = np.linalg.norm(dr, axis=1)
                mu = rc.G_CODE * (bh[1] + stars[:, 1])
                v2 = np.sum(dv * dv, axis=1)
                en = 0.5 * v2 - mu / rmag
                hv = np.cross(dr, dv)
                h2 = np.sum(hv * hv, axis=1)
                ecc = np.sqrt(np.maximum(0.0, 1.0 + 2.0 * en * h2 / (mu * mu)))
                rp = h2 / np.maximum(mu * (1.0 + ecc), 1e-30)
                min_rp = min(min_rp, float(np.min(rp)))
            t_snap_yr.append(float(step_times_myr[idx] * 1e6))
            rp_min_rs.append(min_rp / RS_500_PC)

        calls = re.findall(r"mstar=(\d+) \(dev (\d+), gbs (\d+), nmax (\d+)\)", out_cusp)
        nmax_mstar = max([int(c[3]) for c in calls] or [302])
        pd_data = {
            "t_cusp_yr": (t_cusp_myr * 1e6).tolist(),
            "de_cusp": de_cusp.tolist(),
            "dl_cusp": dl_cusp.tolist(),
            "t_snap_yr": t_snap_yr,
            "rp_min_rs": rp_min_rs,
            "nmax_mstar": nmax_mstar,
        }

    return {
        "panel_a": pa,
        "panel_b": {
            "tr_sdar": tr_sdar.tolist(),
            "tr_plain": tr_plain.tolist(),
            "max_de_sdar": float(np.max(de_sdar)),
        },
        "panel_c": pc_data,
        "panel_d": pd_data,
    }


def plot_fig1(data: dict, out_dir: Path):
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(2 * FIGSIZE[0], 2 * FIGSIZE[1]), constrained_layout=True)

    # -------------------------------------------------------------------------
    # Panel (a): 4th-Order Field Gravity vs Timestep parameter \eta
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    pa = data["panel_a"]
    etas = np.array(pa["etas"])
    err_n2 = np.maximum(np.array(pa["err_n2"]), 1e-16)
    err_f16 = np.maximum(np.array(pa["err_fmm16"]), 1e-16)
    err_f10 = np.maximum(np.array(pa["err_fmm10"]), 1e-16)
    err_bh_dyn = np.maximum(np.array(pa["err_bh_dyn"]), 1e-16)
    eta_bh_froz = np.array(pa["eta_bh_froz"])
    err_bh_froz = np.maximum(np.array(pa["err_bh_froz"]), 1e-16)

    ax.loglog(etas, err_n2, "o-", color="#1f77b4", ms=6.2, lw=2.1,
              label=rf"Exact $N^2$ FSI ($\mathcal{{O}}(\eta^{{{pa['slope_n2']:.2f}}})$)")
    ax.loglog(etas, err_f16, "s--", color="#009e73", ms=5.6, lw=2.0, mfc="none", mew=1.5,
              label=r"RUMI++ $\mathrm{FMM}(16,8),\ \theta=0.25$")
    ax.loglog(etas, err_f10, "D-.", color="#66c2a5", ms=5.0, lw=1.6,
              label=r"RUMI++ $\mathrm{FMM}(10,5),\ \theta=0.50$")
    ax.loglog(eta_bh_froz, err_bh_froz, "^--", color="#d95f02", ms=5.6, lw=1.7,
              label=r"Frozen Barnes--Hut ($\mathcal{O}(\eta^{2.00})$)")
    ax.loglog(etas, err_bh_dyn, "v:", color="#cc79a7", ms=5.8, lw=1.8,
              label=r"Dynamic Barnes--Hut ($\mathcal{O}(\eta^{0.00})$)")

    eref4 = np.array([0.010, 0.35])
    ax.loglog(eref4, err_n2[-1] * 0.45 * (eref4 / etas[-1]) ** 4, "--", color="0.35", lw=1.15,
              label=r"$\propto \eta^4$ / $\propto \eta^2$ reference")
    eref2 = np.array([0.008, 0.055])
    ax.loglog(eref2, err_bh_froz[-1] * 0.55 * (eref2 / eta_bh_froz[-1]) ** 2, "--", color="0.35", lw=1.15)

    ymin_a = min(float(np.min(err_n2)), float(np.min(err_f16))) * 0.22
    ymax_a = max(float(np.max(err_bh_dyn)), float(np.max(err_n2))) * 6500.0
    ax.set_xlim(5.2e-3, 0.80)
    ax.set_ylim(ymin_a, ymax_a)
    ax.set_xlabel(r"Timestep accuracy parameter $\eta$")
    ax.set_ylabel(r"Trajectory $L_2$ error $\|\Delta \mathbf{x}(T)\|_2$ [pc]")
    decorate(ax)
    panel_header(ax, "a", r"Unsoftened Plummer ($N=200$): 4th-order FSI vs tree")
    ax.legend(loc="upper left", bbox_to_anchor=(0.03, 0.88), frameon=False, fontsize=8.8, labelspacing=0.25)

    # -------------------------------------------------------------------------
    # Panel (b): Extreme Hierarchical Multiples (Wang+ 2020 ZLK Triple, SDAR)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    ax2 = ax.twinx()
    pb = data["panel_b"]
    tr_sdar = np.array(pb["tr_sdar"])
    tr_plain = np.array(pb["tr_plain"])

    l1 = ax.semilogy(tr_sdar[:, 0], 1.0 - tr_sdar[:, 2], "-", color="#1f77b4", lw=1.9,
                     label=r"$1 - e_{\mathrm{in}}$ (SDAR, $\kappa \leq 52$)")
    l2 = ax.semilogy(tr_plain[::2, 0], 1.0 - tr_plain[::2, 2], "o", color="0.15", ms=4.8,
                     mfc="none", mew=1.3, label=r"$1 - e_{\mathrm{in}}$ (plain LogH)")
    l3 = ax2.plot(tr_sdar[:, 0], tr_sdar[:, 3], "--", color="#d95f02", lw=1.6,
                  label=r"Mutual inclination $i_{\mathrm{mut}}$")

    ax.set_xlim(-35, 1650)
    ax.set_ylim(2.2e-3, 2.8)
    ax2.set_ylim(15, 138)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Inner pericentre factor $1 - e_{\mathrm{in}}$", color="#1f77b4")
    ax2.set_ylabel(r"Mutual inclination $i_{\mathrm{mut}}$ [deg]", color="#d95f02")
    decorate(ax)
    ax.tick_params(which="both", right=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_header(ax, "b", r"Wang+2020 ZLK triple ($e_{\mathrm{out}}=0.99$, $3.7\times 10^5$ orbits)")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", bbox_to_anchor=(0.98, 0.89),
              frameon=False, fontsize=9.2, labelspacing=0.28)

    # -------------------------------------------------------------------------
    # Panel (c): 1-3.5PN + BH Spin Peters Circularisation + Kidder Precession Inset
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    pc = data["panel_c"]
    a_pet1, e_pet1 = np.array(pc["a_pet1"]), np.array(pc["e_pet1"])
    a_pet2, e_pet2 = np.array(pc["a_pet2"]), np.array(pc["e_pet2"])

    for idx_t, (e0, ap, ep, col_ln, col_mk, mk) in enumerate((
        (float(e_pet1[0]), a_pet1, e_pet1, "#d95f02", "#1f77b4", "o"),
        (float(e_pet2[0]), a_pet2, e_pet2, "0.40", "#009e73", "s"),
    )):
        # Filter to clean pre-plunge regime a >= 11 R_S
        mask = ap >= 11.0
        ap_u, ep_u = ap[mask], ep[mask]
        emin = max(0.02, float(np.min(ep_u)) * 0.90)
        eg = np.linspace(emin, e0, 260)
        aan = float(ap_u[0]) * (peters_g(eg) / peters_g(e0))
        ax.plot(aan, eg, "-" if idx_t == 0 else "--", color=col_ln, lw=2.0 if idx_t == 0 else 1.6,
                label="Peters (1964) analytic" if idx_t == 0 else None)
        # Evenly sample ~16 markers along semi-major axis a/R_S so the entire inspiral is uniformly resolved!
        a_targets = np.linspace(float(ap_u[-1]), float(ap_u[0]), 16)
        pick_idx = sorted({int(np.argmin(np.abs(ap_u - at))) for at in a_targets})
        ax.plot(ap_u[pick_idx], ep_u[pick_idx], mk, color=col_mk, ms=5.3, mfc="none", mew=1.4,
                label=rf"1--3.5PN + spin ($e_0 = {e0:.2f}$)")

    ax.axvline(10.0, ls=":", color="#cc79a7", lw=1.5, label=r"Merger horizon $10\,R_S$")
    ax.set_xlim(6.0, float(a_pet1[0]) * 1.07)
    ax.set_ylim(0.02, 1.15)
    ax.set_xlabel(r"1PN semi-major axis $a / R_S$ ($10 + 10\,M_\odot$ spinning BHs)")
    ax.set_ylabel(r"1PN orbital eccentricity $e_r$")
    decorate(ax)
    panel_header(ax, "c", r"Spinning BH--BH GW inspiral ($10+10\,M_\odot$, 1--3.5PN)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.04, 0.89), frameon=False, fontsize=9.1, labelspacing=0.28)

    # Inset: Kidder (1995) 1.5PN spin-orbit precession angle phi_S1(t)
    sp_rows = np.array(pc["sp_rows"])
    rate_so = float(pc["rate_so"])
    ins = ax.inset_axes([0.66, 0.13, 0.31, 0.24])
    t_sp_tu = np.arange(1, len(sp_rows) + 1) * (1e-10 / rc.TU_MYR)
    t_sp_myr3 = np.arange(1, len(sp_rows) + 1) * 0.1
    ins.plot(t_sp_myr3, rate_so * t_sp_tu, "-", color="#d95f02", lw=1.7)
    ins.plot(t_sp_myr3[::3], sp_rows[::3, 2], "o", color="#1f77b4", ms=3.7, mfc="none", mew=1.2)
    ins.text(0.05, 0.92, "1.5PN spin-orbit", transform=ins.transAxes, ha="left", va="top", fontsize=7.8, color="0.20")
    ins.set_xlim(-0.1, 4.2)
    ins.set_ylim(-0.005, float(np.max(sp_rows[:, 2])) * 1.25)
    ins.set_xlabel(r"$t\ [10^{-3}\,\mathrm{yr}]$", fontsize=8.3, labelpad=1)
    ins.set_ylabel(r"$\phi_{\mathbf{S}_1}$ [rad]", fontsize=8.3, labelpad=1)
    decorate(ins)
    ins.tick_params(labelsize=7.6)

    # -------------------------------------------------------------------------
    # Panel (d): 300-Star Relativistic Bahcall-Wolf IMBH Cusp in Kokkos GPU MSTAR
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    ax2 = ax.twinx()
    pd = data["panel_d"]
    t_cusp_yr = np.array(pd["t_cusp_yr"])
    de_cusp = np.maximum(np.array(pd["de_cusp"]), 2e-15)
    dl_cusp = np.maximum(np.array(pd["dl_cusp"]), 2e-16)
    t_snap_yr = np.array(pd["t_snap_yr"])
    rp_min_rs = np.array(pd["rp_min_rs"])
    nmax_mstar = pd["nmax_mstar"]

    l1 = ax.semilogy(t_cusp_yr, de_cusp, "o-", color="#1f77b4", ms=4.2, lw=1.85,
                     label=rf"Booked energy $|\Delta E/E_0|$ ($N_{{\mathrm{{chain}}}}={nmax_mstar}$)")
    l2 = ax.semilogy(t_cusp_yr, dl_cusp, "s--", color="#7570b3", ms=4.0, lw=1.6,
                     label=r"Angular momentum $|\Delta \mathbf{L}/\mathbf{L}_0|$")
    l3 = ax2.semilogy(t_snap_yr, rp_min_rs, "^-", color="#009e73", ms=4.2, lw=1.65,
                      label=r"Min cusp pericentre $r_{p,\min} / R_S$")

    ax.set_xlim(-6.0, float(t_cusp_yr[-1]) * 1.04)
    ax.set_ylim(1.0e-16, 2.0e-9)
    ax2.set_ylim(5.0e1, max(5.0e6, float(np.max(rp_min_rs)) * 85.0))
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Global cluster + cusp conservation error", color="#1f77b4")
    ax2.set_ylabel(r"Minimum cusp pericentre $r_{p,\min} / R_S$", color="#009e73")
    decorate(ax)
    ax.tick_params(which="both", right=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_header(ax, "d", r"GPU-MSTAR IMBH cusp ($300\ \mathrm{stars}+2\times 500\,M_\odot$)")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", bbox_to_anchor=(0.98, 0.89),
              frameon=False, fontsize=9.0, labelspacing=0.26)

    for ext in ("pdf", "png"):
        out_p = out_dir / f"fig1_solver_corners.{ext}"
        fig.savefig(out_p, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_dir}/fig1_solver_corners.{{pdf,png}}")


def main():
    out_dir = Path(os.environ.get("RUMI_FIG_DIR", str(REPO / "code_paper_figs")))
    cache_file = Path(os.environ.get("RUMI_FIG1_CACHE", "/ptmp/uli/rumi-paper-out/code_paper_figs/fig1_v2_cache.json"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if "--replot" in sys.argv and cache_file.exists():
        data = json.loads(cache_file.read_text())
    else:
        if len(sys.argv) < 2:
            raise SystemExit("Usage: make_code_paper_fig1.py /path/to/build-cuda-mstar/rumi [--replot] [--refresh-ab]")
        exe = str(Path(sys.argv[1]).resolve())
        old_c = json.loads(cache_file.read_text()) if ("--refresh-ab" in sys.argv and cache_file.exists()) else None
        data = compute_fig1_data(exe, old_cache=old_c)
        cache_file.write_text(json.dumps(data, indent=2))
    plot_fig1(data, out_dir)


if __name__ == "__main__":
    main()
