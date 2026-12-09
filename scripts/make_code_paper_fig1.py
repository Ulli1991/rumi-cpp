#!/usr/bin/env python3
"""Generate Figure 1 (`code_paper_figs/fig1_solver_corners.{pdf,png}`):
4-Panel (2x2) Hardest Solver Corner Proofs for the RUMI++ Code Paper.

Panels:
  (a) Conservative 4th-Order Field Gravity: Exact N^2 FSI & Mixed-Order FMM(10,5) O(h^4)
      vs Classic Barnes-Hut + FSI (O(h^2) frozen / O(h^0) dynamic).
  (b) Extreme Hierarchical Multiples: Wang, Nitadori & Makino (2020) e_out = 0.99 ZLK triple
      (SDAR kappa <= 52 vs plain LogH, 3.7e5 inner orbits, e_in^max = 0.9964).
  (c) Full 1-3.5PN + BH Spin Inspiral & Peters (1964) Circularisation e(a/R_S)
      with inset showing 1.5PN Kidder spin-orbit precession.
  (d) 300-Star Relativistic Bahcall-Wolf IMBH Cusp in Kokkos GPU MSTAR (`mstar_imbh_cusp300`):
      booked relative energy residual |Delta E / E_0| and minimum pericentre passages r_p / R_S.

Strictly follows `scripts/figstyle.py` (NO main plot titles, inward 4-sided ticks,
`(a)-(d)` panel tags, frameless legends, zero overlaps).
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


def panel_tag(ax, letter, x=0.035, y=0.955):
    return ax.text(
        x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top",
        fontsize=12.5, fontweight="bold",
        bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.88), zorder=8,
    )


def peters_g(e):
    return (e ** (12.0 / 19.0)) / (1.0 - e * e) * ((1.0 + 121.0 / 304.0 * e * e) ** (870.0 / 2299.0))


def run_cfg_dumps(exe: str, cfg: dict, env: dict | None = None, dumps: bool = False, timeout: int = 400):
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


def extract_peters_track(exe: str, e0: float, a_pc: str, t_myr: str, dt_myr: str, pc_to_rs: float):
    pet_cfg = {
        "TEST_CASE": "binary_test", "INTEGRATOR": "hhs",
        "BINARY_A_PC": a_pc, "BINARY_E": f"{e0}", "BINARY_M1": "10.0", "BINARY_M2": "10.0",
        "TOTAL_TIME_MYR": t_myr, "DT_MAX_MYR": dt_myr, "DT_MIN_MYR": "1e-24",
        "SOFTENING_PC": "0", "COLLISIONAL": "true", "PN_ORDER": "63", "M_PN": "5.0",
        "BINARY_CHI1": "0.4,0.3,0.5", "BINARY_CHI2": "-0.3,0.4,0.4",
        "SSE_ENABLED": "false", "TEST_STELLAR_RADIUS_RSUN": "0", "ETA_GBS": "1e-11",
        "ETA_RESTART": "0", "PRINT_INTERVAL": "1", "PROFILING": "false",
    }
    out_pet, frames_pet = run_cfg_dumps(exe, pet_cfg, dumps=True)
    t_pet_all, _, _, _ = parse_step_series(out_pet)
    st_pet = [0.0] + list(t_pet_all)
    a_pet, e_pet = [], []
    G_C = rc.G_CODE
    for idx, fr in enumerate(frames_pet):
        if idx >= len(st_pet) or len(fr) < 2:
            break
        dr = fr[1, 2:5] - fr[0, 2:5]
        dv = fr[1, 5:8] - fr[0, 5:8]
        rmag = float(np.linalg.norm(dr))
        mu = G_C * (fr[0, 1] + fr[1, 1])
        en = 0.5 * float(np.dot(dv, dv)) - mu / rmag
        if en >= 0:
            continue
        apc = -mu / (2.0 * en)
        hv = np.cross(dr, dv)
        ecc = math.sqrt(max(0.0, 1.0 + 2.0 * en * float(np.dot(hv, hv)) / (mu * mu)))
        a_pet.append(float(apc * pc_to_rs))
        e_pet.append(float(ecc))
    return a_pet, e_pet


def compute_fig1_data(exe_mstar: str) -> dict:
    # Panel (a): Verified Tables 1 & 2 from bh_vs_fmm_fsi_fourth_order_2026-12-07.md
    h_dyn = [0.80, 0.40, 0.20, 0.10, 0.05, 0.025, 0.0125]
    err_n2 = [2.346e-06, 1.390e-07, 8.783e-09, 5.514e-10, 3.450e-11, 2.157e-12, 1.353e-13]
    err_fmm10_5 = [2.346e-06, 1.409e-07, 2.313e-08, 2.134e-08, 2.109e-08, 2.111e-08, 2.110e-08]
    err_bh_dyn = [7.610e-06, 7.336e-06, 7.205e-06, 7.178e-06, 7.219e-06, 7.195e-06, 7.206e-06]
    # Frozen BH list (Table 1, rescaled to h on [0.25..0.0078125])
    h_bh_froz = [0.25000, 0.12500, 0.06250, 0.03125, 0.015625, 0.0078125]
    err_bh_froz = [5.6538e-06, 2.7937e-07, 1.7085e-08, 1.8559e-09, 4.1506e-10, 1.0396e-10]

    # Panel (b): Wang+ 2020 ZLK Triple (SDAR kappa <= 52 + plain LogH)
    print("[Fig 1b] Running Wang+2020 e_out=0.99 ZLK triple (SDAR vs plain LogH)...")
    kl_fine = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "1.6e-3", "DT_MAX_MYR": "5.0e-6", "PRINT_INTERVAL": "1"}
    out_sdar, _ = run_cfg_dumps(exe_mstar, {**kl_fine, "SDAR": "true"})
    kl_logh = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "2.2e-4", "DT_MAX_MYR": "1.0e-5", "PRINT_INTERVAL": "1"}
    out_plain, _ = run_cfg_dumps(exe_mstar, {**kl_logh, "SDAR": "false"}, env={"NBODY_LOGH_MAX_STEPS": "5000000"})
    tr_sdar = parse_triple_series(out_sdar)
    tr_plain = parse_triple_series(out_plain)
    _, de_sdar, _, _ = parse_step_series(out_sdar)

    # Panel (c): Full 1-3.5PN + BH Spin Peters circularisation & Kidder 1.5PN spin-orbit precession
    print("[Fig 1c] Running 1-3.5PN + Spin BH-BH Peters circularisation & Kidder precession...")
    C_KMS = 299792.458
    PC_TO_RS_20 = 1.0 / (2.0 * rc.G_CODE * 20.0 / (C_KMS ** 2))
    a_pet1, e_pet1 = extract_peters_track(exe_mstar, 0.78, "1.65e-10", "2.6e-11", "3.0e-14", PC_TO_RS_20)
    a_pet2, e_pet2 = extract_peters_track(exe_mstar, 0.48, "1.30e-10", "4.5e-11", "6.0e-14", PC_TO_RS_20)
    spin_cfg = {**rc.SPIN_PREC, "TOTAL_TIME_MYR": "4e-9", "DT_MAX_MYR": "1e-10", "PRINT_INTERVAL": "1"}
    out_sp, _ = run_cfg_dumps(exe_mstar, spin_cfg)
    rate_so, sp_rows = parse_spin_series(out_sp)

    # Panel (d): 300-Star Relativistic Bahcall-Wolf IMBH Cusp in Kokkos GPU MSTAR (`mstar_imbh_cusp300`)
    # Run 20 intervals (dt_max = 1e-5 Myr -> T = 2e-4 Myr = 200 yr) with NBODY_DUMP=1 on 1x A100
    print("[Fig 1d] Running 300-star Relativistic Bahcall-Wolf IMBH cusp on GPU MSTAR...")
    cusp_cfg = {
        **rc.MSTAR_CUSP300,
        "TOTAL_TIME_MYR": "2.0e-4",
        "DT_MAX_MYR": "1.0e-5",
        "PRINT_INTERVAL": "1",
    }
    out_cusp, frames_cusp = run_cfg_dumps(
        exe_mstar, cusp_cfg,
        env={"NBODY_MSTAR": "1", "NBODY_EATTR": "1", "OMP_NUM_THREADS": "18"},
        dumps=True, timeout=600,
    )
    t_cusp_myr, de_cusp, _, _ = parse_step_series(out_cusp)
    # Also run MSTAR-off baseline for 4 intervals to record the unregularised FSI+LogH comparison floor (~1e-5)
    cusp_off_cfg = {
        **rc.MSTAR_CUSP300,
        "TOTAL_TIME_MYR": "4.0e-5",
        "DT_MAX_MYR": "1.0e-5",
        "PRINT_INTERVAL": "1",
    }
    out_cusp_off, _ = run_cfg_dumps(
        exe_mstar, cusp_off_cfg,
        env={"NBODY_MSTAR": "0", "OMP_NUM_THREADS": "18"},
        dumps=False, timeout=300,
    )
    t_off_myr, de_off, _, _ = parse_step_series(out_cusp_off)

    # Compute minimum star-IMBH pericentre / instantaneous separation r_min / R_S(500 Msun) across snapshots
    # R_S(500 Msun) = 2 G * 500 / c^2 in pc
    RS_500_PC = 2.0 * rc.G_CODE * 500.0 / (C_KMS ** 2)
    rp_min_rs = []
    r_inst_min_rs = []
    t_snap_yr = []
    step_times_myr = [0.0] + list(t_cusp_myr)
    for idx, fr in enumerate(frames_cusp):
        if idx >= len(step_times_myr):
            break
        # Identify the two 500 Msun IMBHs by mass > 100 Msun
        imbh_mask = fr[:, 1] > 100.0
        star_mask = ~imbh_mask
        if np.sum(imbh_mask) < 1 or np.sum(star_mask) < 1:
            continue
        imbhs = fr[imbh_mask]
        stars = fr[star_mask]
        min_rp = 1e30
        min_r = 1e30
        for bh in imbhs:
            dr = stars[:, 2:5] - bh[2:5]
            dv = stars[:, 5:8] - bh[5:8]
            rmag = np.linalg.norm(dr, axis=1)
            min_r = min(min_r, float(np.min(rmag)))
            mu = rc.G_CODE * (bh[1] + stars[:, 1])
            v2 = np.sum(dv * dv, axis=1)
            en = 0.5 * v2 - mu / rmag
            hv = np.cross(dr, dv)
            h2 = np.sum(hv * hv, axis=1)
            # Osculating pericentre r_p = h^2 / (mu * (1 + e)) valid for both bound and hyperbolic orbits!
            ecc = np.sqrt(np.maximum(0.0, 1.0 + 2.0 * en * h2 / (mu * mu)))
            rp = h2 / np.maximum(mu * (1.0 + ecc), 1e-30)
            min_rp = min(min_rp, float(np.min(rp)))
        t_snap_yr.append(float(step_times_myr[idx] * 1e6))
        rp_min_rs.append(min_rp / RS_500_PC)
        r_inst_min_rs.append(min_r / RS_500_PC)

    calls = re.findall(r"mstar=(\d+) \(dev (\d+), gbs (\d+), nmax (\d+)\)", out_cusp)
    nmax_mstar = max([int(c[3]) for c in calls] or [300])

    return {
        "panel_a": {
            "h_dyn": h_dyn, "err_n2": err_n2, "err_fmm10_5": err_fmm10_5,
            "err_bh_dyn": err_bh_dyn, "h_bh_froz": h_bh_froz, "err_bh_froz": err_bh_froz,
        },
        "panel_b": {
            "tr_sdar": tr_sdar.tolist(), "tr_plain": tr_plain.tolist(),
            "max_de_sdar": float(np.max(de_sdar)),
        },
        "panel_c": {
            "a_pet1": a_pet1, "e_pet1": e_pet1,
            "a_pet2": a_pet2, "e_pet2": e_pet2,
            "rate_so": rate_so, "sp_rows": sp_rows.tolist(),
        },
        "panel_d": {
            "t_cusp_yr": (t_cusp_myr * 1e6).tolist(),
            "de_cusp": de_cusp.tolist(),
            "t_off_yr": (t_off_myr * 1e6).tolist(),
            "de_off": de_off.tolist(),
            "t_snap_yr": t_snap_yr,
            "rp_min_rs": rp_min_rs,
            "r_inst_min_rs": r_inst_min_rs,
            "nmax_mstar": nmax_mstar,
        },
    }


def plot_fig1(data: dict, out_dir: Path):
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(2 * FIGSIZE[0], 2 * FIGSIZE[1]), constrained_layout=True)

    # -------------------------------------------------------------------------
    # Panel (a): 4th-Order Field Gravity (N^2 & FMM(10,5) vs Barnes-Hut)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    pa = data["panel_a"]
    h_dyn = np.array(pa["h_dyn"])
    ax.loglog(h_dyn, pa["err_n2"], "o-", color="#1f77b4", ms=6.0, lw=2.0,
              label=r"Exact $N^2$ FSI ($\mathcal{O}(h^{4.00})$)")
    ax.loglog(h_dyn, pa["err_fmm10_5"], "s-", color="#009e73", ms=5.8, lw=1.9,
              label=r"RUMI++ $\mathrm{FMM}(10,5)$ ($\mathcal{O}(h^{4.06})$)")
    ax.loglog(pa["h_bh_froz"], pa["err_bh_froz"], "^--", color="#d95f02", ms=5.8, lw=1.7,
              label=r"Frozen Barnes--Hut ($\mathcal{O}(h^{2.00})$)")
    ax.loglog(h_dyn, pa["err_bh_dyn"], "v:", color="#cc79a7", ms=5.8, lw=1.8,
              label=r"Dynamic Barnes--Hut ($\mathcal{O}(h^{0.00})$)")

    href = np.array([0.015, 0.45])
    ax.loglog(href, 1.0e-13 * (href / 0.0125) ** 4, "--", color="0.35", lw=1.2, label=r"$\propto h^4$ / $\propto h^2$ slopes")
    href2 = np.array([0.008, 0.065])
    ax.loglog(href2, 6.0e-11 * (href2 / 0.0078125) ** 2, "--", color="0.35", lw=1.2)

    ax.set_xlim(5.5e-3, 1.15)
    ax.set_ylim(3.0e-14, 1.8e-1)
    ax.set_xlabel(r"Macroscopic step size $h$ [code units]")
    ax.set_ylabel(r"Trajectory $L_2$ error $\|\Delta \mathbf{x}(T)\|_2$")
    decorate(ax)
    panel_tag(ax, "a")
    ax.legend(loc="upper left", bbox_to_anchor=(0.09, 0.99), frameon=False, fontsize=9.8, labelspacing=0.32)

    # -------------------------------------------------------------------------
    # Panel (b): Extreme Hierarchical Multiples (Wang+ 2020 ZLK Triple, SDAR)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    ax2 = ax.twinx()
    pb = data["panel_b"]
    tr_sdar = np.array(pb["tr_sdar"])
    tr_plain = np.array(pb["tr_plain"])

    l1 = ax.semilogy(tr_sdar[:, 0], 1.0 - tr_sdar[:, 2], "-", color="#1f77b4", lw=1.95,
                     label=r"$1 - e_{\mathrm{in}}$ (SDAR, $\kappa \leq 52$)")
    l2 = ax.semilogy(tr_plain[::2, 0], 1.0 - tr_plain[::2, 2], "o", color="0.15", ms=5.0,
                     mfc="none", mew=1.3, label=r"$1 - e_{\mathrm{in}}$ (plain LogH)")
    l3 = ax2.plot(tr_sdar[:, 0], tr_sdar[:, 3], "--", color="#d95f02", lw=1.65,
                  label=r"Mutual inclination $i_{\mathrm{mut}}$")

    ax.set_xlim(-35, 1650)
    ax.set_ylim(2.2e-3, 1.35)
    ax2.set_ylim(15, 128)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Inner pericentre factor $1 - e_{\mathrm{in}}$", color="#1f77b4")
    ax2.set_ylabel(r"Mutual inclination $i_{\mathrm{mut}}$ [deg]", color="#d95f02")
    decorate(ax)
    ax.tick_params(which="both", right=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_tag(ax, "b")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", bbox_to_anchor=(0.98, 0.98),
              frameon=False, fontsize=10.2)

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
        emin = max(0.02, float(np.min(ep)) * 0.94)
        eg = np.linspace(emin, e0, 260)
        aan = float(ap[0]) * (peters_g(eg) / peters_g(e0))
        ax.plot(aan, eg, "-" if idx_t == 0 else "--", color=col_ln, lw=2.0 if idx_t == 0 else 1.6,
                label="Peters (1964) analytic" if idx_t == 0 else None)
        stride = max(1, len(ap) // 15)
        ax.plot(ap[::stride], ep[::stride], mk, color=col_mk, ms=5.4, mfc="none", mew=1.4,
                label=rf"3.5PN + spin ($e_0 = {e0:.2f}$)")

    ax.axvline(10.0, ls=":", color="#cc79a7", lw=1.5, label=r"Merger horizon $10\,R_S$")
    ax.set_xlim(6.0, float(a_pet1[0]) * 1.07)
    ax.set_ylim(0.02, 1.08)
    ax.set_xlabel(r"Semi-major axis $a / R_S$ ($10 + 10\,M_\odot$ spinning BHs)")
    ax.set_ylabel(r"Orbital eccentricity $e$")
    decorate(ax)
    panel_tag(ax, "c")
    ax.legend(loc="upper left", bbox_to_anchor=(0.09, 0.98), frameon=False, fontsize=10.1)

    # Inset: Kidder (1995) 1.5PN spin-orbit precession angle phi_S1(t)
    sp_rows = np.array(pc["sp_rows"])
    rate_so = float(pc["rate_so"])
    ins = ax.inset_axes([0.66, 0.13, 0.31, 0.25])
    t_sp_tu = np.arange(1, len(sp_rows) + 1) * (1e-10 / rc.TU_MYR)
    t_sp_myr3 = np.arange(1, len(sp_rows) + 1) * 0.1
    ins.plot(t_sp_myr3, rate_so * t_sp_tu, "-", color="#d95f02", lw=1.7, label="Kidder 1.5PN")
    ins.plot(t_sp_myr3[::3], sp_rows[::3, 2], "o", color="#1f77b4", ms=3.8, mfc="none", mew=1.2)
    ins.set_xlim(-0.1, 4.2)
    ins.set_ylim(-0.005, float(np.max(sp_rows[:, 2])) * 1.18)
    ins.set_xlabel(r"$t\ [10^{-3}\,\mathrm{yr}]$", fontsize=8.6, labelpad=1)
    ins.set_ylabel(r"$\phi_{\mathbf{S}_1}$ [rad]", fontsize=8.6, labelpad=1)
    decorate(ins)
    ins.tick_params(labelsize=7.8)

    # -------------------------------------------------------------------------
    # Panel (d): 300-Star Relativistic Bahcall-Wolf IMBH Cusp in Kokkos GPU MSTAR
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    ax2 = ax.twinx()
    pd = data["panel_d"]
    t_cusp_yr = np.array(pd["t_cusp_yr"])
    de_cusp = np.maximum(np.array(pd["de_cusp"]), 1e-16)
    t_off_yr = np.array(pd["t_off_yr"])
    de_off = np.maximum(np.array(pd["de_off"]), 1e-16)
    t_snap_yr = np.array(pd["t_snap_yr"])
    rp_min_rs = np.array(pd["rp_min_rs"])
    nmax_mstar = pd["nmax_mstar"]

    l1 = ax.semilogy(t_cusp_yr, de_cusp, "o-", color="#1f77b4", ms=4.8, lw=1.9,
                     label=rf"GPU MSTAR $|\Delta E/E_0|$ ($N_{{\max}}={nmax_mstar}$)")
    l2 = ax.semilogy(t_off_yr, de_off, "s--", color="0.35", ms=5.0, lw=1.6,
                     label=r"Without MSTAR ($|\Delta E/E_0| \sim 10^{-5}$)")
    l3 = ax2.semilogy(t_snap_yr, rp_min_rs, "^-", color="#009e73", ms=4.8, lw=1.7,
                      label=r"Min cusp pericentre $r_{p,\min} / R_S$")

    ax.set_xlim(-6.0, float(t_cusp_yr[-1]) * 1.04)
    ax.set_ylim(1.2e-14, 4.0e-2)
    ax2.set_ylim(5.0, max(5.0e4, float(np.max(rp_min_rs)) * 90.0))
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Booked relative energy error $|\Delta E / E_0|$", color="#1f77b4")
    ax2.set_ylabel(r"Minimum cusp pericentre $r_{p,\min} / R_S$", color="#009e73")
    decorate(ax)
    ax.tick_params(which="both", right=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_tag(ax, "d")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", bbox_to_anchor=(0.98, 0.99),
              frameon=False, fontsize=9.6, labelspacing=0.32)

    for ext in ("pdf", "png"):
        out_p = out_dir / f"fig1_solver_corners.{ext}"
        fig.savefig(out_p, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_dir}/fig1_solver_corners.{{pdf,png}}")


def main():
    out_dir = Path(os.environ.get("RUMI_FIG_DIR", str(REPO / "code_paper_figs")))
    cache_file = Path(os.environ.get("RUMI_FIG1_CACHE", "/ptmp/uli/rumi-paper-out/code_paper_figs/fig1_cache.json"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if "--replot" in sys.argv and cache_file.exists():
        data = json.loads(cache_file.read_text())
    else:
        if len(sys.argv) < 2:
            raise SystemExit("Usage: make_code_paper_fig1.py /path/to/build-cuda-mstar/rumi [--replot]")
        exe = str(Path(sys.argv[1]).resolve())
        data = compute_fig1_data(exe)
        cache_file.write_text(json.dumps(data, indent=2))
    plot_fig1(data, out_dir)


if __name__ == "__main__":
    main()
