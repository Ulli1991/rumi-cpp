#!/usr/bin/env python3
"""Generate the RUMI++ README showcase figures from live runs of nbody-kokkos.

Usage:
    MPLCONFIGDIR=/tmp/mpl python3 scripts/make_showcase_figures.py /path/to/nbody-kokkos

Writes:
    docs/figures/showcase_symplectic_hhs.png
    docs/figures/showcase_kozai_sdar.png
    docs/figures/showcase_pn_mergers.png
    docs/figures/showcase_metrics.json
"""
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
import run_case as rc  # noqa: E402


def run_cfg(exe: str, cfg: dict, env: dict | None = None, dumps: bool = False):
    """Run nbody-kokkos in a scratch dir and return stdout, dump frames, merger_tree, gw_events, wall_s."""
    base_env = {**os.environ, "OMP_PROC_BIND": "false", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")}
    if env:
        base_env.update(env)
    if dumps:
        base_env["NBODY_DUMP"] = "1"
    with tempfile.TemporaryDirectory() as d:
        full_cfg = {**rc.OLD_DEFAULTS, **cfg}
        Path(d, "config.txt").write_text("".join(f"{k} = {v}\n" for k, v in full_cfg.items()))
        t0 = time.perf_counter()
        proc = subprocess.run([exe], cwd=d, capture_output=True, text=True, env=base_env, timeout=300)
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"nbody-kokkos exited with {proc.returncode}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        frames = []
        if dumps:
            for f in sorted(Path(d).glob("dump_*.bin")):
                raw = f.read_bytes()
                n = struct.unpack_from("i", raw, 0)[0]
                arr = np.frombuffer(raw, dtype=np.float64, offset=4).reshape(n, 9).copy()
                frames.append(arr)
        mt = Path(d, "merger_tree.dat").read_text() if Path(d, "merger_tree.dat").exists() else ""
        gw = Path(d, "gw_events.dat").read_text() if Path(d, "gw_events.dat").exists() else ""
        return proc.stdout, frames, mt, gw, wall


def parse_step_series(stdout: str):
    """Parse deduplicated (t_myr, dE_rel, dP, dL) from L0 diagnostic rows using exact L0 dt [Myr]."""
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
    # Accumulate L0 dt across steps (exact even when Time [Myr] %.6f underflows to 0.000000 for sub-second PN runs)
    acc = 0.0
    prev_s = 0
    rows = []
    for s in steps:
        dt_l0, t_col, de, dp, dl = by_step[s]
        acc += dt_l0 * (s - prev_s)
        prev_s = s
        t_myr = acc if t_col == 0.0 else acc  # acc is always full-precision!
        rows.append((t_myr, de, dp, dl))
    arr = np.array(rows)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def parse_triple_series(stdout: str):
    """Parse deduplicated Triple: t=... yr a_in=... e_in=... i_mut=... deg C_K=..."""
    rows = re.findall(
        r"Triple:\s+t=([0-9.eE+-]+)\s+yr\s+a_in=([0-9.eE+-]+)\s+e_in=([0-9.eE+-]+)\s+"
        r"i_mut=([0-9.eE+-]+)\s+deg\s+a_out=([0-9.eE+-]+)\s+e_out=([0-9.eE+-]+)\s+C_K=([0-9.eE+-]+)",
        stdout,
    )
    by_t = {}
    for r in rows:
        vals = [float(x) for x in r]
        by_t[vals[0]] = vals
    return np.array([by_t[k] for k in sorted(by_t)])  # cols: t_yr, a_in, e_in, i_deg, a_out, e_out, C_K


def parse_spin_series(stdout: str):
    """Parse SpinTracker rate and Spin: dchi=... dJ/J=... phi_S1=... ratio_so=..."""
    m_rate = re.search(r"SpinTracker:.*?precession\s+([0-9.eE+-]+)\s+rad/TU", stdout)
    rate = float(m_rate.group(1)) if m_rate else 0.0
    rows = re.findall(
        r"Spin:\s+dchi=([0-9.eE+-]+)\s+dJ/J=([0-9.eE+-]+)\s+phi_S1=([0-9.eE+-]+)\s+ratio_so=([0-9.eE+-]+)",
        stdout,
    )
    return rate, np.array([[float(x) for x in r] for r in rows])


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })


def make_fig1_symplectic(exe: str, out_dir: Path, metrics: dict):
    print("[1/3] Running HHS-FSI convergence & Outer Solar System showcase...")
    # Panel A: 4th-order convergence in eta on eccentric Kepler (e = 0.9, 1000 orbits) + Outer Solar System
    etas_kep = [0.064, 0.045, 0.032, 0.022, 0.016, 0.008]
    err_kep = []
    for eta in etas_kep:
        s = f"{eta:.4g}"
        cfg = {**rc.FROST4, "BINARY_E": "0.9", "ETA": s, "ETA_FF": s, "ETA_FB": s, "PRINT_INTERVAL": "20"}
        out, _, _, _, _ = run_cfg(exe, cfg)
        _, de, _, _ = parse_step_series(out)
        err_kep.append(float(np.max(de)))

    etas_pl = [0.128, 0.090, 0.064, 0.045, 0.032, 0.016]
    err_pl_hhs, err_pl_fsi = [], []
    for eta in etas_pl:
        s = f"{eta:.4g}"
        out_h, _, _, _, _ = run_cfg(exe, {**rc.PLANETS, "ETA": s, "ETA_FF": s, "ETA_FB": s, "PRINT_INTERVAL": "10"})
        out_f, _, _, _, _ = run_cfg(exe, {**rc.PLANETS, "INTEGRATOR": "fsi", "ETA": s, "ETA_FF": s, "ETA_FB": s, "PRINT_INTERVAL": "10"})
        err_pl_hhs.append(float(np.max(parse_step_series(out_h)[1])))
        err_pl_fsi.append(float(np.max(parse_step_series(out_f)[1])))

    # Panel B & C: Outer Solar System orbits + bounded symplectic energy oscillation over 2,000 yr (12 Neptune orbits)
    planets_long = {
        **rc.PLANETS,
        "TOTAL_TIME_MYR": "2.0e-3",
        "DT_MAX_MYR": "5.0e-7",
        "ETA": "0.016",
        "ETA_FF": "0.016",
        "ETA_FB": "0.016",
        "INTEGER_POSITIONS": "true",
        "DOMAIN_HALFSIZE_PC": "1e-3",
        "PRINT_INTERVAL": "1",
    }
    out_orb, frames_orb, _, _, _ = run_cfg(exe, planets_long, dumps=True)
    t_orb, de_orb, dp_orb, dl_orb = parse_step_series(out_orb)

    # Also run floor_planets at eta = 0.004 for 1,000 yr to show round-off floor ~ 1e-13
    planets_floor = {
        **rc.PLANETS,
        "TOTAL_TIME_MYR": "1.0e-3",
        "DT_MAX_MYR": "1.0e-5",
        "ETA": "0.004",
        "ETA_FF": "0.004",
        "ETA_FB": "0.004",
        "INTEGER_POSITIONS": "true",
        "DOMAIN_HALFSIZE_PC": "1e-3",
        "PRINT_INTERVAL": "1",
    }
    out_fl, _, _, _, _ = run_cfg(exe, planets_floor)
    t_fl, de_fl, dp_fl, dl_fl = parse_step_series(out_fl)

    slope_kep = np.polyfit(np.log10(etas_kep[:5]), np.log10(err_kep[:5]), 1)[0]
    slope_fsi = np.polyfit(np.log10(etas_pl), np.log10(err_pl_fsi), 1)[0]
    metrics["symplectic"] = {
        "kepler_e09_slope": round(float(slope_kep), 2),
        "planets_fsi_slope": round(float(slope_fsi), 2),
        "kepler_e09_eta008_max_dE": float(err_kep[-1]),
        "planets_floor_max_dE": float(np.max(de_fl)),
        "planets_floor_max_dP_kms": float(np.max(dp_fl)),
        "planets_floor_max_dL": float(np.max(dl_fl)),
    }

    AU_PER_PC = 206264.806247
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2), constrained_layout=True)

    # Panel (a): 4th-order convergence
    ax = axes[0]
    ax.loglog(etas_kep, err_kep, "o-", color="#1b6ca8", lw=2.0, ms=6, label=rf"HHS-FSI Kepler $e=0.9$, $10^3 P$ (slope {slope_kep:.2f})")
    ax.loglog(etas_pl, err_pl_hhs, "s-", color="#d95f02", lw=2.0, ms=5.5, label="HHS-FSI Outer Solar System")
    ax.loglog(etas_pl, err_pl_fsi, "^--", color="#2ca25f", lw=1.7, ms=5.5, label=rf"Flat FSI Outer Solar System (slope {slope_fsi:.2f})")
    eta_ref = np.array([0.008, 0.128])
    ax.loglog(eta_ref, 2.5e-11 * (eta_ref / 0.008) ** 4, ":", color="#555555", lw=1.4, label=r"Reference $\propto \eta^4$")
    ax.set_xlabel(r"Timestep accuracy parameter $\eta$")
    ax.set_ylabel(r"$\max_t\, |\Delta E / E_0|$")
    ax.set_title("(a) 4th-Order Symplectic Convergence")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel (b): Outer Solar System orbits in AU (barycentric)
    ax = axes[1]
    names = ["Sun", "Jupiter", "Saturn", "Uranus", "Neptune"]
    colors = ["#f39c12", "#c0392b", "#d4ac0d", "#2980b9", "#1f618d"]
    traj = {pid: [] for pid in range(5)}
    for fr in frames_orb:
        # columns: pid, m, x, y, z, vx, vy, vz, subsys
        m_tot = np.sum(fr[:, 1])
        com = np.sum(fr[:, 1:2] * fr[:, 2:5], axis=0) / m_tot
        for row in fr:
            pid = int(round(row[0]))
            traj[pid].append((row[2:5] - com) * AU_PER_PC)
    ax.scatter([0], [0], color="#f39c12", s=55, zorder=5, label="Sun (barycentre)")
    for pid in range(1, 5):
        pts = np.array(traj[pid])
        ax.plot(pts[:, 0], pts[:, 1], lw=1.35, color=colors[pid], alpha=0.9, label=names[pid])
        ax.scatter([pts[-1, 0]], [pts[-1, 1]], color=colors[pid], s=22, zorder=6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-34, 34)
    ax.set_ylim(-34, 34)
    ax.set_xlabel(r"$x\ [\mathrm{AU}]$")
    ax.set_ylabel(r"$y\ [\mathrm{AU}]$")
    ax.set_title("(b) Outer Solar System (2,000 yr, HHS-FSI)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, ncol=2, fontsize=8)

    # Panel (c): Bounded symplectic energy & round-off floor
    ax = axes[2]
    ax.semilogy(t_orb * 1e6, np.maximum(de_orb, 1e-17), "-", color="#1b6ca8", lw=1.3, alpha=0.9,
                label=r"$|\Delta E/E_0|$ ($\eta=0.016$, bounded, no secular drift)")
    ax.semilogy(t_fl * 1e6, np.maximum(de_fl, 1e-17), "-", color="#d95f02", lw=1.5,
                label=r"$|\Delta E/E_0|$ ($\eta=0.004$, int64 pos + Kahan)")
    ax.semilogy(t_fl * 1e6, np.maximum(dl_fl, 1e-17), "--", color="#2ca25f", lw=1.3,
                label=r"$|\Delta \mathbf{L}/\mathbf{L}_0|$ ($\eta=0.004$, machine round-off)")
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Relative conservation error")
    ax.set_ylim(2e-17, 2e-9)
    ax.set_title("(c) Symplectic Boundedness & FP64 Floor")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8)

    out_path = out_dir / "showcase_symplectic_hhs.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def make_fig2_kozai_sdar(exe: str, out_dir: Path, metrics: dict):
    print("[2/3] Running Wang+2020 ZLK Hierarchical Triple (SDAR vs plain LogH)...")
    # Run SDAR for 1,600 yr (> 2 ZLK cycles, t_KL ~ 680 yr) with output every 10 yr (DT_MAX_MYR = 1e-5)
    kl_fine = {
        **rc.KL_TRIPLE,
        "TOTAL_TIME_MYR": "1.6e-3",
        "DT_MAX_MYR": "1.0e-5",
        "PRINT_INTERVAL": "1",
    }
    out_sdar, _, _, _, wall_sdar = run_cfg(exe, {**kl_fine, "SDAR": "true"})
    # Run plain LogH vs SDAR on the standard Wang+2020 50 yr apocentre benchmark (kappa ~ 52, 48x fewer GBS steps)
    # plus 220 yr down the first ZLK cycle for trajectory overlay
    kl_bench = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "5.0e-5", "DT_MAX_MYR": "1.0e-5", "PRINT_INTERVAL": "1"}
    out_plain_50, _, _, _, wall_plain_50 = run_cfg(exe, {**kl_bench, "SDAR": "false"}, env={"NBODY_LOGH_MAX_STEPS": "5000000"})
    out_sdar_50, _, _, _, wall_sdar_50 = run_cfg(exe, {**kl_bench, "SDAR": "true"})

    kl_logh = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "2.2e-4", "DT_MAX_MYR": "1.0e-5", "PRINT_INTERVAL": "1"}
    out_plain_short, _, _, _, wall_plain = run_cfg(exe, {**kl_logh, "SDAR": "false"}, env={"NBODY_LOGH_MAX_STEPS": "5000000"})
    out_sdar_short, _, _, _, wall_sdar_short = run_cfg(exe, {**kl_logh, "SDAR": "true"})

    tr_sdar = parse_triple_series(out_sdar)
    tr_plain_short = parse_triple_series(out_plain_short)
    tr_sdar_short = parse_triple_series(out_sdar_short)

    gbs_p50, _, _, _ = rc.sdar_stats(out_plain_50)
    gbs_s50, _, _, _ = rc.sdar_stats(out_sdar_50)
    gbs_plain, _, _, _ = rc.sdar_stats(out_plain_short)
    gbs_sdar_s, _, _, _ = rc.sdar_stats(out_sdar_short)
    t_sd_myr, de_sd, _, dl_sd = parse_step_series(out_sdar)
    t_pl_myr, de_pl, _, _ = parse_step_series(out_plain_short)

    # Parse per-top-step GBS steps (one Integration: LogH=... line per top-level HHS step when PRINT_INTERVAL=1)
    def gbs_by_top_step(text: str):
        return np.array([int(m) for m in re.findall(r"\(gbs=(\d+)", text)])

    gbs_step_plain = gbs_by_top_step(out_plain_short)
    gbs_step_sdar = gbs_by_top_step(out_sdar_short)

    e_diff_50 = float(np.max(np.abs(parse_triple_series(out_sdar_50)[:, 2] - parse_triple_series(out_plain_50)[:, 2])))
    speedup_50 = gbs_p50 / max(gbs_s50, 1)
    speedup_220 = gbs_plain / max(gbs_sdar_s, 1)
    metrics["kozai_sdar"] = {
        "gbs_plain_50yr": int(gbs_p50),
        "gbs_sdar_50yr": int(gbs_s50),
        "gbs_reduction_apocentre_50yr": round(float(speedup_50), 1),
        "gbs_plain_220yr": int(gbs_plain),
        "gbs_sdar_220yr": int(gbs_sdar_s),
        "gbs_reduction_220yr": round(float(speedup_220), 1),
        "max_e_in_sdar": round(float(np.max(tr_sdar[:, 2])), 6),
        "max_abs_de_in_50yr": float(e_diff_50),
        "sdar_1600yr_max_dE": float(np.max(de_sd)),
        "sdar_1600yr_max_dL": float(np.max(dl_sd)),
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2), constrained_layout=True)

    # Panel (a): ZLK eccentricity & inclination cycles
    ax = axes[0]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(tr_sdar[:, 0], 1.0 - tr_sdar[:, 2], "-", color="#1b6ca8", lw=2.0,
                 label=r"$1 - e_{\mathrm{in}}$ (SDAR, $\kappa \lesssim 52$)")
    l2 = ax.plot(tr_plain_short[:, 0], 1.0 - tr_plain_short[:, 2], "o", color="#111111", ms=4.2,
                 mfc="none", mew=1.2, label=r"$1 - e_{\mathrm{in}}$ (plain LogH, $\kappa=1$)")
    l3 = ax2.plot(tr_sdar[:, 0], tr_sdar[:, 3], "--", color="#d95f02", lw=1.5, alpha=0.85,
                  label=r"$i_{\mathrm{mut}}$ [deg]")
    ax.set_yscale("log")
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Inner pericentre factor $1 - e_{\mathrm{in}}$", color="#1b6ca8")
    ax2.set_ylabel(r"Mutual inclination $i_{\mathrm{mut}}$ [deg]", color="#d95f02")
    ax.set_title(r"(a) Wang+2020 ZLK Triple ($e_{\mathrm{in}}^{\max} = " + f"{np.max(tr_sdar[:, 2]):.4f}" + r"$)")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=True, framealpha=0.9, fontsize=8)

    # Panel (b): Cumulative GBS steps vs physical time (yr) over the 220 yr ZLK descent
    ax = axes[1]
    n_cmp = min(len(gbs_step_plain), len(gbs_step_sdar))
    t_grid = np.arange(1, n_cmp + 1) * 10.0
    ax.semilogy(t_grid, np.cumsum(gbs_step_plain[:n_cmp]), "o-", color="#555555", lw=2.0, ms=4,
                label=f"Plain LogH ({gbs_plain/1e6:.2f}M GBS steps)")
    ax.semilogy(t_grid, np.cumsum(gbs_step_sdar[:n_cmp]), "s-", color="#2ca25f", lw=2.0, ms=4,
                label=f"SDAR ({gbs_sdar_s/1e6:.2f}M steps; {speedup_220:.1f}× fewer)")
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Cumulative GBS extrapolation steps")
    ax.set_title(f"(b) SDAR Slow-Down ({speedup_220:.1f}× Fewer GBS Steps)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8)
    ax.text(0.05, 0.84,
            rf"50 yr apocentre: {gbs_s50/1e3:.0f}k vs {gbs_p50/1e6:.2f}M ({speedup_50:.1f}×)" + "\n"
            + rf"$\max |\Delta e_{{\mathrm{{in}}}}| = {e_diff_50:.2e}$",
            transform=ax.transAxes, fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"))

    # Panel (c): Energy & angular momentum conservation across 1,600 yr (3.7e5 inner orbits)
    ax = axes[2]
    ax.semilogy(t_sd_myr * 1e6, np.maximum(de_sd, 1e-16), "-", color="#1b6ca8", lw=1.6,
                label=r"SDAR $|\Delta E/E_0|$ (with $E_{\mathrm{sd}}$ book)")
    ax.semilogy(t_pl_myr * 1e6, np.maximum(de_pl, 1e-16), "o", color="#555555", ms=4, alpha=0.85,
                label=r"Plain LogH $|\Delta E/E_0|$")
    ax.semilogy(t_sd_myr * 1e6, np.maximum(dl_sd, 1e-16), "--", color="#2ca25f", lw=1.4,
                label=r"SDAR $|\Delta \mathbf{L}/\mathbf{L}_0|$")
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Relative conservation error")
    ax.set_ylim(1e-15, 2e-4)
    ax.set_title(r"(c) Booked Conservation ($3.7\times 10^5$ Orbits)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8)

    out_path = out_dir / "showcase_kozai_sdar.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def make_fig3_pn_mergers(exe: str, out_dir: Path, metrics: dict):
    print("[3/3] Running Relativistic Spin-Orbit Precession, GW Inspiral & Cluster Mergers...")
    # Panel A: Spinning BH binary (500+500 Msun, PN1 + 1.5PN/2PN spin-orbit/spin-spin, Rantala+2023 sec 3.7)
    spin_cfg = {**rc.SPIN_PREC, "TOTAL_TIME_MYR": "4e-9", "DT_MAX_MYR": "1e-10", "PRINT_INTERVAL": "1"}
    out_sp, _, _, _, _ = run_cfg(exe, spin_cfg)
    rate_so, sp_rows = parse_spin_series(out_sp)
    # Also run SPIN_J (misaligned spins chi1=(0.6,0,0.6), chi2=(0,0.7,-0.4)) for total J = L + S conservation
    out_sj, _, _, _, _ = run_cfg(exe, {**rc.SPIN_J, "TOTAL_TIME_MYR": "4e-9", "DT_MAX_MYR": "1e-10", "PRINT_INTERVAL": "1"})
    _, sj_rows = parse_spin_series(out_sj)

    # Panel B: Eccentric BH-BH GW inspiral & merger (10+10 Msun, full 1-3.5PN, e0 = 0.6 -> ISCO merger)
    insp_cfg = {
        **rc.COLL_ISCO,
        "TRIPLE_A_IN_PC": "5.2e-11",
        "TRIPLE_E_IN": "0.5",
        "TOTAL_TIME_MYR": "3.0e-12",
        "DT_MAX_MYR": "4.0e-14",
        "PRINT_INTERVAL": "1",
    }
    out_gw, frames_gw, mt_gw, gw_dat, _ = run_cfg(exe, insp_cfg, dumps=True)
    # Extract inner BH pair separation and orbital elements before and at merger (R_S = 2 G M / c^2, c = 299792.458 km/s)
    C_KMS = 299792.458
    PC_TO_RS = 1.0 / (2.0 * rc.G_CODE * 20.0 / (C_KMS ** 2))  # R_S of total mass M = 20 Msun (~1.914e-12 pc)
    t_gw_steps, a_over_rs, e_gw_track = [], [], []
    # Parse step times from L0 rows
    t_gw_myr_all, _, _, _ = parse_step_series(out_gw)
    step_times = [0.0] + list(t_gw_myr_all)
    G_C = rc.G_CODE
    for idx, fr in enumerate(frames_gw):
        if idx >= len(step_times):
            break
        pids = {int(round(r[0])): r for r in fr}
        if 0 in pids and 1 in pids:
            r0, r1 = pids[0], pids[1]
            dr = r1[2:5] - r0[2:5]
            dv = r1[5:8] - r0[5:8]
            rmag = np.linalg.norm(dr)
            v2 = np.dot(dv, dv)
            mu = G_C * (r0[1] + r1[1])
            energy = 0.5 * v2 - mu / rmag
            a_pc = -mu / (2.0 * energy)
            hvec = np.cross(dr, dv)
            ecc = math.sqrt(max(0.0, 1.0 + 2.0 * energy * np.dot(hvec, hvec) / (mu * mu)))
            t_gw_steps.append(step_times[idx] * 1e6 * 3.15576e7)  # seconds!
            a_over_rs.append(a_pc * PC_TO_RS)
            e_gw_track.append(ecc)

    # Panel C: 400-star Kroupa cluster with 50% contact binaries (~78 mergers across HHS depths 0-10)
    merg_cfg = {**rc.MERGERS, "HOST_SUBTREE_MAX": "0", "PRINT_INTERVAL": "1"}
    out_m, frames_m, mt_m, _, _ = run_cfg(exe, merg_cfg, dumps=True)
    t_m, de_m, dp_m, dl_m = parse_step_series(out_m)
    n_alive = [len(fr) for fr in frames_m[1:]]
    n_mergers_total = len([l for l in mt_m.splitlines() if l.strip() and not l.startswith("#")])

    gw_rows = rc.gw_rows(gw_dat)
    merg_row = [r for r in gw_rows if r["kind"] == "MERGER"][0]

    metrics["pn_mergers"] = {
        "spin_precession_rel_err": round(float(abs(sp_rows[-1, 3] - 1.0)), 5),
        "spin_norm_drift": float(np.max(sp_rows[:, 0])),
        "spin_total_J_drift": float(np.max(sj_rows[:, 1])),
        "bh_merger_chi_rem": round(float(math.sqrt(sum(merg_row[f"chi_rem_{c}"] ** 2 for c in "xyz"))), 4),
        "bh_merger_m_rem_msun": round(float(merg_row["m_rem"]), 4),
        "cluster_mergers_count": int(n_mergers_total),
        "cluster_mergers_max_dE": float(np.max(de_m)),
        "cluster_mergers_max_dL": float(np.max(dl_m)),
        "cluster_mergers_max_dP_kms": float(np.max(dp_m)),
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2), constrained_layout=True)

    # Panel (a): Spin-orbit precession vs Kidder (1995) / 1.5PN analytic rate + |chi| and |J| invariants
    ax = axes[0]
    t_sp_tu = np.arange(1, len(sp_rows) + 1) * (1e-10 / rc.TU_MYR)
    t_sp_yr = np.arange(1, len(sp_rows) + 1) * 1e-4
    ax.plot(t_sp_yr, sp_rows[:, 2], "o", color="#1b6ca8", ms=4, label=r"RUMI++ LogH $\phi_{\mathbf{S}_1}(t)$")
    ax.plot(t_sp_yr, rate_so * t_sp_tu, "-", color="#d95f02", lw=1.8, label=r"1.5PN orbit-averaged $\Omega_{\mathrm{SO}} t$")
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Cumulative spin precession $\phi_{\mathbf{S}_1}$ [rad]")
    ax.set_title("(a) 1.5PN Spin-Orbit Precession (500+500 $M_\\odot$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.text(
        0.05, 0.12,
        rf"$|\Omega/\Omega_{{\mathrm{{1.5PN}}}} - 1| = {abs(sp_rows[-1, 3]-1):.2e}$" + "\n"
        + rf"$\max |\Delta \chi_i| = {np.max(sp_rows[:, 0]):.2e}$" + "\n"
        + rf"$\max |\Delta \mathbf{{J}}|/|\mathbf{{J}}| = {np.max(sj_rows[:, 1]):.2e}$",
        transform=ax.transAxes, fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec="#cccccc"),
    )

    # Panel (b): Relativistic 3.5PN BH-BH inspiral & circularisation to pericentre merger (r_p <= 10 R_S)
    ax = axes[1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    rp_over_rs = np.array(a_over_rs) * (1.0 - np.array(e_gw_track))
    l1 = ax.plot(t_gw_steps, a_over_rs, "o-", color="#1b6ca8", lw=1.8, ms=3.8, label=r"$a(t) / R_S$ (osculating)")
    l1b = ax.plot(t_gw_steps, rp_over_rs, "^-", color="#117a65", lw=1.6, ms=3.5, label=r"$r_p(t) / R_S = a(1-e)/R_S$")
    l2 = ax.axhline(10.0, ls=":", color="#c0392b", lw=1.4, label=r"Merger threshold $10\,R_S$")
    l3 = ax2.plot(t_gw_steps, e_gw_track, "s--", color="#d95f02", lw=1.5, ms=3.2, label=r"Eccentricity $e(t)$")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"Separation $/ R_S$ ($M = 20\,M_\odot$)", color="#1b6ca8")
    ax2.set_ylabel(r"Eccentricity $e$", color="#d95f02")
    ax.set_ylim(7.5, 29.0)
    ax.set_title(r"(b) 1–3.5PN Eccentric BH–BH Inspiral & Merger")
    lines = l1 + l1b + [l2] + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, framealpha=0.9, fontsize=7.6)
    ax.text(
        0.03, 0.06,
        rf"Remnant: $M_{{\mathrm{{rem}}}} = {merg_row['m_rem']:.2f}\,M_\odot$, $|\chi_{{\mathrm{{rem}}}}| = {metrics['pn_mergers']['bh_merger_chi_rem']:.3f}$",
        transform=ax.transAxes, fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"),
    )

    # Panel (c): Multi-level cluster mergers with exact 7-channel energy/momentum ledger
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    m_len = min(len(t_m), len(n_alive))
    t_ns = np.arange(1, m_len + 1)
    l1 = ax.plot(t_ns, 400 - np.array(n_alive[:m_len]), "o-", color="#8e44ad", lw=2.0, ms=4,
                 label=f"Cumulative stellar mergers ({n_mergers_total})")
    l2 = ax2.semilogy(t_ns, np.maximum(de_m[:m_len], 1e-17), "s-", color="#1b6ca8", lw=1.5, ms=3.5,
                      label=r"$|\Delta E/E_0|$ (with $E_{\mathrm{merge}}$ book)")
    l3 = ax2.semilogy(t_ns, np.maximum(dl_m[:m_len], 1e-17), "^--", color="#2ca25f", lw=1.4, ms=3.5,
                      label=r"$|\Delta \mathbf{L}/\mathbf{L}_0|$ (with $\mathbf{L}_{\mathrm{sink}}$)")
    ax.set_xlabel("Top-level HHS step")
    ax.set_ylabel("Cumulative in-recursion mergers", color="#8e44ad")
    ax2.set_ylabel("Booked conservation error", color="#1b6ca8")
    ax2.set_ylim(1e-17, 1e-10)
    ax.set_title("(c) 78 Cluster Mergers Across HHS Depths 0–10")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, framealpha=0.9, fontsize=8)

    out_path = out_dir / "showcase_pn_mergers.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: make_showcase_figures.py /path/to/nbody-kokkos [--only 1,2,3]")
    exe = str(Path(sys.argv[1]).resolve())
    only = {1, 2, 3}
    if len(sys.argv) >= 4 and sys.argv[2] == "--only":
        only = {int(x) for x in sys.argv[3].split(",")}
    out_dir = REPO / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    mpath = out_dir / "showcase_metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() else {}
    if 1 in only:
        make_fig1_symplectic(exe, out_dir, metrics)
    if 2 in only:
        make_fig2_kozai_sdar(exe, out_dir, metrics)
    if 3 in only:
        make_fig3_pn_mergers(exe, out_dir, metrics)
    mpath.write_text(json.dumps(metrics, indent=2) + "\n")
    print("All showcase figures generated successfully.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
