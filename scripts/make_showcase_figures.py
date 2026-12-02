#!/usr/bin/env python3
"""Generate RUMI++ verification showcase figures using the LUNA/luna-cpp paper figure style.

Follows LUNA/src/luna/utils/figstyle.py:
- Full 4-sided axes box, inward major/minor ticks, subtle solid 0.80 major grid, no panel suptitles.
- Generous figsize=(19.2, 5.2) with legends placed strictly in open canvas regions (or above the panel) so zero curves
  or markers ever touch a legend or label.
- Optional --replot-from-cache re-renders all three figures in <2 s without re-running nbody-kokkos.

Usage:
    OMP_PROC_BIND=false OMP_NUM_THREADS=4 python3 scripts/make_showcase_figures.py /path/to/nbody-kokkos [--only 1,2,3] [--replot-from-cache]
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

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
import run_case as rc  # noqa: E402

_GRID = dict(color="0.80", linewidth=0.6, linestyle="-", alpha=0.7)


def apply_style():
    """Set global rcParams matching LUNA / luna-cpp paper figure style."""
    mpl.rcParams.update({
        "figure.figsize": (19.2, 5.2),
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 12.5,
        "axes.titlesize": 13,
        "axes.labelsize": 13.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "xtick.bottom": True,
        "ytick.left": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 6.0,
        "ytick.major.size": 6.0,
        "xtick.minor.size": 3.0,
        "ytick.minor.size": 3.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.width": 0.7,
        "ytick.minor.width": 0.7,
        "axes.grid": True,
        "axes.grid.which": "major",
        "axes.axisbelow": True,
        "grid.color": _GRID["color"],
        "grid.linewidth": _GRID["linewidth"],
        "grid.linestyle": _GRID["linestyle"],
        "grid.alpha": _GRID["alpha"],
        "legend.frameon": False,
        "legend.fontsize": 11.0,
        "legend.handlelength": 1.8,
        "legend.labelspacing": 0.35,
        "axes.linewidth": 1.1,
        "lines.linewidth": 1.9,
    })


def decorate(ax, right_ticks=True):
    """Apply LUNA tick and grid style to an axes."""
    ax.tick_params(which="both", direction="in", top=True, bottom=True, left=True, right=right_ticks)
    ax.minorticks_on()
    ax.grid(True, which="major", color=_GRID["color"], linewidth=_GRID["linewidth"],
            linestyle=_GRID["linestyle"], alpha=_GRID["alpha"])
    ax.set_axisbelow(True)


def panel_tag(ax, letter, x=0.035, y=0.95):
    """Minimal LUNA-style panel letter ('a', 'b', 'c') — no plot titles."""
    ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="top", fontsize=13.5, fontweight="bold", color="0.12")


def run_cfg(exe: str, cfg: dict, env: dict | None = None, dumps: bool = False):
    """Run nbody-kokkos in a scratch directory and return (stdout, dump_frames, merger_tree, gw_events, wall_s)."""
    base_env = {**os.environ, "OMP_PROC_BIND": "false"}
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
            for f in sorted(Path(d).glob("dump_*.bin"), key=lambda p: int(p.stem.split("_")[1])):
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
    return np.array([by_t[k] for k in sorted(by_t)])


def parse_spin_series(stdout: str):
    """Parse SpinTracker rate and Spin: dchi=... dJ/J=... phi_S1=... ratio_so=..."""
    m_rate = re.search(r"SpinTracker:.*?precession\s+([0-9.eE+-]+)\s+rad/TU", stdout)
    rate = float(m_rate.group(1)) if m_rate else 0.0
    rows = re.findall(
        r"Spin:\s+dchi=([0-9.eE+-]+)\s+dJ/J=([0-9.eE+-]+)\s+phi_S1=([0-9.eE+-]+)\s+ratio_so=([0-9.eE+-]+)",
        stdout,
    )
    return rate, np.array([[float(x) for x in r] for r in rows])


def compute_fig1_data(exe: str):
    print("[1/3] Running HHS-FSI convergence & Outer Solar System showcase...")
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

    AU_PER_PC = 206264.806247
    # Identify each body by its invariant mass (HHS spatial Hilbert sort permutes slots before particle_id is assigned in non-collisional mode):
    # Sun: 1.0, Jupiter: 9.55e-4, Saturn: 2.86e-4, Neptune: 5.18e-5, Uranus: 4.37e-5 M_sun
    ref_masses = np.array([1.0, 9.54786104043e-4, 2.85583733151e-4, 4.37273164546e-5, 5.17759138449e-5])
    traj = {body_idx: [] for body_idx in range(5)}
    for fr in frames_orb:
        m_tot = np.sum(fr[:, 1])
        com = np.sum(fr[:, 1:2] * fr[:, 2:5], axis=0) / m_tot
        for row in fr:
            body_idx = int(np.argmin(np.abs(ref_masses - row[1])))
            traj[body_idx].append(((row[2:5] - com) * AU_PER_PC)[:2].tolist())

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

    return {
        "etas_kep": etas_kep,
        "err_kep": err_kep,
        "etas_pl": etas_pl,
        "err_pl_hhs": err_pl_hhs,
        "err_pl_fsi": err_pl_fsi,
        "traj": {str(k): v for k, v in traj.items()},
        "t_orb": t_orb.tolist(),
        "de_orb": de_orb.tolist(),
        "t_fl": t_fl.tolist(),
        "de_fl": de_fl.tolist(),
        "dp_fl": dp_fl.tolist(),
        "dl_fl": dl_fl.tolist(),
    }


def plot_fig1(data: dict, out_dir: Path, metrics: dict):
    etas_kep = np.array(data["etas_kep"])
    err_kep = np.array(data["err_kep"])
    etas_pl = np.array(data["etas_pl"])
    err_pl_hhs = np.array(data["err_pl_hhs"])
    err_pl_fsi = np.array(data["err_pl_fsi"])
    t_orb = np.array(data["t_orb"])
    de_orb = np.array(data["de_orb"])
    t_fl = np.array(data["t_fl"])
    de_fl = np.array(data["de_fl"])
    dp_fl = np.array(data["dp_fl"])
    dl_fl = np.array(data["dl_fl"])

    slope_kep = float(np.polyfit(np.log10(etas_kep[:5]), np.log10(err_kep[:5]), 1)[0])
    slope_fsi = float(np.polyfit(np.log10(etas_pl), np.log10(err_pl_fsi), 1)[0])
    metrics["symplectic"] = {
        "kepler_e09_slope": round(slope_kep, 2),
        "planets_fsi_slope": round(slope_fsi, 2),
        "kepler_e09_eta008_max_dE": float(err_kep[-1]),
        "planets_floor_max_dE": float(np.max(de_fl)),
        "planets_floor_max_dP_kms": float(np.max(dp_fl)),
        "planets_floor_max_dL": float(np.max(dl_fl)),
    }

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.2), constrained_layout=True)

    # Panel (a): 4th-order symplectic convergence — expand top ylim so upper-left legend is 100% clear of all curves
    ax = axes[0]
    ax.loglog(etas_kep, err_kep, "o-", color="#1f77b4", ms=6.5, label=rf"HHS-FSI Kepler $e=0.9$, $10^3 P$")
    ax.loglog(etas_pl, err_pl_hhs, "s-", color="#ff7f0e", ms=6.0, label="HHS-FSI Outer Solar System")
    ax.loglog(etas_pl, err_pl_fsi, "^--", color="#2ca02c", ms=6.0, label=rf"Flat FSI (slope {slope_fsi:.2f})")
    eta_ref = np.array([0.008, 0.128])
    ax.loglog(eta_ref, 2.5e-11 * (eta_ref / 0.008) ** 4, ":", color="0.25", lw=1.6, label=r"$\propto \eta^4$ reference")
    ax.set_xlim(6.2e-3, 1.65e-1)
    ax.set_ylim(2.5e-12, 3.0e-4)
    ax.set_xlabel(r"Timestep parameter $\eta$")
    ax.set_ylabel(r"$\max_t\, |\Delta E / E_0|$")
    decorate(ax)
    panel_tag(ax, "a")
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.97), frameon=False, fontsize=11.0)

    # Panel (b): Outer Solar System orbits — expand ylim to [-35, 44] so legend sits cleanly in empty space above Neptune
    ax = axes[1]
    names = ["Sun", "Jupiter", "Saturn", "Uranus", "Neptune"]
    colors = ["#e69f00", "#d55e00", "#cc79a7", "#0072b2", "#009e73"]
    ax.scatter([0], [0], color=colors[0], s=60, zorder=5, label="Sun")
    for pid in range(1, 5):
        pts = np.array(data["traj"][str(pid)])
        # Skip initial radial connector artifact if any: plot continuous trajectory
        ax.plot(pts[:, 0], pts[:, 1], lw=1.5, color=colors[pid], label=names[pid])
        ax.scatter([pts[-1, 0]], [pts[-1, 1]], color=colors[pid], s=26, zorder=6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-38, 38)
    ax.set_ylim(-35, 45)
    ax.set_xlabel(r"$x\ [\mathrm{AU}]$")
    ax.set_ylabel(r"$y\ [\mathrm{AU}]$")
    decorate(ax)
    panel_tag(ax, "b")
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.97), ncol=3, columnspacing=0.9, handletextpad=0.4, frameon=False, fontsize=10.5)

    # Panel (c): Bounded symplectic energy & FP64 floor — expand top ylim to 5e-8 so legend sits cleanly above curves
    ax = axes[2]
    # Subsample t_orb slightly for clean rendering without solid thick band
    stride = max(1, len(t_orb) // 450)
    ax.semilogy(t_orb[::stride] * 1e6, np.maximum(de_orb[::stride], 1e-17), "-", color="#1f77b4", lw=1.35,
                label=r"$|\Delta E/E_0|$ ($\eta=0.016$, bounded)")
    ax.semilogy(t_fl * 1e6, np.maximum(de_fl, 1e-17), "-", color="#ff7f0e", lw=1.8,
                label=r"$|\Delta E/E_0|$ ($\eta=0.004$, int64 + Kahan)")
    ax.semilogy(t_fl * 1e6, np.maximum(dl_fl, 1e-17), "--", color="#2ca02c", lw=1.6,
                label=r"$|\Delta \mathbf{L}/\mathbf{L}_0|$ ($\eta=0.004$)")
    ax.set_xlim(-40, 2060)
    ax.set_ylim(2e-17, 1.5e-8)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Relative conservation error")
    decorate(ax)
    panel_tag(ax, "c")
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.97), frameon=False, fontsize=10.8)

    out_path = out_dir / "showcase_symplectic_hhs.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def compute_fig2_data(exe: str):
    print("[2/3] Running Wang+2020 ZLK Hierarchical Triple (SDAR vs plain LogH)...")
    kl_fine = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "1.6e-3", "DT_MAX_MYR": "1.0e-5", "PRINT_INTERVAL": "1"}
    out_sdar, _, _, _, _ = run_cfg(exe, {**kl_fine, "SDAR": "true"})

    kl_bench = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "5.0e-5", "DT_MAX_MYR": "1.0e-5", "PRINT_INTERVAL": "1"}
    out_plain_50, _, _, _, _ = run_cfg(exe, {**kl_bench, "SDAR": "false"}, env={"NBODY_LOGH_MAX_STEPS": "5000000"})
    out_sdar_50, _, _, _, _ = run_cfg(exe, {**kl_bench, "SDAR": "true"})

    kl_logh = {**rc.KL_TRIPLE, "TOTAL_TIME_MYR": "2.2e-4", "DT_MAX_MYR": "1.0e-5", "PRINT_INTERVAL": "1"}
    out_plain_short, _, _, _, _ = run_cfg(exe, {**kl_logh, "SDAR": "false"}, env={"NBODY_LOGH_MAX_STEPS": "5000000"})
    out_sdar_short, _, _, _, _ = run_cfg(exe, {**kl_logh, "SDAR": "true"})

    tr_sdar = parse_triple_series(out_sdar)
    tr_plain_short = parse_triple_series(out_plain_short)
    gbs_p50, _, _, _ = rc.sdar_stats(out_plain_50)
    gbs_s50, _, _, _ = rc.sdar_stats(out_sdar_50)
    gbs_plain, _, _, _ = rc.sdar_stats(out_plain_short)
    gbs_sdar_s, _, _, _ = rc.sdar_stats(out_sdar_short)
    t_sd_myr, de_sd, _, dl_sd = parse_step_series(out_sdar)
    t_pl_myr, de_pl, _, _ = parse_step_series(out_plain_short)

    gbs_step_plain = [int(m) for m in re.findall(r"\(gbs=(\d+)", out_plain_short)]
    gbs_step_sdar = [int(m) for m in re.findall(r"\(gbs=(\d+)", out_sdar_short)]
    e_diff_50 = float(np.max(np.abs(parse_triple_series(out_sdar_50)[:, 2] - parse_triple_series(out_plain_50)[:, 2])))

    return {
        "tr_sdar": tr_sdar.tolist(),
        "tr_plain_short": tr_plain_short.tolist(),
        "gbs_p50": int(gbs_p50),
        "gbs_s50": int(gbs_s50),
        "gbs_plain": int(gbs_plain),
        "gbs_sdar_s": int(gbs_sdar_s),
        "gbs_step_plain": gbs_step_plain,
        "gbs_step_sdar": gbs_step_sdar,
        "t_sd_myr": t_sd_myr.tolist(),
        "de_sd": de_sd.tolist(),
        "dl_sd": dl_sd.tolist(),
        "t_pl_myr": t_pl_myr.tolist(),
        "de_pl": de_pl.tolist(),
        "e_diff_50": e_diff_50,
    }


def plot_fig2(data: dict, out_dir: Path, metrics: dict):
    tr_sdar = np.array(data["tr_sdar"])
    tr_plain_short = np.array(data["tr_plain_short"])
    gbs_p50 = data["gbs_p50"]
    gbs_s50 = data["gbs_s50"]
    gbs_plain = data["gbs_plain"]
    gbs_sdar_s = data["gbs_sdar_s"]
    gbs_step_plain = np.array(data["gbs_step_plain"])
    gbs_step_sdar = np.array(data["gbs_step_sdar"])
    t_sd_myr = np.array(data["t_sd_myr"])
    de_sd = np.array(data["de_sd"])
    dl_sd = np.array(data["dl_sd"])
    t_pl_myr = np.array(data["t_pl_myr"])
    de_pl = np.array(data["de_pl"])
    e_diff_50 = data["e_diff_50"]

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

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.2), constrained_layout=True)

    # Panel (a): ZLK eccentricity & inclination cycles — add generous headroom above 10^-1 for legend & tag (zero overlap!)
    ax = axes[0]
    ax2 = ax.twinx()
    l1 = ax.plot(tr_sdar[:, 0], 1.0 - tr_sdar[:, 2], "-", color="#1f77b4", lw=2.0,
                 label=r"$1 - e_{\mathrm{in}}$ (SDAR, $\kappa \leq 52$)")
    l2 = ax.plot(tr_plain_short[::2, 0], 1.0 - tr_plain_short[::2, 2], "o", color="0.1", ms=5.0,
                 mfc="none", mew=1.3, label=r"$1 - e_{\mathrm{in}}$ (plain LogH)")
    l3 = ax2.plot(tr_sdar[:, 0], tr_sdar[:, 3], "--", color="#d95f02", lw=1.6,
                  label=r"$i_{\mathrm{mut}}$ [deg]")
    ax.set_yscale("log")
    ax.set_xlim(-30, 1650)
    ax.set_ylim(2.5e-3, 5.5e-1)
    ax2.set_ylim(14, 108)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Inner pericentre factor $1 - e_{\mathrm{in}}$", color="#1f77b4")
    ax2.set_ylabel(r"Mutual inclination $i_{\mathrm{mut}}$ [deg]", color="#d95f02")
    decorate(ax, right_ticks=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_tag(ax, "a")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", bbox_to_anchor=(0.98, 0.98),
              frameon=False, fontsize=10.5)

    # Panel (b): Cumulative GBS steps vs physical time — clean legend in lower right, no floating box over curves!
    ax = axes[1]
    n_cmp = min(len(gbs_step_plain), len(gbs_step_sdar))
    t_grid = np.arange(1, n_cmp + 1) * 10.0
    ax.semilogy(t_grid, np.cumsum(gbs_step_plain[:n_cmp]), "o-", color="0.30", ms=5.0,
                label=f"Plain LogH ({gbs_plain/1e6:.2f}M steps)")
    ax.semilogy(t_grid, np.cumsum(gbs_step_sdar[:n_cmp]), "s-", color="#2ca02c", ms=5.0,
                label=f"SDAR ({gbs_sdar_s/1e6:.2f}M; {speedup_220:.1f}× fewer)")
    ax.set_xlim(0, 252)
    ax.set_ylim(2.2e3, 4.5e7)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Cumulative GBS extrapolation steps")
    decorate(ax)
    panel_tag(ax, "b")
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.04), frameon=False, fontsize=11.0)

    # Panel (c): Conservation across 1,600 yr — lower-right open region [500..1600, 1e-15..3e-11] is 100% empty!
    ax = axes[2]
    ax.semilogy(t_sd_myr * 1e6, np.maximum(de_sd, 1e-16), "-", color="#1f77b4",
                label=r"SDAR $|\Delta E/E_0|$ (with $E_{\mathrm{sd}}$ book)")
    ax.semilogy(t_pl_myr[::2] * 1e6, np.maximum(de_pl[::2], 1e-16), "o", color="0.25", ms=4.8,
                label=r"Plain LogH $|\Delta E/E_0|$")
    ax.semilogy(t_sd_myr * 1e6, np.maximum(dl_sd, 1e-16), "--", color="#2ca02c",
                label=r"SDAR $|\Delta \mathbf{L}/\mathbf{L}_0|$")
    ax.set_xlim(-30, 1650)
    ax.set_ylim(5e-16, 8e-4)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Relative conservation error")
    decorate(ax)
    panel_tag(ax, "c")
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.04), frameon=False, fontsize=10.8)

    out_path = out_dir / "showcase_kozai_sdar.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def compute_fig3_data(exe: str):
    print("[3/3] Running Relativistic Spin-Orbit Precession, GW Inspiral & Cluster Mergers...")
    spin_cfg = {**rc.SPIN_PREC, "TOTAL_TIME_MYR": "4e-9", "DT_MAX_MYR": "1e-10", "PRINT_INTERVAL": "1"}
    out_sp, _, _, _, _ = run_cfg(exe, spin_cfg)
    rate_so, sp_rows = parse_spin_series(out_sp)
    out_sj, _, _, _, _ = run_cfg(exe, {**rc.SPIN_J, "TOTAL_TIME_MYR": "4e-9", "DT_MAX_MYR": "1e-10", "PRINT_INTERVAL": "1"})
    _, sj_rows = parse_spin_series(out_sj)

    insp_cfg = {
        **rc.COLL_ISCO,
        "TRIPLE_A_IN_PC": "5.2e-11",
        "TRIPLE_E_IN": "0.5",
        "TOTAL_TIME_MYR": "3.0e-12",
        "DT_MAX_MYR": "4.0e-14",
        "PRINT_INTERVAL": "1",
    }
    out_gw, frames_gw, _, gw_dat, _ = run_cfg(exe, insp_cfg, dumps=True)
    C_KMS = 299792.458
    PC_TO_RS = 1.0 / (2.0 * rc.G_CODE * 20.0 / (C_KMS ** 2))
    t_gw_steps, a_over_rs, e_gw_track = [], [], []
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
            t_gw_steps.append(float(step_times[idx] * 1e6 * 3.15576e7))
            a_over_rs.append(float(a_pc * PC_TO_RS))
            e_gw_track.append(float(ecc))

    merg_cfg = {**rc.MERGERS, "HOST_SUBTREE_MAX": "0", "PRINT_INTERVAL": "1"}
    out_m, frames_m, mt_m, _, _ = run_cfg(exe, merg_cfg, dumps=True)
    t_m, de_m, dp_m, dl_m = parse_step_series(out_m)
    n_alive = [len(fr) for fr in frames_m[1:]]
    n_mergers_total = len([l for l in mt_m.splitlines() if l.strip() and not l.startswith("#")])
    gw_rows = rc.gw_rows(gw_dat)
    merg_row = [r for r in gw_rows if r["kind"] == "MERGER"][0]

    return {
        "rate_so": rate_so,
        "sp_rows": sp_rows.tolist(),
        "sj_rows": sj_rows.tolist(),
        "t_gw_steps": t_gw_steps,
        "a_over_rs": a_over_rs,
        "e_gw_track": e_gw_track,
        "merg_row": merg_row,
        "t_m": t_m.tolist(),
        "de_m": de_m.tolist(),
        "dp_m": dp_m.tolist(),
        "dl_m": dl_m.tolist(),
        "n_alive": n_alive,
        "n_mergers_total": n_mergers_total,
    }


def plot_fig3(data: dict, out_dir: Path, metrics: dict):
    rate_so = data["rate_so"]
    sp_rows = np.array(data["sp_rows"])
    sj_rows = np.array(data["sj_rows"])
    t_gw_steps = np.array(data["t_gw_steps"])
    a_over_rs = np.array(data["a_over_rs"])
    e_gw_track = np.array(data["e_gw_track"])
    merg_row = data["merg_row"]
    t_m = np.array(data["t_m"])
    de_m = np.array(data["de_m"])
    dp_m = np.array(data["dp_m"])
    dl_m = np.array(data["dl_m"])
    n_alive = np.array(data["n_alive"])
    n_mergers_total = data["n_mergers_total"]

    chi_rem = math.sqrt(sum(merg_row[f"chi_rem_{c}"] ** 2 for c in "xyz"))
    metrics["pn_mergers"] = {
        "spin_precession_rel_err": round(float(abs(sp_rows[-1, 3] - 1.0)), 5),
        "spin_norm_drift": float(np.max(sp_rows[:, 0])),
        "spin_total_J_drift": float(np.max(sj_rows[:, 1])),
        "bh_merger_chi_rem": round(float(chi_rem), 4),
        "bh_merger_m_rem_msun": round(float(merg_row["m_rem"]), 4),
        "cluster_mergers_count": int(n_mergers_total),
        "cluster_mergers_max_dE": float(np.max(de_m)),
        "cluster_mergers_max_dL": float(np.max(dl_m)),
        "cluster_mergers_max_dP_kms": float(np.max(dp_m)),
    }

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.2), constrained_layout=True)

    # Panel (a): Spin-orbit precession vs 1.5PN analytic rate — x in Myr*10^3 -> use milliyr [10^-3 yr] so ticks are 0, 1, 2, 3, 4!
    ax = axes[0]
    t_sp_tu = np.arange(1, len(sp_rows) + 1) * (1e-10 / rc.TU_MYR)
    t_sp_myr3 = np.arange(1, len(sp_rows) + 1) * 0.1  # in 10^-3 yr
    ax.plot(t_sp_myr3[::2], sp_rows[::2, 2], "o", color="#1f77b4", ms=5.5, label=r"RUMI++ LogH $\phi_{\mathbf{S}_1}(t)$")
    ax.plot(t_sp_myr3, rate_so * t_sp_tu, "-", color="#ff7f0e", lw=2.0, label=r"1.5PN Kidder $\Omega_{\mathrm{SO}} t$")
    ax.set_xlim(-0.15, 4.25)
    ax.set_ylim(-0.004, 0.142)
    ax.set_xlabel(r"Time [$10^{-3}\ \mathrm{yr}$]")
    ax.set_ylabel(r"Spin precession $\phi_{\mathbf{S}_1}$ [rad]")
    decorate(ax)
    panel_tag(ax, "a")
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.97), frameon=False, fontsize=11.0)

    # Panel (b): Relativistic 1-3.5PN BH-BH inspiral — expand top ylim of BOTH axes so upper-right legend is completely clear!
    ax = axes[1]
    ax2 = ax.twinx()
    rp_over_rs = a_over_rs * (1.0 - e_gw_track)
    l1 = ax.plot(t_gw_steps, a_over_rs, "o-", color="#1f77b4", ms=4.8, label=r"$a(t) / R_S$")
    l1b = ax.plot(t_gw_steps, rp_over_rs, "^-", color="#009e73", ms=4.8, label=r"$r_p(t) / R_S = a(1-e)/R_S$")
    l2 = ax.axhline(10.0, ls=":", color="#d55e00", lw=1.6, label=r"Merger threshold $10\,R_S$")
    l3 = ax2.plot(t_gw_steps, e_gw_track, "s--", color="#cc79a7", ms=4.5, label=r"Eccentricity $e(t)$")
    ax.set_xlim(-0.8, 18.8)
    ax.set_ylim(7.5, 35.5)
    ax2.set_ylim(0.16, 0.64)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"Separation $/ R_S$ ($M = 20\,M_\odot$)", color="#1f77b4")
    ax2.set_ylabel(r"Eccentricity $e$", color="#cc79a7")
    decorate(ax, right_ticks=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_tag(ax, "b")
    lines = l1 + l1b + [l2] + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", bbox_to_anchor=(0.98, 0.98),
              ncol=2, columnspacing=0.9, handletextpad=0.4, frameon=False, fontsize=10.2)

    # Panel (c): Cluster mergers across HHS depths 0-10 — separate bands cleanly:
    # purple merger curve near top (74..78 -> ylim 72..79.2), conservation curves near bottom (1e-16..1e-14 -> ylim 1e-17..1e-9),
    # leaving the entire middle band [y_frac 0.35..0.68] 100% empty for the legend!
    ax = axes[2]
    ax2 = ax.twinx()
    m_len = min(len(t_m), len(n_alive))
    t_ns = np.arange(1, m_len + 1)
    l1 = ax.plot(t_ns, 400 - n_alive[:m_len], "o-", color="#7570b3", ms=4.8,
                 label=f"Cumulative stellar mergers ({n_mergers_total})")
    l2 = ax2.semilogy(t_ns, np.maximum(de_m[:m_len], 1e-17), "s-", color="#1f77b4", ms=4.4,
                      label=r"$|\Delta E/E_0|$ (with $E_{\mathrm{merge}}$ book)")
    l3 = ax2.semilogy(t_ns, np.maximum(dl_m[:m_len], 1e-17), "^--", color="#2ca02c", ms=4.4,
                      label=r"$|\Delta \mathbf{L}/\mathbf{L}_0|$ (with $\mathbf{L}_{\mathrm{sink}}$)")
    ax.set_xlim(0.2, 20.8)
    ax.set_ylim(71.5, 79.8)
    ax2.set_ylim(3e-17, 1e-9)
    ax.set_xlabel("Top-level HHS step")
    ax.set_ylabel("Cumulative in-recursion mergers", color="#7570b3")
    ax2.set_ylabel("Booked conservation error", color="#1f77b4")
    decorate(ax, right_ticks=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_tag(ax, "c")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", bbox_to_anchor=(0.98, 0.52),
              frameon=False, fontsize=10.8)

    out_path = out_dir / "showcase_pn_mergers.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: make_showcase_figures.py /path/to/nbody-kokkos [--only 1,2,3] [--replot-from-cache]")
    exe = str(Path(sys.argv[1]).resolve())
    only = {1, 2, 3}
    replot = "--replot-from-cache" in sys.argv
    if "--only" in sys.argv:
        idx = sys.argv.index("--only")
        only = {int(x) for x in sys.argv[idx + 1].split(",")}

    out_dir = REPO / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path("/tmp/rumi_showcase_cache.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    mpath = out_dir / "showcase_metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() else {}

    apply_style()

    if 1 in only:
        if not (replot and "fig1" in cache):
            cache["fig1"] = compute_fig1_data(exe)
            cache_path.write_text(json.dumps(cache))
        plot_fig1(cache["fig1"], out_dir, metrics)

    if 2 in only:
        if not (replot and "fig2" in cache):
            cache["fig2"] = compute_fig2_data(exe)
            cache_path.write_text(json.dumps(cache))
        plot_fig2(cache["fig2"], out_dir, metrics)

    if 3 in only:
        if not (replot and "fig3" in cache):
            cache["fig3"] = compute_fig3_data(exe)
            cache_path.write_text(json.dumps(cache))
        plot_fig3(cache["fig3"], out_dir, metrics)

    mpath.write_text(json.dumps(metrics, indent=2) + "\n")
    print("All showcase figures generated successfully.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
