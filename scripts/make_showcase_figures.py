#!/usr/bin/env python3
"""Generate RUMI++ few-body verification showcase figures using verbatim LUNA figstyle.py.

Follows LUNA/src/luna/utils/figstyle.py:
- FIGSIZE = (6.4, 4.8) per panel -> (3 * 6.4, 4.8) per 3-panel row.
- Full 4-sided axes box, inward major/minor ticks, subtle solid 0.80 major grid, zero plot titles.
- Automated pixel-bbox intersection gate asserting zero overlaps between legends and plotted curves/markers.
- Optional --replot-from-cache re-renders all four rows in ~1 s from cached simulation outputs.

Usage:
    MPLCONFIGDIR=/tmp/mpl python3 scripts/make_showcase_figures.py /path/to/nbody-kokkos [--replot-from-cache]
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

import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO / "tests"))
from figstyle import FIGSIZE, apply_style, decorate as _decorate_luna  # noqa: E402
import run_case as rc  # noqa: E402
from test_reference_solutions import find_ref_root  # noqa: E402

TIME_UNIT_MYR = 0.977792


def decorate(ax, right_ticks=True):
    _decorate_luna(ax)
    if not right_ticks:
        ax.tick_params(which="both", right=False)


def panel_tag(ax, letter, x=0.035, y=0.955):
    return ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        bbox=dict(fc="white", ec="none", pad=1.2),
        zorder=6,
    )


def assert_no_overlaps(fig, name: str):
    fig.canvas.draw()
    bad = []
    for idx, ax in enumerate(fig.axes):
        leg = ax.get_legend()
        if not leg:
            continue
        box = leg.get_window_extent()
        for ax2 in fig.axes:
            if not ax2.get_window_extent().overlaps(box):
                continue
            for ln in ax2.get_lines():
                xy = ln.get_transform().transform(
                    np.ma.filled(np.ma.array(ln.get_xydata(), dtype=float), np.nan)
                )
                xy = xy[np.isfinite(xy).all(axis=1)]
                if len(xy) == 0:
                    continue
                if ln.get_linestyle() != "None" and len(xy) > 1:
                    if MplPath(xy).intersects_bbox(box, filled=False):
                        bad.append(f"ax[{idx}] line '{ln.get_label()}'")
                elif ln.get_marker() not in (None, "None", "", " "):
                    if any(box.contains(px, py) for px, py in xy):
                        bad.append(f"ax[{idx}] marker '{ln.get_label()}'")
            for col in ax2.collections:
                offs = col.get_offsets()
                if len(offs):
                    pts = col.get_offset_transform().transform(np.asarray(offs, dtype=float))
                    if any(box.contains(px, py) for px, py in pts):
                        bad.append(f"ax[{idx}] scatter '{col.get_label()}'")
    if bad:
        raise RuntimeError(f"{name}: legend overlaps plotted artist(s): {bad}")


def run_cfg(exe: str, cfg: dict, env: dict | None = None, dumps: bool = False):
    base_env = {**os.environ, "OMP_PROC_BIND": "false", "OMP_NUM_THREADS": "4"}
    if env:
        base_env.update(env)
    if dumps:
        base_env["NBODY_DUMP"] = "1"
    with tempfile.TemporaryDirectory() as d:
        full_cfg = {**rc.OLD_DEFAULTS, **cfg}
        Path(d, "config.txt").write_text("".join(f"{k} = {v}\n" for k, v in full_cfg.items()))
        t0 = time.perf_counter()
        proc = subprocess.run(
            [exe], cwd=d, capture_output=True, text=True, env=base_env, timeout=300
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"nbody-kokkos exited {proc.returncode}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
            )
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


def run_ic(exe: str, m, x0, v0, t_end: float, n_steps: int, print_every: int, extra_cfg: dict):
    dt = t_end / n_steps
    with tempfile.TemporaryDirectory() as d:
        ic = Path(d, "ic.txt")
        ic.write_text(
            "".join(
                f"{m[i]:.17g} {x0[i, 0]:.17g} {x0[i, 1]:.17g} {x0[i, 2]:.17g} "
                f"{v0[i, 0]:.17g} {v0[i, 1]:.17g} {v0[i, 2]:.17g}\n"
                for i in range(len(m))
            )
        )
        base_cfg = dict(
            TEST_CASE="particle_file",
            IC_FILE=str(ic),
            INTEGRATOR="hhs",
            G_OVERRIDE="1.0",
            TOTAL_TIME_MYR=f"{(t_end - 0.5 * dt) * TIME_UNIT_MYR:.17g}",
            DT_MAX_CODE=f"{dt:.17g}",
            DT_MIN_MYR="1e-18",
            SOFTENING_PC="0",
            PRINT_INTERVAL=str(print_every),
            PROFILING="false",
        )
        cfg = {**base_cfg, **extra_cfg}
        Path(d, "config.txt").write_text("".join(f"{k} = {v}\n" for k, v in cfg.items()))
        res = subprocess.run(
            [exe],
            cwd=d,
            capture_output=True,
            text=True,
            timeout=180,
            env={**os.environ, "NBODY_DUMP": "1", "OMP_NUM_THREADS": "1", "OMP_PROC_BIND": "false"},
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"nbody-kokkos exited {res.returncode}:\n{res.stdout[-1500:]}{res.stderr[-1500:]}"
            )
        dumps = sorted(Path(d).glob("dump_*.bin"), key=lambda f: int(f.stem.split("_")[1]))
        snaps = []
        for f in dumps:
            raw = f.read_bytes()
            n = struct.unpack_from("i", raw)[0]
            arr = np.frombuffer(raw, dtype=np.float64, offset=4).reshape(n, 9).copy()
            arr = arr[np.argsort(arr[:, 0])]
            snaps.append(arr)
        m_de = re.search(r"max \|dE/E0\|\s*=\s*(\S+)", res.stdout)
        max_de = float(m_de.group(1)) if m_de else 1.0
        return np.array(snaps), max_de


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


def triple_imut_ecc(m, snap):
    r1 = snap[1, 2:5] - snap[0, 2:5]
    v1 = snap[1, 5:8] - snap[0, 5:8]
    m12 = m[0] + m[1]
    rcm = (m[0] * snap[0, 2:5] + m[1] * snap[1, 2:5]) / m12
    vcm = (m[0] * snap[0, 5:8] + m[1] * snap[1, 5:8]) / m12
    r2 = snap[2, 2:5] - rcm
    v2 = snap[2, 5:8] - vcm
    h1 = np.cross(r1, v1)
    h2 = np.cross(r2, v2)
    cos_i = float(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2)))
    ev = np.cross(v1, h1) / m12 - r1 / np.linalg.norm(r1)
    ecc = float(np.linalg.norm(ev))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_i)))), ecc


def peters_g(e):
    return (
        (e ** (12.0 / 19.0)) / (1.0 - e * e) * ((1.0 + 121.0 / 304.0 * e * e) ** (870.0 / 2299.0))
    )


def compute_row0(exe: str, ref_root: Path):
    print(
        "[1/4] Computing reference few-body benchmarks (Figure-8, Pythagorean, Octupole EKL flip)..."
    )
    f8 = np.load(ref_root / "nbody/dop853/figure8_choreography/figure8_3T.npz")
    snaps_f8, de_f8 = run_ic(
        exe,
        f8["masses"],
        f8["pos"][0],
        f8["vel"][0],
        float(f8["t"][-1]),
        360,
        1,
        dict(
            COLLISIONAL="true",
            R_NGB="10",
            R_NGB_MAX="10",
            ETA_GBS="1e-13",
            PN_ORDER="0",
            SSE_ENABLED="false",
            TEST_STELLAR_RADIUS_RSUN="0",
            R_ESCAPE_RH="0",
            R_ESCAPE_RJ="0",
        ),
    )
    pyth = np.load(ref_root / "nbody/mstar/pythagorean_3body/pythagorean_t20.npz")
    snaps_py, de_py = run_ic(
        exe,
        pyth["masses"],
        pyth["pos"][0],
        pyth["vel"][0],
        float(pyth["t"][-1]),
        1000,
        1,
        dict(
            COLLISIONAL="true",
            R_NGB="20",
            R_NGB_MAX="20",
            ETA_GBS="1e-13",
            PN_ORDER="0",
            SSE_ENABLED="false",
            TEST_STELLAR_RADIUS_RSUN="0",
            R_ESCAPE_RH="0",
            R_ESCAPE_RJ="0",
        ),
    )
    ekl = np.load(ref_root / "nbody/mstar/octupole_ekl_triple/octupole_ekl_flip.npz")
    n_ekl = 80
    snaps_ekl, de_ekl = run_ic(
        exe,
        ekl["masses"],
        ekl["pos"][0],
        ekl["vel"][0],
        float(ekl["t"][n_ekl]),
        n_ekl * 4,
        1,
        dict(
            COLLISIONAL="true",
            R_NGB="5000",
            R_NGB_MAX="5000",
            SECULAR_TRIPLES="false",
            SDAR="false",
            ETA_GBS="1e-13",
            PN_ORDER="0",
            SSE_ENABLED="false",
            TEST_STELLAR_RADIUS_RSUN="0",
            R_ESCAPE_RH="0",
            R_ESCAPE_RJ="0",
            ETA_RESTART="0",
            DT_MIN_MYR="1e-12",
        ),
    )
    t_ekl = (np.linspace(0.0, float(ekl["t"][n_ekl]), len(snaps_ekl)) / 1e6).tolist()
    ie_series = [triple_imut_ecc(ekl["masses"], s) for s in snaps_ekl]
    return {
        "f8_xy": snaps_f8[:, 0, 2:4].tolist(),
        "f8_p0": f8["pos"][0, :, :2].tolist(),
        "f8_ref_xy": f8["pos"][::9, 0, :2].tolist(),
        "dx_f8": float(np.max(np.abs(snaps_f8[-1, :, 2:5] - f8["pos"][-1]))),
        "de_f8": de_f8,
        "py_xy": snaps_py[:, :, 2:4].tolist(),
        "py_p0": pyth["pos"][0, :, :2].tolist(),
        "py_pf": pyth["pos"][-1, :, :2].tolist(),
        "dx_py": float(np.max(np.abs(snaps_py[-1, :, 2:5] - pyth["pos"][-1]))),
        "de_py": de_py,
        "t_ekl": t_ekl,
        "ie_series": ie_series,
        "t_ekl_ref": (ekl["t"][: n_ekl + 1] / 1e6).tolist(),
        "i_ekl_ref": np.degrees(
            np.arccos(np.clip(ekl["cos_imut"][: n_ekl + 1], -1.0, 1.0))
        ).tolist(),
        "e_ekl_ref": ekl["ecc_in"][: n_ekl + 1].tolist(),
        "de_ekl": de_ekl,
    }


def plot_row0(d: dict, out_dir: Path, metrics: dict):
    f8_xy = np.array(d["f8_xy"])
    f8_p0 = np.array(d["f8_p0"])
    f8_ref = np.array(d["f8_ref_xy"])
    py_xy = np.array(d["py_xy"])
    py_p0 = np.array(d["py_p0"])
    py_pf = np.array(d["py_pf"])
    t_ekl = np.array(d["t_ekl"])
    ie = np.array(d["ie_series"])
    t_ekl_ref = np.array(d["t_ekl_ref"])
    e_ekl_ref = np.array(d["e_ekl_ref"])

    metrics["fewbody_reference"] = {
        "figure8_3T_max_dx": d["dx_f8"],
        "figure8_3T_max_dE": d["de_f8"],
        "pythagorean_t20_max_dx": d["dx_py"],
        "pythagorean_t20_max_dE": d["de_py"],
        "octupole_ekl_max_i_deg": round(float(np.max(ie[:, 0])), 2),
        "octupole_ekl_min_1_minus_e": float(np.min(1.0 - ie[:, 1])),
        "octupole_ekl_max_dE": d["de_ekl"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=True)

    ax = axes[0]
    ax.plot(f8_xy[:, 0], f8_xy[:, 1], "-", color="#1f77b4", lw=2.0, label="RUMI++ LogH ($3T$)")
    ax.plot(
        f8_ref[:, 0],
        f8_ref[:, 1],
        "o",
        color="0.15",
        ms=5.0,
        mfc="none",
        mew=1.2,
        label="DOP853 reference",
    )
    cols_b = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for b in range(3):
        ax.scatter(
            [f8_p0[b, 0]],
            [f8_p0[b, 1]],
            s=54,
            color=cols_b[b],
            zorder=5,
            label="Bodies $1,2,3$ ($t=0,3T$)" if b == 0 else None,
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.20, 1.20)
    ax.set_ylim(-0.58, 1.06)
    ax.set_xlabel(r"$x$ [code units]")
    ax.set_ylabel(r"$y$ [code units]")
    decorate(ax)
    panel_tag(ax, "a")
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.98), frameon=False, fontsize=10.5)

    ax = axes[1]
    ymax_py = float(np.max(py_xy[:, :, 1]))
    ymin_py = float(np.min(py_xy[:, :, 1]))
    xmin_py = float(np.min(py_xy[:, :, 0]))
    xmax_py = float(np.max(py_xy[:, :, 0]))
    p_cols = ["#1f77b4", "#d95f02", "#009e73"]
    p_labs = [r"$m_1 = 3$", r"$m_2 = 4$", r"$m_3 = 5$"]
    for b in range(3):
        ax.plot(
            py_xy[:, b, 0],
            py_xy[:, b, 1],
            "-",
            color=p_cols[b],
            lw=1.35,
            alpha=0.92,
            label=p_labs[b],
        )
        ax.scatter([py_p0[b, 0]], [py_p0[b, 1]], marker="s", s=38, color=p_cols[b], zorder=5)
        ax.scatter(
            [py_pf[b, 0]],
            [py_pf[b, 1]],
            marker="o",
            s=52,
            facecolors="none",
            edgecolors="0.1",
            linewidths=1.5,
            zorder=6,
            label="MSTAR $t=20$" if b == 2 else None,
        )
    span_y = ymax_py - ymin_py
    ax.set_xlim(xmin_py - 0.35, xmax_py + 0.35)
    ax.set_ylim(ymin_py - 0.10 * span_y, ymax_py + 0.36 * span_y)
    ax.set_xlabel(r"$x$ [code units]")
    ax.set_ylabel(r"$y$ [code units]")
    decorate(ax)
    panel_tag(ax, "b")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.4,
        frameon=False,
        fontsize=10.5,
    )

    ax = axes[2]
    ax2 = ax.twinx()
    l1 = ax.semilogy(
        t_ekl,
        1.0 - ie[:, 1],
        "-",
        color="#1f77b4",
        lw=1.85,
        label=r"$1 - e_{\mathrm{in}}$ (RUMI++)",
    )
    l2 = ax.semilogy(
        t_ekl_ref[::4],
        1.0 - e_ekl_ref[::4],
        "o",
        color="0.15",
        ms=4.8,
        mfc="none",
        mew=1.2,
        label="MSTAR reference",
    )
    l3 = ax2.plot(t_ekl, ie[:, 0], "--", color="#d95f02", lw=1.7, label=r"$i_{\mathrm{mut}}$ [deg]")
    ax2.axhline(90.0, ls=":", color="0.45", lw=1.1)
    i_min = float(np.min(ie[:, 0]))
    ax.set_xlim(-0.08, float(t_ekl[-1]) * 1.04)
    ax.set_ylim(2.2e-5, 50.0)
    ax2.set_ylim(max(0.0, i_min - 8.0), 245)
    ax.set_xlabel(r"Time [$10^6$ code units]")
    ax.set_ylabel(r"Inner pericentre factor $1 - e_{\mathrm{in}}$", color="#1f77b4")
    ax2.set_ylabel(r"Mutual inclination $i_{\mathrm{mut}}$ [deg]", color="#d95f02")
    decorate(ax, right_ticks=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_tag(ax, "c")
    lines = l1 + l2 + l3
    ax.legend(
        lines,
        [l.get_label() for l in lines],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=False,
        fontsize=10.5,
    )

    out_path = out_dir / "showcase_fewbody_reference.png"
    assert_no_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def compute_row1(exe: str):
    print("[2/4] Computing Symplectic 4th-order HHS-FSI & Outer Solar System...")
    etas_kep = [0.064, 0.032, 0.016, 0.008]
    err_kep = []
    for eta in etas_kep:
        s = f"{eta:.4g}"
        out, _, _, _, _ = run_cfg(
            exe,
            {
                **rc.FROST4,
                "BINARY_E": "0.9",
                "ETA": s,
                "ETA_FF": s,
                "ETA_FB": s,
                "PRINT_INTERVAL": "20",
            },
        )
        err_kep.append(float(np.max(parse_step_series(out)[1])))

    etas_pl = [0.128, 0.064, 0.032, 0.016, 0.008]
    err_pl_hhs, err_pl_fsi = [], []
    for eta in etas_pl:
        s = f"{eta:.4g}"
        out_h, _, _, _, _ = run_cfg(
            exe,
            {
                **rc.PLANETS,
                "DT_MAX_MYR": "1.0e-4",
                "ETA": s,
                "ETA_FF": s,
                "ETA_FB": s,
                "PRINT_INTERVAL": "10",
            },
        )
        out_f, _, _, _, _ = run_cfg(
            exe,
            {
                **rc.PLANETS,
                "INTEGRATOR": "fsi",
                "DT_MAX_MYR": "1.0e-4",
                "ETA": s,
                "ETA_FF": s,
                "ETA_FB": s,
                "PRINT_INTERVAL": "10",
            },
        )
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
    t_orb, de_orb, _, _ = parse_step_series(out_orb)

    AU_PER_PC = 206264.806247
    ref_masses = np.array(
        [1.0, 9.54786104043e-4, 2.85583733151e-4, 4.37273164546e-5, 5.17759138449e-5]
    )
    traj = {str(b): [] for b in range(5)}
    for fr in frames_orb:
        com = np.sum(fr[:, 1:2] * fr[:, 2:5], axis=0) / np.sum(fr[:, 1])
        for row in fr:
            b = int(np.argmin(np.abs(ref_masses - row[1])))
            traj[str(b)].append(((row[2:5] - com) * AU_PER_PC)[:2].tolist())

    planets_floor = {
        **rc.PLANETS,
        "TOTAL_TIME_MYR": "2.0e-3",
        "DT_MAX_MYR": "1.0e-5",
        "ETA": "0.004",
        "ETA_FF": "0.004",
        "ETA_FB": "0.004",
        "INTEGER_POSITIONS": "true",
        "DOMAIN_HALFSIZE_PC": "1e-3",
        "PRINT_INTERVAL": "1",
    }
    out_fl, _, _, _, _ = run_cfg(exe, planets_floor)
    t_fl, de_fl, _, dl_fl = parse_step_series(out_fl)
    return {
        "etas_kep": etas_kep,
        "err_kep": err_kep,
        "etas_pl": etas_pl,
        "err_pl_hhs": err_pl_hhs,
        "err_pl_fsi": err_pl_fsi,
        "traj": traj,
        "t_orb": t_orb.tolist(),
        "de_orb": de_orb.tolist(),
        "t_fl": t_fl.tolist(),
        "de_fl": de_fl.tolist(),
        "dl_fl": dl_fl.tolist(),
    }


def plot_row1(d: dict, out_dir: Path, metrics: dict):
    etas_kep = np.array(d["etas_kep"])
    err_kep = np.array(d["err_kep"])
    etas_pl = np.array(d["etas_pl"])
    err_pl_hhs = np.array(d["err_pl_hhs"])
    err_pl_fsi = np.array(d["err_pl_fsi"])
    t_orb = np.array(d["t_orb"])
    de_orb = np.array(d["de_orb"])
    t_fl = np.array(d["t_fl"])
    de_fl = np.array(d["de_fl"])
    dl_fl = np.array(d["dl_fl"])

    slope_kep = float(np.polyfit(np.log10(etas_kep), np.log10(err_kep), 1)[0])
    slope_fsi = float(np.polyfit(np.log10(etas_pl[:4]), np.log10(err_pl_fsi[:4]), 1)[0])
    metrics["symplectic"] = {
        "kepler_e09_slope": round(slope_kep, 2),
        "planets_fsi_slope": round(slope_fsi, 2),
        "planets_floor_2000yr_max_dE": float(np.max(de_fl)),
        "planets_floor_2000yr_max_dL": float(np.max(dl_fl)),
    }

    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=True)

    ax = axes[0]
    ax.loglog(
        etas_kep, err_kep, "o-", color="#1f77b4", ms=6.5, label=r"HHS-FSI Kepler $e=0.9$, $10^3 P$"
    )
    ax.loglog(
        etas_pl, err_pl_hhs, "s-", color="#ff7f0e", ms=6.0, label="HHS-FSI Outer Solar System"
    )
    ax.loglog(
        etas_pl,
        err_pl_fsi,
        "^--",
        color="#2ca02c",
        ms=6.0,
        label=rf"Flat FSI (slope {slope_fsi:.2f})",
    )
    eta_ref = np.array([0.008, 0.128])
    ax.loglog(
        eta_ref,
        2.5e-11 * (eta_ref / 0.008) ** 4,
        ":",
        color="0.25",
        lw=1.6,
        label=r"$\propto \eta^4$ reference",
    )
    ax.set_xlim(6.2e-3, 1.65e-1)
    ax.set_ylim(8.0e-13, 8.0e-4)
    ax.set_xlabel(r"Timestep parameter $\eta$")
    ax.set_ylabel(r"$\max_t\, |\Delta E / E_0|$")
    decorate(ax)
    panel_tag(ax, "a")
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.97), frameon=False, fontsize=10.8)

    ax = axes[1]
    names = ["Sun", "Jupiter", "Saturn", "Uranus", "Neptune"]
    colors = ["#e69f00", "#d55e00", "#cc79a7", "#0072b2", "#009e73"]
    ax.scatter([0], [0], color=colors[0], s=60, zorder=5, label="Sun")
    for pid in range(1, 5):
        pts = np.array(d["traj"][str(pid)])
        ax.plot(pts[:, 0], pts[:, 1], lw=1.5, color=colors[pid], label=names[pid])
        ax.scatter([pts[-1, 0]], [pts[-1, 1]], color=colors[pid], s=26, zorder=6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-38, 38)
    ax.set_ylim(-35, 46)
    ax.set_xlabel(r"$x\ [\mathrm{AU}]$")
    ax.set_ylabel(r"$y\ [\mathrm{AU}]$")
    decorate(ax)
    panel_tag(ax, "b")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.97),
        ncol=3,
        columnspacing=0.9,
        handletextpad=0.4,
        frameon=False,
        fontsize=10.5,
    )

    ax = axes[2]
    stride = max(1, len(t_orb) // 450)
    ax.semilogy(
        t_orb[::stride] * 1e6,
        np.maximum(de_orb[::stride], 1e-17),
        "-",
        color="#1f77b4",
        lw=1.35,
        label=r"$|\Delta E/E_0|$ ($\eta=0.016$, bounded)",
    )
    ax.semilogy(
        t_fl * 1e6,
        np.maximum(de_fl, 1e-17),
        "-",
        color="#ff7f0e",
        lw=1.8,
        label=r"$|\Delta E/E_0|$ ($\eta=0.004$, int64 + Kahan)",
    )
    ax.semilogy(
        t_fl * 1e6,
        np.maximum(dl_fl, 1e-17),
        "--",
        color="#2ca02c",
        lw=1.6,
        label=r"$|\Delta \mathbf{L}/\mathbf{L}_0|$ ($\eta=0.004$)",
    )
    ax.set_xlim(-40, 2060)
    ax.set_ylim(2e-17, 3.0e-8)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Relative conservation error")
    decorate(ax)
    panel_tag(ax, "c")
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.97), frameon=False, fontsize=10.8)

    out_path = out_dir / "showcase_symplectic_hhs.png"
    assert_no_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def compute_row2(exe: str):
    print("[3/4] Computing Wang+2020 ZLK Hierarchical Triple & SDAR Slow-Down...")
    kl_fine = {
        **rc.KL_TRIPLE,
        "TOTAL_TIME_MYR": "1.6e-3",
        "DT_MAX_MYR": "5.0e-6",
        "PRINT_INTERVAL": "1",
    }
    out_sdar, _, _, _, _ = run_cfg(exe, {**kl_fine, "SDAR": "true"})

    kl_logh = {
        **rc.KL_TRIPLE,
        "TOTAL_TIME_MYR": "2.2e-4",
        "DT_MAX_MYR": "1.0e-5",
        "PRINT_INTERVAL": "1",
    }
    out_plain_short, _, _, _, _ = run_cfg(
        exe, {**kl_logh, "SDAR": "false"}, env={"NBODY_LOGH_MAX_STEPS": "5000000"}
    )
    out_sdar_short, _, _, _, _ = run_cfg(exe, {**kl_logh, "SDAR": "true"})

    tr_sdar = parse_triple_series(out_sdar)
    tr_plain_short = parse_triple_series(out_plain_short)
    gbs_plain, _, _, _ = rc.sdar_stats(out_plain_short)
    gbs_sdar_s, _, _, _ = rc.sdar_stats(out_sdar_short)
    t_sd_myr, de_sd, _, dl_sd = parse_step_series(out_sdar)
    t_pl_myr, de_pl, _, _ = parse_step_series(out_plain_short)
    gbs_step_plain = [int(m) for m in re.findall(r"\(gbs=(\d+)", out_plain_short)]
    gbs_step_sdar = [int(m) for m in re.findall(r"\(gbs=(\d+)", out_sdar_short)]
    return {
        "tr_sdar": tr_sdar.tolist(),
        "tr_plain_short": tr_plain_short.tolist(),
        "gbs_plain": int(gbs_plain),
        "gbs_sdar_s": int(gbs_sdar_s),
        "gbs_step_plain": gbs_step_plain,
        "gbs_step_sdar": gbs_step_sdar,
        "t_sd_myr": t_sd_myr.tolist(),
        "de_sd": de_sd.tolist(),
        "dl_sd": dl_sd.tolist(),
        "t_pl_myr": t_pl_myr.tolist(),
        "de_pl": de_pl.tolist(),
    }


def plot_row2(d: dict, out_dir: Path, metrics: dict):
    tr_sdar = np.array(d["tr_sdar"])
    tr_plain_short = np.array(d["tr_plain_short"])
    gbs_plain = d["gbs_plain"]
    gbs_sdar_s = d["gbs_sdar_s"]
    gbs_step_plain = np.array(d["gbs_step_plain"])
    gbs_step_sdar = np.array(d["gbs_step_sdar"])
    t_sd_myr = np.array(d["t_sd_myr"])
    de_sd = np.array(d["de_sd"])
    dl_sd = np.array(d["dl_sd"])
    t_pl_myr = np.array(d["t_pl_myr"])
    de_pl = np.array(d["de_pl"])
    speedup = gbs_plain / max(gbs_sdar_s, 1)

    metrics["kozai_sdar"] = {
        "gbs_plain": int(gbs_plain),
        "gbs_sdar": int(gbs_sdar_s),
        "gbs_reduction": round(float(speedup), 1),
        "max_e_in_sdar": round(float(np.max(tr_sdar[:, 2])), 6),
        "sdar_1600yr_max_dE": float(np.max(de_sd)),
        "sdar_1600yr_max_dL": float(np.max(dl_sd)),
    }

    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=True)

    ax = axes[0]
    ax2 = ax.twinx()
    l1 = ax.plot(
        tr_sdar[:, 0],
        1.0 - tr_sdar[:, 2],
        "-",
        color="#1f77b4",
        lw=1.9,
        label=r"$1 - e_{\mathrm{in}}$ (SDAR, $\kappa \leq 52$)",
    )
    l2 = ax.plot(
        tr_plain_short[::2, 0],
        1.0 - tr_plain_short[::2, 2],
        "o",
        color="0.1",
        ms=5.0,
        mfc="none",
        mew=1.3,
        label=r"$1 - e_{\mathrm{in}}$ (plain LogH)",
    )
    l3 = ax2.plot(
        tr_sdar[:, 0],
        tr_sdar[:, 3],
        "--",
        color="#d95f02",
        lw=1.6,
        label=r"$i_{\mathrm{mut}}$ [deg]",
    )
    ax.set_yscale("log")
    ax.set_xlim(-30, 1650)
    ax.set_ylim(2.5e-3, 7.5e-1)
    ax2.set_ylim(14, 114)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Inner pericentre factor $1 - e_{\mathrm{in}}$", color="#1f77b4")
    ax2.set_ylabel(r"Mutual inclination $i_{\mathrm{mut}}$ [deg]", color="#d95f02")
    decorate(ax, right_ticks=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_tag(ax, "a")
    lines = l1 + l2 + l3
    ax.legend(
        lines,
        [l.get_label() for l in lines],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=False,
        fontsize=10.5,
    )

    ax = axes[1]
    n_cmp = min(len(gbs_step_plain), len(gbs_step_sdar))
    t_grid = np.arange(1, n_cmp + 1) * 10.0
    ax.semilogy(
        t_grid,
        np.cumsum(gbs_step_plain[:n_cmp]),
        "o-",
        color="0.30",
        ms=4.8,
        label=f"Plain LogH ({gbs_plain / 1e6:.2f}M steps)",
    )
    ax.semilogy(
        t_grid,
        np.cumsum(gbs_step_sdar[:n_cmp]),
        "s-",
        color="#2ca02c",
        ms=4.8,
        label=f"SDAR ({gbs_sdar_s / 1e6:.2f}M; {speedup:.1f}× fewer)",
    )
    ax.set_xlim(0, t_grid[-1] + 12)
    ax.set_ylim(1.5e3, 4.5e7)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Cumulative GBS extrapolation steps")
    decorate(ax)
    panel_tag(ax, "b")
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.04), frameon=False, fontsize=10.8)

    ax = axes[2]
    ax.semilogy(
        t_sd_myr * 1e6,
        np.maximum(de_sd, 1e-16),
        "-",
        color="#1f77b4",
        lw=1.6,
        label=r"SDAR $|\Delta E/E_0|$ (with $E_{\mathrm{sd}}$ book)",
    )
    ax.semilogy(
        t_pl_myr[::2] * 1e6,
        np.maximum(de_pl[::2], 1e-16),
        "o",
        color="0.25",
        ms=4.8,
        label=r"Plain LogH $|\Delta E/E_0|$",
    )
    ax.semilogy(
        t_sd_myr * 1e6,
        np.maximum(dl_sd, 1e-16),
        "--",
        color="#2ca02c",
        lw=1.5,
        label=r"SDAR $|\Delta \mathbf{L}/\mathbf{L}_0|$",
    )
    ax.set_xlim(-30, 1650)
    ax.set_ylim(3e-16, 8e-4)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Relative conservation error")
    decorate(ax)
    panel_tag(ax, "c")
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.04), frameon=False, fontsize=10.8)

    out_path = out_dir / "showcase_kozai_sdar.png"
    assert_no_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def _extract_peters_track(exe: str, e0: float, a_pc: str, t_myr: str, dt_myr: str, PC_TO_RS: float):
    pet_cfg = {
        "TEST_CASE": "binary_test",
        "INTEGRATOR": "hhs",
        "BINARY_A_PC": a_pc,
        "BINARY_E": f"{e0}",
        "BINARY_M1": "10.0",
        "BINARY_M2": "10.0",
        "TOTAL_TIME_MYR": t_myr,
        "DT_MAX_MYR": dt_myr,
        "DT_MIN_MYR": "1e-24",
        "SOFTENING_PC": "0",
        "COLLISIONAL": "true",
        "PN_ORDER": "4",
        "M_PN": "5.0",
        "SSE_ENABLED": "false",
        "TEST_STELLAR_RADIUS_RSUN": "0",
        "ETA_GBS": "1e-11",
        "ETA_RESTART": "0",
        "PRINT_INTERVAL": "1",
        "PROFILING": "false",
    }
    out_pet, frames_pet, _, _, _ = run_cfg(exe, pet_cfg, dumps=True)
    t_pet_all, _, _, _ = parse_step_series(out_pet)
    st_pet = [0.0] + list(t_pet_all)
    a_pet, e_pet = [], []
    G_C = rc.G_CODE
    for idx, fr in enumerate(frames_pet):
        if idx >= len(st_pet) or len(fr) < 2:
            break
        dr = fr[1, 2:5] - fr[0, 2:5]
        dv = fr[1, 5:8] - fr[0, 5:8]
        rmag = np.linalg.norm(dr)
        mu = G_C * (fr[0, 1] + fr[1, 1])
        en = 0.5 * np.dot(dv, dv) - mu / rmag
        if en >= 0:
            continue
        apc = -mu / (2.0 * en)
        hv = np.cross(dr, dv)
        ecc = math.sqrt(max(0.0, 1.0 + 2.0 * en * np.dot(hv, hv) / (mu * mu)))
        a_pet.append(float(apc * PC_TO_RS))
        e_pet.append(float(ecc))
    return a_pet, e_pet


def compute_row3(exe: str):
    print(
        "[4/4] Computing Relativistic 1PN-3.5PN Spin-Orbit Precession, BH-BH Inspiral & Peters Circularisation..."
    )
    spin_cfg = {
        **rc.SPIN_PREC,
        "TOTAL_TIME_MYR": "4e-9",
        "DT_MAX_MYR": "1e-10",
        "PRINT_INTERVAL": "1",
    }
    out_sp, _, _, _, _ = run_cfg(exe, spin_cfg)
    rate_so, sp_rows = parse_spin_series(out_sp)
    out_sj, _, _, _, _ = run_cfg(
        exe, {**rc.SPIN_J, "TOTAL_TIME_MYR": "4e-9", "DT_MAX_MYR": "1e-10", "PRINT_INTERVAL": "1"}
    )
    _, sj_rows = parse_spin_series(out_sj)

    insp_cfg = {
        **rc.COLL_ISCO,
        "TRIPLE_A_IN_PC": "5.2e-11",
        "TRIPLE_E_IN": "0.5",
        "TOTAL_TIME_MYR": "3.0e-12",
        "DT_MAX_MYR": "1.25e-15",
        "PRINT_INTERVAL": "1",
    }
    out_gw, frames_gw, _, gw_dat, _ = run_cfg(exe, insp_cfg, dumps=True)
    C_KMS = 299792.458
    PC_TO_RS = 1.0 / (2.0 * rc.G_CODE * 20.0 / (C_KMS**2))
    t_gw_myr_all, _, _, _ = parse_step_series(out_gw)
    step_times = [0.0] + list(t_gw_myr_all)
    t_s, r_rs = [], []
    for idx, fr in enumerate(frames_gw):
        if idx >= len(step_times):
            break
        pids = {int(round(r[0])): r for r in fr}
        if 0 in pids and 1 in pids:
            dr = pids[1][2:5] - pids[0][2:5]
            t_s.append(float(step_times[idx] * 1e6 * 3.15576e7))
            r_rs.append(float(np.linalg.norm(dr) * PC_TO_RS))

    a_pet1, e_pet1 = _extract_peters_track(exe, 0.75, "1.6e-10", "2.6e-11", "3.0e-14", PC_TO_RS)
    a_pet2, e_pet2 = _extract_peters_track(exe, 0.45, "1.3e-10", "4.5e-11", "6.0e-14", PC_TO_RS)

    gw_rows = rc.gw_rows(gw_dat)
    merg_row = [r for r in gw_rows if r["kind"] == "MERGER"][0]
    return {
        "rate_so": rate_so,
        "sp_rows": sp_rows.tolist(),
        "sj_rows": sj_rows.tolist(),
        "t_s": t_s,
        "r_rs": r_rs,
        "a_pet1": a_pet1,
        "e_pet1": e_pet1,
        "a_pet2": a_pet2,
        "e_pet2": e_pet2,
        "merg_row": merg_row,
    }


def _true_extrema(t: np.ndarray, y: np.ndarray, half_win: int = 3):
    hi, lo = [0], []
    n = len(y)
    for i in range(half_win, n - half_win):
        seg = y[i - half_win : i + half_win + 1]
        if y[i] == np.max(seg) and y[i] > y[i - 1]:
            hi.append(i)
        if y[i] == np.min(seg) and y[i] < y[i - 1]:
            lo.append(i)
    return hi, lo


def plot_row3(d: dict, out_dir: Path, metrics: dict):
    rate_so = d["rate_so"]
    sp_rows = np.array(d["sp_rows"])
    sj_rows = np.array(d["sj_rows"])
    t_s = np.array(d["t_s"])
    r_rs = np.array(d["r_rs"])
    a_pet1 = np.array(d["a_pet1"])
    e_pet1 = np.array(d["e_pet1"])
    a_pet2 = np.array(d["a_pet2"])
    e_pet2 = np.array(d["e_pet2"])
    merg_row = d["merg_row"]

    apo_i, peri_i = _true_extrema(t_s, r_rs, half_win=4)

    chi_rem = math.sqrt(sum(merg_row[f"chi_rem_{c}"] ** 2 for c in "xyz"))
    metrics["pn_relativistic"] = {
        "spin_precession_rel_err": round(float(abs(sp_rows[-1, 3] - 1.0)), 5),
        "spin_norm_drift": float(np.max(sp_rows[:, 0])),
        "spin_total_J_drift": float(np.max(sj_rows[:, 1])),
        "bh_merger_m_rem_msun": round(float(merg_row["m_rem"]), 4),
        "bh_merger_chi_rem": round(float(chi_rem), 4),
    }

    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=True)

    ax = axes[0]
    t_sp_tu = np.arange(1, len(sp_rows) + 1) * (1e-10 / rc.TU_MYR)
    t_sp_myr3 = np.arange(1, len(sp_rows) + 1) * 0.1
    ax.plot(
        t_sp_myr3[::2],
        sp_rows[::2, 2],
        "o",
        color="#1f77b4",
        ms=5.5,
        label=r"RUMI++ LogH $\phi_{\mathbf{S}_1}(t)$",
    )
    ax.plot(
        t_sp_myr3,
        rate_so * t_sp_tu,
        "-",
        color="#ff7f0e",
        lw=2.0,
        label=r"1.5PN Kidder $\Omega_{\mathrm{SO}} t$",
    )
    ax.set_xlim(-0.15, 4.25)
    ax.set_ylim(-0.004, 0.152)
    ax.set_xlabel(r"Time [$10^{-3}\ \mathrm{yr}$]")
    ax.set_ylabel(r"Spin precession $\phi_{\mathbf{S}_1}$ [rad]")
    decorate(ax)
    panel_tag(ax, "a")
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.97), frameon=False, fontsize=10.8)

    ax = axes[1]
    ax.plot(t_s, r_rs, "-", color="#9ecae1", lw=0.85, zorder=2, label=r"Separation $r(t)/R_S$")
    ax.plot(
        t_s[apo_i],
        r_rs[apo_i],
        "-",
        color="#1f77b4",
        lw=2.0,
        zorder=4,
        label=r"Apocentre $r_a/R_S$",
    )
    ax.plot(
        t_s[peri_i],
        r_rs[peri_i],
        "-",
        color="#009e73",
        lw=2.0,
        zorder=4,
        label=r"Pericentre $r_p/R_S$",
    )
    ax.axhline(10.0, ls=":", color="#d55e00", lw=1.6, zorder=3, label=r"Merger horizon $10\,R_S$")
    ax.set_xlim(-0.6, float(t_s[-1]) * 1.04)
    ax.set_ylim(7.5, max(56.0, float(np.max(r_rs)) * 1.32))
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"Separation $/ R_S$ ($10 + 10\,M_\odot$)")
    decorate(ax)
    panel_tag(ax, "b")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.4,
        frameon=False,
        fontsize=10.2,
    )

    ax = axes[2]
    for e0, ap, ep, col_line, col_mk, mk, lab in (
        (0.75, a_pet1, e_pet1, "#ff7f0e", "#1f77b4", "o", "$e_0 = 0.75$"),
        (0.45, a_pet2, e_pet2, "0.40", "#009e73", "s", "$e_0 = 0.45$"),
    ):
        emin = max(0.02, float(np.min(ep)) * 0.94)
        eg = np.linspace(emin, e0, 260)
        aan = float(ap[0]) * (peters_g(eg) / peters_g(e0))
        ls = "-" if e0 > 0.6 else "--"
        ax.plot(
            aan,
            eg,
            ls,
            color=col_line,
            lw=2.0 if e0 > 0.6 else 1.6,
            label="Peters (1964)" if e0 > 0.6 else None,
        )
        stride = max(1, len(ap) // 16)
        ax.plot(
            ap[::stride],
            ep[::stride],
            mk,
            color=col_mk,
            ms=5.2,
            mfc="none",
            mew=1.4,
            label=f"RUMI++ ({lab})",
        )
    ax.set_xlim(6.0, float(a_pet1[0]) * 1.06)
    ax.set_ylim(0.04, 1.04)
    ax.set_xlabel(r"Semi-major axis $a / R_S$")
    ax.set_ylabel(r"Eccentricity $e$")
    decorate(ax)
    panel_tag(ax, "c")
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.97), frameon=False, fontsize=10.5)

    out_path = out_dir / "showcase_pn_mergers.png"
    assert_no_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"      wrote {out_path}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: make_showcase_figures.py /path/to/nbody-kokkos [--replot-from-cache]"
        )
    exe = str(Path(sys.argv[1]).resolve())
    replot = "--replot-from-cache" in sys.argv
    out_dir = REPO / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path("/tmp/rumi_figs_v2_cache.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    ref_root = find_ref_root(REPO)
    if ref_root is None and not (replot and "r0" in cache):
        raise SystemExit("Reference solutions not found (set $NUMERICAL_REFERENCE_SOLUTIONS)")

    if not (replot and "r0" in cache):
        cache["r0"] = compute_row0(exe, ref_root)
        cache_path.write_text(json.dumps(cache))
    if not (replot and "r1" in cache):
        cache["r1"] = compute_row1(exe)
        cache_path.write_text(json.dumps(cache))
    if not (replot and "r2" in cache):
        cache["r2"] = compute_row2(exe)
        cache_path.write_text(json.dumps(cache))
    if not (replot and "r3_v2" in cache):
        cache["r3_v2"] = compute_row3(exe)
        cache_path.write_text(json.dumps(cache))

    apply_style()
    metrics = {}
    plot_row0(cache["r0"], out_dir, metrics)
    plot_row1(cache["r1"], out_dir, metrics)
    plot_row2(cache["r2"], out_dir, metrics)
    plot_row3(cache["r3_v2"], out_dir, metrics)
    (out_dir / "showcase_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("All 4 showcase figures generated successfully.")


if __name__ == "__main__":
    main()
