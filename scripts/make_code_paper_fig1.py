#!/usr/bin/env python3
"""Generate Figure 1 (`code_paper_figs/fig1_solver_corners.{pdf,png}`):
1x3 Page-Wide Hardest Solver Corner Proofs for the RUMI++ Code Paper.

Strictly follows `scripts/figstyle.py` and `figure_critique_and_luna_style_2026-12-10.md`:
  - `1x3` page-wide row (`figsize = (3 * 6.4, 4.8) = (19.2, 4.8)`)
  - ZERO main plot titles (`ax.set_title`, `fig.suptitle`) and ZERO bold prose banners
  - Bare quiet `(a)`, `(b)`, `(c)` panel tags (`fontsize=12`, no `bbox`, no prose sentence)
  - ZERO `twinx()` dual-colored y-axes and ZERO `inset_axes()` floating insets
  - Concise 3-4 label frameless legends (`figstyle.legend`), real Unicode en-dashes `–`, LUNA tab palette:
    (a) 4th-order FSI convergence (`Exact N^2`, `FMM(12, 6)`, `Barnes-Hut`, `slope 4` & `slope 2`) vs `Delta t / T`
    (b) `SDAR` (solid line) vs `Plain LogH` (open circles across full `0-1600 yr`) on `1 - e_in(t)` for `e_out = 0.99` ZLK triple
    (c) Eccentricity `e_r(a / R_S)` circularisation of spinning `1-3.5PN` BH-BH inspirals on top of `Peters (1964)` down to `10 R_S`.
"""

import json
import math
import os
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
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402
import run_case as rc  # noqa: E402


def panel_tag(ax, letter: str, x: float = 0.038, y: float = 0.955):
    return ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        color="0.15",
        zorder=9,
    )


def peters_g(e):
    return (
        (e ** (12.0 / 19.0)) / (1.0 - e * e) * ((1.0 + 121.0 / 304.0 * e * e) ** (870.0 / 2299.0))
    )


def run_cfg_dumps(
    exe: str, cfg: dict, env: dict | None = None, dumps: bool = False, timeout: int = 900
):
    base_env = {**os.environ, "OMP_PROC_BIND": "false", "OMP_NUM_THREADS": "4"}
    if env:
        base_env.update(env)
    if dumps:
        base_env["NBODY_DUMP"] = "1"
    with tempfile.TemporaryDirectory() as d:
        full_cfg = {**rc.OLD_DEFAULTS, **cfg}
        Path(d, "config.txt").write_text("".join(f"{k} = {v}\n" for k, v in full_cfg.items()))
        proc = subprocess.run(
            [exe], cwd=d, capture_output=True, text=True, env=base_env, timeout=timeout
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"rumi exited {proc.returncode}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
            )
        frames = []
        if dumps:
            for f in sorted(Path(d).glob("dump_*.bin"), key=lambda p: int(p.stem.split("_")[1])):
                raw = f.read_bytes()
                n = struct.unpack_from("i", raw, 0)[0]
                arr = np.frombuffer(raw, dtype=np.float64, offset=4).reshape(n, 9).copy()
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


def extract_peters_track_orbit_elements(
    exe: str, e0: float, a_pc: str, t_myr: str, dt_myr: str, pc_to_rs: float
):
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
        "PN_ORDER": "63",
        "M_PN": "5.0",
        "BINARY_CHI1": "0.4,0.3,0.5",
        "BINARY_CHI2": "-0.3,0.4,0.4",
        "SSE_ENABLED": "false",
        "TEST_STELLAR_RADIUS_RSUN": "0",
        "ETA_GBS": "1e-12",
        "ETA_RESTART": "0",
        "PRINT_INTERVAL": "1",
        "PROFILING": "false",
    }
    _, frames_pet = run_cfg_dumps(exe, pet_cfg, dumps=True)
    C_KMS = 299792.458
    G_C = rc.G_CODE
    m1 = m2 = 10.0
    M = m1 + m2
    nu = (m1 * m2) / (M * M)
    mu = G_C * M

    a_1pn, e_1pn = [], []
    for fr in frames_pet:
        if len(fr) < 2:
            continue
        dr = fr[1, 2:5] - fr[0, 2:5]
        dv = fr[1, 5:8] - fr[0, 5:8]
        rmag = float(np.linalg.norm(dr))
        v2 = float(np.dot(dv, dv))
        rdot = float(np.dot(dr, dv)) / rmag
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
        h_mag = float(np.linalg.norm(hv)) * (
            1.0 + ((1.0 - 3.0 * nu) * 0.5 * v2 + (3.0 + nu) * mu / rmag) / c2
        )
        ar = (-mu / (2.0 * eps)) * (1.0 - 0.5 * (7.0 - nu) * (eps / c2))
        er2 = 1.0 + (2.0 * eps / (mu * mu)) * (1.0 + 0.5 * (5.0 * nu - 15.0) * (eps / c2)) * (
            h_mag * h_mag + (2.0 * (nu - 3.0) * mu * mu) / c2
        )
        er = math.sqrt(max(0.0, er2))
        a_1pn.append(float(ar * pc_to_rs))
        e_1pn.append(float(er))
    return a_1pn, e_1pn


def compute_panel_a_dt_scan(exe: str) -> dict:
    """Measure Exact N^2 FSI, RUMI++ FMM(12,6) (paper default), and dynamic Barnes-Hut theta=0.4
    on an unsoftened N=200 Plummer cluster vs true dimensionless fixed step size Delta t / T in [1/64 .. 1]."""
    print("[Fig 1a] Running unsoftened N=200 Plummer FSI convergence scan vs Delta t / T...")
    n_steps_list = [1, 2, 4, 8, 16, 32, 64]
    dt_over_T = [1.0 / ns for ns in n_steps_list]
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
        exe,
        {
            **base_cfg,
            "TOTAL_TIME_MYR": f"{(t_end - 1e-6 * dt_ref):.16g}",
            "DT_MAX_MYR": f"{dt_ref:.16g}",
            "DT_MIN_MYR": f"{dt_ref:.16g}",
            "USE_FMM": "false",
        },
        dumps=True,
    )
    assert len(ref_frames) == n_ref + 1, f"Expected {n_ref + 1} ref frames, got {len(ref_frames)}"
    x_ref = ref_frames[n_ref][:, 2:5]

    def l2_err(frames, n_expected: int):
        assert len(frames) == n_expected + 1, f"Expected {n_expected + 1} frames, got {len(frames)}"
        xf = frames[n_expected][:, 2:5]
        return float(np.sqrt(np.mean(np.sum((xf - x_ref) ** 2, axis=1))))

    err_n2, err_fmm12, err_bh_dyn = [], [], []
    for n_steps in n_steps_list:
        dt_val = t_end / n_steps
        dt_s = f"{dt_val:.16g}"
        t_tot_s = f"{(t_end - 1e-6 * dt_val):.16g}"
        step_cfg = {**base_cfg, "TOTAL_TIME_MYR": t_tot_s, "DT_MAX_MYR": dt_s, "DT_MIN_MYR": dt_s}

        _, fr_n2 = run_cfg_dumps(exe, {**step_cfg, "USE_FMM": "false"}, dumps=True)
        err_n2.append(l2_err(fr_n2, n_steps))

        _, fr_f12 = run_cfg_dumps(
            exe,
            {
                **step_cfg,
                "USE_FMM": "true",
                "FMM_THRESHOLD": "16",
                "FMM_N_LEAF": "16",
                "FMM_ORDER": "12",
                "FMM_GRAD_ORDER": "6",
                "FMM_THETA": "0.35",
            },
            dumps=True,
        )
        err_fmm12.append(l2_err(fr_f12, n_steps))

        _, fr_bh = run_cfg_dumps(
            exe,
            {
                **step_cfg,
                "USE_TREE": "true",
                "TREE_THRESHOLD": "16",
                "TREE_N_LEAF": "8",
                "TREE_N_GROUP": "16",
                "TREE_THETA": "0.40",
            },
            dumps=True,
        )
        err_bh_dyn.append(l2_err(fr_bh, n_steps))

    slope_n2 = float(np.polyfit(np.log(dt_over_T), np.log(err_n2), 1)[0])
    print(f"   Measured Exact N^2 slope = {slope_n2:.3f}")
    print(f"   err_n2    = {[f'{x:.2e}' for x in err_n2]}")
    print(f"   err_fmm12 = {[f'{x:.2e}' for x in err_fmm12]}")
    print(f"   err_bh    = {[f'{x:.2e}' for x in err_bh_dyn]}")

    return {
        "dt_over_T": dt_over_T,
        "err_n2": err_n2,
        "err_fmm12": err_fmm12,
        "err_bh_dyn": err_bh_dyn,
        "slope_n2": slope_n2,
    }


def compute_fig1_data(exe_mstar: str, exe_cpu: str | None = None) -> dict:
    pa = compute_panel_a_dt_scan(exe_mstar)

    # Panel (b): Dense 640-point sampling of Wang, Nitadori & Makino (2020) e_out = 0.99 ZLK triple
    # AND full 1600 yr plain LogH comparison (~32 open circles evenly spaced across 0..1600 yr).
    # Note: for N=3 plain LogH (2.3e5 inner orbits integrated orbit-by-orbit), CPU OpenMP avoids per-step GPU launch latency!
    print(
        "[Fig 1b] Running Wang+2020 e_out=0.99 ZLK triple (640-pt SDAR + full 1600 yr plain LogH)..."
    )
    kl_dense = {
        **rc.KL_TRIPLE,
        "TOTAL_TIME_MYR": "1.6e-3",
        "DT_MAX_MYR": "2.5e-6",
        "PRINT_INTERVAL": "1",
    }
    out_sdar, fr_sdar = run_cfg_dumps(exe_mstar, {**kl_dense, "SDAR": "true"}, dumps=True)
    exe_logh = exe_cpu if (exe_cpu and Path(exe_cpu).exists()) else exe_mstar
    kl_logh = {
        **rc.KL_TRIPLE,
        "TOTAL_TIME_MYR": "1.6e-3",
        "DT_MAX_MYR": "5.0e-5",
        "PRINT_INTERVAL": "1",
    }
    _, fr_plain = run_cfg_dumps(
        exe_logh,
        {**kl_logh, "SDAR": "false"},
        env={"NBODY_LOGH_MAX_STEPS": "25000000", "OMP_NUM_THREADS": "1"},
        dumps=True,
        timeout=9000,
    )

    def frames_to_triple(frames, dt_yr: float):
        rows = []
        for idx, fr in enumerate(frames):
            if len(fr) < 3:
                continue
            fr_s = fr[np.argsort(fr[:, 0])]
            m0, m1 = fr_s[0, 1], fr_s[1, 1]
            m01 = m0 + m1
            r1 = fr_s[1, 2:5] - fr_s[0, 2:5]
            v1 = fr_s[1, 5:8] - fr_s[0, 5:8]
            h1 = np.cross(r1, v1)
            mu1 = rc.G_CODE * m01
            ev = np.cross(v1, h1) / mu1 - r1 / max(float(np.linalg.norm(r1)), 1e-30)
            ein = float(np.linalg.norm(ev))
            en1 = 0.5 * float(np.dot(v1, v1)) - mu1 / max(float(np.linalg.norm(r1)), 1e-30)
            ain = -mu1 / (2.0 * en1) if en1 < 0 else 0.0
            rows.append([idx * dt_yr, ain, ein])
        return np.array(rows)

    tr_sdar = frames_to_triple(fr_sdar, 2.5)
    tr_plain = frames_to_triple(fr_plain, 50.0)
    _, de_sdar, _, _ = parse_step_series(out_sdar)
    pb_data = {
        "tr_sdar": tr_sdar.tolist(),
        "tr_plain": tr_plain.tolist(),
        "max_de_sdar": float(np.max(de_sdar)),
    }

    # Panel (c): 3 eccentric spinning 1-3.5PN BH-BH Peters circularisation tracks (e0 ~ 0.79, 0.48, 0.22)
    print("[Fig 1c] Running 3 spinning 1-3.5PN BH-BH Peters circularisation tracks...")
    C_KMS = 299792.458
    PC_TO_RS_20 = 1.0 / (2.0 * rc.G_CODE * 20.0 / (C_KMS**2))
    a_pet1, e_pet1 = extract_peters_track_orbit_elements(
        exe_mstar, 0.78, "1.65e-10", "2.58e-11", "2.0e-14", PC_TO_RS_20
    )
    a_pet2, e_pet2 = extract_peters_track_orbit_elements(
        exe_mstar, 0.48, "1.30e-10", "4.45e-11", "4.0e-14", PC_TO_RS_20
    )
    a_pet3, e_pet3 = extract_peters_track_orbit_elements(
        exe_mstar, 0.22, "1.00e-10", "3.40e-11", "4.0e-14", PC_TO_RS_20
    )
    pc_data = {
        "a_pet1": a_pet1,
        "e_pet1": e_pet1,
        "a_pet2": a_pet2,
        "e_pet2": e_pet2,
        "a_pet3": a_pet3,
        "e_pet3": e_pet3,
    }

    return {
        "panel_a": pa,
        "panel_b": pb_data,
        "panel_c": pc_data,
    }


def plot_fig1(data: dict, out_dir: Path):
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=True)

    # -------------------------------------------------------------------------
    # Panel (a): 4th-Order FSI Convergence vs Dimensionless Step Size Delta t / T
    # -------------------------------------------------------------------------
    ax = axes[0]
    pa = data["panel_a"]
    dt_T = np.array(pa["dt_over_T"])
    err_n2 = np.maximum(np.array(pa["err_n2"]), 1e-16)
    err_f12 = np.maximum(np.array(pa["err_fmm12"]), 1e-16)
    err_bh_dyn = np.maximum(np.array(pa["err_bh_dyn"]), 1e-16)

    ax.loglog(dt_T, err_n2, "o-", color="#1f77b4", ms=6.0, lw=2.0, label=r"Exact $N^2$")
    ax.loglog(
        dt_T,
        err_f12,
        "s--",
        color="#2ca02c",
        ms=5.8,
        lw=1.9,
        mfc="none",
        mew=1.5,
        label="FMM(12, 6)",
    )
    ax.loglog(dt_T, err_bh_dyn, "^-", color="#d62728", ms=5.8, lw=1.9, label="Barnes\u2013Hut")

    xref = np.array([dt_T[-1], dt_T[0]])
    ax.loglog(
        xref, err_n2[1] * 0.40 * (xref / dt_T[1]) ** 4, ":", color="0.35", lw=1.4, label="slope 4"
    )

    ymin_a = float(np.min(err_n2)) * 0.22
    ymax_a = max(float(np.max(err_bh_dyn)), float(np.max(err_n2))) * 25.0
    ax.set_xlim(dt_T[-1] * 0.72, dt_T[0] * 1.38)
    ax.set_ylim(ymin_a, ymax_a)
    ax.set_xlabel(r"Step size $\Delta t / T$")
    ax.set_ylabel(r"Position $L_2$ error $\|\Delta \mathbf{x}(T)\|_2$ [pc]")
    decorate(ax)
    panel_tag(ax, "a")
    legend(ax, loc="lower right", fontsize=12)

    # -------------------------------------------------------------------------
    # Panel (b): Wang+ 2020 ZLK Triple (e_out = 0.99, SDAR vs Plain LogH across full 1600 yr)
    # -------------------------------------------------------------------------
    ax = axes[1]
    pb = data["panel_b"]
    tr_sdar = np.array(pb["tr_sdar"])
    tr_plain = np.array(pb["tr_plain"])

    ax.semilogy(tr_sdar[:, 0], 1.0 - tr_sdar[:, 2], "-", color="#1f77b4", lw=2.0, label="SDAR")
    ax.semilogy(
        tr_plain[:, 0],
        1.0 - tr_plain[:, 2],
        "o",
        color="#ff7f0e",
        ms=5.8,
        mfc="none",
        mew=1.5,
        label="Plain LogH",
    )

    ax.set_xlim(-35, 1650)
    ax.set_ylim(2.2e-3, 1.5)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Inner pericentre factor $1 - e_{\mathrm{in}}$")
    decorate(ax)
    panel_tag(ax, "b")
    legend(ax, loc="upper right", fontsize=12)

    # -------------------------------------------------------------------------
    # Panel (c): 1–3.5PN + Spin BH–BH Peters Circularisation (NO colliding inset!)
    # -------------------------------------------------------------------------
    ax = axes[2]
    pc = data["panel_c"]
    tracks = [
        (np.array(pc["a_pet1"]), np.array(pc["e_pet1"]), "#1f77b4", "o"),
        (np.array(pc["a_pet2"]), np.array(pc["e_pet2"]), "#ff7f0e", "s"),
        (np.array(pc["a_pet3"]), np.array(pc["e_pet3"]), "#2ca02c", "^"),
    ]
    for idx_t, (ap, ep, col_mk, mk) in enumerate(tracks):
        mask = ap >= 11.0
        ap_u, ep_u = ap[mask], ep[mask]
        e0 = float(ep_u[0])
        emin = max(0.015, float(np.min(ep_u)) * 0.90)
        eg = np.linspace(emin, e0, 260)
        aan = float(ap_u[0]) * (peters_g(eg) / peters_g(e0))
        ax.plot(aan, eg, "-", color="0.30", lw=1.5, label="Peters (1964)" if idx_t == 0 else None)
        a_targets = np.linspace(float(ap_u[-1]), float(ap_u[0]), 15)
        pick_idx = sorted({int(np.argmin(np.abs(ap_u - at))) for at in a_targets})
        ax.plot(
            ap_u[pick_idx],
            ep_u[pick_idx],
            mk,
            color=col_mk,
            ms=5.8,
            mfc="none",
            mew=1.5,
            label=f"1\u20133.5PN ($e_0 = {e0:.2f}$)",
        )

    ax.axvline(10.0, ls=":", color="0.35", lw=1.4)
    ax.set_xlim(6.0, float(tracks[0][0][0]) * 1.06)
    ax.set_ylim(0.0, 0.96)
    ax.set_xlabel(r"Semi-major axis $a / R_S$")
    ax.set_ylabel(r"Orbital eccentricity $e_r$")
    decorate(ax)
    panel_tag(ax, "c", x=0.078, y=0.955)
    legend(ax, loc="upper left", bbox_to_anchor=(0.145, 0.97), fontsize=11.5)

    for ext in ("pdf", "png"):
        out_p = out_dir / f"fig1_solver_corners.{ext}"
        fig.savefig(out_p, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_dir}/fig1_solver_corners.{{pdf,png}}")


def main():
    out_dir = Path(os.environ.get("RUMI_FIG_DIR", str(REPO / "code_paper_figs")))
    cache_file = Path(
        os.environ.get(
            "RUMI_FIG1_CACHE", "/ptmp/uli/rumi-paper-out/code_paper_figs/fig1_1x3_luna_cache.json"
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if "--replot" in sys.argv and cache_file.exists():
        data = json.loads(cache_file.read_text())
    else:
        if len(sys.argv) < 2:
            raise SystemExit(
                "Usage: make_code_paper_fig1.py /path/to/build-cuda-mstar/rumi [--replot]"
            )
        exe = str(Path(sys.argv[1]).resolve())
        exe_cpu = os.environ.get("RUMI_CPU_EXE", "/ptmp/uli/rumi-opt/build-base/rumi")
        data = compute_fig1_data(exe, exe_cpu)
        cache_file.write_text(json.dumps(data, indent=2))
    plot_fig1(data, out_dir)


if __name__ == "__main__":
    main()
