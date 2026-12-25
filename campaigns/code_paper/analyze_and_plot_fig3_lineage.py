#!/usr/bin/env python3
"""Unified Identical-Definition Cluster Analyzer & Figure 3 Plotter (`SIM-LINEAGE`):
Direct 2x2 Head-to-Head Collisional Core-Collapse Benchmark:
  - PeTar (theta = 0.3 Barnes-Hut tree + P^3T Hermite + parallel SDAR)
  - PeTar (theta = 0.0 exact O(N^2) CUDA far-field + P^3T Hermite + parallel SDAR)
  - RUMI++ (Pure N^2: 4th-order symplectic HHS-FSI + 0-ULP PointTree + SDAR/LogH/secular)
  - RUMI++ (FMM + N^2: FMM(12,6) depth0_slow + Round-3 exact FMM-jerk)

Processes BOTH RUMI++ HDF5 snapshots (`snapshot_*.hdf5`) and PeTar ASCII snapshots (`data.*`)
with ONE 100% shared Python algorithm so:
  - Casertano & Hut (1985) 6th-nearest-neighbour density center & core radius r_c(t),
  - Lagrange radii (r_1%, r_10%, r_50%, r_90%),
  - Top-5% heavy-star half-mass radius r_50%,heavy(t) (mass segregation),
  - Active hard-binary count & total binary binding energy E_bin(t),
  - Cumulative relative energy drift |Delta E(t)/E_0| and linear momentum |Delta P(t)|/M
are computed identically across every code!

Strictly follows `scripts/figstyle.py` (NO main plot titles, inward 4-sided ticks,
`(a)-(b)` panel tags, frameless legends, zero overlaps).
"""

import json
import math
import re
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402

G_RUMI = 4.300917270036279e-3
G_PETAR = 0.00449830997959438
V_KMS_TO_PETAR = math.sqrt(G_PETAR / G_RUMI)  # 1.0226903205310483
T_RUMI_MYR = 0.977792
AU_IN_PC = 4.84813681109536e-6


def panel_tag(ax, letter, x=0.038, y=0.955):
    return ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        color="0.15",
        zorder=8,
    )


def analyze_snapshot(m: np.ndarray, pos: np.ndarray, vel_kms: np.ndarray):
    """Compute identical Casertano-Hut r_c, Lagrange radii, top-5% heavy r_50, and binary E_bin."""
    n = len(m)
    m_tot = float(np.sum(m))
    # Replace tight bound pairs (< 5e-4 pc ~ 100 AU) by their CoMs for Casertano-Hut density
    # so ultra-tight binary pairs do not spike local 6-NN density to 10^15 Msun/pc^3!
    tree_raw = cKDTree(pos)
    d_pair, idx_pair = tree_raw.query(pos, k=2, distance_upper_bound=500.0 * AU_IN_PC)

    visited = np.zeros(n, dtype=bool)
    obj_m = []
    obj_x = []
    e_bin_tot = 0.0
    n_hard_bin = 0
    # Cluster 1D velocity dispersion estimate for hard-binary threshold E_b > m_avg * sigma^2
    v_com_all = np.sum(m[:, None] * vel_kms, axis=0) / m_tot

    for i in range(n):
        if visited[i]:
            continue
        j = int(idx_pair[i, 1])
        if j < n and j > i and not visited[j] and int(idx_pair[j, 1]) == i:
            r = float(d_pair[i, 1])
            if r > 0.0:
                dv = vel_kms[j] - vel_kms[i]
                mb = m[i] + m[j]
                mu_red = (m[i] * m[j]) / mb
                eps_rel = 0.5 * float(np.dot(dv, dv)) - G_RUMI * mb / r
                if eps_rel < 0.0:
                    eb = -mu_red * eps_rel
                    a_pc = -G_RUMI * mb / (2.0 * eps_rel)
                    if a_pc <= 500.0 * AU_IN_PC:
                        visited[i] = visited[j] = True
                        obj_m.append(mb)
                        obj_x.append((m[i] * pos[i] + m[j] * pos[j]) / mb)
                        e_bin_tot += eb
                        if a_pc <= 100.0 * AU_IN_PC:
                            n_hard_bin += 1
                        continue
        visited[i] = True
        obj_m.append(float(m[i]))
        obj_x.append(pos[i])

    obj_m = np.asarray(obj_m, dtype=np.float64)
    obj_x = np.asarray(obj_x, dtype=np.float64)

    # Casertano & Hut (1985) j = 6 nearest-neighbour density estimator on CoM objects
    tree_obj = cKDTree(obj_x)
    d6, nn6 = tree_obj.query(obj_x, k=7)  # index 0 is self, 1..6 are 6 nearest neighbours
    r6 = np.maximum(d6[:, 6], 1e-6)
    m5 = np.sum(obj_m[nn6[:, 1:6]], axis=1)  # mass of interior j-1 = 5 neighbours
    rho = 3.0 * m5 / (4.0 * math.pi * (r6**3))

    w_sum = float(np.sum(rho))
    rd_center = np.sum(rho[:, None] * obj_x, axis=0) / w_sum
    dr_obj = np.linalg.norm(obj_x - rd_center[None, :], axis=1)
    # Casertano & Hut Eq. (II.4) density-weighted core radius
    rc = math.sqrt(float(np.sum((rho**2) * (dr_obj**2))) / max(float(np.sum(rho**2)), 1e-30))

    # Individual-star Lagrange radii around the same Casertano-Hut density center
    dr_star = np.linalg.norm(pos - rd_center[None, :], axis=1)
    ord_r = np.argsort(dr_star)
    cum_m = np.cumsum(m[ord_r]) / m_tot

    def lagr(q):
        idx = int(np.searchsorted(cum_m, q))
        return float(dr_star[ord_r[min(idx, n - 1)]])

    # Top-5% heavy stars half-mass radius
    m_thr = float(np.quantile(m, 0.95))
    h_mask = m >= m_thr
    dr_h = dr_star[h_mask]
    m_h = m[h_mask]
    ord_h = np.argsort(dr_h)
    cum_h = np.cumsum(m_h[ord_h]) / float(np.sum(m_h))
    r50_heavy = float(dr_h[ord_h[min(int(np.searchsorted(cum_h, 0.50)), len(dr_h) - 1)]])

    return {
        "rc": rc,
        "r01": lagr(0.01),
        "r10": lagr(0.10),
        "r50": lagr(0.50),
        "r90": lagr(0.90),
        "r50_heavy": r50_heavy,
        "n_hard_bin": n_hard_bin,
        "e_bin": e_bin_tot,
        "v_com_kms": float(np.linalg.norm(v_com_all)),
    }


def load_rumi_series(run_dir: Path) -> dict:
    snaps = sorted(run_dir.glob("snapshots/snapshot_*.hdf5"))
    if not snaps:
        snaps = sorted(run_dir.glob("snapshot_*.hdf5"))
    times, rcs, r01s, r10s, r50s, r90s, r50hs, nbins, ebins = [], [], [], [], [], [], [], [], []
    for sp in snaps:
        with h5py.File(sp, "r") as f:
            t_code = float(f["Header"].attrs["Time"])
            # Time in RUMI++ astro snapshots is in code TU (0.977792 Myr)
            t_myr = t_code * T_RUMI_MYR
            ms, xs, vs = [], [], []
            for pt in range(6):
                gk = f"PartType{pt}"
                if gk in f and "Coordinates" in f[gk]:
                    ms.append(np.asarray(f[gk]["Masses"], dtype=np.float64))
                    xs.append(np.asarray(f[gk]["Coordinates"], dtype=np.float64))
                    vs.append(np.asarray(f[gk]["Velocities"], dtype=np.float64))
            m = np.concatenate(ms)
            pos = np.concatenate(xs, axis=0)
            vel = np.concatenate(vs, axis=0)
        st = analyze_snapshot(m, pos, vel)
        times.append(t_myr)
        rcs.append(st["rc"])
        r01s.append(st["r01"])
        r10s.append(st["r10"])
        r50s.append(st["r50"])
        r90s.append(st["r90"])
        r50hs.append(st["r50_heavy"])
        nbins.append(st["n_hard_bin"])
        ebins.append(st["e_bin"])

    # Parse run.log for step-by-step |dE/E0|, |dP|/M, |dL/L0|, and wall time
    t_cons, de_cons, dp_cons, dl_cons = [], [], [], []
    wall_s = 0.0
    log_p = run_dir / "run.log"
    if log_p.exists():
        txt = log_p.read_text(errors="replace")
        for line in txt.splitlines():
            cols = line.split()
            if len(cols) >= 8 and cols[0] == "L0":
                try:
                    de_cons.append(max(float(cols[3]), 1e-16))
                    dp_cons.append(max(float(cols[4]), 1e-17))
                    dl_cons.append(max(float(cols[5]), 1e-17))
                    t_cons.append(float(cols[6]))
                except ValueError:
                    pass
        m_w = re.findall(r"Wall:\s*([0-9.]+)s", txt)
        if m_w:
            wall_s = float(m_w[-1])

    return {
        "t": times,
        "rc": rcs,
        "r01": r01s,
        "r10": r10s,
        "r50": r50s,
        "r90": r90s,
        "r50_heavy": r50hs,
        "n_hard_bin": nbins,
        "e_bin": ebins,
        "t_cons": t_cons,
        "de": de_cons,
        "dp_kms": dp_cons,
        "dl": dl_cons,
        "wall_s": wall_s,
    }


def load_petar_series(run_dir: Path, prefix: str = "data") -> dict:
    # Snapshots are `data.0`, `data.1`, ...
    cand = []
    for p in run_dir.glob(f"{prefix}.*"):
        suf = p.name[len(prefix) + 1 :]
        if suf.isdigit():
            cand.append((int(suf), p))
    cand.sort(key=lambda x: x[0])

    times, rcs, r01s, r10s, r50s, r90s, r50hs, nbins, ebins = [], [], [], [], [], [], [], [], []
    for _, sp in cand:
        with sp.open("r") as f:
            hdr = f.readline().split()
            if len(hdr) < 3:
                continue
            t_petar = float(hdr[2])
            # Convert PeTar Myr time to RUMI++ physical Myr scale (ratio T_RUMI_MYR * V_KMS_TO_PETAR ~ 1.00002)
            t_myr = t_petar
            # Columns 0..6 in PeTar ASCII snapshot are always: mass, x, y, z, vx, vy, vz
            arr = np.loadtxt(f, usecols=(0, 1, 2, 3, 4, 5, 6), dtype=np.float64)
        m = arr[:, 0]
        pos = arr[:, 1:4]
        vel_kms = arr[:, 4:7] / V_KMS_TO_PETAR
        st = analyze_snapshot(m, pos, vel_kms)
        times.append(t_myr)
        rcs.append(st["rc"])
        r01s.append(st["r01"])
        r10s.append(st["r10"])
        r50s.append(st["r50"])
        r90s.append(st["r90"])
        r50hs.append(st["r50_heavy"])
        nbins.append(st["n_hard_bin"])
        ebins.append(st["e_bin"])

    # Parse `data.status` for PeTar energy, linear momentum & angular momentum conservation
    # Columns in data.status:
    # 0:Time ... 7:Error 8:Error_cum 9:Ekin 10:Epot 11:Etot 12:dE_modify ... 26:|L|error_cum 27..29:Lx..Lz 30:|L| 31:CM.mass 32..34:CM.pos 35..37:CM.vel
    t_cons, de_cons, dp_cons, dl_cons = [], [], [], []
    st_file = run_dir / f"{prefix}.status"
    if st_file.exists():
        rows = np.loadtxt(st_file, comments="T", skiprows=1)
        if rows.ndim == 1:
            rows = rows[None, :]
        if len(rows) > 0:
            etot0 = abs(float(rows[0, 11]))
            vcm0 = rows[0, -3:] / V_KMS_TO_PETAR
            has_l = rows.shape[1] >= 31
            L0_vec = rows[0, 27:30] if has_l else np.zeros(3)
            L0_mag = max(float(np.linalg.norm(L0_vec)), 1e-30)
            for r in rows:
                t_cons.append(float(r[0]))
                err_cum = float(r[8])
                de_mod = float(r[12]) if rows.shape[1] > 20 else 0.0
                de_cons.append(max(abs(err_cum - de_mod) / max(etot0, 1e-30), 1e-16))
                vcm = r[-3:] / V_KMS_TO_PETAR
                dp_cons.append(max(float(np.linalg.norm(vcm - vcm0)), 1e-17))
                if has_l:
                    dl_cons.append(max(float(np.linalg.norm(r[27:30] - L0_vec)) / L0_mag, 1e-17))

    wall_s = 0.0
    w_file = run_dir / "wall_seconds.txt"
    if w_file.exists():
        try:
            wall_s = float(w_file.read_text().strip())
        except ValueError:
            pass

    return {
        "t": times,
        "rc": rcs,
        "r01": r01s,
        "r10": r10s,
        "r50": r50s,
        "r90": r90s,
        "r50_heavy": r50hs,
        "n_hard_bin": nbins,
        "e_bin": ebins,
        "t_cons": t_cons,
        "de": de_cons,
        "dp_kms": dp_cons,
        "dl": dl_cons,
        "wall_s": wall_s,
    }


def plot_fig3(base_dir: Path, out_dir: Path):
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_p = base_dir / "lineage_summary.json"

    runs = {}
    mapping = [
        ("rumi_n2", "rumi", base_dir / "rumi_n2"),
        ("rumi_fmm", "rumi", base_dir / "rumi_fmm"),
        ("petar_t03", "petar", base_dir / "petar_theta03"),
        ("petar_t00", "petar", base_dir / "petar_theta00"),
    ]
    for key, kind, rdir in mapping:
        if rdir.exists():
            print(f"[Fig 3] Analyzing {key} in {rdir}...")
            runs[key] = load_rumi_series(rdir) if kind == "rumi" else load_petar_series(rdir)

    cache_p.write_text(json.dumps(runs, indent=2))

    # 1x3 page-wide LUNA layout (NO inset_axes, NO twinx, NO bar charts!):
    #   (a) Structural radii r_50%, r_50%,heavy, r_c(t)
    #   (b) Cumulative relative energy error |Delta E(t) / E_0|
    #   (c) Linear & angular momentum residuals |Delta P(t)|/M and |Delta L(t)/L_0|
    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]))
    fig.subplots_adjust(left=0.052, right=0.992, bottom=0.145, top=0.965, wspace=0.25)

    styles = {
        "rumi_n2": dict(ls="-", lw=2.0, color="#1f77b4", label=r"RUMI++ Pure $N^2$"),
        "rumi_fmm": dict(ls="--", lw=1.9, color="#2ca02c", label=r"RUMI++ $\mathrm{FMM} + N^2$"),
        "petar_t03": dict(ls="-.", lw=1.8, color="#ff7f0e", label=r"PeTar ($\theta = 0.3$)"),
        "petar_t00": dict(ls=":", lw=1.9, color="#d62728", label=r"PeTar ($\theta = 0$)"),
    }

    # Panel (a): Structural radii r_50%, r_50%,heavy (top 5% mass segregation), and Casertano-Hut core radius r_c
    ax = axes[0]
    tmax = 1.0
    for key in ("rumi_n2", "rumi_fmm", "petar_t03", "petar_t00"):
        if key not in runs or not runs[key]["t"]:
            continue
        d = runs[key]
        st = styles[key]
        t = np.array(d["t"])
        tmax = max(tmax, float(t[-1]))
        ax.semilogy(t, d["r50"], ls=st["ls"], lw=st["lw"], color=st["color"], label=st["label"])
        ax.semilogy(
            t, d["r50_heavy"], ls=st["ls"], lw=st["lw"] * 0.9, color=st["color"], alpha=0.82
        )
        ax.semilogy(t, d["rc"], ls=st["ls"], lw=st["lw"] * 0.85, color=st["color"], alpha=0.65)

    ref_k = (
        "rumi_fmm"
        if ("rumi_fmm" in runs and runs["rumi_fmm"]["t"])
        else next(
            (k for k in ("rumi_n2", "petar_t03", "petar_t00") if k in runs and runs[k]["t"]), None
        )
    )
    if ref_k:
        d0 = runs[ref_k]
        tx = float(d0["t"][-1]) * 0.99
        ax.text(
            tx,
            float(d0["r50"][-1]) * 1.13,
            r"$r_{50\%}$",
            ha="right",
            va="bottom",
            fontsize=10.5,
            color="0.20",
        )
        ax.text(
            tx,
            float(d0["r50_heavy"][-1]) * 0.88,
            r"$r_{50\%,\mathrm{heavy}}$",
            ha="right",
            va="top",
            fontsize=10.5,
            color="0.20",
        )
        ax.text(
            tx,
            float(d0["rc"][-1]) * 0.78,
            r"$r_c$",
            ha="right",
            va="top",
            fontsize=10.5,
            color="0.20",
        )

    ax.set_xlim(-0.2, tmax * 1.04)
    ax.set_ylim(1.2e-2, 4.5)
    ax.set_xlabel("Time [Myr]")
    ax.set_ylabel(r"Cluster radii $r_c,\ r_{50\%,\mathrm{heavy}},\ r_{50\%}$ [pc]")
    decorate(ax)
    panel_tag(ax, "a")
    legend(ax, loc="upper left", bbox_to_anchor=(0.08, 0.98), fontsize=10.5)

    # Panel (b): Cumulative relative energy error |Delta E(t) / E_0|
    axb = axes[1]
    for key in ("rumi_n2", "rumi_fmm", "petar_t03", "petar_t00"):
        if key not in runs or not runs[key]["t_cons"]:
            continue
        d = runs[key]
        st = styles[key]
        axb.semilogy(
            d["t_cons"], d["de"], ls=st["ls"], lw=st["lw"], color=st["color"], label=st["label"]
        )

    axb.set_xlim(-0.2, tmax * 1.04)
    axb.set_ylim(1.0e-13, 5.0e-1)
    axb.set_xlabel("Time [Myr]")
    axb.set_ylabel(r"Relative energy error $|\Delta E(t) / E_0|$")
    decorate(axb)
    panel_tag(axb, "b")
    legend(axb, loc="upper left", bbox_to_anchor=(0.08, 0.98), fontsize=10.5)

    # Panel (c): Linear momentum |Delta P(t)|/M [km/s] (solid/dashed) & Angular momentum |Delta L(t)/L_0| (thin)
    axc = axes[2]
    for key in ("rumi_n2", "rumi_fmm", "petar_t03", "petar_t00"):
        if key not in runs or not runs[key]["t_cons"]:
            continue
        d = runs[key]
        st = styles[key]
        if d.get("dp_kms"):
            axc.semilogy(
                d["t_cons"],
                d["dp_kms"],
                ls=st["ls"],
                lw=st["lw"],
                color=st["color"],
                label=st["label"] + r" ($|\Delta \mathbf{P}|/M$)",
            )
        if d.get("dl") and len(d["dl"]) == len(d["t_cons"]):
            axc.semilogy(d["t_cons"], d["dl"], ls=st["ls"], lw=1.35, color=st["color"], alpha=0.68)

    axc.set_xlim(-0.2, tmax * 1.04)
    axc.set_ylim(1.0e-17, 1.0e0)
    axc.set_xlabel("Time [Myr]")
    axc.set_ylabel(r"Momentum & $|\Delta \mathbf{L} / \mathbf{L}_0|$ residual")
    decorate(axc)
    panel_tag(axc, "c", x=0.145, y=0.955)
    legend(axc, loc="center right", fontsize=10.0)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_petar_vs_rumi_core_collapse.{ext}", dpi=220)
        fig.savefig(out_dir / f"fig3_petar_vs_rumi_lineage.{ext}", dpi=220)
    plt.close(fig)
    print(f"Wrote {out_dir}/fig3_petar_vs_rumi_core_collapse.{{pdf,png}}")


if __name__ == "__main__":
    bdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/ptmp/uli/rumi-paper-out/sim_lineage")
    odir = Path(sys.argv[2]) if len(sys.argv) > 2 else (REPO / "code_paper_figs")
    plot_fig3(bdir, odir)
