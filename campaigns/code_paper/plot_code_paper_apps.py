#!/usr/bin/env python3
"""Plotter for RUMI++ Code Paper Production Runs:
  - `ledger` -> Figure 2 (`fig2_ledger_torture.{pdf,png}`): 1x3 Page-Wide 7-channel energy ledger,
                global |Delta E/E_0|, |Delta L/L_0|, |Delta P|/M time evolution, and 302-body
                GPU-MSTAR relativistic IMBH cusp conservation proof.
  - `app1`   -> Figures 5 & 6 (`fig5_ymc_imbh_twins.{pdf,png}`, `fig6_pisn_gap_gw_mergers.{pdf,png}`)
  - `app2`   -> Figures 7 & 8 (`fig7_nsc_imbh_cusp.{pdf,png}`, `fig8_loss_cone_tdes.{pdf,png}`)

Strictly follows `scripts/figstyle.py` and `figure_critique_and_luna_style_2026-12-10.md`:
  - `1x3` or `1x2` page-wide rows (NO `2x2` grids, NO bar charts, NO `twinx()`, NO `inset_axes()`)
  - Bare quiet `(a)`, `(b)`, `(c)` panel tags (`fontsize=12`, no `bbox`, no prose banners)
  - Real Unicode en-dashes `–`, LUNA tab palette (`#1f77b4`, `#2ca02c`, `#ff7f0e`, `#d62728`).
"""

import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402

G_CODE = 4.300917270036279e-3
T_UNIT_MYR = 0.977792
C_KMS = 299792.458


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
        zorder=8,
    )


def plot_ledger(work_dir: Path, out_dir: Path, cusp_json: Path | None = None):
    """Plot 1x3 LUNA Fig. 2 from `SIM-LEDGER` (`run.log` + `snapshots/snapshot_*.hdf5`) + 302-body GPU-MSTAR IMBH cusp."""
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    snaps = sorted((work_dir / "snapshots").glob("snapshot_*.hdf5"))
    t_s, e_esc, e_gw, e_mrg, e_sse, e_pn, e_sd, de_unbooked = ([] for _ in range(8))
    for sp in snaps:
        with h5py.File(sp, "r") as f:
            t_s.append(float(f["Header"].attrs["Time"]) * T_UNIT_MYR)
            if "Diagnostics" in f:
                eb = (
                    f["Diagnostics"]["EnergyBooks"].attrs
                    if "EnergyBooks" in f["Diagnostics"]
                    else f["Diagnostics"].attrs
                )
                e_esc.append(abs(float(eb.get("E_escape", 0.0))))
                e_gw.append(abs(float(eb.get("E_gw", 0.0))))
                e_mrg.append(abs(float(eb.get("E_merge", 0.0))))
                e_sse.append(abs(float(eb.get("E_sse", 0.0))))
                e_pn.append(abs(float(eb.get("E_pn", 0.0))))
                e_sd.append(abs(float(eb.get("E_sd", 0.0))))
                e_tot = float(eb.get("E_total", 0.0))
                e_init = float(eb.get("E_total_initial", 1.0))
                de_unbooked.append(max(abs(e_tot - e_init) / max(abs(e_init), 1e-30), 1e-16))

    log_txt = (
        (work_dir / "run.log").read_text(errors="replace")
        if (work_dir / "run.log").exists()
        else ""
    )
    t_l0, de_l0, dp_l0, dl_l0 = [], [], [], []
    for line in log_txt.splitlines():
        cols = line.split()
        if len(cols) >= 8 and cols[0] == "L0":
            try:
                de_l0.append(max(float(cols[3]), 1e-16))
                dp_l0.append(max(float(cols[4]), 1e-17))
                dl_l0.append(max(float(cols[5]), 1e-16))
                t_l0.append(float(cols[6]))
            except ValueError:
                pass

    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]))
    fig.subplots_adjust(left=0.052, right=0.992, bottom=0.145, top=0.965, wspace=0.25)

    # Panel (a): Booked channel energies
    ax = axes[0]
    for arr, col, ls, lab in (
        (e_sse, "#1f77b4", "-", r"$|E_{\mathrm{sse}}|$"),
        (e_mrg, "#ff7f0e", "-", r"$|E_{\mathrm{merge}}|$"),
        (e_gw, "#2ca02c", "--", r"$|E_{\mathrm{gw}}|$"),
        (e_pn, "#d62728", "-.", r"$|E_{\mathrm{pn}}|$"),
        (e_esc, "0.35", ":", r"$|E_{\mathrm{escape}}|$"),
    ):
        if len(arr) == len(t_s) and len(t_s) > 0 and max(arr) > 0:
            ax.semilogy(t_s, np.maximum(arr, 1e-6), ls=ls, color=col, lw=1.9, label=lab)
    ax.set_xlabel("Time [Myr]")
    ax.set_ylabel("Booked channel energy [code units]")
    decorate(ax)
    panel_tag(ax, "a")
    legend(ax, loc="lower right", fontsize=11.0)

    # Panel (b): Time evolution of |Delta E/E_0| (unbooked & booked), |Delta L/L_0|, and |Delta P|/M in SIM-LEDGER
    axb = axes[1]
    if len(de_unbooked) == len(t_s) and len(t_s) > 0:
        axb.semilogy(
            t_s,
            de_unbooked,
            "--",
            color="0.35",
            lw=1.7,
            label=r"$|E_{\mathrm{bodies}} - E_0| / |E_0|$",
        )
    if t_l0:
        axb.semilogy(
            t_l0, de_l0, "-", color="#1f77b4", lw=1.9, label=r"$|\Delta E_{\mathrm{ledger}} / E_0|$"
        )
        axb.semilogy(
            t_l0,
            dl_l0,
            "-.",
            color="#2ca02c",
            lw=1.8,
            label=r"$|\Delta \mathbf{L} / \mathbf{L}_0|$",
        )
        axb.semilogy(
            t_l0,
            dp_l0,
            ":",
            color="#d62728",
            lw=1.8,
            label=r"$|\Delta \mathbf{P}| / M\ [\mathrm{km\,s^{-1}}]$",
        )
    axb.set_ylim(1e-16, 10.0)
    axb.set_xlabel("Time [Myr]")
    axb.set_ylabel("Conservation residual")
    decorate(axb)
    panel_tag(axb, "b")
    legend(axb, loc="center right", fontsize=10.3)

    # Panel (c): 302-body GPU-MSTAR Relativistic IMBH Cusp Conservation (moved cleanly from old Fig. 1d!)
    axc = axes[2]
    cj = cusp_json or Path("/ptmp/uli/rumi-paper-out/code_paper_figs/fig1_v2_cache.json")
    if cj.exists():
        cd = json.loads(cj.read_text()).get("panel_d", {})
        if cd.get("t_cusp_yr"):
            tc = np.array(cd["t_cusp_yr"], dtype=float)
            dec = np.maximum(np.array(cd["de_cusp"], dtype=float), 1e-16)
            dlc = np.maximum(np.array(cd["dl_cusp"], dtype=float), 1e-16)
            axc.semilogy(
                tc, dec, "-", color="#1f77b4", lw=1.9, label=r"$|\Delta E_{\mathrm{ledger}} / E_0|$"
            )
            axc.semilogy(
                tc,
                dlc,
                "--",
                color="#2ca02c",
                lw=1.8,
                label=r"$|\Delta \mathbf{L} / \mathbf{L}_0|$",
            )
            if "dp_cusp" in cd:
                dpc = np.maximum(np.array(cd["dp_cusp"], dtype=float), 1e-17)
                axc.semilogy(
                    tc,
                    dpc,
                    ":",
                    color="#d62728",
                    lw=1.8,
                    label=r"$|\Delta \mathbf{P}| / M\ [\mathrm{km\,s^{-1}}]$",
                )
    axc.set_ylim(1e-17, 1e-4)
    axc.set_xlabel("Time [yr]")
    axc.set_ylabel("IMBH cusp residual")
    decorate(axc)
    panel_tag(axc, "c")
    legend(axc, loc="upper right", fontsize=11.0)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig2_ledger_torture.{ext}", dpi=220)
    plt.close(fig)
    print(f"Wrote {out_dir}/fig2_ledger_torture.{{pdf,png}}")


def plot_app1(dir_n2: Path, dir_fmm: Path, out_dir: Path):
    """Plot 1x2 LUNA Fig. 5 comparing Pure N^2 vs FMM(12,6) twins on App 1 YMC + PISN-gap GW mergers."""
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    def read_diag(d: Path):
        p = d / "cluster_diag.dat"
        if not p.exists():
            return np.zeros((0, 12))
        return np.loadtxt(p, comments="#")

    dn2 = read_diag(dir_n2)
    dfmm = read_diag(dir_fmm)

    # cluster_diag.dat columns:
    # 0:step 1:t_Myr 2:M_total 3..5:cx..cz 6:r_core 7:rho_core 8:sigma_c
    # 9:r_lag_0.01 10:r_lag_0.05 11:r_lag_0.1 12:r_lag_0.25 13:r_lag_0.5 14:r_lag_0.75 15:r_lag_0.9
    fig, axes = plt.subplots(1, 2, figsize=(2 * FIGSIZE[0], FIGSIZE[1]))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.145, top=0.965, wspace=0.25)
    ax = axes[0]
    if len(dn2) > 0:
        ax.semilogy(dn2[:, 1], dn2[:, 6], "-", color="#ff7f0e", lw=1.9, label=r"$r_c$ (Pure $N^2$)")
        ax.semilogy(
            dn2[:, 1], dn2[:, 11], "-", color="#1f77b4", lw=1.9, label=r"$r_{10\%}$ (Pure $N^2$)"
        )
        ax.semilogy(
            dn2[:, 1], dn2[:, 13], "-", color="#2ca02c", lw=1.9, label=r"$r_{50\%}$ (Pure $N^2$)"
        )
    if len(dfmm) > 0:
        ax.semilogy(
            dfmm[:, 1], dfmm[:, 6], "--", color="0.20", lw=1.6, label=r"$\mathrm{FMM}(12,6)$"
        )
        ax.semilogy(dfmm[:, 1], dfmm[:, 11], "--", color="0.20", lw=1.6)
        ax.semilogy(dfmm[:, 1], dfmm[:, 13], "--", color="0.20", lw=1.6)
    ax.set_ylim(3.0e-2, 8.2e-1)
    ax.set_xlabel("Time [Myr]")
    ax.set_ylabel("Cluster radii [pc]")
    decorate(ax)
    panel_tag(ax, "a")
    legend(ax, loc="lower right", ncol=2, fontsize=10.0)

    axb = axes[1]
    for d, ls, col, tag in (
        (dir_n2, "-", "#1f77b4", r"Pure $N^2$"),
        (dir_fmm, "--", "#ff7f0e", r"$\mathrm{FMM}(12,6)$"),
    ):
        mt = d / "merger_tree.dat"
        if mt.exists():
            rows = [
                ln.split() for ln in mt.read_text().splitlines() if ln and not ln.startswith("#")
            ]
            if rows:
                t_m = [float(r[1]) for r in rows]
                m_rem = np.maximum.accumulate([float(r[7]) for r in rows])
                axb.plot(t_m, m_rem, ls=ls, color=col, lw=2.0, label=tag)
    axb.axhline(45.0, ls=":", color="0.35", lw=1.4)
    axb.axhline(120.0, ls=":", color="0.35", lw=1.4)
    axb.set_xlabel("Time [Myr]")
    axb.set_ylabel(r"Maximum remnant mass $M_{\max}\ [M_\odot]$")
    decorate(axb)
    panel_tag(axb, "b")
    legend(axb, loc="upper left", bbox_to_anchor=(0.09, 0.97), fontsize=11.0)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig5_ymc_imbh_twins.{ext}", dpi=220)
    plt.close(fig)
    print(f"Wrote {out_dir}/fig5_ymc_imbh_twins.{{pdf,png}}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "help"
    if mode == "ledger":
        plot_ledger(Path(sys.argv[2]), Path(sys.argv[3]))
    elif mode == "app1":
        plot_app1(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        print(
            "Usage: plot_code_paper_apps.py [ledger <work> <out> | app1 <dir_n2> <dir_fmm> <out>]"
        )
