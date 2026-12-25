#!/usr/bin/env python3
"""Plot RUMI++ Application 3 (Sec. 5.3, Figs. 9 & 10):
Embedded Star-Forming Cluster Assembly, Gas Expulsion & Runaway OB/BH Stars (`librumi.a`).

Strictly follows `scripts/figstyle.py` and LUNA baseline house style (`figure_critique_and_luna_style_2026-12-10.md`):
  - ZERO main plot titles (`ax.set_title`, `fig.suptitle`) and ZERO bold prose banners
  - ZERO `twinx()` dual-colored y-axes and ZERO dual-unit y-axes
  - ZERO `inset_axes()` floating insets
  - ZERO bar charts (`ax.bar`) anywhere — continuous functional curves only!
  - Natural 2-column journal layouts: `1x3` full-width for Fig. 9, `1x2` full-width for Fig. 10
  - Concise frameless legends (`figstyle.legend`), real Unicode en-dashes `–`, LUNA tab palette.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402

G_ASTRO = 4.300917270036279e-3
AU_IN_PC = 4.84813681109536e-6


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


def detect_bound_binaries(x: np.ndarray, v: np.ndarray, m: np.ndarray, is_bound: np.ndarray):
    """Detect mutually nearest gravitationally bound binaries (a < 5000 AU) via cKDTree."""
    if len(m) < 2:
        return np.zeros(0), np.zeros(0, dtype=bool)
    tree = cKDTree(x)
    dists, idxs = tree.query(x, k=2, distance_upper_bound=5000.0 * AU_IN_PC)
    n = len(m)
    a_au = []
    bnd_flag = []
    visited = np.zeros(n, dtype=bool)
    for i in range(n):
        if visited[i]:
            continue
        j = int(idxs[i, 1])
        if j >= n or j <= i or visited[j]:
            continue
        if int(idxs[j, 1]) != i:
            continue
        r = float(dists[i, 1])
        if r <= 0.0:
            continue
        dv = v[j] - v[i]
        mu = G_ASTRO * (m[i] + m[j])
        eps = 0.5 * float(np.dot(dv, dv)) - mu / r
        if eps < 0.0:
            a_pc = -mu / (2.0 * eps)
            if 0.01 <= a_pc / AU_IN_PC <= 5000.0:
                visited[i] = visited[j] = True
                a_au.append(a_pc / AU_IN_PC)
                bnd_flag.append(bool(is_bound[i] and is_bound[j]))
    return np.array(a_au), np.array(bnd_flag, dtype=bool)


def make_figures(run_dir: Path, out_dir: Path):
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = np.loadtxt(run_dir / "timeseries.tsv", comments="#")
    # Columns: 0:step 1:t_myr 2:n_alive 3:M_star 4:M_gas 5:f_bound 6:r_h_bound 7:r_h_all
    #          8:E_bodies 9:E_books 10:W_kick 11:E_set 12:E_ref 13:rel_ledger_err ...
    t_myr = ts[:, 1]
    m_star_norm = ts[:, 3] / float(np.max(ts[:, 3]))
    m_gas_norm = ts[:, 4] / float(ts[0, 4])
    f_bnd = ts[:, 5]
    rh_bnd = ts[:, 6]  # noqa: F841
    e_bodies = ts[:, 8]
    e_books = ts[:, 9]  # noqa: F841
    w_kick = ts[:, 10]
    e_set = ts[:, 11]
    e_ref = np.maximum(ts[:, 12], 1e-30)
    rel_err = np.maximum(ts[:, 13], 1e-16)
    unbooked_err = np.maximum(np.abs(e_bodies - e_set) / e_ref, 1e-16)
    work_frac = np.maximum(np.abs(w_kick) / e_ref, 1e-16)

    birth = np.loadtxt(run_dir / "birth_catalog.tsv", comments="#")
    a_birth_au = birth[::2, 5]

    st_final = np.loadtxt(run_dir / "state_t5p0_final.tsv", comments="#")
    m_cur = st_final[:, 2]
    m_zams = st_final[:, 3]
    kw = st_final[:, 4].astype(int)
    pos = st_final[:, 5:8]
    vel = st_final[:, 8:11]
    is_bnd = st_final[:, 11].astype(int) == 1
    v_inf = st_final[:, 12]

    a_fin_au, bnd_pair = detect_bound_binaries(pos, vel, m_cur, is_bnd)
    a_remnant_au = a_fin_au[bnd_pair]
    a_halo_au = a_fin_au[~bnd_pair]

    # =========================================================================
    # Figure 9 (1x3 page-wide two-column float: NO twinx, NO inset, NO bar chart)
    #   (a) Dimensionless mass & bound fraction evolution
    #   (b) Coupled librumi.a energy ledger residual vs time
    #   (c) Binary semi-major axis distribution dN_b / dlog10(a)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=True)

    # Panel (a): Dimensionless mass & bound fraction + r_h(t)/r_{h,0} or normalized cluster fractions
    ax = axes[0]
    ax.plot(
        t_myr,
        m_gas_norm,
        "--",
        color="0.35",
        lw=1.9,
        label=r"$M_{\mathrm{gas}} / M_{\mathrm{gas},0}$",
    )
    ax.plot(t_myr, m_star_norm, "-", color="#1f77b4", lw=2.0, label=r"$M_\star / M_{\star,\max}$")
    ax.plot(t_myr, f_bnd, "-", color="#ff7f0e", lw=2.1, label=r"$f_{\mathrm{bound}}$")
    ax.axvline(0.5, ls=":", color="0.35", lw=1.4)
    ax.axvline(1.0, ls=":", color="0.35", lw=1.4)
    ax.set_xlim(-0.08, float(t_myr[-1]) * 1.02)
    ax.set_ylim(-0.03, 1.15)
    ax.set_xlabel("Time [Myr]")
    ax.set_ylabel("Mass fraction")
    decorate(ax)
    panel_tag(ax, "a")
    legend(ax, loc="center right", fontsize=12)

    # Panel (b): Coupled host + N-body energy, momentum & angular-momentum ledger conservation
    ax = axes[1]
    mask_t = t_myr > 0.0
    ax.semilogy(
        t_myr[mask_t],
        unbooked_err[mask_t],
        "--",
        color="0.35",
        lw=1.8,
        label=r"$|E_{\mathrm{bodies}} - E_{\mathrm{set}}| / E_{\mathrm{ref}}$",
    )
    ax.semilogy(
        t_myr[mask_t],
        rel_err[mask_t],
        "-",
        color="#1f77b4",
        lw=2.0,
        label=r"$|\Delta E_{\mathrm{ledger}}| / E_{\mathrm{ref}}$",
    )
    if ts.shape[1] >= 25:
        dp_m = np.maximum(ts[:, 23], 1e-16)
        dl_l0 = np.maximum(ts[:, 24], 1e-16)
        ax.semilogy(
            t_myr[mask_t],
            dl_l0[mask_t],
            "-.",
            color="#2ca02c",
            lw=1.8,
            label=r"$|\Delta \mathbf{L}| / L_0$",
        )
        ax.semilogy(
            t_myr[mask_t],
            dp_m[mask_t],
            ":",
            color="#d62728",
            lw=1.8,
            label=r"$|\Delta \mathbf{P}| / M\ [\mathrm{km\,s^{-1}}]$",
        )
    else:
        ax.semilogy(
            t_myr[mask_t],
            work_frac[mask_t],
            "-.",
            color="#ff7f0e",
            lw=1.8,
            label=r"$|W_{\mathrm{kick}}| / E_{\mathrm{ref}}$",
        )
    ax.set_xlim(-0.08, float(t_myr[-1]) * 1.02)
    ymin_l = (
        1e-16
        if ts.shape[1] >= 25
        else min(
            10.0 ** (np.floor(np.log10(max(float(np.min(rel_err[mask_t])), 1e-15))) - 0.6), 1.0e-10
        )
    )
    ax.set_ylim(ymin_l, 3.0e1)
    ax.set_xlabel("Time [Myr]")
    ax.set_ylabel("Conservation residual")
    decorate(ax)
    panel_tag(ax, "b")
    legend(ax, loc="center right", fontsize=11.0)

    # Panel (c): Binary semi-major axis distribution dN_b / dlog10(a)
    axc = axes[2]
    bins = np.linspace(-1.2, 3.4, 24)
    ctrs = 0.5 * (bins[:-1] + bins[1:])
    dlga = bins[1] - bins[0]

    h_birth, _ = np.histogram(np.log10(np.clip(a_birth_au, 1e-3, 1e5)), bins=bins)
    h_rem, _ = np.histogram(np.log10(np.clip(a_remnant_au, 1e-3, 1e5)), bins=bins)
    h_halo, _ = np.histogram(np.log10(np.clip(a_halo_au, 1e-3, 1e5)), bins=bins)

    axc.plot(10.0**ctrs, h_birth / dlga, "--", color="0.35", lw=1.9, label="Birth")
    axc.plot(10.0**ctrs, h_rem / dlga, "-", color="#1f77b4", lw=2.1, label="Bound remnant")
    axc.plot(10.0**ctrs, h_halo / dlga, "-", color="#ff7f0e", lw=2.0, label="Unbound")

    axc.set_xscale("log")
    axc.set_xlim(10.0 ** bins[0], 10.0 ** bins[-1])
    axc.set_ylim(0.0, float(np.max(h_birth / dlga)) * 1.32)
    axc.set_xlabel(r"Semi-major axis $a$ [AU]")
    axc.set_ylabel(r"$\mathrm{d}N_b / \mathrm{d}\log_{10}(a / \mathrm{AU})$")
    decorate(axc)
    panel_tag(axc, "c")
    legend(axc, loc="upper right", fontsize=12)

    for ext in ("pdf", "png"):
        p = out_dir / f"fig9_gas_expulsion_cluster.{ext}"
        fig.savefig(p, dpi=200)
    plt.close(fig)

    # =========================================================================
    # Figure 10 (1x2 page-wide two-column float: NO bar charts, NO prose lines!)
    #   (a) Asymptotic escape speed v_inf vs initial stellar mass m_ZAMS
    #   (b) Continuous complementary cumulative escape-speed distribution f(> v_inf)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(2 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=True)

    axa = axes[0]
    unb = ~is_bnd
    m_unb = m_zams[unb]
    v_unb = np.maximum(v_inf[unb], 0.12)
    kw_unb = kw[unb]

    low_mask = (kw_unb < 13) & (m_unb < 8.0)
    ob_mask = (kw_unb < 13) & (m_unb >= 8.0)
    bh_mask = kw_unb >= 13

    axa.scatter(
        m_unb[low_mask],
        v_unb[low_mask],
        s=8,
        color="#1f77b4",
        alpha=0.28,
        rasterized=True,
        label=r"$m_{\mathrm{ZAMS}} < 8\,M_\odot$",
    )
    axa.scatter(
        m_unb[ob_mask],
        v_unb[ob_mask],
        s=28,
        color="#ff7f0e",
        alpha=0.88,
        edgecolors="none",
        label=r"$m_{\mathrm{ZAMS}} \geq 8\,M_\odot$",
    )
    if np.any(bh_mask):
        axa.scatter(
            m_unb[bh_mask],
            v_unb[bh_mask],
            s=48,
            marker="*",
            color="#d62728",
            zorder=6,
            label="Black holes",
        )

    axa.axhline(30.0, ls=":", color="0.35", lw=1.4)

    axa.set_xscale("log")
    axa.set_yscale("log")
    axa.set_xlim(0.065, 165.0)
    ymax_v = max(250.0, float(np.max(v_unb)) * 3.0 if len(v_unb) else 250.0)
    axa.set_ylim(0.10, ymax_v)
    axa.set_xlabel(r"Initial stellar mass $m_{\mathrm{ZAMS}}\ [M_\odot]$")
    axa.set_ylabel(r"Asymptotic escape speed $v_\infty\ [\mathrm{km\,s^{-1}}]$")
    decorate(axa)
    panel_tag(axa, "a")
    legend(axa, loc="upper left", bbox_to_anchor=(0.09, 0.97), fontsize=12)

    # Panel (b): Continuous complementary cumulative distribution f(> v_inf) vs v_inf [km/s]
    axb = axes[1]
    v_grid = np.geomspace(
        0.5, max(160.0, float(np.max(v_unb)) * 1.15 if len(v_unb) else 160.0), 240
    )
    classes = [
        ((kw < 13) & (m_zams < 2.0), "#1f77b4", "-", r"$< 2\,M_\odot$"),
        ((kw < 13) & (m_zams >= 2.0) & (m_zams < 8.0), "#2ca02c", "--", "2\u20138 $M_\\odot$"),
        ((kw < 13) & (m_zams >= 8.0), "#ff7f0e", "-", r"$\geq 8\,M_\odot$ (OB)"),
        (kw >= 13, "#d62728", "-.", "Black holes"),
    ]
    ymin_ccdf = 1.0
    for sel, col, ls, lab in classes:
        n_cls = int(np.sum(sel))
        if n_cls < 2:
            continue
        v_cls = np.where(unb[sel], v_inf[sel], 0.0)
        frac_gt = np.array([float(np.sum(v_cls > vg)) / n_cls for vg in v_grid])
        pos_m = frac_gt > 0.0
        if np.any(pos_m):
            ymin_ccdf = min(ymin_ccdf, float(np.min(frac_gt[pos_m])))
            axb.loglog(v_grid[pos_m], frac_gt[pos_m], ls=ls, color=col, lw=2.0, label=lab)

    axb.axvline(30.0, ls=":", color="0.35", lw=1.4)
    axb.set_xlim(0.5, float(v_grid[-1]))
    axb.set_ylim(max(1.0e-5, ymin_ccdf * 0.55), 1.4)
    axb.set_xlabel(r"Asymptotic escape speed $v_\infty\ [\mathrm{km\,s^{-1}}]$")
    axb.set_ylabel(r"Cumulative unbound fraction $f(> v_\infty)$")
    decorate(axb)
    panel_tag(axb, "b")
    legend(axb, loc="lower left", fontsize=12)

    for ext in ("pdf", "png"):
        p = out_dir / f"fig10_gas_expulsion_runaways.{ext}"
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(
        f"Wrote {out_dir}/fig9_gas_expulsion_cluster.{{pdf,png}} and fig10_gas_expulsion_runaways.{{pdf,png}}"
    )


if __name__ == "__main__":
    rdir = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("/ptmp/uli/rumi-paper-out/app3_gas_expulsion")
    )
    odir = Path(sys.argv[2]) if len(sys.argv) > 2 else (REPO / "code_paper_figs")
    make_figures(rdir, odir)
