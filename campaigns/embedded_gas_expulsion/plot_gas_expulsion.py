#!/usr/bin/env python3
"""Plot RUMI++ Application 3 (Sec. 5.3, Figs. 9 & 10):
Embedded Star-Forming Cluster Assembly, Gas Expulsion & Runaway OB/BH Stars (`librumi.a`).

Strictly follows `scripts/figstyle.py` (ZERO main plot titles, inward 4-sided ticks,
`(a)-(b)` panel tags, frameless legends, zero overlapping artists).
"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from figstyle import FIGSIZE, apply_style, decorate  # noqa: E402

G_ASTRO = 4.300917270036279e-3
AU_IN_PC = 4.84813681109536e-6


def panel_tag(ax, letter, x=0.035, y=0.955):
    return ax.text(
        x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top",
        fontsize=12.5, fontweight="bold",
        bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85), zorder=8,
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
        # Mutual nearest neighbour check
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
    m_star = ts[:, 3] / 1e4
    m_gas = ts[:, 4] / 1e4
    f_bnd = ts[:, 5]
    rh_bnd = ts[:, 6]
    rh_all = ts[:, 7]
    rel_err = np.maximum(ts[:, 13], 1e-16)

    birth = np.loadtxt(run_dir / "birth_catalog.tsv", comments="#")
    # Unique birth pairs are even rows 0, 2, 4...
    a_birth_au = birth[::2, 5]

    st_final = np.loadtxt(run_dir / "state_t5p0_final.tsv", comments="#")
    # Columns: 0:cat_idx 1:id 2:m_cur 3:m_zams 4:kw 5:x 6:y 7:z 8:vx 9:vy 10:vz 11:is_bound 12:v_inf_kms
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
    # Figure 9: (a) Mass, bound fraction, r_h & ledger inset; (b) Binary dN/dlog10(a)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(2 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=True)

    ax = axes[0]
    ax2 = ax.twinx()
    l1 = ax.plot(t_myr, m_gas, "--", color="0.35", lw=1.9, label=r"$M_{\mathrm{gas}}\ [10^4\,M_\odot]$")
    l2 = ax.plot(t_myr, m_star, "-", color="#1f77b4", lw=2.0, label=r"$M_\star\ [10^4\,M_\odot]$")
    l3 = ax.plot(t_myr, rh_bnd, "-", color="#009e73", lw=2.0, label=r"$r_{h,\mathrm{bound}}\ [\mathrm{pc}]$")
    l4 = ax2.plot(t_myr, f_bnd, "-.", color="#d95f02", lw=2.0, label=r"Bound fraction $f_{\mathrm{bound}}$")
    ax.axvspan(0.0, 0.5, color="#cfe2f3", alpha=0.25, zorder=0)
    ax.axvline(1.0, ls=":", color="0.30", lw=1.2)

    ax.set_xlim(-0.08, float(t_myr[-1]) * 1.02)
    ymax_left = max(float(np.max(m_gas)), float(np.max(rh_bnd))) * 1.48
    ax.set_ylim(0.0, ymax_left)
    ax2.set_ylim(0.0, 1.38)
    ax.set_xlabel("Time [Myr]")
    ax.set_ylabel(r"Mass [$10^4\,M_\odot$]  /  $r_{h,\mathrm{bound}}$ [pc]")
    ax2.set_ylabel(r"Bound stellar mass fraction $f_{\mathrm{bound}}$", color="#d95f02")
    decorate(ax)
    ax.tick_params(which="both", right=False)
    ax2.tick_params(which="both", direction="in", right=True)
    ax2.minorticks_on()
    ax2.grid(False)
    panel_tag(ax, "a")

    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", bbox_to_anchor=(0.11, 0.98),
              ncol=2, columnspacing=0.8, handletextpad=0.4, frameon=False, fontsize=10.3)

    # Inset: exact coupled ledger residual |(E_bodies + E_books - W_kick - E_set)/E_ref|
    ins = ax.inset_axes([0.52, 0.25, 0.44, 0.28])
    ins.semilogy(t_myr, rel_err, "-", color="#7570b3", lw=1.4)
    ins.set_xlim(0.0, float(t_myr[-1]))
    ymin_i = 10.0 ** (np.floor(np.log10(max(float(np.min(rel_err[1:])), 1e-15))) - 0.5)
    ymax_i = 10.0 ** (np.ceil(np.log10(max(float(np.max(rel_err)), 1e-10))) + 0.6)
    ins.set_ylim(ymin_i, ymax_i)
    ins.set_xlabel(r"$t$ [Myr]", fontsize=9.5, labelpad=1)
    ins.set_ylabel(r"$|\Delta E_{\mathrm{ledger}}|/E_{\mathrm{ref}}$", fontsize=9.5, labelpad=1)
    decorate(ins)
    ins.tick_params(labelsize=8.5)

    # Panel (b): Binary semi-major axis distribution dN / dlog10(a)
    axb = axes[1]
    bins = np.linspace(-1.2, 3.4, 24)
    ctrs = 0.5 * (bins[:-1] + bins[1:])
    dlga = bins[1] - bins[0]

    h_birth, _ = np.histogram(np.log10(np.clip(a_birth_au, 1e-3, 1e5)), bins=bins)
    h_rem, _ = np.histogram(np.log10(np.clip(a_remnant_au, 1e-3, 1e5)), bins=bins)
    h_halo, _ = np.histogram(np.log10(np.clip(a_halo_au, 1e-3, 1e5)), bins=bins)

    axb.step(10.0 ** ctrs, h_birth / dlga, where="mid", color="0.25", lw=2.0, ls="--",
             label=f"Birth binaries ($N_b = {len(a_birth_au):,}$)")
    axb.step(10.0 ** ctrs, h_rem / dlga, where="mid", color="#1f77b4", lw=2.1,
             label=f"Bound remnant ($N_b = {len(a_remnant_au):,}$)")
    axb.step(10.0 ** ctrs, h_halo / dlga, where="mid", color="#d95f02", lw=1.9,
             label=f"Unbound halo ($N_b = {len(a_halo_au):,}$)")

    # Hard/soft Heggie-Hills boundary a_hard ~ G <m> / (2 sigma^2) for embedded phase (sigma_1D ~ 8.5 km/s, <m> ~ 0.55 Msun => a_hard ~ 7 AU)
    a_hs_au = (G_ASTRO * 0.55 / (2.0 * 8.5 ** 2)) / AU_IN_PC
    axb.axvline(a_hs_au, ls=":", color="#009e73", lw=1.7, label=rf"Hard/soft $a_{{\mathrm{{HS}}}} \approx {a_hs_au:.1f}\ \mathrm{{AU}}$")

    axb.set_xscale("log")
    axb.set_xlim(10.0 ** bins[0], 10.0 ** bins[-1])
    axb.set_ylim(0.0, float(np.max(h_birth / dlga)) * 1.38)
    axb.set_xlabel(r"Binary semi-major axis $a$ [AU]")
    axb.set_ylabel(r"$\mathrm{d}N_b / \mathrm{d}\log_{10}(a / \mathrm{AU})$")
    decorate(axb)
    panel_tag(axb, "b")
    axb.legend(loc="upper right", bbox_to_anchor=(0.98, 0.98), frameon=False, fontsize=10.6)

    for ext in ("pdf", "png"):
        p = out_dir / f"fig9_gas_expulsion_cluster.{ext}"
        fig.savefig(p, dpi=200)
    plt.close(fig)

    # =========================================================================
    # Figure 10: (a) Escape speed v_inf vs stellar mass m; (b) Runaway fraction vs mass bin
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

    axa.scatter(m_unb[low_mask], v_unb[low_mask], s=8, color="#7f9eb2", alpha=0.35, rasterized=True,
                label=r"Unbound low/int. mass ($<8\,M_\odot$)")
    axa.scatter(m_unb[ob_mask], v_unb[ob_mask], s=26, color="#d95f02", alpha=0.82, edgecolors="none",
                label=r"Unbound OB stars ($\geq 8\,M_\odot$)")
    if np.any(bh_mask):
        axa.scatter(m_unb[bh_mask], v_unb[bh_mask], s=46, marker="*", color="#1b1b1b", zorder=6,
                    label="Compact remnants (BH)")

    axa.axhline(30.0, ls="--", color="#009e73", lw=1.6, label=r"Runaway threshold $30\ \mathrm{km\,s^{-1}}$")
    axa.axhline(10.0, ls=":", color="0.40", lw=1.3, label=r"Walkaway / gas-halo boundary")

    axa.set_xscale("log")
    axa.set_yscale("log")
    axa.set_xlim(0.065, 165.0)
    ymax_v = max(280.0, float(np.max(v_unb)) * 3.2 if len(v_unb) else 280.0)
    axa.set_ylim(0.10, ymax_v)
    axa.set_xlabel(r"Initial stellar mass $m_{\mathrm{ZAMS}}\ [M_\odot]$")
    axa.set_ylabel(r"Asymptotic escape speed $v_\infty\ [\mathrm{km\,s^{-1}}]$")
    decorate(axa)
    panel_tag(axa, "a")
    axa.legend(loc="upper left", bbox_to_anchor=(0.08, 0.98), frameon=False, fontsize=10.2)

    # Panel (b): Unbound, walkaway (v_inf > 10 km/s), and runaway (v_inf > 30 km/s) fractions by mass bin
    axb = axes[1]
    mass_edges = [0.08, 1.0, 8.0, 25.0, 125.0]
    bin_labels = [r"$<1\,M_\odot$", r"$1\text{--}8\,M_\odot$", r"$8\text{--}25\,M_\odot$", r"$>25\,M_\odot$"]
    f_unb_bin, f_walk_bin, f_run_bin = [], [], []
    for lo, hi in zip(mass_edges[:-1], mass_edges[1:]):
        sel = (m_zams >= lo) & (m_zams < hi)
        ntot = max(1, int(np.sum(sel)))
        f_unb_bin.append(100.0 * float(np.sum(sel & unb)) / ntot)
        f_walk_bin.append(100.0 * float(np.sum(sel & unb & (v_inf > 10.0))) / ntot)
        f_run_bin.append(100.0 * float(np.sum(sel & unb & (v_inf > 30.0))) / ntot)

    x_pos = np.arange(len(bin_labels))
    w = 0.25
    axb.bar(x_pos - w, f_unb_bin, width=w, color="#9ecae1", edgecolor="0.25", lw=0.8,
            label="Total unbound (halo + dynamic)")
    axb.bar(x_pos, f_walk_bin, width=w, color="#fdae6b", edgecolor="0.25", lw=0.8,
            label=r"Walkaways ($v_\infty > 10\ \mathrm{km\,s^{-1}}$)")
    axb.bar(x_pos + w, f_run_bin, width=w, color="#d95f02", edgecolor="0.25", lw=0.8,
            label=r"Runaways ($v_\infty > 30\ \mathrm{km\,s^{-1}}$)")

    axb.set_xticks(x_pos)
    axb.set_xticklabels(bin_labels)
    axb.set_xlim(-0.6, len(bin_labels) - 0.4)
    axb.set_ylim(0.0, max(100.0, max(f_unb_bin) * 1.32))
    axb.set_xlabel("Stellar ZAMS mass bin")
    axb.set_ylabel("Fraction of stars in mass bin [%]")
    decorate(axb)
    axb.tick_params(which="minor", bottom=False, top=False)
    panel_tag(axb, "b")
    axb.legend(loc="upper left", bbox_to_anchor=(0.08, 0.98), frameon=False, fontsize=10.5)

    for ext in ("pdf", "png"):
        p = out_dir / f"fig10_gas_expulsion_runaways.{ext}"
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_dir}/fig9_gas_expulsion_cluster.{{pdf,png}} and fig10_gas_expulsion_runaways.{{pdf,png}}")


if __name__ == "__main__":
    rdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/ptmp/uli/rumi-paper-out/app3_gas_expulsion")
    odir = Path(sys.argv[2]) if len(sys.argv) > 2 else (REPO / "code_paper_figs")
    make_figures(rdir, odir)
