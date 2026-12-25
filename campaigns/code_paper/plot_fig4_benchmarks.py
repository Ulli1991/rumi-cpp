#!/usr/bin/env python3
"""Plot Figure 4 (`code_paper_figs/fig4_speed_scaling_memory.{pdf,png}`):
1x3 Page-Wide Performance, Multi-GPU Strong Scaling, and Continuous Per-Kernel Cost Breakdown.

Strictly follows `scripts/figstyle.py` and `figure_critique_and_luna_style_2026-12-10.md`:
  - `1x3` page-wide row (`figsize = (3 * 6.4, 4.8) = (19.2, 4.8)`)
  - ZERO main plot titles (`ax.set_title`, `fig.suptitle`) and ZERO bold prose banners
  - Bare quiet `(a)`, `(b)`, `(c)` panel tags (`fontsize=12`, no `bbox`, no prose sentence)
  - ZERO `twinx()` dual y-axes, ZERO `inset_axes()`, and ZERO bar charts (`ax.bar`)!
  - ZERO BIFROST curves/markers — compares strictly against public `PeTar` (theta = 0.3 & theta = 0)
    on identical `4x NVIDIA A100-SXM4-40GB + 72 Xeon cores`.
  - Real Unicode en-dashes `–`, LUNA tab palette (`#1f77b4`, `#2ca02c`, `#ff7f0e`, `#d62728`).
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402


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


def plot_all(bench_json: Path, out_dir: Path):
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    d = json.loads(bench_json.read_text())

    ladder = d["ladder"]
    scale = d["scaling"]

    def get_rows(code_mode: str, gpus: int, min_n: int = 0, max_n: int = 10**9):
        rows = [
            r
            for r in ladder
            if r["mode"] == code_mode
            and r["gpus"] == gpus
            and r.get("myr_day", 0) > 0
            and min_n <= r["N"] <= max_n
        ]
        rows.sort(key=lambda x: x["N"])
        return rows

    fig, axes = plt.subplots(1, 3, figsize=(3 * FIGSIZE[0], FIGSIZE[1]))
    fig.subplots_adjust(left=0.052, right=0.992, bottom=0.145, top=0.965, wspace=0.25)

    # Prefer new production-threshold `rumi_fmm_prod` / `rumi_fmm_pure` when available, falling back cleanly
    has_fmm_prod = any(r["mode"] == "rumi_fmm_prod" and r["gpus"] == 4 for r in ladder)
    fmm_4g_mode = "rumi_fmm_prod" if has_fmm_prod else "rumi_fmm_all"

    # =========================================================================
    # Panel (a): Throughput [Myr / day] vs N on 4x A100 (NO BIFROST!)
    # =========================================================================
    ax = axes[0]
    rows_n2 = get_rows("rumi_n2", 4, max_n=3200000)
    rows_fmm = get_rows(fmm_4g_mode, 4, min_n=100000, max_n=3500000)
    rows_p03 = get_rows("petar_t03", 4, max_n=3500000)
    rows_p00 = get_rows("petar_t00", 4, max_n=3500000)

    if rows_n2:
        ax.loglog(
            [r["N"] for r in rows_n2],
            [r["myr_day"] for r in rows_n2],
            "o-",
            color="#1f77b4",
            lw=1.9,
            ms=5.6,
            label=r"RUMI++ Pure $N^2$",
        )
    if rows_fmm:
        ax.loglog(
            [r["N"] for r in rows_fmm],
            [r["myr_day"] for r in rows_fmm],
            "s-",
            color="#2ca02c",
            lw=1.9,
            ms=5.6,
            label=r"RUMI++ $\mathrm{FMM}(12,6) + N^2$",
        )
    if rows_p03:
        ax.loglog(
            [r["N"] for r in rows_p03],
            [r["myr_day"] for r in rows_p03],
            "^--",
            color="#ff7f0e",
            lw=1.8,
            ms=5.8,
            label=r"PeTar ($\theta = 0.3$)",
        )
    if rows_p00:
        ax.loglog(
            [r["N"] for r in rows_p00],
            [r["myr_day"] for r in rows_p00],
            "v:",
            color="#d62728",
            lw=1.8,
            ms=5.8,
            mfc="none",
            mew=1.4,
            label=r"PeTar ($\theta = 0$)",
        )

    # Clean gray reference slopes O(N^-1) and O(N^-2)
    n_ref1 = np.array([3.2e5, 3.2e6])
    if rows_fmm:
        y_anchor = float(rows_fmm[-1]["myr_day"])
        n_anchor = float(rows_fmm[-1]["N"])
        ax.loglog(n_ref1, 2.2 * y_anchor * (n_ref1 / n_anchor) ** (-1.0), ":", color="0.35", lw=1.4)
        ax.text(
            1.35e6,
            2.55 * y_anchor * (1.35e6 / n_anchor) ** (-1.0),
            r"$\propto N^{-1}$",
            fontsize=10.5,
            color="0.30",
        )

    ax.set_xlim(7.0e3, 4.8e6)
    ax.set_ylim(0.15, 2.8e4)
    ax.set_xlabel(r"Particle count $N$ ($f_{\mathrm{bin}} = 10\%$)")
    ax.set_ylabel(r"Throughput [$\mathrm{Myr\,day^{-1}}$]")
    decorate(ax)
    panel_tag(ax, "a")
    legend(ax, loc="upper right", fontsize=10.8)

    # =========================================================================
    # Panel (b): Multi-GPU Strong Scaling S(N_GPU) across 1, 2, 4, 8 A100 GPUs
    # =========================================================================
    ax = axes[1]

    def count_sc(n_t: int, m_name: str) -> int:
        return sum(
            1 for r in scale if r["N"] == n_t and r["mode"] == m_name and r.get("step_s", 0) > 0
        )

    fmm_1m_sc = max(
        ("rumi_fmm_prod", "rumi_fmm_pure", "rumi_fmm_all", "rumi_d0slow"),
        key=lambda m: (count_sc(1000000, m) >= 2, count_sc(1000000, m)),
    )
    fmm_100k_sc = max(
        ("rumi_fmm_pure", "rumi_d0slow", "rumi_fmm_all"),
        key=lambda m: (count_sc(100000, m) >= 2, count_sc(100000, m)),
    )

    sc_styles = [
        (1000000, "rumi_n2", "o-", "#1f77b4", r"$N = 10^6$, Pure $N^2$"),
        (1000000, fmm_1m_sc, "s-", "#2ca02c", r"$N = 10^6$, $\mathrm{FMM} + N^2$"),
        (100000, "rumi_n2", "^--", "#ff7f0e", r"$N = 10^5$, Pure $N^2$"),
        (100000, fmm_100k_sc, "D:", "#d62728", r"$N = 10^5$, $\mathrm{FMM}(12,6)$"),
    ]
    max_g = 4
    for n_t, mode, fmt, col, lab in sc_styles:
        rows = [r for r in scale if r["N"] == n_t and r["mode"] == mode and r.get("step_s", 0) > 0]
        rows.sort(key=lambda x: x["gpus"])
        if len(rows) < 2:
            continue
        gg = np.array([r["gpus"] for r in rows], dtype=float)
        t1 = float(rows[0]["step_s"]) * float(rows[0]["gpus"])
        spdup = t1 / np.array([r["step_s"] for r in rows], dtype=float)
        max_g = max(max_g, int(np.max(gg)))
        mfc = "none" if ":" in fmt else col
        ax.plot(gg, spdup, fmt, color=col, lw=1.9, ms=5.8, mfc=mfc, mew=1.4, label=lab)

    g_id = np.array([1.0, float(max_g)])
    ax.plot(g_id, g_id, ":", color="0.35", lw=1.4, label="Ideal linear")
    ax.set_xlim(0.65, max_g + 0.55)
    ax.set_ylim(0.5, max_g * 1.18)
    ax.set_xticks([1, 2, 4, 8] if max_g >= 8 else [1, 2, 4])
    ax.set_xlabel("Number of A100 GPUs")
    ax.set_ylabel(r"Strong-scaling speedup $S(N_{\mathrm{GPU}})$")
    decorate(ax)
    panel_tag(ax, "b")
    legend(ax, loc="upper left", bbox_to_anchor=(0.03, 0.88), fontsize=10.5)

    # =========================================================================
    # Panel (c): Continuous Per-Kernel Wall Time [s / step] vs N (4x A100, NO BAR CHART!)
    # =========================================================================
    ax = axes[2]
    # Direct N^2 force+grad curve from Pure N^2 ladder
    n2_pts = [r for r in rows_n2 if r.get("kernels_s", {}).get("force_grad_s", 0) > 0]
    # FMM force+grad curve from pure-FMM or FMM+N^2 ladder (N >= 10^5 where FMM executes)
    fmm_k_mode = (
        "rumi_fmm_pure"
        if any(r["mode"] == "rumi_fmm_pure" and r["gpus"] == 4 for r in ladder)
        else fmm_4g_mode
    )
    fmm_pts = [
        r
        for r in get_rows(fmm_k_mode, 4, min_n=32000, max_n=3500000)
        if r.get("kernels_s", {}).get("force_grad_s", 0) > 0
    ]
    # Use hybrid production ladder (N2 below 320k, FMM+N2 >= 320k) for PointTree+TidalTree & Subsystems across 10k..3.2M
    prod_map = {r["N"]: r for r in n2_pts}
    for r in get_rows(fmm_4g_mode, 4, min_n=320000, max_n=3500000):
        if r.get("kernels_s", {}).get("dt_tree_s", 0) > 0:
            prod_map[r["N"]] = r
    prod_pts = [prod_map[k] for k in sorted(prod_map)]

    if n2_pts:
        ax.loglog(
            [r["N"] for r in n2_pts],
            [r["kernels_s"]["force_grad_s"] for r in n2_pts],
            "o-",
            color="#1f77b4",
            lw=1.9,
            ms=5.6,
            label=r"Direct $N^2$ ($\mathrm{Force} + \mathrm{Grad}$)",
        )
    if fmm_pts:
        ax.loglog(
            [r["N"] for r in fmm_pts],
            [r["kernels_s"]["force_grad_s"] for r in fmm_pts],
            "s-",
            color="#2ca02c",
            lw=1.9,
            ms=5.6,
            label=r"$\mathrm{FMM}(12,6)$ ($\mathrm{P2P} + \mathrm{M2L} + \mathrm{jerk}$)",
        )
    if prod_pts:
        ax.loglog(
            [r["N"] for r in prod_pts],
            [r["kernels_s"]["dt_tree_s"] for r in prod_pts],
            "^--",
            color="#ff7f0e",
            lw=1.8,
            ms=5.8,
            label=r"$\mathrm{PointTree} + \mathrm{TidalTree}$",
        )
        ax.loglog(
            [r["N"] for r in prod_pts],
            [max(r["kernels_s"]["subsys_s"], 1e-4) for r in prod_pts],
            "D:",
            color="#d62728",
            lw=1.8,
            ms=5.4,
            mfc="none",
            mew=1.4,
            label="Subsystems",
        )

    # Reference O(N^2) and O(N) slopes placed cleanly without overlapping data curves
    if n2_pts:
        nr2 = np.array([1.0e5, 2.0e6])
        ya2 = float(n2_pts[-1]["kernels_s"]["force_grad_s"])
        na2 = float(n2_pts[-1]["N"])
        ax.loglog(nr2, 2.2 * ya2 * (nr2 / na2) ** 2.0, ":", color="0.35", lw=1.4)
        ax.text(
            5.8e5,
            2.75 * ya2 * (5.8e5 / na2) ** 2.0,
            r"$\propto N^2$",
            fontsize=10.5,
            color="0.30",
            ha="right",
            va="bottom",
        )
    if prod_pts:
        nr1 = np.array([1.0e5, 3.2e6])
        ys1 = float(prod_pts[-1]["kernels_s"]["subsys_s"])
        ns1 = float(prod_pts[-1]["N"])
        ax.loglog(nr1, 0.55 * ys1 * (nr1 / ns1) ** 1.0, ":", color="0.35", lw=1.4)
        ax.text(
            1.4e6,
            0.36 * ys1 * (1.4e6 / ns1) ** 1.0,
            r"$\propto N$",
            fontsize=10.5,
            color="0.30",
            ha="left",
            va="top",
        )

    ax.set_xlim(7.0e3, 4.8e6)
    ax.set_ylim(4.0e-4, 4.5e2)
    ax.set_xlabel(r"Particle count $N$ ($f_{\mathrm{bin}} = 10\%$)")
    ax.set_ylabel(r"Kernel wall time [$\mathrm{s\,step^{-1}}$]")
    decorate(ax)
    panel_tag(ax, "c")
    legend(ax, loc="upper left", bbox_to_anchor=(0.03, 0.89), fontsize=10.3)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig4_speed_scaling_memory.{ext}", dpi=220)
    plt.close(fig)
    print(f"Wrote {out_dir}/fig4_speed_scaling_memory.{{pdf,png}}")


if __name__ == "__main__":
    bj = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("/ptmp/uli/rumi-paper-out/sim_bench/raven_bench.json")
    )
    od = Path(sys.argv[2]) if len(sys.argv) > 2 else (REPO / "code_paper_figs")
    plot_all(bj, od)
