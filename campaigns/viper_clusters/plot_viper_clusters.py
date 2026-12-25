#!/usr/bin/env python3
"""Post-processing summary plot for Viper MI300A collisional star-cluster runs.

Uses scripts/figstyle.py verbatim:
- FIGSIZE = (6.4, 4.8) per panel -> (3 * 6.4, 4.8) for the 1x3 summary figure.
- Zero plot titles, zero 'Figure N' captions, frameless legends.
- Pixel-bbox assert_no_overlaps verification across all axes, twin axes, curves,
  markers, collections, and panel tags.

Panels in cluster_evolution_summary.png:
  (a) Lagrange radii (1%, 10%, 50%, 90%) & Casertano-Hut core radius / collapse
  (b) Cumulative stellar collisions, TDEs & relativistic BH mergers + max
      remnant mass growth from merger_tree.dat / gw_events.dat / run.log
  (c) 7-channel booked energy ledger |dE/E0|, |dL/L0| & active physical sinks
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from figstyle import FIGSIZE, apply_style, decorate, legend  # noqa: E402

try:
    import h5py  # type: ignore
except ImportError:
    h5py = None

TIME_UNIT_MYR = 0.977792

CHANNEL_LABELS = {
    "E_gw": r"$|E_{\mathrm{GW}}/E_0|$",
    "E_merge": r"$|E_{\mathrm{merge}}/E_0|$",
    "E_escape": r"$|E_{\mathrm{esc}}/E_0|$",
    "E_sse": r"$|E_{\mathrm{SSE}}/E_0|$",
    "E_pn": r"$|E_{\mathrm{PN}}/E_0|$",
    "E_sd": r"$|E_{\mathrm{SD}}/E_0|$",
    "E_tidal": r"$|E_{\mathrm{tidal}}/E_0|$",
}


def panel_tag(ax, letter: str, x: float = 0.035, y: float = 0.955):
    txt = ax.text(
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
    txt._is_panel_tag = True  # type: ignore[attr-defined]
    return txt


def assert_no_overlaps(fig, name: str) -> None:
    """Strict pixel-bbox gate: zero overlaps of legends with lines, markers, collections, or panel tags."""
    fig.canvas.draw()
    bad: list[str] = []
    for idx, ax in enumerate(fig.axes):
        if ax.get_title():
            bad.append(f"ax[{idx}] has forbidden title '{ax.get_title()}'")
        leg = ax.get_legend()
        if not leg:
            continue
        if leg.get_frame_on():
            bad.append(f"ax[{idx}] legend frame must be off")
        box = leg.get_window_extent()
        for ax2 in fig.axes:
            if not ax2.get_window_extent().overlaps(box):
                continue
            for ln in ax2.get_lines():
                if not ln.get_visible():
                    continue
                xy = ln.get_transform().transform(
                    np.ma.filled(np.ma.array(ln.get_xydata(), dtype=float), np.nan)
                )
                xy = xy[np.isfinite(xy).all(axis=1)]
                if len(xy) == 0:
                    continue
                if ln.get_linestyle() not in ("None", "none", "", None) and len(xy) > 1:
                    if MplPath(xy).intersects_bbox(box, filled=False):
                        bad.append(f"ax[{idx}] legend overlaps line '{ln.get_label()}'")
                if ln.get_marker() not in (None, "None", "none", "", " "):
                    if any(box.contains(px, py) for px, py in xy):
                        bad.append(f"ax[{idx}] legend overlaps marker '{ln.get_label()}'")
            for col in ax2.collections:
                if not col.get_visible():
                    continue
                offs = col.get_offsets()
                if len(offs):
                    pts = col.get_offset_transform().transform(np.asarray(offs, dtype=float))
                    if any(box.contains(px, py) for px, py in pts):
                        bad.append(f"ax[{idx}] legend overlaps scatter '{col.get_label()}'")
            for txt in ax2.texts:
                if getattr(txt, "_is_panel_tag", False):
                    if txt.get_window_extent().overlaps(box):
                        bad.append(f"ax[{idx}] legend overlaps panel tag '{txt.get_text()}'")
    if fig._suptitle is not None:
        bad.append("figure has forbidden suptitle")
    # Also verify no axis labels overlap across adjacent panels / twin axes
    label_boxes = []
    for idx, ax in enumerate(fig.axes):
        for kind, lbl_artist in (("xlabel", ax.xaxis.label), ("ylabel", ax.yaxis.label)):
            if lbl_artist.get_visible() and lbl_artist.get_text().strip():
                b_lbl = lbl_artist.get_window_extent()
                for prev_idx, prev_kind, prev_b in label_boxes:
                    if b_lbl.overlaps(prev_b):
                        bad.append(f"ax[{idx}].{kind} overlaps ax[{prev_idx}].{prev_kind}")
                label_boxes.append((idx, kind, b_lbl))
    if bad:
        raise RuntimeError(f"{name}: style/overlap gate failed: {bad}")


def find_log_file(run_dir: Path, explicit_log: Path | None) -> Path | None:
    if explicit_log and explicit_log.is_file():
        return explicit_log
    for cand in ("run.log", "stdout.log", "out.log"):
        p = run_dir / cand
        if p.is_file():
            return p
    outs = sorted(run_dir.glob("*.out"))
    return outs[-1] if outs else None


def parse_cluster_diag(run_dir: Path) -> dict[str, np.ndarray]:
    """Read cluster_diag.dat (or fall back to HDF5 snapshot Headers if h5py is installed)."""
    diag_path = run_dir / "cluster_diag.dat"
    if diag_path.is_file():
        rows = []
        for line in diag_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            vals = [float(x) for x in s.split()]
            if len(vals) >= 16:
                rows.append(vals[:19] if len(vals) >= 19 else vals + [0.0] * (19 - len(vals)))
        if rows:
            arr = np.asarray(rows, dtype=float)
            # Deduplicate steps on restart if needed (keep latest entry per step)
            _, uniq_idx = np.unique(arr[:, 0], return_index=True)
            arr = arr[np.sort(uniq_idx)]
            return {
                "step": arr[:, 0],
                "t_myr": arr[:, 1],
                "r_core": arr[:, 6],
                "r_01": arr[:, 9],
                "r_10": arr[:, 11],
                "r_50": arr[:, 13],
                "r_90": arr[:, 15],
            }

    if h5py is not None:
        snaps = sorted(run_dir.glob("snapshots/snapdir_*/snapshot_*.0.hdf5")) or sorted(
            run_dir.glob("snapdir_*/snapshot_*.0.hdf5")
        )
        rows = []
        for sp in snaps:
            with h5py.File(sp, "r") as f:
                hdr = f["Header"].attrs
                if "Cluster_LagrangianRadii_pc" in hdr:
                    rlag = np.asarray(hdr["Cluster_LagrangianRadii_pc"], dtype=float)
                    rows.append(
                        (
                            float(hdr.get("Step", 0)),
                            float(hdr.get("Time_Myr", 0.0)),
                            float(hdr.get("Cluster_CoreRadius_pc", np.nan)),
                            rlag[0],
                            rlag[2],
                            rlag[4],
                            rlag[6],
                        )
                    )
        if rows:
            arr = np.asarray(rows, dtype=float)
            return {
                "step": arr[:, 0],
                "t_myr": arr[:, 1],
                "r_core": arr[:, 2],
                "r_01": arr[:, 3],
                "r_10": arr[:, 4],
                "r_50": arr[:, 5],
                "r_90": arr[:, 6],
            }

    return {}


def parse_events_and_masses(
    run_dir: Path, log_text: str
) -> tuple[list[tuple[float, str, float]], float]:
    """Return sorted (t_myr, type_str, m_rem) events and initial maximum object mass M0_max."""
    m0_max = 1.0
    for pat in (
        r"ADD_IMBH:\s+injected\s+([0-9.eE+-]+)\+([0-9.eE+-]+)\s+M_sun",
        r"BH masses:\s+[0-9.eE+-]+\s*-\s*([0-9.eE+-]+)\s+M_sun",
        r"Mass range:\s+[0-9.eE+-]+\s*-\s*([0-9.eE+-]+)\s+M_sun",
        r"Equal mass:\s+([0-9.eE+-]+)\s+M_sun",
    ):
        for m in re.finditer(pat, log_text):
            vals = [float(g) for g in m.groups()]
            m0_max = max(m0_max, max(vals))

    events: list[tuple[float, str, float]] = []
    seen_keys: set[tuple[int, int, int]] = set()

    mt_path = run_dir / "merger_tree.dat"
    if mt_path.is_file():
        for line in mt_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cols = s.split()
            if len(cols) >= 10:
                t_myr = float(cols[2])
                mtype = cols[3]
                p1, p2 = int(cols[4]), int(cols[5])
                m1, m2, m_rem = float(cols[7]), float(cols[8]), float(cols[9])
                m0_max = max(m0_max, m1, m2)
                key = (min(p1, p2), max(p1, p2), int(round(t_myr * 1e9)))
                seen_keys.add(key)
                events.append((t_myr, mtype, m_rem))

    gw_path = run_dir / "gw_events.dat"
    if gw_path.is_file():
        for line in gw_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cols = s.split()
            if len(cols) >= 28 and cols[1] == "MERGER":
                t_myr = float(cols[2])
                mtype = cols[4]
                p1, p2 = int(cols[6]), int(cols[7])
                m1, m2, m_rem = float(cols[10]), float(cols[11]), float(cols[27])
                m0_max = max(m0_max, m1, m2)
                key = (min(p1, p2), max(p1, p2), int(round(t_myr * 1e9)))
                if key not in seen_keys:
                    seen_keys.add(key)
                    events.append((t_myr, mtype, m_rem))

    if not events and log_text:
        # Fallback if run is still active and merger_tree.dat has not been flushed yet
        pat = (
            r"\[MERGER #\d+\]\s+(\S+)\s+pid=(\d+)\+(\d+)\s+->\s+rem=\d+,\s+"
            r"m_rem=([0-9.eE+-]+),.*t=([0-9.eE+-]+)\s+Myr"
        )
        for mtype, p1s, p2s, mrems, ts in re.findall(pat, log_text):
            p1, p2 = int(p1s), int(p2s)
            t_myr, m_rem = float(ts), float(mrems)
            key = (min(p1, p2), max(p1, p2), int(round(t_myr * 1e9)))
            if key not in seen_keys:
                seen_keys.add(key)
                events.append((t_myr, mtype, m_rem))

    events.sort(key=lambda x: x[0])
    return events, m0_max


def parse_conservation_and_ledger(run_dir: Path, log_text: str) -> dict:
    """Extract booked |dE/E0|, |dL/L0| and 7-channel energy ledger time series."""
    by_step: dict[int, tuple[float, float, float]] = {}
    sdar_by_step: dict[int, float] = {}
    eattr_by_step: dict[int, dict[str, float]] = {}
    tidal_by_step: dict[int, float] = {}
    final_books_abs: dict[str, float] = {}

    for line in log_text.splitlines():
        cols = line.split()
        if len(cols) >= 8 and cols[0] == "L0":
            try:
                step = int(cols[7])
                t_myr = float(cols[6])
                de = abs(float(cols[3]))
                dl = abs(float(cols[5]))
                by_step[step] = (t_myr, de, dl)
            except ValueError:
                pass
        elif line.startswith("SDAR step "):
            m = re.match(r"SDAR step (\d+) E_sd/E0 ([0-9.eE+-]+)", line)
            if m:
                sdar_by_step[int(m.group(1))] = abs(float(m.group(2)))
        elif line.startswith("EATTR step "):
            m = re.search(
                r"EATTR step (\d+).*books:\s+gw\s+([0-9.eE+-]+)\s+pn\s+([0-9.eE+-]+)\s+"
                r"merge\s+([0-9.eE+-]+)\s+esc\s+([0-9.eE+-]+)",
                line,
            )
            if m:
                eattr_by_step[int(m.group(1))] = {
                    "E_gw": abs(float(m.group(2))),
                    "E_pn": abs(float(m.group(3))),
                    "E_merge": abs(float(m.group(4))),
                    "E_escape": abs(float(m.group(5))),
                }
        elif line.startswith("TIDAL step "):
            m = re.search(r"TIDAL step (\d+).*E_tidal\s+([0-9.eE+-]+)", line)
            if m:
                tidal_by_step[int(m.group(1))] = abs(float(m.group(2)))

    for key_log, ch_name in (
        ("E_gw", "E_gw"),
        ("E_merge", "E_merge"),
        ("E_esc", "E_escape"),
        ("E_sd", "E_sd"),
        ("E_sse", "E_sse"),
    ):
        m_all = re.findall(rf"^{key_log}\s*=\s*([0-9.eE+-]+)", log_text, re.M)
        if m_all:
            final_books_abs[ch_name] = abs(float(m_all[-1]))

    # Estimate |E0| if needed to normalise raw E_* values when h5py is absent
    e0_abs = None
    if "E_sd" in final_books_abs and sdar_by_step:
        last_s = max(sdar_by_step)
        if sdar_by_step[last_s] > 0:
            e0_abs = final_books_abs["E_sd"] / sdar_by_step[last_s]
    if e0_abs is None:
        for ch_k in ("E_merge", "E_gw", "E_escape"):
            if ch_k in final_books_abs and eattr_by_step:
                last_s = max(eattr_by_step)
                rel_v = eattr_by_step[last_s].get(ch_k, 0.0)
                if rel_v > 0:
                    e0_abs = final_books_abs[ch_k] / rel_v
                    break

    steps = sorted(by_step)
    t_l0 = np.array([by_step[s][0] for s in steps], dtype=float) if steps else np.zeros(0)
    de_l0 = np.array([by_step[s][1] for s in steps], dtype=float) if steps else np.zeros(0)
    dl_l0 = np.array([by_step[s][2] for s in steps], dtype=float) if steps else np.zeros(0)

    channels_t: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # Prefer exact 7-channel snapshot Header series when h5py + HDF5 snapshots exist
    if h5py is not None:
        snaps = sorted(run_dir.glob("snapshots/snapdir_*/snapshot_*.0.hdf5")) or sorted(
            run_dir.glob("snapdir_*/snapshot_*.0.hdf5")
        )
        if snaps:
            ts_h5 = []
            de_h5 = []
            ch_lists = {k: [] for k in CHANNEL_LABELS}
            for sp in snaps:
                with h5py.File(sp, "r") as f:
                    hdr = f["Header"].attrs
                    e0 = abs(float(hdr.get("E_total_initial", 1.0))) or 1.0
                    ts_h5.append(float(hdr.get("Time_Myr", 0.0)))
                    de_h5.append(abs(float(hdr.get("dE_rel", 0.0))))
                    for k in CHANNEL_LABELS:
                        ch_lists[k].append(abs(float(hdr.get(k, 0.0))) / e0)
            t_arr = np.asarray(ts_h5, dtype=float)
            if len(t_l0) == 0:
                t_l0 = t_arr
                de_l0 = np.asarray(de_h5, dtype=float)
            for k, vals in ch_lists.items():
                arr = np.asarray(vals, dtype=float)
                if np.any(arr > 0):
                    channels_t[k] = (t_arr, arr)

    # Otherwise build time-resolved ledger channels from run.log (SDAR, EATTR, TIDAL, RESULTS)
    if not channels_t and steps:
        if sdar_by_step:
            st_s = [s for s in steps if s in sdar_by_step]
            if st_s:
                arr = np.array([sdar_by_step[s] for s in st_s], dtype=float)
                if np.any(arr > 0):
                    channels_t["E_sd"] = (np.array([by_step[s][0] for s in st_s]), arr)
        if eattr_by_step:
            st_e = [s for s in steps if s in eattr_by_step]
            if st_e:
                t_e = np.array([by_step[s][0] for s in st_e], dtype=float)
                for k in ("E_gw", "E_pn", "E_merge", "E_escape"):
                    arr = np.array([eattr_by_step[s][k] for s in st_e], dtype=float)
                    if np.any(arr > 0):
                        channels_t[k] = (t_e, arr)
        if tidal_by_step and e0_abs and e0_abs > 0:
            st_t = [s for s in steps if s in tidal_by_step]
            if st_t:
                arr = np.array([tidal_by_step[s] / e0_abs for s in st_t], dtype=float)
                if np.any(arr > 0):
                    channels_t["E_tidal"] = (np.array([by_step[s][0] for s in st_t]), arr)
        if "E_sse" in final_books_abs and e0_abs and e0_abs > 0 and len(t_l0) >= 1:
            sse_rel = final_books_abs["E_sse"] / e0_abs
            if sse_rel > 0:
                channels_t["E_sse"] = (np.array([t_l0[-1]]), np.array([sse_rel]))

    return {
        "t_myr": t_l0,
        "dE_rel": de_l0,
        "dL_rel": dl_l0,
        "channels": channels_t,
    }


def make_summary_figure(run_dir: Path, out_path: Path, explicit_log: Path | None = None) -> Path:
    apply_style()

    log_path = find_log_file(run_dir, explicit_log)
    log_text = log_path.read_text(errors="replace") if log_path else ""

    cdiag = parse_cluster_diag(run_dir)
    events, m0_max = parse_events_and_masses(run_dir, log_text)
    cons = parse_conservation_and_ledger(run_dir, log_text)

    if not cdiag and len(cons["t_myr"]) == 0:
        raise RuntimeError(
            f"No RUMI++ diagnostics found in {run_dir} "
            "(expected cluster_diag.dat, run.log, or HDF5 snapshots)."
        )

    # Determine common simulation time span
    t_candidates = [0.0]
    if cdiag:
        t_candidates.append(float(np.max(cdiag["t_myr"])))
    if len(cons["t_myr"]):
        t_candidates.append(float(np.max(cons["t_myr"])))
    if events:
        t_candidates.append(max(ev[0] for ev in events))
    t_end = max(max(t_candidates), 1e-6)

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(3.0 * FIGSIZE[0], FIGSIZE[1]), constrained_layout=False
    )
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.145, top=0.955, wspace=0.43)
    for ax_x in (ax_a, ax_b, ax_c):
        ax_x.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))

    # -----------------------------------------------------------------------
    # Panel (a): Lagrange radii (1%, 10%, 50%, 90%) & core collapse
    # -----------------------------------------------------------------------
    decorate(ax_a)
    if cdiag:
        t_a = cdiag["t_myr"]
        palette_a = [
            ("r_90", r"$r_{90\%}$", "#1b6ca8", "-"),
            ("r_50", r"$r_{50\%}$", "#2a9d8f", "-"),
            ("r_10", r"$r_{10\%}$", "#e76f51", "-"),
            ("r_01", r"$r_{1\%}$", "#9b2226", "-"),
            ("r_core", r"$r_{\mathrm{c}}$", "#222222", "--"),
        ]
        pos_vals = []
        for key, lbl, col, ls in palette_a:
            y = np.asarray(cdiag[key], dtype=float)
            mask = np.isfinite(y) & (y > 0.0)
            if np.any(mask):
                ax_a.plot(t_a[mask], y[mask], color=col, ls=ls, lw=1.8, label=lbl)
                pos_vals.append(y[mask])

        # Mark core-collapse / minimum core radius epoch if resolved
        rc_arr = np.asarray(cdiag["r_core"], dtype=float)
        valid_rc = np.where(np.isfinite(rc_arr) & (rc_arr > 0.0))[0]
        if len(valid_rc) >= 3:
            i_min = valid_rc[int(np.argmin(rc_arr[valid_rc]))]
            if i_min > valid_rc[0] and rc_arr[i_min] < 0.90 * rc_arr[valid_rc[0]]:
                ax_a.plot(
                    [t_a[i_min]],
                    [rc_arr[i_min]],
                    marker="v",
                    ms=6.5,
                    ls="None",
                    color="#222222",
                    label=r"$t_{\mathrm{cc}}$",
                    zorder=5,
                )

        if pos_vals:
            all_r = np.concatenate(pos_vals)
            ymin_a = max(np.min(all_r) * 0.55, 1e-6)
            ymax_a = np.max(all_r)
            span_dec = max(np.log10(ymax_a / ymin_a), 1.0)
            ax_a.set_yscale("log")
            # Reserve top 32% of log-space exclusively for panel tag + 2-col legend
            ax_a.set_ylim(ymin_a, ymax_a * (10.0 ** (0.58 * span_dec)))

    ax_a.set_xlim(0.0, t_end * 1.02)
    ax_a.set_xlabel("Time [Myr]")
    ax_a.set_ylabel("Radius [pc]")
    panel_tag(ax_a, "a")
    legend(ax_a, loc="upper right", ncol=2, fontsize=11, columnspacing=0.9, handlelength=1.5)

    # -----------------------------------------------------------------------
    # Panel (b): Cumulative collisions, TDEs, BH mergers + remnant mass growth
    # -----------------------------------------------------------------------
    decorate(ax_b)
    ax_b_r = ax_b.twinx()
    ax_b_r.tick_params(
        which="both", direction="in", right=True, left=False, top=False, bottom=False
    )
    ax_b_r.minorticks_on()
    ax_b_r.grid(False)

    def cum_step(ev_times: list[float]) -> tuple[np.ndarray, np.ndarray]:
        xs = [0.0]
        ys = [0.0]
        c = 0.0
        for te in ev_times:
            xs.extend([te, te])
            ys.extend([c, c + 1.0])
            c += 1.0
        xs.append(t_end)
        ys.append(c)
        return np.asarray(xs), np.asarray(ys)

    t_coll = [t for t, tp, _ in events if tp == "STELLAR"]
    t_tde = [t for t, tp, _ in events if tp == "TDE"]
    t_bh = [t for t, tp, _ in events if tp in ("GW_COAL", "ISCO")]

    x_c, y_c = cum_step(t_coll)
    x_t, y_t = cum_step(t_tde)
    x_g, y_g = cum_step(t_bh)

    ln1 = ax_b.plot(x_c, y_c, color="#2a9d8f", ls="-", lw=1.8, label="Collisions")
    ln2 = ax_b.plot(x_t, y_t, color="#e9c46a", ls="-.", lw=1.9, label="TDEs")
    ln3 = ax_b.plot(x_g, y_g, color="#9b2226", ls="-", lw=1.9, label="BH mergers")

    # Maximum remnant / heavy-object mass growth trajectory
    mx_t = [0.0]
    mx_m = [m0_max]
    cur_m = m0_max
    for te, _, m_rem in events:
        if np.isfinite(m_rem) and m_rem > cur_m:
            mx_t.extend([te, te])
            mx_m.extend([cur_m, m_rem])
            cur_m = m_rem
    mx_t.append(t_end)
    mx_m.append(cur_m)
    ln4 = ax_b_r.plot(mx_t, mx_m, color="#1d3557", ls="--", lw=1.8, label=r"$M_{\mathrm{max}}$")

    # Disjoint vertical bands guarantee zero curve-curve & zero legend-curve overlap:
    #   - Cumulative counts occupy y_frac in [0.03, 0.48]
    #   - M_max(t) occupies y_frac in [0.54, 0.70]
    #   - Panel tag (b) and 2-col legend occupy y_frac in [0.74, 0.98]
    max_cnt = max(1.0, float(max(y_c[-1], y_t[-1], y_g[-1])))
    ax_b.set_ylim(-0.04 * max_cnt, max_cnt / 0.46)

    dm = max(cur_m - m0_max, 0.08 * max(m0_max, 1.0))
    # Map m0_max -> y_frac = 0.55 and (m0_max + dm) -> y_frac = 0.69
    span_m = dm / (0.69 - 0.55)
    y0_m = m0_max - 0.55 * span_m
    ax_b_r.set_ylim(y0_m, y0_m + span_m)

    ax_b.set_xlim(0.0, t_end * 1.02)
    ax_b.set_xlabel("Time [Myr]")
    ax_b.set_ylabel("Cumulative events")
    ax_b_r.set_ylabel(r"$M_{\mathrm{max}}\ [M_\odot]$")
    panel_tag(ax_b, "b")

    handles_b = ln1 + ln2 + ln3 + ln4
    labels_b = [h.get_label() for h in handles_b]
    ax_b.legend(
        handles_b,
        labels_b,
        frameon=False,
        loc="upper right",
        ncol=2,
        fontsize=11,
        columnspacing=0.8,
        handlelength=1.5,
    )

    # -----------------------------------------------------------------------
    # Panel (c): 7-channel booked energy ledger |dE/E0| & |dL/L0|
    # -----------------------------------------------------------------------
    decorate(ax_c)
    floor_val = 1e-16
    plotted_vals = []

    t_c = cons["t_myr"]
    if len(t_c):
        de = np.maximum(cons["dE_rel"], floor_val)
        dl = np.maximum(cons["dL_rel"], floor_val)
        ax_c.plot(t_c, de, color="#1d3557", ls="-", lw=1.9, label=r"$|\Delta E/E_0|$")
        ax_c.plot(t_c, dl, color="#e76f51", ls="-", lw=1.7, label=r"$|\Delta L/L_0|$")
        plotted_vals.extend([de, dl])

    ch_styles = {
        "E_gw": ("#9b2226", "--"),
        "E_merge": ("#6a4c93", "-."),
        "E_escape": ("#2a9d8f", ":"),
        "E_sse": ("#bc6c25", "--"),
        "E_pn": ("#457b9d", "-."),
        "E_sd": ("#588157", ":"),
        "E_tidal": ("#b56576", "--"),
    }
    # Show up to 4 largest active booked ledger channels so the legend stays uncluttered
    ranked_ch = sorted(
        cons["channels"].items(),
        key=lambda kv: float(np.max(kv[1][1])) if len(kv[1][1]) else 0.0,
        reverse=True,
    )[:4]
    for ch_key, (tc_ch, y_ch) in ranked_ch:
        mask = np.isfinite(y_ch) & (y_ch > 0.0)
        if not np.any(mask):
            continue
        col, ls = ch_styles.get(ch_key, ("#555555", "--"))
        lbl = CHANNEL_LABELS[ch_key]
        if np.sum(mask) == 1:
            ax_c.plot(tc_ch[mask], y_ch[mask], color=col, marker="o", ms=5.0, ls="None", label=lbl)
        else:
            ax_c.plot(tc_ch[mask], y_ch[mask], color=col, ls=ls, lw=1.5, label=lbl)
        plotted_vals.append(y_ch[mask])

    ax_c.set_yscale("log")
    if plotted_vals:
        all_v = np.concatenate(plotted_vals)
        ymin_c = max(float(np.min(all_v)) * 0.35, 1e-17)
        ymax_c = max(float(np.max(all_v)), ymin_c * 100.0)
        span_c = max(np.log10(ymax_c / ymin_c), 2.0)
        # Reserve top 34% of log-space exclusively for panel tag + 2-col legend
        ax_c.set_ylim(ymin_c, ymax_c * (10.0 ** (0.62 * span_c)))

    ax_c.set_xlim(0.0, t_end * 1.02)
    ax_c.set_xlabel("Time [Myr]")
    ax_c.set_ylabel("Relative error / ledger fraction")
    panel_tag(ax_c, "c")
    legend(ax_c, loc="upper right", ncol=2, fontsize=10.5, columnspacing=0.8, handlelength=1.5)

    # Mandatory automated overlap & style gate before saving
    assert_no_overlaps(fig, out_path.name)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot Viper MI300A star-cluster summary figure.")
    ap.add_argument(
        "run_dir",
        nargs="?",
        default=".",
        help="Run directory containing cluster_diag.dat / run.log",
    )
    ap.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output PNG path (default: <run_dir>/cluster_evolution_summary.png)",
    )
    ap.add_argument("--log", default=None, help="Explicit stdout log path if not <run_dir>/run.log")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out_path = (
        Path(args.output).resolve() if args.output else (run_dir / "cluster_evolution_summary.png")
    )
    log_path = Path(args.log).resolve() if args.log else None

    saved = make_summary_figure(run_dir, out_path, log_path)
    print(f"Saved {saved} (assert_no_overlaps: PASS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
