#!/usr/bin/env python3
"""Parse all Raven `SIM-BENCH-N` and `SIM-SCALE` logs in `/ptmp/uli/rumi-paper-out/sim_bench/logs`
into `raven_bench.json` + Markdown summary tables, then invoke `plot_fig4_benchmarks.py`.
"""

import json
import re
import sys
from pathlib import Path
import numpy as np


def parse_rumi_log(log_p: Path):
    txt = log_p.read_text(errors="replace")
    step_pairs = [(int(a), float(b)) for a, b in re.findall(r"Step (\d+):\s*([0-9.]+)s", txt)]
    if not step_pairs:
        return None
    later = [dt for s, dt in step_pairs if s >= 2]
    step_s = float(np.median(later)) if later else float(step_pairs[-1][1])
    myr_day = (
        86.4 / step_s if step_s > 0 else 0.0
    )  # DT_MAX_MYR = 1e-3 Myr -> 86400 * 1e-3 / step_s = 86.4 / step_s

    de_m = re.findall(r"[mM]ax \|dE/E0\|\s*[=:]\s*([0-9.eE+-]+)", txt)
    if not de_m:
        de_m = re.findall(r"L0\s+\S+\s+\d+\s+([0-9.eE+-]+)", txt)
    dl_m = re.findall(r"\|dL/L0\|\s*[=:]\s*([0-9.eE+-]+)", txt)
    if not dl_m:
        dl_m = re.findall(r"L0\s+\S+\s+\d+\s+\S+\s+\S+\s+([0-9.eE+-]+)", txt)
    de = float(de_m[-1]) if de_m else 0.0
    dl = float(dl_m[-1]) if dl_m else 0.0

    vrf = log_p.with_suffix(".vram")
    vram_mib = 0
    if vrf.exists():
        vals = [
            int(x.strip())
            for x in vrf.read_text().splitlines()
            if x.strip().isdigit() and int(x.strip()) <= 81920
        ]
        if vals:
            vram_mib = max(vals)

    # Parse steady-state per-kernel seconds/step from last `--- Performance (K steps, R ranks)` block
    k_sec = {}
    perf_blocks = re.split(r"--- Performance \((\d+) steps,", txt)
    if len(perf_blocks) >= 3:
        blk = perf_blocks[-1]
        comp = {}
        for line in blk.splitlines():
            if "--------------------------------------------------------------------" in line:
                break
            m = re.match(
                r"^\s*([A-Za-z0-9_ ()/-]+?)\s{2,}([0-9.]+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)%", line
            )
            if m:
                sec_col = float(m.group(2))
                calls_col = int(m.group(3))
                avg_ms_col = float(m.group(4))
                # Calls * Avg[ms] * 1e-3 gives sub-ms precision when Time[s] rounds to 0.000!
                exact_s = (
                    (calls_col * avg_ms_col * 1.0e-3)
                    if (sec_col == 0.0 and calls_col > 0)
                    else sec_col
                )
                comp[m.group(1).strip()] = exact_s
        force_tot = (
            comp.get("N-body force (self)", 0.0)
            + comp.get("Gradient (self)", 0.0)
            + comp.get("N-body force (cross)", 0.0)
            + comp.get("Gradient (cross)", 0.0)
        )
        dt_tree_s = (
            comp.get("Adaptive timestep", 0.0)
            + comp.get("det_ngb", 0.0)
            + comp.get("det_pairs", 0.0)
            + comp.get("det_flags", 0.0)
        )
        subsys_s = sum(
            v
            for k, v in comp.items()
            if k.startswith("Subsystem")
            or k.startswith("subsys_")
            or k in ("host_subtree", "CPU small-set path")
        )
        depth_blocks = blk.split("--- Time per HHS depth [s]")
        if len(depth_blocks) > 1:
            sub_d = 0.0
            for dline in depth_blocks[-1].splitlines()[2:22]:
                cols = dline.split()
                if len(cols) >= 9 and cols[0].startswith("d") and cols[0][1:].isdigit():
                    sub_d += float(cols[3]) + float(cols[4]) + float(cols[5]) + float(cols[6])
            subsys_s = max(subsys_s, sub_d)
        k_sec = {
            "force_grad_s": round(force_tot, 6),
            "dt_tree_s": round(dt_tree_s, 6),
            "subsys_s": round(subsys_s, 6),
        }

    return {
        "step1_s": float(step_pairs[0][1]),
        "step_s": step_s,
        "myr_day": myr_day,
        "vram_mib": vram_mib,
        "de": de,
        "dl": dl,
        "kernels_s": k_sec,
    }


def parse_kprof_log(log_p: Path) -> dict:
    """Bucket synchronized `KERNEL_PROFILE` + detailed `PROF` lines into absolute seconds/step & %."""
    if not log_p.exists():
        return {}
    txt = log_p.read_text(errors="replace")
    blocks = txt.split("KERNEL_PROFILE step ")
    buckets = {
        "n2_force_grad": 0.0,
        "fmm_far_p2p": 0.0,
        "dt_tree_ngb": 0.0,
        "subsystems": 0.0,
        "mpi_misc": 0.0,
    }
    if len(blocks) > 1:
        blk = blocks[-1]
        for line in blk.splitlines()[1:80]:
            if line.strip().startswith("Step ") or line.strip().startswith("---"):
                break
            m = re.match(
                r"\s*(\S+)\s+[A-Z]\s+\d+\s+([0-9.]+)\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)%", line
            )
            if not m:
                continue
            kname, sec = m.group(1).lower(), float(m.group(2))
            if any(w in kname for w in ("fmm", "m2l", "p2m", "l2p", "m2m", "l2l", "let_")):
                buckets["fmm_far_p2p"] += sec
            elif any(
                w in kname
                for w in (
                    "dtt",
                    "dt_sums",
                    "dt_subset",
                    "hcl",
                    "ngb",
                    "tree_dt",
                    "pointtree",
                    "tidaltree",
                    "cc_pair",
                    "cc_edges",
                    "clamp_dt",
                )
            ):
                buckets["dt_tree_ngb"] += sec
            elif any(w in kname for w in ("force", "grad", "n2", "dtk", "dtmix")):
                buckets["n2_force_grad"] += sec
            elif any(
                w in kname
                for w in (
                    "sub",
                    "logh",
                    "sdar",
                    "secular",
                    "kepler",
                    "mstar",
                    "gbs_stages",
                    "cm_vel",
                    "member_gather",
                    "scatter_sid",
                    "reset_sid",
                )
            ):
                buckets["subsystems"] += sec
            else:
                buckets["mpi_misc"] += sec

    depth_blocks = txt.split("--- Time per HHS depth [s]")
    if len(depth_blocks) > 1:
        sub_host_s = 0.0
        for dline in depth_blocks[-1].splitlines()[2:20]:
            cols = dline.split()
            if len(cols) >= 10 and cols[0].startswith("d") and cols[0][1:].isdigit():
                sub_host_s += float(cols[3]) + float(cols[4]) + float(cols[5]) + float(cols[6])
        buckets["subsystems"] = max(buckets["subsystems"], sub_host_s)

    m_step = re.findall(r"Step [234]:\s*([0-9.]+)s", txt) or re.findall(
        r"Step 1:\s*([0-9.]+)s", txt
    )
    step_s = float(m_step[-1]) if m_step else sum(buckets.values())
    tot_known = sum(buckets.values())
    if step_s > tot_known:
        buckets["mpi_misc"] += step_s - tot_known
    return {k: round(v, 5) for k, v in buckets.items()}


def main():
    bench_dir = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/ptmp/uli/rumi-paper-out/sim_bench")
    )
    logs_dir = bench_dir / "logs"
    mode_map = {
        "n2": "rumi_n2",
        "d0slow": "rumi_d0slow",
        "fmm_all": "rumi_fmm_all",
        "fmm_prod": "rumi_fmm_prod",
        "fmm_pure": "rumi_fmm_pure",
        "let_all": "rumi_let",
    }

    ladder = []
    scaling = []

    for lp in sorted(logs_dir.glob("*g_N*.log")):
        m = re.match(r"(\d+)g_N(\d+)_([a-z0-9_]+)\.log$", lp.name)
        if not m:
            continue
        gpus = int(m.group(1))
        n = int(m.group(2))
        raw_mode = m.group(3)
        if raw_mode in ("petar_t03", "petar_t00"):
            tf = lp.with_suffix(".timing")
            st_p = logs_dir / f"{gpus}g_N{n}_{raw_mode}_dir" / "data.status"
            if not tf.exists() or not st_p.exists():
                continue
            rows = np.loadtxt(st_p, skiprows=1)
            if rows.ndim < 2 or len(rows) < 2:
                continue
            tm = re.search(r"wall_s=([0-9.]+)\s+myr_day=([0-9.]+)", tf.read_text())
            if not tm:
                continue
            wall_s, myr_day = float(tm.group(1)), float(tm.group(2))  # noqa: F841
            t_actual = float(rows[-1, 0]) - float(rows[0, 0])
            if t_actual <= 0.0:
                continue
            de = abs(float(rows[-1, 8])) / max(abs(float(rows[0, 11])), 1e-30)
            ladder.append(
                {
                    "N": n,
                    "mode": raw_mode,
                    "gpus": gpus,
                    "step_s": 86.4 / max(myr_day, 1e-9),
                    "myr_day": myr_day,
                    "vram_mib": 0,
                    "de": de,
                    "dl": 0.0,
                    "n_status_rows": int(len(rows)),
                }
            )
            continue

        parsed = parse_rumi_log(lp)
        if not parsed:
            continue
        cmode = mode_map.get(raw_mode, raw_mode)
        rec = {"N": n, "mode": cmode, "gpus": gpus, **parsed}
        if gpus in (1, 4):
            ladder.append(rec)
        if n in (100000, 1000000):
            scaling.append(rec)

    kprof = {}
    for lp in sorted(logs_dir.glob("kprof_*.log")):
        kp = parse_kprof_log(lp)
        if kp:
            kprof[lp.stem.replace("kprof_", "")] = kp

    out_json = bench_dir / "raven_bench.json"
    out_json.write_text(
        json.dumps({"ladder": ladder, "scaling": scaling, "kernel_profile": kprof}, indent=2)
    )
    print(
        f"Wrote {out_json} ({len(ladder)} ladder pts, {len(scaling)} scaling pts, {len(kprof)} kprof cases)"
    )

    print(
        f"| {'GPUs':>4} | {'N':>10} | {'Mode':<15} | {'Step(s)':>8} | {'Myr/day':>9} | {'VRAM(MiB)':>9} | {'max|dE/E0|':>11} |"
    )
    print(f"|{'-' * 6}|{'-' * 12}|{'-' * 17}|{'-' * 10}|{'-' * 11}|{'-' * 11}|{'-' * 13}|")
    for r in sorted(ladder, key=lambda x: (x["gpus"], x["N"], x["mode"])):
        print(
            f"| {r['gpus']:>4} | {r['N']:>10,} | {r['mode']:<15} | {r['step_s']:>8.3f} | {r['myr_day']:>9.2f} | {r['vram_mib']:>9} | {r['de']:>11.3e} |"
        )


if __name__ == "__main__":
    main()
