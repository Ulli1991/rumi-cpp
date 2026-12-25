"""Verify RUMI++ against external SHA-256-locked N-body reference trajectories.

Resolves the reference-solutions repository via:
  1. $NUMERICAL_REFERENCE_SOLUTIONS
  2. $LUNA_REFERENCE_SOLUTIONS
  3. Sibling checkouts ../numerical-reference-solutions, ../luna-reference-solutions,
     ../../luna-stack/numerical-reference-solutions, ../../luna-stack/luna-reference-solutions.

Exits 77 (CTest SKIP_RETURN_CODE) only when no reference repository is present.
When present, strictly verifies MANIFEST.json SHA-256 + byte size for every nbody/
entry and runs nbody-kokkos against the stored trajectories using only the Python
standard library (no numpy required).
"""

import hashlib
import itertools
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

TIME_UNIT_MYR = 0.977792


def find_ref_root(repo_root: Path):
    for env_key in ("NUMERICAL_REFERENCE_SOLUTIONS", "LUNA_REFERENCE_SOLUTIONS"):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = Path(val).expanduser().resolve()
            if (p / "MANIFEST.json").is_file() and (p / "nbody").is_dir():
                return p
            raise SystemExit(f"FAIL: ${env_key}={val} does not contain MANIFEST.json and nbody/")
    candidates = [
        repo_root.parent / "numerical-reference-solutions",
        repo_root.parent / "luna-reference-solutions",
        repo_root.parent / "luna-stack" / "numerical-reference-solutions",
        repo_root.parent / "luna-stack" / "luna-reference-solutions",
    ]
    for p in candidates:
        if (p / "MANIFEST.json").is_file() and (p / "nbody").is_dir():
            return p.resolve()
    return None


def read_npz_f64(path: Path):
    """Pure-stdlib reader for little-endian float64 arrays in a NumPy .npz archive."""
    arrays = {}
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            buf = zf.read(name)
            if buf[:6] != b"\x93NUMPY":
                raise ValueError(f"{path}:{name} missing NPY magic")
            major = buf[6]
            hdr_off = 10 if major == 1 else 12
            hlen = struct.unpack_from("<H" if major == 1 else "<I", buf, 8)[0]
            data_off = hdr_off + hlen
            hdr = buf[hdr_off:data_off].decode("latin1")
            if "'<f8'" not in hdr and '"<f8"' not in hdr:
                continue
            m_for = re.search(r"fortran_order'\s*:\s*(True|False)", hdr)
            if m_for and m_for.group(1) == "True":
                raise ValueError(f"{path}:{name} Fortran-order NPY unsupported")
            m_sh = re.search(r"shape'\s*:\s*\(([^)]*)\)", hdr)
            shape = tuple(int(x) for x in m_sh.group(1).split(",") if x.strip()) if m_sh else ()
            count = 1
            for s in shape:
                count *= s
            vals = struct.unpack_from(f"<{count}d", buf, data_off)
            arrays[name[:-4]] = (shape, vals)
    return arrays


def check(label: str, val: float, bound: float, lower: bool = False) -> bool:
    ok = (val >= bound) if lower else (val <= bound)
    op = ">=" if lower else "<="
    print(f"  {'ok  ' if ok else 'FAIL'} {label:<62} {val:.3e} ({op} {bound:.3e})")
    return ok


def verify_manifest_nbody(ref_root: Path) -> bool:
    manifest = json.loads((ref_root / "MANIFEST.json").read_text())
    entries = [e for e in manifest.get("files", []) if str(e.get("path", "")).startswith("nbody/")]
    ok = check("MANIFEST.json nbody/ entry count", len(entries), 5, lower=True)
    for entry in entries:
        rel = entry["path"]
        fpath = ref_root / rel
        if not fpath.is_file():
            print(f"  FAIL missing file {rel}")
            ok = False
            continue
        raw = fpath.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        size_ok = len(raw) == int(entry["size"])
        sha_ok = digest == entry["sha256"]
        if not (size_ok and sha_ok):
            print(
                f"  FAIL integrity mismatch on {rel}: size={len(raw)} (exp {entry['size']}), sha={digest[:12]}"
            )
            ok = False
        else:
            print(f"  ok   SHA-256 verified: {rel:<52} ({len(raw)} B)")
    return ok


def run_nbody_ic(
    exe: str,
    m,
    x0,
    v0,
    t_end: float,
    n_steps: int,
    print_every: int,
    extra_cfg: dict,
    extra_env: dict = None,
):
    dt = t_end / n_steps
    with tempfile.TemporaryDirectory() as d:
        ic = Path(d, "ic.txt")
        ic.write_text(
            "".join(
                f"{m[i]:.17g} {x0[3 * i]:.17g} {x0[3 * i + 1]:.17g} {x0[3 * i + 2]:.17g} "
                f"{v0[3 * i]:.17g} {v0[3 * i + 1]:.17g} {v0[3 * i + 2]:.17g}\n"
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
        run_env = {**os.environ, "NBODY_DUMP": "1", "OMP_NUM_THREADS": "1"}
        if extra_env:
            run_env.update(extra_env)
        res = subprocess.run(
            [exe],
            cwd=d,
            capture_output=True,
            text=True,
            timeout=120,
            env=run_env,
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
            snaps.append(sorted(struct.unpack_from("9d", raw, 4 + 72 * i)[:8] for i in range(n)))
        m_de = re.search(r"max \|dE/E0\|\s*=\s*(\S+)", res.stdout)
        max_de = float(m_de.group(1)) if m_de else 1.0
        return snaps, max_de


def has_collisional_support(exe: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "config.txt").write_text(
            "TEST_CASE = binary_test\nCOLLISIONAL = true\nTOTAL_TIME_MYR = 1e-12\n"
            "DT_MAX_MYR = 1e-12\nDT_MIN_MYR = 1e-15\nSOFTENING_PC = 0\nSSE_ENABLED = false\n"
            "PN_ORDER = 0\nPROFILING = false\n"
        )
        r = subprocess.run(
            [exe],
            cwd=d,
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        return r.returncode == 0


def has_mstar_support(exe: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "config.txt").write_text(
            "TEST_CASE = binary_test\nCOLLISIONAL = true\nTOTAL_TIME_MYR = 1e-12\n"
            "DT_MAX_MYR = 1e-12\nDT_MIN_MYR = 1e-15\nSOFTENING_PC = 0\nSSE_ENABLED = false\n"
            "PN_ORDER = 0\nPROFILING = false\n"
        )
        r = subprocess.run(
            [exe],
            cwd=d,
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "OMP_NUM_THREADS": "1", "NBODY_MSTAR": "1"},
        )
        return r.returncode == 0 and "MSTAR: groups of" in r.stdout


def cross3(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def triple_imut_ecc(m, rows):
    r1 = [rows[1][2 + k] - rows[0][2 + k] for k in range(3)]
    v1 = [rows[1][5 + k] - rows[0][5 + k] for k in range(3)]
    m12 = m[0] + m[1]
    rcm = [(m[0] * rows[0][2 + k] + m[1] * rows[1][2 + k]) / m12 for k in range(3)]
    vcm = [(m[0] * rows[0][5 + k] + m[1] * rows[1][5 + k]) / m12 for k in range(3)]
    r2 = [rows[2][2 + k] - rcm[k] for k in range(3)]
    v2 = [rows[2][5 + k] - vcm[k] for k in range(3)]
    h1 = cross3(r1, v1)
    h2 = cross3(r2, v2)
    nh1 = math.sqrt(sum(x * x for x in h1))
    nh2 = math.sqrt(sum(x * x for x in h2))
    nr1 = math.sqrt(sum(x * x for x in r1))
    ev = [cross3(v1, h1)[k] / m12 - r1[k] / nr1 for k in range(3)]
    cos_i = sum(h1[k] * h2[k] for k in range(3)) / (nh1 * nh2)
    ecc = math.sqrt(sum(x * x for x in ev))
    return cos_i, ecc


def main() -> int:
    exe = sys.argv[1]
    repo_root = Path(__file__).resolve().parent.parent
    ref_root = find_ref_root(repo_root)
    if ref_root is None:
        print(
            "SKIP: numerical-reference-solutions repository not found (set $NUMERICAL_REFERENCE_SOLUTIONS)"
        )
        return 77

    print(f"Using reference solutions at: {ref_root}")
    ok = verify_manifest_nbody(ref_root)
    if not ok:
        return 1

    # 1. Chenciner-Montgomery figure-8 choreography (3 periods, DOP853 reference)
    f8 = read_npz_f64(ref_root / "nbody/dop853/figure8_choreography/figure8_3T.npz")
    m_f8 = f8["masses"][1]
    x0_f8, v0_f8 = f8["pos"][1][:9], f8["vel"][1][:9]
    xf_f8, vf_f8 = f8["pos"][1][-9:], f8["vel"][1][-9:]
    t_f8 = f8["t"][1][-1]

    snaps_cl, de_cl = run_nbody_ic(
        exe, m_f8, x0_f8, v0_f8, t_f8, 600, 600, dict(COLLISIONAL="false", ETA="0.02")
    )
    # Collisionless builds do not track persistent particle_id across level partitions; match equal-mass bodies
    dx_cl, dv_cl = min(
        (
            max(
                abs(snaps_cl[-1][p[i]][2 + k] - xf_f8[3 * i + k])
                for i in range(3)
                for k in range(3)
            ),
            max(
                abs(snaps_cl[-1][p[i]][5 + k] - vf_f8[3 * i + k])
                for i in range(3)
                for k in range(3)
            ),
        )
        for p in itertools.permutations(range(3))
    )
    ok &= check("figure8_3T (HHS-FSI collisionless) max|x - x_ref|", dx_cl, 2e-6)
    ok &= check("figure8_3T (HHS-FSI collisionless) max|v - v_ref|", dv_cl, 5e-6)
    ok &= check("figure8_3T (HHS-FSI collisionless) max|dE/E0|", de_cl, 1e-10)

    if not has_collisional_support(exe):
        print("Collisionless build: skipping LogH collisional reference cases.")
        return 0 if ok else 1

    snaps_f8, de_f8 = run_nbody_ic(
        exe,
        m_f8,
        x0_f8,
        v0_f8,
        t_f8,
        12,
        12,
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
    dx_f8 = max(abs(snaps_f8[-1][i][2 + k] - xf_f8[3 * i + k]) for i in range(3) for k in range(3))
    dv_f8 = max(abs(snaps_f8[-1][i][5 + k] - vf_f8[3 * i + k]) for i in range(3) for k in range(3))
    ok &= check("figure8_3T (LogH collisional) max|x - x_ref|", dx_f8, 1e-9)
    ok &= check("figure8_3T (LogH collisional) max|v - v_ref|", dv_f8, 1e-9)
    ok &= check("figure8_3T (LogH collisional) max|dE/E0|", de_f8, 1e-11)

    # 2. Burrau (3,4,5) Pythagorean 3-body through r_min = 4.20e-4 near-collision to t = 20 (MSTAR reference)
    pyth = read_npz_f64(ref_root / "nbody/mstar/pythagorean_3body/pythagorean_t20.npz")
    m_p = pyth["masses"][1]
    x0_p, v0_p = pyth["pos"][1][:9], pyth["vel"][1][:9]
    xf_p, vf_p = pyth["pos"][1][-9:], pyth["vel"][1][-9:]
    snaps_p, de_p = run_nbody_ic(
        exe,
        m_p,
        x0_p,
        v0_p,
        pyth["t"][1][-1],
        20,
        20,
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
    dx_p = max(abs(snaps_p[-1][i][2 + k] - xf_p[3 * i + k]) for i in range(3) for k in range(3))
    dv_p = max(abs(snaps_p[-1][i][5 + k] - vf_p[3 * i + k]) for i in range(3) for k in range(3))
    ok &= check("pythagorean_t20 (LogH vs MSTAR) max|x - x_ref|", dx_p, 2e-6)
    ok &= check("pythagorean_t20 (LogH vs MSTAR) max|v - v_ref|", dv_p, 5e-6)
    ok &= check("pythagorean_t20 (LogH vs MSTAR) max|dE/E0|", de_p, 2e-8)

    # 3. Naoz+2011 / Li+2014 octupole EKL prograde-to-retrograde flip (MSTAR reference)
    ekl = read_npz_f64(ref_root / "nbody/mstar/octupole_ekl_triple/octupole_ekl_flip.npz")
    m_e = ekl["masses"][1]
    x0_e, v0_e = ekl["pos"][1][:9], ekl["vel"][1][:9]
    ci_ref = ekl["cos_imut"][1]
    ei_ref = ekl["ecc_in"][1]
    snaps_e, de_e = run_nbody_ic(
        exe,
        m_e,
        x0_e,
        v0_e,
        ekl["t"][1][55],
        55,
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
    series = [triple_imut_ecc(m_e, rw) for rw in snaps_e]
    pre_cos_err = max(abs(series[k][0] - ci_ref[k]) for k in range(21))
    pre_ecc_err = max(abs(series[k][1] - ei_ref[k]) for k in range(21))
    min_cos = min(s[0] for s in series)
    max_ecc = max(s[1] for s in series)
    ok &= check("octupole_ekl_flip pre-flip max|cos i - ref| (steps 0..20)", pre_cos_err, 3e-2)
    ok &= check("octupole_ekl_flip pre-flip max|e_in - ref| (steps 0..20)", pre_ecc_err, 3e-2)
    ok &= check("octupole_ekl_flip retrograde flip min(cos i) <= -0.60", min_cos, -0.60)
    ok &= check("octupole_ekl_flip extreme eccentricity 1 - e_max <= 1e-3", 1.0 - max_ecc, 1e-3)
    ok &= check("octupole_ekl_flip max|dE/E0|", de_e, 5e-7)

    # 4. Optional MSTAR subsystem path (ENABLE_MSTAR=ON + NBODY_MSTAR=1, MSTAR_THRESHOLD=3):
    # verifies mstar_glue.cpp output_time_relative_tolerance & gbs_kmax forwarding and chain accuracy
    if has_mstar_support(exe):
        m_env = {"NBODY_MSTAR": "1"}
        snaps_mf8, de_mf8 = run_nbody_ic(
            exe,
            m_f8,
            x0_f8,
            v0_f8,
            t_f8,
            12,
            12,
            dict(
                COLLISIONAL="true",
                MSTAR_THRESHOLD="3",
                R_NGB="10",
                R_NGB_MAX="10",
                ETA_GBS="1e-13",
                PN_ORDER="0",
                SSE_ENABLED="false",
                TEST_STELLAR_RADIUS_RSUN="0",
                R_ESCAPE_RH="0",
                R_ESCAPE_RJ="0",
            ),
            extra_env=m_env,
        )
        dx_mf8 = max(
            abs(snaps_mf8[-1][i][2 + k] - xf_f8[3 * i + k]) for i in range(3) for k in range(3)
        )
        dv_mf8 = max(
            abs(snaps_mf8[-1][i][5 + k] - vf_f8[3 * i + k]) for i in range(3) for k in range(3)
        )
        ok &= check("figure8_3T (MSTAR subsystem) max|x - x_ref|", dx_mf8, 1e-9)
        ok &= check("figure8_3T (MSTAR subsystem) max|v - v_ref|", dv_mf8, 1e-9)
        ok &= check("figure8_3T (MSTAR subsystem) max|dE/E0|", de_mf8, 1e-11)

        snaps_mp, de_mp = run_nbody_ic(
            exe,
            m_p,
            x0_p,
            v0_p,
            pyth["t"][1][-1],
            20,
            20,
            dict(
                COLLISIONAL="true",
                MSTAR_THRESHOLD="3",
                R_NGB="20",
                R_NGB_MAX="20",
                ETA_GBS="1e-13",
                PN_ORDER="0",
                SSE_ENABLED="false",
                TEST_STELLAR_RADIUS_RSUN="0",
                R_ESCAPE_RH="0",
                R_ESCAPE_RJ="0",
            ),
            extra_env=m_env,
        )
        dx_mp = max(
            abs(snaps_mp[-1][i][2 + k] - xf_p[3 * i + k]) for i in range(3) for k in range(3)
        )
        ok &= check("pythagorean_t20 (MSTAR subsystem) max|x - x_ref|", dx_mp, 1e-7)
        ok &= check("pythagorean_t20 (MSTAR subsystem) max|dE/E0|", de_mp, 1e-9)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
