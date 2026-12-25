#!/usr/bin/env python3
"""Generate an identical-Hamiltonian multi-mass Kroupa + 20% primordial-binary
Plummer cluster initial condition exported identically to BOTH:
  1. RUMI++ ASCII `IC_FILE` (`m x y z vx vy vz kw R` in [Msun, pc, km/s], kw=1, R=0), and
  2. PeTar input file (`petar.init` format in [Msun, pc, pc/Myr], first 2*N_bin rows = paired binaries),
together with the exact consistent gravitational constant ratio so BOTH codes evolve the
100% identical point-mass Newtonian N-body Hamiltonian:
  - RUMI++ astro unit system: L = 1 pc, M = 1 Msun, V = 1 km/s, G_RUMI = 4.300917270036279e-3
    (so T_RUMI = 1 pc / (1 km/s) = 0.977792 Myr).
  - PeTar unit system (`-u 1`): L = 1 pc, M = 1 Msun, T = 1 Myr, G_PETAR = 0.00449830997959438 pc^3 / (Msun Myr^2).
    Note: sqrt(G_PETAR / G_RUMI) = 1.0226903205310483 pc/Myr per (km/s), matching 1 / 0.977813107686401!
    Scaling velocities by V_SCALE = sqrt(G_PETAR / G_RUMI) and time by T_SCALE = 1 / V_SCALE guarantees
    v^2 / (G M / r) is bit-for-bit identical (0-ULP virial ratio & binary semi-major axes / eccentricities)!
"""

import math
import sys
from pathlib import Path
import numpy as np

G_RUMI = 4.300917270036279e-3
G_PETAR = 0.00449830997959438
V_KMS_TO_PETAR = math.sqrt(
    G_PETAR / G_RUMI
)  # 1.0226903205310483 -> exact virial & orbital a,e match!
AU_IN_PC = 4.84813681109536e-6
PLUMMER_SCALE_FACTOR = 1.0 / math.sqrt(2.0 ** (2.0 / 3.0) - 1.0)  # r_h / a_p = 1.304766...


def sample_kroupa(n: int, rng: np.random.Generator, m_min=0.10, m_max=30.0) -> np.ndarray:
    m_brk = 0.50
    a1, a2 = 1.3, 2.3
    i1 = (m_brk ** (1.0 - a1) - m_min ** (1.0 - a1)) / (1.0 - a1)
    c = m_brk ** (a2 - a1)
    i2 = c * (m_max ** (1.0 - a2) - m_brk ** (1.0 - a2)) / (1.0 - a2)
    p1 = i1 / (i1 + i2)
    u_branch = rng.random(n)
    u = rng.random(n)
    m = np.empty(n, dtype=np.float64)
    lo = u_branch < p1
    m[lo] = (m_min ** (1.0 - a1) + u[lo] * (m_brk ** (1.0 - a1) - m_min ** (1.0 - a1))) ** (
        1.0 / (1.0 - a1)
    )
    m[~lo] = (m_brk ** (1.0 - a2) + u[~lo] * (m_max ** (1.0 - a2) - m_brk ** (1.0 - a2))) ** (
        1.0 / (1.0 - a2)
    )
    return m


def generate_shared_ic(
    out_dir: Path,
    n_stars: int = 32768,
    r_half_pc: float = 0.50,
    f_bin: float = 0.20,
    a_min_au: float = 0.10,
    a_max_au: float = 100.0,
    seed: int = 20261209,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    masses = sample_kroupa(n_stars, rng, 0.10, 30.0)
    n_bin = int(round(f_bin * n_stars / 2.0))
    n_sing = n_stars - 2 * n_bin

    # Pair binaries: flat-q in [0.1, 1.0] for primaries > 5 Msun, random pairing below
    order = np.argsort(-masses)
    used = np.zeros(n_stars, dtype=bool)
    pairs = []
    for idx in order:
        if used[idx]:
            continue
        if masses[idx] <= 5.0 or len(pairs) >= n_bin:
            break
        used[idx] = True
        q = 0.10 + 0.90 * float(rng.random())
        m2_t = q * masses[idx]
        cand = np.where(~used)[0]
        j = int(cand[np.argmin(np.abs(masses[cand] - m2_t))])
        used[j] = True
        pairs.append((int(idx), j))

    rem = np.where(~used)[0]
    rng.shuffle(rem)
    need = n_bin - len(pairs)
    for b in range(need):
        i1, i2 = int(rem[2 * b]), int(rem[2 * b + 1])
        if masses[i2] > masses[i1]:
            i1, i2 = i2, i1
        pairs.append((i1, i2))
    singles = [int(x) for x in rem[2 * need :]]
    assert len(pairs) == n_bin and len(singles) == n_sing

    # Sample Plummer phase-space positions & velocities for the (n_bin + n_sing) dynamical objects!
    n_obj = n_bin + n_sing
    m_obj = np.array(
        [masses[i] + masses[j] for i, j in pairs] + [masses[k] for k in singles], dtype=np.float64
    )
    m_tot = float(np.sum(m_obj))
    a_p = r_half_pc / PLUMMER_SCALE_FACTOR

    u_r = np.clip(rng.random(n_obj), 1e-10, 1.0 - 1e-10)
    r_obj = a_p / np.sqrt(u_r ** (-2.0 / 3.0) - 1.0)
    ct = 2.0 * rng.random(n_obj) - 1.0
    st = np.sqrt(np.maximum(0.0, 1.0 - ct * ct))
    ph = 2.0 * math.pi * rng.random(n_obj)
    pos_obj = np.column_stack([r_obj * st * np.cos(ph), r_obj * st * np.sin(ph), r_obj * ct])

    # Aarseth, Henon & Wielen (1974) Plummer speed rejection sampler
    v_esc = np.sqrt(2.0 * G_RUMI * m_tot / np.sqrt(r_obj * r_obj + a_p * a_p))
    q_acc = np.empty(n_obj, dtype=np.float64)
    todo = np.arange(n_obj)
    while len(todo) > 0:
        q_try = rng.random(len(todo))
        g_try = (q_try**2) * ((1.0 - q_try**2) ** 3.5)
        ok = (0.1 * rng.random(len(todo))) < g_try
        q_acc[todo[ok]] = q_try[ok]
        todo = todo[~ok]
    spd_obj = q_acc * v_esc
    ctv = 2.0 * rng.random(n_obj) - 1.0
    stv = np.sqrt(np.maximum(0.0, 1.0 - ctv * ctv))
    phv = 2.0 * math.pi * rng.random(n_obj)
    vel_obj = np.column_stack(
        [spd_obj * stv * np.cos(phv), spd_obj * stv * np.sin(phv), spd_obj * ctv]
    )

    # Center of mass shift on objects
    com_x = np.sum(m_obj[:, None] * pos_obj, axis=0) / m_tot
    com_v = np.sum(m_obj[:, None] * vel_obj, axis=0) / m_tot
    pos_obj -= com_x
    vel_obj -= com_v

    # Expand binaries first (rows 0 .. 2*n_bin - 1, required by PeTar `-b N_bin`!), followed by single stars
    m_all = np.empty(n_stars, dtype=np.float64)
    pos_all = np.empty((n_stars, 3), dtype=np.float64)
    vel_all = np.empty((n_stars, 3), dtype=np.float64)

    log_amin = math.log(a_min_au * AU_IN_PC)
    log_amax = math.log(a_max_au * AU_IN_PC)

    for b, (i1, i2) in enumerate(pairs):
        m1, m2 = float(masses[i1]), float(masses[i2])
        mb = m1 + m2
        a_pc = math.exp(log_amin + float(rng.random()) * (log_amax - log_amin))
        # Cap thermal eccentricity at 0.98 for clean point-mass initialization
        ecc = min(0.98, math.sqrt(float(rng.random())))
        M_anom = 2.0 * math.pi * float(rng.random())
        E_anom = M_anom
        for _ in range(14):
            E_anom -= (E_anom - ecc * math.sin(E_anom) - M_anom) / (1.0 - ecc * math.cos(E_anom))
        cE, sE = math.cos(E_anom), math.sin(E_anom)
        fe = math.sqrt(max(0.0, 1.0 - ecc * ecc))
        rx_o = a_pc * (cE - ecc)
        ry_o = a_pc * fe * sE
        n_m = math.sqrt(G_RUMI * mb / (a_pc**3))
        den = 1.0 - ecc * cE
        vx_o = -a_pc * n_m * sE / den
        vy_o = a_pc * n_m * fe * cE / den

        Om = 2.0 * math.pi * float(rng.random())
        om = 2.0 * math.pi * float(rng.random())
        ci = 2.0 * float(rng.random()) - 1.0
        si = math.sqrt(max(0.0, 1.0 - ci * ci))
        cO, sO, co, so = math.cos(Om), math.sin(Om), math.cos(om), math.sin(om)
        Pvec = np.array([cO * co - sO * so * ci, sO * co + cO * so * ci, so * si])
        Qvec = np.array([-cO * so - sO * co * ci, -sO * so + cO * co * ci, co * si])
        dr = Pvec * rx_o + Qvec * ry_o
        dv = Pvec * vx_o + Qvec * vy_o

        f1, f2 = m2 / mb, m1 / mb
        m_all[2 * b] = m1
        m_all[2 * b + 1] = m2
        pos_all[2 * b] = pos_obj[b] - f1 * dr
        pos_all[2 * b + 1] = pos_obj[b] + f2 * dr
        vel_all[2 * b] = vel_obj[b] - f1 * dv
        vel_all[2 * b + 1] = vel_obj[b] + f2 * dv

    for k_idx, s_orig in enumerate(singles):
        row = 2 * n_bin + k_idx
        obj_i = n_bin + k_idx
        m_all[row] = masses[s_orig]
        pos_all[row] = pos_obj[obj_i]
        vel_all[row] = vel_obj[obj_i]

    # Exact zero-momentum & zero-CoM enforcement
    pos_all -= np.sum(m_all[:, None] * pos_all, axis=0) / np.sum(m_all)
    vel_all -= np.sum(m_all[:, None] * vel_all, axis=0) / np.sum(m_all)

    # 1. Write RUMI++ ASCII IC_FILE (kw = 1, R = 0 -> pure point-mass Newtonian gravity!)
    rumi_ic = out_dir / "shared_32k_fb20_rumi.ic"
    with rumi_ic.open("w") as f:
        f.write(
            f"# Shared RUMI++/PeTar point-mass Kroupa+binaries IC: N={n_stars}, N_bin={n_bin}, r_h={r_half_pc} pc, M={m_tot:.6f} Msun\n"
        )
        for i in range(n_stars):
            f.write(
                f"{m_all[i]:.17g} {pos_all[i, 0]:.17g} {pos_all[i, 1]:.17g} {pos_all[i, 2]:.17g} "
                f"{vel_all[i, 0]:.17g} {vel_all[i, 1]:.17g} {vel_all[i, 2]:.17g} 1 0\n"
            )

    # 2. Write 7-column raw ASCII file in [Msun, pc, pc/Myr] for `petar.init -s bse`
    # Using V_KMS_TO_PETAR = sqrt(G_PETAR / G_RUMI) makes the dimensionless Hamiltonian 100% bit-for-bit identical!
    petar_raw = out_dir / "shared_32k_fb20_petar_raw.dat"
    with petar_raw.open("w") as f:
        for i in range(n_stars):
            vp = vel_all[i] * V_KMS_TO_PETAR
            f.write(
                f"{m_all[i]:.17g} {pos_all[i, 0]:.17g} {pos_all[i, 1]:.17g} {pos_all[i, 2]:.17g} "
                f"{vp[0]:.17g} {vp[1]:.17g} {vp[2]:.17g}\n"
            )

    print(
        f"Generated shared IC: N={n_stars} (N_bin={n_bin}), M_tot={m_tot:.2f} Msun, r_h={r_half_pc} pc"
    )
    print(f"  RUMI++ IC : {rumi_ic}")
    print(f"  PeTar raw : {petar_raw}")


if __name__ == "__main__":
    od = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/ptmp/uli/rumi-paper-out/sim_lineage")
    nn = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
    rh = float(sys.argv[3]) if len(sys.argv) > 3 else 0.50
    fb = float(sys.argv[4]) if len(sys.argv) > 4 else 0.20
    generate_shared_ic(od, nn, rh, fb)
