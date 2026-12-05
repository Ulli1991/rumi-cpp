# Pairwise (HOLD-type) splitting inside HHS-FSI — derivation and estimate

Status: idea under evaluation (2026-10-13). Motivation: PeTar runs our 200k test cluster ~6x faster than we do even
with its tree off (θ = 0, direct far field), so the gain comes from its time-step structure, not from the tree.

## 1. Where our time goes

200k stars, 10 % binaries, 4 A100, one 1e-3 Myr step (seed 42, SDAR on): 7.7 s, of which the large HHS sets
(depths 0-4, 35k-200k particles) take 5.7 s, 4.3 s of it in the O(N²) force / time-step / gradient kernels.

Level populations (calls x mean set size): L0 1 x 200k, L1 2 x 186k, L2 4 x 158k, L3 8 x 108k, L4 16 x 35k.
At depth d, HHS recomputes **all F-F pairs** of the fast set F at every substep, e.g. at L3 108k x 108k ≈ 1.2e10
pairs, 8 times per step. Most of these pairs are far apart; their mutual force barely changes over 1.25e-4 Myr.
They are recomputed only because both members are "fast" for other reasons (their own close neighbours).

PeTar instead evaluates distant pairs once per tree step (2.4e-4 Myr) and short-steps only pairs inside the
changeover radius (~0.014 pc), on the CPU.

## 2. The FSI step at one HHS level (FROST, Rantala et al. 2021)

At a level with pivot τ the Hamiltonian is split as H = A + B with

- A = T + U_FF (the "drift" part, solved recursively at τ/2),
- B = U_SS + U_SF (the "kick" part, positions only),

and advanced with the fourth-order forward-symplectic step

    e^{τ/6 B} e^{τ/2 A} e^{2τ/3 B̃} e^{τ/2 A} e^{τ/6 B},   B̃ = B + (τ²/48) {B,{A,B}}.

It needs only (i) B depending on positions alone and (ii) a computable gradient term:
{A,B} = {T,B} + {U_FF,B} = {T,B} because U_FF and B are both position-only, so
{B,{A,B}} = {B,{T,B}} = −Σ_i |∇_i B|² / m_i (the "gradient" kick of FROST).

## 3. Pairwise splitting

Classify every pair (i,j) at the level by its own pair time step t_ij (the symmetrised free-fall / fly-by step
FROST already computes): fast if t_ij < τ, slow otherwise.

- U_fast = Σ_{fast pairs} φ_ij,  U_slow = Σ_{slow pairs} φ_ij,
- A = T + U_fast (recursion at τ/2 with the same rule applied to the fast pairs),
- B = U_slow.

Both FSI requirements hold unchanged: B is positions-only, and since U_fast commutes with B,
{B,{A,B}} = −Σ_i |∇_i U_slow|² / m_i. **The fourth-order FSI structure carries over formally.**
Kicks stay pairwise (Newton's third law per pair), so linear and angular momentum stay exact.

Work: at depth d only pairs with t_ij < τ_d enter the recursion, so the cost of deep levels scales with the number
of fast **pairs**, not with N_F². The top level still evaluates all slow pairs once per step (O(N²), as now).

Open points (literature check needed before coding):
- HOLD (Pelupessy, Jänes & Portegies Zwart 2012, New Astron. 17, 711) is the published pairwise splitting, but
  second order (leapfrog); Jänes et al. 2014 compare HOLD, HHS and connected components (CC) and report trade-offs.
  Why FROST and Rantala et al. 2023 chose particle-based HHS is to be checked.
- Error constants: the recursion makes A only approximately integrated; whether the effective order stays four
  with pair-based sets has to be measured (Kepler / planet floor tests, then the 200k energy rule on 3 seeds).
- Pair classification needs the pair steps of all pairs touching the fast set (an O(N_F x N) pass, as the
  time-step kernel already does), and a pair's class must be symmetric and consistent across the recursion.
- Subsystems (LogH/SDAR, Kepler) keep their exclusion: subsystem-internal pairs are never in U.

## 4. Estimate of the fast-pair count, and the puzzle it exposes

A pair is fast at L3 (τ = 1.25e-4 Myr) if η r / v < τ or η sqrt(r³ / G m) < τ. With σ ≈ 4-6 pc/Myr and η = 0.2
this means separations below ~1e-3 to 4e-3 pc. At 1e3-1e4 stars / pc³ a typical star has far less than one such
neighbour; only binaries, close encounters and stars near BHs do. **Pair steps alone cannot put 108k stars on L3.**

So something non-pairwise fills the deep levels: prime suspect the gradient criterion (η_grad = 0.2, computed from
a particle's total acceleration and its gradient), else the level-0 clamp or the perturbation step. PeTar has no
such criterion (everyone takes the tree step). If the gradient criterion is the cause, it is the real driver of the
large-set cost, and pairwise splitting alone would not remove it; the remedy would then be in the criterion.

Test queued 2026-10-13 (ptmp ab-2026-10-12b, grad{on,off}.log): 200k, 4 steps, ETA_GRAD = 0.2 vs 0 — level
populations and step time.

## 5. Decision path

1. Gradient on/off test → which criterion populates L1-L4.
2. Literature check (HOLD, Jänes 2014, FROST's choice).
3. If promising: CPU prototype of pairwise splitting at one level, floor tests (order), then 200k 3-seed energy rule.

## 6. Empirical Resolution (2026-12-04): NBODY_DT_ATTR Diagnosis & Pure 4th-Order HHS-FSI Speedup

### 6.1 What actually populated L1-L4 (`NBODY_DT_ATTR=1`)

Section 4 deduced that pair steps with typical cluster velocity dispersion $\sigma \approx 4\text{--}6\ \text{pc Myr}^{-1}$
cannot put $>50\%$ of stars onto L1-L4, making `ETA_GRAD` the prime suspect. Running `NBODY_DT_ATTR=1`
(`src/integrator/integrator_diagnostics.cpp:406-515`) refutes the gradient hypothesis and identifies the exact culprit:

- **`grad = 0/0/0` on every level** (`L0` through `L12`) across all $N = 1024\text{--}8192$ clusters (`DT_MAX_MYR = 1e-3`,
  `PRESET = production`). `ETA_GRAD` puts **zero** particles onto L1-L4.
- Instead, with `FLYBY_CM_VELOCITY = false` (default in `src/core/params.cpp:156`), tight binary members carry internal
  orbital speeds $v_{\text{orb}} \approx 150\text{--}300\ \text{km s}^{-1}$ into the symmetric pair fly-by criterion
  $t_{\text{fb}} = \eta_{\text{fb}}\, r_{ij} / |\mathbf{v}_i - \mathbf{v}_j|$ against **every** field star. A single tight
  binary creates an artificial sphere of influence $r_{\text{crit}} = v_{\text{orb}}\,\tau / \eta_{\text{fb}} \approx 0.77\text{--}1.53\ \text{pc}$
  at L0 ($\tau = 10^{-3}\ \text{Myr}$) and $0.19\text{--}0.38\ \text{pc}$ at L2:
  - On a dense $N = 2048$, $f_{\text{bin}} = 20\%$ cluster (`DT_MAX_MYR = 1e-3`), `FLYBY_CM_VELOCITY = false` pushes
    up to $96.4\%$ (`1974 / 2048`) of stars off `L0` into `L1-L5` (`fb` $= 88\%$ of off-L0 assignments; at $r_h = 0.6\ \text{pc}$,
    `1771 / 2048 = 86.5%` off `L0` at $f_{\text{bin}} = 20\%$ and `1954 / 2048 = 95.4%` at $f_{\text{bin}} = 50\%$) and
    percolates `HHS_CC` into **1 giant component** (`d0 1 x 1.0 (largest 1771)` / `1954`).
  - Switching `FLYBY_CM_VELOCITY = true` (FROST-CLUSTERS II sec. 2.1, using subsystem c.o.m. velocities in `DtK`/`AccDtK`
    and `cc_components`, `src/gravity/forces.cpp:639`) + `TIDAL_FLOOR_ADAPT = true` (C5 local tidal floor scaling,
    `src/core/params.cpp:164`) keeps **70–91%** of stars on `L0`, collapses the off-L0 `fb` count (`7020 -> 1659` at
    $N = 8192, f_{\text{bin}} = 20\%$; `1425 -> 9` at $N = 2048, f_{\text{bin}} = 50\%$), and shatters `HHS_CC` into
    hundreds of small disconnected components (`385` components at $N = 8192, f_{\text{bin}} = 20\%$).
  - Note on diagnostic level tables: `diag_levels_begin()` (`src/main.cpp:1275-1295`) recomputes `dt_adapt` at print time
    after `hhs_fsi_step` has cleared active subsystems, so the post-step table shows component-velocity bins; `NBODY_DT_ATTR=1`
    and `PROF_DEPTH` (`depth_particles[1]`) report the true runtime depth-0 partition inside `hhs_fsi_recursive_impl`.

| $N$ | $f_{\text{bin}}$ | Mode | Runtime `L0` (%) | `L1-L4` | `L5+` | Off-L0 `fb` | `grad` (all levels) |
|----:|-----------------:|:-----|-----------------:|--------:|------:|------------:|--------------------:|
| 1024 | 0.20 | `base` (`cmv=false`) | 178 (17.4%) | 796 | 50 | 622 | 0 |
| 1024 | 0.20 | `cmv + tfa` | **708 (69.1%)** | 269 | 47 | **0** | 0 |
| 2048 | 0.20 | `base` (`cmv=false`) | 277 (13.5%) | 1662 | 109 | 1403 | 0 |
| 2048 | 0.20 | `cmv + tfa` | **1528 (74.6%)** | 434 | 86 | **16** | 0 |
| 4096 | 0.20 | `base` (`cmv=false`) | 176 (4.3%) | 3532 | 388 | 3426 | 0 |
| 4096 | 0.20 | `cmv + tfa` | **3211 (78.4%)** | 803 | 82 | **159** | 0 |
| 8192 | 0.20 | `base` (`cmv=false`) | 286 (3.5%) | 6902 | 1004 | 7020 | 0 |
| 8192 | 0.20 | `cmv + tfa` | **5761 (70.3%)** | 2349 | 82 | **1659** | 0 |
| 2048 | 0.50 | `base` (`cmv=false`) | 94 (4.6%) | 1803 | 151 | 1425 | 0 |
| 2048 | 0.50 | `cmv + tfa` | **1726 (84.3%)** | 283 | 39 | **9** | 0 |
| 8192 | 0.50 | `base` (`cmv=false`) | 178 (2.2%) | 6155 | 1859 | 5933 | 0 |
| 8192 | 0.50 | `cmv + tfa` | **5798 (70.8%)** | 2265 | 129 | **1091** | 0 |

### 6.2 Scaling with $N = 1024\text{--}8192$ (2 steps of $10^{-3}\ \text{Myr}$, Kroupa evolved + PN63 + SSE)

Measured with `nbody-kokkos` (`OMP_NUM_THREADS=4`, `NBODY_MSTAR=1`, $r_h = 0.6\ \text{pc}$, $t_{\text{age}} = 10\ \text{Myr}$,
$Z = 0.002$, $a \in [0.01, 100]\ \text{AU}$, `PRESET = production`, `PROFILING = detailed`). Note: on the `HHS_CC = true`
path, `hhs_cc_step` (`src/integrator/integrator.cpp:292, 725`) omits pair counts on `CROSS_FORCE`/`CROSS_GRAD` and charges
`cc_components` to `PARTITION`, so `base` vs `cmv` vs `cmv+tfa` give exact profiler pair ratios while `cmv+tfa+cc` shows the
additional deep-level (`d1-d4`) collapse from component splitting:

| $N$ | $f_{\text{bin}}$ | Arm | 2-step wall [s] | Force [s] | `d1-d4` [s] | Pairs [M] | `d1` mean set | `d0` `HHS_CC` (max) | $\max|\Delta E/E_0|$ | Wall speedup |
|----:|-----------------:|:----|----------------:|----------:|------------:|----------:|--------------:|--------------------:|---------------------:|-------------:|
| 1024 | 0.20 | `base` | 0.438 | 0.346 | 0.311 | 40.37 | 851.0 | 1.5 (848)* | `3.60e-11` | 1.00x |
| 1024 | 0.20 | `cmv+tfa` | 0.288 | 0.165 | 0.051 | 20.62 | 316.5 | — | `2.98e-11` | **1.52x** |
| 1024 | 0.20 | `cmv+tfa+cc` | 0.446 | 0.204 | 0.071 | 14.97 | 105.5 | 3.0 (310) | `3.05e-11` | 0.98x |
| 2048 | 0.20 | `base` | 6.339† | 1.883 | 1.898 | 236.33 | 1811.0 | 1.0 (1811)* | `1.41e-11` | 1.00x |
| 2048 | 0.20 | `cmv+tfa` | 4.977† | 0.640 | 0.285 | 78.32 | 525.0 | — | `6.16e-11` | 1.27x (**2.94x** frc) |
| 2048 | 0.20 | `cmv+tfa+cc` | 5.868† | 0.789 | 0.327 | 56.87 | 50.0 | 10.5 (495) | `5.47e-11` | 1.08x |
| 4096 | 0.20 | `base` | 12.846 | 11.926 | 11.001 | 1574.36 | 3912.5 | 1.0 (3912)* | `3.16e-10` | 1.00x |
| 4096 | 0.20 | `cmv+tfa` | 2.772 | 2.153 | 0.300 | 279.98 | 884.0 | — | `4.91e-10` | **4.63x** (**36.7x** `d1-4`) |
| 4096 | 0.20 | `cmv+tfa+cc` | 3.134 | 2.249 | 0.326 | 211.91 | 13.2 | 67.0 (718) | `5.52e-10` | **4.10x** |
| 8192 | 0.20 | `base` | 59.900 | 58.714 | 51.340 | 8241.96 | 7945.5 | 1.0 (7946)* | `2.05e-10` | 1.00x |
| 8192 | 0.20 | `cmv+tfa` | 8.225 | 7.712 | 1.408 | 1088.48 | 2417.0 | — | `2.40e-10` | **7.28x** (**36.5x** `d1-4`) |
| 8192 | 0.20 | `cmv+tfa+cc` | **7.929** | **6.890** | **0.433** | 686.93 | **6.3** | **385.0 (1098)** | `3.01e-10` | **7.55x** (**118.6x** `d1-4`) |
| 1024 | 0.50 | `base` | 0.826 | 0.702 | 0.721 | 90.42 | 967.5 | 1.0 (968)* | `1.60e-11` | 1.00x |
| 1024 | 0.50 | `cmv+tfa` | 0.172 | 0.138 | 0.011 | 17.81 | 95.5 | — | `1.40e-11` | **4.80x** (**65.5x** `d1-4`) |
| 2048 | 0.50 | `base` | 8.972† | 3.227 | 3.153 | 412.82 | 1963.5 | 1.0 (1964)* | `8.26e-12` | 1.00x |
| 2048 | 0.50 | `cmv+tfa` | 5.971† | 0.509 | 0.052 | 71.03 | 318.5 | 20.0 (247)* | `3.85e-11` | 1.50x (**6.34x** frc, **60.6x** `d1-4`) |
| 4096 | 0.50 | `base` | 16.337 | 14.558 | 12.277 | 1928.08 | 3940.5 | 1.0 (3940)* | `1.02e-10` | 1.00x |
| 4096 | 0.50 | `cmv+tfa` | 4.756 | 3.279 | 1.287 | 392.27 | 1559.0 | 28.5 (1468)* | `1.31e-10` | **3.44x** |
| 8192 | 0.50 | `base` | 76.165 | 73.821 | 56.775 | 10375.67 | 7978.0 | 1.0 (7978)* | `7.54e-12` | 1.00x |
| 8192 | 0.50 | `cmv+tfa` | **9.099** | 7.805 | 1.485 | 1108.67 | 2377.5 | — | `3.06e-11` | **8.37x** (**38.2x** `d1-4`) |
| 8192 | 0.50 | `cmv+tfa+cc` | 9.130 | **7.053** | **0.682** | 699.76 | **8.0** | **297.5 (1285)** | `3.80e-11` | **8.34x** (**83.2x** `d1-4`) |

*\*`HHS_CC` column on `base` / `cmv+tfa` rows is from the paired `base_cc` / `cmv_tfa_cc` run. †Seed 42 at $N=2048$ happens to draw one tight PN BH subsystem taking ~4.3 s of host `LogH` across 2 steps on all arms; force time drops $2.94\times$ ($f_{\text{bin}}=20\%$) and $6.34\times$ ($f_{\text{bin}}=50\%$).*

### 6.3 5-Seed Robustness, PN63/SSE/Mergers & 4th-Order Convergence Verification

1. **5-seed PN63 + live SSE check ($N = 2048, f_{\text{bin}} = 50\%, \text{PN\_ORDER} = 63, \text{SSE\_ENABLED} = \text{true}$, 10 steps of $10^{-3}\ \text{Myr}$):**
   - **Standard ICs (`BINARY_PERI_CHECK = true`):** All 5 seeds (`3, 7, 13, 21, 42`) conserve energy to $\max|\Delta E/E_0| \in [3.23\times 10^{-11}, 3.65\times 10^{-10}]$ and angular momentum to $\max|\Delta L/L_0| \le 1.71\times 10^{-13}$ with `0` step restarts, ~`22,528` runtime SSE evolutions per seed, identical spontaneous merger count on seed 7 (`mergers = 1`), and $4.34\times\text{--}6.15\times$ wall speedup on seeds `3, 7, 13, 21` (`5.68\times` force speedup and `48.0\times` `d1-d4` speedup on seed `42`, which spends ~40 s in one tight PN BH `LogH` binary).
   - **Active-merger stress (`BINARY_PERI_CHECK = false`, $a_{\min} = 0.005\ \text{AU}$, 305 mergers across 5 seeds):** `cmv+tfa+cc` reproduces the exact merger count on every seed (`60, 64, 63, 64, 54`), runs **$2.36\times\text{--}11.39\times$ faster**, eliminates all step restarts (`0` vs `7` on `base`), and **improves $\max|\Delta E/E_0|$ by $400\times\text{--}8500\times$** (thanks to C14 remnant re-timing `0a3ff1d` + C5 `TIDAL_FLOOR_ADAPT`):

| Seed | Mode | `base` wall [s] | `cmv+tfa(+cc)` wall [s] | Speedup | `base` $\max|\Delta E/E_0|$ | `cmv+tfa(+cc)` $\max|\Delta E/E_0|$ | $\max|\Delta L/L_0|$ | Mergers (`base`/`cmv`) |
|-----:|:-----|----------------:|------------------------:|--------:|----------------------------:|------------------------------------:|---------------------:|-----------------------:|
| 3 | standard (`tfa`) | 20.881 | 4.528 | **4.61x** | `6.98e-11` | `9.29e-11` | `1.99e-14` | 0 / 0 |
| 7 | standard (`tfa`) | 18.743 | 4.314 | **4.34x** | `2.26e-11` | `6.49e-11` | `6.10e-14` | 1 / 1 |
| 13 | standard (`tfa`) | 18.285 | 3.922 | **4.66x** | `1.43e-10` | **`3.23e-11`** | `5.57e-14` | 0 / 0 |
| 21 | standard (`tfa`) | 21.220 | 3.452 | **6.15x** | `9.41e-11` | `3.65e-10` | `4.26e-14` | 0 / 0 |
| 42 | standard (`tfa`) | 58.159 | 43.345 | **1.34x** (5.68x frc) | `2.84e-11` | `6.96e-11` | `1.71e-13` | 0 / 0 |
| 3 | active mergers (`+cc`) | 34.864 | 3.061 | **11.39x** | `1.80e-08` | **`4.54e-11`** | `7.83e-14` | 60 / 60 |
| 7 | active mergers (`+cc`) | 16.636 | 3.909 | **4.26x** | `9.26e-06` | **`1.09e-09`** | `7.67e-14` | 64 / 64 |
| 13 | active mergers (`+cc`) | 18.627 | 3.077 | **6.05x** | `4.27e-08` | **`2.57e-11`** | `3.02e-14` | 63 / 63 |
| 21 | active mergers (`+cc`) | 18.905 | 2.977 | **6.35x** | `1.14e-08` | **`5.77e-12`** | `4.40e-14` | 64 / 64 |
| 42 | active mergers (`+cc`) | 27.883 | 11.805 | **2.36x** | `1.08e-07` | **`3.82e-11`** | `1.47e-13` | 54 / 54 |

2. **4th-order `HHS-FSI` convergence preserved:** Because $U_{\text{sub}}(\mathbf{x})$ and $U_{\text{ext}}(\mathbf{x})$ both depend on positions alone ($[U_{\text{sub}}, U_{\text{ext}}] = 0$), the Ruth/Chin forward step (`fsi_step.cpp:153-280`) still cancels $[A,[A,B]]$ identically and cancels $[B,[A,B]] = -\sum_i |\nabla_i U_{\text{ext}}|^2 / m_i$ via `self_gradient_correction`. Halving `DT_MAX_MYR`, `ETA_FF`, `ETA_FB`, `ETA_GRAD`, `ETA_PERT`, `TIDAL_STEP_RES` (and scaling `FLYBY_CM_EPS` $\propto s^4$) across $s \in \{2, 1, 0.5, 0.25\}$ with `FLYBY_CM_VELOCITY = true`, `TIDAL_FLOOR_ADAPT = true`, `HHS_CC = true` yields:
   - Perturbed binary subsystem + field star (`triple_test`, $a_{\text{in}} = 4\times 10^{-4}\ \text{pc} < R_{\text{ngb}}$, $a_{\text{out}} = 3\times 10^{-3}\ \text{pc}$): $\max|\Delta E/E_0| = 7.14\times 10^{-4} \to 3.59\times 10^{-5} \to 1.03\times 10^{-6} \to 9.40\times 10^{-8}$ (**overall order $p = 4.30$**, endpoint **$p = 4.69$**).
   - 64-star Kroupa + $25\%$ binary cluster: $\max|\Delta E/E_0| = 6.29\times 10^{-9} \to 1.38\times 10^{-10} \to 1.44\times 10^{-11}$ (**order $p = 4.39$** down to the `4.8e-12` fp64 round-off floor at $s = 0.25$).

### 6.4 Conclusion & Remaining Multi-GPU MPI `HHS-CC` Opportunity

Pairwise HOLD-type splitting is **not** needed to empty L1-L4: enabling `FLYBY_CM_VELOCITY = true` + `TIDAL_FLOOR_ADAPT = true`
already recovers pure 4th-order `HHS-FSI` with $70\text{--}90\%$ of particles on `L0` and a $7.3\text{--}8.4\times$ step speedup
at $N = 8192$ ($>9\times$ fewer $O(N^2)$ pairs), and is now enabled in the Viper MI300A cluster configs.

**Remaining MPI opportunity (`src/integrator/integrator.cpp:409-412, 722` & `hhs_cc_step` at `257-339`):**
- `HHS_CC` defaults to `false` (`src/core/params.cpp:261`) and sets `cc_max = max(SERIAL_N2_GPU, 16384)`, forcing
  `use_mpi = dp && count > serial_n2_gpu && !cc_set` (`integrator.cpp:410-412`).
- At $N = 100\text{k}\text{--}200\text{k}$ on multiple GPUs, depth 0 has `count = N > cc_max` (`cc_set = false`), so even though
  `FLYBY_CM_VELOCITY = true` shrinks `fast_count` to $\sim 20\text{k}\text{--}45\text{k}$ disconnected small components, depth 0
  does **not** split `F` into components when `fast_count > 16384`; depth 1 recurses on the whole `fast_count` via MPI until
  `count <= 16384`.
- Allowing `cc_components` on `fast_count` after an MPI depth-0 partition (distributing `cross_acceleration`,
  `cc_inter_acceleration`, and `fsi_step_distributed` in `hhs_cc_step` across `dp`, with `HHS_CC_MIN = 64` to avoid GPU launch
  overhead on tiny components) will extend the `118x` `d1-d4` collapse seen at $N = 8192$ directly to $N \ge 10^5$ multi-GPU runs.

### 6.5 Direct Implementation & A/B Comparison: `dt_tree` + MPI `HHS-CC` vs. Pairwise `HHS-FSI`

We implemented and A/B-tested both candidates directly in RUMI++ before keeping only the winners in production:
1. **`dt_tree`-accelerated + MPI-distributed `HHS_CC` (`src/gravity/dt_tree.h:dtt::fast_pair_edges`, `src/gravity/forces.cpp:cc_components`, `src/integrator/integrator.cpp:hhs_cc_step` — KEPT):** Replaces the $O(N_F^2)$ union-find scan with exact dual position/velocity bounding-box pruning (`dtt::fast_pair_edges`) and distributes `cross_acceleration`, `cc_inter_acceleration`, `cc_inter_gradient`, and component sub-steps across MPI ranks at `0-ulp` rank-count parity (`ctest -R rankcount_hhs_cc`).
2. **Pairwise HOLD-type 4th-order `HHS-FSI` (machine-checked in `fmm-fsi-lean/FmmFsiTheorems.lean` Theorem 6 — DROPPED after A/B benchmark):** Recursively partitioning CSR pair graphs into slow ($t_{ij} \ge \tau/2$) and fast ($t_{ij} < \tau/2$) edges achieved exact 4th-order convergence on smooth softened gravity (`1.80e-12 -> 1.26e-13 [p = 3.83] -> 8.21e-15 [p = 3.94]`), but on unsoftened collisional binary clusters ($N = 1000\text{--}8192$) component-based `HHS_CC` (`HHS_CC_MIN = 32`) beat it decisively in both speed and accuracy (`0.350 s` vs `0.510 s` on dense core $N=1000, f_{\text{bin}}=50\%$; `6.48 s`, $\max|\Delta E/E_0| = 1.02\times 10^{-9}$ vs `26.9 s`, $9.8\times 10^{-7}$ at $N = 8192, f_{\text{bin}} = 20\%$), because freezing the edge graph across $\tau/2$ cannot regroup mid-step hyperbolic fly-bys into regularized subsystems or update `TIDAL_FLOOR_ADAPT` tidal steps mid-level, and irregular CSR skip-lists lose to SIMD-tiled `ForceCidK`. Removing the superseded pairwise prototype keeps the integrator lean.
3. **14-cell half-shell $O(N)$ CSR spatial-hash neighbour search (`dtt::HashCellList`, `src/gravity/dt_tree.h`, `src/gravity/forces.cpp` — KEPT; `dtt::ngb_pairs` & `MortonCellList` DROPPED):** Specialized to RUMI++'s upfront $r_{\text{ngb,max}}$ cutoff, `HashCellList` achieves `0-ulp` bitwise parity with $O(N^2)$ `NgbK` while running **`2.75x`–`5.25x` faster** than `dt_tree::ngb_pairs` and **`2.14x`–`3.95x` faster** than `voronoi-cpp`'s `MortonCellList` (`71.6x`–`1296x` faster than $O(N^2)$ across $N = 4\text{k}\text{--}65\text{k}$).

