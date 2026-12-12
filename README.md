# RUMI++

RUMI++ is a performance-portable collisional direct $N$-body code for dense star clusters, galactic nuclei and coupled star-formation simulations. Built on **Kokkos 5.0**, the same C++17 source runs on NVIDIA GPUs (CUDA), AMD GPUs (HIP), Intel GPUs (SYCL) and multi-core CPUs (OpenMP/Serial), with optional MPI (+ GPU-aware MPI or NCCL) for multi-GPU runs and a clean static-library interface (`librumi.a`) for host-code coupling (such as GIZMO's `STARS_INTEGRATED_BY_RUMI`).

The field integrator combines the 4th-order **Forward Symplectic Integrator (FSI)** with **Hierarchical Hamiltonian Splitting (HHS)** following FROST [1], augmented by HHS-CC conservative corrections, exact GPU/CPU octree-pruned time-step and neighbour searches (`dt_tree`, bitwise identical to $O(N^2)$), and host-subtree dispatch when deep recursion populations fall below device launch overhead. Close pairs, triples and small multiplets (`ENABLE_COLLISIONAL=ON`) are integrated without softening via **LogH algorithmic regularisation** + Gragg–Bulirsch–Stoer (GBS) extrapolation (or implicit Gauss-IRK), **SDAR slow-down** [3], exact Kepler drift for unperturbed 2-body passages, secular orbit-averaged binaries and hierarchical triples, and an optional Kokkos GPU **MSTAR** regularised integrator (`ENABLE_MSTAR=ON`, [7, 8]) for larger subsystems ($N > 8$, such as IMBH Bahcall–Wolf cusps and dense runaway cores). Relativistic 1PN–3.5PN equations of motion, spin-orbit / spin-spin / Kerr-quadrupole couplings, gravitational-wave recoil, stellar collisions, tidal disruption events (TDEs), single-star evolution [4] with natal kicks, and galactic tidal fields are tracked through an exact 7-channel energy and momentum ledger (`E_gw`, `E_merge`, `E_escape`, `E_sse`, `E_pn`, `E_sd`, `E_tidal`).

BSD 3-Clause for the core (`LICENSE`); builds configured with `-DENABLE_MSTAR=ON` link the `extern/mstar` submodule and are distributed under GPLv3 (see [docs/MSTAR.md](docs/MSTAR.md)).

---

## Code paper figures

![Hardest solver corners: 4th-order FMM(12,6) vs Barnes-Hut, Wang+2020 ZLK SDAR triple, and 3.5PN spinning BH-BH inspiral](code_paper_figs/fig1_solver_corners.png)

**(a)** Trajectory $L_2$ convergence vs dimensionless step size $\Delta t / T$ on an unsoftened $N=200$ Plummer cluster: exact $N^2$ FSI ($\mathcal{O}(\Delta t^{4.14})$ down to $8.9\times 10^{-13}\text{ pc}$) and curl-free solid-harmonic `FMM(12, 6)` ($\theta = 0.35$, tracking $\mathcal{O}(\Delta t^{4})$ down to $5.9\times 10^{-12}\text{ pc}$) versus dynamic Barnes–Hut ($\theta = 0.40$, stalling at $\sim 2.6\times 10^{-6}\text{ pc}$). **(b)** Wang, Nitadori & Makino (2020) eccentric hierarchical triple ($e_{\mathrm{out}} = 0.99$, $3.7\times 10^5$ inner orbits over $1{,}600\text{ yr}$): discrete outer-pericentre ZLK torque impulses ($P_{\mathrm{out}} \approx 54\text{ yr}$) driving $1 - e_{\mathrm{in}}^{\max} = 3.6\times 10^{-3}$, with SDAR slow-down matching plain LogH across all $1{,}600\text{ yr}$. **(c)** Full 1–3.5PN eccentric $10 + 10\,M_\odot$ spinning BH–BH inspiral circularisation $e_r(a/R_S)$ across three initial eccentricities ($e_0 = 0.79, 0.48, 0.21$) matching Peters (1964) down to the $a = 10\,R_S$ merger horizon.

![7-channel energy ledger torture test, booked vs unbooked conservation, and 302-body GPU-MSTAR relativistic IMBH cusp](code_paper_figs/fig2_ledger_torture.png)

**(a)** Cumulative booked energy channels ($|E_{\mathrm{merge}}|$, $|E_{\mathrm{gw}}|$, $|E_{\mathrm{escape}}|$, $|E_{\mathrm{pn}}|$, $|E_{\mathrm{sse}}|$) in an unsoftened $N = 10^5$, $f_{\mathrm{bin}} = 100\%$ evolved Kroupa cluster (`PN_ORDER = 63`, live Vink SSE + Fryer remnants + Hobbs natal kicks + stellar/BH mergers). **(b)** Global conservation residuals over time: while open-system physical mass loss, mergers, and GW radiation shift the raw N-body energy $|E_{\mathrm{bodies}} - E_0|/|E_0|$ to $\sim 0.4$, the booked 7-channel ledger holds $|\Delta E_{\mathrm{ledger}}/E_0| \lesssim 10^{-8}$, angular momentum $|\Delta \mathbf{L}/\mathbf{L}_0| \lesssim 4\times 10^{-12}$, and centre-of-mass velocity drift $|\Delta \mathbf{P}|/M \lesssim 10^{-12}\text{ km s}^{-1}$. **(c)** 302-body relativistic Bahcall–Wolf IMBH cusp ($2\times 500\,M_\odot$ spinning IMBHs + $300$ stars) integrated on the GPU via Kokkos MSTAR (`ENABLE_MSTAR=ON`), holding $|\Delta E_{\mathrm{ledger}}/E_0| \lesssim 10^{-12}$ and $|\Delta \mathbf{L}/\mathbf{L}_0| \lesssim 10^{-15}$.

![Direct head-to-head collisional core-collapse comparison on identical 32k Kroupa + 20% binary initial conditions](code_paper_figs/fig3_petar_vs_rumi_core_collapse.png)

**(a)** Structural evolution (half-mass radius $r_{50\%}$, top-5% heavy-star half-mass radius $r_{50\%,\mathrm{heavy}}$, and Casertano–Hut 6-NN core radius $r_c$) on a shared-Hamiltonian unsoftened $N = 32{,}768$, $f_{\mathrm{bin}} = 20\%$ Kroupa Plummer cluster comparing `RUMI++ Pure N²`, `RUMI++ FMM + N²`, and public `PeTar` ($\theta = 0.3$). **(b)** Cumulative relative energy error $|\Delta E(t)/E_0|$ through mass segregation, core collapse, and hard-binary burning (`PeTar` stalls at $t \approx 0.5\text{ Myr}$ when a strongly perturbed $a = 3.8\times 10^{-6}\text{ pc}$ binary-binary encounter hits `step-limit-ar = 10^6`). **(c)** Total linear momentum drift $|\Delta \mathbf{P}(t)|/M$ ($\lesssim 10^{-11}\text{–}10^{-9}\text{ km s}^{-1}$ in `RUMI++` vs $\sim 0.2\text{ km s}^{-1}$ in `PeTar`) and angular momentum residual $|\Delta \mathbf{L}(t)/\mathbf{L}_0|$.

![Cross-code throughput, 8-GPU strong scaling, and continuous per-kernel wall-time scaling on NVIDIA A100](code_paper_figs/fig4_speed_scaling_memory.png)

**(a)** Collisional star-cluster throughput ($\mathrm{Myr\,day^{-1}}$, unsoftened Kroupa Plummer with $f_{\mathrm{bin}} = 10\%$) on identical MPCDF Raven `4× NVIDIA A100-SXM4-40GB + 72 Xeon cores` nodes comparing `RUMI++ Pure N²`, `RUMI++ FMM(12, 6) + N²` (crossing over `Pure N²` above $N = 10^6$ and reaching $N = 3.2\times 10^6$), and public `PeTar` ($\theta = 0.3$ and $\theta = 0$, which drops to $3.38\text{ Myr day}^{-1}$ at $N = 3.2\times 10^5$—$10\times$ slower than `RUMI++`—as dense subsystem workload saturates host SDAR). **(b)** Multi-GPU strong scaling $S(N_{\mathrm{GPU}})$ from `1` to `8× A100` across two Raven nodes ($5.33\times$ at $N = 10^6$ `Pure N²`). **(c)** Continuous per-kernel wall time per outer step ($\mathrm{s\,step^{-1}}$) across direct $N^2$ (`Force + Grad`, $\propto N^2$), `FMM(12, 6)` (`P2P + M2L + jerk`), 0-ULP `PointTree + TidalTree`, and regularised `Subsystems` ($\propto N$).

![Young massive cluster Pure N^2 vs FMM(12,6) twins and hierarchical PISN-gap BH mergers](code_paper_figs/fig5_ymc_imbh_twins.png)

**(a)** Structural radii ($r_c$, $r_{10\%}$, $r_{50\%}$) of a dense $N = 65{,}536$, $f_{\mathrm{bin}} = 50\%$ young massive cluster comparing `Pure N²` (solid curves) and `FMM(12, 6)` (dashed curves) twins with live SSE, natal kicks, and `1–3.5PN` relativistic dynamics. **(b)** Maximum compact-remnant mass $M_{\max}(t)$ showing dynamical assembly across the pair-instability mass gap ($45\text{–}120\,M_\odot$, dotted lines) into the intermediate-mass black hole regime ($135\,M_\odot$).

![Host-coupled librumi.a embedded star-cluster assembly, feedback gas-potential expulsion, and Heggie-Hills binary survival](code_paper_figs/fig9_gas_expulsion_cluster.png)

**(a)** Host-coupled `librumi.a` embedded star-cluster assembly ($N = 32{,}768$ stars, $f_{\mathrm{bin}} = 100\%$ Kroupa IMF, $M_{\mathrm{cloud}} = 6\times 10^4\,M_\odot$, $\epsilon_\star = 0.30$): sequential star spawning over $0\text{–}0.5\text{ Myr}$ (`set_particles`, `E_set`), embedded dense phase (`0.5–1.0 Myr`), and exponential feedback gas-potential expulsion at $t = 1.0\text{ Myr}$ (`kick`, `W_kick`, $\tau_{\mathrm{exp}} = 0.10\text{ Myr}$). **(b)** Host-coupled conservation residuals over $5\text{ Myr}$, comparing the unbooked body-energy drift $|E_{\mathrm{bodies}} - E_{\mathrm{set}}|/E_{\mathrm{ref}}$ against the closed host-coupled ledger $|\Delta E_{\mathrm{ledger}}|/E_{\mathrm{ref}} \approx 5.2\times 10^{-6}$, $|\Delta \mathbf{L}|/L_0$, and $|\Delta \mathbf{P}|/M$. **(c)** Binary semi-major axis distribution $\mathrm{d}N_b/\mathrm{d}\log_{10}(a/\mathrm{AU})$ at birth ($N_b = 16{,}384$) versus $t = 5.0\text{ Myr}$ bound cluster remnant and unbound halo across the Heggie–Hills hard/soft boundary.

![Escape velocity vs ZAMS stellar mass and cumulative unbound/runaway OB and BH distributions at t = 5 Myr](code_paper_figs/fig10_gas_expulsion_runaways.png)

**(a)** Asymptotic escape speed $v_\infty$ versus initial stellar mass $m_{\mathrm{ZAMS}}$ of all unbound stars and compact remnants at $t = 5.0\text{ Myr}$, separating the low-velocity gas-expulsion halo ($v_\infty \lesssim 10\text{ km s}^{-1}$) from high-velocity dynamical 3/4-body OB and BH runaways ($v_\infty > 30\text{ km s}^{-1}$, dotted threshold, reaching $220\text{ km s}^{-1}$). **(b)** Continuous complementary cumulative unbound fraction $f(> v_\infty)$ stratified by ZAMS mass ($< 2\,M_\odot$, $2\text{–}8\,M_\odot$, $\ge 8\,M_\odot$ OB stars, and black holes), demonstrating preferential dynamical ejection of massive stars and compact remnants.

---

## Capabilities and validation status

Following LUNA's convention, **validated** means asserted by an automated CTest gate independent of RUMI++'s own truncation error (exact analytical/published identities, theoretical convergence order, bitwise equivalence across execution paths, Enzyme automatic-differentiation identities, or agreement with KETJU / original C MSTAR); **regression pin** means a test pins RUMI++'s measured accuracy (~$1.3\times$ measured error on a physical problem or cluster cut-out from [docs/CASES.md](docs/CASES.md)); **experimental** means opt-in and under active development.

| Capability | Verification gate | Status |
|---|---|---|
| **4th-order HHS-FSI & FSI field integration** (`src/integrator/`) | $\mathcal{O}(\eta^4)$ convergence (`frost4_e09`, `frost4_e099`, `planets_fsi`); `grad_force_consistency` vs $\nabla(\frac{1}{2}\sum m|\mathbf{a}|^2)$; Enzyme $M^T J M = J$ symplecticity & time-reversibility (`enzyme_symp_fsi`) | **validated** |
| **Exact octree-pruned time-step & neighbour search** (`dt_tree`, `src/gravity/tree.cpp`) | Bitwise identical `dt`, neighbour lists and `FLYBY_CM_EPS` tidal bounds against $O(N^2)$ kernels (`tree_dt_*`, `dt-tree-bench`, runtime `NBODY_CHECK_TREE_DT=1`) | **validated** (bitwise) |
| **Host-subtree dispatch & MPI multi-rank determinism** (`host_subtree.cpp`, `distributed_forces.cpp`) | Trajectory & diagnostic parity (`host_subtree_*`, `mpi_1v2`, `rankcount_*`; fixed 64-block triangle PE reduction independent of rank count) | **validated** |
| **2-body universal-variable Kepler drift** (`src/collisional/kepler.cpp`) | Machine round-off through circular, elliptic, parabolic and hyperbolic orbits (`kepler_drift_unit`, `kepler_near_parabolic`, `enzyme_symp_kepler`) | **validated** |
| **LogH + GBS & SDAR few-body regularisation** ($N \le 8$, `logh*.cpp`, `gbs.cpp`) | Reversibility, invariants & GBS noise floor (`logh_symplectic`, `gbs_eta_floor`, `enzyme_logh_step`); Wang+2020 ZLK triple & cluster fly-bys (`sdar_kozai_triple`, `sdar_f3_flyby`) | **validated** / **regression pin** (cluster cut-outs) |
| **Implicit Gauss-IRK regularised step** (`gauss_irk.cpp`) | Exact symplectic 2-body & $2+2$ quadruple tests (`gauss_irk`, `gauss_irk_quad22`) | **validated** |
| **Secular binaries & hierarchical triples** (`secular.cpp`, `secular_triple_step.cpp`) | Hamilton's equations of the orbit-averaged quadrupole/octupole + PN Hamiltonian, frame invariance (`secular_pn`, `secular_triple`) | **validated** |
| **1PN–3.5PN & BH spin dynamics** (`post_newtonian*.cpp`) | 1PN Einstein–Infeld–Hoffmann energy (`pn1_energy_consistency`), Blanchet 2–3.5PN flux balance & circular frequency (`pn_highorder`), cached-geometry bitwise parity (`pn_geom_bitwise`), Kidder 1995 spin-orbit/spin-spin Poisson brackets (`spin_pn_consistency`, `spin_precession`), Peters (1964) $e(f_{\mathrm{GW}})$ to $3.7\times 10^{-11}$ (`gw_merger`), GW recoil (`gw_recoil_unit`) | **validated** |
| **29 KETJU reference benchmarks via `librumi.a`** (`tests/mstar_reference/`) | Orbit, PN precession, spin evolution,GW inspiral & merger benchmarks through the public host-library API (`ctest -L ketju_reference`: 29/29 pass) | **validated** |
| **Optional Kokkos GPU MSTAR module** ($8 < N \le 1024$, `extern/mstar`, `ENABLE_MSTAR=ON`) | Round-off parity with the C MSTAR library (`mstar_compare_c`, bitwise for $N=2$) and LogH (`mstar_vs_logh`); 300-star IMBH Bahcall–Wolf cusp (`mstar_imbh_cusp300`: $|\Delta E/E_0| \le 1.4\times 10^{-11}$) | **validated** (core) / **regression pin** (cluster cusps) |
| **Single-star evolution, natal kicks, TDEs & 7-channel energy ledger** (`sse.cpp`, `runtime_sse.cpp`, `mergers.cpp`) | Hurley+2000 + VMS winds (`sse_vms_unit`), Fryer 2012 rapid/delayed remnants & ECSN/PPISN (`natal_kicks_*`, `fryer_rapid_gap`), TDEs (`coll_tde_*`), multi-level mergers (`mergers_gpu_path`), ledger conservation (`sse_books`, `tidal_energy_books`) | **validated** (unit & ledger identities) / **regression pin** (ensembles) |
| **HDF5 restarts & LUNA-compatible snapshots** (`src/io/restart.cpp`, `snapshot.cpp`) | Bit-identical continuation across all collisional/PN/SDAR/MPI modes (`restart_*`); Gadget/LUNA HDF5 snapshot round-trip (`snapshot_roundtrip`, `luna_reader`) | **validated** (bitwise) |
| **Adversarial & cluster stall case register** (`docs/CASES.md` C1–C31) | 30+ real 20k–200k cluster cut-outs and adversarial 3/4-body corners replayed in CTest (`c19_*`, `c21_*`, `c24_*`, `adv_kozai_triple`, `cmtide_*`) | **regression pin** |
| **Spherical-harmonics Fast Multipole Method (`USE_FMM`, `src/gravity/fmm.cpp`)** | Spectral $p$- & $\theta$-convergence, round-off momentum conservation, and $\mathcal{O}(\Delta t^4)$ FSI / `HHS-FSI` scaling down to the $\epsilon_{\mathrm{FMM}}(\theta, p)$ multipole/MAC floor (`fmm_unit`, `fmm_fsi`, `fmm_hhs_collisional`; formal proofs & mathematical analysis in companion repo `fmm-fsi-lean`) | **experimental** |
| **External MSTAR continuous tide (`NBODY_MSTAR_TIDE`)** | Embedded-group tide (`mstar_imbh_cusp_tide`); off by default in collisional cluster runs (see [research_notes/rumi-cpp/docs/LIT_AUDIT_LARGE_N.md](https://github.com/Ulli1991/research_notes/blob/main/rumi-cpp/docs/LIT_AUDIT_LARGE_N.md)) | **experimental** |

---

## Building

Requires a C++17 compiler (Kokkos 5.0 enables C++20), CMake $\ge 3.16$, and a Kokkos 5.0 installation configured for the target backend (`CUDA`, `HIP`, `SYCL`, or `OpenMP`/`Serial`).

```bash
git clone https://github.com/Ulli1991/rumi-cpp.git && cd rumi-cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DKokkos_ROOT=/path/to/kokkos
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure -j$(nproc)
```

### CMake options

| Option | Default | Description |
|---|---|---|
| `ENABLE_COLLISIONAL` | `ON` | Unsoftened collisional $N$-body: subsystems (LogH/GBS, SDAR, Kepler, secular), 1–3.5PN, spins, mergers, TDEs, runtime SSE |
| `ENABLE_MSTAR` | `OFF` | Link optional Kokkos GPU MSTAR regulariser (`extern/mstar` submodule, **GPLv3**) for $N > 8$ groups ([docs/MSTAR.md](docs/MSTAR.md)) |
| `BUILD_RUMI_LIBRARY` | `OFF` | Build & install `librumi.a`, `rumi_lib.h` and `rumi-lib.mk` for host hydro codes ([docs/LIBRARY.md](docs/LIBRARY.md)) |
| `USE_MPI` | `ON` (if found) | MPI parallelisation (auto-detected; GPU-aware MPI probed automatically at runtime; sub-communicator safe in library mode) |
| `USE_NCCL` | `ON` (if found) | Per-particle device allgathers over NCCL on multi-GPU CUDA + MPI builds |
| `USE_HDF5` | `ON` (if found) | Bit-exact HDF5 restart files and single-file GADGET-4/GIZMO/LUNA snapshots |
| `RUMI_KETJU_REFERENCE_TESTS` | `ON` | Build & register the 29 KETJU reference tests (`ctest -L ketju_reference`) when `ENABLE_COLLISIONAL=ON` |
| `RUMI_ENZYME_TESTS` | `OFF` | Build Enzyme LLVM-18 AD symplecticity & Hamiltonian gradient tests ([docs/ENZYME.md](docs/ENZYME.md)) |
| `LUNA_PYTHON` | empty | Python interpreter with `luna` installed, enabling the `luna_reader` HDF5 snapshot compatibility test |

### Multi-GPU CUDA + MPI collisional build (e.g. MPCDF Raven)

```bash
module load gcc/13 cuda/12.6 openmpi_gpu/5.0 hdf5-serial/1.14.1

cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release \
  -DKokkos_ROOT=$HOME/kokkos-cuda-mpi
cmake --build build-mpi -j$(nproc)
```

---

## Running standalone

```bash
./build/rumi --config config.txt
# or multi-GPU / multi-rank:
mpirun -np <ngpus> ./build-mpi/rumi --config config.txt
```

All 165 configuration keys have a single source of truth in `src/core/params.cpp` and are documented in [docs/CONFIG.md](docs/CONFIG.md) (verified in CTest by `scripts/gen_config_md.py --check`). Unknown keys are rejected at startup so typos never silently fall back to defaults, and every run writes its effective configuration to `run_params.txt`.

### Restart files and LUNA-compatible snapshots (HDF5)

| Config key | Default | Meaning |
|---|---|---|
| `RESTART_INTERVAL` | `0` | Write `restart_<step>.h5` every $N$ top-level steps (`0`: off) and at run end |
| `WALLTIME_LIMIT` | `0` | Hours; write a restart file cleanly before Slurm expiry (also triggered by `SIGUSR1`, e.g. `sbatch --signal=USR1@600`) |
| `RESTART_DIR`, `RESTART_KEEP` | `.`, `2` | Output directory and rolling count of complete restart files retained |
| `RESTART_FILE` | empty | Resume from file (same as `--restart <file>`), `latest`, or `auto` (resume if present, else start fresh) |
| `SNAPSHOT_INTERVAL` | `0` | Write `<SNAPSHOT_DIR>/snapdir_NNN/<SNAPSHOT_BASE>_NNN.0.hdf5` every $N$ steps |
| `SNAPSHOT_POTENTIAL` | `true` | Include exact $O(N^2)$ gravitational potential per particle in snapshots |

Continuation from `restart_<step>.h5` is **bit-identical** to an uninterrupted run across binaries, triples, PN spins, SDAR, SSE, mergers and MPI (`ctest -R restart_`). Snapshots use the Gadget/LUNA HDF5 schema (`Header`, `PartType4` stars, `PartType5` black holes, `units`), readable directly via LUNA's `read_snapshot`.

---

## Host-code library coupling (`librumi.a`)

With `-DBUILD_RUMI_LIBRARY=ON -DENABLE_COLLISIONAL=ON`, RUMI++ installs a self-contained C++ static library (`lib/librumi.a`), a Kokkos-free public header (`include/rumi_lib.h`, `RUMI_LIB_API_VERSION = 3`), and a Makefile snippet (`rumi-lib.mk`) for hydro + star-formation host codes such as **GIZMO** (`STARS_INTEGRATED_BY_RUMI` in GIZMO-Stella):

```bash
cmake -S . -B build-lib -DCMAKE_BUILD_TYPE=Release \
  -DKokkos_ROOT=/path/to/kokkos \
  -DENABLE_COLLISIONAL=ON -DUSE_MPI=ON -DUSE_HDF5=ON \
  -DBUILD_RUMI_LIBRARY=ON -DCMAKE_INSTALL_PREFIX=/path/to/rumi-install
cmake --build build-lib --target rumi -j$(nproc) && cmake --install build-lib
```

Key properties of the coupled interface (full details in [docs/LIBRARY.md](docs/LIBRARY.md)):
- **Sub-communicator safe:** `attach_comm(MPI_Comm)` binds RUMI++ to a dedicated subset of host MPI ranks without touching `MPI_COMM_WORLD`.
- **Exact host-coupling ledger:** Host momentum kicks (`kick`), coordinate shifts (`shift`), stellar wind/feedback mass updates (`set_mass`), and star spawns/removals (`set_particles`) book their exact mechanical energy jumps (`W_kick`, `E_sse`, `E_set`) so $E_{\mathrm{bodies}} + E_{\mathrm{books}} - W_{\mathrm{kick}} - E_{\mathrm{set}}$ remains conserved to integration tolerance.
- **Spins, mergers & bit-exact standalone replay:** `set_spins` / `get_spins` propagate dimensionless BH spin vectors $\boldsymbol{\chi}$ and relativistic merger-remnant spins; `merger_events` reports coalesced slots to the host; `save_state` / `load_state` embed RUMI++'s exact subsystem state in host restarts; `dump_ic` exports any coupled step for bit-identical standalone replay.

---

## Documentation map

- [docs/CLAIMS.md](docs/CLAIMS.md) — Claim-by-claim verification matrix mapping every capability in `README.md` to its CTest gate (`file:line`) and caveats.
- [docs/CONFIG.md](docs/CONFIG.md) — Complete auto-verified reference for all 165 `config.txt` parameters.
- [docs/LIBRARY.md](docs/LIBRARY.md) — Host-code coupling API (`rumi_lib.h`, API v3), GIZMO build instructions and GPU rank binding.
- [docs/MSTAR.md](docs/MSTAR.md) — Optional Kokkos GPU MSTAR subsystem module (`extern/mstar`, $N > 8$ groups and IMBH cusps).
- [docs/ENZYME.md](docs/ENZYME.md) — Enzyme LLVM-18 automatic-differentiation tests for symplecticity ($M^T J M = J$) and force/energy consistency.
- [docs/CASES.md](docs/CASES.md) — Register of 31 cluster stall/conservation cases, root causes, fixes and ledger replay workflow (`scripts/replay_ledger.py`).
- [docs/ADVERSARY.md](docs/ADVERSARY.md) — Automated adversarial few-body search for conservation and runtime corners.
- [docs/PAIRWISE_SPLITTING.md](docs/PAIRWISE_SPLITTING.md), [research_notes/rumi-cpp/docs/LIT_AUDIT_LARGE_N.md](https://github.com/Ulli1991/research_notes/blob/main/rumi-cpp/docs/LIT_AUDIT_LARGE_N.md) & [docs/VIPER_1E8_ARCHITECTURE.md](docs/VIPER_1E8_ARCHITECTURE.md) — Architecture and literature audit for scaling collisional $N$-body to $N = 10^6\text{–}10^8$ (formal 4th-order FMM/FSI derivations & Lean 4 proofs live in companion repo `fmm-fsi-lean`).

### Method references

1. Rantala, Naab & Springel (2021), *FROST: momentum-conserving hierarchical time integration*, [MNRAS 502, 5546](https://doi.org/10.1093/mnras/stab057).
2. Rantala et al. (2023), *BIFROST: simulating star clusters with regularised subsystems and post-Newtonian dynamics*, [MNRAS 522, 5180](https://doi.org/10.1093/mnras/stad1360).
3. Wang, Nitadori & Makino (2020), *SDAR: slow-down algorithmic regularization*, [MNRAS 493, 3398 / arXiv:2002.07938](https://arxiv.org/abs/2002.07938).
4. Hurley, Pols & Tout (2000), *Comprehensive analytic formulae for stellar evolution*, [MNRAS 315, 543](https://doi.org/10.1046/j.1365-8711.2000.03426.x).
5. Barnes & Hut (1986), *A hierarchical $\mathcal{O}(N \log N)$ force-calculation algorithm*, [Nature 324, 446](https://doi.org/10.1038/324446a0).
6. Blanchet (2014), *Gravitational radiation from post-Newtonian sources and inspiralling compact binaries*, [Living Rev. Relativ. 17, 2](https://doi.org/10.12942/lrr-2014-2).
7. Rantala, Pihajoki, Mannerkoski, Johansson & Naab (2020), *MSTAR — a fast parallelized algorithmically regularized integrator*, [MNRAS 492, 4131](https://doi.org/10.1093/mnras/staa084).
8. Mannerkoski et al. (2023), *KETJU: resolving supermassive black hole dynamics in galaxy simulations*, [MNRAS 524, 4062](https://doi.org/10.1093/mnras/stad2089).
