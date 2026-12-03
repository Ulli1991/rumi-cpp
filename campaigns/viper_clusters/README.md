# Viper MI300A Collisional Star-Cluster Campaign

End-to-end build, Slurm execution, clean HDF5 checkpoint/restart, and post-processing workflow for **RUMI++** (`nbody-kokkos` + optional Kokkos GPU `MSTAR`) on **MPCDF Viper-GPU** (AMD Instinct MI300A APUs, `gfx942:xnack+`, 2 APUs and 48 Zen4 cores per node).

> **Viper login-node rule:** Login nodes are strictly for editing, `git` staging, and `sbatch` submission. **Never** compile Kokkos/RUMI++, launch `mpirun`/`srun`, or run tests on login nodes—every build, test, and simulation runs inside a Slurm batch allocation.

---

## 1. Stage Sources & Build via Slurm (`build_viper_mi300a.slurm`)

On a Viper login node, initialise the `extern/mstar` submodule and stage the Kokkos 5.0.0 source tree under `/ptmp/$USER/rumi_viper` (compute nodes have no outbound internet):

```bash
git submodule update --init extern/mstar
mkdir -p /ptmp/$USER/rumi_viper
git clone --branch 5.0.0 --depth 1 https://github.com/kokkos/kokkos.git \
    /ptmp/$USER/rumi_viper/kokkos-5.0.0
```

Submit the out-of-tree HIP + OpenMP (`gfx942:xnack+` + `ZEN4`) build and CTest verification job:

```bash
cd campaigns/viper_clusters
sbatch build_viper_mi300a.slurm
# For a cold uncached Kokkos + RUMI++ build + full CTest suite with >15 min margin:
sbatch -p apu1 -t 00:45:00 build_viper_mi300a.slurm
```

What `build_viper_mi300a.slurm` configures and verifies inside the APU allocation:
- Modules: `gcc/14 rocm/7.1 openmpi_gpu/5.0 hdf5-serial/1.14.1 cmake/4.0` (`OMPI_CC=amdclang`, `OMPI_CXX=amdclang++` so host OpenMP and `hipcc` link a single `libomp` runtime).
- **Kokkos 5.0.0** (`$WORK_ROOT/kokkos-5.0.0-hip-gfx942apu`): `-DKokkos_ENABLE_HIP=ON -DKokkos_ENABLE_OPENMP=ON -DKokkos_ARCH_AMD_GFX942_APU=ON -DKokkos_ARCH_ZEN4=ON -DKokkos_ENABLE_IMPL_HIP_MALLOC_ASYNC=OFF` (required for host-accessible `HIPSpace` headers on MI300A unified HBM) with `HSA_XNACK=1`.
- **RUMI++** (`$WORK_ROOT/build-viper-mi300a/nbody-kokkos`): `-DENABLE_COLLISIONAL=ON -DENABLE_MSTAR=ON -DUSE_MPI=ON -DUSE_GPU_AWARE_MPI=ON -DUSE_HDF5=ON`, followed by `ctest --output-on-failure`.

---

## 2. Progressive Star-Cluster Campaigns

All runs execute out-of-tree under `/ptmp/$USER/rumi_viper/runs/<campaign>/` with `HSA_XNACK=1`, `UCX_UNIFIED_MODE=y`, `NBODY_MSTAR=1`, and `--kokkos-map-device-id-by=mpi_rank`.

| Campaign | Config & Slurm script | Physics & MI300A target |
|---|---|---|
| **1. Young Massive Cluster + Binaries** | `config_kroupa_binaries_32k.txt`<br>`submit_kroupa_32k.slurm` | $N = 32{,}768$ Kroupa IMF Plummer cluster ($r_h = 0.8\ \mathrm{pc}$, $Z = 0.1\,Z_\odot$), **50% primordial binaries** (`flatq_massive`), live runtime SSE (`VINK` winds, `FRYER_DELAYED` SNe, `STRONG` PPISN, `ON` ECSN, `hobbs` natal kicks), full 1–3.5PN + BH spins (`PN_ORDER = 63`), `loghalo` galactic tide + $2\,r_J$ Jacobi escapers (1 node, 2 MI300A APUs). |
| **2. Dense Cluster + Spinning IMBH Cusp** | `config_imbh_cusp_64k.txt`<br>`submit_imbh_cusp_64k.slurm` | $N = 65{,}536$ dense cluster ($r_h = 0.6\ \mathrm{pc}$, 15% binaries) + central $1500 + 500\,M_\odot$ spinning IMBH binary ($a = 10^{-4}\ \mathrm{pc}$, $e = 0.6$, $\chi = 0.7$) + 256-star Bahcall–Wolf ($\gamma = 7/4$) cusp integrated on the **MI300A GPU via MSTAR** (`MSTAR_THRESHOLD = 9`, `NBODY_MSTAR_CROSSOVER = 48`), TDEs (`TDE_ACCRETION_FRACTION = 0.5`), 1–3.5PN + spins + GW recoil (1 node, 2 MI300A APUs). |
| **3. 100k Strong-Scaling Benchmark** | `config_strong_scale_100k.txt`<br>`submit_strong_scale_100k.slurm` | $N = 100{,}000$ Kroupa + 20% binaries benchmarked across **1, 2, and 4 MI300A APUs** (2 Viper-GPU nodes) with `PROFILING = true` (`profile.jsonl` bucket breakdowns + `strong_scaling_summary.tsv`). |

Submit any campaign from `campaigns/viper_clusters/`:

```bash
sbatch submit_kroupa_32k.slurm
sbatch submit_imbh_cusp_64k.slurm
sbatch submit_strong_scale_100k.slurm
```

---

## 3. Clean HDF5 Checkpoint & Auto-Restart

Every campaign config and Slurm script pairs two complementary clean-stop mechanisms:
1. **Internal wall-clock guard (`WALLTIME_LIMIT`):** Before starting a new top-level step whose estimated duration would cross `WALLTIME_LIMIT`, `nbody-kokkos` flushes `gw_events.dat`, verifies MPI replica parity, atomically writes `restarts/restart_<step>.h5`, and exits `0`.
2. **Slurm pre-expiry signal (`#SBATCH --signal=USR1@600`):** Sends `SIGUSR1` 10 minutes before the Slurm limit; `nbody-kokkos` catches `SIGUSR1`, completes the active step, writes `restarts/restart_<step>.h5`, and exits cleanly.

Because `RESTART_FILE = auto` is set in all three configs:
- The first submission starts fresh from initial conditions.
- Resubmitting the **exact same** `.slurm` script automatically resumes bit-identically from the newest `restarts/restart_<step>.h5` (truncating `gw_events.dat` cleanly to the checkpoint row count).
- To chain multi-day runs automatically on clean walltime stops, submit with `sbatch --export=ALL,AUTO_CHAIN=1 submit_kroupa_32k.slurm` or Slurm job dependencies (`sbatch --dependency=afterok:<jobid> submit_kroupa_32k.slurm`).

---

## 4. Post-Processing Summary Figure (`plot_viper_clusters.py`)

Generate the 3-panel publication-style summary `cluster_evolution_summary.png` (using `scripts/figstyle.py` verbatim, `FIGSIZE = (6.4, 4.8)` per panel, zero titles, frameless legends, and automated pixel-bbox `assert_no_overlaps` verification):

```bash
MPLCONFIGDIR=/tmp/mpl python3 campaigns/viper_clusters/plot_viper_clusters.py \
    /ptmp/$USER/rumi_viper/runs/imbh_cusp_64k
```

Panels produced in `cluster_evolution_summary.png`:
- **(a)** Lagrange radii ($1\%, 10\%, 50\%, 90\%$) and Casertano–Hut core radius $r_{\mathrm{c}}$ / core collapse ($t_{\mathrm{cc}}$) from `cluster_diag.dat` (or HDF5 snapshot `Header` attributes).
- **(b)** Cumulative stellar collisions (`STELLAR`), tidal disruptions (`TDE`), and relativistic BH mergers (`GW_COAL`/`ISCO`) alongside maximum remnant mass growth $M_{\max}(t)$ from `merger_tree.dat` and `gw_events.dat`.
- **(c)** Booked global conservation residuals $|\Delta E/E_0|$ and $|\Delta L/L_0|$ together with the active physical channels of RUMI++'s 7-channel energy ledger (`E_gw`, `E_merge`, `E_escape`, `E_sse`, `E_pn`, `E_sd`, `E_tidal`).
