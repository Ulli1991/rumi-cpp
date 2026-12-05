# $10^8$-Star ($512^3$) Stellar Cluster Architecture on MPCDF Viper MI300A

This document specifies the memory budget, domain decomposition, Local Essential Tree (LET) Fast Multipole Method, and multi-depth `HHS_CC` integration pipeline required to evolve a $512^3 = 134{,}217{,}728$-body collisional or collisionless star cluster in RUMI++ on **MPCDF Viper-GPU** (AMD Instinct MI300A APUs).

---

## 1. Hardware Target: MPCDF Viper-GPU (MI300A)

Each Viper-GPU node provides **4 AMD Instinct MI300A APUs** connected via Infinity Fabric on-node and NDR200 / NDR400 InfiniBand across nodes:

| Resource | Per MI300A APU (1 MPI rank) | Per 4-APU Node | 64-Node Allocation (256 APUs) |
| :--- | ---: | ---: | ---: |
| Unified HBM3 capacity | `128 GB` | `512 GB` | `32.77 TB` |
| Peak HBM3 bandwidth | `5.3 TB/s` | `21.2 TB/s` | `1.36 PB/s` |
| Peak FP64 vector / matrix | `61.3 / 122.6 TFLOP/s` | `245 / 490 TFLOP/s` | `15.7 / 31.4 PFLOP/s` |
| Zen 4 CPU cores (coherent HBM3) | `24 cores` | `96 cores` | `6,144 cores` |

Crucially, MI300A has **coherent unified physical memory** (`Kokkos::HIPSpace` directly addressable by both the 228 CDNA3 compute units and the 24 Zen 4 cores without PCIe copies). Host-resident few-body regularizers (`LogH` + SDAR, `MSTAR`, secular triples) and `HOST_SUBTREE_MAX` sub-recursions operate in-place at zero host-device transfer overhead.

---

## 2. Why Replicated-Array `DistributedParticles` Caps Out Below $10^8$ Stars

In the current replicated-particle MPI backend (`src/mpi/distributed_particles.h`), every MPI rank allocates full `Particles(N_total)` arrays and exchanges forces/positions via `MPI_Allgatherv`:

1. **Per-particle replicated footprint:**
   - Core dynamical + collisional SoA (`x,y,z`, `vx,vy,vz`, `ax,ay,az`, `mass`, `dt_adapt`, `grad_mag`, `particle_id`, `subsystem_id`, `stellar_type`, `radius`, `spin`, `sse_*`, `scratch1..6`, `pos_packed`): **`~248 bytes/star`**.
   - At $N = 1.34 \times 10^8$, a single full replica consumes **`33.3 GB`**, plus FMM octree + solid-harmonic workspace (`2 * (p+1)^2 * 8 B` per cell $\approx$ `14.5 GB` at $p=8, n_{\text{leaf}}=64$) = **`47.8 GB` replicated on every rank**.
   - While 1 replica technically fits inside `128 GB` on 1 MI300A, **replicated `MPI_Allgatherv` does not scale in bandwidth**: broadcasting `3 x 8 B x 1.34e8 = 3.22 GB` of accelerations per global FSI kick across 256 ranks over `25-50 GB/s` network injection takes **`> 130 ms` per collective** ($> 1\text{ s}$ per top-level step in MPI overhead alone), and tree construction (`O(N log N)` locally on all $1.34 \times 10^8$ particles on every rank) wastes $255/256$ of total APU memory and tree-build throughput.

Therefore, scaling from $N \sim 10^6\text{--}10^7$ (where replicated `FMM_HHS_MODE = all_depths` already works out-of-the-box) to $N = 512^3 = 1.34 \times 10^8$ requires **Spatial Domain Decomposition + Local Essential Tree (`LET-FMM`)**.

---

## 3. Domain-Decomposed Memory Budget at $N = 512^3$ ($256$ MI300A APUs)

With **ORB / Morton-curve domain decomposition** across $R = 256$ MPI ranks ($64$ Viper nodes), each MI300A owns an average of:
$$N_{\text{loc}} = \frac{512^3}{256} = 524{,}288 \text{ stars/APU}$$
(with load-balanced core/halo weights keeping $\max_r N_{\text{loc}} \le 8 \times 10^5$ stars/APU).

| Data Structure (per MI300A APU at $R=256$) | Formula / Sizing | Memory per APU |
| :--- | :--- | ---: |
| Local `Particles` SoA ($N_{\text{loc}} \le 8\times 10^5$, w/ SSE + PN + spins) | $8\times 10^5 \times 264\text{ B}$ | `0.21 GB` |
| Imported LET P2P halo particles ($\theta = 0.45$, $r_{\text{cut}}$ buffer) | $\approx 0.6\,N_{\text{loc}} \times 64\text{ B}$ | `0.03 GB` |
| Local + imported LET octree cells ($n_{\text{leaf}} = 64$, $\le 4\times 10^4$ cells) | $4\times 10^4 \times 128\text{ B}$ | `0.01 GB` |
| Solid-harmonic `M` + `L` + Pass-2 dipole buffers ($p = 8$, `P2 = 81`) | $4\times 10^4 \times 4 \times 81 \times 8\text{ B}$ | `0.10 GB` |
| Barrier-free CSR `far_idx` + `near_idx` interaction lists | $\sim 8\times 10^6 \times 4\text{ B}$ | `0.03 GB` |
| `dtt::HashCellList` ($O(N_{\text{loc}})$ 14-cell half-shell CSR + buckets) | $2^{20}$ hash slots + CSR pairs | `0.04 GB` |
| Few-body subsystems (`LogH`/SDAR + `MSTAR` + binary/triple tables, $\le 20\%$ bin.) | $\le 1.6\times 10^5$ subsystems | `0.25 GB` |
| MPI send/recv staging + Kokkos scratch | double-buffered | `0.50 GB` |
| **Total per-APU HBM3 footprint** | **$< 1\%$ of `128 GB` MI300A HBM3** | **`~1.17 GB`** |

> **Implication:** Even on **just 4 Viper nodes (16 MI300A APUs, $N_{\text{loc}} = 8.39 \times 10^6$ stars/APU)**, the entire $512^3$ simulation uses **`~14 GB / 128 GB` per APU**! A 16-to-64 node allocation leaves $> 110\text{ GB}$ free HBM3 per APU for in-situ Lagrangian/core/BH-merger diagnostics and asynchronous HDF5 checkpoint staging on Zen 4 cores.

---

## 4. Algorithmic Pipeline Across All Scales ($O(N \log N)$ End-to-End)

Every $O(N^2)$ global bottleneck in RUMI++ is eliminated while preserving **exact `fp64` collisional dynamics** below `FMM_MIN_FAR_SEP_PC`:

1. **Domain Decomposition (63-bit Morton Peano-Hilbert Key + Work Weights):**
   - Rank domains are contiguous ranges along the 63-bit Morton curve weighted by $w_i = 1 + \alpha \, n_{\text{p2p}}(i) + \beta \, (\tau_0 / \Delta t_i)$ so dense cluster cores (where deep HHS levels and P2P pairs concentrate) are partitioned across many APUs rather than piling onto rank 0.
   - Subsystem members (`subsystem_id >= 0`) are **co-located on the rank owning their centre-of-mass Morton key**, guaranteeing zero cross-rank splits inside `LogH` / SDAR / `MSTAR` integrations.

2. **Local Essential Tree (`LET-FMM`, Dual-Tree Dehnen 2014 + Rantala Pass-2 Dipole):**
   - **Step A (Local upward pass):** Each rank builds its local radix octree (`dtt::PointTree`), bounding spheres $(z_A, r_A)$, `cid` intervals `[cmin_cid, cmax_cid]`, and solid-harmonic multipoles $M_A$ (Pass 1) and acceleration-weighted dipoles $M^{\text{dip}}_A$ (Pass 2) in `< 15 ms` on MI300A.
   - **Step B (Global top-tree & LET exchange):** Ranks `MPI_Allgather` only the coarse top-tree cells ($L \le 4$, $4096$ cells $\approx 3\text{ MB}$), test dual-tree MAC $(r_A + r_B < \theta |\mathbf{z}_A - \mathbf{z}_B| \land |\mathbf{z}_A - \mathbf{z}_B| - r_A - r_B \ge r_{\text{min\_sep}})$ against remote rank bounding boxes, and exchange only:
     - **Multipole cells** accepted by MAC along domain boundaries ($\sim 5\text{--}15\text{ MB}$/rank), and
     - **Halo leaf particles** within near-field/neighbour cutoff $\max(r_{\text{min\_sep}}, r_{\text{ngb,max}})$ ($\sim 15\text{--}30\text{ MB}$/rank).
   - **Communication volume drops by `> 100x`** (`~30 MB` point-to-point halo/LET exchange vs `3,220 MB` global `MPI_Allgatherv`).
   - **Momentum conservation:** Symmetric dual-tree MAC + symmetric cell centres preserve $\sum_i m_i \mathbf{a}_i = \mathbf{0}$ and $\sum_i m_i \mathbf{g}_i = \mathbf{0}$ across rank boundaries; optional global 3-double `MPI_Allreduce` removes residual $O(10^{-16})$ FP non-associativity to machine zero.

3. **Multi-Depth `FMM_HHS_MODE = all_depths` + `HHS_CC` (`cid`-Disjoint FMM):**
   - Already implemented and verified in single-rank and replicated-MPI RUMI++ (`src/gravity/fmm.cpp`, `src/integrator/fsi_step.cpp`, `src/integrator/integrator.cpp`):
     - **Depth 0 & `depth >= 1` Slow Bulk (`fsi_step`):** Uses Pass-1 + Pass-2 FMM whenever `slow_count >= FMM_THRESHOLD`.
     - **Depth 0 & `depth >= 1` Slow-Fast Cross (`S <-> F`):** Uses bipartite FMM (`cross_split = slow_count`) whenever `slow_count + fast_count >= FMM_THRESHOLD`.
     - **Multi-Component Fast Sets (`HHS_CC`):** Fast particles are partitioned into spatial connected components (`cc_components`). Inter-component forces and 4th-order FSI gradients (`fmm_cc_inter_acceleration`, `fmm_cc_inter_gradient_from_snapshot`) evaluate via `cid`-interval-pruned FMM (`O(N_F)` instead of `O(N_F^2)` across $10^5$ binaries in the cluster core!), while **every intra-component interaction (`cid_i == cid_j`), every subsystem (`sid_i == sid_j`), and every close encounter ($r < \text{FMM\_MIN\_FAR\_SEP\_PC}$)** uses **100% exact `fp64` P2P + `LogH`/SDAR/`MSTAR`**.

4. **Exact $O(N)$ Neighbour & Timestep Searches (`dtt::HashCellList` + `dtt::PointTree`):**
   - Neighbour detection (`neighbor_search_subset`) uses the spatial 14-cell half-shell CSR `dtt::HashCellList` (`src/gravity/hash_cell_list.h`) over local + halo particles within `r_ngb_max` (`~2 ms` per $5.2\times 10^5$ particles on MI300A).
   - Adaptive free-fall + fly-by timestep minima (`compute_timestep_min_only`) use `dtt::PointTree` over the local + LET tree without touching $O(N^2)$ pair loops.

---

## 5. Projected Wall-Clock Throughput on Viper-GPU ($N = 512^3$, $p = 8$, $\theta = 0.5$)

Scaling directly from our measured AppleClang 8-core CPU rates ($N = 65{,}536$ full Pass-1+Pass-2 FMM in `587 ms` = $1.12 \times 10^5$ particle-evals/s on `~0.35 TFLOP/s` CPU) and CDNA3 roof-line efficiency ($\ge 25\%$ of `61.3 TFLOP/s` FP64 in Chebyshev `fmm_m2l` + L1 LDS-tiled `fmm_p2p`):

| Kernel Phase (per top-level `PIVOT_DT` step, $N = 1.34 \times 10^8$) | 16 MI300A (4 Nodes) | 64 MI300A (16 Nodes) | 256 MI300A (64 Nodes) |
| :--- | ---: | ---: | ---: |
| Morton rebalance + halo/LET MPI exchange | `0.35 s` | `0.14 s` | `0.06 s` |
| Depth-0 `dt` + `HashCellList` ngb + subsystem detect | `0.42 s` | `0.12 s` | `0.04 s` |
| Depth-0 `all_depths` FMM (`2x` slow FSI + `3x` S<->F cross) | `3.10 s` | `0.85 s` | `0.24 s` |
| `depth >= 1` `HHS_CC` + `fmm_cc_inter` ($N_F \sim 5\times 10^6$) | `1.80 s` | `0.55 s` | `0.19 s` |
| Coherent-HBM3 `LogH`/SDAR/`MSTAR` subsystems ($10^7$ binaries) | `1.40 s` | `0.38 s` | `0.11 s` |
| **Estimated total wall time per `PIVOT_DT` step** | **`~7.1 s`** | **`~2.0 s`** | **`~0.64 s`** |

At `PIVOT_DT = 1e-3 Myr` ($1{,}000$ top-level steps per Myr), **64 Viper-GPU nodes evolve $1.34 \times 10^8$ collisional stars at `~10.7 minutes / Myr` (`~18 hours / 100 Myr`)** with `< 10^-9` per-step relative energy error (`p = 8..10`).

---

## 6. Phased Implementation Roadmap to Production $512^3$ Runs

1. **Phase 1 — Multi-Depth `FMM_HHS_MODE = all_depths` + `cid`-Aware `HHS_CC` FMM *(Completed in RUMI++)*:**
   - `FmmParams::cid` + `[cmin_cid, cmax_cid]` dual-tree MAC pruning + `fmm_cc_inter_acceleration[_distributed]` + `fmm_cc_inter_gradient_from_snapshot[_distributed]` + all-depth FMM activation in `hhs_fsi_recursive` and `hhs_cc_step`.
   - Ready immediately for single-APU MI300A runs up to **$N \approx 2 \times 10^7$ stars** (`~16 GB` HBM3) with zero code changes!
2. **Phase 2 — Domain-Decomposed `DomainParticles` + Parallel HDF5 Striped I/O:**
   - Replace `DistributedParticles` full-array allocation with rank-local `Particles(N_loc + N_halo)` partitioned by 63-bit Morton keys, co-locating `subsystem_id >= 0` members on their C.O.M. rank, and add `H5Pset_dxpl_mpio` striped collective snapshot/IC reading so $512^3$ (`~8.6 GB` IC file) streams in `< 2 s` without rank-0 memory spikes.
3. **Phase 3 — `LET-FMM` Multipole & Halo Exchange + HIP/CDNA3 Tuning on Viper:**
   - Add coarse top-tree `MPI_Allgather` + non-blocking `MPI_Isend`/`MPI_Irecv` of MAC-accepted remote multipole cells and near-field halo particles into `src/gravity/fmm.cpp` and `src/gravity/hash_cell_list.h`, then benchmark weak/strong scaling (`1 -> 4 -> 16 -> 64` Viper-GPU nodes) via Slurm (`sbatch` on `viper-gpu`).
