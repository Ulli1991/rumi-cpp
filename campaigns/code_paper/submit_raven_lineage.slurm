#!/bin/bash
#SBATCH -J rumi-sim-lineage
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=02:30:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_lineage_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_lineage_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
ulimit -s unlimited

echo "================================================================"
echo "SIM-LINEAGE (Fig. 3): 2x2 Head-to-Head PeTar vs RUMI++ on 4x A100"
echo "Host: $(hostname)  Job: $SLURM_JOB_ID  Date: $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "================================================================"

BASE=/ptmp/uli/rumi-paper-out/sim_lineage
mkdir -p "$BASE"
RUMI_BIN=/ptmp/uli/rumi-opt/build-cuda-mstar/rumi
if [[ ! -x "$RUMI_BIN" ]]; then
  RUMI_BIN=/ptmp/uli/rumi-opt/build-cuda/rumi
fi
PETAR_BIN=/u/uli/petar/bin/petar
PETAR_INIT=/u/uli/petar/bin/petar.init

# 1. Generate 100% shared multi-mass Kroupa (0.1-30 Msun) + 20% primordial binary IC
#    N = 32,768, r_h = 0.50 pc (t_rh ~ 11 Myr, core collapse t_cc ~ 3-4 Myr), T = 15.0 Myr
/usr/bin/python3.11 /u/uli/cpp-nbody/campaigns/code_paper/gen_shared_lineage_ic.py "$BASE" 32768 0.50 0.20

# Convert raw 7-col PeTar IC into PeTar format (velocities already scaled in gen_shared_lineage_ic.py!)
"$PETAR_INIT" -s bse -f "$BASE/shared_32k_fb20_petar.input" "$BASE/shared_32k_fb20_petar_raw.dat"

# Common RUMI++ config generator (pure point-mass Newtonian gravity: SSE_ENABLED=false, PN_ORDER=0, R=0 in IC)
write_rumi_lineage_cfg() {
  local mode="$1" file="$2"
  cat > "$file" <<EOF
TEST_CASE             = particle_file
IC_FILE               = ${BASE}/shared_32k_fb20_rumi.ic
INTEGRATOR            = hhs
COLLISIONAL           = true
SOFTENING_PC          = 0
SSE_ENABLED           = false
PN_ORDER              = 0
TIDAL_FIELD           = none
R_ESCAPE_RH           = 0
TOTAL_TIME_MYR        = 15.0
DT_MAX_MYR            = 2.0e-3
ETA_FF                = 0.2
ETA_FB                = 0.2
ETA_GRAD              = 0.1
ETA_JERK              = 0.1
ETA_GBS               = 1e-10
FLYBY_CM_VELOCITY     = true
TIDAL_FLOOR_ADAPT     = true
HHS_CC                = true
HHS_CC_MIN            = 32
PRINT_INTERVAL        = 25
CLUSTER_DIAG_INTERVAL = 50
SNAPSHOT_INTERVAL     = 125
SNAPSHOT_DIR          = snapshots
RESTART_INTERVAL      = 500
RESTART_DIR           = restarts
RESTART_FILE          = auto
PROFILING             = on
EOF
  if [[ "$mode" == "n2" ]]; then
    cat >> "$file" <<'EOF'
PRESET                = cluster
USE_FMM               = false
EOF
  else
    cat >> "$file" <<'EOF'
PRESET                = large_cluster
USE_FMM               = true
FMM_THRESHOLD         = 8192
FMM_HHS_MODE          = depth0_slow
FMM_ORDER             = 12
FMM_GRAD_ORDER        = 6
FMM_THETA             = 0.5
FMM_N_LEAF            = 128
FMM_MIN_FAR_SEP_PC    = 0.05
EOF
  fi
}

# 2. Run RUMI++ (Pure N^2) on 4x A100 + 72 cores
mkdir -p "$BASE/rumi_n2/snapshots" "$BASE/rumi_n2/restarts"
write_rumi_lineage_cfg n2 "$BASE/rumi_n2/config.txt"
echo "--- [1/4] Starting RUMI++ (Pure N^2) ($(date)) ---"
t0=$(date +%s.%N)
(
  cd "$BASE/rumi_n2"
  OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 4 --cpus-per-task=18 "$RUMI_BIN" --config config.txt > run.log 2>&1
)
t1=$(date +%s.%N)
python3 -c "print(f'{float($t1)-float($t0):.3f}')" > "$BASE/rumi_n2/wall_seconds.txt"
echo "--- [1/4] RUMI++ (Pure N^2) done in $(cat "$BASE/rumi_n2/wall_seconds.txt") s ---"
tail -n 12 "$BASE/rumi_n2/run.log"

# 3. Run RUMI++ (FMM(12,6) + N^2, depth0_slow + exact FMM-jerk) on 4x A100 + 72 cores
mkdir -p "$BASE/rumi_fmm/snapshots" "$BASE/rumi_fmm/restarts"
write_rumi_lineage_cfg fmm "$BASE/rumi_fmm/config.txt"
echo "--- [2/4] Starting RUMI++ (FMM(12,6) + N^2) ($(date)) ---"
t0=$(date +%s.%N)
(
  cd "$BASE/rumi_fmm"
  OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 4 --cpus-per-task=18 "$RUMI_BIN" --config config.txt > run.log 2>&1
)
t1=$(date +%s.%N)
python3 -c "print(f'{float($t1)-float($t0):.3f}')" > "$BASE/rumi_fmm/wall_seconds.txt"
echo "--- [2/4] RUMI++ (FMM(12,6) + N^2) done in $(cat "$BASE/rumi_fmm/wall_seconds.txt") s ---"
tail -n 12 "$BASE/rumi_fmm/run.log"

# 4. Run PeTar (theta = 0.3 Barnes-Hut tree + P^3T + parallel SDAR, pure gravity --stellar-evolution 0 --detect-interrupt 0)
#    Note: PeTar requires power-of-2 dt_snap / dt_soft alignment; -o 0.25 Myr gives 61 snapshots over 15.0 Myr!
mkdir -p "$BASE/petar_theta03"
echo "--- [3/4] Starting PeTar (theta = 0.3) ($(date)) ---"
t0=$(date +%s.%N)
(
  cd "$BASE/petar_theta03"
  OMP_STACKSIZE=128M OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 4 --cpus-per-task=18 "$PETAR_BIN" \
      -u 1 -b 3277 -T 0.3 --stellar-evolution 0 --detect-interrupt 0 \
      -t 15.0 -o 0.25 -i 1 -a 0 -f data "$BASE/shared_32k_fb20_petar.input" > run.log 2>&1
)
t1=$(date +%s.%N)
python3 -c "print(f'{float($t1)-float($t0):.3f}')" > "$BASE/petar_theta03/wall_seconds.txt"
echo "--- [3/4] PeTar (theta = 0.3) done in $(cat "$BASE/petar_theta03/wall_seconds.txt") s ---"
tail -n 12 "$BASE/petar_theta03/run.log"

# 5. Run PeTar (theta = 0.0 exact O(N^2) CUDA far-field + P^3T + parallel SDAR)
mkdir -p "$BASE/petar_theta00"
echo "--- [4/4] Starting PeTar (theta = 0.0 exact direct) ($(date)) ---"
t0=$(date +%s.%N)
(
  cd "$BASE/petar_theta00"
  OMP_STACKSIZE=128M OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 4 --cpus-per-task=18 "$PETAR_BIN" \
      -u 1 -b 3277 -T 0.0 --stellar-evolution 0 --detect-interrupt 0 \
      -t 15.0 -o 0.25 -i 1 -a 0 -f data "$BASE/shared_32k_fb20_petar.input" > run.log 2>&1
)
t1=$(date +%s.%N)
python3 -c "print(f'{float($t1)-float($t0):.3f}')" > "$BASE/petar_theta00/wall_seconds.txt"
echo "--- [4/4] PeTar (theta = 0.0) done in $(cat "$BASE/petar_theta00/wall_seconds.txt") s ---"
tail -n 12 "$BASE/petar_theta00/run.log"

# 6. Unified snapshot post-processing & Figure 3 generation
MPLCONFIGDIR=/tmp/mpl /usr/bin/python3.11 /u/uli/cpp-nbody/campaigns/code_paper/analyze_and_plot_fig3_lineage.py \
  "$BASE" /u/uli/cpp-nbody/code_paper_figs

echo "=== SIM-LINEAGE COMPLETE $(date) ==="
