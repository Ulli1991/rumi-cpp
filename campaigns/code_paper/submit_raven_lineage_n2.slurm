#!/bin/bash
#SBATCH -J rumi-lin-n2
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=08:00:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_lineage_n2_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_lineage_n2_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial

BASE=/ptmp/uli/rumi-paper-out/sim_lineage
RUMI_BIN=/ptmp/uli/rumi-opt/build-cuda-mstar/rumi

mkdir -p "$BASE/rumi_n2/snapshots" "$BASE/rumi_n2/restarts"
cat > "$BASE/rumi_n2/config.txt" <<EOF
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
DT_MAX_MYR            = 4.0e-3
ETA_FF                = 0.2
ETA_FB                = 0.2
ETA_GRAD              = 0.1
ETA_JERK              = 0.1
ETA_GBS               = 1e-10
FLYBY_CM_VELOCITY     = true
TIDAL_FLOOR_ADAPT     = true
HHS_CC                = true
HHS_CC_MIN            = 32
PRESET                = cluster
USE_FMM               = false
PRINT_INTERVAL        = 25
CLUSTER_DIAG_INTERVAL = 25
SNAPSHOT_INTERVAL     = 62
SNAPSHOT_DIR          = snapshots
RESTART_INTERVAL      = 250
RESTART_DIR           = restarts
RESTART_FILE          = auto
PROFILING             = on
EOF

t0=$(date +%s.%N)
(
  cd "$BASE/rumi_n2"
  OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 4 --cpus-per-task=18 "$RUMI_BIN" --config config.txt > run.log 2>&1
)
t1=$(date +%s.%N)
python3 -c "print(f'{float($t1)-float($t0):.3f}')" > "$BASE/rumi_n2/wall_seconds.txt"
MPLCONFIGDIR=/tmp/mpl /mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 /u/uli/cpp-nbody/campaigns/code_paper/analyze_and_plot_fig3_lineage.py \
  "$BASE" /u/uli/cpp-nbody/code_paper_figs
