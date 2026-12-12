#!/bin/bash
#SBATCH -J rumi-sim-ledger
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=08:00:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_ledger_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_ledger_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="${SCRIPT_DIR}/config_sim_ledger_100k_fb100.txt"
if [[ ! -f "$CFG" ]]; then
  CFG="/u/uli/cpp-nbody/campaigns/code_paper/config_sim_ledger_100k_fb100.txt"
fi
BIN=/ptmp/uli/rumi-opt/build-cuda-mstar/rumi
WORK=/ptmp/uli/rumi-paper-out/sim_ledger_100k_fb100
mkdir -p "$WORK/restarts" "$WORK/snapshots"
cp -f "$CFG" "$WORK/config.txt"

cd "$WORK"
export OMP_NUM_THREADS=18
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export NBODY_MSTAR=1
export NBODY_EATTR=1
export NBODY_MERGE_CHECK=1

srun -n 4 --cpus-per-task=18 "$BIN" --config config.txt | tee -a run.log

MPLCONFIGDIR=/tmp/mpl /mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 \
  /u/uli/cpp-nbody/campaigns/code_paper/plot_code_paper_apps.py ledger "$WORK" /u/uli/cpp-nbody/code_paper_figs
