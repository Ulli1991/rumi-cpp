#!/bin/bash
#SBATCH -J rumi-app2-nsc
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=18:00:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_app2_nsc_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_app2_nsc_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial

CFG="/u/uli/cpp-nbody/campaigns/code_paper/config_sim_app2_nsc_262k_imbh.txt"
BIN=/ptmp/uli/rumi-opt/build-cuda-mstar/rumi
WORK=/ptmp/uli/rumi-paper-out/sim_app2_nsc_262k_imbh
mkdir -p "$WORK/restarts" "$WORK/snapshots"
cp -f "$CFG" "$WORK/config.txt"

cd "$WORK"
export OMP_NUM_THREADS=18
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export NBODY_MSTAR=1

srun -n 4 --cpus-per-task=18 "$BIN" --config config.txt | tee -a run.log
