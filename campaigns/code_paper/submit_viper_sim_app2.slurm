#!/bin/bash -l
#SBATCH --job-name=rumi_viper_app2_nsc
#SBATCH --partition=apu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --time=20:00:00
#SBATCH --export=NONE
#SBATCH --output=rumi_viper_app2_nsc_%j.out
#SBATCH --error=rumi_viper_app2_nsc_%j.err
# ---------------------------------------------------------------------------
# MPCDF Viper-GPU (2x AMD MI300A APUs): SIM-APP2 Nuclear Cluster + IMBH Cusp (Figs. 7-8)
# ---------------------------------------------------------------------------

set -euo pipefail
module purge
module load gcc/14 rocm/7.1 openmpi_gpu/5.0 hdf5-serial/1.14.1 cmake/4.0

export HSA_XNACK=1
export UCX_UNIFIED_MODE=y
export OMP_NUM_THREADS=24
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export NBODY_MSTAR=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_ROOT="${WORK_ROOT:-/ptmp/${USER}/rumi_viper}"
BIN="${RUMI_BIN:-${WORK_ROOT}/build-viper-mi300a/rumi}"
WORK="${WORK_ROOT}/sim_app2_nsc_262k_imbh"
mkdir -p "$WORK/restarts" "$WORK/snapshots"
cp -f "${SCRIPT_DIR}/config_sim_app2_nsc_262k_imbh.txt" "$WORK/config.txt"

cd "$WORK"
srun -n 2 --cpus-per-task=24 "$BIN" --config config.txt | tee -a run.log
