#!/bin/bash -l
#SBATCH --job-name=rumi_viper_ledger_app1
#SBATCH --partition=apu
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --time=20:00:00
#SBATCH --export=NONE
#SBATCH --output=rumi_viper_ledger_app1_%j.out
#SBATCH --error=rumi_viper_ledger_app1_%j.err
# ---------------------------------------------------------------------------
# MPCDF Viper-GPU (2x AMD MI300A APU node):
# Runs SIM-LEDGER (Fig. 2, APU 0, --mem=90G) and SIM-APP1-FMM (Fig. 5 twin, APU 1, --mem=90G)
# concurrently side-by-side on 1 Viper node (`--mem=90G` per srun step avoids whole-node lock!).
# ---------------------------------------------------------------------------

set -euo pipefail
module purge
module load gcc/14 rocm/7.1 openmpi_gpu/5.0 hdf5-serial/1.14.1 cmake/4.0

export HSA_XNACK=1
export UCX_UNIFIED_MODE=y

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_ROOT="${WORK_ROOT:-/ptmp/${USER}/rumi_viper}"
BIN="${RUMI_BIN:-${WORK_ROOT}/build-viper-mi300a/rumi}"

W_LED="${WORK_ROOT}/sim_ledger_100k_fb100"
W_AP1="${WORK_ROOT}/sim_app1_ymc_65k_fmm"
mkdir -p "$W_LED/restarts" "$W_LED/snapshots" "$W_AP1/restarts" "$W_AP1/snapshots"
cp -f "${SCRIPT_DIR}/config_sim_ledger_100k_fb100.txt" "$W_LED/config.txt"
cp -f "${SCRIPT_DIR}/config_sim_app1_ymc_65k_fmm.txt" "$W_AP1/config.txt"

(
  cd "$W_LED"
  ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=24 OMP_PROC_BIND=spread OMP_PLACES=cores \
  NBODY_MSTAR=1 NBODY_EATTR=1 NBODY_MERGE_CHECK=1 \
    srun --exact -n 1 --cpus-per-task=24 --gres=gpu:1 --mem=90G "$BIN" --config config.txt >> run.log 2>&1
) &
pid_led=$!

(
  cd "$W_AP1"
  ROCR_VISIBLE_DEVICES=1 OMP_NUM_THREADS=24 OMP_PROC_BIND=spread OMP_PLACES=cores \
  NBODY_MSTAR=1 \
    srun --exact -n 1 --cpus-per-task=24 --gres=gpu:1 --mem=90G "$BIN" --config config.txt >> run.log 2>&1
) &
pid_ap1=$!

wait "$pid_led"
wait "$pid_ap1"
