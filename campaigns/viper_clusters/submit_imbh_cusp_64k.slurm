#!/bin/bash -l
#SBATCH --job-name=rumi_imbh_64k
#SBATCH --partition=apu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@600
#SBATCH --export=NONE
#SBATCH --output=rumi_imbh_64k_%j.out
#SBATCH --error=rumi_imbh_64k_%j.err
# ---------------------------------------------------------------------------
# Campaign 2: N = 65,536 dense cluster + spinning 1500+500 Msun IMBH binary
# + 256-star Bahcall-Wolf (gamma = 7/4) cusp integrated on GPU MSTAR
# (NBODY_MSTAR=1, MSTAR_THRESHOLD=9, NBODY_MSTAR_CROSSOVER=48), TDEs, 3.5PN/spins.
# ---------------------------------------------------------------------------

set -euo pipefail

module purge
module load gcc/14 rocm/7.1 openmpi_gpu/5.0 hdf5-serial/1.14.1

export HSA_XNACK=1
export UCX_UNIFIED_MODE=y
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-24}"
export OMP_PROC_BIND=spread
export OMP_PLACES=threads

# GPU MSTAR dispatch for dense IMBH Bahcall-Wolf cusp (>= 48 bodies on MI300A device)
export NBODY_MSTAR=1
export NBODY_MSTAR_CROSSOVER=48
export NBODY_EATTR=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SLURM_SUBMIT_DIR:-.}/config_imbh_cusp_64k.txt" ]]; then
    CAMPAIGN_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
    CAMPAIGN_DIR="${SCRIPT_DIR}"
fi

WORK_ROOT="${WORK_ROOT:-/ptmp/${USER}/rumi_viper}"
EXE="${RUMI_EXE:-${WORK_ROOT}/build-viper-mi300a/nbody-kokkos}"
RUN_DIR="${RUN_DIR:-${WORK_ROOT}/runs/imbh_cusp_64k}"
CFG_SRC="${CAMPAIGN_DIR}/config_imbh_cusp_64k.txt"

if [[ ! -x "${EXE}" ]]; then
    echo "ERROR: nbody-kokkos binary not found at ${EXE}. Submit build_viper_mi300a.slurm first." >&2
    exit 1
fi

mkdir -p "${RUN_DIR}/restarts" "${RUN_DIR}/snapshots"
cp -f "${CFG_SRC}" "${RUN_DIR}/config.txt"
cd "${RUN_DIR}"

echo "=== Starting / Resuming imbh_cusp_64k (${SLURM_JOB_ID:-local}) at $(date -Is) ===" | tee -a run.log

srun --cpu-bind=cores "${EXE}" \
    --config config.txt \
    --kokkos-map-device-id-by=mpi_rank >> run.log 2>&1 &
SRUN_PID=$!
trap 'kill -USR1 "${SRUN_PID}" 2>/dev/null || true' USR1
wait "${SRUN_PID}"

if [[ "${AUTO_CHAIN:-0}" == "1" ]] && tail -n 30 run.log | grep -q "^STOP: .*restart file written"; then
    echo "=== Walltime/SIGUSR1 checkpoint written; chaining continuation job ===" | tee -a run.log
    sbatch --export=ALL,AUTO_CHAIN=1 "${CAMPAIGN_DIR}/submit_imbh_cusp_64k.slurm"
fi
