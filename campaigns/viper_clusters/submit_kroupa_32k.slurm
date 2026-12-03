#!/bin/bash -l
#SBATCH --job-name=rumi_kroupa_32k
#SBATCH --partition=apu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@600
#SBATCH --export=NONE
#SBATCH --output=rumi_kroupa_32k_%j.out
#SBATCH --error=rumi_kroupa_32k_%j.err
# ---------------------------------------------------------------------------
# Campaign 1: N = 32,768 Kroupa + 50% primordial binaries + live SSE + 3.5PN/spins
# + loghalo tidal field on 1 Viper-GPU node (2 AMD MI300A APUs, 24 Zen4 cores/APU).
#
# Clean HDF5 auto-restart:
#   - Slurm sends SIGUSR1 600 s before walltime expiry (--signal=USR1@600), and
#     WALLTIME_LIMIT = 23.5 h triggers an internal clean checkpoint + exit.
#   - Resubmitting this script (or setting AUTO_CHAIN=1) resumes bit-identically
#     from restarts/restart_<step>.h5 via RESTART_FILE = auto.
# ---------------------------------------------------------------------------

set -euo pipefail

module purge
module load gcc/14 rocm/7.1 openmpi_gpu/5.0 hdf5-serial/1.14.1

export HSA_XNACK=1
export UCX_UNIFIED_MODE=y
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-24}"
export OMP_PROC_BIND=spread
export OMP_PLACES=threads

# Enable Kokkos GPU MSTAR regulariser for N >= MSTAR_THRESHOLD (9) groups
export NBODY_MSTAR=1
export NBODY_MSTAR_CROSSOVER="${NBODY_MSTAR_CROSSOVER:-48}"
export NBODY_EATTR=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SLURM_SUBMIT_DIR:-.}/config_kroupa_binaries_32k.txt" ]]; then
    CAMPAIGN_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
    CAMPAIGN_DIR="${SCRIPT_DIR}"
fi

WORK_ROOT="${WORK_ROOT:-/ptmp/${USER}/rumi_viper}"
EXE="${RUMI_EXE:-${WORK_ROOT}/build-viper-mi300a/nbody-kokkos}"
RUN_DIR="${RUN_DIR:-${WORK_ROOT}/runs/kroupa_32k}"
CFG_SRC="${CAMPAIGN_DIR}/config_kroupa_binaries_32k.txt"

if [[ ! -x "${EXE}" ]]; then
    echo "ERROR: nbody-kokkos binary not found at ${EXE}. Submit build_viper_mi300a.slurm first." >&2
    exit 1
fi

mkdir -p "${RUN_DIR}/restarts" "${RUN_DIR}/snapshots"
cp -f "${CFG_SRC}" "${RUN_DIR}/config.txt"
cd "${RUN_DIR}"

echo "=== Starting / Resuming kroupa_32k (${SLURM_Job_ID:-local}) at $(date -Is) ===" | tee -a run.log

# Forward SIGUSR1 from batch shell to srun step if Slurm signals the batch shell
srun --cpu-bind=cores "${EXE}" \
    --config config.txt \
    --kokkos-map-device-id-by=mpi_rank >> run.log 2>&1 &
SRUN_PID=$!
trap 'kill -USR1 "${SRUN_PID}" 2>/dev/null || true' USR1
wait "${SRUN_PID}"

if [[ "${AUTO_CHAIN:-0}" == "1" ]] && tail -n 30 run.log | grep -q "^STOP: .*restart file written"; then
    echo "=== Walltime/SIGUSR1 checkpoint written; chaining continuation job ===" | tee -a run.log
    sbatch --export=ALL,AUTO_CHAIN=1 "${CAMPAIGN_DIR}/submit_kroupa_32k.slurm"
fi
