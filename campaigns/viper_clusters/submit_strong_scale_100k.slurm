#!/bin/bash -l
#SBATCH --job-name=rumi_scale_100k
#SBATCH --partition=apu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --time=02:00:00
#SBATCH --signal=USR1@600
#SBATCH --export=NONE
#SBATCH --output=rumi_scale_100k_%j.out
#SBATCH --error=rumi_scale_100k_%j.err
# ---------------------------------------------------------------------------
# Campaign 3: N = 100,000 Kroupa + 20% binaries strong-scaling benchmark
# across 1, 2, and 4 AMD MI300A APUs (2 Viper-GPU nodes x 2 MI300A APUs/node,
# 24 Zen4 host threads per APU) with PROFILING = true (profile.jsonl).
# ---------------------------------------------------------------------------

set -euo pipefail

module purge
module load gcc/14 rocm/7.1 openmpi_gpu/5.0 hdf5-serial/1.14.1

export HSA_XNACK=1
export UCX_UNIFIED_MODE=y
export OMP_NUM_THREADS=24
export OMP_PROC_BIND=spread
export OMP_PLACES=threads

export NBODY_MSTAR=1
export NBODY_MSTAR_CROSSOVER=48

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SLURM_SUBMIT_DIR:-.}/config_strong_scale_100k.txt" ]]; then
    CAMPAIGN_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
    CAMPAIGN_DIR="${SCRIPT_DIR}"
fi

WORK_ROOT="${WORK_ROOT:-/ptmp/${USER}/rumi_viper}"
EXE="${RUMI_EXE:-${WORK_ROOT}/build-viper-mi300a/nbody-kokkos}"
BENCH_ROOT="${RUN_DIR:-${WORK_ROOT}/runs/strong_scale_100k}"
CFG_SRC="${CAMPAIGN_DIR}/config_strong_scale_100k.txt"

if [[ ! -x "${EXE}" ]]; then
    echo "ERROR: nbody-kokkos binary not found at ${EXE}. Submit build_viper_mi300a.slurm first." >&2
    exit 1
fi

mkdir -p "${BENCH_ROOT}"

run_arm() {
    local napus="$1"
    local nnodes="$2"
    local ntasks_per_node="$3"
    local gpus_per_node="$4"
    local arm_dir="${BENCH_ROOT}/apu_${napus}"

    mkdir -p "${arm_dir}/restarts" "${arm_dir}/snapshots"
    cp -f "${CFG_SRC}" "${arm_dir}/config.txt"

    echo "=== Strong scaling arm: ${napus} MI300A APU(s) (${nnodes} node(s) x ${ntasks_per_node} rank/node) ==="
    (
        cd "${arm_dir}"
        srun --nodes="${nnodes}" \
             --ntasks="${napus}" \
             --ntasks-per-node="${ntasks_per_node}" \
             --cpus-per-task=24 \
             --gres="gpu:${gpus_per_node}" \
             --cpu-bind=cores \
             "${EXE}" --config config.txt --kokkos-map-device-id-by=mpi_rank >> run.log 2>&1 &
        SRUN_PID=$!
        trap 'kill -USR1 "${SRUN_PID}" 2>/dev/null || true' USR1
        wait "${SRUN_PID}"
    )
}

# 1 APU (1 node, 1 rank, 1 MI300A), 2 APUs (1 full node), 4 APUs (2 full nodes)
run_arm 1 1 1 1
run_arm 2 1 2 2
run_arm 4 2 2 2

# Summarise strong scaling & conservation parity across 1, 2, 4 APUs
SUMMARY="${BENCH_ROOT}/strong_scaling_summary.tsv"
python3 - "${BENCH_ROOT}" "${SUMMARY}" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
out_tsv = Path(sys.argv[2])
rows = []
t1 = None
for napus in (1, 2, 4):
    log = (root / f"apu_{napus}" / "run.log").read_text()
    m_wall = re.findall(r"Wall:\s*([0-9.]+)s,\s*Steps:\s*(\d+),\s*([0-9.]+)ms/step", log)
    m_de = re.findall(r"max \|dE/E0\|\s*=\s*([0-9.eE+-]+)", log)
    wall_s, steps, ms_step = (float(m_wall[-1][0]), int(m_wall[-1][1]), float(m_wall[-1][2])) if m_wall else (float("nan"), 0, float("nan"))
    max_de = float(m_de[-1]) if m_de else float("nan")
    if napus == 1:
        t1 = ms_step
    speedup = (t1 / ms_step) if (t1 and ms_step > 0) else float("nan")
    eff = speedup / napus if speedup == speedup else float("nan")
    rows.append((napus, steps, wall_s, ms_step, speedup, eff, max_de))

lines = ["napus\tsteps\twall_s\tms_per_step\tspeedup\tefficiency\tmax_dE_rel"]
for r in rows:
    lines.append(f"{r[0]}\t{r[1]}\t{r[2]:.4f}\t{r[3]:.4f}\t{r[4]:.3f}\t{r[5]:.3f}\t{r[6]:.6e}")
text = "\n".join(lines) + "\n"
out_tsv.write_text(text)
print(text, end="")
PY
