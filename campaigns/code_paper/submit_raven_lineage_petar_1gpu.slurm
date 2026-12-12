#!/bin/bash
#SBATCH -J rumi-lin-pt1g
#SBATCH -p gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=120000
#SBATCH --time=08:00:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_lineage_petar_1g_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_lineage_petar_1g_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
ulimit -s unlimited

BASE=/ptmp/uli/rumi-paper-out/sim_lineage
PETAR_BIN=/ptmp/uli/public-nbody/petar-install/bin/petar

mkdir -p "$BASE/petar_theta03" "$BASE/petar_theta00"

if [[ ! -s "$BASE/petar_theta03/wall_seconds.txt" ]]; then
  echo "--- [1/2] Starting PeTar (theta = 0.3) on 1x A100 ($(date)) ---"
  t0=$(date +%s.%N)
  (
    cd "$BASE/petar_theta03"
    CUDA_VISIBLE_DEVICES=0 OMP_STACKSIZE=256M OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
      "$PETAR_BIN" \
        -u 1 -b 3277 -T 0.3 --stellar-evolution 0 --detect-interrupt 0 \
        -t 15.0 -o 0.25 -i 1 -a 0 -f data "$BASE/shared_32k_fb20_petar.input" > run.log 2>&1
  )
  t1=$(date +%s.%N)
  python3 -c "print(f'{float($t1)-float($t0):.3f}')" > "$BASE/petar_theta03/wall_seconds.txt"
  echo "--- PeTar (theta = 0.3) done in $(cat "$BASE/petar_theta03/wall_seconds.txt") s ---"
fi

if [[ ! -s "$BASE/petar_theta00/wall_seconds.txt" ]]; then
  echo "--- [2/2] Starting PeTar (theta = 0.0 exact direct) on 1x A100 ($(date)) ---"
  t0=$(date +%s.%N)
  (
    cd "$BASE/petar_theta00"
    CUDA_VISIBLE_DEVICES=0 OMP_STACKSIZE=256M OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
      "$PETAR_BIN" \
        -u 1 -b 3277 -T 0.0 --stellar-evolution 0 --detect-interrupt 0 \
        -t 15.0 -o 0.25 -i 1 -a 0 -f data "$BASE/shared_32k_fb20_petar.input" > run.log 2>&1
  )
  t1=$(date +%s.%N)
  python3 -c "print(f'{float($t1)-float($t0):.3f}')" > "$BASE/petar_theta00/wall_seconds.txt"
  echo "--- PeTar (theta = 0.0) done in $(cat "$BASE/petar_theta00/wall_seconds.txt") s ---"
fi

MPLCONFIGDIR=/tmp/mpl /mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 \
  /u/uli/cpp-nbody/campaigns/code_paper/analyze_and_plot_fig3_lineage.py \
  "$BASE" /u/uli/cpp-nbody/code_paper_figs
