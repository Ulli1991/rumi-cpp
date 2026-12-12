#!/bin/bash
#SBATCH -J rumi-scale-8g
#SBATCH -p gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=00:25:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_scale8g_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_scale8g_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial

OUT=/ptmp/uli/rumi-paper-out/sim_bench
mkdir -p "$OUT/logs"
BIN=/ptmp/uli/rumi-opt/build-cuda/rumi
PY=/mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3

echo "================================================================"
echo "SIM-SCALE 8x A100 (2 Raven Nodes) Target-Sliced FMM Strong Scaling"
echo "Hosts: $SLURM_JOB_NODELIST  Job: $SLURM_JOB_ID  Date: $(date)"
echo "================================================================"

write_cfg() {
  local n="$1" steps="$2" mode="$3" file="$4"
  local m_tot=$(( n / 2 ))
  local t_myr
  t_myr=$($PY -c "print(f'{${steps}*1e-3:.6g}')")
  cat > "$file" <<EOF
TEST_CASE          = plummer
INTEGRATOR         = hhs
COLLISIONAL        = true
SOFTENING_PC       = 0
SSE_ENABLED        = false
PN_ORDER           = 63
PLUMMER_N          = ${n}
PLUMMER_M_TOTAL    = ${m_tot}
PLUMMER_R_HALF     = mass_size
PLUMMER_MASS_DIST  = kroupa
PLUMMER_SEED       = 42
BINARY_FRAC        = 0.10
BINARY_A_MIN_AU    = 0.5
BINARY_A_MAX_AU    = 200.0
ETA_GRAD           = 0.1
ETA_JERK           = 0.1
DT_MAX_MYR         = 1e-3
TOTAL_TIME_MYR     = ${t_myr}
PRINT_INTERVAL     = 1
PROFILING          = detailed
TREE_DT_MIN_N      = 32768
EOF
  case "$mode" in
    fmm_prod)
      cat >> "$file" <<'EOF'
PRESET             = large_cluster
USE_FMM            = true
FMM_THRESHOLD      = 262144
FMM_HHS_MODE       = all_depths
FMM_ORDER          = 12
FMM_GRAD_ORDER     = 6
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
EOF
      ;;
    fmm_pure)
      cat >> "$file" <<'EOF'
PRESET             = large_cluster
USE_FMM            = true
FMM_THRESHOLD      = 32000
FMM_HHS_MODE       = depth0_slow
FMM_ORDER          = 12
FMM_GRAD_ORDER     = 6
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
EOF
      ;;
  esac
}

for spec in "100000:5:fmm_pure" "1000000:3:fmm_prod" "1000000:3:fmm_pure"; do
  n="${spec%%:*}"; rest="${spec#*:}"; st="${rest%%:*}"; mode="${rest##*:}"
  cfg="$OUT/logs/8g_N${n}_${mode}.cfg"
  write_cfg "$n" "$st" "$mode" "$cfg"
  OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 8 --cpus-per-task=18 "$BIN" --config "$cfg" > "$OUT/logs/8g_N${n}_${mode}.log" 2>&1
  grep -E "Step [2345]:" "$OUT/logs/8g_N${n}_${mode}.log" || true
done

$PY /u/uli/cpp-nbody/campaigns/code_paper/collect_raven_benchmarks.py "$OUT"
MPLCONFIGDIR=/tmp/mpl $PY /u/uli/cpp-nbody/campaigns/code_paper/plot_fig4_benchmarks.py "$OUT/raven_bench.json" /u/uli/cpp-nbody/code_paper_figs
echo "=== 8-GPU STRONG SCALING COMPLETE $(date) ==="
