#!/bin/bash
#SBATCH -J rumi-f4-petar
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=01:15:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_f4_petar_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_f4_petar_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
ulimit -s unlimited

echo "================================================================"
echo "SIM-BENCH-N (4x A100): Rebuilt PeTar (theta=0.3, 0) + Target-Sliced RUMI++ FMM+N^2"
echo "Host: $(hostname)  Job: $SLURM_JOB_ID  Date: $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "================================================================"

OUT=/ptmp/uli/rumi-paper-out/sim_bench
mkdir -p "$OUT/logs" "$OUT/petar_ics"
BIN=/ptmp/uli/rumi-opt/build-cuda/rumi
PETAR_BIN=/ptmp/uli/public-nbody/petar-install/bin/petar
PETAR_INIT=/ptmp/uli/public-nbody/petar-install/bin/petar.init
PY=/mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3

run_with_vram() {
  local name="$1"
  shift
  local log="$OUT/logs/${name}.log"
  local vrf="$OUT/logs/${name}.vram"
  rm -f "$vrf"
  (
    while true; do
      nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits >> "$vrf" 2>/dev/null || true
      sleep 0.20
    done
  ) &
  local mp=$!
  local rc=0
  "$@" > "$log" 2>&1 || rc=$?
  kill "$mp" 2>/dev/null || true
  wait "$mp" 2>/dev/null || true
  local peak=0
  if [[ -s "$vrf" ]]; then peak=$(sort -n "$vrf" | tail -n 1); fi
  echo "[${name}] rc=${rc} peak_gpu0_vram=${peak} MiB ($(date +%H:%M:%S))"
}

write_rumi_cfg() {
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
      # True GPU PRESET = large_cluster production crossover (FMM_THRESHOLD = 262144, all_depths)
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
      # Pure depth-0 FMM(12,6) curve across N >= 32k..3.2M for Panel (b)/(c) FMM kernel & multi-GPU scaling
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

# =========================================================================
# 1. Rebuilt PeTar (theta = 0.3 & theta = 0.0) on 4x A100 + 72 cores
# =========================================================================
echo "=== [1/3] PeTar (theta=0.3 & theta=0.0) 4x A100 Ladder ==="
DT_SOFT="0.0009765625"
for n in 10000 32000 100000 320000 1000000; do
  rh=$($PY -c "m=0.5*${n}; print(f'{2.55*(m/1e4)**0.24:.4f}')")
  nb=$(( n / 20 ))
  ic_dir="$OUT/petar_ics/N${n}"
  if [[ ! -f "$ic_dir/petar.input" ]]; then
    /usr/bin/python3.11 /u/uli/cpp-nbody/campaigns/code_paper/gen_shared_lineage_ic.py "$ic_dir" "$n" "$rh" 0.10
    "$PETAR_INIT" -s bse -f "$ic_dir/petar.input" "$ic_dir/shared_32k_fb20_petar_raw.dat" > /dev/null
  fi
  if [[ "$n" -le 32000 ]]; then
    t_sim="0.0078125"
  elif [[ "$n" -le 100000 ]]; then
    t_sim="0.005859375"
  elif [[ "$n" -le 320000 ]]; then
    t_sim="0.00390625"
  else
    t_sim="0.0029296875"
  fi

  for th_pair in "0.3:petar_t03" "0.0:petar_t00"; do
    th="${th_pair%%:*}"; tag="${th_pair##*:}"
    pdir="$OUT/logs/4g_N${n}_${tag}_dir"
    rm -rf "$pdir"
    mkdir -p "$pdir"
    echo "--- PeTar 4xA100 N=${n} theta=${th} ($(date +%H:%M:%S)) ---"
    t0=$(date +%s.%N)
    (
      cd "$pdir"
      OMP_STACKSIZE=256M OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
        srun -n 4 --cpus-per-task=18 "$PETAR_BIN" \
          -u 1 -b "$nb" -T "$th" -s "$DT_SOFT" --stellar-evolution 0 --detect-interrupt 0 \
          -t "$t_sim" -o "$DT_SOFT" -w 3 -i 1 -a 0 -f data "$ic_dir/petar.input" > "../4g_N${n}_${tag}.log" 2>&1
    )
    t1=$(date +%s.%N)
    $PY -c "
import numpy as np
from pathlib import Path
pdir = Path('$pdir')
st = np.loadtxt(pdir / 'data.status', skiprows=1)
assert st.ndim == 2 and len(st) >= 3, f'PeTar data.status has too few rows: {st.shape}'
t_sim_act = float(st[-1, 0] - st[0, 0])
de = abs(float(st[-1, 8])) / max(abs(float(st[0, 11])), 1e-30)
prof_p = pdir / 'data.prof.rank.0'
if prof_p.exists():
    pr = np.loadtxt(prof_p, skiprows=1)
    if pr.ndim == 1: pr = pr[None, :]
    use_rows = pr[1:] if len(pr) >= 2 else pr
    step_wall = float(np.median(use_rows[:, 4]))
    dt_step = t_sim_act / max(float(np.sum(pr[:, 2])), 1.0)
    myr_day = dt_step * 86400.0 / max(step_wall, 1e-9)
    wall_s = float(np.sum(pr[:, 2] * pr[:, 4]))
else:
    wall_s = float('$t1') - float('$t0')
    myr_day = t_sim_act * 86400.0 / max(wall_s, 1e-9)
Path('$OUT/logs/4g_N${n}_${tag}.timing').write_text(f't_sim={t_sim_act:.8f} wall_s={wall_s:.4f} myr_day={myr_day:.4f} de={de:.3e}\n')
print(f'[OK] N=${n} ${tag}: t_sim={t_sim_act:.6f} Myr, steady myr_day={myr_day:.3f}, |dE/E0|={de:.3e}, rows={len(st)}')
"
  done
done

# =========================================================================
# 2. Target-Sliced RUMI++ FMM+N^2 (FMM_THRESHOLD = 262144, TREE_DT_MIN_N = 32768)
#    1, 2, 4x A100 Strong Scaling (N=100k, 1M) & 4x A100 N-Ladder (100k..3.2M)
# =========================================================================
echo "=== [2/3] Target-Sliced RUMI++ FMM+N^2 1/2/4-GPU Strong Scaling ==="
for ng in 1 2 4; do
  for spec in "100000:5:fmm_pure" "1000000:3:fmm_prod" "1000000:3:fmm_pure"; do
    n="${spec%%:*}"; rest="${spec#*:}"; st="${rest%%:*}"; mode="${rest##*:}"
    cfg="$OUT/logs/${ng}g_N${n}_${mode}.cfg"
    write_rumi_cfg "$n" "$st" "$mode" "$cfg"
    if [[ "$ng" == "1" ]]; then
      run_with_vram "${ng}g_N${n}_${mode}" env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=18 "$BIN" --config "$cfg"
    else
      run_with_vram "${ng}g_N${n}_${mode}" env OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
        srun -n "$ng" --cpus-per-task=18 --gres=gpu:a100:"$ng" "$BIN" --config "$cfg"
    fi
  done
done

echo "=== [3/3] Target-Sliced RUMI++ FMM+N^2 4x A100 N-Ladder (32k..3.2M) ==="
for spec in "32000:5:fmm_pure" "100000:5:fmm_prod" "320000:4:fmm_prod" "320000:4:fmm_pure" "2000000:3:fmm_prod" "3200000:3:fmm_prod"; do
  n="${spec%%:*}"; rest="${spec#*:}"; st="${rest%%:*}"; mode="${rest##*:}"
  cfg="$OUT/logs/4g_N${n}_${mode}.cfg"
  write_rumi_cfg "$n" "$st" "$mode" "$cfg"
  run_with_vram "4g_N${n}_${mode}" env OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 4 --cpus-per-task=18 "$BIN" --config "$cfg"
done

$PY /u/uli/cpp-nbody/campaigns/code_paper/collect_raven_benchmarks.py "$OUT"
MPLCONFIGDIR=/tmp/mpl $PY /u/uli/cpp-nbody/campaigns/code_paper/plot_fig4_benchmarks.py "$OUT/raven_bench.json" /u/uli/cpp-nbody/code_paper_figs
echo "=== SIM-BENCH-N (4x A100) COMPLETE $(date) ==="
