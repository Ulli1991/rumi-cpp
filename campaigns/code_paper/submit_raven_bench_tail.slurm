#!/bin/bash
#SBATCH -J rumi-bench-tail
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=02:30:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_bench_tail_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_bench_tail_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
ulimit -s unlimited

OUT=/ptmp/uli/rumi-paper-out/sim_bench
mkdir -p "$OUT/logs" "$OUT/petar_ics"
BIN=/ptmp/uli/rumi-opt/build-cuda/rumi
PETAR_BIN=/u/uli/petar/bin/petar
PETAR_INIT=/u/uli/petar/bin/petar.init

run_with_vram() {
  local name="$1"
  shift
  local log="$OUT/logs/${name}.log"
  local vrf="$OUT/logs/${name}.vram"
  if [[ -f "$log" ]] && grep -q "Done!" "$log"; then
    echo "[SKIP] ${name} already completed"
    return 0
  fi
  rm -f "$vrf"
  (
    while true; do
      nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits >> "$vrf" 2>/dev/null || true
      sleep 0.25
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

write_bifrost_cfg() {
  local n="$1" steps="$2" mode="$3" fb="$4" file="$5"
  local m_tot=$(( n / 2 ))
  local t_myr
  t_myr=$(python3 -c "print(f'{${steps}*1e-3:.6g}')")
  cat > "$file" <<CFG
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
BINARY_FRAC        = ${fb}
BINARY_A_MIN_AU    = 0.5
BINARY_A_MAX_AU    = 200.0
ETA_GRAD           = 0.1
ETA_JERK           = 0.1
DT_MAX_MYR         = 1e-3
TOTAL_TIME_MYR     = ${t_myr}
PRINT_INTERVAL     = 1
PROFILING          = detailed
CFG
  case "$mode" in
    n2)
      cat >> "$file" <<'CFG'
PRESET             = cluster
FLYBY_CM_VELOCITY  = true
TIDAL_FLOOR_ADAPT  = true
USE_FMM            = false
HHS_CC             = true
HHS_CC_MIN         = 32
CFG
      ;;
    fmm_all)
      cat >> "$file" <<'CFG'
PRESET             = large_cluster
USE_FMM            = true
FMM_THRESHOLD      = 8192
FMM_HHS_MODE       = all_depths
FMM_ORDER          = 12
FMM_GRAD_ORDER     = 6
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
CFG
      ;;
    let_all)
      cat >> "$file" <<'CFG'
PRESET             = large_cluster
DOMAIN_DECOMP      = true
USE_FMM            = true
FMM_THRESHOLD      = 8192
FMM_HHS_MODE       = all_depths
FMM_ORDER          = 12
FMM_GRAD_ORDER     = 6
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
CFG
      ;;
  esac
}

echo "=== [1/3] Synchronized NBODY_KERNEL_PROFILE=1 Breakdown ==="
for mode in n2 fmm_all; do
  log="$OUT/logs/kprof_4g_1M_fb10_${mode}.log"
  if [[ ! -f "$log" ]] || ! grep -q "Done!" "$log"; then
    cfg="$OUT/logs/kprof_4g_1M_fb10_${mode}.cfg"
    write_bifrost_cfg 1000000 2 "$mode" "0.10" "$cfg"
    OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores NBODY_KERNEL_PROFILE=1 NBODY_FMM_STATS=1 \
      srun -n 4 --cpus-per-task=18 "$BIN" --config "$cfg" > "$log" 2>&1
  fi
done
log="$OUT/logs/kprof_4g_100k_fb100_n2.log"
if [[ ! -f "$log" ]] || ! grep -q "Done!" "$log"; then
  cfg="$OUT/logs/kprof_4g_100k_fb100_n2.cfg"
  write_bifrost_cfg 100000 3 n2 "1.00" "$cfg"
  OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores NBODY_KERNEL_PROFILE=1 \
    srun -n 4 --cpus-per-task=18 "$BIN" --config "$cfg" > "$log" 2>&1
fi

echo "=== [2/3] Live PeTar (theta=0.3 & theta=0.0) Benchmark Ladder on 4x A100 ==="
for n in 10000 32000 100000 320000 1000000; do
  rh=$(python3 -c "m=0.5*${n}; print(f'{2.55*(m/1e4)**0.24:.4f}')")
  nb=$(( n / 20 ))
  ic_dir="$OUT/petar_ics/N${n}"
  if [[ ! -f "$ic_dir/petar.input" ]]; then
    /usr/bin/python3.11 /u/uli/cpp-nbody/campaigns/code_paper/gen_shared_lineage_ic.py "$ic_dir" "$n" "$rh" 0.10
    "$PETAR_INIT" -s bse -f "$ic_dir/petar.input" "$ic_dir/shared_32k_fb20_petar_raw.dat" > /dev/null
  fi
  t_sim="0.0625"
  if [[ "$n" -ge 320000 ]]; then t_sim="0.015625"; fi
  for th_pair in "0.3:petar_t03" "0.0:petar_t00"; do
    if [[ "$n" -ge 1000000 && "${th_pair%%:*}" == "0.0" ]]; then t_sim_use="0.0078125"; else t_sim_use="$t_sim"; fi
    th="${th_pair%%:*}"; tag="${th_pair##*:}"
    if [[ -s "$OUT/logs/4g_N${n}_${tag}.timing" ]]; then continue; fi
    pdir="$OUT/logs/4g_N${n}_${tag}_dir"
    mkdir -p "$pdir"
    t0=$(date +%s.%N)
    (
      cd "$pdir"
      OMP_STACKSIZE=128M OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
        srun -n 4 --cpus-per-task=18 "$PETAR_BIN" \
          -u 1 -b "$nb" -T "$th" --stellar-evolution 0 --detect-interrupt 0 \
          -t "$t_sim_use" -o "$t_sim_use" -w 3 -i 1 -a 0 -f data "$ic_dir/petar.input" > "../4g_N${n}_${tag}.log" 2>&1
    ) || true
    t1=$(date +%s.%N)
    python3 -c "ts=float('${t_sim_use}'); dt=float('${t1}')-float('${t0}'); print(f't_sim={ts} wall_s={dt:.3f} myr_day={ts*86400.0/max(dt,1e-6):.3f}')" \
      > "$OUT/logs/4g_N${n}_${tag}.timing"
    cat "$OUT/logs/4g_N${n}_${tag}.timing"
  done
done

# Collect & plot right after kprof + PeTar finish!
/mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 /u/uli/cpp-nbody/campaigns/code_paper/collect_raven_benchmarks.py "$OUT"
MPLCONFIGDIR=/tmp/mpl /mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 /u/uli/cpp-nbody/campaigns/code_paper/plot_fig4_benchmarks.py "$OUT/raven_bench.json" /u/uli/cpp-nbody/code_paper_figs

echo "=== [3/3] 4x A100 N = 10^7 (1 step each, FMM+N^2 & LET-FMM) ==="
for mode in fmm_all let_all; do
  cfg="$OUT/logs/4g_N10000000_${mode}.cfg"
  write_bifrost_cfg 10000000 1 "$mode" "0.10" "$cfg"
  run_with_vram "4g_N10000000_${mode}" env OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 4 --cpus-per-task=18 "$BIN" --config "$cfg"
done

/mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 /u/uli/cpp-nbody/campaigns/code_paper/collect_raven_benchmarks.py "$OUT"
MPLCONFIGDIR=/tmp/mpl /mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 /u/uli/cpp-nbody/campaigns/code_paper/plot_fig4_benchmarks.py "$OUT/raven_bench.json" /u/uli/cpp-nbody/code_paper_figs
