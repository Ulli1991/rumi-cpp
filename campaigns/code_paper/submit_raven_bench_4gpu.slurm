#!/bin/bash
#SBATCH -J rumi-sim-bench4g
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=01:45:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_bench4g_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_bench4g_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
ulimit -s unlimited

echo "================================================================"
echo "SIM-BENCH-N & SIM-SCALE (1x & 4x A100 + PeTar Head-to-Head)"
echo "Host: $(hostname)  Job: $SLURM_JOB_ID  Date: $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "================================================================"

OUT=/ptmp/uli/rumi-paper-out/sim_bench
mkdir -p "$OUT/logs" "$OUT/petar_ics"
BIN=/ptmp/uli/rumi-opt/build-cuda/rumi
PETAR_BIN=/u/uli/petar/bin/petar
PETAR_INIT=/u/uli/petar/bin/petar.init

# Measure peak GPU0 memory while running command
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

# Write BIFROST Sec 4.3 / App A config:
# SCIC r_h = 2.55 pc * (M / 1e4 Msun)^0.24 (handled automatically by PLUMMER_R_HALF = mass_size!),
# Kroupa M = 0.5 * N Msun, f_bin = 0.10 (0.5 - 200 AU), unsoftened collisional, ETA_GRAD=ETA_JERK=0.1, DT_MAX=1e-3 Myr
write_bifrost_cfg() {
  local n="$1" steps="$2" mode="$3" fb="$4" file="$5"
  local m_tot=$(( n / 2 ))
  local t_myr
  t_myr=$(python3 -c "print(f'{${steps}*1e-3:.6g}')")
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
BINARY_FRAC        = ${fb}
BINARY_A_MIN_AU    = 0.5
BINARY_A_MAX_AU    = 200.0
ETA_GRAD           = 0.1
ETA_JERK           = 0.1
DT_MAX_MYR         = 1e-3
TOTAL_TIME_MYR     = ${t_myr}
PRINT_INTERVAL     = 1
PROFILING          = detailed
EOF
  case "$mode" in
    n2)
      cat >> "$file" <<'EOF'
PRESET             = cluster
FLYBY_CM_VELOCITY  = true
TIDAL_FLOOR_ADAPT  = true
USE_FMM            = false
HHS_CC             = true
HHS_CC_MIN         = 32
EOF
      ;;
    d0slow)
      cat >> "$file" <<'EOF'
PRESET             = large_cluster
USE_FMM            = true
FMM_THRESHOLD      = 8192
FMM_HHS_MODE       = depth0_slow
FMM_ORDER          = 12
FMM_GRAD_ORDER     = 6
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
EOF
      ;;
    fmm_all)
      cat >> "$file" <<'EOF'
PRESET             = large_cluster
USE_FMM            = true
FMM_THRESHOLD      = 8192
FMM_HHS_MODE       = all_depths
FMM_ORDER          = 12
FMM_GRAD_ORDER     = 6
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
EOF
      ;;
    let_all)
      cat >> "$file" <<'EOF'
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
EOF
      ;;
  esac
}

# 1. 1x A100 BIFROST Sec. 4.3 N-ladder (10k, 32k, 100k, 320k, 1M, 2M, 3.2M)
echo "=== [1/5] 1x A100 BIFROST N-Ladder ==="
for spec in "10000:6" "32000:6" "100000:5" "320000:4" "1000000:2" "2000000:2"; do
  n="${spec%%:*}"; st="${spec##*:}"
  for mode in n2 d0slow fmm_all; do
    # Skip 2M pure N^2 on 1 GPU to keep wall time tight (~200s/step); run d0slow + fmm_all at 2M!
    if [[ "$n" == "2000000" && "$mode" == "n2" ]]; then continue; fi
    cfg="$OUT/logs/1g_N${n}_${mode}.cfg"
    write_bifrost_cfg "$n" "$st" "$mode" "0.10" "$cfg"
    run_with_vram "1g_N${n}_${mode}" env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=18 "$BIN" --config "$cfg"
  done
done
# Also 3.2M FMM+N^2 on 1x A100 for VRAM curve
cfg="$OUT/logs/1g_N3200000_fmm_all.cfg"
write_bifrost_cfg 3200000 2 fmm_all "0.10" "$cfg"
run_with_vram "1g_N3200000_fmm_all" env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=18 "$BIN" --config "$cfg"

# 2. 2x A100 Strong-Scaling points at N=100k and N=1M
echo "=== [2/5] 2x A100 Strong Scaling (N=100k & N=1M) ==="
for mode in n2 d0slow; do
  cfg="$OUT/logs/2g_N100000_${mode}.cfg"
  write_bifrost_cfg 100000 5 "$mode" "0.10" "$cfg"
  run_with_vram "2g_N100000_${mode}" env OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 2 --cpus-per-task=18 --gres=gpu:a100:2 "$BIN" --config "$cfg"
done
for mode in n2 fmm_all; do
  cfg="$OUT/logs/2g_N1000000_${mode}.cfg"
  write_bifrost_cfg 1000000 3 "$mode" "0.10" "$cfg"
  run_with_vram "2g_N1000000_${mode}" env OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 2 --cpus-per-task=18 --gres=gpu:a100:2 "$BIN" --config "$cfg"
done

# 3. 4x A100 (1 Full Raven Node = Exact BIFROST Rantala+ 2023 Fig. 7 Hardware!) N-Ladder:
#    N in {10k, 32k, 100k, 320k, 1M, 2M, 3.2M, 10M}
echo "=== [3/5] 4x A100 Full-Node BIFROST N-Ladder (10k -> 10M) ==="
for spec in "10000:8" "32000:6" "100000:6" "320000:5" "1000000:3" "2000000:3" "3200000:2"; do
  n="${spec%%:*}"; st="${spec##*:}"
  for mode in n2 d0slow fmm_all let_all; do
    if [[ "$mode" == "let_all" && "$n" -lt 1000000 ]]; then continue; fi
    if [[ "$mode" == "n2" && "$n" -gt 2000000 ]]; then continue; fi
    cfg="$OUT/logs/4g_N${n}_${mode}.cfg"
    write_bifrost_cfg "$n" "$st" "$mode" "0.10" "$cfg"
    run_with_vram "4g_N${n}_${mode}" env OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
      srun -n 4 --cpus-per-task=18 "$BIN" --config "$cfg"
  done
done
# N = 10^7 (10 MILLION STARS) FMM+N^2 & LET-FMM on 4x A100 (2 steps)
for mode in fmm_all let_all; do
  cfg="$OUT/logs/4g_N10000000_${mode}.cfg"
  write_bifrost_cfg 10000000 2 "$mode" "0.10" "$cfg"
  run_with_vram "4g_N10000000_${mode}" env OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores \
    srun -n 4 --cpus-per-task=18 "$BIN" --config "$cfg"
done

# 4. Synchronized NBODY_KERNEL_PROFILE=1 Runs on 4x A100 (1M f_bin=10% N^2 & FMM+N^2 vs 100k f_bin=100% N^2)
echo "=== [4/5] Synchronized NBODY_KERNEL_PROFILE=1 Breakdown ==="
for mode in n2 fmm_all; do
  cfg="$OUT/logs/kprof_4g_1M_fb10_${mode}.cfg"
  write_bifrost_cfg 1000000 2 "$mode" "0.10" "$cfg"
  OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores NBODY_KERNEL_PROFILE=1 NBODY_FMM_STATS=1 \
    srun -n 4 --cpus-per-task=18 "$BIN" --config "$cfg" > "$OUT/logs/kprof_4g_1M_fb10_${mode}.log" 2>&1
done
cfg="$OUT/logs/kprof_4g_100k_fb100_n2.cfg"
write_bifrost_cfg 100000 3 n2 "1.00" "$cfg"
OMP_NUM_THREADS=18 OMP_PROC_BIND=spread OMP_PLACES=cores NBODY_KERNEL_PROFILE=1 \
  srun -n 4 --cpus-per-task=18 "$BIN" --config "$cfg" > "$OUT/logs/kprof_4g_100k_fb100_n2.log" 2>&1

# 5. Live PeTar (theta=0.3 & theta=0.0) Benchmark Ladder on the IDENTICAL 4x A100 + 72-core Raven Node!
#    Matching BIFROST Sec 4.3 SCIC parameters: M = 0.5*N, r_h = 2.55*(M/1e4)^0.24 pc, f_bin = 10% (0.5-200 AU)
echo "=== [5/5] Live PeTar (theta=0.3 & theta=0.0) Benchmark Ladder on 4x A100 ==="
for n in 10000 32000 100000 320000 1000000; do
  rh=$(python3 -c "m=0.5*${n}; print(f'{2.55*(m/1e4)**0.24:.4f}')")
  nb=$(( n / 20 ))
  ic_dir="$OUT/petar_ics/N${n}"
  /usr/bin/python3.11 /u/uli/cpp-nbody/campaigns/code_paper/gen_shared_lineage_ic.py "$ic_dir" "$n" "$rh" 0.10
  "$PETAR_INIT" -s bse -f "$ic_dir/petar.input" "$ic_dir/shared_32k_fb20_petar_raw.dat" > /dev/null
  # Simulate t_sim Myr (0.05 Myr for N<=100k, 0.015625 Myr for N>=320k) and measure steady-state Myr/day!
  t_sim="0.0625"
  if [[ "$n" -ge 320000 ]]; then t_sim="0.015625"; fi
  for th_pair in "0.3:petar_t03" "0.0:petar_t00"; do
    if [[ "$n" -ge 1000000 && "${th_pair%%:*}" == "0.0" ]]; then t_sim_use="0.0078125"; else t_sim_use="$t_sim"; fi
    th="${th_pair%%:*}"; tag="${th_pair##*:}"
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

echo "=== SIM-BENCH-N (4-GPU) COMPLETE $(date) ==="
