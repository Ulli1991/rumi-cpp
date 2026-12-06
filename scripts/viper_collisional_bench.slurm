#!/bin/bash
#SBATCH -J rumi-viper-coll
#SBATCH --account=mpa_apu
#SBATCH -p apudev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --mem=200G
#SBATCH --time=00:14:00
#SBATCH -o rumi_viper_coll_%j.out
#SBATCH -e rumi_viper_coll_%j.err

# ==============================================================================
# MPCDF Viper-GPU (2x AMD Instinct MI300A APUs / node, gfx942, 48 Zen4 cores)
# 14-Minute `apudev` Collisional Benchmark Matrix (1 APU & 2 APUs on 1 node):
#   - Compares Direct GPU N^2 (`USE_FMM = false`), Lean GPU FMM (`PRESET = large_cluster`
#     -> `FMM_HHS_MODE = depth0_slow`, `FMM_THRESHOLD = 262144`), and Spatial
#     `DOMAIN_DECOMP = true` (`LET-FMM` + `HHS`) at N = 262k, 524k, 1M with the
#     particle-parallel `det_ngb` neighbour search!
#   - For 4 APUs across 2 nodes, submit on `-p apu --nodes=2 --ntasks-per-node=2`.
# ==============================================================================
set -euo pipefail

module load gcc/14 openmpi/4.1 rocm/6.3 hdf5-serial/1.14.1 cmake || true

REPO_DIR="${RUMI_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SCRATCH_BASE="${PTMP:-/tmp}/${USER}"
BUILD_DIR="${RUMI_BUILD_DIR:-${SCRATCH_BASE}/rumi-build-viper-hip}"
RUN_DIR="${SCRATCH_BASE}/rumi-bench-viper-${SLURM_JOB_ID:-local}"

if [[ ! -x "${BUILD_DIR}/rumi" ]]; then
  echo "ERROR: ${BUILD_DIR}/rumi not found. Run 'sbatch scripts/viper_build.slurm' first!" >&2
  exit 1
fi

mkdir -p "${RUN_DIR}"
export HSA_XNACK=1
export NBODY_MSTAR=1

write_common_ic() {
  local n="$1"
  local m_tot=$(( n / 2 ))
  cat <<EOF
TEST_CASE          = plummer
INTEGRATOR         = hhs
COLLISIONAL        = true
SOFTENING_PC       = 0
PLUMMER_N          = ${n}
PLUMMER_M_TOTAL    = ${m_tot}
PLUMMER_R_HALF     = 1.0
PLUMMER_MASS_DIST  = kroupa
PLUMMER_SEED       = 42
BINARY_FRAC        = 0.20
BINARY_A_MIN_AU    = 0.5
BINARY_A_MAX_AU    = 200.0
PN_ORDER           = 31
DT_MAX_MYR         = 1e-4
TOTAL_TIME_MYR     = 2e-4
PRINT_INTERVAL     = 1
PROFILING          = detailed
EOF
}

run_case_logged() {
  local tag="$1"
  local nranks="$2"
  local omp_t="$3"
  local max_sec="$4"
  local cfg_file="${RUN_DIR}/${tag}.cfg"
  local log_file="${RUN_DIR}/${tag}.log"
  echo "--- Running ${tag} (ranks=${nranks}, omp=${omp_t}, cap=${max_sec}s) ---"
  OMP_NUM_THREADS="${omp_t}" OMP_PROC_BIND=spread OMP_PLACES=cores \
    timeout "${max_sec}" srun -n "${nranks}" --gpus-per-task=1 --cpus-per-task="${omp_t}" \
    "${BUILD_DIR}/rumi" --config "${cfg_file}" > "${log_file}" 2>&1 || {
      local rc=$?
      echo "  [WARN] ${tag} exited with code ${rc} (124 = timeout)"
    }
  grep -E "Step [12]:|Step wall|max \|dE/E0\||Max \|dE/E0\||det_ngb" "${log_file}" | tail -n 8 || true
}

# ==============================================================================
# SERIES A: 1x MI300A APU Crossover (N = 262k, 524k, 1M) with particle-parallel det_ngb
# ==============================================================================
for N in 262144 524288 1048576; do
  {
    write_common_ic "${N}"
    cat <<'EOF'
PRESET             = cluster
FLYBY_CM_VELOCITY  = true
TIDAL_FLOOR_ADAPT  = true
USE_FMM            = false
HHS_CC             = true
HHS_CC_MIN         = 32
EOF
  } > "${RUN_DIR}/1apu_N${N}_n2.cfg"
  run_case_logged "1apu_N${N}_n2" 1 24 120

  {
    write_common_ic "${N}"
    cat <<'EOF'
PRESET             = large_cluster
GRAD_FRESH         = true
FMM_ORDER          = 8
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
EOF
  } > "${RUN_DIR}/1apu_N${N}_fmm_d0slow.cfg"
  run_case_logged "1apu_N${N}_fmm_d0slow" 1 24 120
done

# ==============================================================================
# SERIES B: Full-Node 2x MI300A APUs Scaling (N = 262k, 524k, 1M)
#   - Compares 2-APU Direct N^2 vs 2-APU Replicated FMM (depth0_slow) vs 2-APU Spatial LET-FMM HHS!
# ==============================================================================
for N in 262144 524288 1048576; do
  {
    write_common_ic "${N}"
    cat <<'EOF'
PRESET             = cluster
FLYBY_CM_VELOCITY  = true
TIDAL_FLOOR_ADAPT  = true
USE_FMM            = false
HHS_CC             = true
HHS_CC_MIN         = 32
EOF
  } > "${RUN_DIR}/2apu_N${N}_n2.cfg"
  run_case_logged "2apu_N${N}_n2" 2 24 120

  {
    write_common_ic "${N}"
    cat <<'EOF'
PRESET             = large_cluster
GRAD_FRESH         = true
FMM_ORDER          = 8
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
EOF
  } > "${RUN_DIR}/2apu_N${N}_fmm_d0slow.cfg"
  run_case_logged "2apu_N${N}_fmm_d0slow" 2 24 120

  {
    write_common_ic "${N}"
    cat <<'EOF'
PRESET             = large_cluster
DOMAIN_DECOMP      = true
FMM_HHS_MODE       = depth0_slow
GRAD_FRESH         = true
FMM_ORDER          = 8
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_MIN_FAR_SEP_PC = 0.1
EOF
  } > "${RUN_DIR}/2apu_N${N}_let_hhs.cfg"
  run_case_logged "2apu_N${N}_let_hhs" 2 24 120
done

echo "=== SUMMARY TABLE (${RUN_DIR}) ==="
python3 - "${RUN_DIR}" <<'PY'
import glob, os, re, sys
run_dir = sys.argv[1]
print(f"| {'Run':<26} | {'Step 1 (s)':>10} | {'Step 2 (s)':>10} | {'max |dE/E0|':>12} |")
print(f"|{'-'*28}|{'-'*12}|{'-'*12}|{'-'*14}|")
for p in sorted(glob.glob(os.path.join(run_dir, "*.log"))):
    tag = os.path.basename(p)[:-4]
    txt = open(p, errors="replace").read()
    s1 = re.findall(r"Step 1:\s*([0-9.]+)s", txt)
    s2 = re.findall(r"Step 2:\s*([0-9.]+)s", txt)
    de = re.findall(r"[mM]ax \|dE/E0\|\s*[=:]\s*([0-9.eE+-]+)", txt)
    print(f"| {tag:<26} | {(s1[-1] if s1 else 'TIMEOUT'):>10} | {(s2[-1] if s2 else 'TIMEOUT'):>10} | {(de[-1] if de else 'N/A'):>12} |")
PY
