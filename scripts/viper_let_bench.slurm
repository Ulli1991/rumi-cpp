#!/bin/bash
#SBATCH -J rumi-viper-let
#SBATCH -p apudev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:4
#SBATCH --time=00:14:00
#SBATCH -o rumi_viper_let_%j.out
#SBATCH -e rumi_viper_let_%j.err

# ==============================================================================
# MPCDF Viper-GPU (4x AMD Instinct MI300A APUs / node, gfx942, 512 GB coherent HBM3)
# Out-of-tree HIP + MPI + MSTAR build, CTest suite, and 4-APU LET-FMM + HHS_CC benchmark
# (Complies with Viper rules: <= 15 min on apudev/apu, out-of-tree build in /tmp/$USER)
# ==============================================================================
set -euo pipefail

module load amd rocm cmake hdf5-mpi || true

REPO_DIR="${RUMI_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
KOKKOS_PREFIX="${KOKKOS_ROOT:-$WORK/local/kokkos-hip-gfx942}"
BUILD_DIR="/tmp/${USER}/rumi-build-viper-hip"
RUN_DIR="/tmp/${USER}/rumi-run-viper-${SLURM_JOB_ID:-local}"

export OMP_NUM_THREADS=6
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export HSA_XNACK=1

echo "=== [1/4] Out-of-tree CMake HIP + MPI + MSTAR build in ${BUILD_DIR} ==="
cmake -S "${REPO_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=hipcc \
  -DKokkos_ROOT="${KOKKOS_PREFIX}" \
  -DUSE_MPI=ON \
  -DUSE_HDF5=ON \
  -DENABLE_COLLISIONAL=ON \
  -DENABLE_MSTAR=ON

cmake --build "${BUILD_DIR}" -j 24

echo "=== [2/4] Single-APU & 4-APU MPI unit + LET-FMM verification ==="
"${BUILD_DIR}/fmm-test"
"${BUILD_DIR}/domain-particles-test"
srun -n 4 --gpus-per-task=1 "${BUILD_DIR}/domain-particles-test"

mkdir -p "${RUN_DIR}"

echo "=== [3/4] 4-APU Spatial DomainParticles + LET-FMM Benchmark (N = 1,048,576) ==="
cat > "${RUN_DIR}/let_1m.cfg" <<'EOF'
TEST_CASE          = plummer
INTEGRATOR         = fsi
DOMAIN_DECOMP      = true
USE_FMM            = true
FMM_ORDER          = 8
FMM_THETA          = 0.45
FMM_N_LEAF         = 128
FMM_THRESHOLD      = 1024
COLLISIONAL        = false
SOFTENING_PC       = 2e-3
SOFTENING_KERNEL   = spline
PLUMMER_N          = 1048576
PLUMMER_M_TOTAL    = 500000
PLUMMER_R_HALF     = 1.5
PLUMMER_SEED       = 42
DT_MAX_MYR         = 2e-3
TOTAL_TIME_MYR     = 6e-3
PRINT_INTERVAL     = 1
EOF
srun -n 4 --gpus-per-task=1 "${BUILD_DIR}/rumi" --config "${RUN_DIR}/let_1m.cfg"

echo "=== [4/4] 4-APU Collisional Star Cluster Benchmark (PRESET = large_cluster, N = 262,144, 20% binaries) ==="
cat > "${RUN_DIR}/coll_262k.cfg" <<'EOF'
TEST_CASE          = plummer
PRESET             = large_cluster
COLLISIONAL        = true
SOFTENING_PC       = 0
PLUMMER_N          = 262144
PLUMMER_M_TOTAL    = 128000
PLUMMER_R_HALF     = 1.0
PLUMMER_MASS_DIST  = kroupa
BINARY_FRAC        = 0.20
BINARY_A_MIN_AU    = 0.5
BINARY_A_MAX_AU    = 200
FMM_ORDER          = 8
FMM_THETA          = 0.5
FMM_N_LEAF         = 128
FMM_THRESHOLD      = 32768
FMM_MIN_FAR_SEP_PC = 0.1
DT_MAX_MYR         = 1e-4
TOTAL_TIME_MYR     = 2e-4
PRINT_INTERVAL     = 1
PROFILING          = detailed
EOF
NBODY_MSTAR=1 srun -n 4 --gpus-per-task=1 "${BUILD_DIR}/rumi" --config "${RUN_DIR}/coll_262k.cfg"

echo "=== Viper-GPU MI300A verification & benchmark complete ==="
