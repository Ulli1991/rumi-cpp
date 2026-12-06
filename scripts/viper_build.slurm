#!/bin/bash
#SBATCH -J rumi-viper-build
#SBATCH --account=mpa_apu
#SBATCH -p apudev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=00:14:00
#SBATCH -o rumi_viper_build_%j.out
#SBATCH -e rumi_viper_build_%j.err

# ==============================================================================
# MPCDF Viper-GPU (2x AMD Instinct MI300A APUs / node, gfx942, 48 Zen4 cores)
# Persistent Out-of-Tree Build into $PTMP/$USER (falls back to /tmp/$USER)
# + 1-APU and 2-APU unit / LET-FMM smoke checks.
# ==============================================================================
set -euo pipefail

module load gcc/14 openmpi/4.1 rocm/6.3 hdf5-serial/1.14.1 cmake || true

REPO_DIR="${RUMI_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
KOKKOS_PREFIX="${KOKKOS_ROOT:-$HOME/kokkos-hip-apu/install}"
SCRATCH_BASE="${PTMP:-/tmp}/${USER}"
BUILD_DIR="${RUMI_BUILD_DIR:-${SCRATCH_BASE}/rumi-build-viper-hip}"

export OMP_NUM_THREADS=24
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export HSA_XNACK=1

echo "=== [1/2] Out-of-tree CMake HIP + MPI + MSTAR build in ${BUILD_DIR} ==="
cmake -S "${REPO_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=hipcc \
  -DKokkos_ROOT="${KOKKOS_PREFIX}" \
  -DUSE_MPI=ON \
  -DUSE_HDF5=ON \
  -DENABLE_COLLISIONAL=ON \
  -DENABLE_MSTAR=ON

cmake --build "${BUILD_DIR}" --target rumi_exe fmm-test domain-particles-test n2-bench dt-tree-bench -j 24

echo "=== [2/2] Single-APU unit & LET-FMM smoke checks ==="
"${BUILD_DIR}/fmm-test"
"${BUILD_DIR}/domain-particles-test"

echo "=== Build ready at ${BUILD_DIR}/rumi ==="
