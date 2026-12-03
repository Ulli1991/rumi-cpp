#!/bin/bash -l
#SBATCH --job-name=rumi_build_mi300a
#SBATCH --partition=apudev,apu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --export=NONE
#SBATCH --output=rumi_build_mi300a_%j.out
#SBATCH --error=rumi_build_mi300a_%j.err
# ---------------------------------------------------------------------------
# Out-of-tree Kokkos 5.0 (HIP + OpenMP, gfx942 MI300A APU) + RUMI++ build
# and CTest verification on MPCDF Viper-GPU.
#
# Login-node rule: NEVER compile or run tests on Viper login nodes.
# Stage sources on the login node once:
#   git submodule update --init extern/mstar
#   git clone --branch 5.0.0 --depth 1 https://github.com/kokkos/kokkos.git \
#       /ptmp/$USER/rumi_viper/kokkos-5.0.0
# Then submit this Slurm job:
#   sbatch build_viper_mi300a.slurm
# (For a full uncached build + full ctest with >15 min margin:
#   sbatch -p apu1 -t 00:45:00 build_viper_mi300a.slurm)
# ---------------------------------------------------------------------------

set -euo pipefail

module purge
# ROCm 7.1 (avoid 7.2 clang-22 loop-optimiser regression; see Viper bring-up notes)
module load gcc/14 rocm/7.1 openmpi_gpu/5.0 hdf5-serial/1.14.1 cmake/4.0

# Point Open MPI wrappers at ROCm's amdclang/amdclang++ so host OpenMP and
# hipcc device TUs link against a single OpenMP runtime (libomp, not libgomp).
export OMPI_CC="${ROCM_PATH}/llvm/bin/amdclang"
export OMPI_CXX="${ROCM_PATH}/llvm/bin/amdclang++"

# MI300A unified-memory runtime environment (gfx942:xnack+)
export HSA_XNACK=1
export UCX_UNIFIED_MODE=y
export OMP_NUM_THREADS=1
export OMP_PROC_BIND=false

# Resolve repository root from submission directory or explicit RUMI_SRC_DIR
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${RUMI_SRC_DIR:-}" ]]; then
    REPO_ROOT="$(cd "${RUMI_SRC_DIR}" && pwd)"
elif [[ -f "${SLURM_SUBMIT_DIR:-.}/CMakeLists.txt" ]]; then
    REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
elif [[ -f "${SLURM_SUBMIT_DIR:-.}/../../CMakeLists.txt" ]]; then
    REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}/../.." && pwd)"
else
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

WORK_ROOT="${WORK_ROOT:-/ptmp/${USER}/rumi_viper}"
KOKKOS_SRC="${KOKKOS_SRC:-${WORK_ROOT}/kokkos-5.0.0}"
KOKKOS_BUILD_DIR="${KOKKOS_BUILD_DIR:-${WORK_ROOT}/build-kokkos-5.0.0-gfx942apu}"
KOKKOS_PREFIX="${KOKKOS_PREFIX:-${WORK_ROOT}/kokkos-5.0.0-hip-gfx942apu}"
RUMI_BUILD_DIR="${RUMI_BUILD_DIR:-${WORK_ROOT}/build-viper-mi300a}"
JOBS="${SLURM_CPUS_PER_TASK:-24}"

echo "=== Viper MI300A Build Environment ==="
echo "Host          : $(hostname)"
echo "ROCM_PATH     : ${ROCM_PATH}"
echo "REPO_ROOT     : ${REPO_ROOT}"
echo "KOKKOS_PREFIX : ${KOKKOS_PREFIX}"
echo "RUMI_BUILD_DIR: ${RUMI_BUILD_DIR}"
rocm-smi --showproductname || true

if [[ ! -f "${REPO_ROOT}/extern/mstar/CMakeLists.txt" ]]; then
    echo "ERROR: ${REPO_ROOT}/extern/mstar/CMakeLists.txt missing." >&2
    echo "Run 'git submodule update --init extern/mstar' on the login node first." >&2
    exit 1
fi

mkdir -p "${WORK_ROOT}"

# ---------------------------------------------------------------------------
# 1. Build & install Kokkos 5.0 (HIP + OpenMP, MI300A APU gfx942:xnack+ + Zen4)
# ---------------------------------------------------------------------------
if [[ "${REBUILD_KOKKOS:-0}" == "1" ]] || \
   [[ ! -f "${KOKKOS_PREFIX}/lib64/cmake/Kokkos/KokkosConfig.cmake" && \
      ! -f "${KOKKOS_PREFIX}/lib/cmake/Kokkos/KokkosConfig.cmake" ]]; then
    if [[ ! -f "${KOKKOS_SRC}/CMakeLists.txt" ]]; then
        echo "ERROR: Kokkos source tree not found at ${KOKKOS_SRC}." >&2
        echo "Clone Kokkos 5.0.0 on the login node before submitting:" >&2
        echo "  git clone --branch 5.0.0 --depth 1 https://github.com/kokkos/kokkos.git ${KOKKOS_SRC}" >&2
        exit 1
    fi

    # Kokkos 5.0 provides Kokkos_ARCH_AMD_GFX942_APU (xnack+ unified HBM);
    # fall back to Kokkos_ARCH_AMD_GFX942 if an older tree is supplied.
    if grep -q "AMD_GFX942_APU" "${KOKKOS_SRC}/cmake/kokkos_arch.cmake" 2>/dev/null; then
        GFX942_ARCH_FLAG="-DKokkos_ARCH_AMD_GFX942_APU=ON"
    else
        GFX942_ARCH_FLAG="-DKokkos_ARCH_AMD_GFX942=ON"
    fi

    echo "=== Configuring Kokkos (${GFX942_ARCH_FLAG}) ==="
    # IMPL_HIP_MALLOC_ASYNC=OFF is required on MI300A APU: Kokkos marks HIPSpace
    # host-accessible under GFX942_APU and writes allocation headers from the CPU,
    # which hipMallocAsync memory disallows.
    cmake -S "${KOKKOS_SRC}" -B "${KOKKOS_BUILD_DIR}" \
        -DCMAKE_INSTALL_PREFIX="${KOKKOS_PREFIX}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=hipcc \
        -DCMAKE_CXX_STANDARD=20 \
        -DCMAKE_CXX_FLAGS="--offload-arch=gfx942:xnack+ -march=znver4" \
        -DBUILD_SHARED_LIBS=ON \
        -DKokkos_ENABLE_HIP=ON \
        -DKokkos_ENABLE_OPENMP=ON \
        -DKokkos_ENABLE_SERIAL=ON \
        -DKokkos_ARCH_ZEN4=ON \
        "${GFX942_ARCH_FLAG}" \
        -DKokkos_ENABLE_IMPL_HIP_MALLOC_ASYNC=OFF

    cmake --build "${KOKKOS_BUILD_DIR}" -j "${JOBS}"
    cmake --install "${KOKKOS_BUILD_DIR}"
else
    echo "=== Reusing existing Kokkos install at ${KOKKOS_PREFIX} ==="
fi

# ---------------------------------------------------------------------------
# 2. Build RUMI++ out-of-tree (Collisional + GPU MSTAR + ROCm-aware MPI + HDF5)
# ---------------------------------------------------------------------------
echo "=== Configuring RUMI++ out-of-tree in ${RUMI_BUILD_DIR} ==="
cmake -S "${REPO_ROOT}" -B "${RUMI_BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=hipcc \
    -DCMAKE_CXX_FLAGS="--offload-arch=gfx942:xnack+ -march=znver4 -DHDF5_DISABLE_VERSION_CHECK" \
    -DKokkos_ROOT="${KOKKOS_PREFIX}" \
    -DENABLE_COLLISIONAL=ON \
    -DENABLE_MSTAR=ON \
    -DUSE_MPI=ON \
    -DUSE_GPU_AWARE_MPI=ON \
    -DUSE_HDF5=ON

cmake --build "${RUMI_BUILD_DIR}" -j "${JOBS}"

# ---------------------------------------------------------------------------
# 3. Run CTest verification inside the Slurm APU allocation
# ---------------------------------------------------------------------------
echo "=== Running CTest suite on MI300A APU ==="
export NBODY_TEST_TIMEOUT=300
ctest --test-dir "${RUMI_BUILD_DIR}" --output-on-failure -j 4

echo "=== Build and verification complete: ${RUMI_BUILD_DIR}/nbody-kokkos ==="
