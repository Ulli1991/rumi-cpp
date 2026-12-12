#!/bin/bash
#SBATCH -J rumi-app3-4g
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:4
#SBATCH --time=02:00:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_app3_4g_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_app3_4g_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial

OUT=/ptmp/uli/rumi-paper-out/app3_gas_expulsion_4gpu
FIGS=/u/uli/cpp-nbody/code_paper_figs
DRV=/u/uli/cpp-nbody/campaigns/embedded_gas_expulsion/gas_expulsion_driver

export OMP_NUM_THREADS=18
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export NBODY_MSTAR=1

make -B -C /u/uli/cpp-nbody/campaigns/embedded_gas_expulsion RUMI_LIB_DIR=/ptmp/uli/rumi-paper-out/librumi-cuda

# Exercises attach_comm(MPI_COMM_WORLD) across 4 MPI ranks x (1 A100 + 18 OpenMP threads) in librumi.a!
srun -n 4 --cpus-per-task=18 "$DRV" "$OUT" 32768 0.00125 5.0

MPLCONFIGDIR=/tmp/mpl /mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 \
  /u/uli/cpp-nbody/campaigns/embedded_gas_expulsion/plot_gas_expulsion.py "$OUT" "$FIGS"
