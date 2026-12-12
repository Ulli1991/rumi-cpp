#!/bin/bash
#SBATCH -J rumi-sim-app3
#SBATCH -p gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=120000
#SBATCH --time=06:00:00
#SBATCH -o /ptmp/uli/rumi-paper-out/jobs/sim_app3_%j.out
#SBATCH -e /ptmp/uli/rumi-paper-out/jobs/sim_app3_%j.err

set -euo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/15 cuda/13.2 openmpi_gpu/5.0 cmake/3.26 hdf5-serial

echo "================================================================"
echo "SIM-APP3 (Figs. 9-10): Embedded Cluster Assembly & Gas Expulsion"
echo "Host: $(hostname)  Job: $SLURM_JOB_ID  Date: $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "================================================================"

OUT=/ptmp/uli/rumi-paper-out/app3_gas_expulsion
FIGS=/u/uli/cpp-nbody/code_paper_figs
DRV=/u/uli/cpp-nbody/campaigns/embedded_gas_expulsion/gas_expulsion_driver

make -B -C /u/uli/cpp-nbody/campaigns/embedded_gas_expulsion RUMI_LIB_DIR=/ptmp/uli/rumi-paper-out/librumi-cuda

# Run N = 32,768 stars (16,384 primordial binaries, f_bin = 100%, virial Q_vir = 0.50, a_gas = 0.20 pc)
# to t = 5.0 Myr with dt_host = 1.25e-3 Myr (4,000 host steps)
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=18
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export NBODY_MSTAR=1

"$DRV" "$OUT" 32768 0.00125 5.0

MPLCONFIGDIR=/tmp/mpl /mpcdf/soft/SLE_15/packages/x86_64/python-waterboa/2026.07/bin/python3 \
  /u/uli/cpp-nbody/campaigns/embedded_gas_expulsion/plot_gas_expulsion.py "$OUT" "$FIGS"

echo "=== SIM-APP3 COMPLETE $(date) ==="
