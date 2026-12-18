#!/bin/bash
# The 90,000 simulations of the paper: 450 single-core jobs of 200 simulations, seeds 5000-5449.
# Edit REPO, OUT and the Python path for your cluster, then:  sbatch cluster/simulate_array.sbatch
#SBATCH -J jet-sim
#SBATCH -c 1
#SBATCH --mem=3G
#SBATCH -t 03:00:00
#SBATCH -a 0-449
REPO=$HOME/inversejet-sbi
OUT=$REPO/simulations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python $REPO/src/simulate.py $OUT/sim_${SLURM_ARRAY_TASK_ID}.npz 200 $((5000+SLURM_ARRAY_TASK_ID))
