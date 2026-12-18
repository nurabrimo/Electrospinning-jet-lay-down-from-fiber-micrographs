#!/bin/bash
# The 25 estimators of the paper: 5 conditions x 5 ensemble members.
# Edit REPO and the Python path for your cluster, then:  sbatch cluster/train_array.sbatch
#SBATCH -J jet-npe
#SBATCH -c 6
#SBATCH --mem=12G
#SBATCH -t 16:00:00
#SBATCH -a 0-24
REPO=$HOME/inversejet-sbi
CONDS=(control r1 r10 r100 r1000)
C=${CONDS[$((SLURM_ARRAY_TASK_ID / 5))]}; M=$((SLURM_ARRAY_TASK_ID % 5))
export OMP_NUM_THREADS=6
python $REPO/src/train.py $REPO/simulations $C $M $REPO/results/models
