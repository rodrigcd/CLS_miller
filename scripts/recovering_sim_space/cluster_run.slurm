#!/bin/bash
#
#SBATCH --job-name=CLSM_sweep
#SBATCH --output=hb_sweep_out.log
#SBATCH --error=hb_sweep_error.log
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --mem=3G
#SBATCH --time=0-1:00:00
##SBATCH --gres=gpu:1  # this is important to use GPUs
#SBATCH --array=0-107

source $(conda info --base)/etc/profile.d/conda.sh
conda activate jax

python recovering_structure.py --slurm-id $SLURM_ARRAY_TASK_ID --save-run-path all_results/cluster_runs/