#!/bin/bash
#
#SBATCH --job-name=feature_tunning
#SBATCH --output=feature_tunning.log
#SBATCH --error=feature_tunning_error.log
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --mem=3G
#SBATCH --time=0-1:00:00
##SBATCH --gres=gpu:1  # this is important to use GPUs
#SBATCH --array=0-41

source $(conda info --base)/etc/profile.d/conda.sh
conda activate jax

# 78 for the three models with current parameters
# python recovering_structure.py --slurm-id $SLURM_ARRAY_TASK_ID --save-run-path all_results/cluster_runs/

# 42 for the single model with different parameters
python recovering_structure.py --slurm-id $SLURM_ARRAY_TASK_ID --save-run-path all_results/feature_tunned_dims/