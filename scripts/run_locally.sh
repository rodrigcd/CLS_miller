#!/bin/bash

for slurm_id in $(seq 4 5); do
    for seed in $(seq 0 2); do
        python run_many_exp.py --slurm-id $slurm_id --seed $seed
    done
done