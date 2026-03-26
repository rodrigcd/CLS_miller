#!/bin/bash

for seed in $(seq 0 2); do
    for slurm_id in $(seq 0 5); do
        python run_many_exp.py --slurm-id $slurm_id --seed $seed
    done
done