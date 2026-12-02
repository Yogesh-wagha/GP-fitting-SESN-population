#!/bin/bash
#SBATCH --job-name=measure
#SBATCH --output=/users/ariywagh/GP_SN/sn_gp/slurm_logs/measure_%j.out
#SBATCH --error=/users/ariywagh/GP_SN/sn_gp/slurm_logs/measure_%j.err
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

cd /users/ariywagh/GP_SN/sn_gp

# activate your env (adjust if you use conda instead of a venv)
source ~/astro_env/bin/activate

# TF: no GPU, don't oversubscribe threads
export CUDA_VISIBLE_DEVICES=-1
export TF_CPP_MIN_LOG_LEVEL=3
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python measure_population.py