#!/bin/bash
#SBATCH --account=XXX # replace with your account name
#SBATCH --job-name=egsmole_train # replace with your job name
#SBATCH --output=outputs/output_%j.log
#SBATCH --error=outputs/error_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=70:30:00
#SBATCH --gres=gpu:l40s:1


# Activate conda environment
# source XXX/.bashrc
# conda activate egsmole
source ../envs/egsmole-env/bin/activate
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python train.py \
     +experiment=qm7_100_random \
    > "outputs/output_$(date +%Y%m%d-%H%M%S).log"
