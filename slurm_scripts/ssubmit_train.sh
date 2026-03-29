#!/bin/bash
#SBATCH --account=XXX # replace with your account name
#SBATCH --job-name=XXX # replace with your job name
#SBATCH --output=outputs/output_%j.log
#SBATCH --error=outputs/error_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=168:00:00
#SBATCH --gres=gpu:a100:1


# Activate conda environment
source XXX/.bashrc
# conda activate egsmole
source XXX/activate egsmole
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python train.py \
    # +experiment=mo_type/localized_orthogonal \
    > "outputs/output_$(date +%Y%m%d-%H%M%S).log"
