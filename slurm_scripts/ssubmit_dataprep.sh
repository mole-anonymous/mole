#!/bin/bash
#SBATCH --account=XXX
#SBATCH --job-name=XXX
#SBATCH --output=outputs/output_%j.log
#SBATCH --error=outputs/error_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=2000G
#SBATCH --time=24:00:00


# Activate conda environment
source XXX/.bashrc
# conda activate egsmole
source XXX/activate egsmole

python qm7maker.py
python dataprep.py 

