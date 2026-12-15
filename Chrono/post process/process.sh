#!/bin/bash

# Submit this script with: sbatch submit_plots.slurm

#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # one Python program...
#SBATCH --cpus-per-task=32           # ...using 32 cores for its worker processes
#SBATCH --mem=32G                    # ~0.3–0.5 GB per worker, so give some headroom
#SBATCH --wckey=art
#SBATCH --partition=short
#SBATCH --job-name="processing"
#SBATCH -o slurm-%x.out

cd $SLURM_SUBMIT_DIR
cd ./post_process

module load python/3.12-miniforge-25.3.1-0
conda activate pybasic

#python create_movie.py
#python process_kinetics.py
python censor_check.py
#python visualize_residence.py
#python gen_zones.py
