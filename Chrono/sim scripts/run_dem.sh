#!/bin/bash

# Submit this script with: sbatch thefilename

#SBATCH --time=09:00:00              # walltime
#SBATCH --ntasks-per-node=1          # number of processor cores (tasks) per node
#SBATCH --nodes=1                    # number of nodes
#SBATCH --wckey=art              # Project Code (PBS -P)
#SBATCH --partition=gpu              # use GPU partition
#SBATCH --gres=gpu:1                 # request 1 GPU
#SBATCH --job-name="cycle_core2"  # job name
#SBATCH -o slurm-%x.out              # stdout filename (%j = JobID)
#SBATCH --mail-user=iewood@wisc.edu  # email notifications
#SBATCH --mail-type=END,FAIL   # notify on job start, end, or fail

cd $SLURM_SUBMIT_DIR
module load gcc
module load cmake
module load cuda
module load openmpi
module load eigen

cmake . \
  -DChrono_DIR=/projects/uwhtgr/HPBR/chrono_work/chrono901/install/lib/cmake/Chrono \
  -DCMAKE_INSTALL_PREFIX=/projects/uwhtgr/HPBR/chrono_work/chrono901/install \
  -DCMAKE_BUILD_TYPE=Release

make
./myexe fill_settings.json