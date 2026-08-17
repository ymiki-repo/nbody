#!/bin/bash
#SBATCH -p gpuws          # partition name
#SBATCH --gres=gpu:1      # use 1 GPU
#SBATCH --time=00:05:00

# set EXEC
if [ -z "$EXEC" ]; then
    EXEC=bin/base
fi

# load modules
module purge
module load nvhpc/25.7
module use /cfca-work/gpuws00/opt/modules/lib
module load hdf5
module load boost

# set environmental variables for OpenMP
OMP_OPT_ENV="env OMP_DISPLAY_ENV=verbose OMP_PLACES=cores OMP_PROC_BIND=close" # for GCC or LLVM

# job execution by using SLURM
cd $SLURM_SUBMIT_DIR
$OMP_OPT_ENV numactl --localalloc $EXEC $OPTION
