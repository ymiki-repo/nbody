#!/bin/bash
#PBS -q mcrp
#PBS -l select=1
#PBS -l walltime=00:05:00
#PBS -A GALAXY

# set EXEC
if [ -z "${EXEC}" ]; then
    EXEC=bin/omp_dist_data
fi

# load modules
module purge
module load rocm
module use /work/GALAXY/ymiki/opt/modules/lib
module load hdf5

export HSA_XNACK=0

# job execution
cd ${PBS_O_WORKDIR}
${EXEC} ${OPTION}

exit 0
