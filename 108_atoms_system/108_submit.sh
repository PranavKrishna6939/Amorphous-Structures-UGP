#!/bin/sh
#SBATCH -N 1
#SBATCH --ntasks-per-node=48
#SBATCH --time=48:00:00
#SBATCH --job-name=HighTemp_108
#SBATCH --error=job.%J.err
#SBATCH --output=job.%J.out
#SBATCH --partition=small
#SBATCH --mem=180G
#SBATCH --mail-user=kpranav23@iitk.ac.in
#SBATCH --mail-type=ALL

module purge
source /home/apps/alma-8.9/compilers/one-api/final/setvars.sh --force
export PATH=/home/shivamt/Lammps-New/lammps/build/:$PATH

# Loop over metals
for metal in Ag Au Pb Pt Cu Ni
do
    echo "Running simulations for metal: $metal"
    cd $metal
    
    # Loop over temperatures from 2500 to 5000 in steps of 500
    for temp in {2500..5000..500}
    do
        echo "Running for $metal at Temperature $temp K"
        mpirun -np 48 lmp_oneapi_cpu -var T $temp -in amorphous.in -log log_108_${temp}K_${metal}.lammps > amorphous_108_${temp}K_${metal}.out
    done
    
    cd ..
done
