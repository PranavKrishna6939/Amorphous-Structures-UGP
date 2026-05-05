#!/bin/sh
#SBATCH -N 1
#SBATCH --ntasks-per-node=48
#SBATCH --time=48:00:00
#SBATCH --job-name=HighTemp1440
#SBATCH --error=job.%J.err
#SBATCH --output=job.%J.out
#SBATCH --partition=small
#SBATCH --mem=180G
#SBATCH --mail-user=kpranav23@iitk.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL   

module purge
source /home/apps/alma-8.9/compilers/one-api/final/setvars.sh --force
export PATH=/home/shivamt/Lammps-New/lammps/build/:$PATH

# Loop over temperatures from 2500 to 5000 in steps of 500
for temp in {2500..5000..500}
do
    echo "Running for Temperature $temp K"
    mpirun -np 48 lmp_oneapi_cpu -var T $temp -in amorphous.in -log log_1440_${temp}K_cu.lammps > amorphous_1440_${temp}K_cu.out
done
