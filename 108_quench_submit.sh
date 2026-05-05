#!/bin/sh
#SBATCH -N 1
#SBATCH --ntasks-per-node=48
#SBATCH --time=48:00:00
#SBATCH --job-name=Quench_108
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
    echo "Running quenches for metal: $metal"
    cd $metal

    # Ensure output folder exists
    mkdir -p quenching

    # Loop over temperatures from 2500 to 5000 in steps of 500
    for temp in {2500..5000..500}
    do
        # Loop over dump steps
        for step in 5000000 6000000 7000000 8000000 9000000 10000000
        do
            # Loop over quench rates (K/ps)
            for rate in 10 20 30 40 50
            do
                echo "${metal} ${temp}K step=${step} rate=${rate}K/ps"
                mpirun -np 48 lmp_oneapi_cpu \
                    -var metal ${metal} \
                    -var temp ${temp} \
                    -var step ${step} \
                    -var rate ${rate} \
                    -in ../../quench.in \
                    -log quenching/log_quench_${metal}_${temp}K_${step}_${rate}Kps.lammps \
                    > quenching/quench_${metal}_${temp}K_${step}_${rate}Kps.out
            done
        done
    done

    cd ..
done
