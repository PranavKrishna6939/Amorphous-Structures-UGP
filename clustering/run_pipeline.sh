#!/bin/bash
set -euo pipefail

USER="kpranav23"
HOST="paramsanganak.iitk.ac.in"
REMOTE_BASE="/scratch/kpranav23/108_atoms_system"

# metals=(Pb Pt Cu Ni)
# temps=(2500 3000 3500 4000 4500 5000)
# steps=(5000000 6000000 7000000 8000000 9000000 10000000)
# rates=(10 20 30 40 50)

metals=(Cu)
temps=(2500)
steps=(5000000)
rates=(50)

MAX_JOBS=2
job_count=0

LOCAL_BASE="tmp_fetched"
OUTPUT_DIR="ovito_outputs"
SHOW_OVITO=true

fetch_one() {
    local metal="$1"
    local temp="$2"

    echo "[FETCH] $metal ${temp}K"
    mkdir -p "${LOCAL_BASE}/${metal}/quenching"

    for step in "${steps[@]}"; do
        for rate in "${rates[@]}"; do
            local dump_file="${metal}_108_quench_${temp}K_${step}_${rate}Kps.dump"
            rsync -az --ignore-missing-args \
                "${USER}@${HOST}:${REMOTE_BASE}/${metal}/quenching/${dump_file}" \
                "${LOCAL_BASE}/${metal}/quenching/"
        done
    done

    echo "[FETCH DONE] $metal ${temp}K"
}

export -f fetch_one
export USER HOST REMOTE_BASE LOCAL_BASE

echo "=== Phase 1: Fetch all dump files from remote ==="
for metal in "${metals[@]}"; do
    for temp in "${temps[@]}"; do
        fetch_one "$metal" "$temp" &
        job_count=$((job_count + 1))
        if [ "$job_count" -ge "$MAX_JOBS" ]; then
            wait
            job_count=0
        fi
    done
done
wait

echo "=== Phase 2: Process fetched dumps for OVITO outputs ==="
python3 ovito_quench_cluster_extract.py \
    --base-dir "${LOCAL_BASE}" \
    --output-dir "${OUTPUT_DIR}" \
    --metals "$(IFS=,; echo "${metals[*]}")" \
    --temps "$(IFS=,; echo "${temps[*]}")" \
    --steps "$(IFS=,; echo "${steps[*]}")" \
    --rates "$(IFS=,; echo "${rates[*]}")"

echo "=== Phase 3: OVITO visualization ==="
if [ "$SHOW_OVITO" = true ]; then
    # Open visualization for the first active combination in this run
    launch_metal="${metals[0]}"
    launch_temp="${temps[0]}"
    launch_step="${steps[0]}"
    launch_rate="${rates[0]}"

    combo_dir="${OUTPUT_DIR}/${launch_metal}/${launch_temp}K/step_${launch_step}_rate_${launch_rate}Kps"
    cluster0_file="${combo_dir}/${launch_metal}_108_cluster0_center"*"_${launch_temp}K_${launch_step}_${launch_rate}Kps.dump"
    cluster1_file="${combo_dir}/${launch_metal}_108_cluster1_center"*"_${launch_temp}K_${launch_step}_${launch_rate}Kps.dump"
    all_cluster_file="${combo_dir}/${launch_metal}_108_clusters_all_atoms_${launch_temp}K_${launch_step}_${launch_rate}Kps.dump"

    if compgen -G "$cluster0_file" > /dev/null && compgen -G "$cluster1_file" > /dev/null && [ -f "$all_cluster_file" ]; then
        ovito $(compgen -G "$cluster0_file" | head -n 1) $(compgen -G "$cluster1_file" | head -n 1) "$all_cluster_file" &
    else
        echo "Could not find all 3 visualization files for ${launch_metal} ${launch_temp}K step=${launch_step} rate=${launch_rate}."
    fi
else
    echo "Skipping OVITO launch (SHOW_OVITO=false)."
fi

echo "All done. Outputs written under ${OUTPUT_DIR}/"