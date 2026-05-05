#!/bin/bash
set -euo pipefail

# -------------------------
# Select combinations here
# -------------------------
metals=(Cu)
temps=(2500)
steps=(5000000)
rates=(10)

# Input from previous pipeline
INPUT_ROOT="ovito_outputs"

# PTM outputs
PTM_OUTPUT_ROOT="ptm_outputs"
SHOW_OVITO=true

echo "=== PTM pipeline start ==="

for metal in "${metals[@]}"; do
  for temp in "${temps[@]}"; do
    for step in "${steps[@]}"; do
      for rate in "${rates[@]}"; do

        combo_dir="${INPUT_ROOT}/${metal}/${temp}K/step_${step}_rate_${rate}Kps"
        input_file="${combo_dir}/${metal}_108_clusters_all_atoms_${temp}K_${step}_${rate}Kps.dump"

        if [ ! -f "$input_file" ]; then
          echo "[SKIP] Missing input: $input_file"
          continue
        fi

        out_dir="${PTM_OUTPUT_ROOT}/${metal}/${temp}K/step_${step}_rate_${rate}Kps"
        mkdir -p "$out_dir"

        out_dump="${out_dir}/${metal}_108_ptm_${temp}K_${step}_${rate}Kps.dump"
        out_summary="${out_dir}/${metal}_108_ptm_summary_${temp}K_${step}_${rate}Kps.txt"

        echo "[PTM] ${metal} ${temp}K step=${step} rate=${rate}"

        INPUT_FILE="$input_file" OUT_DUMP="$out_dump" OUT_SUMMARY="$out_summary" ovitos - <<'PY'
import os
import numpy as np
from ovito.io import import_file, export_file
from ovito.modifiers import PolyhedralTemplateMatchingModifier

input_file = os.environ["INPUT_FILE"]
out_dump = os.environ["OUT_DUMP"]
out_summary = os.environ["OUT_SUMMARY"]

pipeline = import_file(input_file)
pipeline.modifiers.append(PolyhedralTemplateMatchingModifier())

data = pipeline.compute()
structure_type = np.asarray(data.particles["Structure Type"])

# OVITO PTM structure IDs:
# 0=Other, 1=FCC, 2=HCP, 3=BCC, 4=ICO, 5=SC, 6=Cubic Diamond, 7=Hex Diamond, 8=Graphene
name_map = {
    0: "Other",
    1: "FCC",
    2: "HCP",
    3: "BCC",
    4: "ICO",
    5: "SC",
    6: "CubicDiamond",
    7: "HexDiamond",
    8: "Graphene",
}

unique, counts = np.unique(structure_type, return_counts=True)

with open(out_summary, "w", encoding="utf-8") as f:
    f.write("Polyhedral Template Matching Summary\n")
    f.write(f"Input: {input_file}\n")
    f.write(f"Total atoms: {len(structure_type)}\n")
    for sid, cnt in zip(unique, counts):
        sid = int(sid)
        f.write(f"{sid} {name_map.get(sid, 'Unknown')}: {int(cnt)}\n")

export_file(
    pipeline,
    out_dump,
    "lammps/dump",
    columns=[
        "Particle Identifier",
        "Particle Type",
        "Position.X",
        "Position.Y",
        "Position.Z",
        "Structure Type",
    ],
)

print(f"Wrote PTM dump: {out_dump}")
print(f"Wrote summary : {out_summary}")
PY

        if [ "$SHOW_OVITO" = true ]; then
          ovito "$out_dump" &
        fi

      done
    done
  done
done

echo "=== PTM pipeline complete ==="
