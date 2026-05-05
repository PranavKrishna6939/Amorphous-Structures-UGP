#!/usr/bin/env python3
"""
Process LAMMPS quench dump files and prepare OVITO-ready local-structure views.

For each dump file:
- Reads only the LAST timestep.
- Extracts id, type, x, y, z, q4, q6.
- Performs KMeans clustering in Q4-Q6 space (2 clusters).
- Finds one representative atom per cluster (closest to center in normalized space).
- Finds neighbors around each representative using metal-specific cutoff.
- Writes two OVITO-compatible LAMMPS dump files (one per representative),
  each containing ALL atoms with highlight flags for center and neighbors.
- Saves a Q4-Q6 scatter plot colored by cluster and marks representatives.

Allowed deps: numpy, matplotlib, sklearn (plus Python stdlib).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# Metal-specific neighbor cutoffs (Angstrom)
CUTOFF_DICT: Dict[str, float] = {
    "Ag": 3.8,
    "Au": 3.8,
    "Cu": 3.3,
    "Ni": 3.3,
    "Pt": 3.8,
    "Pb": 4.0,
}

# Defaults requested
DEFAULT_METALS = ["Pb", "Pt", "Cu", "Ni"]
DEFAULT_TEMPS = [2500, 3000, 3500, 4000, 4500, 5000]
DEFAULT_STEPS = [5000000, 6000000, 7000000, 8000000, 9000000, 10000000]
DEFAULT_RATES = [10, 20, 30, 40, 50]


def parse_int_list(csv_text: str) -> List[int]:
    return [int(x.strip()) for x in csv_text.split(",") if x.strip()]


def parse_str_list(csv_text: str) -> List[str]:
    return [x.strip() for x in csv_text.split(",") if x.strip()]


def extract_last_snapshot(dump_path: Path) -> dict:
    """
    Read a LAMMPS dump file and return only the last snapshot.

    Returns dict with keys:
      timestep, natoms, box (3x2), columns (list[str]), atom_lines (list[str])
    """
    with dump_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    i = 0
    last = None

    while i < len(lines):
        line = lines[i].strip()
        if line != "ITEM: TIMESTEP":
            i += 1
            continue

        timestep = int(lines[i + 1].strip())
        i += 2

        if lines[i].strip() != "ITEM: NUMBER OF ATOMS":
            raise ValueError(f"Malformed dump near timestep {timestep}: NUMBER OF ATOMS missing")
        natoms = int(lines[i + 1].strip())
        i += 2

        if not lines[i].strip().startswith("ITEM: BOX BOUNDS"):
            raise ValueError(f"Malformed dump near timestep {timestep}: BOX BOUNDS missing")

        box = []
        for j in range(3):
            lo_hi = lines[i + 1 + j].split()
            box.append([float(lo_hi[0]), float(lo_hi[1])])
        box = np.array(box, dtype=float)
        i += 4

        if not lines[i].strip().startswith("ITEM: ATOMS"):
            raise ValueError(f"Malformed dump near timestep {timestep}: ATOMS header missing")

        columns = lines[i].strip().split()[2:]
        i += 1

        atom_lines = lines[i : i + natoms]
        i += natoms

        last = {
            "timestep": timestep,
            "natoms": natoms,
            "box": box,
            "columns": columns,
            "atom_lines": atom_lines,
        }

    if last is None:
        raise ValueError(f"No snapshot found in {dump_path}")

    return last


def snapshot_to_arrays(snapshot: dict) -> dict:
    cols = snapshot["columns"]
    atom_lines = snapshot["atom_lines"]

    data = np.array([list(map(float, ln.split())) for ln in atom_lines], dtype=float)

    col_index = {name: idx for idx, name in enumerate(cols)}

    # Required columns
    required = ["id", "x", "y", "z"]
    for r in required:
        if r not in col_index:
            raise ValueError(f"Required column '{r}' not found in ATOMS columns: {cols}")

    # type is commonly present in your dumps; fallback to ones if absent
    ids = data[:, col_index["id"]].astype(int)
    types = data[:, col_index["type"]].astype(int) if "type" in col_index else np.ones_like(ids)
    pos = np.column_stack([data[:, col_index["x"]], data[:, col_index["y"]], data[:, col_index["z"]]])

    # Q4 / Q6 column names in your dumps
    q4_candidates = ["c_orient[1]", "q4", "c_q4"]
    q6_candidates = ["c_orient[2]", "q6", "c_q6"]

    q4_name = next((c for c in q4_candidates if c in col_index), None)
    q6_name = next((c for c in q6_candidates if c in col_index), None)

    if q4_name is None or q6_name is None:
        raise ValueError(
            "Could not find Q4/Q6 columns. Expected one of "
            f"{q4_candidates} and {q6_candidates}, got columns: {cols}"
        )

    q4 = data[:, col_index[q4_name]]
    q6 = data[:, col_index[q6_name]]

    return {
        "ids": ids,
        "types": types,
        "pos": pos,
        "q4": q4,
        "q6": q6,
    }


def cluster_q4_q6(q4: np.ndarray, q6: np.ndarray) -> dict:
    x = np.column_stack([q4, q6])

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0.0] = 1.0
    x_norm = (x - mean) / std

    model = KMeans(n_clusters=2, random_state=0, n_init=10)
    labels = model.fit_predict(x_norm)
    centers_norm = model.cluster_centers_
    centers_real = centers_norm * std + mean

    return {
        "x": x,
        "x_norm": x_norm,
        "labels": labels,
        "centers_norm": centers_norm,
        "centers_real": centers_real,
    }


def pick_representatives(x_norm: np.ndarray, labels: np.ndarray, centers_norm: np.ndarray) -> Dict[int, int]:
    reps: Dict[int, int] = {}
    for k in range(centers_norm.shape[0]):
        members = np.where(labels == k)[0]
        if len(members) == 0:
            continue
        d = np.linalg.norm(x_norm[members] - centers_norm[k], axis=1)
        reps[k] = int(members[np.argmin(d)])
    return reps


def neighbor_indices(positions: np.ndarray, center_idx: int, cutoff: float) -> np.ndarray:
    delta = positions - positions[center_idx]
    dist = np.linalg.norm(delta, axis=1)
    mask = (dist <= cutoff) & (dist > 1e-12)
    return np.where(mask)[0]


def write_highlight_dump(
    out_path: Path,
    timestep: int,
    box: np.ndarray,
    ids: np.ndarray,
    types: np.ndarray,
    pos: np.ndarray,
    neighbor_idxs: np.ndarray,
    center_idx: int,
) -> None:
    is_center = np.zeros(len(ids), dtype=int)
    is_neighbor = np.zeros(len(ids), dtype=int)
    is_center[center_idx] = 1
    is_neighbor[neighbor_idxs] = 1

    # Visualization type for OVITO default coloring:
    # 1 = other atoms, 2 = neighbors, 3 = center atom
    vis_type = np.ones(len(ids), dtype=int)
    vis_type[neighbor_idxs] = 2
    vis_type[center_idx] = 3

    # Sort by atom id for deterministic output
    order = np.argsort(ids)
    ids_sorted = ids[order]
    orig_types_sorted = types[order]
    vis_types_sorted = vis_type[order]
    pos_sorted = pos[order]
    center_sorted = is_center[order]
    neighbor_sorted = is_neighbor[order]

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(f"{timestep}\n")
        f.write("ITEM: NUMBER OF ATOMS\n")
        f.write(f"{len(ids_sorted)}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"{box[0,0]} {box[0,1]}\n")
        f.write(f"{box[1,0]} {box[1,1]}\n")
        f.write(f"{box[2,0]} {box[2,1]}\n")
        f.write("ITEM: ATOMS id type orig_type x y z is_center is_neighbor\n")

        for i in range(len(ids_sorted)):
            x, y, z = pos_sorted[i]
            f.write(
                f"{ids_sorted[i]} {vis_types_sorted[i]} {orig_types_sorted[i]} "
                f"{x:.8f} {y:.8f} {z:.8f} "
                f"{center_sorted[i]} {neighbor_sorted[i]}\n"
            )


def write_cluster_membership_dump(
    out_path: Path,
    timestep: int,
    box: np.ndarray,
    ids: np.ndarray,
    types: np.ndarray,
    pos: np.ndarray,
    labels: np.ndarray,
) -> None:
    """
    Write all atoms with cluster membership for OVITO visualization.

            type convention for visualization:
                1 -> cluster 0 (red in OVITO default type colors)
                3 -> cluster 1 (green in OVITO default type colors)

        explicit per-atom colors (OVITO Color property):
            cluster 0 -> red   (1, 0, 0)
            cluster 1 -> green (0, 1, 0)
    """
    vis_type = np.where(labels.astype(int) == 0, 1, 3).astype(int)
    cluster_label = labels.astype(int)
    color_rgb = np.zeros((len(labels), 3), dtype=float)
    color_rgb[cluster_label == 0] = np.array([1.0, 0.0, 0.0])
    color_rgb[cluster_label == 1] = np.array([0.0, 1.0, 0.0])

    order = np.argsort(ids)
    ids_sorted = ids[order]
    orig_types_sorted = types[order]
    vis_types_sorted = vis_type[order]
    cluster_sorted = cluster_label[order]
    pos_sorted = pos[order]
    color_sorted = color_rgb[order]

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(f"{timestep}\n")
        f.write("ITEM: NUMBER OF ATOMS\n")
        f.write(f"{len(ids_sorted)}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"{box[0,0]} {box[0,1]}\n")
        f.write(f"{box[1,0]} {box[1,1]}\n")
        f.write(f"{box[2,0]} {box[2,1]}\n")
        f.write("ITEM: ATOMS id type orig_type x y z cluster_label Color[1] Color[2] Color[3]\n")

        for i in range(len(ids_sorted)):
            x, y, z = pos_sorted[i]
            r, g, b = color_sorted[i]
            f.write(
                f"{ids_sorted[i]} {vis_types_sorted[i]} {orig_types_sorted[i]} "
                f"{x:.8f} {y:.8f} {z:.8f} {cluster_sorted[i]} "
                f"{r:.1f} {g:.1f} {b:.1f}\n"
            )


def plot_clusters(
    out_png: Path,
    q4: np.ndarray,
    q6: np.ndarray,
    labels: np.ndarray,
    rep_by_cluster: Dict[int, int],
    centers_real: np.ndarray,
    title: str,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))
    cluster_colors = {0: "red", 1: "green"}

    for k in sorted(np.unique(labels)):
        k = int(k)
        mask = labels == k
        color = cluster_colors.get(k, "gray")
        plt.scatter(
            q4[mask],
            q6[mask],
            s=8,
            alpha=0.65,
            linewidths=0,
            color=color,
            label=f"Cluster {k}",
        )

    for k, ridx in rep_by_cluster.items():
        color = cluster_colors.get(k, "gold")
        plt.scatter(
            [q4[ridx]],
            [q6[ridx]],
            marker="*",
            s=220,
            edgecolors="black",
            linewidths=0.8,
            color=color,
            zorder=5,
            label=f"Nearest Atom cluster {k}",
        )

    for k in range(centers_real.shape[0]):
        color = cluster_colors.get(k, "black")
        plt.scatter(
            [centers_real[k, 0]],
            [centers_real[k, 1]],
            marker="X",
            s=120,
            color=color,
            edgecolors="black",
            linewidths=0.8,
            zorder=6,
            label=f"Center {k}",
        )

    plt.xlabel("Q4")
    plt.ylabel("Q6")
    plt.title(title)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def process_single_dump(
    dump_path: Path,
    metal: str,
    temp: int,
    step: int,
    rate: int,
    output_root: Path,
    cutoff_dict: Dict[str, float],
) -> None:
    if metal not in cutoff_dict:
        raise KeyError(f"No cutoff defined for metal '{metal}'. Available: {sorted(cutoff_dict)}")

    cutoff = cutoff_dict[metal]

    snapshot = extract_last_snapshot(dump_path)
    arr = snapshot_to_arrays(snapshot)

    ids = arr["ids"]
    types = arr["types"]
    pos = arr["pos"]
    q4 = arr["q4"]
    q6 = arr["q6"]

    clustering = cluster_q4_q6(q4, q6)
    labels = clustering["labels"]
    reps = pick_representatives(clustering["x_norm"], labels, clustering["centers_norm"])

    combo_dir = output_root / metal / f"{temp}K" / f"step_{step}_rate_{rate}Kps"
    combo_dir.mkdir(parents=True, exist_ok=True)

    for k in sorted(reps.keys()):
        rep_idx = reps[k]
        neigh = neighbor_indices(pos, rep_idx, cutoff)

        out_file = combo_dir / (
            f"{metal}_108_cluster{k}_center{ids[rep_idx]}_"
            f"{temp}K_{step}_{rate}Kps.dump"
        )

        write_highlight_dump(
            out_path=out_file,
            timestep=snapshot["timestep"],
            box=snapshot["box"],
            ids=ids,
            types=types,
            pos=pos,
            neighbor_idxs=neigh,
            center_idx=rep_idx,
        )

        print(
            f"[{metal} {temp}K step={step} rate={rate}Kps] "
            f"cluster={k} center_id={ids[rep_idx]} neighbors={len(neigh)} cutoff={cutoff:.2f}"
        )

    cluster_view_file = combo_dir / f"{metal}_108_clusters_all_atoms_{temp}K_{step}_{rate}Kps.dump"
    write_cluster_membership_dump(
        out_path=cluster_view_file,
        timestep=snapshot["timestep"],
        box=snapshot["box"],
        ids=ids,
        types=types,
        pos=pos,
        labels=labels,
    )

    centers = clustering["centers_real"]
    print(
        f"[{metal} {temp}K step={step} rate={rate}Kps] "
        f"centers(Q4,Q6)={[(float(c[0]), float(c[1])) for c in centers]}"
    )
    print(
        f"[{metal} {temp}K step={step} rate={rate}Kps] "
        f"cluster color map: cluster 0 = red, cluster 1 = green"
    )

    mapping_file = combo_dir / f"{metal}_108_cluster_mapping_{temp}K_{step}_{rate}Kps.txt"
    with mapping_file.open("w", encoding="utf-8") as mf:
        mf.write("cluster_0_color=red\n")
        mf.write("cluster_1_color=green\n")
        mf.write("cluster_membership_dump_type_1=cluster_0\n")
        mf.write("cluster_membership_dump_type_3=cluster_1\n")
        mf.write(f"cluster_membership_dump_file={cluster_view_file.name}\n")
        for k in sorted(reps.keys()):
            rep_idx = reps[k]
            mf.write(
                f"cluster_{k}_center_atom_id={ids[rep_idx]} "
                f"center_q4={q4[rep_idx]:.8f} center_q6={q6[rep_idx]:.8f}\n"
            )

    plot_file = combo_dir / f"{metal}_108_q4q6_{temp}K_{step}_{rate}Kps.png"
    plot_clusters(
        out_png=plot_file,
        q4=q4,
        q6=q6,
        labels=labels,
        rep_by_cluster=reps,
        centers_real=centers,
        title=f"{metal} {temp}K step={step} rate={rate}Kps",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract representative local structures from quench dumps for OVITO")
    parser.add_argument("--base-dir", type=str, required=True, help="Root folder containing metal subfolders")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="ovito_outputs",
        help="Directory where plots and OVITO files are written",
    )
    parser.add_argument("--metals", type=str, default=",".join(DEFAULT_METALS), help="Comma-separated metals")
    parser.add_argument("--temps", type=str, default=",".join(map(str, DEFAULT_TEMPS)), help="Comma-separated temperatures")
    parser.add_argument("--steps", type=str, default=",".join(map(str, DEFAULT_STEPS)), help="Comma-separated step list")
    parser.add_argument("--rates", type=str, default=",".join(map(str, DEFAULT_RATES)), help="Comma-separated quench rates")

    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()
    output_root = Path(args.output_dir).resolve()

    metals = parse_str_list(args.metals)
    temps = parse_int_list(args.temps)
    steps = parse_int_list(args.steps)
    rates = parse_int_list(args.rates)

    total = len(metals) * len(temps) * len(steps) * len(rates)
    print(f"Total combinations to scan: {total}")

    processed = 0
    missing = 0

    for metal in metals:
        for temp in temps:
            for step in steps:
                for rate in rates:
                    dump_name = f"{metal}_108_quench_{temp}K_{step}_{rate}Kps.dump"
                    dump_path = base_dir / metal / "quenching" / dump_name

                    if not dump_path.exists():
                        print(f"[MISSING] {dump_path}")
                        missing += 1
                        continue

                    try:
                        process_single_dump(
                            dump_path=dump_path,
                            metal=metal,
                            temp=temp,
                            step=step,
                            rate=rate,
                            output_root=output_root,
                            cutoff_dict=CUTOFF_DICT,
                        )
                        processed += 1
                    except Exception as exc:  # keep pipeline robust
                        print(f"[ERROR] {dump_path}: {exc}")

    print("\n========== Summary ==========")
    print(f"Processed files: {processed}")
    print(f"Missing files:   {missing}")
    print(f"Output folder:   {output_root}")


if __name__ == "__main__":
    main()
