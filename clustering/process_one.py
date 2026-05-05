import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

metal = sys.argv[1]
temp = sys.argv[2]
base_dir = sys.argv[3]

folder = f"{base_dir}/{metal}/{temp}"
files = glob(f"{folder}/*.dump")

if len(files) == 0:
    print(f"No files for {metal} {temp}")
    sys.exit(0)

def read_dump(file):
    with open(file, 'r') as f:
        lines = f.readlines()

    idx = None
    for i in range(len(lines)):
        if "ITEM: ATOMS" in lines[i]:
            idx = i

    data = []
    for line in lines[idx+1:]:
        if "ITEM:" in line:
            break
        data.append(list(map(float, line.split())))

    data = np.array(data)
    atom_ids = data[:, 0].astype(int)
    q4 = data[:, -2]
    q6 = data[:, -1]

    return atom_ids, q4, q6



# Collect all q4 and q6 values from all files
all_q4 = []
all_q6 = []
for file in files:
    _, q4, q6 = read_dump(file)
    all_q4.extend(q4)
    all_q6.extend(q6)

all_q4 = np.array(all_q4)
all_q6 = np.array(all_q6)

# Plot all points
os.makedirs("plots", exist_ok=True)
plt.figure()
plt.scatter(all_q4, all_q6, s=5)
plt.xlabel("Q4")
plt.ylabel("Q6")
plt.title(f"{metal} {temp}K (all points)")
plt.savefig(f"plots/{metal}_{temp}K.png")
plt.close()

print(f"Done {metal} {temp}")