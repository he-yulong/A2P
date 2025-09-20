import h5py, os
from pathlib import Path

root = Path("pats/almaram/pats/data/processed")
bad = []

for h5file in root.glob("*.h5"):
    with h5py.File(h5file, "r") as f:
        if "pose/data" not in f.keys():
            bad.append(h5file.stem.encode("utf-8"))

with h5py.File(root/"missing_intervals_v2.h5", "w") as f:
    f.create_dataset("intervals", data=bad)

print("Updated missing_intervals.h5 with", len(bad), "bad files")
