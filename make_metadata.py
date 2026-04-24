# make_metadata.py
import csv
from pathlib import Path

RAW = Path("data/raw/studies")
PROCESSED = Path("data/processed")
OUT = Path("data/metadata.csv")

# Assumption for MosMed: folder structure data/raw/studies/CT-0/*.nii, CT-1/*.nii ...
# Label mapping: CT-0 -> 0 (normal), CT-1..CT-4 -> 1 (COVID/severity)
label_map = {"CT-0": 0, "CT-1": 1, "CT-2": 1, "CT-3": 1, "CT-4": 1}

rows = []
for ct_group in sorted(RAW.iterdir()):
    if not ct_group.is_dir(): 
        continue
    label = label_map.get(ct_group.name, 1)
    for nii in sorted(ct_group.glob("*.nii")):
        base = nii.stem  # e.g. study_0001
        proc = PROCESSED / (base + ".npy")
        if proc.exists():
            rows.append([base, str(proc.as_posix()), label])
        else:
            # if no processed file, try with other naming (underscores, folder-based)
            alt = PROCESSED / (ct_group.name + "_" + base + ".npy")
            if alt.exists():
                rows.append([base, str(alt.as_posix()), label])
            else:
                print("WARNING: processed not found for", nii)

# write CSV
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["case_id","npy_path","label"])
    w.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT}")
