# scripts/add_filepaths_fixed.py
import os, sys, glob, re, pandas as pd

CSV_IN = "data/metadata.csv"
PROCESSED_DIR = "data/processed"
CSV_OUT = "data/metadata_with_paths.csv"

def has_number(s):
    m = re.search(r'(\d+)', s)
    return int(m.group(1)) if m else None

def natural_sort_key(p):
    # use the first integer found as primary sort key, fallback to filename
    bn = os.path.basename(p)
    num = has_number(bn)
    return (num if num is not None else 10**9, bn.lower())

# load csv
df = pd.read_csv(CSV_IN)
# collect files, filter only medical volumes
patterns = ["*.npy", "*.nii", "*.nii.gz"]
files = []
for pat in patterns:
    files.extend(glob.glob(os.path.join(PROCESSED_DIR, pat)))

# filter out mask/readme/license and hidden files
files = [f for f in files
         if not re.search(r'mask(s)?', os.path.basename(f), flags=re.I)
         and not re.search(r'readme|license|\.ds_store', os.path.basename(f), flags=re.I)
         and not os.path.basename(f).startswith('.')]

if len(files) == 0:
    print("No files found in", PROCESSED_DIR)
    sys.exit(1)

# natural sort by numeric token if present
files = sorted(files, key=natural_sort_key)

# if more files than rows, map first len(df); if fewer, warn and truncate df
if len(files) < len(df):
    print(f"Warning: found fewer files ({len(files)}) than CSV rows ({len(df)}). Truncating CSV to {len(files)} rows.")
    df = df.iloc[:len(files)].reset_index(drop=True)
elif len(files) > len(df):
    print(f"Warning: found more files ({len(files)}) than CSV rows ({len(df)}). Mapping first {len(df)} files.")

# create filepath column with basenames
df["filepath"] = [os.path.basename(p) for p in files[:len(df)]]

df.to_csv(CSV_OUT, index=False)
print("Wrote:", CSV_OUT)
print("First 10 mappings:")
print(df[["label","filepath"]].head(10))
