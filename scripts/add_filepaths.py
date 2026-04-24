# scripts/add_filepaths.py
import os, sys, pandas as pd, glob

CSV = "data/metadata.csv"
PROCESSED_DIR = "data/processed"
OUT = "data/metadata_with_paths.csv"

df = pd.read_csv(CSV)
files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*.npy")) + 
               glob.glob(os.path.join(PROCESSED_DIR, "*.nii")) +
               glob.glob(os.path.join(PROCESSED_DIR, "*.nii.gz")))

if len(files) == 0:
    print("No files found in", PROCESSED_DIR)
    sys.exit(1)

if len(files) < len(df):
    print(f"Warning: found {len(files)} files but {len(df)} rows in CSV. Will map first {len(files)} rows.")
    df = df.iloc[:len(files)].reset_index(drop=True)
elif len(files) > len(df):
    print(f"Warning: found more files ({len(files)}) than CSV rows ({len(df)}). Mapping first {len(df)} files.")

# write relative basenames so dataset will join with processed_dir
df["filepath"] = [os.path.basename(p) for p in files[:len(df)]]
df.to_csv(OUT, index=False)
print("Wrote:", OUT)
print("Sample rows:")
print(df.head())
