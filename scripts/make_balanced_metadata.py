# scripts/make_balanced_metadata.py
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(".")
csv_in = ROOT / "data" / "metadata.csv"
csv_out = ROOT / "data" / "metadata_balanced.csv"
rng = np.random.default_rng(42)

df = pd.read_csv(csv_in)
# Ensure label column exists
if "label" not in df.columns:
    raise SystemExit("metadata.csv must contain 'label' column")

# counts per class
counts = df['label'].value_counts().to_dict()
print("Original class counts:", counts)

# identify majority and minority
maj_label = df['label'].value_counts().idxmax()
min_label = df['label'].value_counts().idxmin()
n_min = int(df['label'].value_counts().min())

# sample
maj_df = df[df['label'] == maj_label]
min_df = df[df['label'] == min_label]
maj_sampled = maj_df.sample(n=n_min, random_state=42)
balanced_df = pd.concat([maj_sampled, min_df]).sample(frac=1, random_state=42).reset_index(drop=True)

balanced_df.to_csv(csv_out, index=False)
print("Saved balanced CSV:", csv_out)
print("Balanced class counts:", balanced_df['label'].value_counts().to_dict())
