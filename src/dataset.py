# src/dataset.py
"""
Standalone CTVolumeDataset used by training/eval scripts.
Expects metadata CSV with columns:
 - filepath (or file) : filename (preferably basename, matched in data/processed)
 - label : 0/1
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class CTVolumeDataset(Dataset):
    def __init__(self, csv_path="data/metadata.csv", processed_dir="data/processed", augment=False, indices=None):
        """
        csv_path: path to metadata CSV (must contain 'label' and 'filepath' or 'file')
        processed_dir: where .npy files live
        augment: simple in-memory augmentations (flip/rotate)
        indices: optional list/array of indices to select (for Subset-like behavior)
        """
        self.csv_path = csv_path
        self.processed_dir = processed_dir
        self.augment = bool(augment)

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"metadata CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)

        # normalize column names
        if "label" not in df.columns:
            for alt in ("target", "class", "y"):
                if alt in df.columns:
                    df = df.rename(columns={alt: "label"})
                    break
        if "label" not in df.columns:
            raise RuntimeError("CSV must contain a 'label' column.")

        # find filepath column
        path_col = None
        for c in ("filepath", "file", "path", "filename", "fname"):
            if c in df.columns:
                path_col = c
                break
        if path_col is None:
            raise RuntimeError("CSV must contain a 'filepath' or 'file' column with filenames/paths.")

        # build items exactly from CSV rows (no guessing)
        items = []
        for idx, row in df.iterrows():
            raw = str(row[path_col]).strip()
            # if bare filename, join with processed_dir
            if not os.path.isabs(raw):
                candidate = os.path.join(processed_dir, os.path.basename(raw))
            else:
                candidate = raw

            # accept .npy by default; allow .nii/.nii.gz if present
            if not (candidate.endswith(".npy") or candidate.endswith(".nii") or candidate.endswith(".nii.gz")):
                if os.path.exists(candidate + ".npy"):
                    candidate = candidate + ".npy"
            if not os.path.exists(candidate):
                raise FileNotFoundError(f"File listed in CSV not found: {candidate}")

            items.append({"path": candidate, "label": int(row["label"])})

        # allow selecting a subset of items via indices
        if indices is not None:
            items = [items[i] for i in indices]

        if len(items) == 0:
            raise RuntimeError("No dataset items found after processing CSV and processed_dir.")

        self.items = items
        # keep a small df in case other scripts expect it
        self.meta_df = pd.DataFrame([{"path": it["path"], "label": it["label"]} for it in items])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        path = it["path"]
        lab = int(it["label"])

        # load .npy or attempt nibabel for .nii
        if path.endswith(".npy"):
            vol = np.load(path).astype(np.float32)
        else:
            try:
                import nibabel as nib
                vol = nib.load(path).get_fdata().astype(np.float32)
            except Exception as e:
                raise RuntimeError(f"Failed to load {path}: {e}")

        # ensure 3D
        if vol.ndim == 4:
            # try reduce channels
            if vol.shape[0] == 1:
                vol = vol[0]
            else:
                vol = vol[..., 0] if vol.shape[-1] == 1 else vol[0]
        if vol.ndim != 3:
            raise RuntimeError(f"Volume is not 3D after loading: {path} shape={vol.shape}")

        # min-max normalize per-volume
        vmin, vmax = float(vol.min()), float(vol.max())
        if vmax > vmin:
            vol = (vol - vmin) / (vmax - vmin)
        else:
            vol = vol - vmin

        # add channel dim -> (1, D, H, W)
        vol = vol[np.newaxis, ...].astype(np.float32)

        # simple augmentations
        if self.augment:
            if np.random.rand() < 0.5:
                vol = np.flip(vol, axis=3).copy()
            if np.random.rand() < 0.25:
                k = np.random.choice([1,2,3])
                vol = np.rot90(vol, k=k, axes=(2,3)).copy()

        x = torch.from_numpy(vol).float()
        y = torch.tensor(lab, dtype=torch.float32)
        return x, y

    def __repr__(self):
        return f"CTVolumeDataset(n={len(self)}, augment={self.augment}, processed_dir='{self.processed_dir}')"

# small collate helper
def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.stack([b[1] for b in batch])
    return xs, ys


if __name__ == "__main__":
    # quick local test when running the file directly (keeps top-level import safe)
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/metadata.csv")
    p.add_argument("--processed", default="data/processed")
    args = p.parse_args()

    ds = CTVolumeDataset(args.csv, processed_dir=args.processed, augment=False)
    print(ds)
    x,y = ds[0]
    print("sample shapes:", x.shape, y.shape, y)
