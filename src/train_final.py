# src/train_final.py
"""
FINAL TRAINING SCRIPT — robust volume loading (fixes extra-dim bug)
Usage:
    python src/train_final.py --csv data/metadata.csv --epochs 30 --bs 2 --lr 1e-4 --base_ch 32
Note: expects .npy volumes in data/processed_cropped/
"""

import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix


# -----------------------
# Dataset (robust loader)
# -----------------------
class FinalCTDataset(Dataset):
    def __init__(self, csv_path, data_dir="data/processed_cropped", indices=None):
        self.df = pd.read_csv(csv_path)
        self.data_dir = data_dir

        if not os.path.isdir(data_dir):
            raise RuntimeError(f"Data dir not found: {data_dir}")

        all_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".npy")])
        if len(all_files) == 0:
            raise RuntimeError(f"No .npy files found in {data_dir}")

        # Use first N files to match CSV length (best-effort)
        n = len(self.df)
        if len(all_files) < n:
            raise RuntimeError(f"Not enough .npy files in {data_dir} ({len(all_files)} < {n})")
        self.files = all_files[:n]

        if indices is None:
            self.indices = list(range(len(self.df)))
        else:
            self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        true_idx = self.indices[idx]
        fname = self.files[true_idx]
        label = int(self.df.iloc[true_idx]["label"])
        path = os.path.join(self.data_dir, fname)

        vol = np.load(path)

        # --- make volume 3D robustly (D,H,W) ---
        # Remove trivial singleton axes until 3D
        vol = np.asarray(vol)
        # If vol has shape like (1, D, H, W) or (1,1,D,H,W) etc, squeeze leading singletons
        # But be careful not to remove a meaningful channel axis, so loop until ndim == 3 or no singleton dims left
        changed = True
        while vol.ndim > 3 and changed:
            changed = False
            # prefer to remove leading singleton dims
            if vol.shape[0] == 1:
                vol = vol[0]
                changed = True
            # else remove trailing singleton if exists
            elif vol.shape[-1] == 1:
                vol = vol[..., 0]
                changed = True
            else:
                # nothing obvious to squeeze -> break
                break

        if vol.ndim != 3:
            # final fallback: try squeezing all singletons
            vol = np.squeeze(vol)
        if vol.ndim != 3:
            raise RuntimeError(f"Volume {path} could not be coerced to 3D. final shape: {vol.shape}")

        vol = vol.astype(np.float32)

        # Normalize per-volume to [0,1]
        vmin = float(np.min(vol))
        vmax = float(np.max(vol))
        if vmax > vmin:
            vol = (vol - vmin) / (vmax - vmin)
        else:
            vol = vol - vmin  # constant volume => zeros

        # Add single channel -> (1, D, H, W)
        vol = np.expand_dims(vol, axis=0).astype(np.float32)

        # Return tensor (C, D, H, W) and label tensor (1,)
        return torch.from_numpy(vol), torch.tensor([label], dtype=torch.float32)


# -----------------------
# Simple 3D model
# -----------------------
class Simple3DNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=32):
        super().__init__()

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm3d(out_c),
                nn.ReLU(inplace=True)
            )

        b = base_ch
        self.enc = nn.Sequential(
            block(in_ch, b),
            block(b, b * 2),
            nn.MaxPool3d(2),
            block(b * 2, b * 4),
            nn.MaxPool3d(2),
            block(b * 4, b * 8),
            nn.AdaptiveAvgPool3d(1),
        )
        self.fc = nn.Linear(b * 8, 1)

    def forward(self, x):
        # x expected shape: (B, C, D, H, W)
        x = self.enc(x)
        x = x.view(x.shape[0], -1)
        return self.fc(x)


# -----------------------
# Train / Eval
# -----------------------
def train(args):
    print("\nStarting training...\n")
    df = pd.read_csv(args.csv)
    n = len(df)
    idxs = np.arange(n)
    np.random.seed(42)
    np.random.shuffle(idxs)

    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_idx = idxs[:n_train]
    val_idx = idxs[n_train:n_train + n_val]
    test_idx = idxs[n_train + n_val:]

    train_ds = FinalCTDataset(args.csv, data_dir=args.data_dir, indices=train_idx)
    val_ds = FinalCTDataset(args.csv, data_dir=args.data_dir, indices=val_idx)
    test_ds = FinalCTDataset(args.csv, data_dir=args.data_dir, indices=test_idx)

    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = Simple3DNet(in_ch=1, base_ch=args.base_ch).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    run_dir = Path(args.out) / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    best_auc = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)           # (B, C, D, H, W)
            yb = yb.to(device)           # (B,1)
            optimizer.zero_grad()
            out = model(xb)              # (B,1)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        avg_train_loss = running_loss / max(1, len(train_loader.dataset))

        # validate
        model.eval()
        y_true = []
        probs = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                out = model(xb)
                p = torch.sigmoid(out).cpu().numpy().ravel().tolist()
                probs += p
                y_true += yb.cpu().numpy().ravel().tolist()
        try:
            val_auc = roc_auc_score(y_true, probs)
        except Exception:
            val_auc = 0.0

        print(f"Epoch {epoch}/{args.epochs} train_loss={avg_train_loss:.4f} val_auc={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), run_dir / "best_model.pt")
            print("Saved best model (val_auc):", best_auc)

    # test
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    model.eval()
    y_true = []
    probs = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            out = model(xb)
            p = torch.sigmoid(out).cpu().numpy().ravel().tolist()
            probs += p
            y_true += yb.cpu().numpy().ravel().tolist()

    try:
        test_auc = roc_auc_score(y_true, probs)
    except Exception:
        test_auc = 0.0
    test_acc = accuracy_score(y_true, (np.array(probs) >= args.threshold).astype(int))
    cm = confusion_matrix(y_true, (np.array(probs) >= args.threshold).astype(int))

    print("\nTEST AUC:", test_auc)
    print("TEST ACC:", test_acc)
    print("CONFUSION MATRIX:\n", cm)
    print("\nArtifacts:", run_dir)


# -----------------------
# Argparse
# -----------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--data_dir", default="data/processed_cropped")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--base_ch", type=int, default=32)
    p.add_argument("--out", type=str, default="experiments_final")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    train(args)
