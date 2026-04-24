# train_small3d_improved_v3.py
"""
Improved 3D training script with stratified splits and safer dry_run.
- Stratified train/val/test using sklearn.train_test_split
- pos_weight for BCE
- optional WeightedRandomSampler (computed from training split)
- ReduceLROnPlateau (no verbose kw for older PyTorch)
- torch.amp mixed precision
- progress bars, early stopping, checkpointing
"""
import os
import time
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from dataset import CTVolumeDataset

# ---------------- Model ----------------
class Simple3DNet(nn.Module):
    def __init__(self, in_channels=1, nclasses=1, base_ch=24, dropout_p=0.4):
        super().__init__()
        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(2)
            )
        self.enc = nn.Sequential(
            conv_block(in_channels, base_ch),        # /2
            conv_block(base_ch, base_ch*2),          # /4
            conv_block(base_ch*2, base_ch*4),        # /8
            conv_block(base_ch*4, base_ch*8),        # /16
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(base_ch*8, nclasses)

    def forward(self, x):
        x = self.enc(x)
        x = self.pool(x).view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# ---------------- utilities ----------------
def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.stack([b[1] for b in batch])
    return xs, ys

def train_epoch(model, loader, opt, crit, scaler, device):
    model.train()
    losses = []
    preds_all = []
    targets_all = []
    pbar = tqdm(loader, desc="Train", leave=False)
    for xb, yb in pbar:
        xb = xb.to(device)
        yb = yb.to(device).unsqueeze(1)
        opt.zero_grad()
        with torch.amp.autocast(device_type=device.type):
            logits = model(xb)
            loss = crit(logits, yb)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        preds_all += torch.sigmoid(logits).detach().cpu().numpy().ravel().tolist()
        targets_all += yb.detach().cpu().numpy().ravel().tolist()
        pbar.set_postfix(loss=f"{np.mean(losses):.4f}")
    auc = roc_auc_score(targets_all, preds_all) if len(set(targets_all))>1 else 0.0
    return np.mean(losses), auc

def valid_epoch(model, loader, crit, device):
    model.eval()
    losses = []
    preds_all = []
    targets_all = []
    with torch.no_grad():
        pbar = tqdm(loader, desc="Valid", leave=False)
        for xb, yb in pbar:
            xb = xb.to(device)
            yb = yb.to(device).unsqueeze(1)
            logits = model(xb)
            loss = crit(logits, yb)
            losses.append(loss.item())
            preds_all += torch.sigmoid(logits).cpu().numpy().ravel().tolist()
            targets_all += yb.cpu().numpy().ravel().tolist()
            pbar.set_postfix(loss=f"{np.mean(losses):.4f}")
    auc = roc_auc_score(targets_all, preds_all) if len(set(targets_all))>1 else 0.0
    preds_bin = [1 if p>=0.5 else 0 for p in preds_all]
    acc = accuracy_score(targets_all, preds_bin) if len(targets_all)>0 else 0.0
    return np.mean(losses), auc, acc, targets_all, preds_all

# ---------------- main ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/metadata.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--out", default="experiments")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--use_sampler", action="store_true", help="use WeightedRandomSampler for class balance (train subset)")
    parser.add_argument("--base_ch", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--no_torchio", action="store_true", help="disable torchio even if installed")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.out, f"run_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Run dir:", run_dir)
    print("Device:", device)

    # load metadata and dataset
    df = pd.read_csv(args.csv)
    ds = CTVolumeDataset(args.csv, augment=not args.no_torchio)

    # get labels from df (assumes df rows correspond to ds.items order)
    labels = df['label'].values
    n = len(labels)
    if n != len(ds):
        # fallback: extract labels from ds.items if available
        try:
            labels = np.array([it['label'] for it in ds.items])
        except Exception:
            raise RuntimeError("metadata length and dataset length mismatch; please ensure metadata.csv aligns with processed npy files.")
        n = len(labels)

    # if dry_run: choose a small stratified subset keeping both classes
    if args.dry_run:
        small_n = min(16, n)
        # ensure at least one example per class in subset
        # use stratified sampling to get roughly balanced small set
        try:
            idx_small, _ = train_test_split(np.arange(n), train_size=small_n, stratify=labels, random_state=42)
            base_indices = idx_small
        except Exception:
            # fallback: pick small random sample and hope both classes exist
            rng = np.random.default_rng(42)
            base_indices = rng.choice(np.arange(n), size=small_n, replace=False)
    else:
        base_indices = np.arange(n)

    # Now perform stratified train/val/test on base_indices
    base_labels = labels[base_indices]
    # first split: train_temp + test (test_size = 15% of base)
    test_size = 0.15
    val_size = 0.15 / (1 - test_size)  # proportion of remaining for val
    train_idx, test_idx = train_test_split(base_indices, test_size=test_size, stratify=base_labels, random_state=42)
    # split train into train + val
    train_idx, val_idx = train_test_split(train_idx, test_size=val_size, stratify=labels[train_idx], random_state=42)

    train_ds = Subset(ds, train_idx.tolist())
    val_ds = Subset(ds, val_idx.tolist())
    test_ds = Subset(ds, test_idx.tolist())

    print(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # Build sampler from training subset labels (safe)
    sampler = None
    if args.use_sampler:
        train_labels = np.array([labels[i] for i in train_idx])
        unique, counts = np.unique(train_labels, return_counts=True)
        class_counts = dict(zip(unique.tolist(), counts.tolist()))
        weight_per_class = {int(k): 1.0 / (v + 1e-6) for k, v in class_counts.items()}
        samples_weight = np.array([weight_per_class[int(l)] for l in train_labels])
        samples_weight = torch.from_numpy(samples_weight).double()
        sampler = WeightedRandomSampler(samples_weight, num_samples=len(samples_weight), replacement=True)
        print("Using WeightedRandomSampler (train subset class counts):", class_counts)

    # DataLoaders
    if args.use_sampler and sampler is not None:
        train_loader = DataLoader(train_ds, batch_size=args.bs, sampler=sampler, num_workers=2, collate_fn=collate_fn)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=2, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=2, collate_fn=collate_fn)

    # model
    model = Simple3DNet(base_ch=args.base_ch, dropout_p=args.dropout).to(device)

    # pos_weight from full csv (global)
    pos = float(df['label'].sum())
    neg = float(len(df) - pos)
    pos_weight = torch.tensor([(neg/(pos+1e-6))], dtype=torch.float32).to(device)
    print("pos_weight:", pos_weight.item())

    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    # ReduceLROnPlateau without verbose kw to support older torch
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=2)

    scaler = torch.amp.GradScaler()

    best_auc = -1.0
    no_improve = 0

    for ep in range(1, args.epochs+1):
        t0 = time.time()
        train_loss, train_auc = train_epoch(model, train_loader, opt, crit, scaler, device)
        val_loss, val_auc, val_acc, val_targets, val_preds = valid_epoch(model, val_loader, crit, device)
        t1 = time.time()
        print(f"Ep {ep}/{args.epochs} time={t1-t0:.1f}s train_loss={train_loss:.4f} train_auc={train_auc:.4f} val_loss={val_loss:.4f} val_auc={val_auc:.4f} val_acc={val_acc:.4f}")

        # scheduler step (higher val_auc is better)
        try:
            scheduler.step(val_auc)
        except Exception:
            try:
                scheduler.step(val_loss)
            except Exception:
                pass

        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            ckpt = os.path.join(run_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt)
            print("Saved best model (val_auc):", best_auc)
            no_improve = 0
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{args.patience})")

        if no_improve >= args.patience:
            print("Early stopping triggered.")
            break

    # final test
    ckpt = os.path.join(run_dir, "best_model.pt")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        test_loss, test_auc, test_acc, test_targets, test_preds = valid_epoch(model, test_loader, crit, device)
        print("TEST: loss", test_loss, "auc", test_auc, "acc", test_acc)
        preds_bin = [1 if p>=0.5 else 0 for p in test_preds]
        cm = confusion_matrix(test_targets, preds_bin)
        print("Confusion matrix:\n", cm)
    else:
        print("No checkpoint found; skipping test.")

    print("Run finished. Artifacts in:", run_dir)

if __name__ == "__main__":
    main()
