# src/train_small3d_focal.py
"""
Train a 3D CNN with Focal Loss for imbalanced chest CT classification.

Usage example (from project root C:\med-scan, venv active):
    python src/train_small3d_focal.py --csv data/metadata.csv --epochs 40 --bs 1 --lr 4e-5 --out experiments_focal --use_sampler --base_ch 32 --augment
"""
import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import argparse
import time
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset

from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

# Try to import your dataset & collate from src.dataset (collate optional)
try:
    from src.dataset import CTVolumeDataset, collate_fn  # collate_fn may or may not exist
except Exception:
    # if collate_fn isn't provided, set to None and still import dataset
    try:
        from src.dataset import CTVolumeDataset
        collate_fn = None
    except Exception as e:
        raise ImportError("Failed to import CTVolumeDataset from src.dataset. "
                          "Ensure src/dataset.py exists and project root is in PYTHONPATH. "
                          f"Import error: {e}")

# ----------------------------
# Model: Simple 3D CNN (configurable base channels)
# ----------------------------
class Simple3DNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=32, dropout=0.3):
        super().__init__()
        self.base_ch = base_ch
        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=3, padding=1, bias=True),
                nn.BatchNorm3d(out_c),
                nn.ReLU(inplace=True)
            )
        b = base_ch
        # keep explicit ordering so checkpointing is straightforward
        self.enc0 = block(in_ch, b)
        self.enc1 = block(b, b*2)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = block(b*2, b*4)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = block(b*4, b*8)
        self.pool_final = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(b*8, 1)

    def forward(self, x):
        x = self.enc0(x)
        x = self.enc1(x)
        x = self.pool1(x)
        x = self.enc2(x)
        x = self.pool2(x)
        x = self.enc3(x)
        x = self.pool_final(x)
        x = x.view(x.shape[0], -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x.view(-1, 1)

# ----------------------------
# Focal Loss
# ----------------------------
class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.view(-1, 1)
        targets = targets.view(-1, 1).float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        mod = (1.0 - p_t) ** self.gamma
        loss = self.alpha * mod * bce
        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss

# ----------------------------
# Utilities
# ----------------------------
def compute_metrics(y_true, probs, th=0.5):
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) > 1:
        try:
            auc = roc_auc_score(y_true, probs)
        except Exception:
            auc = 0.0
    else:
        auc = 0.0
    preds = (probs >= th).astype(int)
    acc = accuracy_score(y_true, preds)
    cm = confusion_matrix(y_true, preds)
    return {"auc": auc, "acc": acc, "cm": cm, "preds": preds}

def save_checkpoint(state, out_dir, name="best_model.pt"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    torch.save(state, os.path.join(out_dir, name))

def evaluate_model(model, loader, device):
    model.eval()
    y_true = []
    probs = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb)
            p = torch.sigmoid(out).cpu().numpy().ravel().tolist()
            probs += p
            y_true += yb.numpy().ravel().tolist()
    return np.array(y_true), np.array(probs)

# ----------------------------
# Training loop
# ----------------------------
def train(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    run_dir = Path(args.out) / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(run_dir, exist_ok=True)
    print("Run dir:", run_dir)

    # dataset (explicit processed_dir may be provided in metadata or dataset defaults)
    ds = CTVolumeDataset(args.csv, augment=True if args.augment else False)
    n = len(ds)
    print("Dataset size:", n)

    # create reproducible splits
    idxs = np.arange(n)
    rng = np.random.RandomState(42)
    rng.shuffle(idxs)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_idx = idxs[:n_train].tolist()
    val_idx = idxs[n_train:n_train + n_val].tolist()
    test_idx = idxs[n_train + n_val:].tolist()
    print("train/val/test sizes:", len(train_idx), len(val_idx), len(test_idx))

    # Use torch.utils.data.Subset (picklable) for multiprocessing compatibility
    base_ds = CTVolumeDataset(args.csv, augment=True if args.augment else False)
    train_ds = Subset(base_ds, train_idx)
    val_ds = Subset(base_ds, val_idx)
    test_ds = Subset(base_ds, test_idx)

    # sampler helper (reads labels by indexing the dataset)
    def make_sampler(subset_ds):
        labels = []
        try:
            for i in range(len(subset_ds)):
                _, y = subset_ds[i]
                labels.append(int(y.item() if torch.is_tensor(y) else y))
            labels = np.array(labels)
        except Exception:
            return None
        if len(np.unique(labels)) < 2:
            return None
        class_counts = np.bincount(labels.astype(int))
        weights_per_class = 1.0 / (class_counts + 1e-6)
        sample_weights = weights_per_class[labels.astype(int)]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        return sampler

    train_sampler = make_sampler(train_ds) if args.use_sampler else None

    # DataLoaders (collate_fn can be None)
    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=(train_sampler is None),
                              sampler=train_sampler, num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    # model
    model = Simple3DNet(in_ch=1, base_ch=args.base_ch, dropout=args.dropout).to(device)
    print("Model base_ch:", args.base_ch)

    criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma, reduction='mean')
    print(f"Using FocalLoss alpha={args.focal_alpha} gamma={args.focal_gamma}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)  # no verbose
    scaler = torch.cuda.amp.GradScaler()

    # read global label counts (for info)
    try:
        df = pd.read_csv(args.csv)
        n_pos = int((df['label'] == 1).sum())
        n_neg = int((df['label'] == 0).sum())
        print("CSV label counts (global): pos", n_pos, "neg", n_neg)
    except Exception:
        pass

    best_val_auc = -1.0
    best_epoch = -1
    no_improve = 0
    history = []

    def run_one_epoch(ep):
        model.train()
        running_loss = 0.0
        running_preds = []
        running_labels = []
        t0 = time.time()
        for i, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                out = model(xb)
                loss = criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * xb.size(0)
            probs = torch.sigmoid(out).detach().cpu().numpy().ravel().tolist()
            running_preds += probs
            running_labels += yb.detach().cpu().numpy().ravel().astype(int).tolist()

            if (i + 1) % args.log_interval == 0:
                print(f"  [ep{ep}] batch {i+1}/{len(train_loader)} loss={loss.item():.4f}")

        epoch_loss = running_loss / max(1, len(train_loader.dataset))
        try:
            epoch_auc = roc_auc_score(running_labels, running_preds) if len(set(running_labels))>1 else 0.0
        except Exception:
            epoch_auc = 0.0
        t1 = time.time()
        return epoch_loss, epoch_auc, (t1 - t0)

    def run_val():
        model.eval()
        y_true, probs = evaluate_model(model, val_loader, device)
        try:
            val_auc = roc_auc_score(y_true, probs) if len(set(y_true))>1 else 0.0
        except Exception:
            val_auc = 0.0
        val_loss = 0.0
        n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                with torch.cuda.amp.autocast():
                    out = model(xb)
                    loss = criterion(out, yb)
                val_loss += loss.item() * xb.size(0)
                n += xb.size(0)
        val_loss = val_loss / max(1, n)
        return val_loss, val_auc, y_true, probs

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        train_loss, train_auc, _ = run_one_epoch(ep)
        val_loss, val_auc, y_val, p_val = run_val()

        scheduler.step(val_auc)

        print(f"Ep {ep}/{args.epochs} time={int(time.time()-t_ep)}s train_loss={train_loss:.4f} train_auc={train_auc:.4f} val_loss={val_loss:.4f} val_auc={val_auc:.4f}")
        history.append({"epoch": ep, "train_loss": train_loss, "train_auc": train_auc, "val_loss": val_loss, "val_auc": val_auc})
        pd.DataFrame(history).to_csv(run_dir / "log.csv", index=False)

        if val_auc > best_val_auc + 1e-6:
            best_val_auc = val_auc
            best_epoch = ep
            no_improve = 0
            print(f"Saved best model (val_auc): {val_auc:.6f} -> {run_dir / 'best_model.pt'}")
            save_checkpoint({"epoch": ep, "model_state": model.state_dict(), "optim_state": optimizer.state_dict(), "val_auc": val_auc, "args": vars(args)}, str(run_dir), "best_model.pt")
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{args.early_stop})")
        if no_improve >= args.early_stop:
            print("Early stopping triggered.")
            break

    # final evaluation
    print("Evaluating best checkpoint on test set...")
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    y_test, p_test = evaluate_model(model, test_loader, device)
    metrics = compute_metrics(y_test, p_test, th=args.threshold)
    print("TEST: auc", metrics["auc"], "acc", metrics["acc"])
    print("Confusion matrix:\n", metrics["cm"])
    preds_df = pd.DataFrame({"label": y_test.astype(int), "prob": p_test, "pred": metrics["preds"]})
    preds_df.to_csv(run_dir / "predictions.csv", index=False)
    print("Run finished. Artifacts in:", run_dir)

# ----------------------------
# Argparse & entrypoint
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="metadata.csv with columns: path,label")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--out", type=str, default="experiments")
    p.add_argument("--use_sampler", action="store_true")
    p.add_argument("--base_ch", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--early_stop", type=int, default=3)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--focal_alpha", type=float, default=1.0)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    print("Device available:", torch.cuda.is_available())
    train(args)
