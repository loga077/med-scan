# train_small3d_improved.py
import os
import argparse
import time
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import roc_auc_score, accuracy_score
from dataset import CTVolumeDataset
import numpy as np
from tqdm import tqdm

# Simple small 3D CNN
class Simple3DNet(nn.Module):
    def __init__(self, in_channels=1, nclasses=1):
        super().__init__()
        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(2)
            )
        self.enc = nn.Sequential(
            conv_block(in_channels, 16),   # /2
            conv_block(16, 32),           # /4
            conv_block(32, 64),           # /8
            conv_block(64, 128),          # /16
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(128, nclasses)

    def forward(self, x):
        x = self.enc(x)
        x = self.pool(x).view(x.size(0), -1)
        x = self.fc(x)
        return x

def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.stack([b[1] for b in batch])
    return xs, ys

def train_epoch(model, loader, opt, crit, scaler, device):
    model.train()
    losses = []
    preds_all = []
    targets_all = []
    pbar = tqdm(loader, desc="Train batch", leave=False)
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
        pbar = tqdm(loader, desc="Val batch", leave=False)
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
    return np.mean(losses), auc, acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/metadata.csv")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="experiments")
    parser.add_argument("--patience", type=int, default=3, help="early stopping patience on val AUC")
    parser.add_argument("--dry_run", action="store_true", help="run tiny quick test")
    args = parser.parse_args()

    # prepare outdir (timestamped)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.out, f"run_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    print("Run dir:", run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ds = CTVolumeDataset(args.csv, augment=True)
    if args.dry_run:
        # limit dataset size for quick test
        ds.items = ds.items[:8]

    n = len(ds)
    if n < 3:
        raise RuntimeError("Not enough samples in dataset. Check data/metadata.csv and processed npy files.")
    val_n = max(1, int(0.15*n))
    test_n = max(1, int(0.15*n))
    train_n = max(1, n - val_n - test_n)
    print(f"Dataset sizes: train={train_n}, val={val_n}, test={test_n}")

    train_ds, val_ds, test_ds = random_split(ds, [train_n, val_n, test_n], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=2, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=2, collate_fn=collate_fn)

    model = Simple3DNet().to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler()  # new recommended usage

    best_auc = -1.0
    no_improve = 0

    # training loop
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_auc = train_epoch(model, train_loader, opt, crit, scaler, device)
        val_loss, val_auc, val_acc = valid_epoch(model, val_loader, crit, device)
        t1 = time.time()

        print(f"Ep {ep}/{args.epochs}  time={t1-t0:.1f}s  train_loss={train_loss:.4f} train_auc={train_auc:.4f}  val_loss={val_loss:.4f} val_auc={val_auc:.4f} val_acc={val_acc:.4f}")

        # save checkpoint when improved
        if val_auc > best_auc:
            best_auc = val_auc
            ckpt_path = os.path.join(run_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            print("Saved best model (val_auc):", best_auc, "->", ckpt_path)
            no_improve = 0
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{args.patience})")

        # early stopping
        if no_improve >= args.patience:
            print("Early stopping triggered.")
            break

    # final test if best model exists
    best_path = os.path.join(run_dir, "best_model.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
        test_loss, test_auc, test_acc = valid_epoch(model, test_loader, crit, device)
        print("TEST: loss", test_loss, "auc", test_auc, "acc", test_acc)
    else:
        print("No checkpoint saved; skipping test.")

    print("Run finished. Artifacts in:", run_dir)

if __name__ == "__main__":
    main()
