# src/train_small3d.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import os
import argparse
from sklearn.metrics import roc_auc_score, accuracy_score
from dataset import CTVolumeDataset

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
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device).unsqueeze(1)
        with torch.cuda.amp.autocast():
            logits = model(xb)
            loss = crit(logits, yb)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        losses.append(loss.item())
        preds_all += torch.sigmoid(logits).detach().cpu().numpy().ravel().tolist()
        targets_all += yb.detach().cpu().numpy().ravel().tolist()
    auc = roc_auc_score(targets_all, preds_all) if len(set(targets_all))>1 else 0.0
    return np.mean(losses), auc

def valid_epoch(model, loader, crit, device):
    model.eval()
    losses = []
    preds_all = []
    targets_all = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device).unsqueeze(1)
            logits = model(xb)
            loss = crit(logits, yb)
            losses.append(loss.item())
            preds_all += torch.sigmoid(logits).cpu().numpy().ravel().tolist()
            targets_all += yb.cpu().numpy().ravel().tolist()
    auc = roc_auc_score(targets_all, preds_all) if len(set(targets_all))>1 else 0.0
    preds_bin = [1 if p>=0.5 else 0 for p in preds_all]
    acc = accuracy_score(targets_all, preds_bin)
    return np.mean(losses), auc, acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/metadata.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="experiments")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = CTVolumeDataset(args.csv, augment=True)
    n = len(ds)
    val_n = max(1, int(0.15*n))
    test_n = max(1, int(0.15*n))
    train_n = n - val_n - test_n
    train_ds, val_ds, test_ds = random_split(ds, [train_n, val_n, test_n], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=2, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=2, collate_fn=collate_fn)

    model = Simple3DNet().to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler()

    best_auc = 0.0
    for ep in range(1, args.epochs+1):
        train_loss, train_auc = train_epoch(model, train_loader, opt, crit, scaler, device)
        val_loss, val_auc, val_acc = valid_epoch(model, val_loader, crit, device)
        print(f"Ep {ep}/{args.epochs}  train_loss={train_loss:.4f} train_auc={train_auc:.4f}  val_loss={val_loss:.4f} val_auc={val_auc:.4f} val_acc={val_acc:.4f}")
        # save if improved
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), os.path.join(args.out, "best_model.pt"))
            print("Saved best model (auc):", best_auc)

    # final test
    model.load_state_dict(torch.load(os.path.join(args.out, "best_model.pt")))
    test_loss, test_auc, test_acc = valid_epoch(model, test_loader, crit, device)
    print("TEST: loss", test_loss, "auc", test_auc, "acc", test_acc)

if __name__ == "__main__":
    main()
