# train_resnet3d.py
"""
Train a 3D ResNet-18 model on CT volumes.
Works directly with CTVolumeDataset (dataset.py).

Features:
- Stratified train/val/test split
- Mixed precision (torch.amp)
- BCEWithLogitsLoss + pos_weight
- WeightedRandomSampler (optional)
- ReduceLROnPlateau scheduler
- Checkpoint saving (best by val AUC)
"""

import os
import argparse
import time
from datetime import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

from dataset import CTVolumeDataset


# ------------------------------------------------------
# 🔥 3D ResNet-18 (simple implementation)
# ------------------------------------------------------

def conv3x3x3(in_ch, out_ch, stride=1):
    return nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        self.conv1 = conv3x3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)

        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv3d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes)
            )

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


class ResNet3D(nn.Module):
    def __init__(self, block=BasicBlock3D, layers=[2, 2, 2, 2], num_classes=1):
        super().__init__()
        self.inplanes = 64

        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        layers = [block(self.inplanes, planes, stride)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(block(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x).flatten(1)
        return self.fc(x)


# ------------------------------------------------------
# Helpers
# ------------------------------------------------------

def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.stack([b[1] for b in batch])
    return xs, ys


def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    losses, preds_all, targets_all = [], [], []

    for xb, yb in tqdm(loader, desc="Train", leave=False):
        xb, yb = xb.to(device), yb.to(device).unsqueeze(1)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type):
            out = model(xb)
            loss = criterion(out, yb)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        losses.append(loss.item())
        preds_all += torch.sigmoid(out).detach().cpu().numpy().ravel().tolist()
        targets_all += yb.cpu().numpy().ravel().tolist()

    auc = roc_auc_score(targets_all, preds_all) if len(set(targets_all)) > 1 else 0.0
    return np.mean(losses), auc


def eval_epoch(model, loader, criterion, device):
    model.eval()
    losses, preds_all, targets_all = [], [], []

    with torch.no_grad():
        for xb, yb in tqdm(loader, desc="Valid", leave=False):
            xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
            out = model(xb)
            loss = criterion(out, yb)

            losses.append(loss.item())
            preds_all += torch.sigmoid(out).cpu().numpy().ravel().tolist()
            targets_all += yb.cpu().numpy().ravel().tolist()

    auc = roc_auc_score(targets_all, preds_all) if len(set(targets_all)) > 1 else 0.0
    acc = accuracy_score(targets_all, [1 if p >= 0.5 else 0 for p in preds_all])

    return np.mean(losses), auc, acc


# ------------------------------------------------------
# Main Training Loop
# ------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/metadata.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="experiments_resnet3d")
    parser.add_argument("--use_sampler", action="store_true")
    args = parser.parse_args()

    # Setup
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.out, f"run_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on:", device)

    df = pd.read_csv(args.csv)
    y = df["label"].values

    # Dataset
    ds = CTVolumeDataset(args.csv, augment=True)

    # Stratified split
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=0.15, stratify=y, random_state=42)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.15, stratify=y[train_idx], random_state=42)

    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)
    test_ds = Subset(ds, test_idx)

    # Weighted sampler
    sampler = None
    if args.use_sampler:
        train_labels = y[train_idx]
        class_count = np.bincount(train_labels)
        class_weight = 1.0 / (class_count + 1e-6)
        sample_weights = class_weight[train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=args.bs, sampler=sampler,
                              shuffle=(sampler is None), num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # Model
    model = ResNet3D().to(device)

    # Loss with pos_weight
    pos = y.sum()
    neg = len(y) - pos
    pos_weight = torch.tensor([neg / (pos + 1e-6)], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler()

    best_auc = -1

    # Training Loop
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_auc = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
        val_loss, val_auc, val_acc = eval_epoch(model, val_loader, criterion, device)
        t1 = time.time()

        print(f"Ep {ep}/{args.epochs} | {t1 - t0:.1f}s | "
              f"train_loss={tr_loss:.4f} auc={tr_auc:.4f} | "
              f"val_loss={val_loss:.4f} auc={val_auc:.4f} acc={val_acc:.4f}")

        scheduler.step(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
            print("🔥 Saved best model!")

    # Final test
    print("\nLoading best model...")
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device))

    test_loss, test_auc, test_acc = eval_epoch(model, test_loader, criterion, device)
    print("\n=========== TEST RESULTS ===========")
    print("Loss:", test_loss)
    print("AUC :", test_auc)
    print("ACC :", test_acc)
    print("====================================")

    print("Run finished:", run_dir)


if __name__ == "__main__":
    main()
