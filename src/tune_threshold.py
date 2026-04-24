# src/tune_threshold.py
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

fn = "experiments_full\\run_20251207_222211\\predictions.csv"  # adjust path
df = pd.read_csv(fn)
y = df['label'].values
p = df['prob'].values

# AUC
auc = roc_auc_score(y, p)
print("AUC:", auc)

# search thresholds
thrs = np.linspace(0.0, 1.0, 101)
best_f1 = -1; best_thr_f1 = 0
best_j = -1; best_thr_j = 0
for t in thrs:
    pred = (p >= t).astype(int)
    f1 = f1_score(y, pred, zero_division=0)
    tpr = sum((y==1)&(pred==1))/max(1, sum(y==1))
    fpr = sum((y==0)&(pred==1))/max(1, sum(y==0))
    j = tpr - fpr
    if f1 > best_f1:
        best_f1, best_thr_f1 = f1, t
    if j > best_j:
        best_j, best_thr_j = j, t

print("Best F1 thr:", best_thr_f1, "F1:", best_f1)
print("Best Youden thr:", best_thr_j, "Youden:", best_j)

# show confusion at best_f1
pred = (p >= best_thr_f1).astype(int)
print("At F1-thr confusion:\n", confusion_matrix(y, pred))
print("Acc:", accuracy_score(y, pred), "F1:", f1_score(y, pred))
