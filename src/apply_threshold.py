# src/apply_threshold.py
import pandas as pd, numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, roc_auc_score

CSV = "experiments_full\\run_20251207_222211\\predictions.csv"   # adjust if needed
OUT = "experiments_full\\run_20251207_222211\\predictions_thr.csv"
THR = 0.08   # set 0.08 or 0.21

df = pd.read_csv(CSV)
y = df['label'].values
p = df['prob'].values
pred = (p >= THR).astype(int)
df['pred_thr'] = pred
df.to_csv(OUT, index=False)

print("Threshold:", THR)
print("AUC:", roc_auc_score(y,p))
print("Confusion:\n", confusion_matrix(y,pred))
print("Acc:", accuracy_score(y,pred), "F1:", f1_score(y,pred))
print("Saved:", OUT)
