# src/evaluate.py
"""
Robust evaluator for Simple3DNet checkpoints.

Usage (from project root C:\med-scan):
    python src\evaluate.py --run_dir experiments_full --latest --bs 1

This script will:
- append project root to sys.path
- load dataset (src.dataset.CTVolumeDataset)
- try to load the checkpoint into Simple3DNet
  * if state_dict shapes mismatch, it will try to infer base_ch and recreate the model
  * if still failing, it will load with strict=False and continue
- run inference, compute AUC/accuracy/confusion matrix
- save predictions.csv into the run directory
"""
import sys, os, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)
print("PYTHONPATH FIX APPLIED, ROOT =", ROOT)

import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

# local imports
from src.dataset import CTVolumeDataset
from src.train_small3d_improved_v3 import Simple3DNet, collate_fn

def find_latest_run(folder):
    if not os.path.isdir(folder):
        return None
    runs = [os.path.join(folder, d) for d in os.listdir(folder) if d.startswith("run_") and os.path.isdir(os.path.join(folder, d))]
    if not runs:
        return None
    runs = sorted(runs, key=lambda p: os.path.getmtime(p), reverse=True)
    return runs[0]

def load_checkpoint(path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location=device)
    return ckpt

def infer_base_ch_from_state_dict(sd):
    """
    Try to infer base_ch from state_dict keys like 'enc.0.0.weight' shape -> (C_out, C_in, ...)
    Return inferred base_ch (int) or None.
    """
    # Look for patterns 'enc.0.0.weight' or 'enc.0.weight' depending on implementation
    for k in sd.keys():
        if re.search(r"enc\.[0]\.[0]\.weight", k) or re.search(r"enc\.0\.0\.weight", k) or re.search(r"enc\.0\.weight", k):
            try:
                tensor = sd[k]
                if hasattr(tensor, "shape"):
                    # first dim is out-channels for first encoder block
                    c = tensor.shape[0]
                    if isinstance(c, int) and c > 0:
                        return int(c)
            except Exception:
                continue
    # fallback: try to find enc.1 weights and divide by 2 (if enc doubling pattern used)
    for k in sd.keys():
        m = re.search(r"enc\.1\.[0]\.weight", k)
        if m:
            try:
                c = sd[k].shape[0]
                # if typical pattern doubles base_ch at enc1 (base_ch*2 = enc1 out), infer base_ch = c//2
                if c % 2 == 0:
                    return int(c // 2)
            except Exception:
                continue
    return None

def safe_load_state(model, sd):
    """
    Try strict load, if fails attempt tolerant loading and report skipped keys.
    Returns (loaded_model, missing_keys, unexpected_keys)
    """
    try:
        model.load_state_dict(sd)
        return model, [], []
    except Exception as e:
        print("Direct load_state_dict failed:", e)
        # try stripping 'module.' prefixes
        new_sd = {}
        for k, v in sd.items():
            new_k = k.replace("module.", "") if k.startswith("module.") else k
            new_sd[new_k] = v
        # try direct strict load with stripped keys
        try:
            model.load_state_dict(new_sd)
            return model, [], []
        except Exception as e2:
            print("Stripped 'module.' load failed:", e2)
            # final attempt: load with strict=False and capture missing/unexpected
            missing_keys = []
            unexpected_keys = []
            # use the state_dict API to get missing/unexpected
            res = model.load_state_dict(new_sd, strict=False)
            # res is a NamedTuple with missing_keys and unexpected_keys in PyTorch
            missing_keys = getattr(res, 'missing_keys', [])
            unexpected_keys = getattr(res, 'unexpected_keys', [])
            return model, missing_keys, unexpected_keys

def evaluate_model(model, loader, device):
    model.eval()
    probs = []
    targets = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb)
            p = torch.sigmoid(out).cpu().numpy().ravel().tolist()
            probs += p
            targets += yb.numpy().ravel().tolist()
    return np.array(probs), np.array(targets)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True, help="Path to experiment run or experiments parent folder")
    parser.add_argument("--csv", default="data/metadata.csv")
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--latest", action="store_true", help="If run_dir is parent experiments folder, pick latest run_*")
    args = parser.parse_args()

    run_dir = args.run_dir
    # if parent experiments folder, optionally pick latest
    if args.latest:
        latest = find_latest_run(run_dir)
        if latest is None:
            print("No run_* directories found in", run_dir)
            return
        run_dir = latest
    else:
        # if user passed experiments parent, auto-pick most recent run inside it
        if os.path.isdir(run_dir) and any(name.startswith("run_") for name in os.listdir(run_dir)):
            latest = find_latest_run(run_dir)
            if latest:
                print(f"Note: run_dir appears to be experiments parent. Using latest run: {latest}")
                run_dir = latest

    print("Using run_dir:", run_dir)
    ckpt_path = os.path.join(run_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        print("Checkpoint best_model.pt not found at:", ckpt_path)
        return

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    print("Device:", device)

    if not os.path.exists(args.csv):
        print("Metadata CSV not found:", args.csv)
        return

    # load dataset
    ds = CTVolumeDataset(args.csv, augment=False)
    print("Dataset loaded, n =", len(ds))
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=2, collate_fn=collate_fn)

    # load checkpoint
    ckpt = load_checkpoint(ckpt_path, device)
    # if checkpoint wraps state_dict in dict keys (common), try to extract
    if isinstance(ckpt, dict):
        # common keys: 'state_dict', 'model_state', 'model' ...
        sd = None
        for candidate in ["state_dict", "model_state", "model", "state"]:
            if candidate in ckpt:
                sd = ckpt[candidate]
                break
        if sd is None:
            # maybe checkpoint itself is the state_dict (mapping)
            sd = ckpt
    else:
        sd = ckpt

    # If sd still contains a checkpoint with nested dicts, try common
    if isinstance(sd, dict) and any(isinstance(v, torch.Tensor) for v in sd.values()):
        state_dict = sd
    else:
        # fallback: if ckpt contained nested content, look for 'net' or similar
        # simply try to find any mapping that looks like a state_dict
        state_dict = None
        for v in ckpt.values() if isinstance(ckpt, dict) else []:
            if isinstance(v, dict) and any(isinstance(x, torch.Tensor) for x in v.values()):
                state_dict = v
                break
        if state_dict is None:
            # final fallback: use ckpt as-is
            state_dict = sd

    # ensure keys are tensors (if loaded from CPU)
    # Attempt to remove 'module.' prefixes if present
    sd_keys = list(state_dict.keys())
    if any(k.startswith("module.") for k in sd_keys):
        new_sd = {}
        for k, v in state_dict.items():
            new_sd[k.replace("module.", "")] = v
        state_dict = new_sd

    # 1) Try to instantiate default model and load
    print("Attempting to load model with default Simple3DNet()")
    model = Simple3DNet().to(device)
    try:
        model.load_state_dict(state_dict)
        print("Loaded checkpoint into default model successfully.")
    except Exception as e:
        print("Default load failed due to mismatch:", e)
        # 2) Attempt to infer base_ch from state_dict and re-create model
        inferred = infer_base_ch_from_state_dict(state_dict)
        if inferred is not None:
            print("Inferred base_ch from checkpoint:", inferred)
            try:
                model = Simple3DNet(base_ch=inferred).to(device)
                model.load_state_dict(state_dict)
                print(f"Loaded checkpoint using Simple3DNet(base_ch={inferred}).")
            except Exception as e2:
                print("Load with inferred base_ch failed:", e2)
                # 3) final fallback: attempt tolerant load strict=False
                print("Attempting tolerant load with strict=False (weights that mismatch will be skipped).")
                model = Simple3DNet(base_ch=inferred if inferred is not None else 24).to(device)
                model, missing_keys, unexpected_keys = safe_load_state(model, state_dict)
                if missing_keys or unexpected_keys:
                    print("Warning: missing keys:", missing_keys)
                    print("Warning: unexpected keys:", unexpected_keys)
                else:
                    print("Loaded with strict=False (no listed missing/unexpected keys).")
        else:
            # could not infer base_ch, try tolerant load
            print("Could not infer base_ch from checkpoint. Trying tolerant load with strict=False using default model.")
            model, missing_keys, unexpected_keys = safe_load_state(model, state_dict)
            if missing_keys or unexpected_keys:
                print("Warning: missing keys:", missing_keys)
                print("Warning: unexpected keys:", unexpected_keys)
            else:
                print("Loaded with strict=False (no missing/unexpected keys).")

    # run evaluation
    probs, targets = evaluate_model(model, loader, device)
    if len(targets) == 0:
        print("No samples evaluated; aborting.")
        return

    auc = roc_auc_score(targets, probs) if len(set(targets)) > 1 else 0.0
    preds_bin = (probs >= 0.5).astype(int)
    acc = accuracy_score(targets, preds_bin)
    cm = confusion_matrix(targets, preds_bin)

    print(f"EVAL results: n={len(targets)} auc={auc:.4f} acc={acc:.4f}")
    print("Confusion matrix:\n", cm)

    out_df = pd.DataFrame({
        "index": np.arange(len(probs)),
        "label": targets.astype(int),
        "prob": probs,
        "pred": preds_bin
    })
    out_csv = os.path.join(run_dir, "predictions.csv")
    out_df.to_csv(out_csv, index=False)
    print("Saved predictions to:", out_csv)

if __name__ == "__main__":
    main()
