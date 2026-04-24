# src/inference.py
import os
import json
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.cm as cm

import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
#  ResNet3D (same structure used for training)
# -------------------------
class BasicBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)

        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(x)
        out += identity
        return self.relu(out)


class ResNet3D(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.conv1 = nn.Conv3d(1, base, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(base)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(3, stride=2, padding=1)

        # ResNet-18 style: blocks 2-2-2-2
        self.layer1 = nn.Sequential(
            BasicBlock3D(base, base),
            BasicBlock3D(base, base)
        )
        self.layer2 = nn.Sequential(
            BasicBlock3D(base, base * 2, stride=2),
            BasicBlock3D(base * 2, base * 2)
        )
        self.layer3 = nn.Sequential(
            BasicBlock3D(base * 2, base * 4, stride=2),
            BasicBlock3D(base * 4, base * 4)
        )
        self.layer4 = nn.Sequential(
            BasicBlock3D(base * 4, base * 8, stride=2),
            BasicBlock3D(base * 8, base * 8)
        )

        self.avg = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(base * 8, 1)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg(x).flatten(1)
        return self.fc(x)


# -------------------------
#  Safe checkpoint loader (tolerant)
# -------------------------
def load_checkpoint_safe(model, ckpt_path):
    sd = torch.load(ckpt_path, map_location="cpu")
    # support different checkpoint wrappers
    if isinstance(sd, dict) and ("state_dict" in sd or "model_state" in sd):
        if "state_dict" in sd:
            sd = sd["state_dict"]
        elif "model_state" in sd:
            sd = sd["model_state"]

    model_sd = model.state_dict()
    new_sd = {}
    skipped = []
    for k in model_sd.keys():
        if k in sd and model_sd[k].shape == sd[k].shape:
            new_sd[k] = sd[k]
        else:
            skipped.append(k)
    model.load_state_dict(new_sd, strict=False)
    print(f"Loaded {len(new_sd)} tensors, skipped {len(skipped)} mismatched keys.")
    return skipped, sd  # return sd for inspection if needed


# -------------------------
#  Volume loader (npy)
# -------------------------
def load_volume(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Volume not found: {path}")
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 3:
        raise RuntimeError(f"Volume must be 3D. Got shape {arr.shape}")
    mn, mx = float(arr.min()), float(arr.max())
    if mx > mn:
        arr = (arr - mn) / (mx - mn)
    vol = torch.tensor(arr).unsqueeze(0).unsqueeze(0).float()  # (1,1,Z,H,W)
    return vol


# -------------------------
#  GradCAM 3D
# -------------------------
class GradCAM3D:
    def __init__(self, model, target_layer_name=None):
        self.model = model
        self.activ = None
        self.grad = None
        self.hook_module = None

        # choose a default layer name if not provided
        candidates = [target_layer_name] if target_layer_name else ["layer4", "layer3", "layer2", "layer1", "conv1"]
        # find the first matching module that's a nn.Module (prefer sequences)
        for cand in candidates:
            if cand is None:
                continue
            for name, module in model.named_modules():
                if cand in name:
                    self.hook_module = module
                    self.hook_name = name
                    break
            if self.hook_module is not None:
                break

        if self.hook_module is None:
            raise RuntimeError(f"Couldn't find a layer for Grad-CAM from candidates: {candidates}")

        # register hooks
        self.hook_module.register_forward_hook(self._forward_hook)
        # Use register_full_backward_hook if available to avoid partial backward hook issues
        if hasattr(self.hook_module, "register_full_backward_hook"):
            self.hook_module.register_full_backward_hook(self._backward_hook)
        else:
            # fallback (deprecated on newer torch)
            self.hook_module.register_backward_hook(self._backward_hook)

        print(f"GradCAM hooks registered on module: {self.hook_name} ({type(self.hook_module)})")

    def _forward_hook(self, module, inp, out):
        # out shape expected: (B, C, Z, H, W)
        self.activ = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        # grad_out[0] shape expected: (B, C, Z, H, W)
        # grad_out can be a tuple; we take first element
        g = grad_out[0] if isinstance(grad_out, tuple) else grad_out
        self.grad = g.detach()

    def generate_cam_2d(self, vol, collapse="max"):
        """
        vol: (1,1,Z,H,W) torch tensor on same device as model
        returns: heatmap (H,W) numpy array normalized 0..1
        """
        self.model.zero_grad()
        out = self.model(vol)               # forward
        score = out.view(-1)[0]             # single score
        score.backward()                    # backward to populate hooks

        if self.activ is None or self.grad is None:
            raise RuntimeError("GradCAM failed: hooks didn't capture activations/gradients.")

        activ = self.activ[0]  # (C, Z, H, W)
        grad = self.grad[0]    # (C, Z, H, W)

        # channel weights: global average pooling of gradients over spatial dims (Z,H,W)
        weights = grad.mean(dim=(1,2,3))   # (C,)
        # weighted combination
        cam3d = (weights[:, None, None, None] * activ).sum(dim=0)  # (Z,H,W)
        cam3d = F.relu(cam3d)
        cam3d = cam3d.cpu().numpy()

        # collapse depth to 2D: use max projection (robust)
        if collapse == "max":
            cam2d = cam3d.max(axis=0)
        elif collapse == "mean":
            cam2d = cam3d.mean(axis=0)
        else:
            cam2d = cam3d.max(axis=0)

        # normalize
        cam2d = cam2d - cam2d.min()
        denom = cam2d.max() + 1e-8
        cam2d = cam2d / denom
        return cam2d


# -------------------------
#  Helpers: save images & overlay (resizing handled)
# -------------------------
def save_png(arr, path):
    # arr expected 0..1 float or 0..255 uint8
    if arr.dtype != np.uint8:
        arr2 = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        arr2 = arr
    Image.fromarray(arr2).save(str(path))


def resize_to(img2d, target_shape):
    """Resize 2D numpy array (H,W) to target_shape (H_t, W_t). Uses cv2 if available, else PIL."""
    Ht, Wt = target_shape
    try:
        import cv2
        resized = cv2.resize((img2d * 255).astype(np.uint8), (Wt, Ht), interpolation=cv2.INTER_LINEAR)
        resized = resized.astype(np.float32) / 255.0
    except Exception:
        # PIL fallback
        im = Image.fromarray((np.clip(img2d, 0.0, 1.0) * 255.0).astype(np.uint8))
        im2 = im.resize((Wt, Ht), resample=Image.BILINEAR)
        resized = np.array(im2).astype(np.float32) / 255.0
    return resized


def save_overlay(slice_img_float, heatmap_float, path):
    """
    slice_img_float: (H,W) floats 0..1
    heatmap_float: (H',W') floats 0..1
    """
    Hs, Ws = slice_img_float.shape
    heat_resized = resize_to(heatmap_float, (Hs, Ws))  # 0..1

    slice_rgb = np.stack([slice_img_float]*3, axis=-1)
    # get colormap rgb 0..255
    heat_rgb = (cm.get_cmap("jet")(heat_resized)[...,:3] * 255.0).astype(np.uint8)
    slice_rgb_u8 = (np.clip(slice_rgb,0.0,1.0) * 255.0).astype(np.uint8)

    # weighted overlay
    alpha = 0.55
    overlay = (alpha * heat_rgb.astype(np.float32) + (1.0-alpha) * slice_rgb_u8.astype(np.float32)).astype(np.uint8)
    Image.fromarray(overlay).save(str(path))


# -------------------------
#  Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--target_layer", default=None, help="target layer name for GradCAM (e.g. 'layer4')")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")

    # create model and load checkpoint (tolerant)
    model = ResNet3D(base=32).to(device)
    skipped, raw_sd = load_checkpoint_safe(model, args.model)
    model.eval()

    # load volume
    vol = load_volume(args.input).to(device)  # (1,1,Z,H,W)
    _, _, Z, H, W = vol.shape
    print(f"Loaded volume shape Z,H,W = {Z},{H},{W}")

    # inference
    with torch.no_grad():
        out = model(vol)
        prob = float(torch.sigmoid(out).item())
        pred = int(prob >= 0.5)
    print(f"Prediction: prob={prob:.4f}, label={pred}")

    # try Grad-CAM
    gradcam_result = None
    try:
        cam_layer = args.target_layer
        cam = GradCAM3D(model, target_layer_name=cam_layer)
        heat = cam.generate_cam_2d(vol, collapse="max")  # (H2,W2) normalized
        gradcam_result = heat
        print("Grad-CAM computed.")
    except Exception as e:
        print("Grad-CAM failed:", e)
        gradcam_result = None

    # Save slice, heatmap, overlay, and JSON
    mid = Z // 2
    slice2d = vol.cpu().numpy()[0,0,mid]  # 0..1 float

    # Save slice
    save_png(slice2d, out_dir / "slice_mid.png")

    # Save heatmap if exists (resize to slice size first)
    if gradcam_result is not None:
        heat_resized = resize_to(gradcam_result, (slice2d.shape[0], slice2d.shape[1]))
        save_png(heat_resized, out_dir / "heatmap.png")
        save_overlay(slice2d, gradcam_result, out_dir / "overlay.png")
        gradcam_path = str(out_dir / "heatmap.png")
        overlay_path = str(out_dir / "overlay.png")
    else:
        gradcam_path = None
        overlay_path = None

    # Save JSON
    outjs = {
        "input": str(args.input),
        "model": str(args.model),
        "probability": prob,
        "label": pred,
        "threshold": 0.5,
        "gradcam": gradcam_path,
        "gradcam_layer": getattr(cam, "hook_name", None) if gradcam_result is not None else None,
        "notes": "Tolerant load; Grad-CAM may be null if layer mismatch or hook failure."
    }
    with open(out_dir / "prediction.json", "w") as f:
        json.dump(outjs, f, indent=2)

    print("Saved outputs in:", out_dir)
    print(json.dumps(outjs, indent=2))


if __name__ == "__main__":
    main()
