# test_server_with_model.py
# Put this file in your project root and run: python test_server_with_model.py

import os
import io
import base64
from pathlib import Path
import glob
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, request, jsonify, send_from_directory

import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Config
# -------------------------
# Edit this if your checkpoint is in a different place
# or point to an exact path, e.g. "experiments_resnet3d/run_20251208_132611/best_model.pt"
MODEL_PATH = None
# auto-find a best_model under experiments_resnet3d
cands = sorted(glob.glob("experiments_resnet3d/**/best_model.pt", recursive=True))
if cands:
    MODEL_PATH = cands[-1]

# Target shape that model expects (Z, H, W) — change if your training used different size
TARGET_SHAPE = (96, 128, 128)

# -------------------------
# Flask app
# -------------------------
app = Flask(__name__, static_folder="static", template_folder=".")

# -------------------------
# Utilities: base64 <-> PIL
# -------------------------
def pil_to_dataurl(img_pil):
    buf = io.BytesIO()
    img_pil.save(buf, format='PNG')
    b = base64.b64encode(buf.getvalue()).decode('ascii')
    return 'data:image/png;base64,' + b

def b64_to_pil(data_uri):
    if not data_uri:
        return None
    if data_uri.startswith("data:"):
        b64 = data_uri.split(",",1)[1]
    else:
        b64 = data_uri
    b = base64.b64decode(b64)
    return Image.open(io.BytesIO(b)).convert("RGB")

def ensure_uint8(img):
    if isinstance(img, Image.Image):
        img = np.array(img)
    if img.dtype == np.uint8:
        return img
    a = img.astype(np.float32)
    mn, mx = a.min(), a.max()
    if mx > mn:
        a = (a - mn) / (mx - mn)
    else:
        a = np.zeros_like(a)
    return (a * 255).astype(np.uint8)

# -------------------------
# Model: ResNet3D (matching your inference architecture)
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
# GradCAM3D helper (simple)
# -------------------------
class GradCAM3D:
    def __init__(self, model, target_layer_name="layer4"):
        self.model = model
        self.target_layer_name = target_layer_name
        self.activ = None
        self.grad = None
        # register hooks on first matching module
        for name, module in model.named_modules():
            if target_layer_name in name and isinstance(module, nn.Sequential):
                module.register_forward_hook(self._forward_hook)
                module.register_full_backward_hook(self._backward_hook)
                break

    def _forward_hook(self, module, inp, out):
        # out: Tensor (B,C,Z,H,W)
        self.activ = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        # grad_out[0] shape (B,C,Z,H,W)
        self.grad = grad_out[0].detach()

    def generate(self, vol_tensor):
        # vol_tensor: (1,1,Z,H,W)
        self.model.zero_grad()
        out = self.model(vol_tensor)
        score = out.view(-1)[0]
        score.backward()

        activ = self.activ[0]   # (C, Z, H, W)
        grad = self.grad[0]     # (C, Z, H, W)
        # global avg pool grads -> channel weights
        weights = grad.mean(dim=(1,2,3))  # (C,)
        cam = (weights[:, None, None, None] * activ).sum(0)  # (Z,H,W)
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        # collapse depth -> 2D by taking max across Z
        cam2d = cam.max(axis=0)
        # normalize
        cam2d = cam2d - cam2d.min()
        cam2d = cam2d / (cam2d.max() + 1e-8)
        return cam2d

# -------------------------
# load model
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Server DEVICE:", device)

model = None
if MODEL_PATH:
    try:
        # infer base channels from checkpoint if possible (fallback to base=32)
        ck = torch.load(MODEL_PATH, map_location="cpu")
        # if the checkpoint contains a state dict wrapper:
        if isinstance(ck, dict) and "state_dict" in ck:
            ck = ck["state_dict"]
        # try to detect first conv key name and base channels
        sample_keys = list(ck.keys())
        base = 32
        for k in sample_keys:
            if "conv1.weight" in k or "conv1" in k:
                # shape example (48,1,3,3,3)
                shape = ck[k].shape
                if len(shape) >= 1:
                    base = int(shape[0])
                break
        model = ResNet3D(base=base).to(device)
        # tolerant load (copy matching-shaped tensors)
        model_sd = model.state_dict()
        new_sd = {}
        for k in model_sd.keys():
            if k in ck and ck[k].shape == model_sd[k].shape:
                new_sd[k] = ck[k]
        model.load_state_dict(new_sd, strict=False)
        print(f"Loaded model from {MODEL_PATH}. Matched tensors: {len(new_sd)}")
    except Exception as e:
        print("Failed to load model:", e)
        model = ResNet3D(base=32).to(device)
else:
    print("No MODEL_PATH found (set MODEL_PATH at top). Using fresh model instance.")
    model = ResNet3D(base=32).to(device)

# create a gradcam generator (safe)
try:
    gradcam_gen = GradCAM3D(model, target_layer_name="layer4")
except Exception as e:
    print("GradCAM creation failed:", e)
    gradcam_gen = None

# -------------------------
# The /predict route (your pasted function, integrated)
# -------------------------
@app.route("/predict", methods=["POST"])
def predict_real_model():
    if 'file' not in request.files:
        return jsonify({"error": "no file uploaded"}), 400
    f = request.files['file']
    fname = f.filename.lower()

    target_shape = TARGET_SHAPE

    # Read input
    try:
        if fname.endswith('.npy'):
            arr = np.load(f.stream)
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            elif arr.ndim == 4 and arr.shape[-1] == 1:
                arr = arr[...,0]
            elif arr.ndim != 3:
                arr = arr.reshape(arr.shape[0], arr.shape[1], arr.shape[2])
            vol = arr.astype(np.float32)
        else:
            pil = Image.open(f.stream).convert('L')
            img_np = np.array(pil).astype(np.float32)
            vol = img_np[np.newaxis, ...]  # (Z=1,H,W)
    except Exception as e:
        return jsonify({"error": f"failed to read file: {e}"}), 400

    # Normalize
    v_min, v_max = float(vol.min()), float(vol.max())
    if v_max > v_min:
        vol_norm = (vol - v_min) / (v_max - v_min)
    else:
        vol_norm = np.zeros_like(vol)

    # Resize/crop/pad to target_shape
    Z_in, H_in, W_in = vol_norm.shape
    Z_t, H_t, W_t = target_shape

    def resize_hw(slice2d, Ht, Wt):
        pil = Image.fromarray(ensure_uint8(slice2d))
        pil = pil.resize((Wt, Ht), resample=Image.BILINEAR)
        return np.array(pil).astype(np.float32) / 255.0

    vol_out = np.zeros((Z_t, H_t, W_t), dtype=np.float32)
    if Z_in == Z_t:
        for z in range(Z_t):
            vol_out[z] = resize_hw(vol_norm[z], H_t, W_t)
    else:
        xs = np.linspace(0, Z_in - 1, num=Z_t)
        for i, x in enumerate(xs):
            idx = int(round(x))
            idx = np.clip(idx, 0, Z_in - 1)
            vol_out[i] = resize_hw(vol_norm[idx], H_t, W_t)

    # Prepare tensor (1,1,Z,H,W)
    tensor = torch.from_numpy(vol_out).unsqueeze(0).unsqueeze(0).float().to(device)

    # Diagnostics
    tensor_stats = {
        "shape": list(tensor.shape),
        "min": float(tensor.min().cpu().numpy()),
        "max": float(tensor.max().cpu().numpy()),
        "mean": float(tensor.mean().cpu().numpy())
    }

    # Inference
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        if logits.ndim > 1 and logits.shape[-1] != 1:
            out_val = logits.view(logits.size(0), -1).mean(dim=1)
        else:
            out_val = logits.view(-1)
        logit = float(out_val[0].cpu().numpy())
        prob = float(torch.sigmoid(out_val[0]).cpu().numpy())
        pred = int(prob >= 0.5)

    # Create uploaded previews
    uploaded_slices = []
    n_preview = min(6, tensor.shape[2])
    idxs = np.linspace(0, tensor.shape[2]-1, n_preview).astype(int)
    for i in idxs:
        slice_img = (tensor.cpu().numpy()[0,0,i] * 255).astype(np.uint8)
        pil = Image.fromarray(slice_img).convert('RGB')
        uploaded_slices.append(pil_to_dataurl(pil))

    # GradCAM generation (fallback to tinted overlay if gradcam_gen missing)
    gradcam_slices = []
    try:
        if gradcam_gen is not None:
            # generate a 2D cam and create overlay for each preview
            cam2d = gradcam_gen.generate(tensor)   # normalized 0..1 (H,W)
            cam_uint8 = (cam2d * 255).astype(np.uint8)
            cam_pil = Image.fromarray(cam_uint8).convert('L').resize((W_t, H_t))
            for up_b64 in uploaded_slices:
                base = b64_to_pil(up_b64).convert('RGB')
                heat_rgb = ImageOps.colorize(cam_pil, black="black", white="red").resize(base.size)
                ov = Image.blend(base, heat_rgb, alpha=0.45)
                gradcam_slices.append(pil_to_dataurl(ov))
        else:
            for up_b64 in uploaded_slices:
                p = b64_to_pil(up_b64)
                tint = Image.new('RGB', p.size, (255,0,0)).resize(p.size)
                ov = Image.blend(p, tint, alpha=0.15)
                gradcam_slices.append(pil_to_dataurl(ov))
    except Exception as e:
        # degrade gracefully but return predictions + uploaded slices
        return jsonify({
            "error": "gradcam_failed",
            "detail": str(e),
            "tensor_stats": tensor_stats,
            "logit": logit,
            "prob": prob,
            "pred": pred,
            "uploaded_slices": uploaded_slices,
            "gradcam_slices": gradcam_slices
        }), 200

    return jsonify({
        "prob": prob,
        "pred": pred,
        "logit": logit,
        "tensor_stats": tensor_stats,
        "uploaded_slices": uploaded_slices,
        "gradcam_slices": gradcam_slices,
        # backwards compatible single keys
        "uploaded_preview": uploaded_slices[0] if uploaded_slices else None,
        "gradcam_base64": gradcam_slices[0] if gradcam_slices else None
    }), 200

# Simple root that serves result.html if present
@app.route("/", methods=["GET"])
def index():
    p = Path("result.html")
    if p.exists():
        return send_from_directory(".", "result.html")
    return "<html><body><h3>Put result.html in this folder to have the UI at /</h3></body></html>"

# Run app
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("Starting server on http://0.0.0.0:%d" % port)
    app.run(host="0.0.0.0", port=port, debug=True)
