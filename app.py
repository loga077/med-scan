# app.py
# Full server: /predict, /generate_report (POST), /update_model
# Save as app.py and run: python app.py

import os
import io
import glob
import json
import base64
import logging
from pathlib import Path
from typing import List

from flask import Flask, request, jsonify, send_from_directory, send_file, render_template_string
from PIL import Image, ImageOps
import numpy as np
import reportlab.lib.colors as colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- config ----------------
MODEL_PATH = None
# try to auto-find a best_model under experiments_resnet3d (adjust if you use another folder)
candidates = sorted(glob.glob("experiments_resnet3d/**/best_model.pt", recursive=True))
if candidates:
    MODEL_PATH = candidates[-1]

# Model target shape used for inference (Z, H, W). Set to whatever your model was trained with.
TARGET_SHAPE = (96, 128, 128)

# Flask app
app = Flask(__name__, static_folder="static", template_folder=".")
logging.basicConfig(level=logging.INFO)

# ---------------- utilities ----------------
def pil_to_dataurl(img_pil: Image.Image) -> str:
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

def b64_to_pil(data_uri: str) -> Image.Image:
    if not data_uri:
        return None
    if data_uri.startswith("data:"):
        b64 = data_uri.split(",",1)[1]
    else:
        b64 = data_uri
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

def ensure_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float32)
    mn, mx = a.min(), a.max()
    if mx > mn:
        a = (a - mn) / (mx - mn)
    else:
        a = np.zeros_like(a)
    return (a * 255).astype(np.uint8)

# ---------------- model classes ----------------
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
        self.layer1 = nn.Sequential(BasicBlock3D(base, base), BasicBlock3D(base, base))
        self.layer2 = nn.Sequential(BasicBlock3D(base, base * 2, stride=2), BasicBlock3D(base * 2, base * 2))
        self.layer3 = nn.Sequential(BasicBlock3D(base * 2, base * 4, stride=2), BasicBlock3D(base * 4, base * 4))
        self.layer4 = nn.Sequential(BasicBlock3D(base * 4, base * 8, stride=2), BasicBlock3D(base * 8, base * 8))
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

# ---------------- Grad-CAM helper ----------------
class GradCAM3D:
    def __init__(self, model, target_layer_name="layer4"):
        self.model = model
        self.target_layer_name = target_layer_name
        self.activ = None
        self.grad = None
        # register hooks on first matching Sequential module containing target_layer_name
        for name, module in model.named_modules():
            if target_layer_name in name and isinstance(module, nn.Sequential):
                module.register_forward_hook(self._forward_hook)
                # use full backward hook if available
                try:
                    module.register_full_backward_hook(self._backward_hook)
                except Exception:
                    module.register_backward_hook(self._backward_hook)
                break

    def _forward_hook(self, module, inp, out):
        # out: (B,C,Z,H,W)
        self.activ = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        # grad_out[0]: (B,C,Z,H,W)
        self.grad = grad_out[0].detach()

    def generate(self, vol_tensor: torch.Tensor):
        # vol_tensor: (1,1,Z,H,W)
        self.model.zero_grad()
        out = self.model(vol_tensor)
        score = out.view(-1)[0]
        score.backward(retain_graph=False)
        activ = self.activ[0]  # (C,Z,H,W)
        grad = self.grad[0]    # (C,Z,H,W)
        weights = grad.mean(dim=(1,2,3))  # (C,)
        cam = (weights[:, None, None, None] * activ).sum(0)  # (Z,H,W)
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        cam2d = cam.max(axis=0)  # collapse depth
        cam2d = cam2d - cam2d.min()
        cam2d = cam2d / (cam2d.max() + 1e-8)
        return cam2d

# ---------------- load model ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info("Server DEVICE: %s", device)

model = None
gradcam_gen = None
if MODEL_PATH and Path(MODEL_PATH).exists():
    try:
        ck = torch.load(MODEL_PATH, map_location="cpu")
        # unwrap if needed
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        # try to infer base channels from first conv weight shape
        base = 32
        for k in sd.keys():
            if "conv1.weight" in k or k.endswith("conv1.weight"):
                shape = sd[k].shape
                if len(shape) >= 1:
                    base = int(shape[0])
                break
        model = ResNet3D(base=base).to(device)
        # tolerant load: copy matching-shaped tensors
        model_sd = model.state_dict()
        to_load = {}
        for k in model_sd.keys():
            if k in sd and sd[k].shape == model_sd[k].shape:
                to_load[k] = sd[k]
        model.load_state_dict(to_load, strict=False)
        logging.info("Loaded model from %s (matched tensors=%d)", MODEL_PATH, len(to_load))
    except Exception as e:
        logging.exception("Failed to load model checkpoint, using fresh model instance: %s", e)
        model = ResNet3D(base=32).to(device)
else:
    logging.info("No MODEL_PATH found; using fresh model instance.")
    model = ResNet3D(base=32).to(device)

# try create gradcam
try:
    gradcam_gen = GradCAM3D(model, target_layer_name="layer4")
    logging.info("GradCAM3D created (target layer: layer4)")
except Exception as e:
    logging.exception("Failed to create GradCAM3D: %s", e)
    gradcam_gen = None

# ---------------- routes ----------------
@app.route("/", methods=["GET"])
def index():
    p = Path("result.html")
    if p.exists():
        return send_from_directory(".", "result.html")
    return render_template_string("<html><body><h3>Put result.html in this folder to have UI at /</h3></body></html>")

@app.route("/static/<path:fname>")
def static_files(fname):
    return send_from_directory("static", fname)

@app.route("/update_model", methods=["POST"])
def update_model():
    # Save uploaded sample to model_updates/ (useful for incremental retraining later)
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files['file']
    label = request.form.get('label', None)
    sample_dir = Path("model_updates")
    sample_dir.mkdir(exist_ok=True)
    save_path = sample_dir / f.filename
    f.save(save_path)
    return jsonify({"ok": True, "msg": "file saved", "path": str(save_path), "label": label}), 200

@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts multipart POST with 'file'. Returns JSON:
    {
      "prob": float,
      "pred": int,
      "logit": float,
      "tensor_stats": {...},
      "uploaded_slices": [... base64 ...],
      "gradcam_slices": [... base64 ...]
    }
    """
    if 'file' not in request.files:
        return jsonify({"error": "no file uploaded"}), 400
    f = request.files['file']
    fname = (f.filename or "").lower()
    # read input
    try:
        if fname.endswith(".npy"):
            arr = np.load(f.stream)
            # accept shapes (Z,H,W), (1,Z,H,W), (Z,H,W,1)
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            elif arr.ndim == 4 and arr.shape[-1] == 1:
                arr = arr[...,0]
            elif arr.ndim != 3:
                # try to reshape fallback
                arr = arr.reshape(arr.shape[0], arr.shape[1], arr.shape[2])
            vol = arr.astype(np.float32)
        else:
            pil = Image.open(f.stream).convert("L")
            img_np = np.array(pil).astype(np.float32)
            vol = img_np[np.newaxis, ...]  # treat as single-slice volume
    except Exception as e:
        logging.exception("Failed to read input file: %s", e)
        return jsonify({"error": f"failed to read file: {e}"}), 400

    # normalize per-volume (must match training preprocessing)
    vmin, vmax = float(vol.min()), float(vol.max())
    if vmax > vmin:
        vol_norm = (vol - vmin) / (vmax - vmin)
    else:
        vol_norm = np.zeros_like(vol)

    Z_in, H_in, W_in = vol_norm.shape
    Z_t, H_t, W_t = TARGET_SHAPE

    def resize_hw(slice2d, Ht, Wt):
        pil = Image.fromarray(ensure_uint8(slice2d))
        pil = pil.resize((Wt, Ht), resample=Image.BILINEAR)
        return np.array(pil).astype(np.float32) / 255.0

    # resample depth to Z_t
    vol_out = np.zeros((Z_t, H_t, W_t), dtype=np.float32)
    if Z_in == Z_t:
        for z in range(Z_t):
            vol_out[z] = resize_hw(vol_norm[z], H_t, W_t)
    else:
        idxs = np.linspace(0, Z_in - 1, num=Z_t)
        for i, x in enumerate(idxs):
            idx = int(round(x))
            idx = np.clip(idx, 0, Z_in - 1)
            vol_out[i] = resize_hw(vol_norm[idx], H_t, W_t)

    tensor = torch.from_numpy(vol_out).unsqueeze(0).unsqueeze(0).float().to(device)  # (1,1,Z,H,W)
    tensor_stats = {
        "shape": list(tensor.shape),
        "min": float(tensor.min().cpu().numpy()),
        "max": float(tensor.max().cpu().numpy()),
        "mean": float(tensor.mean().cpu().numpy()),
    }

    # inference
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        # flatten if necessary
        if logits.ndim > 1 and logits.shape[-1] != 1:
            out_val = logits.view(logits.size(0), -1).mean(dim=1)
        else:
            out_val = logits.view(-1)
        logit = float(out_val[0].cpu().numpy())
        prob = float(torch.sigmoid(out_val[0]).cpu().numpy())
        pred = int(prob >= 0.5)

    logging.info("Inference: prob=%.4f pred=%d tensor_stats=%s", prob, pred, tensor_stats)

    # uploaded previews - sample up to 6 slices
    uploaded_slices: List[str] = []
    n_preview = min(6, tensor.shape[2])
    idxs = np.linspace(0, tensor.shape[2]-1, n_preview).astype(int)
    for i in idxs:
        slice_img = (tensor.cpu().numpy()[0,0,i] * 255).astype(np.uint8)
        pil = Image.fromarray(slice_img).convert("RGB")
        uploaded_slices.append(pil_to_dataurl(pil))

    # gradcam overlays
    gradcam_slices: List[str] = []
    try:
        if gradcam_gen is not None:
            cam2d = gradcam_gen.generate(tensor)  # normalized 0..1
            cam_uint8 = (cam2d * 255).astype(np.uint8)
            cam_pil = Image.fromarray(cam_uint8).convert("L").resize((W_t, H_t))
            for up in uploaded_slices:
                base = b64_to_pil(up).convert("RGB")
                heat_rgb = ImageOps.colorize(cam_pil, black="black", white="red").resize(base.size)
                ov = Image.blend(base, heat_rgb, alpha=0.45)
                gradcam_slices.append(pil_to_dataurl(ov))
        else:
            # fallback: tinted overlay
            for up in uploaded_slices:
                p = b64_to_pil(up)
                tint = Image.new("RGB", p.size, (255,0,0))
                ov = Image.blend(p, tint, alpha=0.12)
                gradcam_slices.append(pil_to_dataurl(ov))
    except Exception as e:
        logging.exception("GradCAM generation failed: %s", e)
        # return partial info + diagnostics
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

    # return results
    resp = {
        "prob": prob,
        "pred": pred,
        "logit": logit,
        "tensor_stats": tensor_stats,
        "uploaded_slices": uploaded_slices,
        "gradcam_slices": gradcam_slices,
        # backwards-compatible single fields
        "uploaded_preview": uploaded_slices[0] if uploaded_slices else None,
        "gradcam_base64": gradcam_slices[0] if gradcam_slices else None
    }
    return jsonify(resp), 200

@app.route("/generate_report", methods=["POST"])
def generate_report():
    """
    Accepts JSON body with keys:
      prob (float), pred (int), uploaded_slices (list of base64), gradcam_slices (list of base64)
    Returns: PDF attachment
    """
    try:
        payload = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": f"Invalid JSON: {e}"}), 400

    prob = float(payload.get("prob", 0.0))
    pred = int(payload.get("pred", 1 if prob>=0.5 else 0))
    uploaded = payload.get("uploaded_slices", [])[:6]
    gradcams = payload.get("gradcam_slices", [])[:6]

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4

    # Title & header
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, h-60, "MedScan — Detection Report")
    c.setFont("Helvetica", 11)
    c.drawString(40, h-80, f"Probability: {prob:.4f}   Prediction: {'POSITIVE' if pred==1 else 'NEGATIVE'}")

    # Risk bar
    bar_x = 40; bar_y = h-120; bar_w = 300; bar_h = 14
    c.setFillColor(colors.grey); c.rect(bar_x, bar_y, bar_w, bar_h, fill=1, stroke=0)
    c.setFillColor(colors.red)
    fill_w = bar_w * max(0.0, min(1.0, prob))
    c.rect(bar_x, bar_y, fill_w, bar_h, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.drawString(bar_x + bar_w + 8, bar_y, f"{prob*100:.2f}% risk")

    # Thumbnails grid (uploaded + gradcam)
    thumb_w = 160; thumb_h = 160; gap = 12
    cols = 2
    x0, y0 = 40, h-220
    i = 0
    max_items = max(len(uploaded), len(gradcams))
    for idx in range(max_items):
        col = (i % cols)
        row = (i // cols)
        x = x0 + col * (thumb_w*2 + gap*2)
        y = y0 - row * (thumb_h + 60)
        if idx < len(uploaded):
            pil = b64_to_pil(uploaded[idx])
            pil = pil.resize((thumb_w, thumb_h))
            c.drawImage(ImageReader(pil), x, y-thumb_h, width=thumb_w, height=thumb_h)
            c.drawString(x, y-thumb_h-12, f"Slice {idx} - uploaded")
        if idx < len(gradcams):
            pil2 = b64_to_pil(gradcams[idx])
            pil2 = pil2.resize((thumb_w, thumb_h))
            gx = x + thumb_w + 8
            c.drawImage(ImageReader(pil2), gx, y-thumb_h, width=thumb_w, height=thumb_h)
            c.drawString(gx, y-thumb_h-12, f"Slice {idx} - gradcam")
        i += 1
        if (y - thumb_h - 60) < 40:
            c.showPage()
            y0 = h-60; i = 0

    c.showPage()
    c.save()
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name="medscan_report.pdf")

# run
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logging.info("Starting server on http://0.0.0.0:%d", port)
    app.run(host="0.0.0.0", port=port, debug=True)
