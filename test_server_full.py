# test_server_full.py
import os
import io
import json
import base64
import traceback
from pathlib import Path
from io import BytesIO

from flask import Flask, request, jsonify, send_from_directory, render_template_string, send_file
from PIL import Image, ImageOps
import numpy as np

# PDF
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors

# PyTorch + helpers
import torch
import torch.nn.functional as F
import matplotlib.cm as cm

app = Flask(__name__, static_folder="static", template_folder=".")

# -------------------
# Utilities: PIL <-> dataurl
# -------------------
def pil_to_dataurl(img_pil):
    buf = BytesIO()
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

# -------------------
# Model & Grad-CAM helpers (tolerant load)
# -------------------
MODEL_PATH = "experiments_resnet3d/run_20251208_132611/best_model.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Server DEVICE:", DEVICE)

# Minimal ResNet3D (must match architecture used during training)
class BasicBlock3D(torch.nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = torch.nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = torch.nn.BatchNorm3d(out_ch)
        self.relu = torch.nn.ReLU(inplace=True)
        self.conv2 = torch.nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = torch.nn.BatchNorm3d(out_ch)
        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = torch.nn.Sequential(
                torch.nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                torch.nn.BatchNorm3d(out_ch)
            )
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(x)
        out += identity
        return self.relu(out)

class ResNet3D(torch.nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.conv1 = torch.nn.Conv3d(1, base, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = torch.nn.BatchNorm3d(base)
        self.relu = torch.nn.ReLU(inplace=True)
        self.pool = torch.nn.MaxPool3d(3, stride=2, padding=1)
        self.layer1 = torch.nn.Sequential(BasicBlock3D(base, base), BasicBlock3D(base, base))
        self.layer2 = torch.nn.Sequential(BasicBlock3D(base, base*2, stride=2), BasicBlock3D(base*2, base*2))
        self.layer3 = torch.nn.Sequential(BasicBlock3D(base*2, base*4, stride=2), BasicBlock3D(base*4, base*4))
        self.layer4 = torch.nn.Sequential(BasicBlock3D(base*4, base*8, stride=2), BasicBlock3D(base*8, base*8))
        self.avg = torch.nn.AdaptiveAvgPool3d(1)
        self.fc = torch.nn.Linear(base*8, 1)
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg(x).flatten(1)
        return self.fc(x)

# instantiate & tolerant load function
def tolerant_load_model(path, base=32):
    model = ResNet3D(base=base).to(DEVICE)
    if not Path(path).exists():
        print("Checkpoint not found:", path)
        return model  # empty initialized model (will error later)
    ck = torch.load(path, map_location="cpu")
    if isinstance(ck, dict):
        # some checkpoints wrap state_dict inside 'state_dict' or similar
        if "state_dict" in ck and isinstance(ck["state_dict"], dict):
            sd = ck["state_dict"]
        else:
            sd = ck
    else:
        sd = ck
    model_sd = model.state_dict()
    new_sd = {}
    skipped = []
    for k in model_sd.keys():
        if k in sd and model_sd[k].shape == sd[k].shape:
            new_sd[k] = sd[k]
        else:
            skipped.append(k)
    model.load_state_dict(new_sd, strict=False)
    print(f"Loaded {len(new_sd)} tensors; skipped {len(skipped)} keys (sample skipped: {skipped[:6]})")
    return model

# create model at module load
try:
    model = tolerant_load_model(MODEL_PATH, base=32)
    model.eval()
except Exception as e:
    print("Model load error:", e)
    model = None

# Grad-CAM: best-effort using a sequential block name (layer4)
def compute_gradcam_2d(model, input_tensor, target_layer_name="layer4"):
    """
    input_tensor: (1,1,Z,H,W) torch tensor on same device as model
    returns: heatmap 2D numpy HxW normalized 0..1 for central-slice overlay
    """
    activations = {}
    gradients = {}
    def forward_hook(m, inp, out):
        activations['out'] = out.detach()
    def backward_hook(m, gin, gout):
        gradients['grad'] = gout[0].detach()

    # find a module to hook
    target_mod = None
    for name, mod in model.named_modules():
        if target_layer_name in name and isinstance(mod, torch.nn.Sequential):
            target_mod = mod
            break
    if target_mod is None:
        target_mod = getattr(model, target_layer_name, None)
    if target_mod is None:
        raise RuntimeError(f"GradCAM target layer '{target_layer_name}' not found in model.")

    fh = target_mod.register_forward_hook(forward_hook)
    bh = target_mod.register_backward_hook(backward_hook)

    model.zero_grad()
    out = model(input_tensor)              # (1,1)
    score = out.view(-1)[0]
    score.backward(retain_graph=False)

    fh.remove(); bh.remove()

    if 'out' not in activations or 'grad' not in gradients:
        raise RuntimeError("GradCAM hooks didn't capture activations/gradients.")

    activ = activations['out'][0]   # (C,Z,H,W)
    grad = gradients['grad'][0]     # (C,Z,H,W)
    weights = grad.mean(dim=(1,2,3))   # (C,)
    cam3d = (weights[:, None, None, None] * activ).sum(0)   # (Z,H,W)
    cam3d = torch.relu(cam3d)
    cam3d = cam3d.cpu().numpy()
    # collapse depth -> use max across Z
    heat2d = cam3d.max(axis=0)
    heat2d = heat2d - heat2d.min()
    denom = (heat2d.max() + 1e-8)
    heat2d = heat2d / denom
    return heat2d

# -------------------
# Routes
# -------------------
@app.route("/", methods=["GET"])
def index():
    p = Path("result.html")
    if p.exists():
        return send_from_directory(".", "result.html")
    return render_template_string("""
    <html><body style="font-family:system-ui,Segoe UI,Roboto,Helvetica,Arial">
      <h2>Test server running</h2>
      <p>Place your <code>result.html</code> in the same folder to have it served at <a href="/">/</a>.</p>
      <p>POST <code>/predict</code> with multipart form file 'file' to test.</p>
    </body></html>
    """)

@app.route("/static/<path:fname>")
def static_files(fname):
    return send_from_directory("static", fname)

@app.route("/update_model", methods=["POST"])
def update_model():
    # Save uploaded sample for later retraining (simple placeholder)
    if 'file' not in request.files:
        return jsonify({"error": "No file in request"}), 400
    f = request.files['file']
    label = request.form.get('label', None)
    sample_dir = Path("model_updates")
    sample_dir.mkdir(exist_ok=True)
    save_to = sample_dir / f.filename
    f.save(save_to)
    # In production you would queue a retrain job here
    return jsonify({"ok": True, "msg": "sample saved", "path": str(save_to), "label": label}), 200

@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts multipart file 'file' (.npy or image). Returns JSON:
    {
      "prob": float,
      "pred": 0/1,
      "uploaded_slices": [dataurl,...],
      "gradcam_slices": [dataurl,...],
      "uploaded_preview": dataurl,
      "gradcam_base64": dataurl or null
    }
    """
    global model
    if model is None:
        return jsonify({"error":"model not loaded on server"}), 500

    f = request.files.get('file')
    if not f:
        return jsonify({"error":"no file uploaded"}), 400
    fname = f.filename.lower()

    # read input
    try:
        if fname.endswith('.npy'):
            arr = np.load(f.stream)
            # normalize shapes to (Z,H,W)
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 3:
                arr = np.squeeze(arr)
                if arr.ndim != 3:
                    # fallback to single-slice view
                    arr = arr.reshape((1,) + arr.shape[-2:])
            vol = arr.astype(np.float32)
            mn, mx = vol.min(), vol.max()
            if mx > mn:
                vol = (vol - mn) / (mx - mn)
            else:
                vol = vol - mn
            # create uint8 slices list for preview
            slices_uint8 = [ ( (vol[i]*255).astype('uint8') ) for i in range(vol.shape[0]) ]
        else:
            pil = Image.open(f.stream).convert('L')
            arr = np.array(pil).astype(np.float32) / 255.0
            vol = np.expand_dims(arr, 0)   # (1,H,W)
            slices_uint8 = [ (arr*255).astype('uint8') ]
    except Exception as e:
        return jsonify({"error": f"failed to read input: {e}", "trace": traceback.format_exc()}), 400

    # prepare torch tensor (1,1,Z,H,W)
    try:
        tvol = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
    except Exception as e:
        return jsonify({"error": f"tensor conversion failed: {e}"}), 500

    # inference
    try:
        with torch.no_grad():
            logits = model(tvol)
            prob = float(torch.sigmoid(logits).cpu().item())
            pred = 1 if prob >= 0.5 else 0
    except Exception as e:
        return jsonify({"error": f"inference failed: {e}", "trace": traceback.format_exc()}), 500

    # Grad-CAM (best-effort)
    gradcam_list = []
    try:
        heat2d = compute_gradcam_2d(model, tvol, target_layer_name="layer4")
        # pick central slice
        mid = vol.shape[0] // 2
        base_arr = slices_uint8[mid] if mid < len(slices_uint8) else slices_uint8[0]
        base = Image.fromarray(base_arr).convert('RGB')
        # ensure heat2d shape matches base
        heat_img = Image.fromarray((heat2d*255).astype('uint8')).resize(base.size[::-1])
        cmap = cm.get_cmap("jet")
        heat_rgb = (cmap(np.array(heat_img)/255.0)[...,:3] * 255).astype('uint8')
        heat_pil = Image.fromarray(heat_rgb)
        overlay = Image.blend(base, heat_pil, alpha=0.45)
        buf = BytesIO(); overlay.save(buf, format='PNG'); gradcam_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode('ascii')
        gradcam_list.append(gradcam_b64)
    except Exception as e:
        print("GradCAM error:", e)
        gradcam_list = []

    # build uploaded slice previews (limit up to 8)
    uploaded_b64 = []
    for sl in slices_uint8[:8]:
        pil = Image.fromarray(sl).convert('L').resize((512,512))
        buf = BytesIO(); pil.save(buf, format='PNG')
        uploaded_b64.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode('ascii'))

    resp = {
        "prob": prob,
        "pred": pred,
        "uploaded_slices": uploaded_b64,
        "gradcam_slices": gradcam_list,
        "uploaded_preview": uploaded_b64[0] if uploaded_b64 else None,
        "gradcam_base64": gradcam_list[0] if gradcam_list else None
    }
    return jsonify(resp)

# -------------------
# PDF generator route
# -------------------
@app.route("/generate_report", methods=["POST"])
def generate_report():
    try:
        payload = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": f"Invalid JSON: {e}"}), 400

    prob = float(payload.get("prob", 0.0))
    pred = int(payload.get("pred", 1 if prob >= 0.5 else 0))
    uploaded = payload.get("uploaded_slices", [])[:6]
    gradcams = payload.get("gradcam_slices", [])[:6]

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4

    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, h-60, "MedScan — Detection Report")
    c.setFont("Helvetica", 11)
    c.drawString(40, h-80, f"Probability: {prob:.4f}   Prediction: {'POSITIVE' if pred==1 else 'NEGATIVE'}")

    # risk bar
    bar_x = 40; bar_y = h-120; bar_w = 300; bar_h = 14
    c.setFillColor(colors.grey); c.rect(bar_x, bar_y, bar_w, bar_h, fill=1, stroke=0)
    c.setFillColor(colors.red)
    fill_w = bar_w * max(0.0, min(1.0, prob))
    c.rect(bar_x, bar_y, fill_w, bar_h, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.drawString(bar_x + bar_w + 8, bar_y, f"{prob*100:.2f}% risk")

    # thumbnails grid
    thumb_w = 160; thumb_h = 160; gap = 12
    cols = 2
    x0, y0 = 40, h-220
    i = 0
    for idx in range(max(len(uploaded), len(gradcams))):
        col = i % cols
        row = i // cols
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

# -------------------
# Run server
# -------------------
if __name__ == "__main__":
    host = "0.0.0.0"
    port = int(os.environ.get("PORT", "5000"))
    print(f"Starting server on http://{host}:{port} (open http://127.0.0.1:{port}/ )")
    app.run(host=host, port=port, debug=True)
