# test_server.py
from flask import Flask, request, jsonify, send_from_directory, render_template_string, send_file
import base64, io, os, json
from PIL import Image, ImageOps
import numpy as np
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors

app = Flask(__name__, static_folder="static", template_folder=".")

# Helper -> PIL <-> dataurl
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

# ---------- routes ----------
@app.route("/update_model", methods=["POST"])
def update_model_dummy():
    # quick confirm route is working for debugging
    if 'file' not in request.files:
        return jsonify({"error": "No file in request"}), 400
    label = request.form.get('label', None)
    # Save uploaded sample to disk (optional)
    sample_dir = Path("model_updates")
    sample_dir.mkdir(exist_ok=True)
    f = request.files['file']
    fname = f.filename
    save_to = sample_dir / fname
    f.save(save_to)
    return jsonify({"ok": True, "msg": "update_model route active, file saved", "label": label, "path": str(save_to)}), 200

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

@app.route("/predict", methods=["POST"])
def predict():
    # minimal demo: read image/npy, produce preview + dummy gradcam, and probability
    f = request.files.get('file')
    if f is None:
        return jsonify({"error": "no file uploaded"}), 400
    fname = f.filename.lower()
    try:
        if fname.endswith('.npy'):
            arr = np.load(f.stream)
            # try common shapes
            if arr.ndim == 3:
                z = arr.shape[0] // 2
                slice2d = arr[z]
            elif arr.ndim == 4 and arr.shape[0] == 1:
                z = arr.shape[1] // 2
                slice2d = arr[0, z]
            else:
                slice2d = arr[arr.shape[0] // 2]
            a = slice2d.astype('float32')
            mn, mx = a.min(), a.max()
            if mx > mn:
                a = (a - mn) / (mx - mn)
            else:
                a = a - mn
            img = Image.fromarray((a * 255).astype('uint8')).convert('L').resize((512,512))
        else:
            img = Image.open(f.stream).convert('L').resize((512,512))
    except Exception as e:
        return jsonify({"error": f"failed to read file: {e}"}), 400

    # preview & gradcam overlay (dummy colored mapping)
    uploaded_preview = pil_to_dataurl(ImageOps.autocontrast(img).convert('RGB'))

    heat = img.copy()
    heat_rgb = Image.new('RGB', img.size)
    px = heat.load()
    hr = heat_rgb.load()
    for y in range(img.height):
        for x in range(img.width):
            v = px[x,y] / 255.0
            r = int(255 * max(0, (v - 0.5) * 2))
            g = int(255 * (1 - abs(v - 0.5) * 2))
            b = int(255 * max(0, (0.5 - v) * 2))
            hr[x,y] = (r, g, b)
    overlay = Image.blend(ImageOps.colorize(img, black="black", white="white"), heat_rgb, alpha=0.45)
    gradcam_base64 = pil_to_dataurl(overlay)

    # return multi-slice lists (length 1)
    resp = {
        "prob": 0.57,  # dummy probability
        "pred": 1,
        "uploaded_slices": [uploaded_preview],
        "gradcam_slices": [gradcam_base64],
        # backwards-compatible single keys
        "uploaded_preview": uploaded_preview,
        "gradcam_base64": gradcam_base64
    }
    return jsonify(resp)

# ---------- generate_report route ----------
@app.route("/generate_report", methods=["POST"])
def generate_report():
    # Expects JSON with fields: prob, pred, uploaded_slices (list of dataurls), gradcam_slices (list of dataurls)
    try:
        payload = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": f"Invalid JSON: {e}"}), 400
    prob = float(payload.get("prob", 0.0))
    pred = int(payload.get("pred", 0) if payload.get("pred") is not None else (1 if prob>=0.5 else 0))
    uploaded = payload.get("uploaded_slices", [])[:6]
    gradcams = payload.get("gradcam_slices", [])[:6]

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4

    # Title
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, h-60, "MedScan — Detection Report")
    c.setFont("Helvetica", 11)
    c.drawString(40, h-80, f"Probability: {prob:.4f}   Prediction: {'POSITIVE' if pred==1 else 'NEGATIVE'}")

    # simple risk bar
    bar_x = 40; bar_y = h-120; bar_w = 300; bar_h = 14
    c.setFillColor(colors.grey); c.rect(bar_x, bar_y, bar_w, bar_h, fill=1, stroke=0)
    c.setFillColor(colors.red)
    fill_w = bar_w * max(0.0, min(1.0, prob))
    c.rect(bar_x, bar_y, fill_w, bar_h, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.drawString(bar_x + bar_w + 8, bar_y, f"{prob*100:.2f}% risk")

    # place thumbnails in a grid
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
        # new page if low space
        if (y - thumb_h - 60) < 40:
            c.showPage()
            y0 = h-60; i = 0

    c.showPage()
    c.save()
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name="medscan_report.pdf")

# ---------- run ----------
if __name__ == "__main__":
    host = "0.0.0.0"
    port = int(os.environ.get("PORT", "5000"))
    print(f"Starting test server on http://{host}:{port} (open http://127.0.0.1:{port}/ )")
    app.run(host=host, port=port, debug=True)
