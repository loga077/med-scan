# ui.py
import os
import sys
import threading
import time
import sqlite3
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk

# Optional: ReportLab for PDF reports. If missing, app still runs but PDF disabled.
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

# -------------- Helpers --------------
def resource_path(rel_path: str) -> str:
    """Return absolute path to resource, works with PyInstaller."""
    base = getattr(sys, "_MEIPASS", os.path.abspath("."))
    return os.path.join(base, rel_path)

# -------------- Config --------------
DB_PATH = resource_path("medscan.db")
MODEL_PATH = resource_path("models/best_model.pt")  # placeholder

# -------------- Database --------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age INTEGER,
            notes TEXT,
            image_path TEXT,
            result TEXT,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def save_patient(name, age, notes, image_path, result):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO patients (name,age,notes,image_path,result) VALUES (?,?,?,?,?)",
              (name, age, notes, image_path, result))
    conn.commit()
    conn.close()

# -------------- PDF Report --------------
def make_pdf_report(patient_record: dict, out_path="report.pdf"):
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("ReportLab not installed.")
    c = canvas.Canvas(out_path, pagesize=A4)
    w, h = A4
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, h - 80, "MedScan Report")
    c.setFont("Helvetica", 12)
    c.drawString(40, h - 120, f"Name: {patient_record.get('name','')}")
    c.drawString(40, h - 140, f"Age: {patient_record.get('age','')}")
    c.drawString(40, h - 160, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    c.drawString(40, h - 180, f"Result: {patient_record.get('result','')}")
    img_path = patient_record.get('image_path','')
    if img_path and os.path.exists(img_path):
        try:
            # fit image in box
            max_w, max_h = 300, 300
            c.drawImage(img_path, 40, h - 520, width=max_w, height=max_h, preserveAspectRatio=True)
        except Exception:
            pass
    c.showPage()
    c.save()

# -------------- Model stubs --------------
_model = None
def load_model_stub():
    global _model
    # Replace this with real model loading (torch.load / tf.keras.models.load_model)
    # Keep it lightweight for now: we simulate a loaded model
    _model = {"loaded": True, "path": MODEL_PATH}

def run_detection_on_image(image_path: str) -> str:
    """
    Replace this stub with real inference:
      - load image, preprocess, run model, map output -> human result
    For demo we return a fake result string.
    """
    # simulate compute time
    time.sleep(1.0)
    # simple heuristic example: based on file size just for demo
    try:
        size_kb = os.path.getsize(image_path) // 1024
        if size_kb < 50:
            return "Detected: Low-quality image (manual check)"
        elif size_kb % 2 == 0:
            return "Detected: No abnormality (example)"
        else:
            return "Detected: Possible abnormality - recommend follow-up (example)"
    except Exception:
        return "Detected: Unknown (error reading image)"

def retrain_model_on_folder_stub(folder_path: str, progress_callback=None):
    """
    Simulated training loop. Replace with subprocess or direct training call.
    Keep progress_callback(msg) to update UI.
    """
    steps = 6
    for i in range(steps):
        time.sleep(1.0)  # simulate epoch/time
        if progress_callback:
            progress_callback(f"Step {i+1}/{steps} completed")
    # simulate saving new model
    # with open(MODEL_PATH, "wb") as f: f.write(b"newmodel")  # don't actually do this here
    return True

# -------------- GUI --------------
class MedScanApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MedScan")
        self.geometry("820x520")
        self.resizable(False, False)
        self.selected_image_path = None
        self.preview_imgtk = None
        self.create_widgets()
        # load (stub) model in background
        threading.Thread(target=load_model_stub, daemon=True).start()

    def create_widgets(self):
        header = tk.Label(self, text="MedScan", font=("Helvetica", 22, "bold"))
        header.pack(pady=12)

        main_frame = tk.Frame(self)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        left = tk.Frame(main_frame, width=480, height=420, bd=1, relief=tk.SUNKEN)
        left.pack(side=tk.LEFT, padx=8, pady=8)
        left.pack_propagate(False)

        right = tk.Frame(main_frame, width=300, height=420, bd=1, relief=tk.SUNKEN)
        right.pack(side=tk.RIGHT, padx=8, pady=8)
        right.pack_propagate(False)

        # Left: image preview + select button
        tk.Label(left, text="Scan Image", font=("Helvetica", 12, "bold")).pack(pady=6)
        self.preview_label = tk.Label(left, text="No image selected", bd=1, relief=tk.FLAT)
        self.preview_label.pack(padx=10, pady=6, fill=tk.BOTH, expand=True)

        btn_frame = tk.Frame(left)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="Select Image", width=14, command=self.select_image).grid(row=0, column=0, padx=6)
        tk.Button(btn_frame, text="Run Detection", width=14, command=self.on_detect).grid(row=0, column=1, padx=6)

        # Right: controls and logs
        tk.Label(right, text="Controls", font=("Helvetica", 12, "bold")).pack(pady=6)
        self.detect_result_var = tk.StringVar(value="Result: -")
        tk.Label(right, textvariable=self.detect_result_var, wraplength=260, justify=tk.LEFT).pack(padx=8, pady=6)

        tk.Button(right, text="Save Patient & Export PDF", width=26, command=self.save_and_export).pack(pady=6)
        tk.Button(right, text="Update (Retrain) Model", width=26, command=self.on_update_model).pack(pady=6)

        # small log area
        tk.Label(right, text="Logs", font=("Helvetica", 10, "bold")).pack(pady=(12,4))
        self.log_text = tk.Text(right, height=8, width=36)
        self.log_text.pack(padx=8, pady=4)
        self.log("App started.")

    def log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{ts}] {msg}\n")
        self.log_text.see(tk.END)

    def select_image(self):
        p = filedialog.askopenfilename(title="Select scan image",
                                       filetypes=[("Image files","*.png;*.jpg;*.jpeg;*.bmp;*.tiff"), ("All files","*.*")])
        if not p:
            return
        self.selected_image_path = p
        self.show_preview(p)
        self.log(f"Selected image: {p}")

    def show_preview(self, path):
        try:
            im = Image.open(path)
            im.thumbnail((450, 380))
            self.preview_imgtk = ImageTk.PhotoImage(im)
            self.preview_label.configure(image=self.preview_imgtk, text="")
        except Exception as e:
            self.preview_label.configure(text="Unable to preview image")
            self.log(f"Preview error: {e}")

    def on_detect(self):
        if not self.selected_image_path:
            messagebox.showwarning("No image", "Please select an image first.")
            return

        # run detection in thread
        def worker():
            self.log("Running detection...")
            self.detect_result_var.set("Result: running...")
            try:
                result = run_detection_on_image(self.selected_image_path)
            except Exception as e:
                result = f"Error: {e}"
            self.detect_result_var.set(f"Result: {result}")
            self.log(f"Detection finished: {result}")

        threading.Thread(target=worker, daemon=True).start()

    def save_and_export(self):
        if not self.selected_image_path:
            messagebox.showwarning("No image", "Select an image before saving/exporting.")
            return
        # ask for simple patient info
        name = simpledialog.askstring("Patient name", "Enter patient name (or leave blank):", parent=self)
        if name is None:
            return
        try:
            age = simpledialog.askinteger("Age", "Enter age (or leave blank):", parent=self)
        except Exception:
            age = None
        notes = simpledialog.askstring("Notes", "Any notes (optional):", parent=self)
        result = self.detect_result_var.get().replace("Result: ", "") if self.detect_result_var.get() else "Not available"

        # save to DB
        save_patient(name or "Unknown", age or 0, notes or "", self.selected_image_path, result)
        self.log("Patient saved to DB.")

        # generate PDF
        if not REPORTLAB_AVAILABLE:
            messagebox.showerror("PDF not available", "ReportLab is not installed. Install via:\n\npip install reportlab")
            return

        out_path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF files","*.pdf")], title="Save report as")
        if not out_path:
            return

        rec = {"name": name or "Unknown", "age": age or 0, "notes": notes or "", "image_path": self.selected_image_path, "result": result}
        try:
            make_pdf_report(rec, out_path=out_path)
            self.log(f"PDF saved: {out_path}")
            messagebox.showinfo("Report saved", f"Report saved to:\n{out_path}")
        except Exception as e:
            self.log(f"PDF generation failed: {e}")
            messagebox.showerror("PDF failed", f"Could not generate PDF: {e}")

    def on_update_model(self):
        folder = filedialog.askdirectory(title="Select dataset folder (images/labels)")
        if not folder:
            return

        prog_win = tk.Toplevel(self)
        prog_win.title("Retraining model")
        prog_win.geometry("420x120")
        tk.Label(prog_win, text=f"Retraining model on:\n{folder}", wraplength=380, justify=tk.LEFT).pack(padx=10, pady=8)
        status_var = tk.StringVar(value="Starting...")
        tk.Label(prog_win, textvariable=status_var).pack(padx=10, pady=6)

        def progress_cb(msg):
            status_var.set(msg)
            self.log(f"Train: {msg}")

        def train_worker():
            try:
                ok = retrain_model_on_folder_stub(folder, progress_callback=progress_cb)
                if ok:
                    self.log("Retraining completed (stub).")
                    messagebox.showinfo("Retrain", "Retraining finished (stub).")
                else:
                    self.log("Retraining failed (stub).")
                    messagebox.showerror("Retrain", "Retraining failed (stub).")
            except Exception as e:
                self.log(f"Retrain exception: {e}")
                messagebox.showerror("Retrain error", str(e))
            finally:
                prog_win.destroy()

        threading.Thread(target=train_worker, daemon=True).start()

# -------------- Run --------------
if __name__ == "__main__":
    init_db()
    app = MedScanApp()
    # optional: warn if ReportLab missing
    if not REPORTLAB_AVAILABLE:
        app.log("ReportLab not installed — PDF export disabled. Install with: pip install reportlab")
    app.mainloop()
