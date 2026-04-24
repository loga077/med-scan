🧠 MedScan – AI-Powered 3D Medical Scan Detection System
🖼️ 3D MRI/CT Scan Analysis | 🔥 Grad-CAM Visualization | 📄 PDF Report | 📤 Model Update System

MedScan is an AI-powered web application for analyzing 3D medical scans (CT/MRI) using deep learning.
It supports:

3D .npy medical scan inference

Model-powered diagnosis (Positive / Negative)

Per-slice Grad-CAM heatmaps

Slice-wise viewer + thumbnails

PDF report generation

On-the-fly model update with new labelled samples

This project runs on Flask + PyTorch + Tailwind UI and includes a custom 3D ResNet model for medical imaging.

🚀 Features
✔️ 1. Upload & Detect

Supports .npy, .png, .jpg, .jpeg

Preprocesses and normalizes volume

Resizes to model input: (96 × 128 × 128)

Runs inference using a 3D CNN (ResNet3D)

✔️ 2. Grad-CAM Heatmap Visualization

Automatic GradCAM on middle-depth slices

Helps interpret model decision

Overlayed heatmaps with red-intensity marking important regions

✔️ 3. Slice Viewer

Scroll through slices using slider

Clickable thumbnails

Shows:

Raw slice

GradCAM slice

Prediction & probability

Threshold customization

✔️ 4. PDF Report Generation

Exports a complete medical report containing:

Prediction Probability

POSITIVE / NEGATIVE

Risk bar graph

All slices & GradCAM images

Patient-ready formatted PDF

✔️ 5. Model Update System

Users can upload a new labelled sample that gets saved in model_updates/.
This enables:

Dataset expansion

Future retraining

Model improvement over time

🏗️ Project Structure
medscan/
│
├── app.py                    # Flask backend server
├── result.html               # Frontend UI (Tailwind + JS)
├── experiments_resnet3d/     # Model checkpoints
│   └── run_xxx/best_model.pt # Loaded automatically by app.py
│
├── static/                   # Static files (optional)
├── model_updates/            # Saved samples from Update Model feature
└── README.md                 # Project documentation

🔧 Tech Stack
Backend

Python 3.10+

Flask

PyTorch

NumPy

Pillow (PIL)

ReportLab (PDF generator)

Deep Learning

Custom 3D ResNet architecture

Binary classification with sigmoid output

Grad-CAM implemented using backward hooks

Frontend

Tailwind CSS

Vanilla JavaScript

Interactive slice viewer

▶️ How to Run
1️⃣ Install dependencies
pip install flask torch torchvision numpy pillow reportlab

2️⃣ Put your model checkpoint

Place your trained model here:

experiments_resnet3d/run_xxxxx/best_model.pt


The app automatically finds it.

3️⃣ Start the server
python app.py

4️⃣ Open your browser
http://127.0.0.1:5000/

🧩 Model Architecture

MedScan uses a 3D ResNet-based CNN:

3D Convolutions

3D MaxPool

Residual Blocks

Adaptive Global Average Pooling

Fully Connected layer (1 output → sigmoid)

Ideal for:

Brain MRI

CT scans

PET scans

Any volumetric data

🔥 Grad-CAM Implementation

Grad-CAM uses:

Forward hook → saves activations

Backward hook → saves gradients

Weighted average → CAM

Collapsed to 2D heatmap for user visualization.

📄 PDF Report Includes

Title + Detection Summary

Probability (0–100%)

POSITIVE / NEGATIVE classification

Risk bar

6 Uploaded slices

6 Grad-CAM slices

Clean, medical-grade formatting

📡 API Endpoints
POST /predict

Request:

form-data:
  file: <scan.npy / image>


Response:

{
  "prob": 0.57,
  "pred": 1,
  "uploaded_slices": [...],
  "gradcam_slices": [...]
}

POST /update_model

Uploads new training sample.

Request:

file=<image or npy>
label=0/1


Saves to:

model_updates/<filename>

POST /generate_report

Generates a downloadable PDF report from the last prediction.

📦 Dataset

You can train using:

Alzheimer’s MRI Dataset (ADNI / Kaggle)

📌 ADNI: https://ida.loni.usc.edu

📌 Kaggle: https://www.kaggle.com/datasets/sachinkumar413/alzheimer-mri-dataset

📌 BraTS MRI dataset: https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1

🎯 Use Cases

Alzheimer’s MRI early detection

CT-based abnormality detection

Tumor boundary visualization

Medical AI research

Model interpretability (GradCAM)

Clinical assistant tool

🎤 Presentation Points (for College / Internship)

Use this when presenting your project:

1. Problem Statement

Detection of medical abnormalities requires expert radiologists → automate using AI.

2. Solution

AI model + GradCAM visualization + slice viewer + auto PDF reporting.

3. Model

3D ResNet trained on MRI/CT volumes.

4. UI

Clean web interface with:

slicing

heatmaps

threshold control

5. Results

Detection probability with interpretability.

6. Innovation

Full 3D volume processing

Grad-CAM explainability

Live model update

PDF report export

👨‍💻 Developed By

Loganathan Murugan
B.Tech IT • AI/ML & UI/UX Enthusiast
MedScan Project – 2025
