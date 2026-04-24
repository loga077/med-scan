# data_pipeline.py
# Robust converter: DICOM folder / .nii / .nii.gz / .npy  --> .npy (normalized CT volume)
# Also writes processing_log.txt and optional PNG preview.

import os
import sys
from glob import glob
import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndi
from pathlib import Path

# -------------------- Helpers --------------------
def load_dicom_volume(dicom_dir):
    """Read a DICOM series folder using SimpleITK. Returns (volume(z,y,x), spacing(z,y,x)) or (None,None)."""
    try:
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
        if not series_ids:
            return None, None
        # choose first series
        series_files = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_ids[0])
        reader.SetFileNames(series_files)
        image = reader.Execute()
        vol = sitk.GetArrayFromImage(image)  # shape (z,y,x)
        spacing = image.GetSpacing()[::-1]   # SimpleITK spacing is (x,y,z) -> convert to (z,y,x)
        return vol.astype(np.float32), tuple(float(s) for s in spacing)
    except Exception:
        return None, None

def load_nifti_volume(nifti_path):
    """Read a NIfTI file (.nii or .nii.gz). Returns (volume, spacing)."""
    img = sitk.ReadImage(str(nifti_path))
    vol = sitk.GetArrayFromImage(img)
    spacing = img.GetSpacing()[::-1]
    return vol.astype(np.float32), tuple(float(s) for s in spacing)

def resample(volume, spacing, new_spacing=(1.0,1.0,1.0)):
    """Resample volume from spacing (z,y,x) to new_spacing (z,y,x) using linear interpolation."""
    try:
        spacing = np.array(spacing, dtype=np.float32)
        new_spacing = np.array(new_spacing, dtype=np.float32)
        if np.any(spacing <= 0) or np.any(np.isnan(spacing)):
            return volume  # can't resample if spacing invalid
        resize_factor = spacing / new_spacing
        new_shape = np.round(np.array(volume.shape) * resize_factor).astype(int)
        # protect tiny shapes
        new_shape = np.maximum(new_shape, 1)
        zoom = new_shape / np.array(volume.shape)
        vol_rs = ndi.zoom(volume, zoom, order=1)  # linear
        return vol_rs
    except Exception:
        return volume

def normalize_ct(volume, wl_min=-1000, wl_max=400):
    """Clip at window and scale to [0,1]."""
    vol = np.clip(volume, wl_min, wl_max)
    vol = (vol - wl_min) / (wl_max - wl_min)
    return vol

def resize_to_shape(volume, target=(128,128,96)):
    """Center-crop or pad a 3D numpy volume to target shape (z,y,x)."""
    z,y,x = volume.shape
    tz,ty,tx = target
    out = np.zeros((tz,ty,tx), dtype=np.float32)

    # compute source start indices (crop) and dest start indices (pad)
    src_z_start = max(0, (z - tz)//2)
    src_y_start = max(0, (y - ty)//2)
    src_x_start = max(0, (x - tx)//2)

    dst_z_start = max(0, (tz - z)//2)
    dst_y_start = max(0, (ty - y)//2)
    dst_x_start = max(0, (tx - x)//2)

    z_len = min(z, tz)
    y_len = min(y, ty)
    x_len = min(x, tx)

    out[dst_z_start:dst_z_start+z_len,
        dst_y_start:dst_y_start+y_len,
        dst_x_start:dst_x_start+x_len] = \
        volume[src_z_start:src_z_start+z_len,
               src_y_start:src_y_start+y_len,
               src_x_start:src_x_start+x_len]
    return out

def save_png_preview(npy_path, out_png_path):
    """Save three central slices (axial/coronal/sagittal) as a single PNG for quick QC."""
    try:
        import matplotlib.pyplot as plt
        vol = np.load(npy_path)
        zc = vol.shape[0] // 2
        yc = vol.shape[1] // 2
        xc = vol.shape[2] // 2
        fig, axs = plt.subplots(1,3, figsize=(12,4))
        axs[0].imshow(vol[zc,:,:], cmap='gray')
        axs[0].set_title('Axial')
        axs[1].imshow(vol[:,yc,:], cmap='gray')
        axs[1].set_title('Coronal')
        axs[2].imshow(vol[:,:,xc], cmap='gray')
        axs[2].set_title('Sagittal')
        for a in axs: a.axis('off')
        fig.tight_layout()
        fig.savefig(out_png_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
    except Exception:
        # silently ignore preview errors (non-essential)
        pass

# -------------------- Core processing --------------------
def process_case(input_path, output_path, target_shape=(128,128,96), new_spacing=(1.0,1.0,1.0), save_png=True):
    """
    input_path: file path (.nii/.nii.gz/.npy) or directory (DICOM series folder)
    output_path: full output .npy path to write
    """
    p = Path(input_path)
    vol, spacing = None, None

    # If path is a directory, attempt DICOM or nifti inside
    if p.is_dir():
        vol, spacing = load_dicom_volume(p)
        if vol is None:
            # try nifti files inside directory
            niftis = list(p.glob("*.nii")) + list(p.glob("*.nii.gz"))
            if niftis:
                vol, spacing = load_nifti_volume(niftis[0])
    else:
        # file input
        lower = p.suffix.lower()
        if lower in ('.nii', '.gz') or p.name.lower().endswith('.nii.gz'):
            vol, spacing = load_nifti_volume(p)
        elif lower == '.npy':
            vol = np.load(str(p)).astype(np.float32)
            spacing = (1.0,1.0,1.0)
        else:
            # try to read as image with SimpleITK (fallback)
            try:
                img = sitk.ReadImage(str(p))
                vol = sitk.GetArrayFromImage(img)
                spacing = img.GetSpacing()[::-1]
            except Exception:
                vol = None

    if vol is None:
        raise ValueError(f"No readable medical volume found at: {input_path}")

    # Resample -> Normalize -> Resize
    vol_rs = resample(vol, spacing if spacing is not None else (1.0,1.0,1.0), new_spacing=new_spacing)
    vol_norm = normalize_ct(vol_rs)
    # ensure shape order (z,y,x)
    if vol_norm.ndim != 3:
        raise ValueError(f"Volume at {input_path} is not 3D (shape={vol_norm.shape})")
    out_vol = resize_to_shape(vol_norm, target=target_shape)
    # Save .npy
    np.save(output_path, out_vol.astype(np.float32))
    # Optionally save a PNG preview next to npy
    if save_png:
        png_path = os.path.splitext(output_path)[0] + "_preview.png"
        save_png_preview(output_path, png_path)
    return True

# -------------------- Batch main --------------------
def main_process_directory(in_dir, out_dir, target_shape=(128,128,96), new_spacing=(1.0,1.0,1.0), save_png=True):
    """
    Processes entries (files/folders) directly under in_dir.
    - If an entry is a file (.nii/.nii.gz/.npy) it will be processed.
    - If an entry is a directory, it will attempt to read as DICOM series or nifti inside.
    """
    entries = sorted(os.listdir(in_dir))
    log_lines = []
    for entry in entries:
        entry_path = os.path.join(in_dir, entry)
        # Create a safe output filename (remove path separators)
        safe_name = entry.replace(os.sep, "_")
        if os.path.isdir(entry_path):
            out_file = os.path.join(out_dir, safe_name + ".npy")
        else:
            base = os.path.splitext(safe_name)[0]
            out_file = os.path.join(out_dir, base + ".npy")

        if os.path.exists(out_file):
            log_lines.append(f"SKIP (exists): {entry_path} -> {out_file}")
            print("SKIP (exists):", entry_path)
            continue

        try:
            process_case(entry_path, out_file, target_shape=target_shape, new_spacing=new_spacing, save_png=save_png)
            log_lines.append(f"OK: {entry_path} -> {out_file}")
            print("OK:", entry_path)
        except Exception as e:
            err = f"ERROR: {entry_path} -> {str(e)}"
            log_lines.append(err)
            print("ERROR:", entry_path, "->", e)

    # append to log file
    log_path = os.path.join(out_dir, "processing_log.txt")
    with open(log_path, "a", encoding="utf-8") as f:
        for ln in log_lines:
            f.write(ln + "\n")
    return True

# -------------------- CLI --------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert DICOM/.nii/.npy -> standardized .npy volumes")
    parser.add_argument("--in_dir", required=True, help="Input folder OR single file (.nii / DICOM folder / .npy)")
    parser.add_argument("--out_dir", required=True, help="Output folder for .npy volumes")
    parser.add_argument("--spx", type=float, default=1.0, help="target spacing x (mm)")
    parser.add_argument("--spy", type=float, default=1.0, help="target spacing y (mm)")
    parser.add_argument("--spz", type=float, default=1.0, help="target spacing z (mm)")
    parser.add_argument("--tx", type=int, default=128, help="target size x (voxels)")
    parser.add_argument("--ty", type=int, default=128, help="target size y (voxels)")
    parser.add_argument("--tz", type=int, default=96,  help="target size z (voxels)")
    parser.add_argument("--no_png", action="store_true", help="Do not save PNG preview images")
    args = parser.parse_args()

    target_shape = (args.tz, args.ty, args.tx)  # note ordering: (z,y,x)
    new_spacing = (args.spz, args.spy, args.spx)  # (z,y,x)
    save_png = not args.no_png

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "processing_log.txt")
    # create log header if not present
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("processing_log\n")

    # If input is a file: process single file
    if os.path.isfile(args.in_dir):
        inp = args.in_dir
        base = os.path.splitext(os.path.basename(inp))[0]
        out_file = os.path.join(args.out_dir, base + ".npy")
        try:
            process_case(inp, out_file, target_shape=target_shape, new_spacing=new_spacing, save_png=save_png)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"OK: {inp} -> {out_file}\n")
            print("Processed file:", inp)
        except Exception as e:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"ERROR: {inp} -> {str(e)}\n")
            print("ERROR processing file:", inp, "-", e)
        sys.exit(0)

    # If input is a directory: iterate through its immediate children
    if os.path.isdir(args.in_dir):
        main_process_directory(args.in_dir, args.out_dir, target_shape=target_shape, new_spacing=new_spacing, save_png=save_png)
        print("Directory processing done. See log:", log_path)
        sys.exit(0)

    print("ERROR: input path is neither a file nor directory:", args.in_dir)
    sys.exit(1)
