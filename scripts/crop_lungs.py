# scripts/crop_lungs.py  (updated - robust mask shape handling)
import os
import glob
import argparse
import numpy as np
from tqdm import tqdm
import scipy.ndimage as ndi

def bbox_from_mask(mask):
    nz = np.where(mask)
    if len(nz[0]) == 0:
        return None
    z0, y0, x0 = np.min(nz[0]), np.min(nz[1]), np.min(nz[2])
    z1, y1, x1 = np.max(nz[0]), np.max(nz[1]), np.max(nz[2])
    return (z0, z1, y0, y1, x0, x1)

def crop_and_resize(vol, bbox, out_shape):
    z0, z1, y0, y1, x0, x1 = bbox
    mz = max(4, int((z1 - z0) * 0.05))
    my = max(8, int((y1 - y0) * 0.05))
    mx = max(8, int((x1 - x0) * 0.05))
    z0 = max(0, z0 - mz); z1 = min(vol.shape[0] - 1, z1 + mz)
    y0 = max(0, y0 - my); y1 = min(vol.shape[1] - 1, y1 + my)
    x0 = max(0, x0 - mx); x1 = min(vol.shape[2] - 1, x1 + mx)
    cropped = vol[z0:z1+1, y0:y1+1, x0:x1+1].astype(np.float32)
    z_out, y_out, x_out = out_shape
    if cropped.shape[0] == 0 or cropped.shape[1] == 0 or cropped.shape[2] == 0:
        # fallback to center-crop later
        return None
    zf = z_out / cropped.shape[0]
    yf = y_out / cropped.shape[1]
    xf = x_out / cropped.shape[2]
    cropped_resized = ndi.zoom(cropped, (zf, yf, xf), order=1)
    return cropped_resized

def load_masks_auto(masks_path, masks_dir=None, n_vols=None):
    # If masks_dir provided, try load per-file masks sorted
    if masks_dir:
        files = sorted(glob.glob(os.path.join(masks_dir, "*.npy")))
        if len(files) == 0:
            raise RuntimeError("No .npy mask files found in masks_dir")
        arrs = [np.load(f) for f in files]
        # try to make into (N,Z,H,W) if each arr is 3D
        if all(a.ndim == 3 for a in arrs):
            return np.stack(arrs, axis=0)
        else:
            return np.array(arrs)
    # else load masks.npy
    masks = np.load(masks_path, mmap_mode=None)
    # possible shapes:
    # (N,Z,H,W), (N,1,Z,H,W), (Z,H,W) single mask, (N,H,W) maybe per-slice or per-vol
    if masks.ndim == 5 and masks.shape[1] == 1:
        masks = masks[:,0]  # (N,Z,H,W)
    if masks.ndim == 4:
        # likely (N,Z,H,W)
        return masks
    if masks.ndim == 3:
        # either single (Z,H,W) mask or (N,H,W) where the first dim==N
        if n_vols is not None and masks.shape[0] == n_vols:
            # assume (N,H,W) -> try expand with single Z dimension
            print("Detected (N,H,W) masks; expanding to (N,Z=1,H,W).")
            return masks[:, np.newaxis, ...]
        # else assume single 3D mask -> replicate for all volumes
        print("Detected single 3D mask (Z,H,W). Will reuse same mask for every volume.")
        return masks[np.newaxis, ...]
    if masks.ndim == 2:
        # single 2D mask: replicate into (Z,H,W) by padding depth=target later
        print("Detected single 2D mask (H,W). Will expand to (1,H,W) and reuse for volumes.")
        return masks[np.newaxis, ...]
    raise RuntimeError(f"Unsupported masks shape: {masks.shape}")

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    # list processed .npy volumes
    files = sorted(glob.glob(os.path.join(args.processed_dir, "*.npy")))
    if len(files) == 0:
        raise RuntimeError("No .npy files found in " + args.processed_dir)
    n_vols = len(files)

    # load masks (masks.npy) or masks_dir
    masks = None
    if args.masks_dir:
        masks = load_masks_auto(None, masks_dir=args.masks_dir, n_vols=n_vols)
    elif args.masks:
        masks = load_masks_auto(args.masks, masks_dir=None, n_vols=n_vols)
    else:
        raise RuntimeError("Provide --masks (masks.npy) or --masks_dir (folder of masks)")

    # Normalize masks array shapes:
    # If loaded a single mask [1,Z,H,W] -> replicate to N
    if masks.ndim == 3:
        # (Z,H,W) -> next step handled in load_masks_auto but keep safety
        masks = masks[np.newaxis, ...]
    if masks.shape[0] == 1 and n_vols > 1:
        masks = np.repeat(masks, n_vols, axis=0)

    if masks.shape[0] != n_vols:
        # try simple fallback: if masks are length n but different orientation, attempt transpose
        if masks.shape[0] == n_vols:
            pass
        else:
            print("Warning: number of masks ({}) != number of volumes ({}). Will process min(N).".format(masks.shape[0], n_vols))
            n = min(masks.shape[0], n_vols)
            masks = masks[:n]
            files = files[:n]
            n_vols = n

    print(f"Processing {n_vols} volumes -> {args.out_dir}. Target (Z,H,W)=({args.tz},{args.ty},{args.tx})")
    tgt = (args.tz, args.ty, args.tx)
    for i, f in enumerate(tqdm(files)):
        vol = np.load(f).astype(np.float32)
        # standardize vol to (D,H,W)
        if vol.ndim == 5 and vol.shape[0] == 1:
            vol = vol[0]
        if vol.ndim == 4:
            # shape maybe (1,D,H,W) or (C,D,H,W)
            if vol.shape[0] == 1:
                vol = vol[0]
            else:
                vol = vol[0]
        if vol.ndim != 3:
            print("Skipping (not 3D):", f, "shape:", vol.shape)
            continue

        m = masks[i]
        # if mask is 2D or has single depth, try expand to match vol depth
        if m.ndim == 2:
            m = np.expand_dims(m, axis=0)
        if m.ndim == 3 and m.shape[0] != vol.shape[0]:
            # attempt to broadcast depth: if m depth ==1 replicate
            if m.shape[0] == 1:
                m = np.repeat(m, vol.shape[0], axis=0)
            else:
                # try transpose permutations (rare)
                if m.shape == vol.transpose((1,2,0)).shape:
                    m = m.transpose((2,0,1))
                else:
                    # fallback: center-box
                    print(f"Mask depth mismatch for {f}: vol {vol.shape} mask {m.shape}. Using center crop fallback.")
                    D,H,W = vol.shape
                    cz, cy, cx = D//2, H//2, W//2
                    z0 = max(0, cz - tgt[0]//2); z1 = min(D-1, z0 + tgt[0]-1)
                    y0 = max(0, cy - tgt[1]//2); y1 = min(H-1, y0 + tgt[1]-1)
                    x0 = max(0, cx - tgt[2]//2); x1 = min(W-1, x0 + tgt[2]-1)
                    bbox = (z0, z1, y0, y1, x0, x1)
                    cropped = crop_and_resize(vol, bbox, tgt)
                    if cropped is None:
                        # final fallback: resize whole vol to target
                        cropped = ndi.zoom(vol, (tgt[0]/vol.shape[0], tgt[1]/vol.shape[1], tgt[2]/vol.shape[2]), order=1)
                    out_vol = np.expand_dims((cropped - cropped.min())/(max(1e-6, cropped.max()-cropped.min())), axis=0).astype(np.float32)
                    np.save(os.path.join(args.out_dir, os.path.basename(f)), out_vol)
                    continue

        bbox = bbox_from_mask(m > 0)
        if bbox is None:
            # center fallback
            D,H,W = vol.shape
            cz, cy, cx = D//2, H//2, W//2
            z0 = max(0, cz - tgt[0]//2); z1 = min(D-1, z0 + tgt[0]-1)
            y0 = max(0, cy - tgt[1]//2); y1 = min(H-1, y0 + tgt[1]-1)
            x0 = max(0, cx - tgt[2]//2); x1 = min(W-1, x0 + tgt[2]-1)
            bbox = (z0, z1, y0, y1, x0, x1)

        cropped = crop_and_resize(vol, bbox, tgt)
        if cropped is None:
            # fallback resize whole
            cropped = ndi.zoom(vol, (tgt[0]/vol.shape[0], tgt[1]/vol.shape[1], tgt[2]/vol.shape[2]), order=1)

        vmin, vmax = float(cropped.min()), float(cropped.max())
        if vmax > vmin:
            cropped = (cropped - vmin) / (vmax - vmin)
        else:
            cropped = cropped - vmin
        out_vol = np.expand_dims(cropped, axis=0).astype(np.float32)
        out_name = os.path.join(args.out_dir, os.path.basename(f))
        np.save(out_name, out_vol)
    print("Done.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed_dir", default="data/processed", help="input processed .npy dir")
    p.add_argument("--masks", default="data/processed/masks.npy", help="masks.npy path (N,Z,H,W) (optional if --masks_dir used)")
    p.add_argument("--masks_dir", default=None, help="alternative: folder with per-volume .npy masks")
    p.add_argument("--out_dir", default="data/processed_cropped", help="output dir")
    p.add_argument("--tx", type=int, default=128, help="target width (X)")
    p.add_argument("--ty", type=int, default=128, help="target height (Y)")
    p.add_argument("--tz", type=int, default=96, help="target depth (Z)")
    args = p.parse_args()
    main(args)
