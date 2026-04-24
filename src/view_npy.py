import numpy as np
import matplotlib.pyplot as plt
import sys
import os

path = sys.argv[1] if len(sys.argv) > 1 else "data/processed"

# find first .npy file
if os.path.isdir(path):
    files = [f for f in os.listdir(path) if f.endswith(".npy") and f != "masks.npy"]
    if not files:
        print("No .npy files found in", path)
        sys.exit()
    path = os.path.join(path, files[0])

print("Loading:", path)
vol = np.load(path)
print("Shape:", vol.shape, "Min:", vol.min(), "Max:", vol.max())

z = vol.shape[0] // 2

plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(vol[z], cmap="gray")
plt.title("Axial")

plt.subplot(1, 3, 2)
plt.imshow(vol[:, vol.shape[1] // 2], cmap="gray")
plt.title("Coronal")

plt.subplot(1, 3, 3)
plt.imshow(vol[:, :, vol.shape[2] // 2], cmap="gray")
plt.title("Sagittal")

plt.tight_layout()
plt.show()
