from src.dataset import CTVolumeDataset, collate_fn

print("IMPORT OK")

ds = CTVolumeDataset("data/metadata.csv")
print(ds)

x, y = ds[0]
xs, ys = collate_fn([(x, y)])

print("sample shapes:", xs.shape, ys.shape, ys)
