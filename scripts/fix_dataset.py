import pandas as pd
import numpy as np

# Load original metadata
df = pd.read_csv("data/metadata.csv")

# Separate classes
df_pos = df[df.label == 1]
df_neg = df[df.label == 0]

print("Original counts:", {1: len(df_pos), 0: len(df_neg)})

# Oversample negative class to match positive count (856)
df_neg_oversampled = df_neg.sample(len(df_pos), replace=True, random_state=42)

# Combine
df_balanced = pd.concat([df_pos, df_neg_oversampled], axis=0)
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print("Balanced counts:", df_balanced.label.value_counts().to_dict())

# Save output
df_balanced.to_csv("data/metadata_balanced.csv", index=False)
print("Saved: data/metadata_balanced.csv")

