import pandas as pd
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

df = pd.read_csv(args.csv)

if "filepath" not in df.columns:
    raise RuntimeError("CSV must contain filepath column.")

# separate classes
df0 = df[df.label == 0]
df1 = df[df.label == 1]

# smallest class count
n = min(len(df0), len(df1))

df0_bal = df0.sample(n, random_state=42)
df1_bal = df1.sample(n, random_state=42)

df_bal = pd.concat([df0_bal, df1_bal]).sample(frac=1, random_state=42)

df_bal.to_csv(args.out, index=False)
print("Balanced CSV saved:", args.out)
print(df_bal["label"].value_counts())
