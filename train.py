import pandas as pd

cols = ["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]
df = pd.read_csv("data/train_FD001.txt", sep=r"\s+", header=None, names=cols)

print(df.shape)
print(df.head())
print(df["unit"].nunique())

max_cycle = df.groupby("unit")["cycle"].transform("max")
df["RUL"] = max_cycle - df["cycle"]
df["failure_soon"] = (df["RUL"] <= 30).astype(int)

print(df["failure_soon"].value_counts())
print(df[["unit", "cycle", "RUL", "failure_soon"]].tail())