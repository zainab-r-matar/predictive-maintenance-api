import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import os, joblib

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

feature_cols = [c for c in df.columns if c.startswith("setting_") or c.startswith("sensor_")]
X = df[feature_cols]
y = df["failure_soon"]

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=df["unit"]))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print(df.iloc[train_idx]["unit"].nunique(), df.iloc[test_idx]["unit"].nunique())

model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)
print("precision", precision_score(y_test, preds))
print("recall", recall_score(y_test, preds))
print("f1", f1_score(y_test, preds))
print(confusion_matrix(y_test, preds))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.pkl")
print(os.path.getsize("model/model.pkl") / 1e6, "MB")