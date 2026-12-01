import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit

from app.config import (
    ALERT_THRESHOLD,
    FAILURE_WINDOW,
    METADATA_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from app.features import FEATURE_COLS, load_engine_data

df = load_engine_data()

max_cycle = df.groupby("unit")["cycle"].transform("max")
df["RUL"] = max_cycle - df["cycle"]
df["failure_soon"] = (df["RUL"] <= FAILURE_WINDOW).astype(int)

X = df[FEATURE_COLS]
y = df["failure_soon"]

splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(X, y, groups=df["unit"]))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]
preds = (probabilities >= ALERT_THRESHOLD).astype(int)
print("precision", precision_score(y_test, preds))
print("recall", recall_score(y_test, preds))
print("f1", f1_score(y_test, preds))
print(confusion_matrix(y_test, preds))

MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(MODEL_PATH.stat().st_size / 1e6, "MB")

test_engines = sorted(int(u) for u in df.iloc[test_idx]["unit"].unique())
METADATA_PATH.write_text(json.dumps({"test_engines": test_engines}, indent=2))
print("test engines:", test_engines)