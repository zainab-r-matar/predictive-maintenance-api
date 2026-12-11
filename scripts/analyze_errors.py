import json
import joblib
import pandas as pd
from sklearn.tree import export_text
from app.config import ALERT_THRESHOLD, FAILURE_WINDOW, METADATA_PATH, MODEL_PATH
from app.features import FEATURE_COLS, load_engine_data, add_labels

def section(title):
    print(f"\n=== {title} ===")

df = add_labels(load_engine_data())

test_engines = json.loads(METADATA_PATH.read_text())["test_engines"]
test_df = df[df["unit"].isin(test_engines)].copy()

model = joblib.load(MODEL_PATH)
test_df["probability"] = model.predict_proba(test_df[FEATURE_COLS])[:, 1]
test_df["predicted"] = test_df["probability"] >= ALERT_THRESHOLD

section("Missed failures by RUL")
missed = test_df[test_df["failure_soon"] & ~test_df["predicted"]]
print(f"{len(missed)} missed failures")
print(missed["RUL"].value_counts().sort_index())

section("False alarms by RUL")
false_alarms = test_df[~test_df["failure_soon"] & test_df["predicted"]]
print(f"{len(false_alarms)} false alarms")
print(false_alarms["RUL"].value_counts().sort_index()) 

section("Probabilities of the missed failures")
print(missed["probability"].describe())

section("Engines behind the late misses (RUL < 20)")
print(missed[missed["RUL"] < 20]["unit"].value_counts())   # which engines are the late outliers?

section("Tree 0, top two levels")
print(export_text(model.estimators_[0], feature_names=FEATURE_COLS, max_depth=2))

section("Most important sensors")
importances = pd.Series(model.feature_importances_, index=FEATURE_COLS)
print(importances.sort_values(ascending=False).head(10))

section("Least important sensors")
print(importances.sort_values().head(10))

section("Misses and false alarms by threshold")
for t in [0.2, 0.3, 0.4, 0.5]:
    pred = test_df["probability"] >= t
    misses = (test_df["failure_soon"] & ~pred).sum()
    false_alarms = (~test_df["failure_soon"] & pred).sum()
    print(f"threshold {t}: {misses} misses, {false_alarms} false alarms")