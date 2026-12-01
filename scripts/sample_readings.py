import json

from app.config import METADATA_PATH
from app.features import FEATURE_COLS, load_engine_data

df = load_engine_data()
test_engines = json.loads(METADATA_PATH.read_text())["test_engines"]
print("test engines:", test_engines)

engine = df[df["unit"] == test_engines[0]]
print("first engine - healthy:", engine[FEATURE_COLS].iloc[0].tolist())
print("first engine - failing:", engine[FEATURE_COLS].iloc[-1].tolist())
