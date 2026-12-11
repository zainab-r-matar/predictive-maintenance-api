import pandas as pd

from app.config import DATA_PATH, FAILURE_WINDOW

COLUMNS = ["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]
FEATURE_COLS = COLUMNS[2:]

def load_engine_data(path=DATA_PATH):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)

def add_labels(df):
    """Add RUL and failure_soon. Valid because every training engine runs to failure."""
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    df["failure_soon"] = (df["RUL"] <= FAILURE_WINDOW)
    return df