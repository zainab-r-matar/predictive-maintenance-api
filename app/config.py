from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "train_FD001.txt"
MODEL_PATH = ROOT / "model" / "model.pkl"
METADATA_PATH = ROOT / "model" / "metadata.json"

FAILURE_WINDOW = 30     # "failure soon" means within this many cycles
TEST_SIZE = 0.2         # share of engines held out for testing
RANDOM_STATE = 42       # fixes random choices so every run repeats
ALERT_THRESHOLD = 0.5   # probability at or above this counts as "failure soon"