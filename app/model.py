import joblib
import pandas as pd

from app.config import ALERT_THRESHOLD, MODEL_PATH
from app.features import FEATURE_COLS
from app.schemas import Prediction

_model = joblib.load(MODEL_PATH)


def predict(values: list[float]) -> Prediction:
    row = pd.DataFrame([values], columns=FEATURE_COLS)
    probability = float(_model.predict_proba(row)[0][1])
    return Prediction(failure_soon=probability >= ALERT_THRESHOLD, probability=round(probability, 3))