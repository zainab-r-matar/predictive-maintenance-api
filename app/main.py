from fastapi import FastAPI

from app.model import predict
from app.schemas import Prediction, SensorReading

app = FastAPI(title="Predictive Maintenance API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict_failure(reading: SensorReading) -> Prediction:
    return predict(reading.values)