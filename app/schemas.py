from pydantic import BaseModel, Field

from app.features import FEATURE_COLS


class SensorReading(BaseModel):
    values: list[float] = Field(..., min_length=len(FEATURE_COLS), max_length=len(FEATURE_COLS))


class Prediction(BaseModel):
    failure_soon: bool
    probability: float = Field(..., ge=0, le=1)