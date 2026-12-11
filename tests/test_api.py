import json

from fastapi.testclient import TestClient

from app.config import METADATA_PATH
from app.features import FEATURE_COLS, load_engine_data
from app.main import app

client = TestClient(app)

_df = load_engine_data()
_engine = _df[_df["unit"] == json.loads(METADATA_PATH.read_text())["test_engines"][0]]
HEALTHY = _engine[FEATURE_COLS].iloc[0].tolist()
FAILING = _engine[FEATURE_COLS].iloc[-1].tolist()

# tests

def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_returns_expected_shape():
    response = client.post("/predict", json={"values": HEALTHY})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"failure_soon", "probability"}
    assert 0 <= body["probability"] <= 1

def test_predict_healthy_engine():
    body = client.post("/predict", json={"values": HEALTHY}).json()
    assert body["failure_soon"] is True # breaks


def test_predict_failing_engine():
    body = client.post("/predict", json={"values": FAILING}).json()
    assert body["failure_soon"] is True

def test_predict_rejects_wrong_length():
    response = client.post("/predict", json={"values": HEALTHY[:23]})
    assert response.status_code == 422

def test_predict_rejects_too_many_values():
    response = client.post("/predict", json={"values": [0.0] * 25})
    assert response.status_code == 422


def test_predict_rejects_text():
    response = client.post("/predict", json={"values": ["hot"] * 24})
    assert response.status_code == 422