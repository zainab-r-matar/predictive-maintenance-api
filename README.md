# predictive-maintenance-api

[![CI](https://github.com/zainab-r-matar/predictive-maintenance-api/actions/workflows/ci.yml/badge.svg)](https://github.com/zainab-r-matar/predictive-maintenance-api/actions/workflows/ci.yml)

A REST API that flags aircraft engines likely to fail within the next 30 cycles, based on one snapshot of their sensor readings. It is trained on NASA's C-MAPSS turbofan engine data, served with FastAPI, tested with pytest, packaged with Docker and checked by GitHub Actions on every push.
 
## Results
 
Evaluated on 20 engines the model never saw during training (4,070 snapshots):
 
| Metric | Score |
| --- | --- |
| Recall (failing snapshots caught) | 0.86 |
| Precision (alerts that were real) | 0.89 |
| F1 | 0.88 |
 
Always answering "healthy" would already score 85% accuracy, because most snapshots come from healthy engines. That is why recall and precision are reported instead of accuracy. The model makes about 75% fewer errors than that baseline (151 vs 620).
 
## How it works
 
1. **Label.** Every training engine runs until it fails, so remaining useful life (RUL) = the engine's last cycle minus the current cycle. A snapshot is labelled "failure soon" when RUL is 30 or less.
2. **Split by engine.** Consecutive cycles of one engine are near-copies, so a random row split would leak test data into training. 80 engines train the model; 20 unseen engines test it.
3. **Train.** A random forest (100 trees, depth 12) learns from the 24 sensor and setting values.
4. **Serve.** FastAPI validates the input (exactly 24 numbers, otherwise a 422), runs the model and returns the result.
 
## Error analysis
 
- Most mistakes are timing mistakes near the 30-cycle line: 63% of missed failures have RUL 25 to 30, and 73% of false alarms have RUL 31 to 40. Engines wear out gradually, so snapshots just either side of the line look almost identical.
- The few larger misses come from engines that showed symptoms late. The dataset's own documentation notes that engines start with different amounts of wear and that the sensors are noisy.
- The most important input is sensor 11, the static pressure at the high-pressure compressor outlet, which fits the dataset's single fault mode: compressor degradation. Seven inputs never change in this dataset and have zero importance.
 
## Using the API
 
Request:
 
```http
POST /predict
{"values": [24 numbers: setting_1 to setting_3, then sensor_1 to sensor_21]}
```
 
Response:
 
```json
{"failure_soon": true, "probability": 0.71}
```
 
`probability` is the forest's average confidence, not a calibrated probability. `failure_soon` is true when it reaches the alert threshold (0.5). `GET /health` returns `{"status": "ok"}`.
 
The easiest way to try it is the interactive page at `http://localhost:8000/docs`. To get real example readings, run `python -m scripts.sample_readings`.
 
## Running it
 
**Locally** (Python 3.15):
 
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload     # API at http://localhost:8000
python -m pytest -v               # 7 tests
```
 
The trained model (`model/model.pkl`) is included, so there is no need to train first. To retrain, for example after changing `FAILURE_WINDOW` in `app/config.py`, run `python train.py`. With the same data and settings it reproduces the same model and scores.
 
**With Docker:**
 
```bash
docker build -t predictive-maintenance-api .
docker run -p 8000:8000 predictive-maintenance-api
```
 
The image only serves the saved model; training stays outside it.
 
## Project structure
 
| Path | Purpose |
| --- | --- |
| `app/config.py` | Every setting and path in one place |
| `app/features.py` | Column names, data loading and labelling |
| `app/schemas.py` | Request and response shapes (Pydantic) |
| `app/model.py` | Loads the model once and makes predictions |
| `app/main.py` | The API routes |
| `train.py` | Labels, splits, trains, evaluates and saves the model |
| `scripts/` | Example readings and error analysis |
| `tests/` | API tests |
| `.github/workflows/ci.yml` | Runs the tests, then builds the Docker image |
 
## Limitations and next steps
 
- It predicts from a single snapshot. Using each engine's recent history (rolling averages, rate of change) should reduce errors caused by noise and by engines starting at different wear levels.
- The 0.5 threshold is a default. Choosing it on a validation set, weighing missed failures against false alarms, would suit maintenance better.
- It has not yet been scored on NASA's official test set.
- The data is simulated, so it is not proven on real engines.
 
## Data
 
NASA C-MAPSS, subset FD001: 100 training engines, one operating condition, one fault mode. A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008.