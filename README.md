# ☕ Coffee Demand Forecast

**Daily specialty-coffee-shop demand forecast** powered by Facebook Prophet, served via FastAPI with a full single-page application frontend.

---

## Overview

| Dimension | Value |
|-----------|-------|
| **Product** | Specialty coffee beverages |
| **Granularity** | Daily |
| **Forecast horizon** | 30 days (default), up to 90 days |
| **Model** | Facebook Prophet (Bayesian additive regression) |
| **Backend** | FastAPI + Uvicorn |
| **Frontend** | Vanilla HTML/CSS/JS SPA with Chart.js |
| **Deployment** | Docker → GCP Cloud Run |

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│  SPA Client  │────▶│  FastAPI Service  │────▶│   Prophet    │
│  (Chart.js)  │◀────│  /predict /train  │◀────│   Model      │
└──────────────┘     │  /api/*           │     └──────────────┘
                     └──────────────────┘
                              │
                     ┌────────┴────────┐
                     │  CSV Dataset    │
                     │  1 096 daily    │
                     │  observations   │
                     └─────────────────┘
```

## Dataset

| Feature | Description | Range |
|---------|-------------|-------|
| `ds` | Calendar date | 2023-01-01 → 2025-12-31 |
| `cups_sold` | Daily cups/drinks sold (target) | ~50 – 800 |
| `avg_temperature_f` | Daily average temperature (°F) | 5 – 105 |
| `precipitation_in` | Daily precipitation (inches) | 0 – 3.5 |
| `is_weekend` | Saturday or Sunday | 0 / 1 |
| `is_holiday` | US public holiday | 0 / 1 |
| `avg_drink_price_usd` | Weighted average price ($) | 4.50 – 7.00 |
| `is_promo_day` | Promotional day flag | 0 / 1 |
| `day_of_week_sin` | Cyclic encoding (sin) | -1 to 1 |
| `day_of_week_cos` | Cyclic encoding (cos) | -1 to 1 |

**Seasonality patterns:**
- **Weekday mornings** drive peak demand (Mon–Fri)
- **Cold weather** (< 40°F) boosts hot-coffee orders (+15%)
- **Hot weather** (> 85°F) boosts iced-drink orders (+8%)
- **Rain** increases demand (+5–12%)
- **Christmas / July 4th / Thanksgiving** significantly reduce demand
- **Promotions** add ~65 cups/day

## Model Configuration

```python
Prophet(
    growth="linear",
    yearly_seasonality=10,        # Fourier order
    weekly_seasonality=4,         # day-of-week pattern
    daily_seasonality=False,
    changepoint_prior_scale=0.08,
    seasonality_prior_scale=6.0,
    holidays_prior_scale=10.0,
    interval_width=0.95,
)
```

## Quality Gates

| Metric | Threshold | Description |
|--------|-----------|-------------|
| MAPE | ≤ 10% | Mean Absolute Percentage Error |
| RMSE | ≤ 80 cups | Root Mean Square Error |
| MAE | ≤ 60 cups | Mean Absolute Error |
| R² | ≥ 0.85 | Coefficient of Determination |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness / readiness check |
| `POST` | `/predict` | N-day forecast (1–90, default 30) |
| `POST` | `/train` | Retrain the model |
| `GET` | `/api/history` | Historical demand data |
| `GET` | `/api/metrics` | Training metrics |
| `GET` | `/api/summary` | Dashboard summary payload |
| `GET` | `/api/assistant` | Natural-language Q&A |
| `GET` | `/` | SPA frontend |

### Predict Request

```json
POST /predict
{
  "horizon": 30
}
```

### Predict Response

```json
{
  "status": "ok",
  "horizon_days": 30,
  "forecasts": [
    {"ds": "2026-01-01", "yhat": 438, "yhat_lower": 392, "yhat_upper": 482},
    ...
  ]
}
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data
python -m src.generate_dataset

# 3. Train the model
python -m src.train

# 4. Start the server
uvicorn src.app:app --host 0.0.0.0 --port 8080

# 5. Open browser
open http://localhost:8080
```

## Docker

```bash
docker build -t coffee-forecast .
docker run -p 8080:8080 coffee-forecast
```

## GCP Cloud Run

```bash
chmod +x deploy.sh
./deploy.sh YOUR_PROJECT_ID us-central1
```

Deploys with daily retrain via Cloud Scheduler at 04:00 UTC.

## Testing

```bash
pytest tests/ -v
```

40 tests across 5 categories:
- **DataGeneration** (14): CSV shape, columns, value ranges, date continuity
- **Features** (5): Cyclic encoding, Prophet config, future-feature builder
- **Training** (3): Model persistence, metric keys, quality-gate structure
- **Prediction** (5): Horizon bounds, output schema, clamping
- **API** (17): Every endpoint, status codes, response schemas

## Project Structure

```
coffee-demand-forecast/
├── data/
│   └── coffee_demand.csv        # 1 096 daily rows
├── models/
│   ├── prophet_coffee.pkl       # trained model (git-ignored)
│   └── metrics.json             # latest training metrics
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py      # synthetic data generator
│   ├── features.py              # regressors + Prophet config
│   ├── train.py                 # training pipeline + quality gate
│   ├── predict.py               # inference module
│   └── app.py                   # FastAPI service
├── static/
│   └── index.html               # 6-page SPA frontend
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py         # 44 tests
├── Dockerfile
├── deploy.sh
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

## License

MIT
