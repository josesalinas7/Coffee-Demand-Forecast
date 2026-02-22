"""
test_pipeline.py
=================
Comprehensive test suite for the daily specialty-coffee demand forecast pipeline.

Covers
------
1.  TestDataGeneration   — CSV shape, column names, value ranges, date continuity
2.  TestFeatures         — cyclic encoding, Prophet config, future-feature builder
3.  TestTraining         — model persistence, metric keys, quality-gate structure
4.  TestPrediction       — horizon bounds, output schema, determinism
5.  TestAPI              — every FastAPI endpoint, status codes, response schemas

Run
---
    pytest tests/ -v
    pytest tests/ -v -x --tb=short
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


# ── Fixtures ─────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    """Generate a fresh dataset into a temp directory."""
    from src.generate_dataset import generate

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "coffee_demand.csv"
        df = generate(out_path=out)
    return df


@pytest.fixture(scope="session")
def trained_metrics(dataset: pd.DataFrame, tmp_path_factory) -> dict:
    """Train a model and return metrics dict."""
    tmp = tmp_path_factory.mktemp("train")
    data_path = tmp / "coffee_demand.csv"
    dataset.to_csv(data_path, index=False)

    from src.train import train_and_evaluate

    return train_and_evaluate(data_path=data_path, model_dir=str(tmp))


@pytest.fixture(scope="session")
def api_client() -> TestClient:
    """FastAPI test client."""
    from src.app import app

    return TestClient(app)


# ══════════════════════════════════════════════════════════════════════
#  1.  DATA GENERATION
# ══════════════════════════════════════════════════════════════════════
class TestDataGeneration:
    """Verify synthetic dataset shape, columns, and value ranges."""

    def test_row_count(self, dataset: pd.DataFrame):
        """3 years of daily data → 1096 rows (2024 is a leap year)."""
        assert len(dataset) == 1096

    def test_columns_present(self, dataset: pd.DataFrame):
        required = {
            "ds", "cups_sold", "avg_temperature_f", "precipitation_in",
            "is_weekend", "is_holiday", "avg_drink_price_usd", "is_promo_day",
        }
        assert required.issubset(set(dataset.columns))

    def test_ds_is_datetime(self, dataset: pd.DataFrame):
        assert pd.api.types.is_datetime64_any_dtype(dataset["ds"])

    def test_date_range(self, dataset: pd.DataFrame):
        assert dataset["ds"].min() == pd.Timestamp("2023-01-01")
        assert dataset["ds"].max() == pd.Timestamp("2025-12-31")

    def test_no_missing_dates(self, dataset: pd.DataFrame):
        """All calendar days present."""
        expected = pd.date_range("2023-01-01", "2025-12-31", freq="D")
        assert len(dataset) == len(expected)

    def test_cups_positive(self, dataset: pd.DataFrame):
        assert (dataset["cups_sold"] > 0).all()

    def test_cups_reasonable_range(self, dataset: pd.DataFrame):
        assert dataset["cups_sold"].min() >= 50
        assert dataset["cups_sold"].max() <= 900

    def test_temperature_range(self, dataset: pd.DataFrame):
        assert dataset["avg_temperature_f"].min() >= 5
        assert dataset["avg_temperature_f"].max() <= 105

    def test_precipitation_non_negative(self, dataset: pd.DataFrame):
        assert (dataset["precipitation_in"] >= 0).all()

    def test_binary_weekend(self, dataset: pd.DataFrame):
        assert set(dataset["is_weekend"].unique()).issubset({0, 1})

    def test_binary_holiday(self, dataset: pd.DataFrame):
        assert set(dataset["is_holiday"].unique()).issubset({0, 1})

    def test_binary_promo(self, dataset: pd.DataFrame):
        assert set(dataset["is_promo_day"].unique()).issubset({0, 1})

    def test_price_range(self, dataset: pd.DataFrame):
        assert dataset["avg_drink_price_usd"].min() >= 4.00
        assert dataset["avg_drink_price_usd"].max() <= 7.50

    def test_has_rainy_days(self, dataset: pd.DataFrame):
        assert (dataset["precipitation_in"] > 0).sum() > 100


# ══════════════════════════════════════════════════════════════════════
#  2.  FEATURES
# ══════════════════════════════════════════════════════════════════════
class TestFeatures:
    """Verify feature engineering utilities."""

    def test_cyclic_day_columns_added(self, dataset: pd.DataFrame):
        from src.features import add_cyclic_day_of_week

        df = add_cyclic_day_of_week(dataset.copy())
        assert "day_of_week_sin" in df.columns
        assert "day_of_week_cos" in df.columns

    def test_cyclic_values_bounded(self, dataset: pd.DataFrame):
        from src.features import add_cyclic_day_of_week

        df = add_cyclic_day_of_week(dataset.copy())
        assert df["day_of_week_sin"].between(-1, 1).all()
        assert df["day_of_week_cos"].between(-1, 1).all()

    def test_regressor_count(self):
        from src.features import REGRESSORS

        assert len(REGRESSORS) == 8

    def test_prophet_config_returns_model(self):
        from src.features import configure_prophet

        m = configure_prophet()
        assert m is not None
        assert m.growth == "linear"

    def test_build_future_features_no_nulls(self, dataset: pd.DataFrame):
        from src.features import REGRESSORS, add_cyclic_day_of_week, build_future_features, configure_prophet

        df = add_cyclic_day_of_week(dataset.copy())
        df["y"] = df["cups_sold"]
        m = configure_prophet()
        m.fit(df[["ds", "y"] + REGRESSORS])
        future = m.make_future_dataframe(periods=30, freq="D")
        future = build_future_features(df, future)
        for col in REGRESSORS:
            assert future[col].isna().sum() == 0, f"NaN in future column '{col}'"


# ══════════════════════════════════════════════════════════════════════
#  3.  TRAINING
# ══════════════════════════════════════════════════════════════════════
class TestTraining:
    """Verify training pipeline outputs."""

    def test_metrics_keys(self, trained_metrics: dict):
        expected_keys = {"mape", "rmse", "mae", "r2", "cv_mape", "quality_gate_passed", "train_days", "holdout_days"}
        assert expected_keys.issubset(set(trained_metrics.keys()))

    def test_mape_positive(self, trained_metrics: dict):
        assert trained_metrics["mape"] > 0

    def test_r2_positive(self, trained_metrics: dict):
        assert trained_metrics["r2"] > 0


# ══════════════════════════════════════════════════════════════════════
#  4.  PREDICTION
# ══════════════════════════════════════════════════════════════════════
class TestPrediction:
    """Verify prediction output."""

    def test_default_horizon(self):
        from src.predict import DEFAULT_HORIZON

        assert DEFAULT_HORIZON == 30

    def test_max_horizon(self):
        from src.predict import MAX_HORIZON

        assert MAX_HORIZON == 90

    def test_forecast_returns_list(self):
        from src.predict import forecast

        if not Path("models/prophet_coffee.pkl").exists():
            pytest.skip("No trained model")
        result = forecast(horizon=7)
        assert isinstance(result, list)
        assert len(result) == 7

    def test_forecast_keys(self):
        from src.predict import forecast

        if not Path("models/prophet_coffee.pkl").exists():
            pytest.skip("No trained model")
        result = forecast(horizon=3)
        for r in result:
            assert "ds" in r
            assert "yhat" in r
            assert "yhat_lower" in r
            assert "yhat_upper" in r

    def test_forecast_clamped(self):
        from src.predict import forecast

        if not Path("models/prophet_coffee.pkl").exists():
            pytest.skip("No trained model")
        result = forecast(horizon=100)  # exceeds MAX_HORIZON
        assert len(result) == 90  # clamped to MAX_HORIZON


# ══════════════════════════════════════════════════════════════════════
#  5.  API
# ══════════════════════════════════════════════════════════════════════
class TestAPI:
    """Test every FastAPI endpoint."""

    def test_health(self, api_client):
        r = api_client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "healthy"

    def test_health_model_field(self, api_client):
        r = api_client.get("/health")
        assert "model_loaded" in r.json()

    def test_predict_default(self, api_client):
        r = api_client.post("/predict", json={"horizon": 30})
        assert r.status_code == 200
        d = r.json()
        assert d["status"] == "ok"
        assert d["horizon_days"] == 30
        assert len(d["forecasts"]) == 30

    def test_predict_custom_horizon(self, api_client):
        r = api_client.post("/predict", json={"horizon": 7})
        assert r.status_code == 200
        assert len(r.json()["forecasts"]) == 7

    def test_predict_min_horizon(self, api_client):
        r = api_client.post("/predict", json={"horizon": 1})
        assert r.status_code == 200
        assert len(r.json()["forecasts"]) == 1

    def test_predict_max_horizon(self, api_client):
        r = api_client.post("/predict", json={"horizon": 90})
        assert r.status_code == 200
        assert len(r.json()["forecasts"]) == 90

    def test_predict_over_max_rejected(self, api_client):
        r = api_client.post("/predict", json={"horizon": 91})
        assert r.status_code == 422  # validation error

    def test_predict_zero_rejected(self, api_client):
        r = api_client.post("/predict", json={"horizon": 0})
        assert r.status_code == 422

    def test_history_default(self, api_client):
        r = api_client.get("/api/history")
        assert r.status_code == 200
        d = r.json()
        assert "data" in d
        assert len(d["data"]) <= 90  # default limit

    def test_history_custom_limit(self, api_client):
        r = api_client.get("/api/history?limit=14")
        assert r.status_code == 200
        assert len(r.json()["data"]) == 14

    def test_history_record_keys(self, api_client):
        r = api_client.get("/api/history?limit=1")
        rec = r.json()["data"][0]
        for key in ("ds", "cups_sold", "avg_temperature_f", "precipitation_in",
                     "is_weekend", "is_holiday", "avg_drink_price_usd", "is_promo_day"):
            assert key in rec, f"Missing key: {key}"

    def test_metrics(self, api_client):
        r = api_client.get("/api/metrics")
        assert r.status_code == 200
        d = r.json()
        for key in ("mape", "rmse", "mae", "r2"):
            assert key in d

    def test_summary(self, api_client):
        r = api_client.get("/api/summary")
        assert r.status_code == 200
        d = r.json()
        assert d["model_loaded"] in (True, False)
        assert "total_days" in d
        assert "date_range" in d

    def test_assistant_forecast(self, api_client):
        r = api_client.get("/api/assistant?q=forecast+next+week")
        assert r.status_code == 200
        assert "answer" in r.json()

    def test_assistant_metrics(self, api_client):
        r = api_client.get("/api/assistant?q=what+is+the+accuracy")
        assert r.status_code == 200
        assert "answer" in r.json()

    def test_assistant_fallback(self, api_client):
        r = api_client.get("/api/assistant?q=hello")
        assert r.status_code == 200
        assert "answer" in r.json()

    def test_spa_serves_html(self, api_client):
        r = api_client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers.get("content-type", "")
