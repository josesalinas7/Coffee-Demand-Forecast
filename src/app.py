"""
app.py
======
FastAPI service for the daily specialty-coffee-shop demand forecast model.

Endpoints
---------
GET   /health          → liveness / readiness check
POST  /predict         → N-day forecast (1-90, default 30)
POST  /train           → retrain the model in-process
GET   /api/history     → historical demand data
GET   /api/metrics     → latest training metrics
GET   /api/summary     → one-shot dashboard payload
GET   /api/assistant   → natural-language Q&A about forecasts
GET   /                → serve the SPA frontend

Run
---
    uvicorn src.app:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────
MODEL_PATH = Path("models/prophet_coffee.pkl")
METRICS_PATH = Path("models/metrics.json")
DATA_PATH = Path("data/coffee_demand.csv")
SPA_PATH = Path("static/index.html")

# ── App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Coffee Demand Forecast API",
    version="1.0.0",
    description="Daily specialty-coffee demand forecast service powered by Prophet.",
)


# ── Request / Response schemas ───────────────────────────────────────
class PredictRequest(BaseModel):
    horizon: int = Field(default=30, ge=1, le=90, description="Days to forecast (1-90)")


# ── /health ──────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": MODEL_PATH.exists()}


# ── /predict ─────────────────────────────────────────────────────────
@app.post("/predict")
def predict(body: PredictRequest):
    from src.predict import forecast

    results = forecast(horizon=body.horizon)
    return {"status": "ok", "horizon_days": body.horizon, "forecasts": results}


# ── /train ───────────────────────────────────────────────────────────
@app.post("/train")
def train():
    from src.train import train_and_evaluate

    metrics = train_and_evaluate()
    return {"status": "ok", "metrics": metrics}


# ── /api/history ─────────────────────────────────────────────────────
@app.get("/api/history")
def history(limit: int = Query(default=90, ge=1, le=1096)):
    if not DATA_PATH.exists():
        return {"error": "No data file found"}
    df = pd.read_csv(DATA_PATH, parse_dates=["ds"])
    df = df.tail(limit)
    records = []
    for _, row in df.iterrows():
        records.append({
            "ds": row["ds"].strftime("%Y-%m-%d"),
            "cups_sold": int(row["cups_sold"]),
            "avg_temperature_f": round(float(row["avg_temperature_f"]), 1),
            "precipitation_in": round(float(row["precipitation_in"]), 2),
            "is_weekend": int(row["is_weekend"]),
            "is_holiday": int(row["is_holiday"]),
            "avg_drink_price_usd": round(float(row["avg_drink_price_usd"]), 2),
            "is_promo_day": int(row["is_promo_day"]),
        })
    return {"count": len(records), "data": records}


# ── /api/metrics ─────────────────────────────────────────────────────
@app.get("/api/metrics")
def metrics():
    if not METRICS_PATH.exists():
        return {"error": "No metrics file found"}
    return json.loads(METRICS_PATH.read_text())


# ── /api/summary ─────────────────────────────────────────────────────
@app.get("/api/summary")
def summary():
    result: dict = {"model_loaded": MODEL_PATH.exists()}

    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, parse_dates=["ds"])
        result["total_days"] = len(df)
        result["date_range"] = {
            "start": df["ds"].min().strftime("%Y-%m-%d"),
            "end": df["ds"].max().strftime("%Y-%m-%d"),
        }
        latest = df.iloc[-1]
        result["latest_day"] = {
            "ds": latest["ds"].strftime("%Y-%m-%d"),
            "cups_sold": int(latest["cups_sold"]),
            "avg_price": round(float(latest["avg_drink_price_usd"]), 2),
            "temperature": round(float(latest["avg_temperature_f"]), 1),
            "precipitation": round(float(latest["precipitation_in"]), 2),
        }

        last_30 = df.tail(30)
        result["recent_stats"] = {
            "avg_cups_30d": int(last_30["cups_sold"].mean()),
            "max_cups_30d": int(last_30["cups_sold"].max()),
            "min_cups_30d": int(last_30["cups_sold"].min()),
            "std_cups_30d": int(last_30["cups_sold"].std()),
            "total_cups_30d": int(last_30["cups_sold"].sum()),
        }

        recent = df.tail(7)
        result["recent_trend"] = {
            "avg_cups_7d": int(recent["cups_sold"].mean()),
            "avg_price_7d": round(float(recent["avg_drink_price_usd"].mean()), 2),
            "avg_temp_7d": round(float(recent["avg_temperature_f"].mean()), 1),
            "rainy_days_7d": int((recent["precipitation_in"] > 0.1).sum()),
            "promo_days_7d": int(recent["is_promo_day"].sum()),
        }

    if METRICS_PATH.exists():
        result["metrics"] = json.loads(METRICS_PATH.read_text())

    return result


# ── /api/assistant ───────────────────────────────────────────────────
@app.get("/api/assistant")
def assistant(q: str = Query(..., min_length=1)):
    from src.predict import forecast

    query = q.lower().strip()
    try:
        df = pd.read_csv(DATA_PATH, parse_dates=["ds"]) if DATA_PATH.exists() else None
    except Exception:
        df = None

    # ── Route: forecast / predict ────────────────────────────────────
    if any(kw in query for kw in ("forecast", "predict", "next", "future", "expect")):
        preds = forecast(horizon=30)
        total = sum(p["yhat"] for p in preds)
        table = "| Date | Forecast | Lower 95% | Upper 95% |\n|------|----------|-----------|----------|\n"
        for p in preds:
            table += f"| {p['ds']} | {p['yhat']:,} | {p['yhat_lower']:,} | {p['yhat_upper']:,} |\n"
        answer = f"The 30-day forecast totals **{total:,} cups**.\n\n{table}"
        return {"answer": answer, "data": preds}

    # ── Route: metrics / accuracy ────────────────────────────────────
    if any(kw in query for kw in ("metric", "accuracy", "error", "mape", "rmse", "r2", "performance")):
        if METRICS_PATH.exists():
            m = json.loads(METRICS_PATH.read_text())
            answer = (
                f"**Model Performance**\n\n"
                f"- MAPE: {m['mape']:.2%}\n"
                f"- RMSE: {m['rmse']:.1f} cups\n"
                f"- MAE: {m['mae']:.1f} cups\n"
                f"- R²: {m['r2']:.4f}\n"
                f"- Quality Gate: {'✅ PASSED' if m['quality_gate_passed'] else '❌ FAILED'}\n"
            )
            return {"answer": answer, "data": m}
        return {"answer": "No metrics available yet. Train the model first."}

    # ── Route: historical / sales stats ──────────────────────────────
    if any(kw in query for kw in ("history", "historical", "past", "trend", "sales", "sold", "average")):
        if df is not None:
            last30 = df.tail(30)
            answer = (
                f"**Last 30 Days**\n\n"
                f"- Avg daily cups: {int(last30['cups_sold'].mean()):,}\n"
                f"- Max: {int(last30['cups_sold'].max()):,}\n"
                f"- Min: {int(last30['cups_sold'].min()):,}\n"
                f"- Total: {int(last30['cups_sold'].sum()):,}\n"
            )
            return {"answer": answer}
        return {"answer": "No historical data available."}

    # ── Route: weather / temperature ─────────────────────────────────
    if any(kw in query for kw in ("weather", "temperature", "temp", "rain", "precipitation", "cold", "hot")):
        if df is not None:
            last7 = df.tail(7)
            answer = (
                f"**Recent Weather (7 days)**\n\n"
                f"- Avg temperature: {last7['avg_temperature_f'].mean():.1f} °F\n"
                f"- Rainy days: {int((last7['precipitation_in'] > 0.1).sum())}\n"
                f"- Avg precipitation: {last7['precipitation_in'].mean():.2f} in\n"
            )
            return {"answer": answer}
        return {"answer": "No data available."}

    # ── Route: price ─────────────────────────────────────────────────
    if any(kw in query for kw in ("price", "cost", "expensive", "cheap")):
        if df is not None:
            answer = (
                f"**Pricing Info**\n\n"
                f"- Current avg price: ${df['avg_drink_price_usd'].iloc[-1]:.2f}\n"
                f"- 30-day avg: ${df.tail(30)['avg_drink_price_usd'].mean():.2f}\n"
                f"- All-time range: ${df['avg_drink_price_usd'].min():.2f} – ${df['avg_drink_price_usd'].max():.2f}\n"
            )
            return {"answer": answer}
        return {"answer": "No data available."}

    # ── Route: promo ─────────────────────────────────────────────────
    if any(kw in query for kw in ("promo", "promotion", "deal", "discount")):
        if df is not None:
            promo_days = df[df["is_promo_day"] == 1]
            non_promo = df[df["is_promo_day"] == 0]
            answer = (
                f"**Promo Impact**\n\n"
                f"- Promo-day avg: {int(promo_days['cups_sold'].mean()):,} cups\n"
                f"- Non-promo avg: {int(non_promo['cups_sold'].mean()):,} cups\n"
                f"- Uplift: +{int(promo_days['cups_sold'].mean() - non_promo['cups_sold'].mean()):,} cups ({(promo_days['cups_sold'].mean() / non_promo['cups_sold'].mean() - 1) * 100:.1f}%)\n"
                f"- Total promo days: {len(promo_days)}\n"
            )
            return {"answer": answer}
        return {"answer": "No data available."}

    # ── Route: weekend ───────────────────────────────────────────────
    if any(kw in query for kw in ("weekend", "saturday", "sunday", "weekday")):
        if df is not None:
            weekdays = df[df["is_weekend"] == 0]
            weekends = df[df["is_weekend"] == 1]
            answer = (
                f"**Weekday vs Weekend**\n\n"
                f"- Weekday avg: {int(weekdays['cups_sold'].mean()):,} cups\n"
                f"- Weekend avg: {int(weekends['cups_sold'].mean()):,} cups\n"
                f"- Difference: {int(weekdays['cups_sold'].mean() - weekends['cups_sold'].mean()):,} cups\n"
            )
            return {"answer": answer}
        return {"answer": "No data available."}

    # ── Fallback ─────────────────────────────────────────────────────
    return {
        "answer": (
            "I can help with:\n\n"
            "- **Forecast**: Ask about upcoming demand\n"
            "- **Metrics**: Model accuracy & performance\n"
            "- **History**: Past sales trends\n"
            "- **Weather**: Temperature & rain impact\n"
            "- **Price**: Drink pricing analysis\n"
            "- **Promos**: Promotion effectiveness\n"
            "- **Weekends**: Weekday vs weekend patterns\n"
        )
    }


# ── SPA ──────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def spa():
    if SPA_PATH.exists():
        return FileResponse(SPA_PATH, media_type="text/html")
    return HTMLResponse("<h1>Coffee Demand Forecast</h1><p>SPA not found.</p>")
