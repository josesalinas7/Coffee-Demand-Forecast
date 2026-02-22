"""
features.py
============
Feature engineering & Prophet configuration for the daily
specialty-coffee-shop demand model.

Regressors (all additive)
-------------------------
1.  avg_temperature_f      — daily average temperature (°F)
2.  precipitation_in       — daily precipitation (inches)
3.  is_weekend             — binary: Saturday / Sunday
4.  is_holiday             — binary: US public holidays
5.  avg_drink_price_usd    — weighted-average selling price per drink ($)
6.  is_promo_day           — binary: promotional day
7.  day_of_week_sin        — cyclical day-of-week encoding (sin)
8.  day_of_week_cos        — cyclical day-of-week encoding (cos)

Holidays
--------
US public holidays affecting coffee-shop traffic:
  - New Year's, MLK Day, Presidents' Day, Memorial Day, Juneteenth,
    Independence Day, Labor Day, Columbus Day, Veterans Day,
    Thanksgiving, Christmas

Prophet Hyper-parameters
------------------------
  growth             = "linear"
  yearly_seasonality  = True (Fourier order 10)
  weekly_seasonality  = True (Fourier order 4)
  daily_seasonality   = False  (one-row-per-day grain)
  changepoint_prior   = 0.08   (flexible for daily volatility)
  seasonality_prior   = 6.0
  holidays_prior      = 10.0
  interval_width      = 0.95
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from prophet import Prophet

# ── Regressor list ───────────────────────────────────────────────────
REGRESSORS: list[str] = [
    "avg_temperature_f",
    "precipitation_in",
    "is_weekend",
    "is_holiday",
    "avg_drink_price_usd",
    "is_promo_day",
    "day_of_week_sin",
    "day_of_week_cos",
]

# ── US holidays relevant to coffee-shop traffic ─────────────────────
_RAW_HOLIDAYS: dict[str, list[str]] = {
    "New Year's Day":    ["01-01"],
    "MLK Day":           ["01-15", "01-16", "01-17", "01-20", "01-21"],
    "Presidents' Day":   ["02-17", "02-18", "02-19", "02-20", "02-15"],
    "Memorial Day":      ["05-25", "05-26", "05-27", "05-28", "05-29", "05-30"],
    "Juneteenth":        ["06-19"],
    "Independence Day":  ["07-04"],
    "Labor Day":         ["09-01", "09-02", "09-03", "09-04", "09-05", "09-06", "09-07"],
    "Columbus Day":      ["10-08", "10-09", "10-10", "10-12", "10-13", "10-14"],
    "Veterans Day":      ["11-11"],
    "Thanksgiving":      ["11-22", "11-23", "11-24", "11-25", "11-26", "11-27", "11-28"],
    "Black Friday":      ["11-23", "11-24", "11-25", "11-26", "11-27", "11-28", "11-29"],
    "Christmas":         ["12-25"],
}


def _expand_holidays(start_year: int = 2022, end_year: int = 2027) -> pd.DataFrame:
    """Build a Prophet-compatible holidays DataFrame."""
    rows: list[dict] = []
    for name, md_list in _RAW_HOLIDAYS.items():
        for year in range(start_year, end_year + 1):
            for md in md_list:
                try:
                    ds = pd.Timestamp(f"{year}-{md}")
                    rows.append({"holiday": name, "ds": ds, "lower_window": 0, "upper_window": 1})
                except ValueError:
                    continue
    return pd.DataFrame(rows).drop_duplicates(subset=["holiday", "ds"])


def add_cyclic_day_of_week(df: pd.DataFrame) -> pd.DataFrame:
    """Add sin / cos day-of-week encoding columns."""
    dow = pd.to_datetime(df["ds"]).dt.dayofweek  # 0=Mon … 6=Sun
    df["day_of_week_sin"] = np.sin(2 * math.pi * dow / 7).round(6)
    df["day_of_week_cos"] = np.cos(2 * math.pi * dow / 7).round(6)
    return df


def configure_prophet() -> "Prophet":
    """
    Return a fully-configured Prophet instance for daily coffee demand.
    Must call prophet.fit(df) separately.
    """
    from prophet import Prophet

    holidays_df = _expand_holidays()

    m = Prophet(
        growth="linear",
        yearly_seasonality=10,      # Fourier order (daily grain = richer harmonics)
        weekly_seasonality=4,       # Fourier order for day-of-week pattern
        daily_seasonality=False,
        changepoint_prior_scale=0.08,
        seasonality_prior_scale=6.0,
        holidays_prior_scale=10.0,
        holidays=holidays_df,
        interval_width=0.95,
    )

    for reg in REGRESSORS:
        m.add_regressor(reg, mode="additive")

    return m


def build_future_features(
    df: pd.DataFrame,
    future: pd.DataFrame,
) -> pd.DataFrame:
    """
    Populate regressor columns in ``future`` DataFrame.

    Known dates → use historical values.
    Future dates → impute with trailing-30-day medians & pattern rules.
    """
    future = future.copy()
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    future["ds"] = pd.to_datetime(future["ds"])

    merged = future.merge(
        df.drop(columns=["cups_sold"], errors="ignore"), on="ds", how="left",
    )

    # Trailing 30-day stats for imputation
    tail = df.tail(30)
    defaults: dict[str, float] = {}
    for col in REGRESSORS:
        if col in ("day_of_week_sin", "day_of_week_cos"):
            continue
        if col in ("is_weekend", "is_holiday", "is_promo_day"):
            defaults[col] = 0  # filled per-row below
        elif col in tail.columns:
            defaults[col] = float(tail[col].median())
        else:
            defaults[col] = 0.0

    # Per-row imputation for binary / pattern-based features
    for idx in merged.index:
        if pd.isna(merged.loc[idx, "avg_temperature_f"]):
            d = merged.loc[idx, "ds"]

            # Temperature: seasonal sinusoidal estimate
            phase = 2 * math.pi * (d.day_of_year - 30) / 365
            merged.loc[idx, "avg_temperature_f"] = round(55.0 + 25.0 * math.sin(phase), 1)

            # Precipitation: use trailing median
            merged.loc[idx, "precipitation_in"] = defaults.get("precipitation_in", 0.08)

            # Weekend
            merged.loc[idx, "is_weekend"] = 1 if d.weekday() >= 5 else 0

            # Holiday: quick check
            _HOLIDAYS = {(1, 1), (1, 15), (2, 19), (5, 27), (6, 19), (7, 4),
                         (9, 2), (10, 14), (11, 11), (11, 28), (12, 25)}
            merged.loc[idx, "is_holiday"] = 1 if (d.month, d.day) in _HOLIDAYS else 0

            # Price: trailing median
            merged.loc[idx, "avg_drink_price_usd"] = defaults.get("avg_drink_price_usd", 5.85)

            # Promo: first Monday of month + seasonal launch weeks
            is_promo = 0
            if d.weekday() == 0 and d.day <= 7:
                is_promo = 1
            if d.month in (6, 7, 8) and d.day <= 7:
                is_promo = 1
            if d.month in (9, 10, 11) and d.day <= 5:
                is_promo = 1
            if d.month == 11 and 25 <= d.day <= 30:
                is_promo = 1
            merged.loc[idx, "is_promo_day"] = is_promo

    # Fill any remaining NaNs
    for col in REGRESSORS:
        if col in ("day_of_week_sin", "day_of_week_cos"):
            continue
        merged[col] = merged[col].fillna(defaults.get(col, 0))

    merged = add_cyclic_day_of_week(merged)
    return merged
