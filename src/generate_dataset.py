"""
generate_dataset.py
====================
Synthesise a realistic *daily* specialty-coffee-shop demand dataset.

Grain  : one row per calendar day
Span   : 2023-01-01 → 2025-12-31  (1 096 days / 3 years)
Target : cups_sold — total cups / drinks sold per day

Regressors (exogenous features)
-------------------------------
1.  avg_temperature_f      — daily average temperature (°F)
2.  precipitation_in       — daily precipitation (inches)
3.  is_weekend             — 1 if Saturday or Sunday
4.  is_holiday             — 1 if US public holiday
5.  avg_drink_price_usd    — weighted-average selling price per drink ($)
6.  is_promo_day           — 1 if special promotion is running
7.  day_of_week_sin        — cyclical day-of-week encoding (sin)
8.  day_of_week_cos        — cyclical day-of-week encoding (cos)

Usage
-----
    python -m src.generate_dataset          # writes data/coffee_demand.csv
    python -m src.generate_dataset --rows   # prints row count to stdout
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = "2023-01-01"
END = "2025-12-31"
OUT_PATH = Path("data/coffee_demand.csv")

# US public holidays (month, day) — static dates; moveable ones approximated
_US_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),    # New Year's Day
    (1, 15),   # MLK Day (approx)
    (2, 19),   # Presidents' Day (approx)
    (5, 27),   # Memorial Day (approx)
    (6, 19),   # Juneteenth
    (7, 4),    # Independence Day
    (9, 2),    # Labor Day (approx)
    (10, 14),  # Columbus Day (approx)
    (11, 11),  # Veterans Day
    (11, 28),  # Thanksgiving (approx)
    (12, 25),  # Christmas
}

# Promo days: first Monday of each month + seasonal specials
_PROMO_DOW = 0  # Monday


def _seasonal_temperature(day_of_year: int, year: int) -> float:
    """
    Realistic US-average daily temperature (°F) using a sinusoidal model.
    Peak in late July (~day 200), trough in mid-January (~day 15).
    """
    phase = 2 * math.pi * (day_of_year - 30) / 365
    base = 55.0 + 25.0 * math.sin(phase)  # range ~30–80 °F
    # slight year-over-year warming
    base += (year - 2023) * 0.3
    return base


def generate(
    start: str = START,
    end: str = END,
    seed: int = SEED,
    out_path: str | Path = OUT_PATH,
) -> pd.DataFrame:
    """Generate the full synthetic dataset and write to CSV."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)

    # ── Temperature ──────────────────────────────────────────────────
    temperature = np.array([
        _seasonal_temperature(d.day_of_year, d.year) + rng.normal(0, 6)
        for d in dates
    ]).round(1)
    temperature = np.clip(temperature, 5, 105)

    # ── Precipitation (inches) ───────────────────────────────────────
    # ~30 % of days have rain; amount follows an exponential distribution
    rain_mask = rng.random(n) < 0.30
    precip = np.zeros(n)
    precip[rain_mask] = rng.exponential(0.25, rain_mask.sum())
    precip = np.clip(precip, 0, 3.5).round(2)

    # ── Weekend flag ─────────────────────────────────────────────────
    is_weekend = np.array([1 if d.weekday() >= 5 else 0 for d in dates])

    # ── Holiday flag ─────────────────────────────────────────────────
    is_holiday = np.array([
        1 if (d.month, d.day) in _US_HOLIDAYS else 0 for d in dates
    ])

    # ── Average drink price ($) ──────────────────────────────────────
    # slow inflation + slight randomness
    price_trend = np.linspace(5.25, 6.10, n)
    avg_drink_price = price_trend + rng.normal(0, 0.12, n)
    avg_drink_price = np.clip(avg_drink_price, 4.50, 7.00).round(2)

    # ── Promo flag ───────────────────────────────────────────────────
    # first Monday of month + pumpkin-spice Sep-Nov + iced-drink Jun-Aug promos
    is_promo = np.zeros(n, dtype=int)
    for i, d in enumerate(dates):
        # first Monday of each month
        if d.weekday() == _PROMO_DOW and d.day <= 7:
            is_promo[i] = 1
        # seasonal promo weeks
        if d.month in (6, 7, 8) and d.day <= 7:  # iced drink launch
            is_promo[i] = 1
        if d.month in (9, 10, 11) and d.day <= 5:  # pumpkin spice launch
            is_promo[i] = 1
        # Black Friday / Cyber Monday week
        if d.month == 11 and 25 <= d.day <= 30:
            is_promo[i] = 1

    # ── Target: cups_sold ────────────────────────────────────────────
    base_demand = 420  # daily baseline cups
    cups = np.zeros(n)

    for i, d in enumerate(dates):
        demand = base_demand

        # ── Day-of-week pattern (weekday mornings drive demand) ──────
        dow = d.weekday()
        dow_effect = {0: 1.08, 1: 1.05, 2: 1.03, 3: 1.02, 4: 1.10,  # Mon-Fri
                      5: 0.82, 6: 0.72}  # Sat, Sun lower
        demand *= dow_effect.get(dow, 1.0)

        # ── Seasonal: cold weather → more hot drinks ─────────────────
        temp = temperature[i]
        if temp < 40:
            demand *= 1.15  # cold → hot coffee boost
        elif temp > 85:
            demand *= 1.08  # hot → iced drink boost
        elif 60 <= temp <= 75:
            demand *= 0.95  # mild → slight dip (people outdoor / less urgency)

        # ── Precipitation: rain drives coffee sales UP ───────────────
        if precip[i] > 0.5:
            demand *= 1.12
        elif precip[i] > 0.1:
            demand *= 1.05

        # ── Price elasticity (negative) ──────────────────────────────
        demand -= (avg_drink_price[i] - 5.65) * 30  # ~30 cups per $1 above mean

        # ── Promo boost ──────────────────────────────────────────────
        if is_promo[i]:
            demand += 65

        # ── Holiday effect ───────────────────────────────────────────
        if is_holiday[i]:
            if d.month == 12 and d.day == 25:
                demand *= 0.30  # Christmas — mostly closed
            elif d.month == 7 and d.day == 4:
                demand *= 0.45  # July 4th — low traffic
            elif d.month == 11 and d.day == 28:
                demand *= 0.50  # Thanksgiving
            else:
                demand *= 0.85  # other holidays — reduced but open

        # ── Long-term growth trend ───────────────────────────────────
        days_since_start = (d - dates[0]).days
        demand += days_since_start * 0.04  # ~0.04 cups/day growth

        # ── Year-over-year new-store / brand-growth effect ───────────
        demand += (d.year - 2023) * 12

        # ── Noise ────────────────────────────────────────────────────
        demand += rng.normal(0, 18)
        cups[i] = max(int(round(demand)), 50)

    df = pd.DataFrame({
        "ds": dates,
        "cups_sold": cups.astype(int),
        "avg_temperature_f": temperature,
        "precipitation_in": precip,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "avg_drink_price_usd": avg_drink_price,
        "is_promo_day": is_promo,
    })

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"✓ Wrote {len(df)} rows → {out}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", action="store_true", help="Print row count only")
    args = parser.parse_args()
    df = generate()
    if args.rows:
        print(len(df))
