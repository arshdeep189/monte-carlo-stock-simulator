import os
from datetime import date, datetime
from pathlib import Path
from urllib.parse import quote

import pandas as pd

import requests
from dotenv import load_dotenv

from simulation import calculate_log_returns, estimate_parameters

import numpy as np
from simulation import calculate_log_returns, estimate_parameters, simulate_price_paths

import matplotlib.pyplot as plt
from charts import plot_simulation

def fetch_daily_candles(instrument_key, from_date, to_date):
    """Fetch daily candles. Dates must use YYYY-MM-DD format."""
    start = date.fromisoformat(from_date)
    end = date.fromisoformat(to_date)

    if start > end:
        raise ValueError("Start date must not be after end date.")

    # Find .env beside this Python file.
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)

    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()

    if not token:
        raise ValueError("UPSTOX_ACCESS_TOKEN is missing from .env.")

    encoded_key = quote(instrument_key, safe="")

    # Upstox expects the END date before the START date in this URL.
    url = (
        "https://api.upstox.com/v3/historical-candle/"
        f"{encoded_key}/days/1/{to_date}/{from_date}"
    )

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }

    try:
        response = requests.get(url, headers=headers, timeout=30)
    except requests.RequestException:
        raise RuntimeError(
            "Could not reach Upstox. Check your internet connection."
        ) from None

    if response.status_code == 401:
        raise RuntimeError(
            "Upstox rejected the token (401). Check its validity and .env."
        )

    if response.status_code != 200:
        raise RuntimeError(
            f"Upstox returned HTTP {response.status_code}."
        )

    try:
        payload = response.json()
    except ValueError:
        raise RuntimeError("Upstox returned an invalid JSON response.") from None

    if payload.get("status") != "success":
        raise RuntimeError("Upstox did not report a successful request.")

    candles = payload.get("data", {}).get("candles", [])

    if not candles:
        raise ValueError("No candles returned for this instrument and period.")

    # Put the candles in chronological order.
    return sorted(
        candles,
        key=lambda candle: datetime.fromisoformat(candle[0]),
    )


def extract_closing_prices(candles):
    """Extract one closing price per trading date, oldest first."""
    closes_by_date = {}

    for candle in candles:
        trading_date = datetime.fromisoformat(candle[0]).date()

        if trading_date in closes_by_date:
            raise ValueError(f"Duplicate candle for {trading_date}.")

        if candle[4] is None:
            raise ValueError(f"Missing closing price for {trading_date}.")

        closes_by_date[trading_date] = float(candle[4])

    return [closes_by_date[day] for day in sorted(closes_by_date)]

INSTRUMENTS = {
    "TCS": "NSE_EQ|INE467B01029",
    "RELIANCE": "NSE_EQ|INE002A01018",
}

def load_csv_history(uploaded_file):
    """Read one stock's daily INR closes and sort them oldest first."""
    frame = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip().str.lower()

    if not {"date", "close"}.issubset(frame.columns):
        raise ValueError("The CSV needs Date and Close columns.")

    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
    closes = pd.to_numeric(frame["close"], errors="coerce")

    if dates.isna().any():
        raise ValueError("Every row needs a valid date in YYYY-MM-DD format.")
    if dates.duplicated().any():
        raise ValueError("The CSV contains duplicate dates. Use one close per day.")
    if closes.isna().any() or not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("Every closing price must be a finite number greater than zero.")
    if len(frame) < 3:
        raise ValueError("Include at least three daily closes to estimate volatility.")

    history = pd.DataFrame({"date": dates, "close": closes}).sort_values("date")
    first_day = history["date"].iloc[0].date().isoformat()
    last_day = history["date"].iloc[-1].date().isoformat()

    return history["close"].tolist(), first_day, last_day


if __name__ == "__main__":
    try:
        symbol = input("Enter NSE symbol (TCS or RELIANCE) [TCS]: ").strip().upper()
        symbol = symbol or "TCS"

        if symbol not in INSTRUMENTS:
            raise ValueError(f"Unknown symbol '{symbol}'. Choose TCS or RELIANCE.")

        from_date = "2024-02-01"
        to_date = "2025-01-31"

        candles = fetch_daily_candles(
            instrument_key=INSTRUMENTS[symbol],
            from_date=from_date,
            to_date=to_date,
        )

        print(f"Successfully fetched {symbol} daily candles.")
        print("Number of candles:", len(candles))
        print("First timestamp:", candles[0][0])
        print("Last timestamp:", candles[-1][0])

        print("\nFirst 5 records:")
        print("Date | Close (INR) | Volume")

        for candle in candles[:5]:
            print(f"{candle[0][:10]} | {candle[4]:.2f} | {candle[5]}")

        prices = extract_closing_prices(candles)
        log_returns = calculate_log_returns(prices)
        mean, volatility = estimate_parameters(log_returns)

        print(f"\n{symbol} | Historical closes from {from_date} to {to_date}")
        # print("\nTCS | January 2025")
        print(f"Daily closes: {len(prices)}")
        print(f"Log returns: {len(log_returns)}")
        print(f"First log return: {log_returns[0]:.6%}")
        print(f"Mean daily log return: {mean:.4%}")
        print(f"Daily volatility: {volatility:.4%}")
        print(f"Closing price on last trading day: INR {prices[-1]:.2f}")
        start_price = prices[-1]
        paths = simulate_price_paths(
            start_price=start_price,
            mean=mean,
            volatility=volatility,
            days=10,
            simulations=10_000,
            seed=42,
        )

        final_prices = paths[-1, :]
        p5, median, p95 = np.percentile(final_prices, [5, 50, 95])
        loss_fraction = np.mean(final_prices < start_price)

        print(f"\n{symbol} | {paths.shape[0] - 1} trading days after {to_date}")
        print(f"Starting price: INR {start_price:,.2f}")
        print(f"Median final price: INR {median:,.2f}")
        print(f"Middle 90% of final prices: INR {p5:,.2f} to INR {p95:,.2f}")
        print(f"Paths finishing below the starting price: {loss_fraction:.2%}")

        plot_simulation(
            paths,
            title=f"{symbol} | {paths.shape[0] - 1} trading days ahead | History: {from_date} to {to_date}",
        )
        plt.show()

    except (ValueError, RuntimeError) as error:
        print(f"Data request failed: {error}")