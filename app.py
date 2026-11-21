import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from io import BytesIO

from datetime import date, datetime, timedelta, timezone
from dateutil.relativedelta import relativedelta

from charts import plot_simulation
from data import INSTRUMENTS, extract_closing_prices, fetch_daily_candles,load_csv_history
from simulation import calculate_log_returns, estimate_parameters, simulate_price_paths

import pandas as pd
@st.cache_data(ttl=3600, show_spinner="Loading daily prices from Upstox...")
def load_history(instrument_key, from_date, to_date):
    candles = fetch_daily_candles(instrument_key, from_date, to_date)
    prices = extract_closing_prices(candles)
    return prices, candles[0][0][:10], candles[-1][0][:10]


st.set_page_config(page_title="Monte Carlo Stock Simulator", layout="wide")
st.title("Monte Carlo Stock Simulator")

source = st.sidebar.radio(
    "Price data source",
    ["Sample data", "Upstox", "Upload CSV"],
)
days = st.sidebar.selectbox("Future trading days", [10, 30, 60])
simulations = st.sidebar.selectbox("Number of paths", [1_000, 5_000, 10_000], index=2)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    value=42,
    step=1,
    help="Use the same seed and inputs to reproduce a run.",
)

try:
    if source == "Upstox":
        symbol = st.sidebar.selectbox("NSE stock", ["TCS", "RELIANCE"])

        lookback_options = {"1 month": 1, "1 year": 12}
        lookback = st.sidebar.selectbox(
            "Historical lookback", options=list(lookback_options), index=1
        )

        ist = timezone(timedelta(hours=5, minutes=30))
        yesterday = datetime.now(ist).date() - timedelta(days=1)
        as_of = st.sidebar.date_input(
            "Use prices through",
            value=date(2025, 1, 31),
            max_value=yesterday,
        )

        months = lookback_options[lookback]
        start = as_of - relativedelta(months=months) + timedelta(days=1)
        prices, first_day, last_day = load_history(
            INSTRUMENTS[symbol], start.isoformat(), as_of.isoformat()
        )
    elif source == "Sample data":
        symbol = "Sample stock"
        sample_csv = BytesIO(
            b"date,close\n"
            b"2025-01-06,100\n"
            b"2025-01-07,102\n"
            b"2025-01-08,101\n"
            b"2025-01-09,103\n"
            b"2025-01-10,102\n"
        )
        prices, first_day, last_day = load_csv_history(sample_csv)
        st.caption("Demo using five illustrative daily closing prices.")
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload daily closes for one stock (INR)", type=["csv"]
        )
        if uploaded_file is None:
            st.info("Upload a CSV with date and close columns to run the simulation.")
            st.stop()

        symbol = uploaded_file.name.rsplit(".", 1)[0]
        prices, first_day, last_day = load_csv_history(uploaded_file)

    log_returns = calculate_log_returns(prices)
    mean, volatility = estimate_parameters(log_returns)

except (ValueError, RuntimeError) as error:
    st.error(str(error))
    st.stop()

start_price = prices[-1]
paths = simulate_price_paths(start_price, mean, volatility, days, simulations, seed=seed)
final_prices = paths[-1]
p5, median, p95 = np.percentile(final_prices, [5, 50, 95])
loss_fraction = np.mean(final_prices < start_price)

st.subheader(f"{symbol} · {days} trading days from {last_day}")
st.caption(f"Based on {len(prices)} daily closes from {first_day} to {last_day}.")

left, middle, right = st.columns(3)
left.metric("Starting price", f"₹{start_price:,.2f}")
middle.metric("Median final price", f"₹{median:,.2f}")
right.metric("Paths finishing below start", f"{loss_fraction:.2%}")

st.write(f"Middle 90% of simulated final prices: **₹{p5:,.2f} to ₹{p95:,.2f}**")

fig = plot_simulation(paths, title=f"{symbol} | {simulations:,} paths over {days} trading days")
st.pyplot(fig)
plt.close(fig)

summary = pd.DataFrame([{
    "stock": symbol,
    "data_source": source,
    "history_start": first_day,
    "history_end": last_day,
    "daily_closes": len(prices),
    "future_trading_days": days,
    "simulated_paths": simulations,
    "random_seed": seed,
    "starting_price_inr": round(float(start_price), 2),
    "median_final_price_inr": round(float(median), 2),
    "p5_final_price_inr": round(float(p5), 2),
    "p95_final_price_inr": round(float(p95), 2),
    "paths_below_start_pct": round(float(loss_fraction) * 100, 2),
}])

st.download_button(
    label="Download simulation summary",
    data=summary.to_csv(index=False).encode("utf-8"),
    file_name=f"{symbol}_{last_day}_{days}d_{simulations}paths_summary.csv",
    mime="text/csv",
)