# Monte Carlo Stock Simulator

[Try the live simulator](https://monte-carlo-simulator-chilli.streamlit.app/)

How often does a simulated stock finish below its starting price? This Python and Streamlit app uses daily closing prices to generate possible price paths for one stock. Explore the built-in example, upload your own INR price history, or configure Upstox locally for TCS and RELIANCE.

![Sample run showing simulated price paths and the distribution of final prices](docs/monte-carlo-demo.jpg)

## Try the sample

Open the demo with the default settings of 10 trading days, 10,000 paths, and random seed 42. All paths start at ₹102.00. The median ending price is ₹107.12, yet 1,754 paths finish below the starting price. The middle 90% of ending prices span ₹98.22 to ₹116.95.

The left chart shows 50 example paths and the daily 5th–95th percentile band. The histogram on the right uses all 10,000 ending prices. Change the horizon to 30 or 60 trading days to explore how the range changes. Download the summary as a CSV to keep the inputs and results together.

## Use your own data

Choose **Upload CSV** and provide daily closes for a single stock in INR with the columns shown below. The loader needs at least three valid prices.

```csv
date,close
2025-01-06,100
2025-01-07,102
2025-01-08,101
2025-01-09,103
2025-01-10,102
```

## How the simulation works

The model computes daily log returns from consecutive prices and estimates their mean and sample standard deviation. Starting at the latest close, it draws an independent normally distributed log return for each path on each trading day and compounds it into the price. A fixed seed reproduces the same run for the same inputs.

The model holds average return and volatility constant over the simulation. The five illustrative closes in the demo supply just four returns, so its percentages describe that example. Market volatility can change and extreme moves can occur more frequently than the model assumes.

## Run locally

From the repository root on Windows with Python 3.13 installed, run these commands in PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_simulation.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Sample data and CSV upload work without credentials. To use the Upstox option locally, set `UPSTOX_ACCESS_TOKEN` in your local environment before launching the app.
