import numpy as np


def calculate_log_returns(prices):
    """Prices must be ordered from oldest to newest."""
    prices = np.asarray(prices, dtype=float)

    if prices.ndim != 1:
        raise ValueError("Prices must be a one-dimensional list.")

    if len(prices) < 3:
        raise ValueError("At least 3 prices are needed to estimate volatility.")

    if not np.all(np.isfinite(prices)):
        raise ValueError("Prices must not contain missing or infinite values.")

    if np.any(prices <= 0):
        raise ValueError("All prices must be greater than zero.")

    return np.log(prices[1:] / prices[:-1])


def estimate_parameters(log_returns):
    """Calculate the mean and sample standard deviation."""
    log_returns = np.asarray(log_returns, dtype=float)

    if log_returns.ndim != 1 or log_returns.size < 2:
        raise ValueError("At least 2 log returns are required.")

    if not np.all(np.isfinite(log_returns)):
        raise ValueError("Log returns must be finite numbers.")

    mean = float(np.mean(log_returns))
    volatility = float(np.std(log_returns, ddof=1))

    return mean, volatility


def simulate_price_path(start_price, mean, volatility, days, seed=None):
    """Generate one price path, including the starting price at day 0."""
    if not np.isfinite(start_price) or start_price <= 0:
        raise ValueError("Starting price must be positive and finite.")

    if not np.isfinite(mean):
        raise ValueError("Mean must be finite.")

    if not np.isfinite(volatility) or volatility < 0:
        raise ValueError("Volatility must be non-negative and finite.")

    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("Days must be a positive integer.")

    rng = np.random.default_rng(seed)

    prices = np.empty(days + 1)
    prices[0] = start_price

    for day in range(1, days + 1):
        z = rng.standard_normal()
        daily_log_return = mean + volatility * z
        prices[day] = prices[day - 1] * np.exp(daily_log_return)

    return prices


def simulate_price_paths(
    start_price, mean, volatility, days, simulations, seed=None
):
    """Return an array with rows = days and columns = simulated paths."""
    if not np.isfinite(start_price) or start_price <= 0:
        raise ValueError("Starting price must be positive and finite.")

    if not np.isfinite(mean):
        raise ValueError("Mean must be finite.")

    if not np.isfinite(volatility) or volatility < 0:
        raise ValueError("Volatility must be non-negative and finite.")

    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("Days must be a positive integer.")

    if (
        isinstance(simulations, bool)
        or not isinstance(simulations, int)
        or simulations < 1
    ):
        raise ValueError("Simulations must be a positive integer.")

    rng = np.random.default_rng(seed)

    paths = np.empty((days + 1, simulations))
    paths[0, :] = start_price

    for day in range(1, days + 1):
        z = rng.standard_normal(size=simulations)
        daily_log_returns = mean + volatility * z
        paths[day, :] = paths[day - 1, :] * np.exp(daily_log_returns)

    return paths


if __name__ == "__main__":
    # Small learning example, not real stock data.
    prices = [100, 102, 101, 103, 102]

    log_returns = calculate_log_returns(prices)
    mean, volatility = estimate_parameters(log_returns)

    print("Log returns:", np.round(log_returns, 6))
    print(f"Mean daily log return: {mean:.6f}")
    print(f"Daily log-return volatility: {volatility:.6f}")
    print(f"Latest price: {prices[-1]:.2f}")
    path = simulate_price_path(
        start_price=prices[-1],
        mean=mean,
        volatility=volatility,
        days=10,
        seed=42,
    )

    print("\nOne simulated price path:")

    for day, price in enumerate(path):
        print(f"Day {day:2d}: {price:.2f}")

    total_return = path[-1] / path[0] - 1
    print(f"\nSimulated total return: {total_return:.2%}")

    paths = simulate_price_paths(
        start_price=prices[-1],
        mean=mean,
        volatility=volatility,
        days=10,
        simulations=1000,
        seed=42,
    )

    final_prices = paths[-1, :]

    mean_final = np.mean(final_prices)
    median_final = np.median(final_prices)
    p5, p95 = np.percentile(final_prices, [5, 95])
    probability_of_loss = np.mean(final_prices < prices[-1])

    print("\nMultiple-path simulation:")
    print("Array shape:", paths.shape)
    print(f"Mean final price: {mean_final:.2f}")
    print(f"Median final price: {median_final:.2f}")
    print(f"5th percentile: {p5:.2f}")
    print(f"95th percentile: {p95:.2f}")
    print(f"Probability of finishing below start: {probability_of_loss:.2%}")