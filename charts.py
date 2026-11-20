import numpy as np
import matplotlib.pyplot as plt

from simulation import (
    calculate_log_returns,
    estimate_parameters,
    simulate_price_paths,
)


def plot_simulation(paths, title="Monte Carlo simulation — illustrative data"):
    """Create path and final-price charts from a simulation array."""
    days = np.arange(paths.shape[0])
    start_price = paths[0, 0]
    final_prices = paths[-1, :]

    # Calculate percentiles across all paths for each day.
    p5, median, p95 = np.percentile(paths, [5, 50, 95], axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Chart 1: sample paths and daily percentile band.
    sample_count = min(50, paths.shape[1])

    axes[0].plot(
        days, paths[:, :sample_count],
        color="steelblue", alpha=0.18, linewidth=0.8,
    )
    axes[0].fill_between(
        days, p5, p95,
        color="steelblue", alpha=0.2,
        label="Daily 5th–95th percentiles",
    )
    axes[0].plot(
        days, median,
        color="navy", linewidth=2, label="Daily median",
    )
    axes[0].axhline(
        start_price, color="black", linestyle="--",
        label="Starting price",
    )
    axes[0].set_title(f"Sample of {sample_count} simulated paths")
    axes[0].set_xlabel("Future trading day")
    axes[0].set_ylabel("Price (INR)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)

    # Chart 2: final prices from every simulated path.
    axes[1].hist(
        final_prices, bins=35,
        color="steelblue", edgecolor="white",
    )
    axes[1].axvline(
        start_price, color="black", linestyle="--",
        label="Starting price",
    )
    axes[1].axvline(
        median[-1], color="navy", linewidth=2,
        label="Median final price",
    )
    axes[1].set_title(f"Final prices: {paths.shape[1]:,} simulations")
    axes[1].set_xlabel("Final price (INR)")
    axes[1].set_ylabel("Number of paths")
    axes[1].legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()

    return fig


if __name__ == "__main__":
    prices = [100, 102, 101, 103, 102]

    log_returns = calculate_log_returns(prices)
    mean, volatility = estimate_parameters(log_returns)

    paths = simulate_price_paths(
        start_price=prices[-1],
        mean=mean,
        volatility=volatility,
        days=10,
        simulations=1000,
        seed=42,
    )

    figure = plot_simulation(paths)
    plt.show()