import numpy as np

from simulation import simulate_price_paths


# 1. Correct dimensions and starting prices
paths = simulate_price_paths(
    start_price=100,
    mean=0.001,
    volatility=0.02,
    days=10,
    simulations=1000,
    seed=42,
)

assert paths.shape == (11, 1000)
assert np.all(paths[0, :] == 100)
assert np.all(np.isfinite(paths))
assert np.all(paths > 0)

print("PASS: dimensions, starting prices, and valid positive prices")


# 2. Same seed and inputs reproduce the same paths
repeated_paths = simulate_price_paths(
    start_price=100,
    mean=0.001,
    volatility=0.02,
    days=10,
    simulations=1000,
    seed=42,
)

np.testing.assert_array_equal(paths, repeated_paths)

print("PASS: reproducibility")


# 3. With zero volatility, every path follows deterministic growth
deterministic_paths = simulate_price_paths(
    start_price=100,
    mean=0.001,
    volatility=0,
    days=10,
    simulations=5,
    seed=42,
)

expected_prices = 100 * np.exp(0.001 * np.arange(11))

np.testing.assert_allclose(
    deterministic_paths,
    np.repeat(expected_prices[:, None], 5, axis=1),
    rtol=1e-12,
    atol=1e-12,
)

print("PASS: zero-volatility growth")
print("\nAll initial checks passed.")