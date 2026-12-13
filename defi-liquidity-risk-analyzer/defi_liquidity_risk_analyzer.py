import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.optimize import minimize

pd.set_option("display.max_columns", None)

#Project parameter configuration

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

NUM_SNAPSHOTS = 365
INITIAL_CAPITAL = 10_000

CONFIDENCE_LEVEL = 0.95
NUM_SIMULATIONS = 100_000
SIMULATION_DAYS = 365

SWAP_FEE = 0.003
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)
print("Project configuration loaded.")

#Load historical ETH prices

market_data = pd.read_csv(
    DATA_DIR / "market_data.csv"
)

market_data["timestamp"] = pd.to_datetime(
    market_data["timestamp"],
    utc=True
)

market_data = (
    market_data.sort_values("timestamp")
    .reset_index(drop=True)
)

assert len(market_data) == 731

eth_prices = market_data.copy()

print("Total records:", len(eth_prices))

print(eth_prices.head())

#Market data profile

eth_prices.info()

print("\nMissing values:")
print(eth_prices.isnull().sum())

print(
    "\nDuplicate timestamps:",
    eth_prices["timestamp"].duplicated().sum()
)

print("\nStarting date:", eth_prices["timestamp"].min())
print("Ending date:", eth_prices["timestamp"].max())

print("\nTime intervals:")
print(
    eth_prices["timestamp"]
    .diff()
    .value_counts()
)

#Calculate historical returns

eth_prices["daily_return"] = (
    eth_prices["close"].pct_change()
)

eth_prices["log_return"] = np.log(
    eth_prices["close"] /
    eth_prices["close"].shift(1)
)

print(eth_prices.head())

#Visualize historical prices

plt.figure(figsize=(14, 5))

plt.plot(
    eth_prices["timestamp"],
    eth_prices["close"],
    color = "darkgreen"
)

plt.title("Historical Ethereum Prices")
plt.xlabel("Date")
plt.ylabel("ETH Price (USD)")
plt.grid(alpha = 0.3)

plt.show()

#Calculate preliminary statistics

daily_returns = eth_prices["log_return"].dropna()

annualized_volatility = (
    daily_returns.std() * np.sqrt(365)
)

print("Average daily log return:", daily_returns.mean())

print(
    "Annualized volatility:",
    f"{annualized_volatility:.2%}"
)

print("Return skewness:", daily_returns.skew())
print("Excess kurtosis:", daily_returns.kurt())
print(daily_returns.describe())

#Load historical pool snapshots

liquidity_data = pd.read_csv(
    DATA_DIR / "liquidity_data.csv"
)

liquidity_data["timestamp"] = pd.to_datetime(
    liquidity_data["timestamp"],
    utc=True
)

liquidity_data = (
    liquidity_data.sort_values("block_number")
    .reset_index(drop=True)
)

pool_history = liquidity_data.copy()

pool_history["eth_price_usdc"] = (
    pool_history["usdc_reserve"] /
    pool_history["weth_reserve"]
)

print("Total snapshots:", len(pool_history))

#Validate extracted data

print("Dataset dimensions:", pool_history.shape)

print("\nMissing values:")
print(pool_history.isnull().sum())

print(
    "\nDuplicate blocks:",
    pool_history["block_number"].duplicated().sum()
)

print("\nStarting date:", pool_history["timestamp"].min())
print("Ending date:", pool_history["timestamp"].max())

assert len(pool_history) == NUM_SNAPSHOTS

assert not pool_history["block_number"].duplicated().any()

assert pool_history["timestamp"].is_monotonic_increasing

assert (
    pool_history[
        ["usdc_reserve", "weth_reserve", "lp_supply"]
    ] > 0
).all().all()

print("\nData validation passed.")

#Liquidity pool metrics

pool_history["pool_value_usdc"] = (
    pool_history["usdc_reserve"] +
    pool_history["weth_reserve"] *
    pool_history["eth_price_usdc"]
)

pool_history["lp_token_value"] = (
    pool_history["pool_value_usdc"] /
    pool_history["lp_supply"]
)

print(
    pool_history[
    [
        "timestamp",
        "eth_price_usdc",
        "pool_value_usdc",
        "lp_token_value"
    ]
].head()
)

#Visualize pool liquidity

plt.figure(figsize=(14, 5))

plt.plot(
    pool_history["timestamp"],
    pool_history["pool_value_usdc"] / 1_000_000,
    color = "seagreen"
)

plt.title("Historical Uniswap V2 Pool Liquidity")
plt.xlabel("Date")
plt.ylabel("Pool Value (Million USDC)")
plt.grid(alpha = 0.3)
plt.show()

plt.figure(figsize=(14, 5))

plt.plot(
    pool_history["timestamp"],
    pool_history["lp_supply"]
)

plt.title("Historical LP Token Supply")
plt.xlabel("Date")
plt.ylabel("LP Token Supply")
plt.grid(alpha=0.3)
plt.show()

#Generate statistical summary

print(
    pool_history[
    [
        "usdc_reserve",
        "weth_reserve",
        "eth_price_usdc",
        "pool_value_usdc",
        "lp_token_value"
    ]
].describe().T
)

def impermanent_loss(price_ratio):

  price_ratio = np.asarray(
      price_ratio,
      dtype=float
  )

  if (
      np.any(~np.isfinite(price_ratio))
      or np.any(price_ratio <= 0)
  ):
      raise ValueError(
          "Price ratio must be finite and positive."
      )

  return (
      2 * np.sqrt(price_ratio) /
      (1 + price_ratio)
  ) - 1

for ratio in [1, 2, 0.5, 3]:

    print(
        ratio,
        f"{impermanent_loss(ratio):.2%}"
    )

#Visualize impermanent loss

price_ratios = np.linspace(0.1, 4, 500)

losses = impermanent_loss(price_ratios)

plt.figure(figsize = (12, 5))

plt.plot(
    (price_ratios - 1) * 100,
    losses * 100,
    color = "blue"
)

plt.axhline(
    0,
    color="black",
    linestyle = '--'
)

plt.title("Uniswap V2 Impermanent Loss")
plt.xlabel("ETH Price Change (%)")
plt.ylabel("Impermanent Loss (%)")
plt.grid(alpha = 0.3)
plt.savefig(
    FIGURES_DIR / "impermanent_loss.png",
    dpi=100,
    bbox_inches="tight"
)
plt.show()

#Calculate historical pool valuations

liquidity_data["spot_price"] = (
    liquidity_data["usdc_reserve"] /
    liquidity_data['weth_reserve']
)

liquidity_data["pool_value"] = (
    liquidity_data["usdc_reserve"] +
    liquidity_data["weth_reserve"] *
    liquidity_data["spot_price"]
)

liquidity_data["lp_token_price"] = (
    liquidity_data["pool_value"] /
    liquidity_data["lp_supply"]
)

liquidity_data["invariant"] = (
    liquidity_data["usdc_reserve"] *
    liquidity_data["weth_reserve"]
)

print(liquidity_data.head())

#Calculate investment performance

initial_price = (
    liquidity_data["spot_price"].iloc[0]
)

initial_lp_price = (
    liquidity_data["lp_token_price"].iloc[0]
)

lp_tokens_owned = (
    INITIAL_CAPITAL / initial_lp_price
)

weth_owned = (
    INITIAL_CAPITAL / 2
) / initial_price

usdc_owned = INITIAL_CAPITAL / 2

liquidity_data["price_ratio"] = (
    liquidity_data["spot_price"] /
    initial_price
)

liquidity_data["lp_portfolio"] = (
    lp_tokens_owned *
    liquidity_data["lp_token_price"]
)

liquidity_data["hold_portfolio"] = (
    usdc_owned +
    weth_owned * liquidity_data["spot_price"]
)

liquidity_data["fee_free_portfolio"] = (
    INITIAL_CAPITAL *
    np.sqrt(liquidity_data["price_ratio"])
)

liquidity_data["impermanent_loss"] = (
    impermanent_loss(
        liquidity_data["price_ratio"]
    )
)

liquidity_data["lp_excess_return"] = (
    liquidity_data["lp_portfolio"] /
    liquidity_data["hold_portfolio"]
) - 1

print(
    liquidity_data[
    [
        "timestamp",
        "lp_portfolio",
        "hold_portfolio",
        "fee_free_portfolio"
    ]
].tail()
)

#Visualize historical investment performance

plt.figure(figsize = (14, 6))

for column, label in [
    ("lp_portfolio", "Actual LP (gross)"),
    ("hold_portfolio", "Buy and Hold"),
    ("fee_free_portfolio", "Fee-Free AMM")
]:

    plt.plot(
        liquidity_data["timestamp"],
        liquidity_data[column],
        label = label
    )

plt.title(
    "Historical Liquidity Provider Performance"
)

plt.xlabel("Date")
plt.ylabel("Portfolio Value (USDC)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    FIGURES_DIR / "historical_performance.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

#Calculate historical performance metrics

def performance_metrics(values, timestamps):

    values = pd.Series(
        values,
        dtype=float
    ).reset_index(drop=True)

    timestamps = pd.Series(
        pd.to_datetime(timestamps, utc=True)
    ).reset_index(drop=True)

    if len(values) != len(timestamps) or len(values) < 3:
        raise ValueError(
            "At least three aligned observations required."
        )

    if (
        not np.isfinite(values).all()
        or not values.gt(0).all()
    ):
        raise ValueError(
            "Portfolio values must be finite and positive."
        )

    if (
        not timestamps.is_monotonic_increasing
        or timestamps.duplicated().any()
    ):
        raise ValueError(
            "Timestamps must be strictly increasing."
        )

    returns = values.pct_change().dropna()

    elapsed_days = (
        timestamps.iloc[-1] -
        timestamps.iloc[0]
    ).total_seconds() / 86400

    periods_per_year = (
        len(returns) / elapsed_days
    ) * 365

    volatility = (
        returns.std() *
        np.sqrt(periods_per_year)
    )

    sharpe = (
        returns.mean() /
        returns.std() *
        np.sqrt(periods_per_year)
        if returns.std() > 0
        else np.nan
    )

    return {
        "Final Value": values.iloc[-1],

        "Total Return": (
            values.iloc[-1] / values.iloc[0]
        ) - 1,

        "Annualized Volatility": volatility,

        "Sharpe Ratio": sharpe,

        "Maximum Drawdown": (
            values / values.cummax() - 1
        ).min()
    }


historical_metrics = pd.DataFrame({

    "Liquidity Provision": performance_metrics(
        liquidity_data["lp_portfolio"],
        liquidity_data["timestamp"]
    ),

    "Buy and Hold": performance_metrics(
        liquidity_data["hold_portfolio"],
        liquidity_data["timestamp"]
    ),

    "Fee-Free AMM": performance_metrics(
        liquidity_data["fee_free_portfolio"],
        liquidity_data["timestamp"]
    )

}).T

print(historical_metrics.round(4))

#Monte Carlo Simulation
#Implement Brownian Motion to simulate 100,000 possible future Ethereum price trajectories

as_of_date = (
    liquidity_data["timestamp"].iloc[-1]
)

calibration_data = market_data[
    market_data["timestamp"] <
    as_of_date.floor("D")
].copy()

log_returns = np.log(
    calibration_data["close"] /
    calibration_data["close"].shift(1)
).dropna()

annual_log_drift = (
    log_returns.mean() * 365
)

annual_volatility = (
    log_returns.std() * np.sqrt(365)
)

liquidity_data["growth_factor"] = (
    liquidity_data["lp_portfolio"] /
    liquidity_data["fee_free_portfolio"]
)

elapsed_days = (
    liquidity_data["timestamp"].iloc[-1] -
    liquidity_data["timestamp"].iloc[0]
).total_seconds() / 86400

annual_lp_growth = (
    np.log(
        liquidity_data["growth_factor"].iloc[-1]
    ) / elapsed_days
) * 365

print("Calibration date:", as_of_date)

print(
    "Historical annual log drift:",
    f"{annual_log_drift:.2%}"
)

print(
    "Annual volatility:",
    f"{annual_volatility:.2%}"
)

print(
    "Annualized LP growth estimate:",
    f"{annual_lp_growth:.2%}"
)

def simulate_prices(
    initial_price,
    annual_log_drift,
    annual_volatility,
    days,
    num_simulations,
    seed = 42):

  if(
      initial_price <= 0
      or annual_volatility < 0
      or days < 1
      or num_simulations < 1
  ):
      raise ValueError(
          "Invalid simulation parameters."
      )

  rng = np.random.default_rng(seed)

  dt = 1 / 365

  shocks = rng.standard_normal(
        (days, num_simulations)
    )

  log_increments = (
        annual_log_drift * dt +
        annual_volatility *
        np.sqrt(dt) * shocks
    )

  cumulative_returns = np.cumsum(
        log_increments,
        axis=0
    )

  prices = initial_price * np.exp(
        cumulative_returns
    )

  initial_row = np.full(
        (1, num_simulations),
        initial_price
    )

  return np.vstack(
        [initial_row, prices]
    )


simulation_start_price = (
    liquidity_data["spot_price"].iloc[-1]
)

simulated_prices = simulate_prices(
    initial_price=simulation_start_price,
    annual_log_drift=0.0,
    annual_volatility=annual_volatility,
    days=SIMULATION_DAYS,
    num_simulations=NUM_SIMULATIONS,
    seed=RANDOM_SEED
)

print(
    "Simulation dimensions:",
    simulated_prices.shape
)

#Visualize simulated Ethereum prices

plt.style.use("dark_background")
plt.figure(figsize = (14, 6))

plt.plot(
    simulated_prices[:, :1000],
    linewidth = 0.2,
    alpha = 0.2
)

median_price = np.median(
    simulated_prices,
    axis=1
)

plt.plot(
    median_price,
    color="crimson",
    linewidth=2,
    label="Median Price"
)

plt.title(
    "Monte Carlo Simulation of Ethereum Prices"
)

plt.xlabel("Simulation Day")
plt.ylabel("ETH Price (USDC)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    FIGURES_DIR / "monte_carlo_simulation.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

#Simulate investment outcomes

GAS_COST_ENTRY = 1.0
GAS_COST_EXIT = 1.0

terminal_prices = simulated_prices[-1]

terminal_ratios = (
    terminal_prices /
    simulation_start_price
)

simulated_hold = (
    INITIAL_CAPITAL / 2 *
    (1 + terminal_ratios)
)

simulated_lp_no_growth = (
    INITIAL_CAPITAL - GAS_COST_ENTRY
) * np.sqrt(terminal_ratios) - GAS_COST_EXIT

simulated_lp = (
    INITIAL_CAPITAL - GAS_COST_ENTRY
) * np.sqrt(terminal_ratios) * np.exp(
    annual_lp_growth *
    SIMULATION_DAYS / 365
) - GAS_COST_EXIT

simulated_il = impermanent_loss(
    terminal_ratios
)

simulation_results = pd.DataFrame({

    "terminal_eth_price": terminal_prices,

    "lp_value": simulated_lp,

    "hold_value": simulated_hold,

    "lp_no_growth": simulated_lp_no_growth,

    "impermanent_loss": simulated_il

})

print(simulation_results.head())

#Value at risk and expected shortfall

def calculate_risk_metrics(
    terminal_values,
    initial_capital,
    confidence=0.95
):

    terminal_values = np.asarray(
        terminal_values,
        dtype=float
    )

    if (
        terminal_values.ndim != 1
        or len(terminal_values) < 2
        or not np.isfinite(terminal_values).all()
    ):
        raise ValueError(
            "Provide at least two finite outcomes."
        )

    if (
        initial_capital <= 0
        or not 0 < confidence < 1
    ):
        raise ValueError(
            "Invalid capital or confidence."
        )

    returns = (
        terminal_values / initial_capital
    ) - 1

    losses = (
        initial_capital - terminal_values
    )

    var = np.quantile(
        losses,
        confidence
    )

    tail_size = max(
        1,
        int(
            np.ceil(
                round(
                    (1 - confidence) * len(losses),
                    10
                )
            )
        )
    )

    expected_shortfall = (
        np.sort(losses)[-tail_size:].mean()
    )

    return {

        "Expected Final Value": (
            terminal_values.mean()
        ),

        "Expected Return": returns.mean(),

        "Return Volatility": (
            returns.std(ddof=1)
        ),

        "Value at Risk": var,

        "Expected Shortfall": expected_shortfall,

        "Probability of Loss": (
            np.mean(returns < 0)
        )
    }


risk_summary = pd.DataFrame({

    "Liquidity Provision": calculate_risk_metrics(
        simulated_lp,
        INITIAL_CAPITAL,
        CONFIDENCE_LEVEL
    ),

    "Buy and Hold": calculate_risk_metrics(
        simulated_hold,
        INITIAL_CAPITAL,
        CONFIDENCE_LEVEL
    ),

    "LP Without Growth": calculate_risk_metrics(
        simulated_lp_no_growth,
        INITIAL_CAPITAL,
        CONFIDENCE_LEVEL
    )

}).T

print(risk_summary.round(4))

#Visualize return distributions

plt.figure(figsize=(12, 6))

plt.hist(
    simulated_lp / INITIAL_CAPITAL - 1,
    bins=70,
    alpha=0.6,
    density=True,
    label="Liquidity Provision"
)

plt.hist(
    simulated_hold / INITIAL_CAPITAL - 1,
    bins=70,
    alpha=0.5,
    density=True,
    label="Buy and Hold"
)

plt.axvline(
    0,
    color="black",
    linestyle="--"
)

plt.title(
    "Simulated Portfolio Return Distributions"
)

plt.xlabel("One-Year Return")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    FIGURES_DIR / "return_distribution.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

#Optimize capital allocation

from scipy.optimize import minimize_scalar

RISK_AVERSION = 3.0

lp_gross_returns = (
    np.sqrt(terminal_ratios) *
    np.exp(
        annual_lp_growth *
        SIMULATION_DAYS / 365
    )
)

hold_gross_returns = (
    1 + terminal_ratios
) / 2


def blended_portfolio(weight):

    if not 0 <= weight <= 1:
        raise ValueError(
            "Weight must be between 0 and 1."
        )

    lp_capital = INITIAL_CAPITAL * weight

    hold_capital = (
        INITIAL_CAPITAL * (1 - weight)
    )

    if weight == 0:

        return (
            hold_capital * hold_gross_returns
        )

    if (
        weight < 0.01
        or lp_capital <= GAS_COST_ENTRY
    ):
        raise ValueError(
            "LP participation requires at least "
            "1% allocation and entry gas."
        )

    return (

        (lp_capital - GAS_COST_ENTRY)
        * lp_gross_returns

        + hold_capital * hold_gross_returns

        - GAS_COST_EXIT
    )


def objective(weight):

    returns = (
        blended_portfolio(weight) /
        INITIAL_CAPITAL
    ) - 1

    utility = (
        returns.mean() -
        RISK_AVERSION / 2 *
        returns.var()
    )

    return -utility


result = minimize_scalar(
    objective,
    bounds=(0.01, 1),
    method="bounded"
)

assert result.success

candidates = [
    0,
    0.01,
    result.x,
    1
]

optimal_weight = min(
    candidates,
    key=objective
)

print(
    "Optimal LP allocation:",
    f"{optimal_weight:.2%}"
)

print(
    "Optimal hold allocation:",
    f"{1 - optimal_weight:.2%}"
)

#Compare portfolio allocations

optimal_portfolio = blended_portfolio(
    optimal_weight
)

risk_summary.loc["Optimized Portfolio"] = (
    calculate_risk_metrics(
        optimal_portfolio,
        INITIAL_CAPITAL,
        CONFIDENCE_LEVEL
    )
)

print(risk_summary.round(4))

#Visualize allocation trade-offs

weights = np.linspace(0, 1, 101)

allocation_records = []

for weight in weights:

  portfolio = blended_portfolio(weight)

  returns = (
      portfolio / INITIAL_CAPITAL
  ) - 1

  allocation_records.append({
      "lp_weight": weight,
      "expected_return": returns.mean(),
      "volatility": returns.std(ddof = 1),
      "utility": -objective(weight)
  })

allocation_results = pd.DataFrame(
    allocation_records
)

optimal_returns = (
    optimal_portfolio / INITIAL_CAPITAL
) - 1

plt.figure(figsize=(10, 6))

plt.plot(
    allocation_results["volatility"] * 100,
    allocation_results["expected_return"] * 100
)

plt.scatter(
    optimal_returns.std(ddof=1) * 100,
    optimal_returns.mean() * 100,
    color="red",
    s=100,
    label="Optimal Allocation"
)

plt.title(
    "Portfolio Risk-Return Trade-Off"
)

plt.xlabel("Portfolio Volatility (%)")
plt.ylabel("Expected Return (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    FIGURES_DIR / "portfolio_optimization.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

#Export results

historical_metrics.to_csv(
    RESULTS_DIR / "historical_performance_metrics.csv"
)

risk_summary.to_csv(
    RESULTS_DIR / "simulation_risk_metrics.csv"
)

simulation_results.to_csv(
    RESULTS_DIR / "monte_carlo_results.csv",
    index=False
)

allocation_results.to_csv(
    RESULTS_DIR / "portfolio_allocations.csv",
    index=False
)

print("Core quantitative results exported.")