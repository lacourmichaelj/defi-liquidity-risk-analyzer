# DeFi Liquidity Risk Analyzer

Quantitative analysis of liquidity provision in the Uniswap V2 USDC/WETH pool. This project evaluates the historical performance of liquidity providers, estimates portfolio risk through Monte Carlo simulation, and optimizes capital allocation between liquidity provision and a passive USDC/WETH holding strategy.

The original Jupyter notebook contains the market data extraction, Ethereum smart contract queries, PostgreSQL implementation, and quantitative analysis. The standalone Python application reproduces the analysis using exported CSV datasets without requiring an API key, Ethereum RPC connection, or database connection.

## Data

| Dataset | Source | Period | Observations |
| --- | --- | --- | ---: |
| ETH/USD daily OHLCV | Coinbase Exchange | Jan. 2024 – Dec. 2025 | 731 |
| USDC/WETH pool snapshots | Ethereum mainnet | Jan. 2025 – Dec. 2025 | 365 |

Uniswap V2 pool address: `0xB4e16d0168e52d35CaCD2c6185b44281Ec28C9Dc`

Historical pool data was extracted directly from the smart contract using `getReserves()` and `totalSupply()` at historical block heights. Token balances were normalized by their respective decimal precision, while raw integer balances were preserved in PostgreSQL using `NUMERIC(78, 0)`.

The `data/` directory contains the original extracted datasets and the datasets exported after SQL retrieval. The application reads `market_data.csv` and `liquidity_data.csv`.

## Methodology

1. **Historical analysis:** Calculate ETH returns, annualized volatility, pool liquidity, LP token valuations, and portfolio performance.
2. **Impermanent loss:** Apply the constant-product AMM formula and compare historical LP performance with a 50/50 buy-and-hold portfolio and a theoretical fee-free AMM.
3. **Monte Carlo simulation:** Generate 100,000 ETH price paths over 365 days using geometric Brownian motion. Volatility is calibrated from historical ETH log returns available before the calibration day. Simulated log drift is set to zero.
4. **Risk analysis:** Estimate expected return, terminal return volatility, 95% Value at Risk (VaR), Expected Shortfall (ES), and probability of loss. Historical performance is also evaluated using annualized volatility, Sharpe ratio (assuming a zero risk-free rate), and maximum drawdown.
5. **Portfolio optimization:** Maximize mean-variance utility over allocations to liquidity provision and buy-and-hold, accounting for fixed entry and exit gas costs and a minimum 1% allocation when participating in the pool.

## Results

The following results are from the saved execution of the original notebook, using an initial capital of 10,000 USDC.

### Historical performance (2025)

| Strategy | Final value (USDC) | Total return | Annualized volatility | Sharpe ratio | Max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Liquidity provision | 10,530.97 | 5.31% | 36.44% | 0.3238 | -35.36% |
| Buy and hold | 9,468.61 | -5.31% | 33.25% | 0.0019 | -32.15% |
| Fee-free AMM | 9,453.68 | -5.46% | 36.51% | 0.0285 | -37.80% |

![Historical liquidity provider performance](figures/historical_performance.png)

### Monte Carlo risk analysis

| Strategy | Expected return | Return volatility | 95% VaR (USDC) | 95% ES (USDC) | Probability of loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Liquidity provision | 18.45% | 42.73% | 3,733.50 | 4,548.51 | 37.88% |
| Buy and hold | 13.91% | 50.88% | 3,416.89 | 3,785.18 | 49.91% |
| LP without growth | 6.33% | 38.36% | 4,374.65 | 5,106.28 | 49.93% |

The calibrated annual ETH volatility was 69.70%, and the annualized LP growth estimate was 10.79%. At a risk-aversion coefficient of 3.0, the mean-variance optimizer selected a 100% LP allocation. Despite its higher expected return and lower overall volatility, the modeled LP strategy exhibited greater downside tail risk than buy-and-hold, as measured by VaR and Expected Shortfall.

![Simulated ETH price paths](figures/monte_carlo_simulation.png)
![Simulated portfolio return distributions](figures/return_distribution.png)

## Model assumptions

- Initial capital: 10,000 USDC
- Simulation horizon: 365 days
- Monte Carlo paths: 100,000
- Confidence level: 95%
- Random seed: 42
- Entry and exit gas costs: 1 USDC each
- Risk-aversion coefficient: 3.0

USDC is treated as a stable numeraire. The model assumes normally distributed ETH log-return innovations, constant volatility, zero simulated log drift, and constant LP growth estimated from historical performance relative to the fee-free benchmark. Zero log drift implies a flat median price, not a flat expected price. The LP growth estimate is not an explicit forecast of trading volume or swap fees. Historical LP returns are gross of investor entry and exit costs. Smart contract risk, stablecoin depegging, and execution slippage are not modeled.

The simulated returns and optimal allocation are conditional on these assumptions, not predictions of realized returns.

## Repository structure

```text
defi-liquidity-risk-analyzer/
├── defi_liquidity_risk_analyzer.py
├── notebook_defi_liquidity_risk_analyzer.ipynb
├── data/
│   ├── eth_historical_prices.csv
│   ├── uniswap_pool_history.csv
│   ├── market_data.csv
│   └── liquidity_data.csv
├── figures/
│   ├── impermanent_loss.png
│   ├── historical_performance.png
│   ├── monte_carlo_simulation.png
│   ├── return_distribution.png
│   └── portfolio_optimization.png
├── results/
│   ├── historical_performance_metrics.csv
│   ├── simulation_risk_metrics.csv
│   ├── monte_carlo_results.csv
│   └── portfolio_allocations.csv
├── requirements.txt
└── README.md
```

## Running the application

From the repository directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the analysis:

```bash
python defi_liquidity_risk_analyzer.py
```

The two required input CSVs must be located in `data/`. The application expects 731 market observations and 365 pool snapshots. It prints descriptive statistics and portfolio metrics, displays charts, and creates the `figures/` and `results/` directories automatically. Close each plot window to continue execution. The full simulation uses approximately 1.5 GiB of memory in testing.

Once the dependencies and CSVs are available locally, no internet connection is needed to run the application.

To reproduce the original data extraction and SQL workflow, use the notebook with `requests`, Web3.py (version 7), and `psycopg2-binary`, an Ethereum RPC endpoint supporting historical state queries, and a PostgreSQL database. These are not required for the standalone application.

## Tools

Python, NumPy, Pandas, SciPy, Matplotlib, Web3.py, PostgreSQL, Jupyter/Google Colab.
