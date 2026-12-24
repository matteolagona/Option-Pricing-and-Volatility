# Option Pricing with Black-Scholes, Binomial Trees, and Monte Carlo

Author: Matteo Lagona

This project prices options with the three standard methods, the Black-Scholes formula, the binomial tree and the Monte Carlo simulation. The three are compared on their accuracy and speed and are then used to compute the Greeks and to analyse a portfolio of SPY options under stress. Everything is implemented from first principles in the `option_pricing` package, the `QuantLib` library is only used in the tests as a check.

## 1 Introduction

When pricing an option there is rarely only one way to obtain the price, rather each method answers a different need. The Black-Scholes formula is immediate but only covers European options, the binomial tree can handle the early exercise and the simulation can handle payoffs which depend on the whole path. An error in the choice or in the implementation might remain unnoticed until the market moves, with consequences in fields such as trading, risk management and structured products.

Given the need to trust the results before using them we focus on a simple case for which the correct price is known. Firstly, we compute prices and Greeks in closed form, which represents a benchmark for the rest. We then proceed to study how fast the tree and the simulation converge to it, and which techniques reduce the error. Later, we apply the library to a portfolio which looks neutral from its Greeks and value it again under historical crises. The formulas are in [METHODOLOGY.md](METHODOLOGY.md).

## 2 Data

The first four notebooks do not need any data. The base case is an option at the money with spot 100, a maturity of one year, a rate of 4%, a dividend yield of 1% and a volatility of 20%.

The scenario analysis uses seven quotes of SPY options from Yahoo Finance on 22 December 2026, stored in `data/spy_quotes.csv`. The historical scenarios are based on the daily closes of SPY, of the VIX and of the 13-week Treasury bill rate from Jan. 2008 to Dec. 2026, stored in `data/market_moves.csv`. The analysis can therefore be reproduced offline.

## 3 Results

### 3.1 Convergence

| Method | Size | Error |
|---|---|---|
| Binomial, CRR | 1000 steps | 2.0e-03 |
| Binomial, Leisen-Reimer | 51 steps | 1.4e-04 |
| Binomial, Leisen-Reimer | 1001 steps | 3.8e-07 |
| Monte Carlo, plain | 1,000,000 paths | 1.4e-02 |
| Monte Carlo, control variate | 1,000,000 paths | 5.7e-03 |

Table 1: Error against Black-Scholes for the call at the money, whose price is 9.3197. For the simulations it is the standard error.

The error of the CRR tree oscillates with the number of steps, while the one of Leisen-Reimer is divided by four each time the steps double. For the American put the early exercise adds 0.308 to the price at the money and 1.526 for a strike of 120, for the call with a dividend yield of 1% it adds nothing.

![Figure 1](results/figures/monte_carlo_convergence.png)

Figure 1: RMSE of the simulation with 200 repetitions for each point.

The simulated prices of 30 options are all inside of two standard errors from the formula. The error decreases with the square root of the number of paths, as expected. Antithetic and control variates divide the variance by 1.8 and 5.9 but do not change the speed, while with the Sobol sequence the error decreases almost proportionally to the number of paths. For an Asian option the ranking is different: the control variate based on the geometric average divides the variance by more than 1300 and is the best choice.

Two results are important to note. If the paths are simulated with a real expected return of 10% instead of the risk-neutral drift the call would cost 14.093, more than 50% above the correct price. Additionally, the 95% confidence interval of a call with strike 150 contains the correct price only in 71.5% of the cases with 100 paths, since most of the simulations have few paths or none with a payoff.

### 3.2 Scenario analysis

The portfolio sells options at 59 days and buys them at 177 and 360 days, with the delta hedged with shares. Its delta is essentially 0, its vega is positive and it earns \$372 per day from the passage of time.

| Episode | SPY | VIX (points) | Portfolio (\$) | With protection (\$) |
|---|---|---|---|---|
| Lehman (Sep. 2008) | -29.8% | +44.3 | -205,252 | 28,808 |
| US downgrade (Jul. 2011) | -16.6% | +30.5 | -99,720 | -6,833 |
| China devaluation (Aug. 2015) | -10.0% | +27.7 | -59,524 | -134 |
| Volmageddon (Feb. 2018) | -6.3% | +23.8 | -40,911 | 2,047 |
| COVID-19 (Mar. 2020) | -29.1% | +68.3 | -188,373 | 52,864 |
| Tariffs (Apr. 2025) | -12.1% | +30.8 | -74,175 | 1,127 |

Table 2: Profit or loss of the portfolio if the episodes happened again.

![Figure 2](results/figures/scenario_grid.png)

Figure 2: Profit or loss in thousands of dollars for an immediate change of the market.

From the results in Table 2 we can see that the portfolio loses in every episode, even though its Greeks show almost no risk. The gamma is negative, and the volatility of the options sold reacts more than the one of the options bought, so also the positive vega is misleading. The Greeks explain well a normal day, but for the 2008 episode they would predict a loss of \$575,418, almost three times the correct one. Buying options further out of the money costs \$6,320 and removes most of the losses, but the gain of a month without movements falls from \$12,348 to \$6,966.

These results indicate there is no “best” method for all cases. Black-Scholes might be preferred for European options, the Leisen-Reimer tree for American ones and the simulation only when the payoff depends on the path. For the risk of a portfolio the practical takeaway is not to rely on the Greeks alone, but rather to value it again under large moves.

## 4 Limitations

The volatility is constant in all the three methods, while on the market it changes with the strike and the maturity. In the scenarios each option has its own implied volatility, but this does not change when the spot moves, so the skew does not follow the market. The scaling of the volatility shock with the maturity is a common rule and not an estimate, and the results depend on it. The dividends are a continuous yield, while SPY pays them every quarter. The simulation does not cover American options. Further studies might find useful to include the method of Longstaff and Schwartz, or a stochastic volatility.

## 5 Repository Structure

```
├── configs/config.yaml
├── data/
├── notebooks/
├── results/
├── src/option_pricing/
│   ├── contracts.py
│   ├── models/
│   ├── simulation/
│   ├── analysis/
│   ├── scenarios/
│   └── visualization/
├── tests/
└── METHODOLOGY.md
```

| Notebook | Content |
|---|---|
| `01_black_scholes_and_greeks.ipynb` | Prices, Greeks, quality of the hedge and implied volatility |
| `02_binomial_trees.ipynb` | Convergence of the trees and American options |
| `03_monte_carlo_simulation.ipynb` | Paths, risk-neutral valuation, comparison with Black-Scholes and discretisation |
| `04_convergence_and_variance_reduction.ipynb` | Convergence, confidence intervals, variance reduction and Greeks |
| `05_scenario_analysis.ipynb` | Stress of a portfolio of SPY options |

Table 3: Notebooks, to be read in order.

The 102 tests compare the code with independent values: textbook examples, numerical derivatives and integrals, an explicit recursion for the tree and `QuantLib` for both European and American options.

## 6 How to Use the Package

```python
from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes
from option_pricing.models.binomial import BinomialTree
from option_pricing.simulation.engine import MonteCarlo

market = Market(spot=100, rate=0.04, volatility=0.20, dividend=0.01)
option = Option(strike=100, maturity=1.0, kind="put")

black_scholes.price(market, option)
black_scholes.greeks(market, option)
BinomialTree(501, "leisen-reimer").price(market, option.with_(exercise="american"))
MonteCarlo(100_000, method="control").price(market, option).interval()
```

## 7 How to Run

The project requires Python 3.10 or later. The folder should be opened on its own and not from a parent folder which contains other projects, as otherwise the editor might not find the virtual environment.

The simplest way is VS Code, which also works when `python` is not available in the terminal. After opening the folder, run "Python: Create Environment" from the command palette (`Ctrl+Shift+P`), choose Venv and then `requirements-dev.txt` as the dependency file. The environment `.venv` has to be selected as the kernel of the notebooks.

Alternatively from the terminal:

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest tests/ -v
jupyter notebook notebooks
```

Each notebook takes less than one minute. Running `python -m option_pricing.data` downloads the historical closes again and overwrites the snapshot. All the parameters are in `configs/config.yaml`.

## References

[1] Black, F., & Scholes, M. (1973). The pricing of options and corporate liabilities. Journal of Political Economy.

[2] Cox, J. C., Ross, S. A., & Rubinstein, M. (1979). Option pricing: a simplified approach. Journal of Financial Economics.

[3] Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering. Springer.

[4] Hull, J. C. (2018). Options, Futures, and Other Derivatives. Pearson.

[5] Kemna, A. G. Z., & Vorst, A. C. F. (1990). A pricing method for options based on average asset values. Journal of Banking & Finance.

[6] Leisen, D., & Reimer, M. (1996). Binomial models for option valuation - examining and improving convergence. Applied Mathematical Finance.

[7] Merton, R. C. (1973). Theory of rational option pricing. Bell Journal of Economics and Management Science.
