# Option Pricing and the Volatility Surface

Author: Matteo Lagona

This project starts from the price of an option under a constant volatility and follows what happens when this assumption meets the market. We price options with the Black-Scholes formula, binomial trees and Monte Carlo simulation, we extract the implied volatilities of SPY options and describe them with four models (SVI, SABR, CEV and Heston), and finally we stress a portfolio of the same options under six historical crises. The main results are that no volatility model is the best in all cases, SABR on a single maturity and Heston on more than one, and that a portfolio which looks neutral from its Greeks loses in every crisis.

![Figure 1](results/figures/smile_fit.png)

Figure 1: Implied volatility of SPY options at three months and the fitted SVI and SABR curves, 22 December 2026. With a constant volatility it would be a horizontal line.

## 1 Introduction

When pricing an option the formula is not the difficult part, rather it is the volatility which goes inside of it. The Black-Scholes model assumes a single constant value, while on the market it changes with the strike and the maturity, forming what is known as the volatility surface. Ignoring this might remain without consequences until the market moves, in fields such as trading, risk management and structured products.

Given the need to understand where the assumption fails we focus on the whole chain and not on a single model. Firstly, we build the pricing methods and verify them on a case for which the correct price is known. We then proceed to invert them on the quotes of SPY, which gives the surface, and to compare one description of its shape (SVI) with three possible dynamics of the underlying (SABR, CEV and Heston). Later, we go back to the prices and value a portfolio in which every option has its own volatility under large moves of the market. Section 2 describes the data; section 3 – 5 present the analysis and section 6 concludes. The formulas are in [METHODOLOGY.md](METHODOLOGY.md).

Everything is implemented from first principles in two packages, `option_pricing` for the prices and the scenarios and `vol_surface` for the models of the volatility. The `QuantLib` library is only used in the tests as a check.

## 2 Data

All the data are stored in `data/`, so the analysis can be reproduced offline.

| File | Content | Source |
|---|---|---|
| `spy_option_chain.csv` | 2261 SPY options on 22 December 2026, 24 maturities from 7 days to around 2 years | Yahoo Finance |
| `spy_option_history.csv` | 16,834 SPY options used on 337 Wednesdays, Mar. 2020 to Dec. 2026, maturities from 12 to 65 days | DoltHub, `options` database |
| `spy_quotes.csv` | The seven options of the portfolio, 22 December 2026 | Yahoo Finance |
| `market_moves.csv` | Daily SPY, VIX and 13-week Treasury bill, Jan. 2008 to Dec. 2026 | Yahoo Finance |

Table 1: Data used in our analysis.

The forward price of each maturity comes from the put-call parity and the risk-free rate is the one of the 13-week Treasury bill. We only keep out-of-the-money options with log-moneyness $`|k| \leq 0.30`$ and we remove the ones with a wide bid-ask spread, a low volume or a low open interest. In the historical quotes the last two are not available, so we remove the bids below \$0.05 instead. The full list of filters is in notebook 05.

## 3 Pricing with a Constant Volatility

The base case is an option at the money with spot 100, a maturity of one year, a rate of 4%, a dividend yield of 1% and a volatility of 20%.

| Method | Size | Error |
|---|---|---|
| Binomial, CRR | 1000 steps | 2.0e-03 |
| Binomial, Leisen-Reimer | 51 steps | 1.4e-04 |
| Binomial, Leisen-Reimer | 1001 steps | 3.8e-07 |
| Monte Carlo, plain | 1,000,000 paths | 1.4e-02 |
| Monte Carlo, control variate | 1,000,000 paths | 5.7e-03 |

Table 2: Error against Black-Scholes for the call at the money, whose price is 9.3197. For the simulations it is the standard error.

The error of the CRR tree oscillates with the number of steps, while the one of Leisen-Reimer is divided by four each time the steps double. The tree also prices the early exercise, which adds 0.308 to the American put at the money and nothing to the call. The error of the simulation decreases with the square root of the number of paths. Antithetic and control variates divide its variance by 1.8 and 5.9, while for an Asian option the control variate based on the geometric average divides it by more than 1300. Additionally, the confidence intervals should not be trusted blindly: for a call with strike 150 and 100 paths the 95% interval contains the correct price only in 71.5% of the cases.

These results indicate that Black-Scholes might be preferred for European options, the Leisen-Reimer tree for American ones and the simulation only when the payoff depends on the path.

## 4 The Volatility Surface

### 4.1 SVI and SABR on a single day

| Model | RMSE | MAE | Maximum error |
|---|---|---|---|
| SVI | 0.0035 | 0.0015 | 0.133 |
| SABR | 0.0048 | 0.0026 | 0.137 |

Table 3: Errors on the implied volatility over the 2261 options, each maturity fitted on its own.

SVI is closer to the market on average, which is expected since it has five parameters against three, although between three and six months the errors of SABR are similar or lower. The maximum error comes for both from a single quote which is not consistent with the strikes around it. The parameters of SABR change smoothly with the maturity while the ones of SVI are hard to interpret one by one, so the choice may depend on whether the goal is to interpolate the surface or to understand its dynamics.

### 4.2 CEV, SABR, and Heston from 2020 to 2026

In the CEV the volatility only depends on the price, in SABR it has its own source of randomness and in Heston it is random but returns to a long-run level. One day is not enough to choose between them, hence we fit the three models every week.

| | CEV | SABR | Heston |
|---|---|---|---|
| RMSE, one set for each maturity | 0.0132 | 0.0059 | 0.0131 |
| RMSE, one set for all the maturities | 0.0297 | 0.0231 | 0.0105 |
| RMSE with the shape of the previous week | 0.0313 | 0.0248 | 0.0172 |
| RMSE with all the parameters of the previous week | 0.0451 | 0.0413 | 0.0354 |

Table 4: Errors on the implied volatility, 337 weekly dates (325 for the last two rows).

From the results in Table 4 we can see that SABR is the most accurate on a single maturity and Heston on more than one maturity. Both results are significant and hold in at least 97% of the dates. The CEV cannot reproduce the right side of the smile, where its error is more than four times the one of SABR.

The parameters tell a different story. The ones of the CEV and SABR change by less than 10% in a normal week, while for Heston the speed of mean reversion changes by 32% and the initial variance by 69%, because with short maturities different combinations give almost the same smile. When the volatility is above 20% and the parameters are not updated the three models are almost equivalent, meaning that in a crisis it matters more how often the model is calibrated.

## 5 A Portfolio of Options Under Stress

The portfolio sells SPY options at 59 days and buys them at 177 and 360 days, each one priced as American with its own implied volatility, and the delta is hedged with shares. Its delta is essentially 0, its vega is positive and it earns \$372 per day from the passage of time.

| Episode | SPY | VIX (points) | Portfolio (\$) | With protection (\$) |
|---|---|---|---|---|
| Lehman (Sep. 2008) | -29.8% | +44.3 | -205,252 | 28,808 |
| US downgrade (Jul. 2011) | -16.6% | +30.5 | -99,720 | -6,833 |
| China devaluation (Aug. 2015) | -10.0% | +27.7 | -59,524 | -134 |
| Volmageddon (Feb. 2018) | -6.3% | +23.8 | -40,911 | 2,047 |
| COVID-19 (Mar. 2020) | -29.1% | +68.3 | -188,373 | 52,864 |
| Tariffs (Apr. 2025) | -12.1% | +30.8 | -74,175 | 1,127 |

Table 5: Profit or loss of the portfolio if the episodes happened again.

![Figure 2](results/figures/scenario_grid.png)

Figure 2: Profit or loss in thousands of dollars for an immediate change of the market.

The portfolio loses in every episode, even though its Greeks show almost no risk. The gamma is negative, and the volatility of the options sold reacts more than the one of the options bought, so also the positive vega is misleading. The Greeks explain well a normal day, but for the 2008 episode they would predict a loss of \$575,418, almost three times the correct one. Buying options further out of the money costs \$6,320 and removes most of the losses, but the gain of a month without movements falls from \$12,348 to \$6,966.

## 6 Conclusion

Taken together, these results form a coherent picture of the role of the volatility: the pricing methods agree with each other up to a known error, the market does not agree with their common assumption and the risk of a portfolio of options comes precisely from the movements which this assumption excludes. For who prices options the practical takeaway is not to look for the "best" model, but rather to start from the use. SABR might be preferred for interpolating the smile of one maturity, Heston for products which depend on several of them and the CEV as a simple benchmark. For the risk of a portfolio the Greeks alone are not enough, and it is necessary to value it again under large moves.

## 7 Limitations

In the calibration the absence of static arbitrage is not enforced, neither across strikes nor across maturities, and SPY options are treated as European. The Hagan approximation of SABR loses accuracy for long maturities and extreme strikes. The comparison of SVI and SABR uses a single day, while the historical one only has maturities up to 65 days, for which the mean reversion of Heston is hard to identify. The three dynamics also have a different number of parameters, so a part of the advantage of Heston on the whole surface is expected.

In the scenarios each option has its own implied volatility, but this does not change when the spot moves, so the skew does not follow the market. The scaling of the volatility shock with the maturity is a common rule and not an estimate, and the results depend on it. The dividends are a continuous yield, while SPY pays them every quarter, and the simulation does not cover American options. Further studies might find useful to move the skew in the scenarios with SABR or Heston, to add jumps to the latter, to use the SSVI parameterisation, which is defined on the whole surface, or to include the method of Longstaff and Schwartz.

## 8 Repository Structure

```
├── configs/config.yaml
├── data/
├── notebooks/
├── results/
├── src/
│   ├── option_pricing/     models, simulation, analysis, scenarios, visualization
│   └── vol_surface/        data, SVI, SABR, CEV, Heston, calibration, diagnostics
├── tests/
└── METHODOLOGY.md
```

| Notebook | Content |
|---|---|
| `01_black_scholes_and_greeks.ipynb` | Prices, Greeks, quality of the hedge and implied volatility |
| `02_binomial_trees.ipynb` | Convergence of the trees and American options |
| `03_monte_carlo_simulation.ipynb` | Paths, risk-neutral valuation and discretisation |
| `04_convergence_and_variance_reduction.ipynb` | Confidence intervals, variance reduction and Greeks |
| `05_option_quotes_and_implied_volatility.ipynb` | From the quotes of SPY to the surface |
| `06_svi_model.ipynb`, `07_sabr_model.ipynb` | The two models and their parameters |
| `08_svi_and_sabr_calibration.ipynb` | Calibration on one maturity |
| `09_svi_against_sabr.ipynb` | Errors and parameters on the whole surface |
| `10_cev_and_heston_models.ipynb` | The two models and the first comparison with SABR |
| `11_models_on_historical_data.ipynb` | Accuracy and stability from 2020 to 2026 |
| `12_scenario_analysis.ipynb` | Stress of the portfolio of SPY options |

Table 6: Notebooks, to be read in order.

The 122 tests compare the code with independent values: textbook examples, numerical derivatives and integrals, simulations, an explicit recursion for the tree and `QuantLib`.

## 9 How to Run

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

The notebooks read the stored data. The commands below download them again and overwrite the files, hence the results would be different from the ones shown. The historical quotes take around 20 minutes and the comparison of the models a few minutes.

```bash
python -m option_pricing.data
python -m vol_surface.data_loader
python -m vol_surface.historical_data
python -m vol_surface.model_comparison
```

The packages can also be used directly:

```python
from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes
from option_pricing.models.binomial import BinomialTree
from option_pricing.simulation.engine import MonteCarlo

market = Market(spot=100, rate=0.04, volatility=0.20, dividend=0.01)
option = Option(strike=100, maturity=1.0, kind="put")

black_scholes.greeks(market, option)
BinomialTree(501, "leisen-reimer").price(market, option.with_(exercise="american"))
MonteCarlo(100_000, method="control").price(market, option).interval()
```

## References

[1] Albrecher, H., Mayer, P., Schoutens, W., & Tistaert, J. (2007). The Little Heston Trap. Wilmott Magazine.

[2] Bergomi, L. (2016). Stochastic Volatility Modeling. CRC Press.

[3] Björk, T. (2009). Arbitrage Theory in Continuous Time. Oxford University Press.

[4] Black, F., & Scholes, M. (1973). The pricing of options and corporate liabilities. Journal of Political Economy.

[5] Cox, J. C. (1975). Notes on Option Pricing I: Constant Elasticity of Variance Diffusions. Stanford University Working Paper.

[6] Cox, J. C., Ross, S. A., & Rubinstein, M. (1979). Option pricing: a simplified approach. Journal of Financial Economics.

[7] Gatheral, J. (2004). A Parsimonious Arbitrage-Free Implied Volatility Parameterization with Application to the Valuation of Volatility Derivatives. Presentation at Global Derivatives & Risk Management, Madrid.

[8] Gatheral, J. (2006). The Volatility Surface: A Practitioner's Guide. Wiley Finance.

[9] Gatheral, J., & Jacquier, A. (2014). Arbitrage-Free SVI Volatility Surfaces. Quantitative Finance.

[10] Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering. Springer.

[11] Hagan, P. S., Kumar, D., Lesniewski, A. S., & Woodward, D. E. (2002). Managing Smile Risk. Wilmott Magazine.

[12] Hagan, P. S., Lesniewski, A. S., & Woodward, D. E. (2015). Probability Distribution in the SABR Model of Stochastic Volatility. Large Deviations and Asymptotic Methods in Finance, Springer.

[13] Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options. Review of Financial Studies.

[14] Hull, J. C. (2018). Options, Futures, and Other Derivatives. Pearson.

[15] Kemna, A. G. Z., & Vorst, A. C. F. (1990). A pricing method for options based on average asset values. Journal of Banking & Finance.

[16] Lee, R. W. (2004). The Moment Formula for Implied Volatility at Extreme Strikes. Mathematical Finance.

[17] Leisen, D., & Reimer, M. (1996). Binomial models for option valuation - examining and improving convergence. Applied Mathematical Finance.

[18] Lewis, A. L. (2001). A Simple Option Formula for General Jump-Diffusion and Other Exponential Lévy Processes. Working Paper.

[19] Lipton, A. (2001). Mathematical Methods for Foreign Exchange. World Scientific.

[20] Merton, R. C. (1973). Theory of rational option pricing. Bell Journal of Economics and Management Science.

[21] Musiela, M., & Rutkowski, M. (2005). Martingale Methods in Financial Modelling. Springer.

[22] Newey, W. K., & West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. Econometrica.

[23] Schroder, M. (1989). Computing the Constant Elasticity of Variance Option Pricing Formula. Journal of Finance.
