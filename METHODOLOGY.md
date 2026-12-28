# Methodology

This document contains the formulas implemented in `src/option_pricing/` and `src/vol_surface/`. The notebooks refer to it instead of repeating the derivations. The references are at the end of the [README](README.md).

## 1. Assumptions and Notation

In section 2 – 4 the stock price $S_t$ follows a Geometric Brownian Motion with constant volatility $\sigma$, which is the assumption that section 5 removes. The risk-free rate $r$ and the dividend yield $q$ are constant and continuously compounded. Under the risk-neutral measure we have:

```math
dS_t = (r - q) S_t \, dt + \sigma S_t \, dW_t, \qquad S_T = S_0 \exp\left( \left( r - q - \frac{\sigma^2}{2} \right) T + \sigma W_T \right)
```

The option has strike $K$ and maturity $T$ in years, and $\varphi$ is 1 for a call and -1 for a put. The payoff is $`\max(\varphi (S_T - K), 0)`$.

## 2. Black-Scholes

### 2.1 Price

```math
V = \varphi \left( S e^{-qT} N(\varphi d_1) - K e^{-rT} N(\varphi d_2) \right), \qquad d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2) T}{\sigma \sqrt{T}}, \qquad d_2 = d_1 - \sigma \sqrt{T}
```

where $N$ is the distribution function of the standard normal and $n$ its density. When $T$ or $\sigma$ are 0 the two terms go to infinity and the code uses their limits, so an option at expiration is worth its payoff.

### 2.2 Greeks

| Greek | Definition | Formula |
|---|---|---|
| Delta | $`\partial V / \partial S`$ | $`\varphi e^{-qT} N(\varphi d_1)`$ |
| Gamma | $`\partial^2 V / \partial S^2`$ | $`e^{-qT} n(d_1) / (S \sigma \sqrt{T})`$ |
| Vega | $`\partial V / \partial \sigma`$ | $`S e^{-qT} n(d_1) \sqrt{T}`$ |
| Theta | $`-\partial V / \partial T`$ | $`-S e^{-qT} n(d_1) \sigma / (2 \sqrt{T}) + \varphi q S e^{-qT} N(\varphi d_1) - \varphi r K e^{-rT} N(\varphi d_2)`$ |
| Rho | $`\partial V / \partial r`$ | $`\varphi K T e^{-rT} N(\varphi d_2)`$ |
| Vanna | $`\partial^2 V / \partial S \partial \sigma`$ | $`-e^{-qT} n(d_1) d_2 / \sigma`$ |
| Volga | $`\partial^2 V / \partial \sigma^2`$ | $`\text{Vega} \cdot d_1 d_2 / \sigma`$ |

Table 1: Greeks in closed form.

The code returns them per unit of the variable and per year, the tables in the notebooks are rescaled to one percentage point and one day. The first three are linked to theta by the Black-Scholes equation:

```math
\Theta + (r - q) S \Delta + \frac{1}{2} \sigma^2 S^2 \Gamma = r V
```

### 2.3 Implied volatility

The equation $V(\sigma) = V_{mkt}$ is solved with the Newton method inside an interval which contains the solution. The interval gets smaller at each iteration, and when the Newton step would leave it we use its middle point. The same function works with any pricing model, so American options are inverted with the tree.

## 3. Binomial Trees

### 3.1 Parameters

In the tree of Cox, Ross and Rubinstein (Cox, J. C. 1979), with $n$ steps of length $\Delta t = T / n$:

```math
u = e^{\sigma \sqrt{\Delta t}}, \qquad d = 1/u, \qquad p = \frac{e^{(r - q) \Delta t} - d}{u - d}
```

In the one of Leisen and Reimer (Leisen, D. 1996) the probabilities come from an approximation of the normal distribution with the binomial one. Given the function $h$ of Peizer and Pratt:

```math
h(z) = \frac{1}{2} + \frac{\text{sgn}(z)}{2} \sqrt{1 - \exp\left( -\left( \frac{z}{n + \frac{1}{3} + \frac{0.1}{n + 1}} \right)^2 \left( n + \frac{1}{6} \right) \right)}
```

```math
p = h(d_2), \qquad u = e^{(r - q) \Delta t} \frac{h(d_1)}{h(d_2)}, \qquad d = e^{(r - q) \Delta t} \frac{1 - h(d_1)}{1 - h(d_2)}
```

It requires an odd number of steps, so that the strike is in the middle of the two central nodes.

### 3.2 Valuation and Greeks

The value in each node is the discounted average of the two following ones. For an American option it is the maximum between this and the payoff:

```math
V_i = \max\left( e^{-r \Delta t} \left( p V_{i+1}^u + (1 - p) V_{i+1}^d \right), \; \varphi (S_i - K) \right)
```

Delta is the slope between the two nodes of the first step and gamma the change of the slope between the three nodes of the second one. Theta is obtained from the Black-Scholes equation, and it is 0 if it is optimal to exercise immediately. The other Greeks of an American option are computed with central differences. The exercise boundary at each step is the highest price at which the put is exercised, or the lowest one for the call.

## 4. Monte Carlo

### 4.1 Estimator

Given $N$ independent discounted payoffs $Y_i$ the price is their average and its standard error is $`\hat\sigma_Y / \sqrt{N}`$. A European option only needs the final price, which is simulated in one step. The whole path is generated for the Asian option and to compare the discretisation schemes.

### 4.2 Change of measure

If the paths are simulated with a drift $\mu$ different from $r - q$, the price is still correct when each payoff is multiplied by:

```math
\frac{d\mathbb{Q}}{d\mathbb{P}} = \exp\left( -\theta W_T - \frac{\theta^2}{2} T \right), \qquad \theta = \frac{\mu - (r - q)}{\sigma}
```

### 4.3 Variance reduction

The antithetic variates replace $Y_i$ with the average of the payoffs of $Z$ and $-Z$. The standard error is computed on these averages, as the two payoffs are not independent.

The control variate subtracts $`\beta (X_i - E[X])`$, where $\beta$ is estimated by regression on the same sample. This gives a bias of order $1/N$ which is negligible with the number of paths used here. The control is the discounted stock price for the European option. For the arithmetic Asian option it is the payoff of the geometric one (Kemna, A. G. Z. 1990), whose average on $m$ dates is lognormal:

```math
\ln G \sim N\left( \ln S_0 + \left( r - q - \frac{\sigma^2}{2} \right) \frac{T (m + 1)}{2m}, \; \sigma^2 T \frac{(m + 1)(2m + 1)}{6 m^2} \right)
```

The Sobol sequence is scrambled 16 times independently and the standard error is the one of the 16 averages.

### 4.4 Discretisation

Let $\mu = r - q$. The Euler and Milstein schemes are:

```math
S_{t + \Delta t} = S_t \left( 1 + \mu \Delta t + \sigma \Delta W \right), \qquad S_{t + \Delta t} = S_t \left( 1 + \mu \Delta t + \sigma \Delta W + \frac{\sigma^2}{2} (\Delta W^2 - \Delta t) \right)
```

The strong error is $`E|S_T^{\Delta t} - S_T|`$ and has order 1/2 for Euler and 1 for Milstein. The weak error is the difference between the two prices of the option and has order 1 for both (Glasserman, P. 2003). They are computed on the same Brownian motion of the exact solution, which removes most of the noise.

### 4.5 Greeks

Let $`Y = e^{-rT} \max(\varphi (S_T - K), 0)`$ and $`I = e^{-rT} \varphi`$ when the option is exercised, 0 otherwise.

| Greek | Pathwise | Likelihood ratio |
|---|---|---|
| Delta | $`I \, S_T / S_0`$ | $`Y Z / (S_0 \sigma \sqrt{T})`$ |
| Gamma | $`I \, K Z / (S_0^2 \sigma \sqrt{T})`$ | $`Y (Z^2 - 1 - \sigma \sqrt{T} Z) / (S_0^2 \sigma^2 T)`$ |
| Vega | $`I \, S_T (\sqrt{T} Z - \sigma T)`$ | $`Y ((Z^2 - 1) / \sigma - \sqrt{T} Z)`$ |
| Rho | $`I \, K T`$ | $`Y (\sqrt{T} Z / \sigma - T)`$ |

Table 2: Estimators of the Greeks, to be averaged over the paths.

The gamma in the pathwise column is a combination of the two methods, since the derivative of the payoff is not continuous. The bump method uses central differences with a change of 1% of the spot, one point of volatility and 0.1 points of the rate.

## 5. Volatility Surface

### 5.1 Coordinates and forward price

The surface is described by the log-moneyness and by the total variance of each option:

```math
k = \ln\left( \frac{K}{F} \right), \qquad w = \sigma_{imp}^2 T
```

The forward price $F$ of each maturity is the median over the strikes within 3% of the spot price of the one given by the put-call parity, and the dividend yield $q$ is the one implied by it:

```math
F = K + e^{rT} (C - P), \qquad q = r - \frac{\ln(F / S_0)}{T}
```

### 5.2 SVI

The raw parameterisation (Gatheral, J. 2004) describes the total variance of a single maturity with five parameters:

```math
w(k) = a + b \left( \rho (k - m) + \sqrt{(k - m)^2 + \sigma^2} \right)
```

In the calibration $b$ is at most 1, given that the slope of the total variance in the wings cannot be above 2 (Lee, R. W. 2004).

### 5.3 SABR

The forward price and its volatility follow:

```math
dF_t = \alpha_t F_t^\beta \, dW_t^1, \qquad d\alpha_t = \nu \alpha_t \, dW_t^2, \qquad d\langle W^1, W^2 \rangle_t = \rho \, dt
```

We use the approximation of the implied volatility of Hagan (Hagan, P. S. 2002), which is written in full in notebook 07, with $\beta = 1$.

### 5.4 CEV

```math
dF_t = \sigma F_0 \left( \frac{F_t}{F_0} \right)^\beta dW_t
```

For $\beta < 1$ the undiscounted call is (Schroder, M. 1989):

```math
C = F_0 \left[ 1 - \chi^2(a; \, b + 2, \, c) \right] - K \chi^2(c; \, b, \, a)
```

```math
a = \frac{(K / F_0)^{2 (1 - \beta)}}{(1 - \beta)^2 \sigma^2 T}, \qquad b = \frac{1}{1 - \beta}, \qquad c = \frac{1}{(1 - \beta)^2 \sigma^2 T}
```

where $`\chi^2(x; \, n, \, \lambda)`$ is the noncentral distribution function with $n$ degrees of freedom and noncentrality $\lambda$.

### 5.5 Heston

```math
dF_t = \sqrt{v_t} F_t \, dW_t^1, \qquad dv_t = \kappa (\theta - v_t) \, dt + \xi \sqrt{v_t} \, dW_t^2
```

The price is an integral of the characteristic function $\phi$ of $`\ln(F_T / F_0)`$ (Lewis, A. L. 2001):

```math
C = F_0 - \frac{\sqrt{F_0 K}}{\pi} \int_0^\infty \mathrm{Re} \left[ e^{-iuk} \phi\left( u - \frac{i}{2} \right) \right] \frac{du}{u^2 + \frac{1}{4}}
```

The version of $\phi$ is the one without discontinuities for long maturities (Albrecher, H. 2007). The integral of the Black-Scholes model, whose value is known, is subtracted in order to make the numerical integration more accurate.

### 5.6 Calibration and tests

All the models are fitted by least squares with equal weights and bounds on the parameters, SVI on the total variance and the others on the implied volatility. In the "slice" case each maturity has its own parameters, and Heston has $\kappa = 2$ and $\theta = v_0$ since a single maturity cannot identify all of its five parameters. In the "surface" case there is a single set for all the maturities of the day. The models are compared on the difference between their RMSE on each date, whose mean is tested with the standard errors of Newey and West with 8 lags:

```math
t = \frac{\bar{x}}{\sqrt{\hat{V} / n}}, \qquad \hat{V} = \hat\gamma_0 + 2 \sum_{l=1}^{8} \left( 1 - \frac{l}{9} \right) \hat\gamma_l
```

where $`\hat\gamma_l`$ is the autocovariance of the differences at lag $l$.

## 6. Scenario Analysis

### 6.1 Full valuation

A scenario is a change of the spot, of the volatility and of the rate together with a number of days. Every option is priced again with the new parameters and the remaining maturity, and the profit or loss is the difference with the initial value. Each option keeps its own implied volatility $\sigma_i$, which moves with the shock $x$ on the 30-day volatility as:

```math
\sigma_i' = \max\left( \sigma_i + x \cdot \min\left( 1, \sqrt{\frac{30}{\text{days}_i}} \right), \; 3\% \right)
```

The square root is a common rule for the fact that the long maturities react less, and not an estimate. It can be disabled by setting `reference_days` to `null` in the configuration.

### 6.2 P&L explained by the Greeks

```math
\Delta V \approx \sum_i \left( \Delta_i \, dS + \frac{1}{2} \Gamma_i \, dS^2 + \mathcal{V}_i \, d\sigma_i + \Theta_i \, dt + \rho_i \, dr + \text{Vanna}_i \, dS \, d\sigma_i + \frac{1}{2} \text{Volga}_i \, d\sigma_i^2 \right)
```

The sum is over the positions since $d\sigma_i$ depends on the maturity. The residual is the full valuation minus this value.
