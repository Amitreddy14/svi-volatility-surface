# svi-volatility-surface

[![CI](https://github.com/Amitreddy14/svi-volatility-surface/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/svi-volatility-surface/actions/workflows/ci.yml)
[**Live dashboard**](https://amitreddy14.github.io/svi-volatility-surface/)

Every option price implies a volatility, and it changes with strike and expiry. This project downloads the
real S&P 500 option chain, fits an SVI curve to the smile at every expiry, and stacks the curves into one
surface that is free of arbitrage. It then asks whether Heston, and Heston with jumps (Bates), can explain
the same prices.

## Result

**SVI misses the quotes by only 0.1 to 0.3 volatility points on average, with no arbitrage in any of the 50
expiries. Heston misses by 0.6 to 1.1. Fitted to long expiries only, it predicts a short-dated skew that is too flat, and
jumps move it closer to the market.**

Chain of 24 December 2026, 13:20 New York time: 6,063 clean quotes from 19,950 listed options, four days to
five years. Average miss in volatility points:

| | Parameters | Under 2 weeks | 2 weeks to 3 months | 3 to 12 months | Over 1 year |
|---|---:|---:|---:|---:|---:|
| SVI, free of arbitrage | 5 per expiry | 0.11 | 0.14 | 0.22 | 0.29 |
| Heston | 5 | 1.08 | 1.10 | 0.64 | 0.95 |
| Bates | 8 | 0.91 | 0.75 | 0.47 | 0.79 |

SVI has 250 parameters here, so a closer fit is expected. It is not overfitting: fitted to every other
strike, it misses the strikes in between by the same 0.1 to 0.3 points.

### What arbitrage rules change

Without them, SVI implies a negative probability somewhere in 47 of the 50 expiries, and 42 of the 49
neighboring pairs cross. Nearly all of it lies beyond the quoted strikes, where only the curve says what an
option is worth. The rules remove every case and add at most 0.08 points to any expiry's miss.

### Heston, jumps and the short-dated skew

Skew here is the volatility of a put three standard deviations below the forward, minus the volatility at the
forward. Both models are fitted only to expiries beyond three months, so the short end is a prediction.

| Average over expiries under two weeks | Downside skew |
|---|---:|
| Market | 7.9 points |
| Heston | 5.4 |
| Bates | 9.2 |

- **Heston is too flat.** Without jumps the price cannot move far enough in a few days.
- **Jumps help, and overshoot.** Bates is nearer to the market but now too steep.
- **Neither gets the level right.** Fitted this way they miss short-dated volatility by 5.1 and 4.1 points,
  because nothing in the long expiries says how calm the market is this week.
- **Heston can be forced.** Fitted to every expiry it reaches a steeper short end by raising the volatility of
  variance from 1.3 to 2.0. The skew is then too steep between one week and three months, and the miss beyond
  a year grows from 0.59 to 0.95.

## How it works

1. **Clean the chain.** Keep options with a bid and an ask. Infer the forward and the interest rate from
   put-call parity. Keep the out-of-the-money option at each strike. Drop quotes that do not fit the curve
   their neighbors form: Yahoo still shows some prices from weeks ago.
2. **Count time in trading days.** On a calendar clock the four-day option over Christmas shows 5.5%
   volatility. It lives for one trading day, and on that clock it shows 9.3%, in line with its neighbors.
3. **Fit SVI.** Total variance is `w(k) = a + b (ρ (k − m) + √((k − m)² + σ²))`, with `k` the log of strike over
   forward. Tight quotes count for more.
4. **Rule out arbitrage.** Two constraints hold during the fit. Durrleman's `g(k)` stays positive, so no
   butterfly has a negative price. Each curve stays above the one before, so waiting is never free.
5. **Fill in between expiries.** Average call prices, not volatilities, because an average of two
   arbitrage-free price curves is arbitrage free too.
6. **Fit Heston and Bates.** Prices come from one integral over the characteristic function. Four groups of
   expiries count equally, so the many weekly ones do not drown out the long ones.

## How it is checked

- The surface is checked again after fitting on a grid 25 times finer, and a failure stops the build.
- A separate test looks only at prices: calls must fall with strike, be convex, and never lose value with time.
- Heston matches the prices published by Fang and Oosterlee to seven decimals. Bates matches Merton's series
  when its variance is constant.
- Each calibration is tested on prices made from known parameters and has to find them again.

## Run it

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

```
uv sync
uv run svisurface fit                     # download the chain, fit the surface, list every expiry
uv run svisurface price 7000 2027-03-10   # any strike and date, listed or not
uv run svisurface compare                 # SVI against Heston and Bates
uv run svisurface build --out site        # dashboard and results.json, under a minute
uv run pytest
```

Quotes are cached in `data/`. Add `--refresh` to download again, or `--snapshot` to use the bundled chain
that the numbers above come from.

| Module | Job |
|---|---|
| `chain.py` | Download, cache and read option chains |
| `clock.py` | Time to expiry in trading days |
| `black.py` | Black prices and implied volatility |
| `quotes.py` | Forwards, rates and one clean smile per expiry |
| `svi.py` | The SVI curve and its constrained fit |
| `surface.py` | Stack, interpolate and check the surface |
| `heston.py` | Heston and Bates prices and calibration |
| `report.py`, `dashboard.html`, `cli.py` | Published results and commands |

## Deployment

GitHub Actions runs linting, type checks and tests on every push. A second workflow downloads the chain while
the market is open each weekday, refits everything and publishes the dashboard to GitHub Pages. If it fails,
the previous page stays online. GitHub pauses scheduled workflows in a public repo after 60 days without
activity; re-enable it from the Actions tab.

## Limits

- One chain is one moment. The table above describes a calm market on Christmas Eve; other days will differ,
  and the dashboard shows the latest one.
- The arbitrage check covers mid prices and ignores trading costs and dividends paid on known dates.
- A quarter of each day's variance is assumed to arrive overnight. This matters only for expiries that settle in
  the morning.
- Bates is limited to 12 jumps a year and the fit to all expiries sits at that limit. Without it, the fit turns
  jumps into many tiny moves that act like a second diffusion.
- The skew measure was chosen after seeing the data. At the forward itself, short-dated smiles are flatter
  than either model's; the skew that Heston lacks is further down.
- Yahoo Finance is free but unofficial, delayed, and can change or rate-limit without notice.

Educational project, not investment advice.

## References

- Gatheral and Jacquier (2014), *Arbitrage-Free SVI Volatility Surfaces*
- Lee (2004), *The Moment Formula for Implied Volatility at Extreme Strikes*
- Heston (1993), *A Closed-Form Solution for Options with Stochastic Volatility*
- Bates (1996), *Jumps and Stochastic Volatility*
- Lewis (2001), *A Simple Option Formula for General Jump-Diffusion and Other Exponential Lévy Processes*
- Albrecher, Mayer, Schoutens and Tistaert (2007), *The Little Heston Trap*
- Fang and Oosterlee (2008), *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions*
