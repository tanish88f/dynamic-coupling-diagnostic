# Can a stock panel show that diversification is about to fail?

A three-stage diagnostic reads coupling between stocks from one-day-ahead dynamics. Theory says what each stage
can establish; on U.S. large caps from 2007 to 2024 it shows no early-warning skill.

![Three panels. a: for two stocks, the persistences for which two unconnected stocks can have a given same-day correlation; the region narrows as the correlation grows but always contains equal persistences. b: after a shock to one stock, a coupled and an uncoupled system with the same covariance respond differently stock by stock. c: the average of the two stocks responds identically.](figures/principle.png)

**Same-day covariance does not show coupling.** For any covariance matrix of returns there are a system with no
link from one stock to another and a system with such links that have the same covariance, the same stability
margin and the same market return. A statistic that reads only those cannot tell them apart.

The paper is [paper/main.pdf](paper/main.pdf).

## What is proved

| | Result, under the assumptions stated in the paper |
|---|---|
| Theorem 1 | Stationary one-step systems with covariance `G` are exactly `A = G^(1/2) K G^(-1/2)` with `\|K\| < 1`. So `G` cannot say whether stocks are coupled: an explicit coupled and uncoupled pair share `G`, the margin and the market return. |
| Theorem 2 | A one-factor model has a feedback twin with the same covariance and the same operator; the two differ from lag two on. |
| Theorem 3 | Along a stated path to instability, diversification capacity falls at long horizons; at short horizons it can rise. |
| Theorem 4 | For laws with a density, the circular-shift test has the right size for every statistic exactly when the law of the window is unchanged by shifting each column on its own. Same-day correlation alone can break that. |
| Theorem 5 | Under one common factor the mechanism statistic is positive for any loadings. If the largest share `b` of one stock in the squared loadings is below 1/2, it is at least `2 sqrt(a)/(1 + a)` with `a = (1-2b)(1-b)^2`. It can be as low as about 0.71 in a large panel, and feedback can give it any value. |

The matrix statements of Theorem 1(a) and (c), Theorem 4 on a finite sample space (part (b) when no shift fixes a
window) and the inequalities behind Theorem 5(a)-(c) are also proved in Lean 4 with Mathlib: [lean/](lean/).

## What the data show

U.S. large caps, 4,528 trading days, 120-day windows every 5 days.

| Question | Answer |
|---|---|
| Does the label vanish when stocks are made independent? | Yes: 18.6% of windows becomes 0.0% (66 stocks). |
| Does it isolate dynamic coupling? | No. Panels without lagged effects of one stock on another are labelled 23.2% and 23.8% of the time. |
| Does it lead crises? | 4 of 11 pre-specified episodes. A shifted calendar does as well or better 15% of the time. |
| Did it see 2008? | No. |
| Is it better than simple measures? | Not significantly: AUC 0.623 against 0.587 for realized volatility. |
| Does a trading rule built on it help? | No: Sharpe ratio 0.37 against 0.45 for buy and hold, before costs. |

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py          # analyses from the shipped data, the printed numbers, the figures
python reproduce.py --slow   # also the simulation studies (about ten minutes more)
python -m pytest             # numerical checks of the theorems
```

Each analysis is rerun and compared with its saved result, and the numbers printed in the paper are rebuilt
from the results. Four analyses need daily returns. Prices came from Yahoo Finance and are not redistributed:
`analysis/second_panel.py` downloads them again (needs pandas and yfinance); Yahoo revises adjusted prices, so
a new download gives close but not identical values.

## Files

| Path | Content |
|---|---|
| `paper/` | the paper, its LaTeX source and figures |
| `analysis/diagnostic.py` | the three-stage diagnostic |
| `analysis/` | one script per analysis; results go to `results/` |
| `data/`, `results/` | window-level statistics (no prices or returns) and saved results |
| `plots.py`, `figstyle.py` | the figures |
| `lean/` | Lean proofs |
| `reproduce.py`, `tests/` | checks |

Limits to keep in mind before using the diagnostic elsewhere: the released order of operations (market removed
before shifting) keeps the test's size for 60 stocks with little persistence and fails for small panels and very
persistent series (`analysis/size_order.py`, `analysis/size_persistence.py`); shift first. This is research on a
statistical method, not investment advice.

Version 2.0 replaces the two-asset example of earlier versions by Theorem 1, states the shift test's hypothesis
exactly, sharpens the mechanism theorem and drops the elementary layer bound. Claims withdrawn earlier stay
withdrawn: a nuclear-norm estimator, slowing measured on residuals, pre-registration (the episodes were
pre-specified, not registered), and reading a low mechanism statistic as evidence of coupling.

## Cite

Singh, T. (2026). *Dynamic Coupling and Forward Diversification in Equity Markets: A Surrogate-Calibrated
Operator Diagnostic*. Working paper, version 2.0. https://github.com/tanish88f/dynamic-coupling-diagnostic
(see [CITATION.cff](CITATION.cff)). DOIs are reserved for the paper (10.6084/m9.figshare.35468986) and the code
(10.6084/m9.figshare.35468989); they are not active yet, so please cite this repository for now.

## Licence

© 2026 Tanish Singh · Iowa State University. Code under the [MIT License](LICENSE); the paper and its figures
under [CC BY 4.0](paper/LICENSE.md).
