# Can a stock panel show that diversification is about to fail?

I built a three-stage diagnostic for dynamic coupling between stocks, worked out what each stage can and
cannot identify, and tested it on U.S. large caps from 2007 to 2024. I found no evidence that it predicts crises. On 62
stocks it gave a lead signal before 4 of 11 episodes, and arbitrary dates get the same signal about one time in five.

![Three panels. a: five versions of the data, each with a sketch of what it keeps within a day and from one day to the next, and the share of windows labelled systemic: 18.6% for observed returns, 0% when stocks are made independent, and 21 to 24% for three controls that keep same-day correlation. b: shifting the event calendar gives two leads out of 11 most often, and four or more 15% of the time. c: resampled differences between the diagnostic's AUC and that of four simple measures; 26 to 40% of resamples fall below zero and every interval includes zero.](figures/summary.png)

**a** The label disappears when the stocks are made independent, but not when only the dynamics are
destroyed. The test responds to correlation on the same day and cannot separate dynamic coupling from it. **b** Four leads out of eleven is an
ordinary result (p = 0.146). **c** No advantage over a simple risk measure is significant.

The paper is [paper/main.pdf](paper/main.pdf).

## The idea

Write the local dynamics of a window of returns as

```
X[t+1] - X[t] = B X[t] + noise,     B = D + C
```

where `D` is diagonal (each stock's own persistence) and `C` has a zero diagonal (one stock's past moving
another). The distance of the largest eigenvalue of the symmetric part of `B` from zero is the stability
margin. Diversification capacity is the effective rank of the forward covariance, `(sum s)^2 / sum s^2`
over its eigenvalues `s`.

The diagnostic has three stages:

1. **Slowing.** Has the lag-1 autocorrelation of the average return risen above its own recent past?
2. **Localization.** Is the off-diagonal part of `B` larger than in panels where each stock's history has
   been shifted by a random amount?
3. **Mechanism.** Does the diagonal of `B` line up with the leading mode, as it would under a slowing
   common factor?

Stage 2 uses returns with the market average removed. Stages 1 and 3 use raw returns.

## What is proved

Each result holds under the assumptions stated with it in the paper.

| | Result |
|---|---|
| Theorem 1 | An exact formula for how capacity changes with the stability margin. Along the path studied it falls at all long enough horizons; at short horizons it can rise. |
| Theorem 2 | Two systems can share volatility, correlation, margin and the autocorrelation of the mean while only one is coupled. A one-factor model has a feedback twin with the same covariance and the same `B`; the two differ from lag two on. |
| Theorem 3 | The localization test has exact size when the stocks are independent and each series keeps its law under circular shifts. Near a unit root it can reject far too often. |
| Theorem 4 | With one slowing factor and equal noise, the stage 3 statistic is at least `2 sqrt(a)/(1 + a)`, `a = (1 - 2b)(1 - b)^2`, where `b < 1/2` is the largest share of one stock in the squared loadings. Feedback can give it any value. |
| Theorem 5 | If an unstable mode accounts for a small share of equity variance, no test in the stated class gains much power from equity data. |

The converse of Theorem 4 fails: several slowing factors push the statistic down with no feedback at all
([analysis/fix13_rho_factors.py](analysis/fix13_rho_factors.py)). A low value is not evidence for coupling.

## What the data show

U.S. large caps, 4,528 trading days, 120-day windows every 5 days.

| Question | Answer |
|---|---|
| Does the label vanish when assets are independent? | Yes: 18.6% of windows becomes 0.0% (66-stock panel). |
| Does it isolate dynamic coupling? | No. Three controls without cross-asset dynamics beyond ten days are labelled 20.9%, 23.2% and 23.8% of the time. |
| Does it lead crises? | 4 of 11 pre-specified episodes. Base rate 19.5% of all days; p = 0.146. |
| Did it see 2008? | No. The prediction fixed for 2007–09 failed. |
| Does it separate pre-event windows better than simple measures? | Not significantly. AUC 0.623 against 0.587 for realized volatility. Resampling 60-day blocks gives a 95% interval for the difference of −0.25 to +0.31. |
| Does a trading rule built on it help? | No. Long/flat Sharpe ratio 0.37 against 0.45 for buy-and-hold, before costs. |

Synthetic experiments, where the truth is known, are kept separate in the paper: there the calibrated
label cuts false alarms on independent persistent series from 41.6% to 0.6%.

## Limits

- The 62 stocks all survived to 2024, so Lehman, Bear Stearns and Washington Mutual are missing. This is
  one market and one period.
- The thresholds and events were fixed before the evaluation, but were not registered with a public
  timestamp.
- The released pipeline removes the market component before shifting. That order keeps the test's size at
  60 stocks with little persistence and fails badly on small panels (with 24 independent stocks it can
  always reject) and on very persistent series (at autocorrelation 0.95 and 62 independent stocks it
  rejects 48% of the time at a nominal 5%). Shift first, then residualize, if you use this elsewhere; even
  that order is not exact for persistent series
  ([analysis/fix12_residualization_size.py](analysis/fix12_residualization_size.py),
  [analysis/fix14_wraparound_size.py](analysis/fix14_wraparound_size.py)).
- Stage 3 is uncertain for every episode, so the paper makes no claim about which mechanism caused any of
  them.

This is research on a statistical method. It is not investment advice.

## Run it

```bash
pip install -r requirements.txt
python repro/run_all_checks.py          # about 10 seconds
python repro/run_all_checks.py --slow   # also reruns the simulation studies, about 6 minutes
python -m pytest
python plots.py                         # redraws every figure in the paper
```

`run_all_checks.py` reruns the analyses that work from the shipped data, requires the outputs to match
byte for byte, and compares the numbers in the paper with those outputs.

## Where the numbers come from

[numbers_ledger.tsv](numbers_ledger.tsv) lists the reported values with their source file and field.

| Script | Produces | Needs prices? |
|---|---|---|
| `results/canonical_us.py` | event table, 2007–09 regime, label rates | no |
| `analysis/fix11_event_base_rate.py` | base rate of the lead signal | no |
| `analysis/fix2_auc_ci.py` | AUC differences and intervals | no |
| `analysis/fix10_stage2_ablation.py` | results without stage 2 | no |
| `analysis/fix13_rho_factors.py` | the mechanism statistic for one and for several factors | no |
| `synthetic/scp_synthetic.py`, `analysis/fix7_wn.py`, `analysis/fix12_residualization_size.py`, `analysis/fix14_wraparound_size.py` | simulation studies | no |
| `replication/scp_full_us.py`, `analysis/fix3`, `fix4`, `fix8`, `fix9` | second panel (66 stocks), controls, trading rule | yes |

Prices came from Yahoo Finance and are not redistributed. The repository ships window-level statistics
only. `replication/scp_full_us.py` downloads the prices again; Yahoo revises adjusted prices, so that run
will be close but not identical. Details are in [repro/DATA_LINEAGE.md](repro/DATA_LINEAGE.md).

## What's here

```
paper/         the paper, its LaTeX source and figures
plots.py       draws every figure from the saved results; figstyle.py holds the shared style
analysis/      one script per analysis; composite.py holds the diagnostic itself
synthetic/     simulated panels with known mechanisms
replication/   downloads prices and rebuilds the second panel
data/          window-level statistics for the main panel
results/       saved outputs, and the script that checks them against the paper
repro/         release checks, seeds, data lineage, pinned versions
tests/         numerical checks of the theorems and of the released results
```

[CHANGES.md](CHANGES.md) lists what was corrected in each version.

To cite the paper: Singh, T. (2026). *Dynamic Coupling and Forward Diversification in Equity Markets: A Surrogate-Calibrated Operator Diagnostic*. Preprint.
https://github.com/tanish88f/dynamic-coupling-diagnostic

DOIs are reserved for the paper (10.6084/m9.figshare.35468986) and the code (10.6084/m9.figshare.35468989). They are not active yet,
so please cite this repository for now. See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper and its
figures are © Tanish Singh, available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
