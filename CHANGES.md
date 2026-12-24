# Changes

Later, same version: Theorem 3 no longer claims size control close to a unit root (new study
`analysis/fix14_wraparound_size.py`); Theorem 1 gained a long-horizon limit, Theorem 2 the lag at which the twins
differ, and Theorem 4 a sharper bound; the abstract no longer says that "no scalar summary" identifies the mechanism
and no longer attributes the 66-stock results to the 62-stock panel.

## 1.2 (December 2026)

The paper was rewritten, set in two columns and shortened from 39 to 9 pages, with seven new figures. While
revising it I compared every description in the text with the code that produced the numbers. **No reported
number changed.** These statements in earlier versions were wrong and are corrected:

- *Estimator.* The operator is plain ridge least squares. Earlier versions described a nuclear-norm
  estimator that no script uses.
- *Stage 1.* The autocorrelation is that of the raw equal-weighted average return. Earlier versions said it
  was computed on market residuals, whose cross-sectional average is zero by construction.
- *Theorem 2* now covers volatility, correlation, the margin and the autocorrelation of the mean together, and
  adds that a one-factor model has a feedback twin with the same covariance and operator.
- *Theorem 4* now has a finite-sample-size bound instead of a limit. A low mechanism statistic is no longer read as
  evidence for coupling: `analysis/fix13_rho_factors.py` (new) shows that several slowing factors lower it
  with no feedback present.
- *Simulated "coupling" processes* are several slowing baskets of stocks. Earlier versions described a
  nonlinear feedback model that is not in the code.
- *Theorem 5* is stated as the elementary bound it is, and as one possible reason for the 2007-09 miss.
- The event rule, the calm-window sample, the surrogate count and the horizon curves are now defined exactly.
- "Pre-registered" is now "pre-specified": nothing was registered publicly.

These claims were removed because no released file supports them: the comparison of window lengths on U.S.
data, the comparison of raw and residualized panels, a multiple-testing correction, and results for Indian stocks.

## 1.1 (December 2026)

- Added the base rate of the event-table label (`analysis/fix11_event_base_rate.py`). Four leads in
  eleven episodes is not distinguishable from chance (p = 0.146), and the abstract, Section 7 and the
  conclusion now say so.
- Added a size study of the localization test on residualized panels
  (`analysis/fix12_residualization_size.py`). The released order of operations keeps its size at the
  paper's panel dimensions but fails for small panels; a corrected order is given.
- Moved the paper into `paper/`, corrected a data path in `fix10_stage2_ablation.py`, and fixed the
  output of every script to UTF-8 with Unix line endings, so results match byte for byte on Windows.
- Removed a DOI that had been reserved for version 1.0 but was never registered.

No number reported in version 1.0 changed.

## 1.0 (September 2026)

First complete version. Not published.
