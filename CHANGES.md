# Changes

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
