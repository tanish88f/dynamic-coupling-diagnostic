"""Minimal, dependency-free schemas for the released result JSONs.

Each schema is {key_path: type_or_predicate}. Validation is structural (keys present, types
correct, values in admissible ranges) — enough to catch a corrupted or truncated artifact
without pulling in a jsonschema dependency.
"""
Num = (int, float)


def _prob(x):
    return isinstance(x, Num) and 0.0 <= float(x) <= 1.0


def _auc(x):
    return isinstance(x, Num) and 0.0 <= float(x) <= 1.0


SCHEMAS = {
    "canonical_us.json": {
        "panel.N": lambda x: x == 62,
        "panel.T": lambda x: x == 4528,
        "panel.n_windows": lambda x: x == 882,
        "panel.WN": lambda x: isinstance(x, Num) and 1.5 < x < 2.5,
        "placebo_real.frozen_sign_rule": _prob,
        "placebo_real.hardened_3_5": _prob,
        "gfc.sustained_systemic_fraction": _prob,
        "gfc.zac_mean": lambda x: isinstance(x, Num),
        "events": lambda x: isinstance(x, list) and len(x) == 11
                            and all({"event", "timing", "zac_pre", "zac_coin"} <= set(e) for e in x),
    },
    "synthetic_results.json": {
        "config.N": lambda x: x == 60,
        "config.SEED": lambda x: x == 7,
        "config.NSUR": lambda x: x == 40,
        "table_locfix.phase_rand_placebo_systemic_rate.sign": _prob,
        "table_locfix.phase_rand_placebo_systemic_rate.surrogate": _prob,
        "table_locfix.idiosyncratic_false_systemic_rate.sign": _prob,
        "table_locfix.idiosyncratic_false_systemic_rate.surrogate": _prob,
        "table_locfix.genuine_vs_idiosyncratic_AUC.sign": _auc,
        "table_locfix.genuine_vs_idiosyncratic_AUC.surrogate": _auc,
        "table_retain": lambda x: isinstance(x, dict) and all(_auc(v) for v in x.values()),
        "table_confusion": lambda x: isinstance(x, dict)
                            and all(isinstance(v, Num) and -1 <= v <= 1 for v in x.values()),
    },
    "us_corroboration.json": {
        "panel.N": lambda x: isinstance(x, int) and x > 0,
        "placebo.hardened_3_5.real": _prob,
        "placebo.hardened_3_5.phase_rand": _prob,
        "placebo.hardened_3_5.block_shuffle": _prob,
        "c2.composite": _auc,
        "c2.n_pre": lambda x: x == 56,
        "c2.n_matched": lambda x: x == 465,
        "events": lambda x: isinstance(x, list) and len(x) == 11,
        "mechanism": lambda x: isinstance(x, dict) and len(x) == 11
                        and all({"rho_med", "ci", "P_rho_gt_half", "label"} <= set(v) for v in x.values()),
    },
    "fix2_auc_ci.json": {
        "n_pre": lambda x: x == 56,
        "n_matched": lambda x: x == 465,
        "auc.composite": _auc,
        "delong": lambda x: isinstance(x, dict) and len(x) == 4
                    and all({"diff", "se_delong", "ci95"} <= set(v) for v in x.values()),
        "block_bootstrap_60d_blocks": lambda x: isinstance(x, dict) and len(x) == 4,
    },
    "fix3_alignment.json": {
        "single_mode_misalignment.slope_c_h_by_angle_deg":
            lambda x: isinstance(x, dict) and all(isinstance(v, Num) for v in x.values()),
        "single_mode_misalignment.sign_flip_angle_deg": lambda x: x is None,
        "adversarial_random_multimode.frac_slope_nonpositive": lambda x: x == 0.0,
        "stability_enforced_regimes": lambda x: isinstance(x, dict) and len(x) == 3
                    and all(v.get("frac_slope_nonpositive") == 0.0 for v in x.values()),
        "empirical_window_angles.n_windows": lambda x: x == 882,
    },
    "fix4_surrogates.json": {
        "surrogates": lambda x: isinstance(x, list) and len(x) == 4
                        and all({"name", "rate", "preserves"} <= set(s) for s in x),
        "sigma_X_max_abs_error_coupling_frozen": lambda x: isinstance(x, Num) and abs(x) < 1e-12,
    },
    "fix7_wn.json": {
        "N": lambda x: x == 62,
        "by_ratio": lambda x: isinstance(x, dict) and len(x) == 4
                    and all(_prob(v["surrogate_fpr"]) for v in x.values()),
    },
    "fix10_stage2_ablation.json": {
        "placebo_separation": lambda x: isinstance(x, dict)
                    and {"real", "phase_randomized", "block_shuffle"} <= set(x)
                    and all({"FULL", "NO_S2"} <= set(v) for v in x.values()),
        "placebo_gap": lambda x: isinstance(x, dict) and {"FULL", "NO_S2"} <= set(x),
        "timing_identical": lambda x: isinstance(x, bool),
        "n_lead": lambda x: isinstance(x, dict) and x.get("FULL") == x.get("NO_S2"),
        "event_timing": lambda x: isinstance(x, dict)
                    and all(len(v) == 11 for v in x.values()),
    },
    "fix9_corrinnov.json": {
        "surrogate_count": lambda x: x == 60,
        "alpha": lambda x: x == 0.05,
        "validation.ar1_cross_sectional_corr": lambda x: isinstance(x, Num) and x > 0.80,
        "validation.sigma_offdiag_relative_error": lambda x: isinstance(x, Num) and 0 <= x < 0.15,
        "panels": lambda x: isinstance(x, list) and len(x) == 5
                    and all({"panel", "shift", "ci"} <= set(r) for r in x)
                    and all(_prob(r["shift"]["systemic_rate"]) for r in x),
        "synthetic": lambda x: isinstance(x, dict)
                    and {"genuine_coupling", "idiosyncratic"} <= set(x),
        "pivotality_scan": lambda x: isinstance(x, list) and len(x) == 6
                    and all({"W_over_n", "p_shift", "p_corr_innov"} <= set(r) for r in x),
        "summary.real_shift": _prob,
        "summary.corr_innov_null_shift_mean": _prob,
        "recalibration_verdict": lambda x: isinstance(x, str) and x.startswith("FAILED"),
        "statistic_decomposition": lambda x: isinstance(x, list) and len(x) == 5
                    and all({"tl", "froQ", "froF", "W_over_n"} <= set(r) for r in x),
        "decomposition_finding": lambda x: isinstance(x, str) and len(x) > 80,
    },
    "fix8_portfolio.json": {
        "benchmark_equalweight.ann_sharpe": lambda x: isinstance(x, Num),
        "long_flat_strategy.ann_sharpe": lambda x: isinstance(x, Num),
        "long_flat_strategy.time_in_market": _prob,
        "per_event_differential": lambda x: isinstance(x, dict) and len(x) >= 6,
    },
}


def get(obj, path):
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(path)
        cur = cur[part]
    return cur


def validate(name, obj):
    """Return list of failure strings ([] == valid)."""
    fails = []
    for path, pred in SCHEMAS[name].items():
        try:
            val = get(obj, path)
        except KeyError:
            fails.append(f"{name}: missing key {path}")
            continue
        try:
            ok = bool(pred(val))
        except Exception as e:
            ok = False
            val = f"{val!r} ({e})"
        if not ok:
            fails.append(f"{name}: {path} failed validation (value={val!r})")
    return fails
