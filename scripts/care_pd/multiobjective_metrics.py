"""Multi-objective search: per-cohort metrics, cross-cohort aggregation and the bounded O6 utility.

T3 metrics use rows of true grades 0..2 (legacy macro-F1, balanced accuracy, QWK, ordinal MAE, recalls), with the
official F1 on all labelled rows kept as a separate sensitivity. T4 metrics use all labelled rows (union, fixed-label
0..3 and official F1). Recall of a grade without support in a cohort is undefined, never 0 or 1; cross-cohort means
use cohorts where the value is defined. Worst-class sensitivity is the minimum over supported grades of the
equal-eligible-cohort mean recall. U = (F1n + BA + (1 + QWK)/2 + (1 - MAE/(K-1)) + WORST) / 5 lies in [0, 1].
"""
from __future__ import annotations

import numpy as np

import benchmark_metrics as M

K = 4
TASKS = ("T3", "T4")
K_TASK = {"T3": 3, "T4": 4}
GRADES = {"T3": (0, 1, 2), "T4": (0, 1, 2, 3)}


def recall(conf):
    """(..., 4) per-grade recall; NaN where the grade has no true support."""
    conf = np.asarray(conf, dtype=float)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    n = conf.sum(axis=-1)
    return np.divide(tp, n, out=np.full(np.shape(n), np.nan), where=n > 0)


def support(conf):
    return np.asarray(conf, dtype=float).sum(axis=-1)


def fixed_f1_0123(conf):
    """sklearn macro F1 with labels=[0,1,2,3] fixed, zero_division=0 (absent grade scores 0 and is averaged)."""
    return M.per_class_f1(conf)[..., :K].mean(axis=-1)


def severe_error_rate(conf):
    """Share of rows with |predicted - true| >= 2."""
    conf = np.asarray(conf, dtype=float)
    d = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]) >= 2
    n = conf.sum(axis=(-2, -1))
    return np.divide((conf * d).sum(axis=(-2, -1)), n, out=np.full(np.shape(n), np.nan), where=n > 0)


def grade3_f1(conf):
    """Per-class F1 of grade 3 where grade 3 has true support, else NaN."""
    conf = np.asarray(conf, dtype=float)
    f = M.per_class_f1(conf)[..., 3]
    return np.where(conf.sum(axis=-1)[..., 3] > 0, f, np.nan)


def pred3_share_all(conf):
    conf = np.asarray(conf, dtype=float)
    n = conf.sum(axis=(-2, -1))
    return np.divide(conf[..., :, 3].sum(axis=-1), n, out=np.full(np.shape(n), np.nan), where=n > 0)


def view(conf, task):
    """Rows of the task estimand: T3 drops true grade-3 rows (original P1 estimand); T4 keeps all labelled rows."""
    return M.restrict_true012(conf) if task == "T3" else np.asarray(conf, dtype=float)


def cell_metric_fns(task):
    """Per-cohort metrics of a task; every function takes the FULL all-labelled-rows confusion."""
    v = (lambda c: view(c, task))
    fns = {
        "official_f1_012": M.official_f1_012,
        "legacy_f1_012_rows012": M.legacy_p1_macro_f1,
        "balanced_accuracy": lambda c: M.balanced_accuracy(v(c)),
        "qwk": lambda c: M.qwk(v(c)),
        "ordinal_mae": lambda c: M.ordinal_mae(v(c)),
        "severe_error_rate": lambda c: severe_error_rate(v(c)),
    }
    for g in GRADES[task]:
        fns[f"recall_g{g}"] = (lambda c, g=g: recall(v(c))[..., g])
    if task == "T4":
        fns["union_macro_f1"] = M.official_f1_all
        fns["fixed_f1_0123"] = fixed_f1_0123
        fns["grade3_f1"] = grade3_f1
        fns["pred3_share_rows012"] = M.predicted3_share_true012
        fns["pred3_share_all"] = pred3_share_all
    return fns


PRIMARY_F1 = {"T3": "legacy_f1_012_rows012", "T4": "union_macro_f1"}
LINEAR_METRICS = {"T3": ("legacy_f1_012_rows012", "official_f1_012", "balanced_accuracy", "qwk", "ordinal_mae"),
                  "T4": ("union_macro_f1", "fixed_f1_0123", "official_f1_012", "balanced_accuracy", "qwk",
                         "ordinal_mae")}
OBJECTIVE_METRIC = {
    "T3": {"O1": "legacy_f1_012_rows012", "O2": "qwk", "O3": "ordinal_mae", "O4": "balanced_accuracy",
           "O5": "worst_class_sensitivity", "O6": "utility_o6"},
    "T4": {"O1": "union_macro_f1", "O1F": "fixed_f1_0123", "O2": "qwk", "O3": "ordinal_mae",
           "O4": "balanced_accuracy", "O5": "worst_class_sensitivity", "O6": "utility_o6"},
}
SIGN = {"ordinal_mae": -1.0, "severe_error_rate": -1.0, "brier": -1.0, "rps": -1.0, "nll": -1.0,
        "pred3_share_rows012": -1.0, "false_grade3_share_g3free": -1.0}


def sign(metric):
    return SIGN.get(metric, 1.0)


def eligible_mean(values):
    """values (..., n_cohorts) with NaN = undefined -> mean over defined cohorts; NaN if none."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    n = ok.sum(axis=-1)
    s = np.where(ok, v, 0.0).sum(axis=-1)
    return np.divide(s, n, out=np.full(np.shape(n), np.nan), where=n > 0)


def equal_mean(values):
    """values (..., n_cohorts) -> plain equal-cohort mean (NaN propagates: undefined if any cohort undefined)."""
    return np.asarray(values, dtype=float).mean(axis=-1)


def worst_class(recall_means, required):
    """recall_means: dict grade -> (...) eligible means; `required`: grades that must be defined. Min over required
    grades; NaN wherever any required grade mean is undefined."""
    arr = np.stack([np.asarray(recall_means[g], dtype=float) for g in required], axis=-1)
    bad = ~np.isfinite(arr).all(axis=-1)
    out = np.min(np.where(np.isfinite(arr), arr, np.inf), axis=-1)
    return np.where(bad, np.nan, out)


def utility(task, f1n, ba, qwk_, mae, worst):
    k1 = K_TASK[task] - 1
    return (np.asarray(f1n) + np.asarray(ba) + (1.0 + np.asarray(qwk_)) / 2.0 + (1.0 - np.asarray(mae) / k1)
            + np.asarray(worst)) / 5.0


def f1n(task, vals):
    """O6 F1 component from a dict of equal-cohort means."""
    if task == "T3":
        return np.asarray(vals["legacy_f1_012_rows012"])
    return 0.5 * (np.asarray(vals["union_macro_f1"]) + np.asarray(vals["fixed_f1_0123"]))


def cross_cohort(task, per_cohort, required_grades):
    """per_cohort: metric -> (..., n_cohorts). Returns equal-cohort means of the linear metrics, eligible-cohort recall
    means, worst-class sensitivity and the O6 utility (all (...))."""
    out = {}
    for m, v in per_cohort.items():
        if m.startswith("recall_g") or m == "grade3_f1":
            out[m] = eligible_mean(v)
        else:
            out[m] = equal_mean(v)
    rm = {g: out[f"recall_g{g}"] for g in GRADES[task]}
    out["worst_class_sensitivity"] = worst_class(rm, required_grades)
    out["utility_o6"] = utility(task, f1n(task, out), out["balanced_accuracy"], out["qwk"], out["ordinal_mae"],
                                out["worst_class_sensitivity"])
    return out


def brier_rows(P, y):
    Y = np.zeros_like(P)
    Y[np.arange(y.size), y] = 1.0
    return ((P - Y) ** 2).sum(axis=1)


def rps_rows(P, y, k=K):
    F = np.cumsum(P, axis=1)[:, :k - 1]
    Fy = (np.arange(k - 1)[None, :] >= y[:, None]).astype(float)
    return ((F - Fy) ** 2).sum(axis=1) / (k - 1)


NLL_FLOOR = 1e-6


def nll_rows(P, y):
    """Negative log-likelihood with a predeclared floor: probabilities clipped at 1e-6 and renormalized (one-hot
    cutpoint rules therefore score -log(1e-6 / (1 + 3e-6)) per wrong row)."""
    Q = np.clip(P, NLL_FLOOR, None)
    Q = Q / Q.sum(axis=1, keepdims=True)
    return -np.log(Q[np.arange(y.size), y])


def valid_simplex(P, atol=1e-9):
    P = np.asarray(P, dtype=float)
    return bool(np.all(np.isfinite(P)) and P.min() >= 0 and np.allclose(P.sum(axis=1), 1.0, atol=atol))
