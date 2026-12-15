"""Scoring of the full-population extension (pure functions on arrays).

All labelled walks (grades 0-3), hard decisions = argmax of the three-grade outputs (ties to the lowest grade).
Participant-cluster bootstrap: the 50,000 draws of the benchmark (search_constants.SEED_BOOT + cohort index), shared
by every arm, so every difference is paired. Cross-cohort values: the equal-cohort mean; a per-grade sensitivity is
averaged over the cohorts that contain the grade. Intervals: percentiles over the draws with a defined value; 95% for
every value, and the Bonferroni level over the seven primary OFF differences for those differences.

Metric names: OFF official F1 over grades 0-2 on all rows; UNI official F1 over all labels; FIX fixed four-grade F1;
LEG legacy P1 macro-F1; BA balanced accuracy; QWK quadratic weighted kappa; MAE ordinal mean absolute error;
S0-S3 sensitivity of each grade. A three-grade predictor never outputs grade 3, so S3 is 0 and FIX = 0.75 * OFF in
every cohort (fix_identity checks it).
"""
from __future__ import annotations

import numpy as np

import benchmark_metrics as M
import fullpop_scope as SC
import multiobjective_metrics as F
from fullpop_scope import FullPopError

T4FN = {"OFF": M.official_f1_012, "UNI": M.official_f1_all, "FIX": F.fixed_f1_0123, "LEG": M.legacy_p1_macro_f1,
        "BA": M.balanced_accuracy, "QWK": M.qwk, "MAE": M.ordinal_mae}
SENS = ("S0", "S1", "S2", "S3")


def pct(d, lo, hi):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    return [float(x) for x in np.percentile(d, [lo, hi])] if d.size else None


def block(point, draws, pc=None):
    out = {"point": float(point) if np.isfinite(point) else None, "ci95": pct(draws, 2.5, 97.5),
           "n_undefined_draws": int((~np.isfinite(np.asarray(draws, dtype=float))).sum())}
    if pc is not None:
        import common as C
        out["per_cohort"] = {c: (float(v) if np.isfinite(v) else None) for c, v in zip(C.COHORTS, pc)}
    return out


class T4Eval:
    """All labelled walks (grades 0-3) per cohort; bootstrap counts of the benchmark (seed + cohort index)."""

    def __init__(self, label, cohort, subject, n_boot, seed):
        self.n_boot = n_boot
        self.y, self.rows, self.subj, self.people, self.counts = [], [], [], [], []
        for c in range(4):
            te = np.flatnonzero(cohort == c)
            lab = np.isin(label[te], (0, 1, 2, 3))
            self.rows.append(lab)
            self.y.append(label[te][lab].astype(int))
            s = subject[te][lab]
            self.subj.append(s)
            self.people.append(np.unique(s))
            self.counts.append(M.cluster_counts(self.people[c].size, n_boot, seed + c))

    def confs(self, hard_by_cohort):
        out = []
        for c in range(4):
            h = np.asarray(hard_by_cohort[c])
            if h.shape != self.rows[c].shape:
                raise FullPopError("T4_ROW_COUNT")
            h = h[self.rows[c]].astype(int)
            if h.size and (h.min() < 0 or h.max() > 3):
                raise FullPopError("T4_LABEL_DOMAIN")
            out.append(M.confusion_by_group(self.y[c], h, self.subj[c], self.people[c]))
        return out

    def stats(self, hard_by_cohort):
        """{metric: (per-cohort points (4,), draws (n_boot, 4))}."""
        confs = self.confs(hard_by_cohort)
        out = {m: (np.empty(4), np.empty((self.n_boot, 4))) for m in list(T4FN) + list(SENS)}
        for c in range(4):
            tot = confs[c].sum(axis=0)
            dr = M.draws_conf(self.counts[c], confs[c])
            for m, fn in T4FN.items():
                out[m][0][c], out[m][1][:, c] = float(fn(tot)), fn(dr)
            rp, rd = F.recall(tot), F.recall(dr)
            for g in range(4):
                out[f"S{g}"][0][c], out[f"S{g}"][1][:, c] = rp[g], rd[:, g]
        return out


def agg(metric, values):
    """Sensitivities: mean over the cohorts that contain the grade; everything else: equal-cohort mean."""
    return F.eligible_mean(values) if metric in SENS else F.equal_mean(values)


def level(st):
    return {m: block(agg(m, p), agg(m, d), p) for m, (p, d) in st.items()}


def delta(sa, sb):
    """a - b on the same draws (a raw difference: for MAE a negative value favours a)."""
    return {m: block(agg(m, sa[m][0]) - agg(m, sb[m][0]), agg(m, sa[m][1]) - agg(m, sb[m][1]), sa[m][0] - sb[m][0])
            for m in sa if m in sb}


def hard_full(n_table, rows3, extra, p3, px):
    """Table-length hard decisions (argmax, ties to the lowest grade); rows outside T4 are ignored by T4Eval."""
    h = np.zeros(n_table, dtype=int)
    h[rows3] = np.asarray(p3).argmax(axis=1)
    h[extra] = np.asarray(px).argmax(axis=1)
    return h


def by_cohort(h, cohort):
    return [h[cohort == c] for c in range(4)]


def score(ev, hard_by_arm, cohort):
    """{arm: T4Eval stats} on the common draws."""
    return {a: ev.stats(by_cohort(h, cohort)) for a, h in hard_by_arm.items()}


def verdict(ci):
    if ci is None:
        return "NOT_ESTIMABLE"
    if ci[1] < 0:
        return "DECREMENT_DETECTED"
    if ci[0] > 0:
        return "INCREMENT_DETECTED"
    return "NO_DETECTED_DIFFERENCE"


def results(stats, why_not):
    """Levels of every produced arm, and every reported row: its contrast (95% intervals; the primary OFF difference
    also at the Bonferroni level, with its verdict), or the reason why it was not produced. why_not: {"arms": {arm:
    reason}, "rows": {row: reason}}; the reason of an arm comes first."""
    out = {"levels": {a: level(st) for a, st in stats.items()}, "rows": {}}
    lo, hi = SC.bonferroni_bounds()
    for row, (arm, comp, role) in SC.ROWS.items():
        why = why_not["arms"].get(arm) or why_not["arms"].get(comp) or why_not["rows"].get(row)
        if why is None and (arm not in stats or (comp is not None and comp not in stats)):
            why = "ARM_NOT_AVAILABLE"
        if why is not None:
            out["rows"][row] = {"role": role, "status": why}
            continue
        if comp is None:
            out["rows"][row] = {"role": role, "status": "PRODUCED"}
            continue
        d = delta(stats[arm], stats[comp])
        if role == "PRIMARY":
            m = SC.PRIMARY_METRIC
            ci = pct(agg(m, stats[arm][m][1]) - agg(m, stats[comp][m][1]), lo, hi)
            d[m]["ci_primary"] = ci
            d[m]["verdict"] = verdict(ci)
        out["rows"][row] = {"role": role, "status": "PRODUCED", "contrast": d}
    return out


def fix_identity(stats):
    """FIX = 0.75 * OFF in every cohort for a three-grade predictor scored on all four true grades."""
    return {a: bool(np.allclose(st["FIX"][0], 0.75 * st["OFF"][0], rtol=0, atol=1e-12)) for a, st in stats.items()}
