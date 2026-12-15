"""Arm and contrast statistics on the paired participant bootstrap (pure functions).

Each arm is an (n, 3) probability matrix over the eligible walks, each walk predicted by its own outer fold, plus the
argmax (ties to the lowest grade; MultiROCKET native: argmax of the raw scores). Results hold per-cohort values, so
they belong in the restricted local store.
"""
from __future__ import annotations

import warnings

import numpy as np


import p0_core as P
import p1_core as Q
import sequence_metrics as MET

COHORTS = ("3DGait", "BMCLab", "PD-GaM", "T-SDU-PD")
RGB = (0, 2, 3)
BASE_METRICS = ("macro_f1", "balanced_accuracy", "ordinal_mae", "qwk")
SENS = ("sensitivity_grade0", "sensitivity_grade1", "sensitivity_grade2")
ALL_METRICS = BASE_METRICS + SENS
CHUNK = MET.CHUNK


def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _pct(d, q):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    return [float(v) for v in np.percentile(d, list(q))]


def metric_values(pooled):
    """pooled (..., 3, 3) -> {metric: (...)}; sensitivity split per grade."""
    out = {"macro_f1": P.macro_f1_conf(pooled), "balanced_accuracy": Q.balanced_accuracy_conf(pooled),
           "ordinal_mae": Q.ordinal_mae_conf(pooled), "qwk": MET.qwk_conf(pooled)}
    sens = MET.sensitivity_conf(pooled)
    for k in range(3):
        out[f"sensitivity_grade{k}"] = sens[..., k]
    return out


class Evaluator:
    """Fixed eligible rows, labels, cohorts and anonymous subjects; one draw set (counts per cohort)."""

    def __init__(self, y, cohort, subject, counts, name="extension_50k"):
        self.y, self.cohort, self.subject = np.asarray(y), np.asarray(cohort), np.asarray(subject)
        self.counts, self.name = counts, name
        self.masks = [self.cohort == c for c in range(4)]
        self.subjects = [np.unique(self.subject[m]) for m in self.masks]
        for c in range(4):
            if counts[c].shape[1] != self.subjects[c].size:
                raise ValueError("draw set does not match the participant counts")
        self.n_boot = counts[0].shape[0]
        self._absent = None

    def confs(self, pred, person=False):
        out = []
        for c in range(4):
            m = self.masks[c]
            cm = P.confusion_by_subject(self.y[m], np.asarray(pred)[m], self.subject[m], self.subjects[c])
            if person:
                tot = cm.sum(axis=(1, 2), keepdims=True)
                cm = np.divide(cm, tot, out=np.zeros_like(cm), where=tot > 0)
            out.append(cm)
        return out

    def stats(self, pred, person=False):
        """{metric: (point (4,), draws (n_boot, 4))} for one hard-prediction vector."""
        confs = self.confs(pred, person)
        pts = {m: np.empty(4) for m in ALL_METRICS}
        drs = {m: np.empty((self.n_boot, 4)) for m in ALL_METRICS}
        absent = np.zeros(4, dtype=int)
        for c in range(4):
            for k, v in metric_values(confs[c].sum(axis=0)).items():
                pts[k][c] = v
            for a in range(0, self.n_boot, CHUNK):
                pooled = np.einsum("bs,sij->bij", self.counts[c][a:a + CHUNK], confs[c])
                for k, v in metric_values(pooled).items():
                    drs[k][a:a + CHUNK, c] = v
                absent[c] += int((pooled.sum(axis=2) == 0).any(axis=1).sum())
        if self._absent is None and not person:
            self._absent = absent
        return {m: (pts[m], drs[m]) for m in ALL_METRICS}

    def absent_true_grade_draws(self):
        return {COHORTS[c]: int(self._absent[c]) for c in range(4)} if self._absent is not None else None


def _agg(point, draws, idx):
    p = point[list(idx)]
    d = draws[:, list(idx)]
    pm = float(p.mean()) if np.isfinite(p).all() else None
    dm = d.mean(axis=1)
    valid = np.isfinite(dm)
    return pm, dm, int(valid.sum())


def arm_block(st, n_boot):
    """Per metric: per-cohort point + 95% percentile interval + n_valid, and M / M_rgb_only."""
    out = {}
    for m, (pt, dr) in st.items():
        coh = {}
        for c, name in enumerate(COHORTS):
            d = dr[:, c]
            coh[name] = {"point": _f(pt[c]), "ci95": _pct(d, MET.Q_SECONDARY), "n_valid": int(np.isfinite(d).sum())}
        blk = {"per_cohort": coh, "n_total": int(n_boot)}
        for key, idx in (("M", range(4)), ("M_rgb_only", RGB)):
            pm, dm, nv = _agg(pt, dr, idx)
            blk[key] = {"point": pm, "ci95": _pct(dm, MET.Q_SECONDARY), "n_valid": nv}
        out[m] = blk
    return out


def classify_safe(point, ci, per_cohort, prefix=""):
    if point is None or ci is None or any(v is None for v in per_cohort):
        return prefix + "NOT_ESTIMABLE"
    return prefix + MET.classify(point, ci, per_cohort)


def contrast_block(st_a, st_b, n_boot, primary_metric=None, metrics=ALL_METRICS):
    """A - B per metric on the paired draws. The primary metric (if given) additionally gets the simultaneous
    99.375% interval, the locked outcome class and the batch-means Monte Carlo SE of each bound."""
    out = {}
    for m in metrics:
        pa, da = st_a[m]
        pb, db = st_b[m]
        coh = {}
        pc = []
        for c, name in enumerate(COHORTS):
            d = da[:, c] - db[:, c]
            p = _f(pa[c] - pb[c]) if np.isfinite(pa[c]) and np.isfinite(pb[c]) else None
            pc.append(p)
            coh[name] = {"point": p, "ci95": _pct(d, MET.Q_SECONDARY), "n_valid": int(np.isfinite(d).sum())}
        blk = {"per_cohort": coh, "n_total": int(n_boot)}
        for key, idx in (("M", range(4)), ("M_rgb_only", RGB)):
            ma, dma, _ = _agg(pa, da, idx)
            mb, dmb, _ = _agg(pb, db, idx)
            d = dma - dmb
            valid = np.isfinite(d)
            point = None if ma is None or mb is None else ma - mb
            e = {"point": point, "n_valid": int(valid.sum())}
            if valid.sum() == 0:
                e["status"] = "NOT_ESTIMABLE"
            else:
                e["ci95"] = _pct(d, MET.Q_SECONDARY)
            if key == "M":
                if m == primary_metric:
                    e["ci_simultaneous_99_375"] = _pct(d, MET.Q_PRIMARY) if valid.any() else None
                    e["class"] = classify_safe(point, e["ci_simultaneous_99_375"], pc)
                    e["mc_batch_means_se"] = batch_means_se(d[valid])
                else:
                    e["class"] = classify_safe(point, e.get("ci95"), pc, "EXPLORATORY_")
            blk[key] = e
        out[m] = blk
    return out


def batch_means_se(d, n_batches=10):
    """Descriptive Monte Carlo SE of each primary bound: SD over 10 contiguous batches / sqrt(10)."""
    d = np.asarray(d, dtype=float)
    if d.size < n_batches * 100:
        return None
    size = d.size // n_batches
    lo, hi = [], []
    for b in range(n_batches):
        q = np.percentile(d[b * size:(b + 1) * size], list(MET.Q_PRIMARY))
        lo.append(q[0])
        hi.append(q[1])
    return {"lower": float(np.std(lo, ddof=1) / np.sqrt(n_batches)),
            "upper": float(np.std(hi, ddof=1) / np.sqrt(n_batches)), "batches": n_batches, "draws_per_batch": size}


def per_seed_range(ev, hard_by_seed):
    """Descriptive seed sensitivity: walk macro-F1 M point of each seed's ensemble (no interval)."""
    vals = []
    for pred in hard_by_seed:
        pt = np.array([P.macro_f1_conf(ev.confs(pred)[c].sum(axis=0)) for c in range(4)])
        vals.append(float(pt.mean()))
    return {"M_macro_f1_by_seed": vals, "range": [min(vals), max(vals)] if vals else None}


def spearman_rows(a, b):
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 3 or np.unique(a).size < 2 or np.unique(b).size < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = stats.spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else None


def label_free_spearman(prob, cohort, speed, duration):
    """Per target cohort: Spearman(expected grade, S) and (expected grade, duration). No label input."""
    q = np.asarray(prob) @ np.arange(3)
    return {COHORTS[c]: {"vs_S": spearman_rows(q[cohort == c], speed[cohort == c]),
                         "vs_duration": spearman_rows(q[cohort == c], duration[cohort == c])} for c in range(4)}


def site_identifiability(features, cohort, subject):
    """p1_core.site_identifiability protocol (5-fold subject-grouped, balanced LR, chance 0.25) on the 3-column
    fusion features. A constant all-eligible label vector is passed, so no grade enters."""
    t_like = {"label": np.zeros(cohort.size, dtype=int), "cohort": np.asarray(cohort), "subject": np.asarray(subject)}
    r = Q.site_identifiability(t_like, {"F": np.asarray(features, float)}, arms=("F",))
    return {"balanced_accuracy_5fold_grouped": r["balanced_accuracy_5fold_subject_grouped"]["F"],
            "chance": r["chance"], "n_convergence_warnings": r["n_convergence_warnings"]}


def bmclab_occasion(y, subject, medication, probas, seed=20261103, n_boot=1000):
    import r8_core as R
    cells = R.build_cells(subject, medication, y)
    structure = R.cell_structure(cells, y)
    persons = cells["persons"]
    counts = R.draw_person_counts(len(persons), n_boot, seed)
    pts, drs = {}, {}
    for arm, proba in probas.items():
        pred = np.asarray(proba).argmax(axis=1)
        cp = R.cell_predictions(np.asarray(proba, float), cells)
        pts[arm], drs[arm] = {}, {}
        for kind in R.ESTIMANDS:
            if kind in R.WEIGHT_ESTIMANDS:
                pc = R.person_confusions(y, pred, R.estimand_weights(cells, kind), subject, persons)
            else:
                pc = R.cell_person_confusions(cells, cp["pred_mean" if kind == "C_cell_mean_proba" else "pred_vote"])
            point = pc.sum(axis=0)
            pooled = np.einsum("bs,sij->bij", counts, pc)
            pv = metric_values(point)
            dv = metric_values(pooled)
            pv["ordinal_mae"] = R.ordinal_mae(point)
            dv["ordinal_mae"] = R.ordinal_mae(pooled)
            pts[arm][kind], drs[arm][kind] = pv, dv
    est = {arm: {kind: {m: R.summary(pts[arm][kind][m], drs[arm][kind][m]) for m in ALL_METRICS}
                 for kind in R.ESTIMANDS} for arm in probas}
    con = {}
    for arm in probas:
        if arm == "S":
            continue
        con[f"{arm}_minus_S"] = {kind: {m: R.summary(
            (pts[arm][kind][m] - pts["S"][kind][m]) if np.isfinite(pts[arm][kind][m]) and np.isfinite(pts["S"][kind][m])
            else np.nan, drs[arm][kind][m] - drs["S"][kind][m]) for m in ALL_METRICS} for kind in R.ESTIMANDS}
    return {"structure": {k: structure[k] for k in ("n_people", "n_walks", "n_cells", "n_two_state_people",
                                                    "n_single_state_people")},
            "draw_set": {"generator": "r8_core.draw_person_counts(23, 1000, 20261103)", "n_draws": n_boot},
            "interval": "unadjusted 95% percentile (r8_core.summary); exploratory; no simultaneous interval",
            "estimands": est, "contrasts_vs_S": con}


def jsafe(o):
    """JSON-safe aggregate: numpy -> python, non-finite floats -> None."""
    if isinstance(o, dict):
        return {str(k): jsafe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsafe(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsafe(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return _f(o)
    return o
