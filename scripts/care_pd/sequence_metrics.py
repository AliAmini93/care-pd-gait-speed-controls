"""Walk-level metrics, the shared 50,000-draw paired participant bootstrap, intervals and outcome classes.

The draw set depends only on the fixed seed and the number of eligible participants per cohort. Its SHA-256 is checked,
so that another NumPy random stream is noticed. Reading note: the outcome class calls a positive difference an
IMPROVEMENT for every metric. For the ordinal mean absolute error a lower value is better, so read that class with the
opposite sign.
"""
from __future__ import annotations

import hashlib

import numpy as np

import p0_core as P
import p1_core as Q

SIZES = (40, 23, 30, 14)
N_BOOT = 50_000
SEED = 20261211
CHUNK = 10_000
FINGERPRINT = "ab1834e2c90fc17320e364b4c6231a332e356a846beb3ca0ab3f332a91a262dd"
Q_PRIMARY = (0.3125, 99.6875)
Q_SECONDARY = (2.5, 97.5)
MARGIN = 0.03
W_QWK = (np.arange(3)[:, None] - np.arange(3)[None, :]) ** 2 / 4.0


def qwk_conf(conf):
    conf = np.asarray(conf, dtype=float)
    n = conf.sum(axis=(-2, -1), keepdims=True)
    exp = np.einsum("...i,...j->...ij", conf.sum(-1), conf.sum(-2)) / np.where(n > 0, n, 1.0)
    den = (W_QWK * exp).sum(axis=(-2, -1))
    num = (W_QWK * conf).sum(axis=(-2, -1))
    return np.where(den > 1e-12, 1.0 - num / np.where(den > 1e-12, den, 1.0), np.nan)


def sensitivity_conf(conf):
    conf = np.asarray(conf, dtype=float)
    true = conf.sum(-1)
    return np.where(true > 0, np.diagonal(conf, axis1=-2, axis2=-1) / np.where(true > 0, true, 1.0), np.nan)


METRICS = {"macro_f1": P.macro_f1_conf, "balanced_accuracy": Q.balanced_accuracy_conf,
           "ordinal_mae": Q.ordinal_mae_conf, "qwk": qwk_conf}


def draw_set():
    counts = P.draw_counts(list(SIZES), N_BOOT, SEED)
    h = hashlib.sha256()
    for c in counts:
        h.update(np.ascontiguousarray(c, dtype="<i8").tobytes())
    fp = h.hexdigest()
    if fp != FINGERPRINT:
        raise RuntimeError("DRAW_SET_FINGERPRINT_MISMATCH")
    return counts, fp


def per_draw_metric(counts_c, conf_subj, metric, chunk=CHUNK):
    """(n_boot,) metric of pooled confusions for one cohort; chunked einsum (bitwise equal to unchunked)."""
    fn = METRICS[metric]
    out = []
    for a in range(0, counts_c.shape[0], chunk):
        out.append(fn(np.einsum("bs,sij->bij", counts_c[a:a + chunk], conf_subj)))
    return np.concatenate(out)


def arm_stats(counts, conf_by_cohort, metric="macro_f1"):
    """Point per cohort, per-draw matrix (n_boot, 4) and per-draw M (mean of the 4 cohorts; NaN if any NaN)."""
    pt = np.array([METRICS[metric](conf_by_cohort[c].sum(axis=0)) for c in range(4)], dtype=float)
    d = np.stack([per_draw_metric(counts[c], conf_by_cohort[c], metric) for c in range(4)], axis=1)
    return pt, d, d.mean(axis=1)


def contrast(counts, conf_a, conf_b, metric="macro_f1", primary=False):
    pa, da, ma = arm_stats(counts, conf_a, metric)
    pb, db, mb = arm_stats(counts, conf_b, metric)
    diff = ma - mb
    valid = np.isfinite(diff)
    n_valid = int(valid.sum())
    point_coh = pa - pb
    point_m = float(np.mean(pa) - np.mean(pb))
    res = {"metric": metric, "point_M": point_m, "point_by_cohort": point_coh.tolist(), "n_valid": n_valid,
           "n_total": int(diff.size)}
    if n_valid == 0:
        res["status"] = "NOT_ESTIMABLE"
        return res
    d = diff[valid]
    res["ci_secondary_95"] = np.percentile(d, list(Q_SECONDARY)).tolist()
    if primary:
        res["ci_primary_99_375"] = np.percentile(d, list(Q_PRIMARY)).tolist()
        res["class"] = classify(point_m, res["ci_primary_99_375"], point_coh)
    else:
        res["class"] = "EXPLORATORY_" + classify(point_m, res["ci_secondary_95"], point_coh)
    return res


def classify(point, ci, per_cohort):
    lo, hi = ci
    if lo > 0:
        c = "DETECTED_IMPROVEMENT"
        q = []
        if point >= MARGIN:
            q.append("POINT_BEYOND_STUDY_MARGIN")
        if sum(x >= 0 for x in per_cohort) < 3:
            q.append("HETEROGENEOUS")
    elif hi < 0:
        c = "DETECTED_DEGRADATION"
        q = []
        if point <= -MARGIN:
            q.append("POINT_BEYOND_STUDY_MARGIN")
        if sum(x <= 0 for x in per_cohort) < 3:
            q.append("HETEROGENEOUS")
    else:
        c = "INCONCLUSIVE"
        q = ["UPPER_BOUND_BELOW_MARGIN"] if hi < MARGIN else []
    return "+".join([c] + q)


def walk_conf_by_subject(y, pred, subject):
    subjects = np.unique(subject)
    return P.confusion_by_subject(y, pred, subject, subjects)
