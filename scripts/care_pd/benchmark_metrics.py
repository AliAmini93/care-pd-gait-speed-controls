"""Metric definitions on (..., 4, 4) confusion arrays [true grade, predicted grade], grades 0..3.

Five F1 conventions are kept as separate functions because they answer different questions:

  official_f1_012          CARE-PD task convention. Grades 0..2 that occur in y_true are averaged on ALL labelled
                           rows. A true grade-3 walk predicted k in {0,1,2} is a false positive of k.
  official_f1_all          union macro-F1: average over the labels present in y_true or y_pred.
  f1_0123_true_present     average over grades 0..3 present in y_true.
  filtered_f1_012          true grade-3 rows removed first, then the official labels rule.
  legacy_p1_macro_f1       P0/P1 convention: true grades 0..2 only, fixed labels (0,1,2), absent grade scores 0.

The fixed-label 0..3 macro-F1 is defined in search1_core, search2_metrics and multiobjective_metrics.
The official convention follows the evaluation code of TaatiTeam/CARE-PD at commit 9bc22b0
(classification_report with labels = [l for l in (0, 1, 2) if l in y_true]). Every metric is a pure function of
the pooled confusion, so the participant bootstrap applies to all of them. Grades are 0..3 everywhere; QWK is NaN
when its expected-disagreement denominator is <= 1e-12.
"""
from __future__ import annotations

import numpy as np

K = 4


def per_class_f1(conf):
    conf = np.asarray(conf, dtype=float)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    den = conf.sum(axis=-1) + conf.sum(axis=-2)
    return np.divide(2 * tp, den, out=np.zeros_like(den), where=den > 0)


def _masked_mean(values, mask):
    n = mask.sum(axis=-1)
    s = np.where(mask, values, 0.0).sum(axis=-1)
    return np.divide(s, n, out=np.full(np.shape(n), np.nan, dtype=float), where=n > 0)


def official_f1_012(conf):
    """sklearn macro F1 with labels = [l for l in (0,1,2) if l in y_true], all rows (true grade 3 included)."""
    conf = np.asarray(conf, dtype=float)
    f1 = per_class_f1(conf)[..., :3]
    present = conf.sum(axis=-1)[..., :3] > 0
    return _masked_mean(f1, present)


def official_f1_all(conf):
    """sklearn classification_report without labels: macro over labels present in y_true or y_pred."""
    conf = np.asarray(conf, dtype=float)
    present = (conf.sum(axis=-1) > 0) | (conf.sum(axis=-2) > 0)
    return _masked_mean(per_class_f1(conf), present)


def f1_0123_true_present(conf):
    """Sensitivity: macro F1 over grades 0..3 present in y_true, all rows."""
    conf = np.asarray(conf, dtype=float)
    return _masked_mean(per_class_f1(conf), conf.sum(axis=-1) > 0)


def restrict_true012(conf):
    """Rows with true grade 0..2 only (true grade-3 rows removed; predicted-3 columns kept as errors)."""
    conf = np.array(conf, dtype=float, copy=True)
    conf[..., 3, :] = 0.0
    return conf


def remap_pred3_to_2(conf):
    conf = np.array(conf, dtype=float, copy=True)
    conf[..., :, 2] += conf[..., :, 3]
    conf[..., :, 3] = 0.0
    return conf


def filtered_f1_012(conf):
    """Sensitivity M2: drop true grade-3 rows, then the official labels rule (predicted 3 = false negative)."""
    return official_f1_012(restrict_true012(conf))


def filtered_remap_f1_012(conf):
    """Sensitivity M3: drop true grade-3 rows and map predicted 3 -> 2, then the official labels rule."""
    return official_f1_012(remap_pred3_to_2(restrict_true012(conf)))


def legacy_p1_macro_f1(conf):
    """P0/P1 frozen macro-F1 over {0,1,2} (absent classes score 0, every class averaged) on rows true 0..2; a
    predicted grade 3 (A1 only; A0 cannot predict it) counts as a false negative. Equals p0_core.macro_f1_conf on
    3x3 confusions."""
    conf = np.asarray(conf, dtype=float)
    if conf.shape[-1] == 3:
        conf = np.pad(conf, [(0, 0)] * (conf.ndim - 2) + [(0, 1), (0, 1)])
    return per_class_f1(restrict_true012(conf))[..., :3].mean(axis=-1)


def balanced_accuracy(conf):
    """sklearn balanced_accuracy_score: mean recall over grades present in y_true (all rows)."""
    conf = np.asarray(conf, dtype=float)
    true = conf.sum(axis=-1)
    rec = np.divide(np.diagonal(conf, axis1=-2, axis2=-1), true, out=np.zeros_like(true), where=true > 0)
    return _masked_mean(rec, true > 0)


def balanced_accuracy_012(conf):
    return balanced_accuracy(restrict_true012(conf))


def qwk(conf):
    """Quadratic weighted kappa over grades 0..3 (= sklearn cohen_kappa_score(weights='quadratic', labels=[0..3]));
    NaN iff the expected-disagreement denominator is <= 1e-12."""
    conf = np.asarray(conf, dtype=float)
    k = conf.shape[-1]
    w = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2 / (k - 1) ** 2
    n = conf.sum(axis=(-2, -1), keepdims=True)
    exp = conf.sum(axis=-1)[..., :, None] * conf.sum(axis=-2)[..., None, :]
    exp = np.divide(exp, n, out=np.zeros_like(exp), where=n > 0)
    num = (w * conf).sum(axis=(-2, -1))
    den = (w * exp).sum(axis=(-2, -1))
    return np.where(den > 1e-12, 1.0 - np.divide(num, den, out=np.zeros_like(den), where=den > 1e-12), np.nan)


def qwk_012(conf):
    return qwk(restrict_true012(conf))


def ordinal_mae(conf):
    conf = np.asarray(conf, dtype=float)
    k = conf.shape[-1]
    d = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :])
    n = conf.sum(axis=(-2, -1))
    return np.divide((conf * d).sum(axis=(-2, -1)), n, out=np.full(np.shape(n), np.nan), where=n > 0)


def ordinal_mae_012(conf):
    return ordinal_mae(restrict_true012(conf))


def predicted3_share_true012(conf):
    """Share of true 0..2 rows predicted as grade 3 (how often grade-3 retention costs a 0..2 walk)."""
    c = restrict_true012(conf)
    n = c.sum(axis=(-2, -1))
    return np.divide(c[..., :, 3].sum(axis=-1), n, out=np.full(np.shape(n), np.nan), where=n > 0)


METRICS = {
    "official_f1_012": official_f1_012,
    "official_f1_all_labels": official_f1_all,
    "f1_0123_true_present": f1_0123_true_present,
    "filtered_f1_012": filtered_f1_012,
    "filtered_remap_f1_012": filtered_remap_f1_012,
    "legacy_p1_macro_f1_rows012": legacy_p1_macro_f1,
    "balanced_accuracy": balanced_accuracy,
    "balanced_accuracy_rows012": balanced_accuracy_012,
    "qwk": qwk,
    "qwk_rows012": qwk_012,
    "ordinal_mae": ordinal_mae,
    "ordinal_mae_rows012": ordinal_mae_012,
    "predicted3_share_rows012": predicted3_share_true012,
}


def confusion_by_group(y, pred, group, groups, k=K, weight=None):
    """(n_groups, k, k) confusion; `groups` fixes the row order; optional per-row weights."""
    pos = {g: i for i, g in enumerate(groups)}
    out = np.zeros((len(groups), k, k))
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=float)
    idx = np.fromiter((pos[g] for g in group), dtype=np.int64, count=len(group))
    np.add.at(out, (idx, np.asarray(y, int), np.asarray(pred, int)), w)
    return out


def people_weights(group):
    """Each person's rows sum to 1 (people-weighted evaluation)."""
    _, inv, cnt = np.unique(group, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]


def occasion_weights(group, occasion):
    """Each (person, occasion) cell sums to 1 (BMCLab medication-occasion sensitivity)."""
    keys = np.asarray([f"{g}|{o}" for g, o in zip(group, occasion)])
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]


def cluster_counts(n_people, n_boot, seed):
    """(n_boot, n_people) multinomial participant-cluster bootstrap counts (resampling people with replacement)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_people, size=(n_boot, n_people))
    out = np.zeros((n_boot, n_people), dtype=np.int32)
    np.add.at(out, (np.repeat(np.arange(n_boot), n_people), idx.ravel()), 1)
    return out


def draws_conf(counts, conf_people):
    """(n_boot, k, k) pooled confusion for one cohort: counts (B, P) x per-person confusion (P, k, k)."""
    return np.einsum("bp,pij->bij", counts.astype(float), conf_people)


def pct(draws, q):
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    return float(np.percentile(d, q))


def interval(draws, level):
    a = (1 - level) / 2 * 100
    lo, hi = pct(draws, a), pct(draws, 100 - a)
    return None if lo is None else [lo, hi]


def summary(point, draws, levels=(0.95,)):
    d = np.asarray(draws, dtype=float)
    out = {"point": None if not np.isfinite(point) else float(point),
           "n_undefined_draws": int((~np.isfinite(d)).sum())}
    for lv in levels:
        out[f"ci{int(round(lv * 1000)) / 10:g}".replace(".", "_")] = interval(d, lv)
    return out
