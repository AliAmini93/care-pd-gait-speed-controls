"""Ordinal search II: confusion metrics and probability losses.

Re-exports the benchmark metric functions unchanged and adds the fixed-label 0..3 macro-F1 (an absent grade scores 0),
the share of rows predicted as grade 3, and per-participant sums of the Brier score, ranked probability score and
negative log-likelihood for the participant bootstrap.
"""
from __future__ import annotations

import numpy as np

import benchmark_metrics as FM

K = 4

per_class_f1 = FM.per_class_f1
official_f1_012 = FM.official_f1_012
official_f1_all = FM.official_f1_all
f1_0123_true_present = FM.f1_0123_true_present
restrict_true012 = FM.restrict_true012
remap_pred3_to_2 = FM.remap_pred3_to_2
filtered_f1_012 = FM.filtered_f1_012
filtered_remap_f1_012 = FM.filtered_remap_f1_012
legacy_p1_macro_f1 = FM.legacy_p1_macro_f1
balanced_accuracy = FM.balanced_accuracy
balanced_accuracy_012 = FM.balanced_accuracy_012
qwk = FM.qwk
qwk_012 = FM.qwk_012
ordinal_mae = FM.ordinal_mae
ordinal_mae_012 = FM.ordinal_mae_012
predicted3_share_true012 = FM.predicted3_share_true012
confusion_by_group = FM.confusion_by_group
people_weights = FM.people_weights
occasion_weights = FM.occasion_weights
cluster_counts = FM.cluster_counts
draws_conf = FM.draws_conf
pct = FM.pct
interval = FM.interval
summary = FM.summary


def fixed_f1_0123(conf):
    """Macro F1 over fixed labels=[0, 1, 2, 3], scoring absent labels as 0.0 (zero_division=0)."""
    conf = np.asarray(conf, dtype=float)
    return float(per_class_f1(conf)[..., :4].mean(axis=-1)) if conf.ndim == 2 else per_class_f1(conf)[..., :4].mean(axis=-1)


def predicted3_share_all(conf):
    """Share of all evaluated rows predicted as grade 3."""
    conf = np.asarray(conf, dtype=float)
    n = conf.sum(axis=(-2, -1))
    return np.divide(conf[..., :, 3].sum(axis=-1), n, out=np.full(np.shape(n), np.nan), where=n > 0)


CONF_METRICS = {
    "official_f1_all_labels": official_f1_all,
    "fixed_f1_0123": fixed_f1_0123,
    "official_f1_012": official_f1_012,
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
    "pred3_share_rows012": predicted3_share_true012,
    "pred3_share_all": predicted3_share_all,
}


def row_probability_losses(y, proba, eps=1e-12):
    """Per-row (multiclass_brier, ordinal_rps, multiclass_nll) for y in {0..3} and proba shape (n, 4)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(proba, dtype=float)
    p = np.clip(p, 0.0, 1.0)
    row_s = p.sum(axis=1, keepdims=True)
    p = np.where(row_s > 0, p / np.maximum(row_s, eps), 0.25)
    onehot = np.eye(K, dtype=float)[y]
    brier = np.sum((p - onehot) ** 2, axis=1)
    cdf_p = np.cumsum(p, axis=1)[:, :-1]
    cdf_y = np.cumsum(onehot, axis=1)[:, :-1]
    rps = np.mean((cdf_p - cdf_y) ** 2, axis=1)
    p_true = np.clip(p[np.arange(y.size), y], eps, 1.0)
    nll = -np.log(p_true)
    return brier, rps, nll


def prob_loss_by_group(y, proba, group, groups):
    """Return per-group (n_groups, 4) array: [sum_brier, sum_rps, sum_nll, total_weight]."""
    brier, rps, nll = row_probability_losses(y, proba)
    pos = {g: i for i, g in enumerate(groups)}
    out = np.zeros((len(groups), 4), dtype=float)
    idx = np.fromiter((pos[g] for g in group), dtype=np.int64, count=len(group))
    np.add.at(out, (idx, 0), brier)
    np.add.at(out, (idx, 1), rps)
    np.add.at(out, (idx, 2), nll)
    np.add.at(out, (idx, 3), 1.0)
    return out


def draws_prob_loss(counts, group_losses):
    """(n_boot, 3) bootstrap draws for [multiclass_brier, ordinal_rps, multiclass_nll]."""
    tot = np.einsum("bp,pj->bj", counts.astype(float), group_losses)
    denom = tot[:, 3:4]
    return np.divide(tot[:, :3], denom, out=np.full((tot.shape[0], 3), np.nan), where=denom > 0)
