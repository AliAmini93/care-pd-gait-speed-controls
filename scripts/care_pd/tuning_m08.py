"""MultiROCKET units of the tuning analysis (CPU).

One unit is one training set: transform, scaler and every ridge fit see that training set only. All alphas share one
fitted transform. If a small nested training set lacks a grade, the classifier is fitted on the grades present and the
score of an absent grade is the constant -1.0.
"""
from __future__ import annotations

import numpy as np

import tuning_common as DC
import sequence_pipeline as PL


def ridge_scores_any(Xtr, ytr, wtr, Xev_list, alphas):
    """{alpha: [scores (n, 3) per evaluation matrix]}; class order (0, 1, 2)."""
    from sequence_multirocket import ScoreShapeError, ridge_fit_scores
    present = [int(c) for c in np.unique(ytr)]
    if present == [0, 1, 2]:
        return ridge_fit_scores(Xtr, ytr, wtr, Xev_list, alphas)
    if not present or min(present) < 0 or max(present) > 2:
        raise ScoreShapeError("FAILED_SCORE_SHAPE: training grades")
    out = {}
    if len(present) == 1:
        for a in alphas:
            res = []
            for X in Xev_list:
                s = np.full((X.shape[0], 3), -1.0)
                s[:, present[0]] = 1.0
                res.append(s)
            out[float(a)] = res
        return out
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Ztr = sc.transform(Xtr)
    Zev = [sc.transform(X) for X in Xev_list]
    for a in alphas:
        clf = RidgeClassifier(alpha=float(a)).fit(Ztr, ytr, sample_weight=wtr)
        if [int(c) for c in clf.classes_] != present:
            raise ScoreShapeError("FAILED_SCORE_SHAPE: classes_")
        res = []
        for Z in Zev:
            d = clf.decision_function(Z)
            if d.ndim != 1 or not np.isfinite(d).all():
                raise ScoreShapeError("FAILED_SCORE_SHAPE: binary decision values")
            s = np.full((Z.shape[0], 3), -1.0)
            s[:, present[0]], s[:, present[1]] = -d, d
            res.append(s)
        out[float(a)] = res
    return out


def sub_columns(n_features, fraction, seed):
    k = max(1, int(round(n_features * float(fraction))))
    return np.sort(np.random.default_rng(int(seed)).permutation(int(n_features))[:k])


def m08_unit(cfg, train_windows, y_train, eval_windows, run_seed):
    """cfg: {"L", "seed", "alphas", optional "sub_fraction", "sub_seed"}. Returns ({"logits": (n_alpha, n_eval, 3)
    raw decision scores[, "logits_sub": the same on a fixed random column subset]}, facts)."""
    from sequence_multirocket import MultiRocketTransform
    y_train = np.asarray(y_train)
    if (y_train < 0).any():
        raise DC.TuningError("PROTOCOL_VIOLATION: masked grade in an M08 training set")
    alphas = [float(a) for a in cfg["alphas"]]
    tf = MultiRocketTransform(int(cfg["seed"]), int(cfg["L"])).fit(train_windows, int(run_seed))
    Xtr = tf.walk_rows(train_windows)
    Xev = tf.walk_rows(eval_windows)
    w = PL.walk_weights(y_train)
    res = ridge_scores_any(Xtr, y_train, w, [Xev], alphas)
    out = {"logits": np.stack([res[a][0] for a in alphas])}
    facts = {"n_features": int(Xtr.shape[1]), "grades_present": [int(c) for c in np.unique(y_train)],
             "n_ridge_fits": len(alphas)}
    if cfg.get("sub_fraction"):
        cols = sub_columns(Xtr.shape[1], cfg["sub_fraction"], cfg["sub_seed"])
        r2 = ridge_scores_any(Xtr[:, cols], y_train, w, [Xev[:, cols]], alphas)
        out["logits_sub"] = np.stack([r2[a][0] for a in alphas])
        facts.update(n_features_sub=int(cols.size), n_ridge_fits=2 * len(alphas))
    return out, facts


def pseudo_proba_stack(scores):
    from sequence_multirocket import pseudo_proba
    return np.stack([pseudo_proba(s) for s in scores])
