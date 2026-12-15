"""Arms A0 and A1 of the LOCO benchmark: speed only, six P1 candidates, source-only selection, label firewall.

  A0_P1_REPLAY       P1 exactly: trains on source rows of grades 0..2 (3 output columns); inner objective is the
                     legacy P1 macro-F1 on rows of grades 0..2.
  A1_G3IN_OFFICIAL   trains on every labelled source row, grades 0..3 (4 output columns; a grade absent from a
                     training set has probability 0); inner objective is the official F1 on all labelled rows.

Both arms use leave-one-source-cohort-out inner selection, P1 'walk' class balance, a training-only StandardScaler,
lowest-grade argmax ties and earlier-candidate ties within 1e-12. Each candidate is refit on the three source cohorts
and predicts every row of the held-out cohort. Held-out labels are overwritten by FIREWALL before a fold function
sees them, and mutation_check() shows that random held-out labels change nothing.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

import benchmark_metrics as M
import p1_core as P1

CONFIGS = P1.CONFIGS
FIREWALL = -9
ARMS = ("A0_P1_REPLAY", "A1_G3IN_OFFICIAL")
N_CLASSES = {"A0_P1_REPLAY": 3, "A1_G3IN_OFFICIAL": 4}


def fit_predict_proba_k(config, Xtr, ytr, wtr, Xte, warned, k, seed=P1.SEED):
    """p1_core.fit_predict_proba generalised to k output columns (identical steps; bitwise equal for k = 3)."""
    scaler = StandardScaler().fit(Xtr)
    model = P1.make_model(config, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(scaler.transform(Xtr), ytr, sample_weight=wtr)
    warned[0] += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    proba = np.zeros((Xte.shape[0], k))
    proba[:, model.classes_.astype(int)] = model.predict_proba(scaler.transform(Xte))
    return proba


def train_mask(arm, y):
    if arm == "A0_P1_REPLAY":
        return np.isin(y, (0, 1, 2))
    if arm == "A1_G3IN_OFFICIAL":
        return np.isin(y, (0, 1, 2, 3))
    raise ValueError(arm)


def inner_official(X, y, site, subject, configs, warned, spy=None):
    """(n_configs, n_source_sites) leave-one-source-site-out official F1_0-2; source arrays only (all labelled 0..3)."""
    sites = np.unique(site)
    out = np.zeros((len(configs), sites.size))
    for c, config in enumerate(configs):
        for s, v in enumerate(sites):
            tr, va = site != v, site == v
            if spy is not None:
                spy.append(("inner", int(v), int(tr.sum()), int(va.sum())))
            proba = fit_predict_proba_k(config, X[tr], y[tr], P1.train_weights(y[tr], subject[tr], "walk"), X[va],
                                        warned, 4)
            conf = np.zeros((4, 4))
            np.add.at(conf, (y[va], proba.argmax(axis=1)), 1)
            out[c, s] = float(M.official_f1_012(conf))
    return out


def run_fold(arm, X, y_fw, cohort, subject, target, configs=CONFIGS, warned=None, spy=None):
    """One outer fold. `y_fw` must hold FIREWALL on every held-out row (checked). Returns source-only inner scores,
    the selected candidate index and the (n_target_rows, k) probabilities of every candidate."""
    if not np.all(y_fw[cohort == target] == FIREWALL):
        raise RuntimeError("FIREWALL_BREACH: held-out labels reached a fold function")
    return _fold_core(arm, X, y_fw, cohort, subject, target, configs, warned, spy)


def _fold_core(arm, X, y_fw, cohort, subject, target, configs=CONFIGS, warned=None, spy=None):
    """run_fold without the firewall assertion (used by run_fold and by the label-mutation receipt only)."""
    warned = [0] if warned is None else warned
    te = cohort == target
    src = (cohort != target) & train_mask(arm, y_fw)
    Xs, ys, cs, ss = X[src], y_fw[src], cohort[src], subject[src]
    if spy is not None:
        spy.append(("outer", int(target), int(src.sum()), int(te.sum()), sorted(np.unique(cs).tolist())))
    if arm == "A0_P1_REPLAY":
        inner = P1.inner_scores(Xs, ys, cs, ss, "walk", configs, warned)
    else:
        inner = inner_official(Xs, ys, cs, ss, configs, warned, spy)
    means = inner.mean(axis=1)
    selected = P1.select_config(means, list(range(len(configs))))
    wtr = P1.train_weights(ys, ss, "walk")
    k = N_CLASSES[arm]
    if arm == "A0_P1_REPLAY":
        proba = [P1.fit_predict_proba(c, Xs, ys, wtr, X[te], warned) for c in configs]
    else:
        proba = [fit_predict_proba_k(c, Xs, ys, wtr, X[te], warned, k) for c in configs]
    return {"inner": inner, "selected": int(selected), "proba": np.stack(proba), "n_train_rows": int(src.sum()),
            "train_grades_present": sorted(np.unique(ys).astype(int).tolist())}


def firewall_labels(label, cohort, target, fill=FIREWALL):
    y = np.asarray(label, dtype=np.int64).copy()
    y[cohort == target] = fill
    return y


def run_all(X, label, cohort, subject, n_cohorts=4, configs=CONFIGS, spy=None):
    """Both arms, all outer folds. Returns {arm: [fold dict per cohort index]} and the convergence-warning count."""
    warned = [0]
    out = {}
    for arm in ARMS:
        out[arm] = [run_fold(arm, X, firewall_labels(label, cohort, ci), cohort, subject, ci, configs, warned, spy)
                    for ci in range(n_cohorts)]
    return out, warned[0]


def mutation_check(X, label, cohort, subject, target, rng, configs=CONFIGS, reference=None):
    """Label-independence receipt: the same fold computed with random grades 0..3 in place of the firewall fill on
    held-out rows must give bitwise-identical inner scores, selection and probabilities. `reference` (optional) is the
    already computed firewall fold per arm. Uses no real held-out label."""
    res = {}
    for arm in ARMS:
        a = reference[arm] if reference is not None else \
            run_fold(arm, X, firewall_labels(label, cohort, target), cohort, subject, target, configs)
        mutated = firewall_labels(label, cohort, target)
        mutated[cohort == target] = rng.integers(0, 4, int((cohort == target).sum()))
        b = _fold_core(arm, X, mutated, cohort, subject, target, configs)
        res[arm] = bool(np.array_equal(a["proba"], b["proba"]) and a["selected"] == b["selected"]
                        and np.array_equal(a["inner"], b["inner"]))
    return res
