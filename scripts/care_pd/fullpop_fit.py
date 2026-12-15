"""Fit-once wrappers of the full-population extension. Pure functions: arrays in, arrays out; no file access.

Each wrapper fits exactly what the mirrored function of an earlier analysis fitted, predicts that analysis's own
evaluation rows with the same call shape, and then, in a separate call on the same fitted objects, predicts the extra
held-out walks (grade 3). A grade-3 walk is never in a training, scaling, imputation, transform-fit or selection set:
every training target passes _guard_train, which refuses any grade outside 0-2.

  mirrored function                                          wrapper
  p1_core.fit_predict_proba                                  fit_predict_multi
  tuning_units.fit_tab                                       tuning_fit_tab_multi
  biomech_fit.fit_tab                                        biomech_fit_tab_multi
  sequence_pipeline.multirocket_outer_fold + fuse            sequence_m08_fold (recorded alpha, no inner search)
  tuning_m08.m08_unit (all-grades path of ridge_scores_any)  tuning_m08_unit
  tuning_select.Sel._stack via fuse_outer                    tuning_stack

The modules of the sequence and tuning analyses import torch. This module does not: run_seed_p4p, run_seed_d,
walk_w, TAB_EXTRA and downstream_from_p1 are copies whose equality with the originals is a test
(tests/extension_fullpop_tests.py).
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np

from fullpop_scope import FullPopError

# = tuning_units.TAB_EXTRA = biomech_fit.GRID_EXTRA (equality is a test)
TAB_EXTRA = (
    ("LR_C10", "LR", {"C": 10.0}), ("LR_C01", "LR", {"C": 0.1}),
    ("RF_leaf50", "RF", {"min_samples_leaf": 50}), ("RF_leaf10", "RF", {"min_samples_leaf": 10}),
    ("HGB_L3_it100", "HGB", {"max_leaf_nodes": 3, "max_iter": 100, "min_samples_leaf": 50, "l2_regularization": 10.0}),
    ("HGB_L7_it50", "HGB", {"max_leaf_nodes": 7, "max_iter": 50, "min_samples_leaf": 50, "l2_regularization": 10.0}),
)


def tab_configs():
    """The six P1 configurations followed by the six extra ones (= tuning_units.tab_configs = biomech_fit.grid)."""
    import p1_core as Q
    base = {"LR": Q.LR_BASE, "RF": Q.RF_BASE, "HGB": Q.HGB_BASE}
    return list(Q.CONFIGS) + [(n, f, dict(base[f], **p)) for n, f, p in TAB_EXTRA]


def conf_by_name():
    return {c[0]: c for c in tab_configs()}


def walk_w(y):
    """= sequence_pipeline.walk_weights = p1_core.train_weights(y, zeros, 'walk') (scikit-learn 'balanced')."""
    import p1_core as Q
    y = np.asarray(y)
    return Q.train_weights(y, np.zeros(len(y)), "walk")


def run_seed_p4p(base, outer, slot, stream):
    """= sequence_pipeline.run_seed."""
    return int(base) + 100000 * int(outer) + 1000 * int(slot) + 10 * int(stream)


def run_seed_d(base_seed, regime, E, t=0):
    """= tuning_units.run_seed_d."""
    import tuning_splits as SP
    h = hashlib.sha256(f"p04d|{regime}|{SP.ekey(E)}|t{int(t)}|{int(base_seed)}".encode("ascii")).digest()
    return int.from_bytes(h[:4], "little")


def downstream_from_p1(p1):
    """= sequence_campaign.downstream_from_p1: fusion learner per held-out cohort, the speed choice of your P1 run."""
    import common as C
    return {i: p1["selected_configs"]["S"][s]["all"] for i, s in enumerate(C.COHORTS)}


# ================================================================================================ tabular
def fit_predict_multi(config, Xtr, ytr, wtr, Xte_list, warned, seed):
    """p1_core.fit_predict_proba fitted once; one predict call per evaluation matrix (an empty matrix gives (0, 3))."""
    import p1_core as Q
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(Xtr)
    model = Q.make_model(config, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(scaler.transform(Xtr), ytr, sample_weight=wtr)
    warned[0] += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    out = []
    for Xte in Xte_list:
        proba = np.zeros((Xte.shape[0], 3))
        if Xte.shape[0]:
            proba[:, model.classes_.astype(int)] = model.predict_proba(scaler.transform(Xte))
        out.append(proba)
    return out


def _guard_train(ytr):
    ytr = np.asarray(ytr)
    if (ytr < 0).any() or (ytr > 2).any():
        raise FullPopError("PROTOCOL_VIOLATION: masked or grade-3 row in a training set")
    return ytr


def _single(present, Xev_list):
    out = []
    for X in Xev_list:
        p = np.zeros((X.shape[0], 3))
        p[:, int(present[0])] = 1.0
        out.append(p)
    return out


def tuning_fit_tab_multi(config, Xtr, ytr, Xev_list, warned, seed):
    """tuning_units.fit_tab: single-grade rule, else p1_core.fit_predict_proba with walk weights."""
    ytr = _guard_train(ytr)
    present = np.unique(ytr)
    if present.size == 1:
        return _single(present, Xev_list)
    return fit_predict_multi(config, Xtr, ytr, walk_w(ytr), Xev_list, warned, seed)


def biomech_fit_tab_multi(config, Xtr, ytr, Xev_list, warned, seed, facts=None):
    """biomech_fit.fit_tab: a median imputer fitted on the training rows (keep_empty_features) when a NaN is present
    in the training rows or in an evaluation matrix, then p1_core.fit_predict_proba with walk weights. The rule is
    applied to the augmented evaluation set; on rows without NaN the imputer is the identity, so the original rows are
    unaffected. facts counts how often the extra rows alone switched the imputer on."""
    ytr = _guard_train(ytr)
    present = np.unique(ytr)
    if present.size == 1:
        return _single(present, Xev_list)
    orig_rule = bool(np.isnan(Xtr).any() or np.isnan(Xev_list[0]).any())
    if np.isnan(Xtr).any() or any(np.isnan(X).any() for X in Xev_list):
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(Xtr)
        Xtr = imp.transform(Xtr)
        Xev_list = [imp.transform(X) if X.shape[0] else X for X in Xev_list]
        if facts is not None:
            facts["imputer_used"] = facts.get("imputer_used", 0) + 1
            facts["imputer_added_by_extra_rows"] = facts.get("imputer_added_by_extra_rows", 0) + int(not orig_rule)
    import p1_core as Q
    w = Q.train_weights(ytr, np.zeros(ytr.size), "walk")
    return fit_predict_multi(config, Xtr, ytr, w, Xev_list, warned, seed)


# ================================================================================================ MultiROCKET
def _ridge(Xtr, ytr, wtr, Xev_list, alphas):
    """sequence_multirocket.ridge_fit_scores on the evaluation matrices that have rows (an empty one gives (0, 3)).
    Every alpha is an independent ridge fit on the same scaled rows, so a subset of the original alpha list gives the
    same scores."""
    from sequence_multirocket import ridge_fit_scores
    keep = [i for i, X in enumerate(Xev_list) if X.shape[0]]
    res = ridge_fit_scores(Xtr, ytr, wtr, [Xev_list[i] for i in keep], alphas)
    out = {}
    for a in alphas:
        lst = [np.zeros((0, 3)) for _ in Xev_list]
        for j, i in enumerate(keep):
            lst[i] = res[float(a)][j]
        out[float(a)] = lst
    return out


def sequence_m08_fold(outer, cohort, windows, y_src_all, S_feat, seed, L, alpha_star, stacker, x_windows, x_S, warned):
    """sequence_pipeline.multirocket_outer_fold at one setting with the recorded alpha_star (the inner alpha search is
    not repeated: its only output is that alpha), then sequence_pipeline.fuse with the recorded fusion learner.
    cohort/windows/y_src_all/S_feat: the grade 0-2 rows (target grades set to -1 by the caller).
    x_windows/x_S: extra held-out walks of the target cohort (possibly none).
    Returns the original-row outputs (native_raw, fused) and the extra-row outputs (x_native_raw, x_fused)."""
    import p1_core as Q
    from sequence_multirocket import ALPHA_FUSION, MultiRocketTransform
    sources = [c for c in range(4) if c != outer]
    tgt = np.flatnonzero(cohort == outer)
    nx = len(x_windows)
    oof, gen_t, gen_x = {}, {}, {}
    for slot, v in enumerate(sources):
        tr = np.flatnonzero(np.isin(cohort, [c for c in sources if c != v]))
        ho = np.flatnonzero(cohort == v)
        ytr = _guard_train(y_src_all[tr])
        tf = MultiRocketTransform(seed, L).fit([windows[i] for i in tr], run_seed_p4p(seed, outer, slot, 0))
        Xtr = tf.walk_rows([windows[i] for i in tr])
        Xev = [tf.walk_rows([windows[i] for i in ho]), tf.walk_rows([windows[i] for i in tgt])]
        Xev.append(tf.walk_rows(x_windows) if nx else np.zeros((0, Xtr.shape[1])))
        res = _ridge(Xtr, ytr, walk_w(ytr), Xev, [ALPHA_FUSION])[float(ALPHA_FUSION)]
        oof[v], gen_t[slot], gen_x[slot] = res[0], res[1], res[2]
        del tf, Xtr, Xev
    src = np.flatnonzero(np.isin(cohort, sources))
    ysrc = _guard_train(y_src_all[src])
    tf = MultiRocketTransform(seed, L).fit([windows[i] for i in src], run_seed_p4p(seed, outer, 3, 0))
    Xs, Xt = tf.walk_rows([windows[i] for i in src]), tf.walk_rows([windows[i] for i in tgt])
    Xx = tf.walk_rows(x_windows) if nx else np.zeros((0, Xs.shape[1]))
    a = float(alpha_star)
    raw, raw_x = _ridge(Xs, ysrc, walk_w(ysrc), [Xt, Xx], [a])[a]
    del tf, Xs, Xt, Xx
    # sequence_pipeline.fuse (neural=False): stacker on every source OOF row; target = mean over the 3 generator versions
    f_src = np.zeros((cohort.size, 3))
    for v in sources:
        f_src[np.flatnonzero(cohort == v)] = oof[v]
    X_src = np.column_stack([S_feat[src], f_src[src]])
    X_t = np.vstack([np.column_stack([S_feat[tgt], gen_t[s]]) for s in range(3)])
    X_x = np.vstack([np.column_stack([x_S, gen_x[s]]) for s in range(3)]) if nx else np.zeros((0, X_src.shape[1]))
    p_t, p_x = fit_predict_multi(conf_by_name()[stacker], X_src, ysrc, walk_w(ysrc), [X_t, X_x], warned, Q.SEED)
    fused = p_t.reshape(3, tgt.size, 3).mean(axis=0)
    fused_x = p_x.reshape(3, nx, 3).mean(axis=0) if nx else np.zeros((0, 3))
    return {"native_raw": raw, "fused": fused, "x_native_raw": raw_x, "x_fused": fused_x}


def tuning_m08_unit(cfg, train_windows, y_train, eval_windows, x_windows, run_seed, alphas):
    """tuning_m08.m08_unit for the needed alphas: transform fitted on the training walks with the unit's run seed, ONE
    walk_rows call over the unit's evaluation walks (as in the original), a separate call over the extra walks.
    Returns {alpha: (scores on the evaluation rows, scores on the extra rows)}. Only the all-grades path of
    ridge_scores_any is mirrored; any other case stops."""
    from sequence_multirocket import MultiRocketTransform
    y_train = _guard_train(y_train)
    if [int(c) for c in np.unique(y_train)] != [0, 1, 2]:
        raise FullPopError("M08_UNIT_GRADES_NOT_ALL_PRESENT")
    tf = MultiRocketTransform(int(cfg["seed"]), int(cfg["L"])).fit(train_windows, int(run_seed))
    Xtr = tf.walk_rows(train_windows)
    Xev = tf.walk_rows(eval_windows)
    Xx = tf.walk_rows(x_windows) if len(x_windows) else np.zeros((0, Xtr.shape[1]))
    res = _ridge(Xtr, y_train, walk_w(y_train), [Xev, Xx], [float(a) for a in alphas])
    return {float(a): (res[float(a)][0], res[float(a)][1]) for a in alphas}


def tuning_stack(name, S, y, src_rows_by_v, F_src_by_v, tgt_rows, F_tgt_by_v, x_S, F_x_by_v, warned, seed):
    """tuning_select.Sel._stack via fuse_outer: one stacker fit on [speed, generator scores] of the source rows
    (ascending row order); mean over the generator versions (sorted v) on the target rows; the same fit on the extras."""
    vs = sorted(src_rows_by_v)
    F = np.zeros((S.shape[0], 3))
    for v in vs:
        F[src_rows_by_v[v]] = F_src_by_v[v]
    src = np.sort(np.concatenate([src_rows_by_v[v] for v in vs]))
    ysrc = _guard_train(y[src])
    X_src = np.column_stack([S[src], F[src]])
    X_t = np.vstack([np.column_stack([S[tgt_rows], F_tgt_by_v[v]]) for v in vs])
    nx = x_S.shape[0]
    X_x = np.vstack([np.column_stack([x_S, F_x_by_v[v]]) for v in vs]) if nx else np.zeros((0, X_src.shape[1]))
    p_t, p_x = tuning_fit_tab_multi(conf_by_name()[name], X_src, ysrc, [X_t, X_x], warned, seed)
    out_t = p_t.reshape(len(vs), tgt_rows.size, 3).mean(axis=0)
    out_x = p_x.reshape(len(vs), nx, 3).mean(axis=0) if nx else np.zeros((0, 3))
    return out_t, out_x


def pseudo_proba(scores):
    from sequence_multirocket import pseudo_proba as pp
    return pp(scores) if np.asarray(scores).shape[0] else np.zeros((0, 3))
