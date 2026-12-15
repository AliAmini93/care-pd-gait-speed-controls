"""Ordinal search II: nested leave-one-cohort-out runner with seven source-only selectors.

A1_ANCHOR and C_OBJ_CONTROL use the six P1 configurations with the official and the union objective. The primary
selector uses all 36 recipes; four ablation selectors use subsets (ARM_SPECS). Ties prefer lower complexity, then
earlier registry order. The grade-3 guard requires at least one grade-3 prediction on source rows whenever grade 3
is in the source data; the six P1 configurations are exempt. Held-out labels are replaced by FIREWALL.
"""
from __future__ import annotations

import numpy as np

import search2_metrics as FM
import search2_models as MOD
import p1_core as P1

FIREWALL = -9
TIE_EPS = P1.TIE_EPS

ARM_SPECS = {
    "A1_ANCHOR": (tuple(range(6)), "inner_f1_012", False, "p1_order"),
    "C_OBJ_CONTROL": (tuple(range(6)), "inner_f1_all", False, "p1_order"),
    "PRIMARY_FULL_SELECTOR": (tuple(range(len(MOD.RECIPES))), "inner_f1_all", True, "complexity"),
    "ABL_WEIGHTING_ONLY": (tuple(range(12)), "inner_f1_all", True, "complexity"),
    "ABL_ORDINAL_ONLY": (tuple(list(range(6)) + list(range(12, 20)) + [34, 35]), "inner_f1_all", True, "complexity"),
    "ABL_DECISION_CAL_ONLY": (tuple(list(range(6)) + [20, 21, 22, 26, 27, 28, 29]), "inner_f1_all", True, "complexity"),
    "ABL_COMBINED_ORD_CAL": (tuple(list(range(6)) + [23, 24, 25, 30, 31, 32, 33]), "inner_f1_all", True, "complexity"),
}
ARMS = tuple(ARM_SPECS.keys())


def firewall_labels(label, cohort, target, fill=FIREWALL):
    y = np.asarray(label, dtype=np.int64).copy()
    y[cohort == target] = fill
    return y


def select_recipe(means, pool, eligible, tie_mode):
    """Select best recipe index from `pool` (respecting `eligible` when guard active).

    If all recipes in `pool` were ineligible (edge fallback), fall back to `pool` without guard so selection never
    returns None, while marking `fallback_used=True`.
    """
    cand = [i for i in pool if eligible[i]]
    fallback_used = False
    if not cand:
        cand = list(pool)
        fallback_used = True

    if tie_mode == "p1_order":
        best = None
        for i in cand:
            if best is None or means[i] > means[best] + TIE_EPS:
                best = i
        return int(best), fallback_used

    if tie_mode == "complexity":
        best_score = max(float(means[i]) for i in cand)
        near = [i for i in cand if means[i] >= best_score - TIE_EPS]
        best = min(near, key=lambda i: (MOD.RECIPES[i].complexity_rank, i))
        return int(best), fallback_used

    raise ValueError(tie_mode)


def _eval_inner_lodo(Xs, ys, cs, ss, warned, spy=None):
    """Source-only inner leave-one-source-cohort-out evaluation for all 36 recipes."""
    sites = np.unique(cs)
    n_r = len(MOD.RECIPES)
    inner_f1_all = np.zeros((n_r, sites.size), dtype=float)
    inner_f1_012 = np.zeros((n_r, sites.size), dtype=float)
    inner_fixed_f1 = np.zeros((n_r, sites.size), dtype=float)
    inner_qwk = np.zeros((n_r, sites.size), dtype=float)

    for s_idx, v in enumerate(sites):
        tr, va = cs != v, cs == v
        if spy is not None:
            spy.append(("inner", int(v), int(tr.sum()), int(va.sum()), sorted(np.unique(cs[tr]).tolist())))
        part_cache = {}
        for r_idx, recipe in enumerate(MOD.RECIPES):
            p_va, pred_va, _, _, _ = MOD.run_recipe_partition(
                recipe, Xs[tr], ys[tr], cs[tr], ss[tr], Xs[va], warned=warned, base_cache=part_cache
            )
            conf = np.zeros((4, 4), dtype=float)
            np.add.at(conf, (ys[va], pred_va), 1.0)
            inner_f1_all[r_idx, s_idx] = float(FM.official_f1_all(conf))
            inner_f1_012[r_idx, s_idx] = float(FM.official_f1_012(conf))
            inner_fixed_f1[r_idx, s_idx] = float(FM.fixed_f1_0123(conf))
            q = float(FM.qwk(conf))
            inner_qwk[r_idx, s_idx] = 0.0 if not np.isfinite(q) else q
    return {
        "inner_f1_all": inner_f1_all,
        "inner_f1_012": inner_f1_012,
        "inner_fixed_f1": inner_fixed_f1,
        "inner_qwk": inner_qwk,
    }


def run_fold(X, y_fw, cohort, subject, target, warned=None, spy=None):
    """One outer fold with strict target-label firewall."""
    if not np.all(y_fw[cohort == target] == FIREWALL):
        raise RuntimeError("FIREWALL_BREACH: held-out labels reached a fold function")
    return _fold_core(X, y_fw, cohort, subject, target, warned=warned, spy=spy)


def _fold_core(X, y_fw, cohort, subject, target, warned=None, spy=None):
    warned = [0] if warned is None else warned
    te = cohort == target
    src = (cohort != target) & np.isin(y_fw, (0, 1, 2, 3))
    Xs, ys, cs, ss = X[src], y_fw[src], cohort[src], subject[src]
    if spy is not None:
        spy.append(("outer", int(target), int(src.sum()), int(te.sum()), sorted(np.unique(cs).tolist())))

    inner = _eval_inner_lodo(Xs, ys, cs, ss, warned, spy=spy)

    outer_cache = {}
    n_r = len(MOD.RECIPES)
    n_te = int(te.sum())
    proba_all = np.zeros((n_r, n_te, 4), dtype=float)
    pred_all = np.zeros((n_r, n_te), dtype=np.int64)
    eligible = np.zeros(n_r, dtype=bool)
    src_pred3_counts = np.zeros(n_r, dtype=np.int64)
    diag_list = []

    for r_idx, recipe in enumerate(MOD.RECIPES):
        p_te, pred_te, _, pred_tr, diag = MOD.run_recipe_partition(
            recipe, Xs, ys, cs, ss, X[te], warned=warned, base_cache=outer_cache
        )
        proba_all[r_idx] = p_te
        pred_all[r_idx] = pred_te
        eligible[r_idx] = MOD.check_g3_preserved_on_source(recipe, ys, pred_tr)
        src_pred3_counts[r_idx] = int((pred_tr == 3).sum())
        diag_list.append(diag)

    selected = {}
    guard_fallback = {}
    for arm_name, (pool, obj_key, use_guard, tie_mode) in ARM_SPECS.items():
        means = inner[obj_key].mean(axis=1)
        elig_vec = eligible if use_guard else np.ones(n_r, dtype=bool)
        sel_idx, fb = select_recipe(means, pool, elig_vec, tie_mode)
        selected[arm_name] = sel_idx
        guard_fallback[arm_name] = fb

    return {
        "inner_f1_all": inner["inner_f1_all"],
        "inner_f1_012": inner["inner_f1_012"],
        "inner_fixed_f1": inner["inner_fixed_f1"],
        "inner_qwk": inner["inner_qwk"],
        "proba": proba_all,
        "pred": pred_all,
        "eligible": eligible,
        "src_pred3_counts": src_pred3_counts,
        "selected": selected,
        "guard_fallback": guard_fallback,
        "diag": diag_list,
        "n_train_rows": int(src.sum()),
        "train_grades_present": sorted(np.unique(ys).astype(int).tolist()),
    }


def run_all(X, label, cohort, subject, n_cohorts=4, spy=None):
    warned = [0]
    folds = [
        run_fold(X, firewall_labels(label, cohort, ci), cohort, subject, ci, warned=warned, spy=spy)
        for ci in range(n_cohorts)
    ]
    return folds, warned[0]


def mutation_check(X, label, cohort, subject, target, rng, reference=None):
    """Prove target labels cannot alter inner scores, eligibility, selection, probabilities, or hard predictions."""
    a = reference if reference is not None else run_fold(X, firewall_labels(label, cohort, target), cohort, subject, target)
    mutated = firewall_labels(label, cohort, target)
    mutated[cohort == target] = rng.integers(0, 4, int((cohort == target).sum()))
    b = _fold_core(X, mutated, cohort, subject, target)
    return bool(
        np.array_equal(a["proba"], b["proba"])
        and np.array_equal(a["pred"], b["pred"])
        and np.array_equal(a["inner_f1_all"], b["inner_f1_all"])
        and np.array_equal(a["inner_f1_012"], b["inner_f1_012"])
        and np.array_equal(a["eligible"], b["eligible"])
        and a["selected"] == b["selected"]
    )
