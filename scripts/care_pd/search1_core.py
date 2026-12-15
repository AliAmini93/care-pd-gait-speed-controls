"""Ordinal search I: nested engine.

Four outer leave-one-cohort-out folds. Inside each, every recipe is scored by leave-one-source-cohort-out: the inner
validation cohort is excluded from all training, weighting, cross-fitting, calibration and cutpoint search that
predicts it. Each recipe is then refit on the three source cohorts and predicts the held-out cohort, whose labels are
replaced by FIREWALL first. Selectors use inner scores only (mean over the three inner validation cohorts), with
registry order on ties within 1e-12. The grade-3 capability rule uses training rows only: when a training set holds
grade 3, the fitted rule must predict grade 3 for at least one of those rows, in every inner fit and in the final fit.
"""
from __future__ import annotations

import time

import numpy as np

import benchmark_metrics as M
import search1_models as FM
import search1_recipes as R
import p1_core as P1

FIREWALL = -9
TIE_EPS = P1.TIE_EPS
K = 4


def fixed_label_f1_0123(conf):
    """sklearn macro F1 with labels=[0,1,2,3] fixed and zero_division=0: a grade absent from both y_true and y_pred
    scores 0 and is still averaged."""
    return M.per_class_f1(conf)[..., :K].mean(axis=-1)


INNER_METRICS = ("union_macro_f1", "official_f1_012", "balanced_accuracy", "fixed_label_macro_f1_0123")
_INNER_FN = {"union_macro_f1": M.official_f1_all, "official_f1_012": M.official_f1_012,
             "balanced_accuracy": M.balanced_accuracy, "fixed_label_macro_f1_0123": fixed_label_f1_0123}


def set_code(T, V=None):
    return 10 * int(T) + (9 if V is None else int(V))


def conf_of(y, pred, k=K):
    c = np.zeros((k, k))
    np.add.at(c, (np.asarray(y, int), np.asarray(pred, int)), 1)
    return c


class SetFitter:
    """All recipes on one training set: generator fits, cross-fitted OOF predictions and failures are cached."""

    def __init__(self, X, y, cohort, subject, tr, ev, code, warned, stats=None):
        self.stats = {"generator_fits": 0, "crossfit_generator_fits": 0, "calibrator_fits": 0} if stats is None \
            else stats
        self.Xtr, self.ytr = X[tr], np.asarray(y[tr], dtype=np.int64)
        self.ctr, self.str_ = cohort[tr], subject[tr]
        self.Xev = X[ev]
        self.code = code
        self.warned = warned
        if not np.isin(self.ytr, (0, 1, 2, 3)).all():
            raise RuntimeError("TRAINING_LABEL_OUTSIDE_0_3")
        self._gen, self._oof = {}, {}

    def _fit(self, spec, Xtr, ytr, ctr, str_, Xs):
        kind = spec["kind"]
        if kind == "cut":
            s = Xtr[:, 0]
            if spec["bagged"]:
                t, info = FM.cut_bagged(s, ytr, ctr, str_, spec["objective"], self.code)
            else:
                t, info = FM.cut_search(s, ytr, ctr, np.ones(s.size), spec["objective"]), {}
            return [FM.onehot(FM.cut_predict(t, Z[:, 0])) for Z in Xs], {"cutpoints": [float(v) for v in t], **info}
        w = FM.train_weights(spec["weights"], ytr, str_, ctr)
        if kind == "p1":
            cfg = R.CFG.get(spec["config"]) or R.EXTRA_CFG[spec["config"]]
            return FM.P1Generator(cfg).fit_predict(Xtr, ytr, w, Xs, self.warned), {}
        if kind == "pom":
            m = FM.POM(spec["lam"]).fit(Xtr, ytr, w)
            return [m.predict_proba(Z) for Z in Xs], {"beta": float(m.beta)}
        if kind == "fh":
            m = FM.FrankHall().fit(Xtr, ytr, w, self.warned)
            return [m.predict_proba(Z) for Z in Xs], {}
        raise ValueError(kind)

    def gen(self, key):
        if key not in self._gen:
            self.stats["generator_fits"] += 1
            try:
                (P_tr, P_ev), meta = self._fit(R.GENERATORS[key], self.Xtr, self.ytr, self.ctr, self.str_,
                                               [self.Xtr, self.Xev])
                self._gen[key] = ("ok", P_tr, P_ev, meta)
            except FM.FitFailure as e:
                self._gen[key] = ("fail", str(e))
        g = self._gen[key]
        if g[0] == "fail":
            raise FM.FitFailure(g[1])
        return g[1], g[2], g[3]

    def oof(self, key):
        if key not in self._oof:
            try:
                folds = FM.crossfit_folds(self.str_, self.ctr, self.code)
                P = np.full((self.ytr.size, K), np.nan)
                for f in range(FM.CROSSFIT_K):
                    self.stats["crossfit_generator_fits"] += 1
                    m = folds != f
                    (Pf,), _ = self._fit(R.GENERATORS[key], self.Xtr[m], self.ytr[m], self.ctr[m], self.str_[m],
                                         [self.Xtr[~m]])
                    P[~m] = Pf
                if not np.all(np.isfinite(P)):
                    raise FM.FitFailure("OOF_INCOMPLETE")
                self._oof[key] = ("ok", P)
            except FM.FitFailure as e:
                self._oof[key] = ("fail", str(e))
        o = self._oof[key]
        if o[0] == "fail":
            raise FM.FitFailure("OOF_" + o[1])
        return o[1]

    def recipe(self, rec):
        has3 = bool((self.ytr == 3).any())
        try:
            P_tr, P_ev, meta = self.gen(rec["generator"])
            meta = dict(meta)
            if rec["calibrator"]:
                self.stats["calibrator_fits"] += 1
                cal = FM.Calibrator(rec["calibrator"]).fit(self.oof(rec["generator"]), self.ytr, self.ctr)
                P_tr, P_ev = cal.apply(P_tr), cal.apply(P_ev)
                meta["calibrator_params"] = [float(v) for v in cal.x]
            h_tr, h_ev = FM.decide(P_tr, rec["decision"]), FM.decide(P_ev, rec["decision"])
        except FM.FitFailure as e:
            return {"ok": False, "reason": str(e), "has3": has3, "capable": False}
        if not (np.all(np.isfinite(P_ev)) and np.allclose(P_ev.sum(axis=1), 1.0, atol=1e-9) and P_ev.min() >= 0):
            return {"ok": False, "reason": "INVALID_PROBABILITIES", "has3": has3, "capable": False}
        capable = (not has3) or bool((h_tr[self.ytr == 3] == 3).any())
        return {"ok": True, "P_ev": P_ev, "h_ev": h_ev, "has3": has3, "capable": capable, "meta": meta,
                "pred3_share_train": float((h_tr == 3).mean())}


def firewall_labels(label, cohort, target, fill=FIREWALL):
    y = np.asarray(label, dtype=np.int64).copy()
    y[cohort == target] = fill
    return y


def run_outer(X, y_fw, cohort, subject, T, recipes=None, spy=None, check_firewall=True):
    """One outer fold. Returns inner metrics (n_recipes, n_sources, n_metrics) in sorted source order, fit validity,
    capability, the final held-out probabilities/hard grades of every recipe, every selector's choice and metadata."""
    recipes = R.RECIPES if recipes is None else recipes
    te = cohort == T
    if check_firewall and not np.all(y_fw[te] == FIREWALL):
        raise RuntimeError("FIREWALL_BREACH: held-out labels reached a fold function")
    warned = [0]
    stats = {"generator_fits": 0, "crossfit_generator_fits": 0, "calibrator_fits": 0}
    t0 = time.monotonic()
    sources = [int(c) for c in np.unique(cohort) if c != T]
    nr, ns = len(recipes), len(sources)
    inner = np.full((nr, ns, len(INNER_METRICS)), np.nan)
    inner_conf = np.zeros((nr, ns, K, K))
    ok_inner = np.zeros((nr, ns), dtype=bool)
    cap_inner = np.zeros((nr, ns), dtype=bool)
    has3_inner = np.zeros(ns, dtype=bool)
    reasons, meta = {}, {}
    for j, V in enumerate(sources):
        tr = (cohort != T) & (cohort != V)
        ev = cohort == V
        if spy is not None:
            spy.append(("inner", int(T), int(V), sorted(np.unique(cohort[tr]).tolist()), int(tr.sum()), int(ev.sum())))
        sf = SetFitter(X, y_fw, cohort, subject, tr, ev, set_code(T, V), warned, stats)
        yv = np.asarray(y_fw[ev], dtype=np.int64)
        if not np.isin(yv, (0, 1, 2, 3)).all():
            raise RuntimeError("INNER_VALIDATION_LABEL_OUTSIDE_0_3")
        for i, rec in enumerate(recipes):
            r = sf.recipe(rec)
            has3_inner[j] = r["has3"]
            if not r["ok"]:
                reasons[f"{rec['id']}|inner{V}"] = r["reason"]
                continue
            ok_inner[i, j], cap_inner[i, j] = True, r["capable"]
            c = conf_of(yv, r["h_ev"])
            inner_conf[i, j] = c
            inner[i, j] = [float(_INNER_FN[m](c)) for m in INNER_METRICS]
            meta[f"{rec['id']}|inner{V}"] = r["meta"]
    tr = cohort != T
    if spy is not None:
        spy.append(("outer", int(T), None, sorted(np.unique(cohort[tr]).tolist()), int(tr.sum()), int(te.sum())))
    sf = SetFitter(X, y_fw, cohort, subject, tr, te, set_code(T), warned, stats)
    n_te = int(te.sum())
    P_T = np.zeros((nr, n_te, K))
    H_T = np.full((nr, n_te), -1, dtype=np.int64)
    ok_final = np.zeros(nr, dtype=bool)
    cap_final = np.zeros(nr, dtype=bool)
    has3_final = False
    pred3_train = np.full(nr, np.nan)
    for i, rec in enumerate(recipes):
        r = sf.recipe(rec)
        has3_final = r["has3"]
        if not r["ok"]:
            reasons[f"{rec['id']}|final"] = r["reason"]
            continue
        ok_final[i], cap_final[i] = True, r["capable"]
        P_T[i], H_T[i] = r["P_ev"], r["h_ev"]
        pred3_train[i] = r["pred3_share_train"]
        meta[f"{rec['id']}|final"] = r["meta"]
    ids = [rec["id"] for rec in recipes]
    sel = {}
    for arm, spec in R.SELECTORS.items():
        if not set(spec["pool"]).issubset(ids):
            continue
        sel[arm] = select(spec, ids, inner, ok_inner, cap_inner, has3_inner, ok_final, cap_final, has3_final)
    return {"T": int(T), "sources": sources, "ids": ids, "inner": inner, "inner_conf": inner_conf,
            "ok_inner": ok_inner, "cap_inner": cap_inner, "has3_inner": has3_inner, "ok_final": ok_final,
            "cap_final": cap_final, "has3_final": bool(has3_final), "P_T": P_T, "H_T": H_T, "selection": sel,
            "reasons": reasons, "meta": meta, "pred3_share_train_final": pred3_train,
            "n_convergence_warnings": warned[0], "fit_counts": stats, "seconds": round(time.monotonic() - t0, 2)}


def select(spec, ids, inner, ok_inner, cap_inner, has3_inner, ok_final, cap_final, has3_final):
    """Source-only selection for one selector in one outer fold (see module docstring)."""
    mi = INNER_METRICS.index(spec["objective"])
    pos = {rid: i for i, rid in enumerate(ids)}
    valid, capable = {}, {}
    for rid in spec["pool"]:
        i = pos[rid]
        valid[rid] = bool(ok_inner[i].all() and ok_final[i])
        capable[rid] = bool(all(cap_inner[i, j] for j in range(len(has3_inner)) if has3_inner[j])
                            and (cap_final[i] or not has3_final))
    elig = [rid for rid in spec["pool"] if valid[rid] and (capable[rid] or not spec["capability_filter"])]
    fallback = None
    if not elig:
        elig = [rid for rid in spec["pool"] if valid[rid]]
        fallback = "NO_CAPABLE_RECIPE_FILTER_RELAXED" if elig else "NO_VALID_RECIPE"
    best = None
    for rid in spec["pool"]:
        if rid in elig:
            m = inner[pos[rid], :, mi].mean()
            if best is None or m > inner[pos[best], :, mi].mean() + TIE_EPS:
                best = rid
    return {"selected": best, "fallback": fallback, "n_eligible": len(elig), "n_pool": len(spec["pool"]),
            "inner_mean_objective": None if best is None else float(inner[pos[best], :, mi].mean())}


def same_fold(a, b):
    """Bitwise equality of everything a fold returns that could carry information (NaN-aware for inner arrays)."""
    return bool(np.array_equal(a["inner"], b["inner"], equal_nan=True) and np.array_equal(a["P_T"], b["P_T"])
                and np.array_equal(a["H_T"], b["H_T"]) and np.array_equal(a["ok_inner"], b["ok_inner"])
                and np.array_equal(a["cap_inner"], b["cap_inner"]) and np.array_equal(a["ok_final"], b["ok_final"])
                and np.array_equal(a["cap_final"], b["cap_final"])
                and {k: v["selected"] for k, v in a["selection"].items()}
                == {k: v["selected"] for k, v in b["selection"].items()})


def mutation_fold(X, label, cohort, subject, T, seed, recipes=None):
    """The same fold with random grades 0..3 written over the held-out rows (firewall assertion bypassed): must be
    bitwise identical to the firewalled fold. Uses no real held-out label."""
    y = firewall_labels(label, cohort, T)
    rng = np.random.default_rng([int(seed), int(T)])
    y[cohort == T] = rng.integers(0, 4, int((cohort == T).sum()))
    return run_outer(X, y, cohort, subject, T, recipes, check_firewall=False)
