"""Multi-objective search: nested engine shared by T3 and T4.

Outer leave-one-cohort-out, inner leave-one-source-cohort-out, all preprocessing and calibration inside the training
rows. Capability requires every present training grade to be predicted for at least one training row of that grade.
Selectors O1..O5 take the best inner objective. O6 first applies non-inferiority guards against the anchor, then the
Pareto front, then the bounded utility. If nothing is eligible the anchor is used and recorded as a fallback.
Held-out labels are replaced by FIREWALL; label and feature mutation receipts are provided.
"""
from __future__ import annotations

import time

import numpy as np

import multiobjective_metrics as FMM
import multiobjective_models as FMOD
import multiobjective_recipes as R
import search1_models as FOM
import p1_core as P1

FIREWALL = -9
TIE_EPS = P1.TIE_EPS
K = 4
PARETO_TOL = 1e-12


def task_rows(task, y):
    return np.isin(y, (0, 1, 2)) if task == "T3" else np.isin(y, (0, 1, 2, 3))


def set_code(T, V=None):
    return 10 * int(T) + (9 if V is None else int(V))


def conf_of(y, pred, k=K):
    c = np.zeros((k, k))
    np.add.at(c, (np.asarray(y, int), np.asarray(pred, int)), 1)
    return c


def firewall_labels(label, cohort, target, fill=FIREWALL):
    y = np.asarray(label, dtype=np.int64).copy()
    y[cohort == target] = fill
    return y


class SetFitter:
    """All recipes of a task on one training set: generator fits, cross-fitted OOF predictions, the multi-objective
    cutpoint engine pass and failures are cached."""

    def __init__(self, task, X, y, cohort, subject, tr, ev, code, warned, stats):
        self.task, self.stats, self.code, self.warned = task, stats, code, warned
        self.Xtr, self.ytr = X[tr], np.asarray(y[tr], dtype=np.int64)
        self.ctr, self.str_ = cohort[tr], subject[tr]
        self.Xev = X[ev]
        if not np.isin(self.ytr, FMM.GRADES[task]).all():
            raise RuntimeError("TRAINING_LABEL_OUTSIDE_TASK_GRADES")
        self.present = np.unique(self.ytr).astype(int)
        self._gen, self._oof, self._engine = {}, {}, None

    def _fit_model(self, spec, Xtr, ytr, ctr, str_, Xs):
        kind = spec["kind"]
        w = FOM.train_weights(spec["weights"], ytr, str_, ctr)
        if kind == "p1":
            return FOM.P1Generator(R.CFG[spec["config"]]).fit_predict(Xtr, ytr, w, Xs, self.warned), {}
        if kind == "pom":
            m = FOM.POM(spec["lam"]).fit(Xtr, ytr, w)
            return [m.predict_proba(Z) for Z in Xs], {"beta": float(m.beta), "theta": [float(v) for v in m.theta]}
        raise ValueError(kind)

    def _engine_result(self):
        if self._engine is None:
            objs = sorted({R.GENERATORS[r["generator"]]["objective"] for r in R.RECIPES[self.task]
                           if R.GENERATORS[r["generator"]]["kind"] == "cutm"})
            try:
                self.stats["cut_engine_passes"] += 1
                res, info = FMOD.cut_engine(self.Xtr[:, 0], self.ytr, self.ctr, np.ones(self.ytr.size), self.task,
                                            objs)
                self._engine = ("ok", res, info)
            except FOM.FitFailure as e:
                self._engine = ("fail", str(e), None)
        return self._engine

    def _cut_rule(self, spec):
        kind, s = spec["kind"], self.Xtr[:, 0]
        if kind == "cutfo":
            return FOM.cut_search(s, self.ytr, self.ctr, np.ones(s.size), spec["objective"]), {}
        if kind == "cutm":
            e = self._engine_result()
            if e[0] == "fail":
                raise FOM.FitFailure(e[1])
            t = e[1][spec["objective"]]
            if t is None:
                raise FOM.FitFailure("CUT_NO_FEASIBLE_RULE")
            return t, {"grid": e[2]["grid"], "cuts": e[2]["cuts"]}
        if kind == "cutmbag":
            self.stats["cut_engine_passes"] += FMOD.BAG_B
            return FMOD.cut_bagged_m(s, self.ytr, self.ctr, self.str_, self.task, spec["objective"], self.code)
        if kind == "cutmcons":
            self.stats["cut_engine_passes"] += int(np.unique(self.ctr).size)
            return FMOD.cut_consensus(s, self.ytr, self.ctr, self.task, spec["objective"])
        raise ValueError(kind)

    def gen(self, key):
        if key not in self._gen:
            spec = R.GENERATORS[key]
            self.stats["generator_fits"] += 1
            try:
                if spec["kind"].startswith("cut"):
                    t, meta = self._cut_rule(spec)
                    P_tr = FOM.onehot(FOM.cut_predict(t, self.Xtr[:, 0]))
                    P_ev = FOM.onehot(FOM.cut_predict(t, self.Xev[:, 0]))
                    meta = {"cutpoints": [float(v) for v in t], **meta}
                else:
                    (P_tr, P_ev), meta = self._fit_model(spec, self.Xtr, self.ytr, self.ctr, self.str_,
                                                         [self.Xtr, self.Xev])
                self._gen[key] = ("ok", P_tr, P_ev, meta)
            except FOM.FitFailure as e:
                self._gen[key] = ("fail", str(e))
        g = self._gen[key]
        if g[0] == "fail":
            raise FOM.FitFailure(g[1])
        return g[1], g[2], g[3]

    def oof(self, key):
        if key not in self._oof:
            import search_constants as FC
            try:
                spec = R.GENERATORS[key]
                folds = FOM.crossfit_folds(self.str_, self.ctr, self.code, seed=FC.SEED_CROSSFIT)
                P = np.full((self.ytr.size, K), np.nan)
                for f in range(FOM.CROSSFIT_K):
                    self.stats["crossfit_generator_fits"] += 1
                    m = folds != f
                    (Pf,), _ = self._fit_model(spec, self.Xtr[m], self.ytr[m], self.ctr[m], self.str_[m],
                                               [self.Xtr[~m]])
                    P[~m] = Pf
                if not np.all(np.isfinite(P)):
                    raise FOM.FitFailure("OOF_INCOMPLETE")
                self._oof[key] = ("ok", P)
            except FOM.FitFailure as e:
                self._oof[key] = ("fail", str(e))
        o = self._oof[key]
        if o[0] == "fail":
            raise FOM.FitFailure("OOF_" + o[1])
        return o[1]

    def recipe(self, rec):
        temp_inv = None
        try:
            P_tr, P_ev, meta = self.gen(rec["generator"])
            meta = dict(meta)
            if rec["calibrator"]:
                self.stats["calibrator_fits"] += 1
                cal = FOM.Calibrator(rec["calibrator"]).fit(self.oof(rec["generator"]), self.ytr, self.ctr)
                C_tr, C_ev = cal.apply(P_tr), cal.apply(P_ev)
                if rec["calibrator"] == "temp":
                    temp_inv = bool(np.array_equal(C_tr.argmax(axis=1), P_tr.argmax(axis=1))
                                    and np.array_equal(C_ev.argmax(axis=1), P_ev.argmax(axis=1)))
                P_tr, P_ev = C_tr, C_ev
                meta["calibrator_params"] = [float(v) for v in cal.x]
            prior = FMOD.prevalence(self.ytr) if rec["decision"] == "prior" else None
            h_tr, h_ev = FMOD.decide(P_tr, rec["decision"], prior), FMOD.decide(P_ev, rec["decision"], prior)
        except FOM.FitFailure as e:
            return {"ok": False, "reason": str(e), "capable": False}
        if not FMM.valid_simplex(P_ev):
            return {"ok": False, "reason": "INVALID_PROBABILITIES", "capable": False}
        if self.task == "T3" and (h_ev.max(initial=0) > 2 or h_tr.max(initial=0) > 2 or np.any(P_ev[:, 3] != 0)):
            return {"ok": False, "reason": "T3_GRADE3_OUTPUT", "capable": False}
        capable = all(bool((h_tr[self.ytr == g] == g).any()) for g in self.present)
        return {"ok": True, "P_ev": P_ev, "h_ev": h_ev, "capable": capable, "meta": meta,
                "temp_argmax_invariant": temp_inv}


def inner_metrics(task, conf):
    """conf (..., 4, 4) inner validation confusions (task rows) -> dict metric -> (...)."""
    fns = FMM.cell_metric_fns(task)
    return {m: np.asarray(fn(conf), dtype=float) for m, fn in fns.items()}


def aggregates(task, inner_conf, ok_inner):
    """Per recipe: mean over the inner validation cohorts of each linear metric, eligible-cohort recall means,
    worst-class sensitivity and the O6 utility (NaN where any inner fit failed)."""
    vals = inner_metrics(task, inner_conf)
    bad = ~ok_inner.all(axis=1)
    per = {m: np.where(ok_inner, v, np.nan) for m, v in vals.items()}
    supp = inner_conf.sum(axis=-1)
    required = [g for g in FMM.GRADES[task] if (supp[..., g] > 0).any()]
    agg = FMM.cross_cohort(task, per, required)
    for m in agg:
        agg[m] = np.where(bad, np.nan, agg[m])
    agg["neg_ordinal_mae"] = -agg["ordinal_mae"]
    return agg, required


def objective_values(task, objective, agg):
    key = {"O1": FMM.PRIMARY_F1[task], "O1F": "fixed_f1_0123", "O2": "qwk", "O3": "neg_ordinal_mae",
           "O4": "balanced_accuracy", "O5": "worst_class_sensitivity", "O6": "utility_o6",
           "ANCHOR": "legacy_f1_012_rows012" if task == "T3" else "official_f1_012"}[objective]
    return agg[key]


def guards_ok(task, agg, i, a, required):
    """O6 source guardrails of recipe index i vs anchor index a (inner aggregates)."""
    g = R.O6_GUARDS[task]
    for m, tol in g.items():
        if m == "recall_each_grade":
            for gr in required:
                ci, ca = agg[f"recall_g{gr}"][i], agg[f"recall_g{gr}"][a]
                if not (np.isfinite(ci) and np.isfinite(ca) and ci >= ca - tol - 1e-12):
                    return False
        elif m == "ordinal_mae":
            ci, ca = agg[m][i], agg[m][a]
            if not (np.isfinite(ci) and np.isfinite(ca) and ci <= ca + tol + 1e-12):
                return False
        else:
            ci, ca = agg[m][i], agg[m][a]
            if not (np.isfinite(ci) and np.isfinite(ca) and ci >= ca - tol - 1e-12):
                return False
    return True


def pareto_front(task, agg, cand):
    crit = R.O6_PARETO[task]
    V = np.array([[agg[c][i] for c in crit] for i in cand], dtype=float)
    keep = []
    for x in range(len(cand)):
        dom = False
        for y in range(len(cand)):
            if x == y:
                continue
            if np.all(V[y] >= V[x] - PARETO_TOL) and np.any(V[y] > V[x] + PARETO_TOL):
                dom = True
                break
        if not dom:
            keep.append(cand[x])
    return keep


def select(task, spec, ids, agg, required, ok_inner, cap_inner, ok_final, cap_final, anchor_rid):
    """Source-only selection of one selector in one outer fold (see module docstring)."""
    pos = {rid: i for i, rid in enumerate(ids)}
    valid = {rid: bool(ok_inner[pos[rid]].all() and ok_final[pos[rid]]) for rid in spec["pool"]}
    capable = {rid: bool(cap_inner[pos[rid]].all() and cap_final[pos[rid]]) for rid in spec["pool"]}
    elig = [rid for rid in spec["pool"] if valid[rid] and (capable[rid] or not spec["capability_filter"])]
    obj = spec["objective"]
    fallback, cands = None, list(elig)
    if obj == "O6":
        a = pos[anchor_rid]
        feas = [pos[rid] for rid in elig if np.isfinite(agg["utility_o6"][pos[rid]])
                and all(np.isfinite(agg[c][pos[rid]]) for c in R.O6_PARETO[task])
                and guards_ok(task, agg, pos[rid], a, required)]
        front = pareto_front(task, agg, feas) if feas else []
        cands = [ids[i] for i in sorted(front)]
        vals = agg["utility_o6"]
        n_guard, n_front = len(feas), len(front)
    else:
        vals = objective_values(task, obj, agg)
        cands = [rid for rid in elig if np.isfinite(vals[pos[rid]])]
        n_guard = n_front = None
    best = None
    for rid in spec["pool"]:
        if rid in cands:
            if best is None or vals[pos[rid]] > vals[pos[best]] + TIE_EPS:
                best = rid
    if best is None:
        best = anchor_rid
        fallback = "NO_ELIGIBLE_RECIPE_ANCHOR_FALLBACK"
    return {"selected": best, "fallback": fallback, "n_eligible": len(elig), "n_pool": len(spec["pool"]),
            "n_objective_finite": len(cands) if obj != "O6" else None, "n_guard_feasible": n_guard,
            "n_pareto": n_front, "inner_objective": float(vals[pos[best]]) if np.isfinite(vals[pos[best]]) else None}


def anchor_engine_choice(task, ids, agg):
    vals = objective_values(task, "ANCHOR", agg)
    best = None
    for i, rid in enumerate(ids[:6]):
        if best is None or vals[i] > vals[ids.index(best)] + TIE_EPS:
            best = rid
    return best


def run_outer(task, X, y_fw, cohort, subject, T, recipes=None, spy=None, check_firewall=True):
    """One outer fold of one task: inner confusions (n_recipes, n_sources, 4, 4), validity, capability, held-out
    probabilities / hard grades of every recipe, every selector's choice and metadata."""
    recipes = R.RECIPES[task] if recipes is None else recipes
    te = cohort == T
    if check_firewall and not np.all(y_fw[te] == FIREWALL):
        raise RuntimeError("FIREWALL_BREACH: held-out labels reached a fold function")
    warned = [0]
    stats = {"generator_fits": 0, "crossfit_generator_fits": 0, "calibrator_fits": 0, "cut_engine_passes": 0}
    t0 = time.monotonic()
    rows = task_rows(task, y_fw) & (cohort != T)
    sources = [int(c) for c in np.unique(cohort) if c != T]
    ids = [r["id"] for r in recipes]
    nr, ns = len(recipes), len(sources)
    inner_conf = np.zeros((nr, ns, K, K))
    ok_inner = np.zeros((nr, ns), dtype=bool)
    cap_inner = np.zeros((nr, ns), dtype=bool)
    reasons, meta, temp_inv = {}, {}, []
    for j, V in enumerate(sources):
        tr = rows & (cohort != V)
        ev = rows & (cohort == V)
        if spy is not None:
            spy.append(("inner", int(T), int(V), sorted(np.unique(cohort[tr]).tolist()), int(tr.sum()), int(ev.sum())))
        sf = SetFitter(task, X, y_fw, cohort, subject, tr, ev, set_code(T, V), warned, stats)
        yv = np.asarray(y_fw[ev], dtype=np.int64)
        if not np.isin(yv, FMM.GRADES[task]).all():
            raise RuntimeError("INNER_VALIDATION_LABEL_OUTSIDE_TASK_GRADES")
        for i, rec in enumerate(recipes):
            r = sf.recipe(rec)
            if not r["ok"]:
                reasons[f"{rec['id']}|inner{V}"] = r["reason"]
                continue
            ok_inner[i, j], cap_inner[i, j] = True, r["capable"]
            inner_conf[i, j] = conf_of(yv, r["h_ev"])
            meta[f"{rec['id']}|inner{V}"] = r["meta"]
            if r["temp_argmax_invariant"] is not None:
                temp_inv.append(r["temp_argmax_invariant"])
    tr = rows
    if spy is not None:
        spy.append(("outer", int(T), None, sorted(np.unique(cohort[tr]).tolist()), int(tr.sum()), int(te.sum())))
    sf = SetFitter(task, X, y_fw, cohort, subject, tr, te, set_code(T), warned, stats)
    n_te = int(te.sum())
    P_T = np.zeros((nr, n_te, K))
    H_T = np.full((nr, n_te), -1, dtype=np.int64)
    ok_final = np.zeros(nr, dtype=bool)
    cap_final = np.zeros(nr, dtype=bool)
    for i, rec in enumerate(recipes):
        r = sf.recipe(rec)
        if not r["ok"]:
            reasons[f"{rec['id']}|final"] = r["reason"]
            continue
        ok_final[i], cap_final[i] = True, r["capable"]
        P_T[i], H_T[i] = r["P_ev"], r["h_ev"]
        meta[f"{rec['id']}|final"] = r["meta"]
        if r["temp_argmax_invariant"] is not None:
            temp_inv.append(r["temp_argmax_invariant"])
    agg, required = aggregates(task, inner_conf, ok_inner)
    anchor_rid = anchor_engine_choice(task, ids, agg)
    sel = {}
    for arm, spec in R.SELECTORS[task].items():
        if arm == "ANCHOR":
            continue
        if not set(spec["pool"]).issubset(ids):
            continue
        sel[arm] = select(task, spec, ids, agg, required, ok_inner, cap_inner, ok_final, cap_final, anchor_rid)
    return {"task": task, "T": int(T), "sources": sources, "ids": ids, "inner_conf": inner_conf,
            "ok_inner": ok_inner, "cap_inner": cap_inner, "ok_final": ok_final, "cap_final": cap_final,
            "P_T": P_T, "H_T": H_T, "selection": sel, "anchor_engine": anchor_rid, "required_grades": required,
            "reasons": reasons, "meta": meta, "temp_argmax_invariant_all": bool(all(temp_inv)) if temp_inv else None,
            "n_temp_checks": len(temp_inv), "n_convergence_warnings": warned[0], "fit_counts": stats,
            "seconds": round(time.monotonic() - t0, 2)}


def _sel(o):
    return {k: v["selected"] for k, v in o["selection"].items()}


def same_fold(a, b, outputs=True):
    """Bitwise equality of everything a fold returns that could carry information. `outputs=False` (feature mutation)
    skips held-out probabilities/grades/validity (they legitimately depend on held-out features) and compares fitted
    parameters (meta) instead."""
    ok = (np.array_equal(a["inner_conf"], b["inner_conf"]) and np.array_equal(a["ok_inner"], b["ok_inner"])
          and np.array_equal(a["cap_inner"], b["cap_inner"]) and np.array_equal(a["cap_final"], b["cap_final"])
          and _sel(a) == _sel(b) and a["anchor_engine"] == b["anchor_engine"])
    if outputs:
        ok = ok and np.array_equal(a["P_T"], b["P_T"]) and np.array_equal(a["H_T"], b["H_T"]) and \
            np.array_equal(a["ok_final"], b["ok_final"])
    else:
        ok = ok and a["meta"] == b["meta"]
    return bool(ok)


def label_mutation_fold(task, X, label, cohort, subject, T, seed, recipes=None):
    """Random grades 0..3 written over the held-out rows (firewall assertion bypassed): must be bitwise identical."""
    y = firewall_labels(label, cohort, T)
    rng = np.random.default_rng([int(seed), int(T), 3 if task == "T3" else 4])
    y[cohort == T] = rng.integers(0, 4, int((cohort == T).sum()))
    return run_outer(task, X, y, cohort, subject, T, recipes, check_firewall=False)


def feature_mutation_X(X, cohort, T, seed):
    """Random speeds (uniform 0.2-1.6 m/s, label-free) written over the held-out rows."""
    Xm = np.array(X, dtype=float, copy=True)
    rng = np.random.default_rng([int(seed), int(T)])
    Xm[cohort == T, 0] = rng.uniform(0.2, 1.6, int((cohort == T).sum()))
    return Xm
