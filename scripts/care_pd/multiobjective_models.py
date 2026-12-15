"""Multi-objective search: exhaustive ordered-cutpoint engine, bagged and consensus rules, and decision rules.

cut_engine() evaluates every ordered cutpoint rule on one grid once and returns the optimum for each registered
source objective. cut_bagged_m() takes medians over participant-cluster bootstrap replicates; cut_consensus() takes
medians over source sites. Decisions: argmax, ordered median, rounded posterior mean and prior-shift.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

import benchmark_metrics as M
import multiobjective_metrics as FMM
import search1_models as FOM

K = 4
CUT_TIE = 1e-12
CUT_GRID = FOM.CUT_GRID
BAG_B = 20
CHUNK = 65536
FitFailure = FOM.FitFailure

ENGINE_OBJECTIVES = ("eq:primary_f1", "eq:fixed_f1", "eq:qwk", "eq:neg_mae", "eq:ba", "worst", "eq:utility",
                     "con:qwk", "con:primary_f1", "min:primary_f1", "min:qwk", "min:utility", "regret:utility")


def decide(P, rule, prior=None):
    P = np.asarray(P, dtype=float)
    if rule in ("argmax", "median"):
        return FOM.decide(P, rule)
    if rule == "mean":
        e = P @ np.arange(K, dtype=float)
        return np.clip(np.ceil(e - 0.5 - 1e-12), 0, K - 1).astype(np.int64)
    if rule == "prior":
        pi = np.asarray(prior, dtype=float)
        S = np.where(pi[None, :] > 0, P / np.where(pi > 0, pi, 1.0)[None, :], -np.inf)
        return S.argmax(axis=1).astype(np.int64)
    raise ValueError(rule)


def prevalence(y):
    return np.bincount(np.asarray(y, dtype=np.int64), minlength=K).astype(float) / max(1, len(y))


_COMB = {}


def _combos(G, r):
    key = (G, r)
    if key not in _COMB:
        _COMB[key] = np.array(list(combinations(range(G), r)), dtype=np.int32).reshape(-1, r)
    return _COMB[key]


def _tables(s, y, site, w, grid):
    sites = np.unique(site)
    S, G = sites.size, grid.size
    A = np.zeros((S, K, G))
    N = np.zeros((S, K))
    for si, st in enumerate(sites):
        for k in range(K):
            m = (site == st) & (y == k)
            if not m.any():
                continue
            ss, ww = s[m], w[m]
            o = np.argsort(ss, kind="mergesort")
            ss, ww = ss[o], ww[o]
            cw = np.concatenate([[0.0], np.cumsum(ww)])
            A[si, k] = cw[np.searchsorted(ss, grid, side="right")]
            N[si, k] = cw[-1]
    return A, N


def _site_values(conf, N, task):
    """conf (n, S, 4, 4) -> dict of per-site metric arrays (n, S) and per-site worst recall."""
    f1c = M.per_class_f1(conf)
    sup = N[None, :, :] > 0
    rec = np.divide(np.diagonal(conf, axis1=-2, axis2=-1), N[None, :, :], out=np.full(f1c.shape, np.nan),
                    where=sup)
    out = {"ba": M.balanced_accuracy(conf), "qwk": M.qwk(conf), "mae": M.ordinal_mae(conf), "rec": rec}
    if task == "T3":
        out["primary_f1"] = f1c[..., :3].mean(axis=-1)
        out["f1n"] = out["primary_f1"]
    else:
        out["primary_f1"] = M.official_f1_all(conf)
        out["fixed_f1"] = f1c[..., :K].mean(axis=-1)
        out["f1n"] = 0.5 * (out["primary_f1"] + out["fixed_f1"])
    out["worst_site"] = np.min(np.where(np.isfinite(rec), rec, np.inf), axis=-1)
    return out


def _values(conf, N, task, want):
    """Objective arrays (n,) for the requested engine objectives (NaN -> -inf), plus per-site utilities for regret."""
    sv = _site_values(conf, N, task)
    present = N.sum(axis=0) > 0
    pooled = conf.sum(axis=1)
    capable = np.ones(conf.shape[0], dtype=bool)
    for g in np.flatnonzero(present):
        capable &= pooled[:, g, g] > 0
    eq = {k: sv[k].mean(axis=-1) for k in ("primary_f1", "ba", "qwk", "mae", "f1n")}
    if task == "T4":
        eq["fixed_f1"] = sv["fixed_f1"].mean(axis=-1)
    rec_means = {g: FMM.eligible_mean(sv["rec"][..., g]) for g in np.flatnonzero(present)}
    worst = FMM.worst_class(rec_means, list(rec_means))
    util = FMM.utility(task, eq["f1n"], eq["ba"], eq["qwk"], eq["mae"], worst)
    u_site = FMM.utility(task, sv["f1n"], sv["ba"], sv["qwk"], sv["mae"], sv["worst_site"])
    floor = 1.0 / max(1, int(present.sum()))
    recall_ok = np.ones(conf.shape[0], dtype=bool)
    for g, v in rec_means.items():
        recall_ok &= np.nan_to_num(v, nan=-1.0) >= floor - 1e-12
    vals = {}
    for name in want:
        if name == "eq:primary_f1":
            v = eq["primary_f1"]
        elif name == "eq:fixed_f1":
            v = eq["fixed_f1"] if task == "T4" else eq["primary_f1"]
        elif name == "eq:qwk":
            v = eq["qwk"]
        elif name == "eq:neg_mae":
            v = -eq["mae"]
        elif name == "eq:ba":
            v = eq["ba"]
        elif name == "worst":
            v = worst
        elif name == "eq:utility":
            v = util
        elif name == "con:qwk":
            v = np.where(recall_ok, eq["qwk"], -np.inf)
        elif name == "con:primary_f1":
            v = np.where(recall_ok, eq["primary_f1"], -np.inf)
        elif name == "min:primary_f1":
            v = sv["primary_f1"].min(axis=-1)
        elif name == "min:qwk":
            v = sv["qwk"].min(axis=-1)
        elif name == "min:utility":
            v = u_site.min(axis=-1)
        elif name == "regret:utility":
            v = np.zeros(conf.shape[0])
        else:
            raise ValueError(name)
        v = np.asarray(v, dtype=float)
        vals[name] = np.where(capable & np.isfinite(v), v, -np.inf)
    return vals, np.where(capable[:, None] & np.isfinite(u_site), u_site, -np.inf)


def cut_engine(s, y, site, w, task, objectives, grid_size=CUT_GRID):
    """One exhaustive pass; returns {objective: (t1, t2, t3) or None (no feasible rule)} and {'grid': G, 'cuts': r}.
    Grade = #{t : s <= t}; t3 = -inf (2 cuts) when grade 3 is absent from the weighted training rows or task T3."""
    keep = w > 0
    s, y, site, w = s[keep], np.asarray(y[keep], dtype=np.int64), site[keep], w[keep]
    grid = FOM.cut_grid(s, grid_size)
    G = grid.size
    A, N = _tables(s, y, site, w, grid)
    three = task == "T4" and bool(N[:, 3].sum() > 0)
    r = 3 if three else 2
    idx = _combos(G, r)
    n = idx.shape[0]
    want = [o for o in objectives if o in ENGINE_OBJECTIVES]
    vals = {o: np.empty(n) for o in want}
    usite = np.empty((n, N.shape[0])) if "regret:utility" in want else None
    Nb = None
    for lo in range(0, n, CHUNK):
        sl = idx[lo:lo + CHUNK]
        if three:
            Aa, Ab, Ac = (A[:, :, sl[:, j]].transpose(2, 0, 1) for j in range(3))
            if Nb is None or Nb.shape != Ab.shape:
                Nb = np.broadcast_to(N[None], Ab.shape)
            conf = np.stack([Nb - Ac, Ac - Ab, Ab - Aa, Aa], axis=-1)
        else:
            Ab, Ac = (A[:, :, sl[:, j]].transpose(2, 0, 1) for j in range(2))
            if Nb is None or Nb.shape != Ab.shape:
                Nb = np.broadcast_to(N[None], Ab.shape)
            conf = np.stack([Nb - Ac, Ac - Ab, Ab, np.zeros_like(Ab)], axis=-1)
        v, us = _values(conf, N, task, want)
        for o in want:
            vals[o][lo:lo + CHUNK] = v[o]
        if usite is not None:
            usite[lo:lo + CHUNK] = us
    if usite is not None:
        best = np.max(usite, axis=0)
        ok = np.isfinite(best).all()
        reg = np.max(best[None, :] - usite, axis=1) if ok else np.full(n, np.inf)
        vals["regret:utility"] = np.where(np.isfinite(reg), -reg, -np.inf)
    out = {}
    for o in want:
        v = vals[o]
        mx = v.max()
        if not np.isfinite(mx):
            out[o] = None
            continue
        i = int(np.flatnonzero(v >= mx - CUT_TIE)[0])
        if three:
            a, b, c = (int(x) for x in idx[i])
            out[o] = (float(grid[c]), float(grid[b]), float(grid[a]))
        else:
            b, c = (int(x) for x in idx[i])
            out[o] = (float(grid[c]), float(grid[b]), -np.inf)
    return out, {"grid": int(G), "cuts": int(r)}


def capable_rule(t, s, y):
    """Every present training grade has >= 1 training row predicted as itself by the rule."""
    h = FOM.cut_predict(t, s)
    return all(bool((h[y == g] == g).any()) for g in np.unique(y).astype(int))


def cut_bagged_m(s, y, site, subject, task, objective, set_code, B=BAG_B, seed=None):
    """Median cutpoints over B participant-cluster bootstrap replicates (people resampled with replacement within each
    source site; multiplicities are row weights) for one engine objective. t3: median over replicates with a grade-3
    region (four-grade sets with grade 3) when at least B/2 have one. The bagged rule must be ordered and capable for
    every present grade on the unweighted training rows, else a registered fit failure."""
    import search_constants as FC
    rng = np.random.default_rng([FC.SEED_BAG if seed is None else seed, int(set_code), 31])
    sites = np.unique(site)
    subs_by_site = [np.unique(subject[site == st]) for st in sites]
    reps = []
    for _ in range(B):
        w = np.zeros(s.size)
        for st, subs in zip(sites, subs_by_site):
            draw = rng.integers(0, subs.size, subs.size)
            cnt = np.bincount(draw, minlength=subs.size).astype(float)
            m = site == st
            w[m] = cnt[np.searchsorted(subs, subject[m])]
        try:
            t = cut_engine(s, y, site, w, task, [objective])[0][objective]
        except FitFailure:
            continue
        if t is not None:
            reps.append(t)
    if len(reps) < B // 2:
        raise FitFailure("BAG_TOO_FEW_REPLICATES")
    R = np.asarray(reps)
    t1, t2 = float(np.median(R[:, 0])), float(np.median(R[:, 1]))
    fin = R[np.isfinite(R[:, 2]), 2]
    has3 = task == "T4" and bool((y == 3).any())
    t3 = float(np.median(fin)) if (has3 and fin.size >= B / 2) else -np.inf
    if has3 and not np.isfinite(t3):
        raise FitFailure("BAG_NO_GRADE3_REGION")
    t = (t1, t2, t3)
    if not (t1 > t2 > t3) or not capable_rule(t, s, y):
        raise FitFailure("BAG_ORDER_OR_CAPABILITY")
    return t, {"replicates_ok": len(reps), "replicates_with_grade3_region": int(fin.size)}


def cut_consensus(s, y, site, task, objective="eq:utility"):
    """Median over source sites of each site's own optimal cutpoints (single-site engine pass). t3: median over sites
    with grade 3. Must be ordered and capable for every present grade on the pooled training rows."""
    ts, info = [], {}
    for st in np.unique(site):
        m = site == st
        try:
            t = cut_engine(s[m], y[m], site[m], np.ones(int(m.sum())), task, [objective])[0][objective]
        except FitFailure:
            t = None
        if t is None:
            raise FitFailure("CONSENSUS_SITE_WITHOUT_RULE")
        ts.append(t)
    R = np.asarray(ts)
    t1, t2 = float(np.median(R[:, 0])), float(np.median(R[:, 1]))
    fin = R[np.isfinite(R[:, 2]), 2]
    has3 = task == "T4" and bool((y == 3).any())
    t3 = float(np.median(fin)) if (has3 and fin.size > 0) else -np.inf
    t = (t1, t2, t3)
    if not (t1 > t2 > t3) or not capable_rule(t, s, y):
        raise FitFailure("CONSENSUS_ORDER_OR_CAPABILITY")
    info["sites"] = int(R.shape[0])
    return t, info
