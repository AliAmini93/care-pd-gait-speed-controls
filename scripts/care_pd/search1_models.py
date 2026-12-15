"""Ordinal search I: model components (pure functions, no file access).

Grades are 0..3; every probability output has four columns and a grade absent from the training labels has
probability exactly 0. Components: training weights (P1 walk balance, none, site then class balance); POM, a
proportional-odds cumulative logit with analytic gradient and a fail-closed convergence check; FrankHall, cumulative
binary logistic models with a monotone projection; Calibrator (temperature or class bias) fitted only on
cross-fitted training predictions; cut_search, an exhaustive ordered-cutpoint search on raw speed, and cut_bagged,
its participant-cluster bagged variant; argmax and ordered-median decisions.
A registered fit failure raises FitFailure and is recorded; it is never replaced silently.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import benchmark_core as FBC
import benchmark_metrics as M
import p1_core as P1

K = 4
GRAD_TOL = 1e-6
PROB_CLIP = 1e-4
TEMP_LAMBDA = 1e-3
BIAS_LAMBDA = 0.1
CUT_GRID = 160
CUT_TIE = 1e-12
BAG_B = 20
CROSSFIT_K = 5


class FitFailure(RuntimeError):
    """A registered, recorded fit failure (non-convergence, degenerate support). Never silently ignored."""


def site_class_weights(y, site):
    """Each source site gets equal total weight, then the P1 class-balance formula (as P1 'person' with site)."""
    _, inverse, counts = np.unique(site, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    present = np.unique(y)
    total = w.sum()
    out = w.copy()
    for k in present:
        out[y == k] *= total / (present.size * w[y == k].sum())
    return out


def train_weights(scheme, y, subject, site):
    if scheme == "walk":
        return P1.train_weights(y, subject, "walk")
    if scheme == "none":
        return np.ones(y.size, dtype=float)
    if scheme == "site":
        return site_class_weights(y, site)
    raise ValueError(scheme)


def site_balanced_rows(site):
    """Row weights summing to 1 with every site contributing equally (calibrator objective)."""
    _, inverse, counts = np.unique(site, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    return w / w.sum()


def decide(P, rule):
    P = np.asarray(P, dtype=float)
    if rule == "argmax":
        return P.argmax(axis=1)
    if rule == "median":
        c = np.cumsum(P, axis=1)
        return (c >= 0.5).argmax(axis=1)
    raise ValueError(rule)


def _pom_unpack(x, Kp):
    beta = x[0]
    theta = x[1] + np.concatenate([[0.0], np.cumsum(np.logaddexp(0.0, x[2:Kp]))])
    return beta, theta


def _pom_objective(x, z, yk, w, Kp, lam):
    beta, theta = _pom_unpack(x, Kp)
    u = theta[None, :] - beta * z[:, None]
    n = z.size
    logp = np.empty(n)
    gu = np.zeros((n, Kp - 1))
    m0 = yk == 0
    logp[m0] = -np.logaddexp(0.0, -u[m0, 0])
    gu[m0, 0] = expit(-u[m0, 0])
    mL = yk == Kp - 1
    logp[mL] = -np.logaddexp(0.0, u[mL, Kp - 2])
    gu[mL, Kp - 2] = -expit(u[mL, Kp - 2])
    for k in range(1, Kp - 1):
        m = yk == k
        if not m.any():
            continue
        a, b = u[m, k], u[m, k - 1]
        lp = -np.logaddexp(0.0, -a) - np.logaddexp(0.0, b) + np.log(-np.expm1(np.minimum(b - a, -1e-300)))
        logp[m] = lp
        gu[m, k] = np.exp(-np.logaddexp(0.0, -a) - np.logaddexp(0.0, a) - lp)
        gu[m, k - 1] = -np.exp(-np.logaddexp(0.0, -b) - np.logaddexp(0.0, b) - lp)
    W = w.sum()
    f = -(w * logp).sum() / W + 0.5 * lam * beta ** 2
    dLdu = -(w[:, None] * gu) / W
    dtheta = dLdu.sum(axis=0)
    dbeta = -(dLdu.sum(axis=1) * z).sum() + lam * beta
    g = np.empty_like(x)
    g[0] = dbeta
    g[1] = dtheta.sum()
    rev = np.cumsum(dtheta[::-1])[::-1]
    for j in range(1, Kp - 1):
        g[1 + j] = expit(x[1 + j]) * rev[j]
    return f, g


def _lbfgs(fun, x0, args):
    res = None
    x = x0
    for _ in range(2):
        res = minimize(fun, x, args=args, jac=True, method="L-BFGS-B",
                       options={"maxiter": 5000, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-12})
        x = res.x
        f, g = fun(x, *args)
        if np.all(np.isfinite(x)) and np.isfinite(f) and np.max(np.abs(g)) <= GRAD_TOL * (1.0 + abs(f)):
            return x, f, g
    raise FitFailure("LBFGS_NOT_CONVERGED")


class POM:
    """Proportional-odds cumulative logit on standardized speed (source-only StandardScaler)."""

    def __init__(self, lam):
        self.lam = float(lam)

    def fit(self, X, y, w):
        self.scaler = StandardScaler().fit(X)
        z = self.scaler.transform(X)[:, 0]
        self.present = np.unique(y).astype(int)
        Kp = self.present.size
        if Kp < 2:
            raise FitFailure("POM_SINGLE_CLASS")
        yk = np.searchsorted(self.present, y)
        cum = np.cumsum([w[yk == k].sum() for k in range(Kp)])[:-1] / w.sum()
        theta0 = np.log(np.clip(cum, 1e-6, 1 - 1e-6) / (1 - np.clip(cum, 1e-6, 1 - 1e-6)))
        inc = np.maximum(np.diff(theta0), 1e-6)
        x0 = np.concatenate([[0.0, theta0[0]], np.log(np.expm1(inc))])
        self.x, self.f, _ = _lbfgs(_pom_objective, x0, (z, yk, w, Kp, self.lam))
        self.beta, self.theta = _pom_unpack(self.x, Kp)
        return self

    def predict_proba(self, X):
        z = self.scaler.transform(X)[:, 0]
        F = expit(self.theta[None, :] - self.beta * z[:, None])
        Pk = np.diff(np.concatenate([np.zeros((z.size, 1)), F, np.ones((z.size, 1))], axis=1), axis=1)
        out = np.zeros((z.size, K))
        out[:, self.present] = np.clip(Pk, 0.0, None)
        return out


def _pava_nonincreasing(q):
    """Row-wise L2 projection of short sequences onto non-increasing sequences (pool adjacent violators)."""
    out = np.empty_like(q)
    for i in range(q.shape[0]):
        vals, wts = [], []
        for v in q[i]:
            vals.append(float(v))
            wts.append(1.0)
            while len(vals) > 1 and vals[-2] < vals[-1]:
                tw = wts[-2] + wts[-1]
                vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
                wts[-2] = tw
                vals.pop()
                wts.pop()
        row = []
        for v, n in zip(vals, wts):
            row.extend([v] * int(n))
        out[i] = row
    return out


class FrankHall:
    """Cumulative binary logistic models P(Y > k) (sklearn LR C=1, lbfgs), monotone projection across k."""

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y, w, warned):
        self.scaler = StandardScaler().fit(X)
        z = self.scaler.transform(X)
        self.present = np.unique(y).astype(int)
        if self.present.size < 2:
            raise FitFailure("FH_SINGLE_CLASS")
        yk = np.searchsorted(self.present, y)
        self.models = []
        for k in range(self.present.size - 1):
            m = LogisticRegression(C=self.C, solver="lbfgs", max_iter=2000)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                m.fit(z, (yk > k).astype(int), sample_weight=w)
            warned[0] += sum(issubclass(c.category, ConvergenceWarning) for c in caught)
            if not np.all(np.isfinite(m.coef_)) or not np.all(np.isfinite(m.intercept_)):
                raise FitFailure("FH_NONFINITE")
            self.models.append(m)
        return self

    def predict_proba(self, X):
        z = self.scaler.transform(X)
        q = np.column_stack([m.predict_proba(z)[:, 1] for m in self.models])
        q = _pava_nonincreasing(q)
        n = z.shape[0]
        cdf = 1.0 - q
        Pk = np.diff(np.concatenate([np.zeros((n, 1)), cdf, np.ones((n, 1))], axis=1), axis=1)
        out = np.zeros((n, K))
        out[:, self.present] = np.clip(Pk, 0.0, None)
        return out


class P1Generator:

    def __init__(self, config):
        self.config = config

    def fit_predict(self, Xtr, ytr, wtr, Xeval_list, warned):
        Xall = np.concatenate(Xeval_list, axis=0)
        P = FBC.fit_predict_proba_k(self.config, Xtr, ytr, wtr, Xall, warned, K)
        if not np.all(np.isfinite(P)):
            raise FitFailure("P1_NONFINITE")
        out, i = [], 0
        for Xe in Xeval_list:
            out.append(P[i:i + Xe.shape[0]])
            i += Xe.shape[0]
        return out


def _prep_log(P, support):
    Q = np.where(support[None, :], np.clip(P, PROB_CLIP, None), 0.0)
    Q = Q / Q.sum(axis=1, keepdims=True)
    return np.log(Q[:, support])


def _softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def _temp_objective(x, L, Y, w):
    T = np.exp(x[0])
    S = L / T
    Pm = _softmax(S)
    f = -(w * np.log(np.clip((Pm * Y).sum(axis=1), 1e-300, None))).sum() + 0.5 * TEMP_LAMBDA * x[0] ** 2
    g = np.array([(w[:, None] * (Pm - Y) * (-S)).sum() + TEMP_LAMBDA * x[0]])
    return f, g


def _bias_objective(x, L, Y, w):
    b = np.concatenate([[0.0], x])
    S = L + b[None, :]
    Pm = _softmax(S)
    f = -(w * np.log(np.clip((Pm * Y).sum(axis=1), 1e-300, None))).sum() + 0.5 * BIAS_LAMBDA * (x ** 2).sum()
    g = (w[:, None] * (Pm - Y)).sum(axis=0)[1:] + BIAS_LAMBDA * x
    return f, g


class Calibrator:
    """kind in {'temp', 'bias'}; fitted on cross-fitted training predictions only; supported grades = grades present in
    the calibrator-training labels (an unsupported grade keeps probability 0)."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, P_oof, y, site):
        self.support = np.zeros(K, dtype=bool)
        self.support[np.unique(y).astype(int)] = True
        L = _prep_log(P_oof, self.support)
        idx = np.searchsorted(np.flatnonzero(self.support), y)
        Y = np.zeros_like(L)
        Y[np.arange(y.size), idx] = 1.0
        w = site_balanced_rows(site)
        if self.kind == "temp":
            self.x, self.f, _ = _lbfgs(_temp_objective, np.zeros(1), (L, Y, w))
        elif self.kind == "bias":
            self.x, self.f, _ = _lbfgs(_bias_objective, np.zeros(int(self.support.sum()) - 1), (L, Y, w))
        else:
            raise ValueError(self.kind)
        return self

    def apply(self, P):
        L = _prep_log(P, self.support)
        if self.kind == "temp":
            S = L / np.exp(self.x[0])
        else:
            S = L + np.concatenate([[0.0], self.x])[None, :]
        out = np.zeros((P.shape[0], K))
        out[:, self.support] = _softmax(S)
        return out


def crossfit_folds(subject, site, set_code, k=CROSSFIT_K, seed=None):
    """Participant-grouped, site-stratified fold index per row (label-free; seeded by the training-set code)."""
    import search_constants as FC
    rng = np.random.default_rng([FC.SEED_CROSSFIT if seed is None else seed, int(set_code)])
    fold_of = {}
    offset = 0
    for s in np.unique(site):
        subs = np.unique(subject[site == s])
        perm = rng.permutation(subs)
        for j, sb in enumerate(perm):
            fold_of[int(sb)] = (j + offset) % k
        offset += subs.size
    return np.fromiter((fold_of[int(s)] for s in subject), dtype=np.int64, count=subject.size)


OBJECTIVES = ("prim", "ba", "pool")


def cut_grid(s, grid_size=CUT_GRID):
    u = np.unique(s)
    if u.size < 5:
        raise FitFailure("CUT_TOO_FEW_DISTINCT_SPEEDS")
    mids = (u[:-1] + u[1:]) / 2.0
    if mids.size > grid_size:
        idx = np.unique(np.round(np.linspace(0, mids.size - 1, grid_size)).astype(int))
        mids = mids[idx]
    return mids


def _cut_objective(conf, objective):
    """conf (..., n_sites, 4, 4) -> objective (...)."""
    if objective == "prim":
        return M.official_f1_all(conf).mean(axis=-1)
    if objective == "ba":
        return M.balanced_accuracy(conf).mean(axis=-1)
    if objective == "pool":
        return M.official_f1_all(conf.sum(axis=-3))
    raise ValueError(objective)


def cut_search(s, y, site, w, objective, grid_size=CUT_GRID):
    """Exhaustive ordered-cutpoint search. Returns (t1, t2, t3) in speed units, t1 > t2 > t3 (t3 = -inf when grade 3 is
    absent from the weighted training rows). Grade = #{t : s <= t}. Constraint when grade 3 is present: the grade-3
    region holds >= 1 weighted training grade-3 row (grade-3 capability). Ties within 1e-12 of the maximum -> the
    lexicographically smallest grid indices (a, b, c) = most conservative grade-3, then grade-2, then grade-1 region."""
    keep = w > 0
    s, y, site, w = s[keep], y[keep], site[keep], w[keep]
    grades = np.unique(y).astype(int)
    if not set((0, 1, 2)).issubset(set(grades.tolist())):
        raise FitFailure("CUT_GRADES_0_2_REQUIRED")
    has3 = 3 in grades
    grid = cut_grid(s, grid_size)
    G = grid.size
    sites = np.unique(site)
    S = sites.size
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
    best, cands = -np.inf, []
    if has3:
        ia, ib = np.triu_indices(G, k=1)
        order = np.argsort(ib, kind="mergesort")
        ia, ib = ia[order], ib[order]
        bcount = np.searchsorted(ib, np.arange(G), side="left")
        for c in range(2, G):
            n = bcount[c]
            if n == 0:
                continue
            a, b = ia[:n], ib[:n]
            Aa, Ab = A[:, :, a].transpose(2, 0, 1), A[:, :, b].transpose(2, 0, 1)
            Ac = np.broadcast_to(A[:, :, c][None], Ab.shape)
            Nn = np.broadcast_to(N[None], Ab.shape)
            conf = np.stack([Nn - Ac, Ac - Ab, Ab - Aa, Aa], axis=-1)
            val = _cut_objective(conf, objective)
            val = np.where(Aa[:, :, 3].sum(axis=1) > 0, val, -np.inf)
            mx = val.max()
            if not np.isfinite(mx):
                continue
            if mx > best + CUT_TIE:
                best = mx
                cands = [x for x in cands if x[0] >= best - CUT_TIE]
            if mx >= best - CUT_TIE:
                sel = np.flatnonzero(val >= mx - CUT_TIE)
                for i in sel:
                    cands.append((float(val[i]), int(a[i]), int(b[i]), c))
        cands = [x for x in cands if x[0] >= best - CUT_TIE]
        if not cands:
            raise FitFailure("CUT_NO_FEASIBLE_RULE")
        _, a, b, c = min(cands, key=lambda x: (x[1], x[2], x[3]))
        return float(grid[c]), float(grid[b]), float(grid[a])
    ib, ic = np.triu_indices(G, k=1)
    Ab, Ac = A[:, :, ib].transpose(2, 0, 1), A[:, :, ic].transpose(2, 0, 1)
    conf = np.stack([np.broadcast_to(N[None], Ab.shape) - Ac, Ac - Ab, Ab, np.zeros_like(Ab)], axis=-1)
    val = _cut_objective(conf, objective)
    mx = val.max()
    sel = np.flatnonzero(val >= mx - CUT_TIE)
    b, c = min(((int(ib[i]), int(ic[i])) for i in sel))
    return float(grid[c]), float(grid[b]), -np.inf


def cut_predict(t, s):
    t1, t2, t3 = t
    return ((s <= t1).astype(int) + (s <= t2).astype(int) + (s <= t3).astype(int))


def onehot(g):
    out = np.zeros((g.size, K))
    out[np.arange(g.size), g] = 1.0
    return out


def cut_bagged(s, y, site, subject, objective, set_code, B=BAG_B, seed=None):
    """Median cutpoints over B participant-cluster bootstrap replicates (people resampled with replacement within each
    source site; replicate multiplicities are row weights). t3: median over replicates containing grade 3 when at least
    B/2 do, else the unbagged t3; if the bagged t3 leaves no training grade-3 row in the grade-3 region, or exceeds the
    bagged t2, the unbagged t3 is used (recorded). Returns (t, info)."""
    import search_constants as FC
    t_full = cut_search(s, y, site, np.ones(s.size), objective)
    rng = np.random.default_rng([FC.SEED_BAG if seed is None else seed, int(set_code)])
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
            reps.append(cut_search(s, y, site, w, objective))
        except FitFailure:
            continue
    if len(reps) < B // 2:
        raise FitFailure("BAG_TOO_FEW_REPLICATES")
    R = np.asarray(reps)
    t1, t2 = float(np.median(R[:, 0])), float(np.median(R[:, 1]))
    has3 = bool((y == 3).any())
    fin = R[np.isfinite(R[:, 2]), 2]
    info = {"replicates_ok": len(reps), "replicates_with_grade3_region": int(fin.size), "t3_fallback": False}
    if not has3:
        t3 = -np.inf
    else:
        t3 = float(np.median(fin)) if fin.size >= B / 2 else t_full[2]
        if fin.size < B / 2 or not np.any(s[y == 3] <= t3) or t3 >= t2:
            info["t3_fallback"] = bool(t3 != t_full[2])
            t3 = t_full[2]
            if t3 >= t2:
                raise FitFailure("BAG_ORDER_VIOLATION")
    if not (t1 > t2):
        raise FitFailure("BAG_ORDER_VIOLATION")
    return (t1, t2, t3), info
