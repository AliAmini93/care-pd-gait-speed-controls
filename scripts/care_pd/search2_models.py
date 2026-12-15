"""Ordinal search II: 36 recipes on speed, all four source grades, nested out-of-fold calibration and a grade-3 guard.

Six blocks: the six P1 configurations; tempered and cohort-balanced weights; strictly ordinal models (cumulative-link
logit, Frank-Hall with logistic or monotone boosting learners); parameter-free ordinal decisions; calibration and
decision tuning on source out-of-fold predictions; ordered raw-speed cutpoints. No recipe sees a held-out or inner
validation row while fitting, weighting, calibrating or tuning thresholds. Independent of ordinal search I.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import search2_metrics as FM
import p1_core as P1

SEED = P1.SEED
K = 4


@dataclass(frozen=True)
class RecipeSpec:
    recipe_id: str
    block: str
    generator: str
    weighting: str
    gamma: float
    postproc: str
    decision: str
    complexity_rank: int
    description: str


RECIPES: tuple[RecipeSpec, ...] = (
    RecipeSpec("R01_P1_LR_C1", "B0_P1", "LR_C1", "p1_walk", 1.0, "none", "argmax", 1, "Frozen P1 LR C=1.0"),
    RecipeSpec("R02_P1_LR_C001", "B0_P1", "LR_C001", "p1_walk", 1.0, "none", "argmax", 1, "Frozen P1 LR C=0.01"),
    RecipeSpec("R03_P1_RF_leaf25", "B0_P1", "RF_leaf25", "p1_walk", 1.0, "none", "argmax", 5, "Frozen P1 RF leaf=25"),
    RecipeSpec("R04_P1_RF_leaf5", "B0_P1", "RF_leaf5", "p1_walk", 1.0, "none", "argmax", 6, "Frozen P1 RF leaf=5"),
    RecipeSpec("R05_P1_HGB_L7_it200", "B0_P1", "HGB_L7_it200", "p1_walk", 1.0, "none", "argmax", 6, "Frozen P1 HGB L7"),
    RecipeSpec("R06_P1_HGB_L15_it100", "B0_P1", "HGB_L15_it100", "p1_walk", 1.0, "none", "argmax", 6, "Frozen P1 HGB L15"),
    RecipeSpec("R07_RF25_rw_g050", "B1_WEIGHT", "RF_leaf25", "walk", 0.50, "none", "argmax", 5, "RF25 tempered g=0.50"),
    RecipeSpec("R08_RF25_rw_g035", "B1_WEIGHT", "RF_leaf25", "walk", 0.35, "none", "argmax", 5, "RF25 tempered g=0.35"),
    RecipeSpec("R09_RF25_cohort_g050", "B1_WEIGHT", "RF_leaf25", "cohort", 0.50, "none", "argmax", 5, "RF25 cohort g=0.50"),
    RecipeSpec("R10_HGB15_rw_g050", "B1_WEIGHT", "HGB_L15_it100", "walk", 0.50, "none", "argmax", 6, "HGB15 tempered g=0.50"),
    RecipeSpec("R11_HGB15_cohort_g050", "B1_WEIGHT", "HGB_L15_it100", "cohort", 0.50, "none", "argmax", 6, "HGB15 cohort g=0.50"),
    RecipeSpec("R12_LRC1_rw_g050", "B1_WEIGHT", "LR_C1", "walk", 0.50, "none", "argmax", 2, "LR_C1 tempered g=0.50"),
    RecipeSpec("R13_CLM_rw_g100", "B2_ORDINAL", "CLM_L2_01", "walk", 1.00, "none", "argmax", 2, "CLM proportional odds g=1.0"),
    RecipeSpec("R14_CLM_rw_g050", "B2_ORDINAL", "CLM_L2_01", "walk", 0.50, "none", "argmax", 2, "CLM proportional odds g=0.50"),
    RecipeSpec("R15_CLM_cohort_g050", "B2_ORDINAL", "CLM_L2_01", "cohort", 0.50, "none", "argmax", 2, "CLM cohort g=0.50"),
    RecipeSpec("R16_CLM_rw_g025", "B2_ORDINAL", "CLM_L2_01", "walk", 0.25, "none", "argmax", 2, "CLM proportional odds g=0.25"),
    RecipeSpec("R17_ORDLR_rw_g050", "B2_ORDINAL", "ORD_LR_C1", "walk", 0.50, "none", "argmax", 3, "Frank-Hall LR g=0.50"),
    RecipeSpec("R18_ORDLR_cohort_g050", "B2_ORDINAL", "ORD_LR_C1", "cohort", 0.50, "none", "argmax", 3, "Frank-Hall LR cohort g=0.50"),
    RecipeSpec("R19_ORDMHGB_rw_g050", "B2_ORDINAL", "ORD_MHGB_L7", "walk", 0.50, "none", "argmax", 4, "Frank-Hall mono-HGB g=0.50"),
    RecipeSpec("R20_ORDMHGB_cohort_g050", "B2_ORDINAL", "ORD_MHGB_L7", "cohort", 0.50, "none", "argmax", 4, "Frank-Hall mono-HGB cohort g=0.50"),
    RecipeSpec("R21_P1_RF25_ord_l2", "B3_ORD_DEC", "RF_leaf25", "p1_walk", 1.0, "none", "ord_l2", 7, "P1 RF25 expected grade"),
    RecipeSpec("R22_P1_RF25_ord_l1", "B3_ORD_DEC", "RF_leaf25", "p1_walk", 1.0, "none", "ord_l1", 7, "P1 RF25 cumulative median"),
    RecipeSpec("R23_P1_HGB15_ord_l2", "B3_ORD_DEC", "HGB_L15_it100", "p1_walk", 1.0, "none", "ord_l2", 8, "P1 HGB15 expected grade"),
    RecipeSpec("R24_CLM_rw_g100_ord_l2", "B3_ORD_DEC", "CLM_L2_01", "walk", 1.00, "none", "ord_l2", 7, "CLM g=1.0 expected grade"),
    RecipeSpec("R25_CLM_rw_g050_ord_l2", "B3_ORD_DEC", "CLM_L2_01", "walk", 0.50, "none", "ord_l2", 7, "CLM g=0.50 expected grade"),
    RecipeSpec("R26_ORDMHGB_g050_ord_l2", "B3_ORD_DEC", "ORD_MHGB_L7", "walk", 0.50, "none", "ord_l2", 8, "Mono-HGB g=0.50 expected grade"),
    RecipeSpec("R27_P1_RF25_oof_temp", "B4_OOF_CAL", "RF_leaf25", "p1_walk", 1.0, "oof_temp", "argmax", 9, "P1 RF25 OOF temperature"),
    RecipeSpec("R28_P1_RF25_oof_temp_l2", "B4_OOF_CAL", "RF_leaf25", "p1_walk", 1.0, "oof_temp", "ord_l2", 10, "P1 RF25 OOF temp + L2"),
    RecipeSpec("R29_P1_RF25_oof_mult", "B4_OOF_CAL", "RF_leaf25", "p1_walk", 1.0, "oof_mult", "argmax", 11, "P1 RF25 OOF class mult"),
    RecipeSpec("R30_P1_HGB15_oof_mult", "B4_OOF_CAL", "HGB_L15_it100", "p1_walk", 1.0, "oof_mult", "argmax", 12, "P1 HGB15 OOF class mult"),
    RecipeSpec("R31_CLM_g050_oof_temp_l2", "B4_OOF_CAL", "CLM_L2_01", "walk", 0.50, "oof_temp", "ord_l2", 10, "CLM g=0.50 OOF temp + L2"),
    RecipeSpec("R32_CLM_cohort_oof_mult", "B4_OOF_CAL", "CLM_L2_01", "cohort", 0.50, "oof_mult", "argmax", 11, "CLM cohort OOF class mult"),
    RecipeSpec("R33_ORDMHGB_oof_thresh", "B4_OOF_CAL", "ORD_MHGB_L7", "walk", 0.50, "oof_thresh", "thresh", 12, "Mono-HGB OOF ordered thresh"),
    RecipeSpec("R34_ORDLR_cohort_oof_thresh", "B4_OOF_CAL", "ORD_LR_C1", "cohort", 0.50, "oof_thresh", "thresh", 12, "ORD_LR cohort OOF thresh"),
    RecipeSpec("R35_RAW_THRESH_rw", "B5_RAW_THRESH", "RAW_THRESH", "walk", 0.0, "none", "ord_l1", 2, "Raw-speed ordered cutpoints row-weighted"),
    RecipeSpec("R36_RAW_THRESH_cohort", "B5_RAW_THRESH", "RAW_THRESH", "cohort", 0.0, "none", "ord_l1", 2, "Raw-speed ordered cutpoints cohort"),
)

RECIPE_INDEX = {r.recipe_id: i for i, r in enumerate(RECIPES)}
P1_CONFIG_MAP = {cfg[0]: cfg for cfg in P1.CONFIGS}


def _softplus(x):
    return np.logaddexp(0.0, x)


def _pava_nonincreasing(v):
    """Exact L2 projection onto v_0 >= v_1 >= ... >= v_{m-1} (Pool Adjacent Violators)."""
    blocks = []
    for x in -np.asarray(v, dtype=float):
        blocks.append([float(x), 1])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s1, w1 = blocks.pop()
            s0, w0 = blocks.pop()
            blocks.append([s0 + s1, w0 + w1])
    out = []
    for s, w in blocks:
        out.extend([-s / w] * w)
    return np.asarray(out, dtype=float)


def tempered_weights(y, cohort, subject, scheme, gamma):
    """Training sample weights using ONLY source labels, cohorts, and subjects."""
    y = np.asarray(y, dtype=int)
    if scheme == "p1_walk":
        return P1.train_weights(y, subject, "walk")
    if scheme == "walk":
        u = np.ones(y.size, dtype=float)
    elif scheme == "cohort":
        cohort = np.asarray(cohort, dtype=int)
        _, inv, cnt = np.unique(cohort, return_inverse=True, return_counts=True)
        u = 1.0 / cnt[inv]
    else:
        raise ValueError(f"Unknown weighting scheme: {scheme}")

    present = np.unique(y)
    total_u = u.sum()
    w = u.copy()
    if gamma != 0.0:
        for k in present:
            uk = u[y == k].sum()
            if uk > 0:
                w[y == k] *= (total_u / uk) ** float(gamma)
    w_sum = w.sum()
    if w_sum > 0:
        w *= y.size / w_sum
    return w


class CLMOrdinalLogit:
    """Cumulative-logit proportional odds model for 1D speed with ordered thresholds theta_1 < ... < theta_{M-1}."""

    def __init__(self, l2_beta=0.1):
        self.l2_beta = float(l2_beta)
        self.classes_ = None
        self.beta_ = 0.0
        self.thetas_ = None

    def fit(self, z, y, sample_weight=None):
        z = np.asarray(z, dtype=float).ravel()
        y = np.asarray(y, dtype=int)
        w = np.ones(y.size, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w = w * (y.size / max(w.sum(), 1e-12))
        classes = np.unique(y)
        self.classes_ = classes
        m = classes.size
        if m == 1:
            self.beta_ = 0.0
            self.thetas_ = np.zeros(0, dtype=float)
            return self
        y_idx = np.searchsorted(classes, y)
        counts = np.array([(w[y_idx == j]).sum() for j in range(m)], dtype=float)
        cum_p = np.cumsum(counts[:-1]) / max(counts.sum(), 1e-12)
        cum_p = np.clip(cum_p, 1e-4, 1.0 - 1e-4)
        init_thetas = np.log(cum_p / (1.0 - cum_p))
        p0 = np.zeros(m, dtype=float)
        p0[0] = -1.5
        p0[1] = init_thetas[0]
        for j in range(1, m - 1):
            gap = max(init_thetas[j] - init_thetas[j - 1] - 1e-5, 1e-3)
            p0[1 + j] = np.log(np.expm1(min(gap, 20.0)))

        def unpack(params):
            beta = params[0]
            thetas = np.empty(m - 1, dtype=float)
            thetas[0] = params[1]
            for j in range(1, m - 1):
                thetas[j] = thetas[j - 1] + _softplus(params[1 + j]) + 1e-5
            return beta, thetas

        def nll(params):
            beta, thetas = unpack(params)
            eta = thetas[None, :] - beta * z[:, None]
            cum = np.hstack([np.zeros((z.size, 1)), expit(eta), np.ones((z.size, 1))])
            probs = np.clip(cum[np.arange(z.size), y_idx + 1] - cum[np.arange(z.size), y_idx], 1e-12, 1.0)
            loss = -np.sum(w * np.log(probs)) / max(w.sum(), 1e-12)
            return float(loss + 0.5 * self.l2_beta * (beta ** 2) + 1e-6 * np.sum(params[1:] ** 2))

        res = minimize(nll, p0, method="BFGS", options={"gtol": 1e-6, "maxiter": 400})
        if not np.all(np.isfinite(res.x)):
            res = minimize(nll, p0, method="Nelder-Mead", options={"maxiter": 600})
        self.beta_, self.thetas_ = unpack(res.x)
        return self

    def predict_proba(self, z):
        z = np.asarray(z, dtype=float).ravel()
        m = self.classes_.size
        if m == 1:
            return np.ones((z.size, 1), dtype=float)
        eta = self.thetas_[None, :] - self.beta_ * z[:, None]
        cum = np.hstack([np.zeros((z.size, 1)), expit(eta), np.ones((z.size, 1))])
        probs = np.clip(np.diff(cum, axis=1), 0.0, 1.0)
        s = probs.sum(axis=1, keepdims=True)
        return np.where(s > 0, probs / np.maximum(s, 1e-12), 1.0 / m)


class FrankHallOrdinal:
    """Frank-Hall (2001) ordinal classifier using M-1 cumulative binary classifiers P(Y >= c_j | z)."""

    def __init__(self, base_kind="LR_C1", seed=SEED):
        self.base_kind = base_kind
        self.seed = seed
        self.classes_ = None
        self.models_ = []

    def _make_binary(self):
        if self.base_kind == "LR_C1":
            return LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
        if self.base_kind == "ORD_MHGB_L7":
            return HistGradientBoostingClassifier(
                monotonic_cst=[-1],
                max_leaf_nodes=7,
                max_iter=100,
                min_samples_leaf=30,
                l2_regularization=5.0,
                learning_rate=0.05,
                early_stopping=False,
                random_state=self.seed,
            )
        raise ValueError(self.base_kind)

    def fit(self, z, y, sample_weight=None):
        z2 = np.asarray(z, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=int)
        w = np.ones(y.size, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.classes_ = np.unique(y)
        self.models_ = []
        for thr in self.classes_[1:]:
            yb = (y >= thr).astype(int)
            if np.unique(yb).size < 2:
                self.models_.append(("const", float(yb[0])))
            else:
                clf = self._make_binary()
                clf.fit(z2, yb, sample_weight=w)
                self.models_.append(("clf", clf))
        return self

    def predict_proba(self, z):
        z2 = np.asarray(z, dtype=float).reshape(-1, 1)
        m = self.classes_.size
        if m == 1:
            return np.ones((z2.shape[0], 1), dtype=float)
        q = np.empty((z2.shape[0], m - 1), dtype=float)
        for j, (kind, obj) in enumerate(self.models_):
            if kind == "const":
                q[:, j] = obj
            else:
                idx1 = int(np.where(obj.classes_ == 1)[0][0])
                q[:, j] = obj.predict_proba(z2)[:, idx1]
        q = np.clip(q, 0.0, 1.0)
        for i in range(q.shape[0]):
            if m - 1 > 1 and np.any(np.diff(q[i]) > 0):
                q[i] = np.clip(_pava_nonincreasing(q[i]), 0.0, 1.0)
        probs = np.empty((z2.shape[0], m), dtype=float)
        probs[:, 0] = 1.0 - q[:, 0]
        for j in range(1, m - 1):
            probs[:, j] = q[:, j - 1] - q[:, j]
        probs[:, m - 1] = q[:, m - 2]
        probs = np.clip(probs, 0.0, 1.0)
        s = probs.sum(axis=1, keepdims=True)
        return np.where(s > 0, probs / np.maximum(s, 1e-12), 1.0 / m)


class RawSpeedThresholdModel:
    """Direct 1D ordered cutpoints on standardized source speed (zero refit drift).

    Optimizes cutpoints c_1 > c_2 > ... > c_{M-1} on standardized speed z (slower speed -> higher grade),
    regularized toward CLM implied cutpoints, maximizing present-grade macro-F1 on D_tr.
    """

    def __init__(self, reg=0.01, min_gap=0.10, step=0.05):
        self.reg = float(reg)
        self.min_gap = float(min_gap)
        self.step = float(step)
        self.classes_ = None
        self.cutpoints_ = None
        self.slope_ = 1.0

    def fit(self, z, y, sample_weight=None):
        z = np.asarray(z, dtype=float).ravel()
        y = np.asarray(y, dtype=int)
        w = np.ones(y.size, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        classes = np.unique(y)
        self.classes_ = classes
        m = classes.size
        if m == 1:
            self.cutpoints_ = np.zeros(0, dtype=float)
            self.slope_ = 1.0
            return self

        clm = CLMOrdinalLogit(l2_beta=0.1).fit(z, y, sample_weight=w)
        if clm.beta_ < -0.05:
            anchor = clm.thetas_ / clm.beta_
            self.slope_ = float(abs(clm.beta_))
        else:
            meds = [float(np.median(z[y == c])) for c in classes]
            anchor = np.array([0.5 * (meds[j] + meds[j + 1]) for j in range(m - 1)], dtype=float)
            anchor = -np.sort(-anchor)
            self.slope_ = 1.5

        c = anchor.copy()
        for j in range(1, m - 1):
            if c[j] > c[j - 1] - self.min_gap:
                c[j] = c[j - 1] - self.min_gap

        lo = float(np.min(z)) - 0.5
        hi = float(np.max(z)) + 0.5
        grid = np.round(np.arange(lo, hi + 0.5 * self.step, self.step), 4)
        y_idx = np.searchsorted(classes, y)

        def score_cuts(cuts):
            pred_idx = np.sum(z[:, None] < cuts[None, :], axis=1)
            conf = np.zeros((m, m), dtype=float)
            np.add.at(conf, (y_idx, pred_idx), w)
            tp = np.diag(conf)
            den = conf.sum(axis=1) + conf.sum(axis=0)
            f1 = float(np.mean(np.divide(2.0 * tp, den, out=np.zeros(m), where=den > 0)))
            pen = self.reg * float(np.sum((cuts - anchor) ** 2))
            return f1 - pen

        best_c = c.copy()
        best_s = score_cuts(best_c)
        for _ in range(3):
            for j in range(m - 1):
                upper = (best_c[j - 1] - self.min_gap) if j > 0 else hi
                lower = (best_c[j + 1] + self.min_gap) if j < m - 2 else lo
                cand_vals = grid[(grid >= lower - 1e-9) & (grid <= upper + 1e-9)]
                if cand_vals.size == 0:
                    continue
                for val in cand_vals:
                    trial = best_c.copy()
                    trial[j] = float(val)
                    sc = score_cuts(trial)
                    if sc > best_s + 1e-12:
                        best_s = sc
                        best_c = trial
        self.cutpoints_ = best_c
        return self

    def predict_proba(self, z):
        z = np.asarray(z, dtype=float).ravel()
        m = self.classes_.size
        if m == 1:
            return np.ones((z.size, 1), dtype=float)
        eta = self.slope_ * (z[:, None] - self.cutpoints_[None, :])
        cum = np.hstack([np.zeros((z.size, 1)), expit(eta), np.ones((z.size, 1))])
        probs = np.clip(np.diff(cum, axis=1), 0.0, 1.0)
        s = probs.sum(axis=1, keepdims=True)
        return np.where(s > 0, probs / np.maximum(s, 1e-12), 1.0 / m)


def fit_base_generator(generator_name, Xtr, ytr, ctr, str_arr, weighting, gamma, Xte, warned=None, seed=SEED):
    """Fit base generator strictly on training data and return (n_test, 4) probabilities in classes 0..3."""
    warned = [0] if warned is None else warned
    scaler = StandardScaler().fit(Xtr)
    Ztr = scaler.transform(Xtr)
    Zte = scaler.transform(Xte)
    wtr = tempered_weights(ytr, ctr, str_arr, weighting, gamma)

    if generator_name in P1_CONFIG_MAP:
        model = P1.make_model(P1_CONFIG_MAP[generator_name], seed)
        Xfit, Xpred = Ztr, Zte
    elif generator_name == "CLM_L2_01":
        model = CLMOrdinalLogit(l2_beta=0.1)
        Xfit, Xpred = Ztr.ravel(), Zte.ravel()
    elif generator_name == "ORD_LR_C1":
        model = FrankHallOrdinal(base_kind="LR_C1", seed=seed)
        Xfit, Xpred = Ztr.ravel(), Zte.ravel()
    elif generator_name == "ORD_MHGB_L7":
        model = FrankHallOrdinal(base_kind="ORD_MHGB_L7", seed=seed)
        Xfit, Xpred = Ztr.ravel(), Zte.ravel()
    elif generator_name == "RAW_THRESH":
        model = RawSpeedThresholdModel(reg=0.01, min_gap=0.10, step=0.05)
        Xfit, Xpred = Ztr.ravel(), Zte.ravel()
    else:
        raise ValueError(f"Unknown generator: {generator_name}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(Xfit, ytr, sample_weight=wtr)
    warned[0] += sum(issubclass(w.category, ConvergenceWarning) for w in caught)

    proba = np.zeros((Xte.shape[0], K), dtype=float)
    proba[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(Xpred)
    return proba


def decode_predictions(proba, decision, thresh=None):
    """Map (n, 4) probabilities to integer grade predictions {0,1,2,3} (lowest grade on exact ties)."""
    p = np.asarray(proba, dtype=float)
    if decision == "argmax":
        return p.argmax(axis=1).astype(int)
    if decision == "ord_l1":
        cum = np.cumsum(p, axis=1)
        return np.argmax(cum >= 0.5 - 1e-12, axis=1).astype(int)
    if decision == "ord_l2":
        exp_g = p @ np.arange(K, dtype=float)
        return np.clip(np.ceil(exp_g - 0.5 - 1e-12), 0, 3).astype(int)
    if decision == "thresh":
        if thresh is None:
            thresh = (0.5, 1.5, 2.5)
        exp_g = p @ np.arange(K, dtype=float)
        t = np.asarray(thresh, dtype=float)
        return np.sum(exp_g[:, None] >= t[None, :] - 1e-12, axis=1).astype(int)
    raise ValueError(f"Unknown decision rule: {decision}")


def make_oof_splits(y, cohort, subject):
    """Build strictly participant-disjoint inner OOF splits inside D_tr.

    Policy:
      1) Prefer LOTCO if >= 2 cohorts and every grade present in D_tr appears in >= 2 cohorts.
      2) Else deterministic STRATIFIED_GROUP_KFOLD if every present grade has >= 2 participants.
      3) Else IDENTITY_FALLBACK (e.g., if a present grade has only 1 participant).
    """
    y = np.asarray(y, dtype=int)
    cohort = np.asarray(cohort, dtype=int)
    subject = np.asarray(subject, dtype=int)
    grades = np.unique(y)
    cohorts = np.unique(cohort)

    if cohorts.size >= 2 and all(np.unique(cohort[y == g]).size >= 2 for g in grades):
        folds = [(cohort != c, cohort == c) for c in cohorts]
        return "LOTCO", folds, None

    min_ppl = min(int(np.unique(subject[y == g]).size) for g in grades)
    if min_ppl < 2:
        return "IDENTITY_FALLBACK", [], "present_grade_lt2_participants"

    grade_freq = {int(g): int(np.unique(subject[y == g]).size) for g in grades}
    for k_cv in range(min(5, min_ppl), 1, -1):
        subjs = np.unique(subject)
        items = []
        for s in subjs:
            m = subject == s
            s_grades = np.unique(y[m])
            rarest = min(s_grades, key=lambda g: (grade_freq[int(g)], int(g)))
            items.append((grade_freq[int(rarest)], int(rarest), int(cohort[m].min()), int(s)))
        items.sort()
        fold_of_subj = {}
        buckets = {}
        for _, rg, _, s in items:
            idx = buckets.get(rg, 0)
            fold_of_subj[s] = idx % k_cv
            buckets[rg] = idx + 1
        subj_fold = np.fromiter((fold_of_subj[int(s)] for s in subject), dtype=int, count=subject.size)
        folds = [(subj_fold != f, subj_fold == f) for f in range(k_cv)]
        if all(np.array_equal(np.unique(y[tr]), grades) for tr, _ in folds):
            return f"STRATIFIED_GROUP_KFOLD_{k_cv}", folds, None

    return "IDENTITY_FALLBACK", [], "group_kfold_missing_grade_in_train_fold"


def _apply_temperature(proba, T):
    p = np.clip(np.asarray(proba, dtype=float), 1e-12, 1.0)
    zero_mask = np.asarray(proba, dtype=float) <= 0.0
    logits = np.log(p) / float(T)
    logits = np.where(zero_mask, -1e9, logits)
    out = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    out = np.where(zero_mask, 0.0, out)
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / np.maximum(s, 1e-12), proba)


def _apply_multipliers(proba, delta):
    p = np.clip(np.asarray(proba, dtype=float), 1e-12, 1.0)
    zero_mask = np.asarray(proba, dtype=float) <= 0.0
    logits = np.log(p) + np.asarray(delta, dtype=float)[None, :]
    logits = np.where(zero_mask, -1e9, logits)
    out = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    out = np.where(zero_mask, 0.0, out)
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / np.maximum(s, 1e-12), proba)


def _fit_postproc_from_oof(postproc, proba_oof, y_oof):
    """Fit post-processing parameters strictly on source OOF probabilities and source OOF labels."""
    present = np.unique(y_oof)
    if postproc == "none":
        return {"kind": "none"}, proba_oof, {}

    if postproc == "oof_temp":
        def obj(T):
            pt = _apply_temperature(proba_oof, T)
            p_true = np.clip(pt[np.arange(y_oof.size), y_oof], 1e-12, 1.0)
            return float(-np.mean(np.log(p_true)))
        res = minimize_scalar(obj, bounds=(0.2, 5.0), method="bounded")
        T = float(res.x) if np.isfinite(res.x) else 1.0
        pt = _apply_temperature(proba_oof, T)
        return {"kind": "oof_temp", "T": T}, pt, {"oof_nll_before": obj(1.0), "oof_nll_after": obj(T)}

    if postproc == "oof_mult":
        grid = np.round(np.arange(-1.5, 1.501, 0.1), 2)
        delta = np.zeros(K, dtype=float)
        active = [int(k) for k in present if int(k) != 0]

        def score_delta(d):
            pm = _apply_multipliers(proba_oof, d)
            conf = np.zeros((K, K), dtype=float)
            np.add.at(conf, (y_oof, pm.argmax(axis=1)), 1.0)
            f1 = float(FM.per_class_f1(conf)[present].mean())
            return f1 - 0.02 * float(np.sum(d ** 2))

        best_s = score_delta(delta)
        for _ in range(3):
            for k in active:
                for val in grid:
                    trial = delta.copy()
                    trial[k] = float(val)
                    sc = score_delta(trial)
                    if sc > best_s + 1e-12:
                        best_s = sc
                        delta = trial
        pm = _apply_multipliers(proba_oof, delta)
        return {"kind": "oof_mult", "delta": delta.tolist()}, pm, {"oof_score_after": best_s}

    if postproc == "oof_thresh":
        exp_g = np.asarray(proba_oof, dtype=float) @ np.arange(K, dtype=float)
        tau = np.array([0.5, 1.5, 2.5], dtype=float)
        active_j = [0, 1, 2] if 3 in present else [0, 1]
        grid = np.round(np.arange(0.15, 2.851, 0.05), 2)

        def score_tau(t_arr):
            pred = np.sum(exp_g[:, None] >= t_arr[None, :] - 1e-12, axis=1)
            conf = np.zeros((K, K), dtype=float)
            np.add.at(conf, (y_oof, pred), 1.0)
            f1 = float(FM.per_class_f1(conf)[present].mean())
            pen = 0.02 * float(np.sum([(t_arr[j] - (j + 0.5)) ** 2 for j in active_j]))
            return f1 - pen

        best_s = score_tau(tau)
        for _ in range(3):
            for j in active_j:
                lo = (tau[j - 1] + 0.15) if j > 0 else 0.15
                hi = (tau[j + 1] - 0.15) if j < 2 else 2.85
                vals = grid[(grid >= lo - 1e-9) & (grid <= hi + 1e-9)]
                for val in vals:
                    trial = tau.copy()
                    trial[j] = float(val)
                    sc = score_tau(trial)
                    if sc > best_s + 1e-12:
                        best_s = sc
                        tau = trial
        return {"kind": "oof_thresh", "tau": tau.tolist()}, proba_oof, {"oof_score_after": best_s}

    raise ValueError(f"Unknown postproc: {postproc}")


def apply_postproc(proba, params):
    kind = params["kind"]
    if kind == "none":
        return proba
    if kind == "oof_temp":
        return _apply_temperature(proba, params["T"])
    if kind == "oof_mult":
        return _apply_multipliers(proba, params["delta"])
    if kind == "oof_thresh":
        return proba
    raise ValueError(kind)


def run_recipe_partition(recipe: RecipeSpec, Xtr, ytr, ctr, str_arr, Xte, warned=None, base_cache=None):
    """End-to-end fit of `recipe` on D_tr and prediction on Xte (never touches held-out labels).

    `base_cache` (optional dict) caches strictly within the EXACT SAME D_tr partition `(partition_key, gen, w, gamma)`.
    Returns `(proba_te, pred_te, proba_tr_insample, pred_tr_insample, diag)`.
    """
    warned = [0] if warned is None else warned

    def get_base(part_tag, Xt_sub, yt_sub, ct_sub, st_sub, Xeval):
        key = (part_tag, recipe.generator, recipe.weighting, recipe.gamma)
        if base_cache is not None and key in base_cache:
            return base_cache[key]
        out = fit_base_generator(recipe.generator, Xt_sub, yt_sub, ct_sub, st_sub,
                                 recipe.weighting, recipe.gamma, Xeval, warned=warned)
        if base_cache is not None:
            base_cache[key] = out
        return out

    p_te_raw = get_base("full_te", Xtr, ytr, ctr, str_arr, Xte)
    p_tr_raw = get_base("full_tr", Xtr, ytr, ctr, str_arr, Xtr)

    diag = {"oof_mode": "DIRECT", "fallback_reason": None, "refit_mean_abs_prob_shift": 0.0}
    if recipe.postproc == "none":
        params = {"kind": "none"}
    else:
        oof_mode, folds, reason = make_oof_splits(ytr, ctr, str_arr)
        diag["oof_mode"] = oof_mode
        diag["fallback_reason"] = reason
        if oof_mode == "IDENTITY_FALLBACK":
            if recipe.postproc == "oof_temp":
                params = {"kind": "oof_temp", "T": 1.0}
            elif recipe.postproc == "oof_mult":
                params = {"kind": "oof_mult", "delta": [0.0] * K}
            else:
                params = {"kind": "oof_thresh", "tau": [0.5, 1.5, 2.5]}
        else:
            p_oof = np.zeros((ytr.size, K), dtype=float)
            for fi, (tr_f, va_f) in enumerate(folds):
                p_oof[va_f] = get_base(f"oof_{oof_mode}_{fi}",
                                       Xtr[tr_f], ytr[tr_f], ctr[tr_f], str_arr[tr_f], Xtr[va_f])
            params, _, extra = _fit_postproc_from_oof(recipe.postproc, p_oof, ytr)
            diag.update(extra)
            diag["refit_mean_abs_prob_shift"] = float(np.mean(np.abs(p_oof.mean(axis=0) - p_tr_raw.mean(axis=0))))

    p_te = apply_postproc(p_te_raw, params)
    p_tr = apply_postproc(p_tr_raw, params)
    thresh = params.get("tau")
    pred_te = decode_predictions(p_te, recipe.decision, thresh=thresh)
    pred_tr = decode_predictions(p_tr, recipe.decision, thresh=thresh)
    diag["postproc_params"] = params
    return p_te, pred_te, p_tr, pred_tr, diag


def check_g3_preserved_on_source(recipe: RecipeSpec, ytr, pred_tr):
    """Frozen P1 Block 0 is never blocked; R07..R36 require >=1 source grade-3 prediction when grade 3 is in D_tr."""
    if recipe.block == "B0_P1":
        return True
    if not np.any(ytr == 3):
        return True
    return bool(np.any(pred_tr == 3))
