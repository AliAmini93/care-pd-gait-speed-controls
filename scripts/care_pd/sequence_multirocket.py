"""Ridge classifier of family M08 and the link to a MultiROCKET transform that the user supplies.

The transform itself (kernels, dilations, channel subsets, biases, pooling) is not distributed; see THIRD_PARTY_NOTICES.md
and the interface in docs/sequence_protocol.md. This file holds the parts around it: the average of the window features
of a walk, a standard scaler with a class-balanced ridge classifier, and the softmax of its scores. Transform, scaler
and ridge see training walks only.
"""
from __future__ import annotations

import numpy as np

import sequence_common as CM


class ScoreShapeError(ValueError):
    pass


class MultiRocketTransform:
    """The caller's window transform. It is fitted on training walks only, and a walk is the mean of its windows."""

    def __init__(self, seed, L):
        self.inner = CM.build_network("M08", seed=int(seed), L=int(L))

    def fit(self, train_windows, run_seed):
        """train_windows: list over training walks of (n_windows, C, L) arrays; the user's code gets read-only views."""
        if not train_windows:
            raise ValueError("no training walks")
        views = [w.view() for w in train_windows]
        for v in views:
            v.flags.writeable = False
        self.n_features = None
        CM.user_call("M08", lambda: self.inner.fit(views, int(run_seed)))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        F = CM.user_call("M08", lambda: np.asarray(self.inner.transform(X), dtype=np.float64))
        if F.ndim != 2 or F.shape[0] != X.shape[0] or F.shape[1] < 1 or self.n_features not in (None, F.shape[1]):
            raise CM.PreflightError("NETWORK_MODULE_OUTPUT_SHAPE:M08")
        self.n_features = F.shape[1]
        if not np.isfinite(F).all():
            raise CM.PreflightError("NETWORK_MODULE_OUTPUT_NONFINITE:M08")
        return F

    def walk_rows(self, walk_windows, chunk=512):
        """Mean of window feature vectors per walk; streams windows in chunks (memory guard)."""
        rows = None
        flat = [(i, j) for i, w in enumerate(walk_windows) for j in range(w.shape[0])]
        for a in range(0, len(flat), chunk):
            part = flat[a:a + chunk]
            F = self.transform(np.stack([walk_windows[i][j] for i, j in part]))
            if rows is None:
                rows = np.zeros((len(walk_windows), F.shape[1]))
            for (i, _), f in zip(part, F):
                rows[i] += f
        counts = np.array([w.shape[0] for w in walk_windows], dtype=np.float64)
        return rows / counts[:, None]


def ridge_fit_scores(Xtr, ytr, wtr, Xev_list, alphas):
    """StandardScaler on training walk rows; RidgeClassifier per alpha with sample weights; raw decision scores
    (n, 3) per evaluation matrix, class order (0, 1, 2); fail-closed shape/class/finite checks."""
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Ztr = sc.transform(Xtr)
    Zev = [sc.transform(X) for X in Xev_list]
    out = {}
    for a in alphas:
        clf = RidgeClassifier(alpha=float(a)).fit(Ztr, ytr, sample_weight=wtr)
        if tuple(int(c) for c in clf.classes_) != (0, 1, 2):
            raise ScoreShapeError("FAILED_SCORE_SHAPE: classes_ != [0, 1, 2]")
        res = []
        for Z in Zev:
            s = clf.decision_function(Z)
            if s.ndim != 2 or s.shape[1] != 3:
                raise ScoreShapeError("FAILED_SCORE_SHAPE: decision scores not (n, 3)")
            if not np.isfinite(s).all():
                raise ScoreShapeError("FAILED_NONFINITE")
            res.append(s)
        out[float(a)] = res
    return out


def pseudo_proba(scores):
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 3:
        raise ScoreShapeError("FAILED_SCORE_SHAPE")
    if not np.isfinite(s).all():
        raise ScoreShapeError("FAILED_NONFINITE")
    z = s - s.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


ALPHA_GRID = np.logspace(3, -3, 10)
ALPHA_FUSION = 1.0
