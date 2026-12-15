#!/usr/bin/env python3
"""Synthetic tests of the full-population extension (B1, B2): wrappers, parity, scope, scoring, privacy rules and an
end-to-end run through the real entry points.

The wrappers are compared with the functions that they mirror (bitwise on the original rows; extra rows within 1e-12
of one augmented call). The end-to-end part runs P0, P1, the benchmark, the sequence comparators and MultiROCKET, the
tuning analysis (MultiROCKET only) and the descriptor analysis on fabricated pickles, then every step of
run_full_population.py in a child process in which torch cannot be imported. Every number here is fabricated and is
never evidence.
"""
from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
if __name__ == "__main__" and platform.machine() == "x86_64":
    # Descriptor evaluations differed in the last bits on hosted x86 runners, even
    # in the same process. Select a non-FMA runtime before importing NumPy and inherit
    # it in the replay children so the fabricated test can enforce bitwise equality.
    os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
    os.environ["NPY_DISABLE_CPU_FEATURES"] = (
        "AVX,AVX2,FMA3,AVX512F,AVX512CD,AVX512_KNL,AVX512_KNM,"
        "AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL"
    )
REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "scripts" / "care_pd"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import p0_core as P  # noqa: E402
import p1_core as Q  # noqa: E402
import p1_smoke_tests as T1  # noqa: E402

Q.CONFIGS = T1.FAST          # shrunk tree learners; set before the modules that copy the list are imported
import extension_fixtures as F  # noqa: E402
import fullpop_fit as FT  # noqa: E402
import fullpop_refit as RF  # noqa: E402
import fullpop_score as FS  # noqa: E402
import fullpop_scope as SC  # noqa: E402
import fullpop_steps as ST  # noqa: E402
import search_constants as K  # noqa: E402

FAILS = []
FULLPOP = ("fullpop_scope.py", "fullpop_fit.py", "fullpop_data.py", "fullpop_inputs.py", "fullpop_refit.py",
           "fullpop_score.py", "fullpop_steps.py", "run_full_population.py")
PEOPLE = {"3DGait": (10, 3), "BMCLab": (8, 4), "PD-GaM": (10, 3), "T-SDU-PD": (8, 3)}
GRADES = {"3DGait": 4, "PD-GaM": 4}
SECONDS = (4.5, 7.0)


def check(cond, name):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        FAILS.append(name)


def body(fn):
    """Syntax tree of a function without its docstring (names of called modules are kept)."""
    node = ast.parse(ast.unparse(ast.parse(Path(fn.__code__.co_filename).read_text(encoding="utf-8")))).body
    node = next(n for n in node if isinstance(n, ast.FunctionDef) and n.name == fn.__name__)
    first = node.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        node.body = node.body[1:]
    node.name = "f"
    return ast.dump(node)


# ================================================================================================ copies
def test_copies():
    import biomech_fit as FF
    import sequence_campaign as D
    import sequence_pipeline as PL
    import tuning_units as UN
    import fullpop_inputs as FI
    rng = np.random.default_rng(1)
    check(FT.TAB_EXTRA == UN.TAB_EXTRA == FF.GRID_EXTRA and FT.tab_configs() == UN.tab_configs() == FF.grid(),
          "the twelve-learner grid equals the tuning and descriptor grids")
    check(body(FT.run_seed_p4p) == body(PL.run_seed) and all(
        FT.run_seed_p4p(*a) == PL.run_seed(*a) for a in rng.integers(0, 10**6, (50, 4)).tolist()),
          "run_seed_p4p is the sequence run seed")
    E = [(0,), (1, 3), (0, 2), (2,)]
    check(all(FT.run_seed_d(20261201, r, e, t) == UN.run_seed_d(20261201, r, e, t) for r in ("R3", "R2") for e in E for t in (0, 1)),
          "run_seed_d is the tuning run seed")
    y = rng.integers(0, 3, 40)
    check(np.array_equal(FT.walk_w(y), PL.walk_weights(y)), "walk weights equal the sequence walk weights")
    p1 = {"selected_configs": {"S": {c: {"all": Q.CONFIGS[i][0]} for i, c in enumerate(("3DGait", "BMCLab", "PD-GaM", "T-SDU-PD"))}}}
    check(FT.downstream_from_p1(p1) == D.downstream_from_p1(p1) and FI.p1_digest(p1) == D.p1_digest(p1),
          "fusion learners and the P1 identity are read as in the sequence analysis")


# ================================================================================================ wrappers
class ModelSpy:
    """Wraps p1_core.make_model: records which fitted object each fit and each predict call used."""

    def __init__(self):
        self.fits, self.predicts = [], []

    def __enter__(self):
        self.real = Q.make_model

        def make(config, seed):
            model = self.real(config, seed)
            fit, predict = model.fit, model.predict_proba

            def fit_spy(*a, **k):
                self.fits.append(id(model))
                fit(*a, **k)
                return model

            def predict_spy(*a, **k):
                self.predicts.append(id(model))
                return predict(*a, **k)
            model.fit, model.predict_proba = fit_spy, predict_spy
            return model
        Q.make_model = make
        return self

    def __exit__(self, *exc):
        Q.make_model = self.real

    def once(self, n_predict=2):
        """One fit, and every predict call (original rows, then extra rows) on that same fitted object."""
        return len(self.fits) == 1 and self.predicts == self.fits * n_predict


def tab_data(rng, n=150, k=3, nan=False):
    X = rng.normal(size=(n, k))
    y = (X[:, 0] + rng.normal(0, 0.8, n) > np.quantile(X[:, 0], [0.33, 0.66])[:, None]).sum(axis=0)
    if nan:
        X[rng.random((n, k)) < 0.1] = np.nan
    return X, y


def test_tabular():
    import biomech_fit as FF
    import tuning_units as UN
    rng = np.random.default_rng(2)
    X, y = tab_data(rng)
    Xx = rng.normal(size=(7, 3))
    tr, te = np.arange(100), np.arange(100, 150)
    ok_orig = ok_extra = True
    for conf in FT.tab_configs():
        w = [0]
        a, b = FT.tuning_fit_tab_multi(conf, X[tr], y[tr], [X[te], Xx], w, Q.SEED)
        ref = UN.fit_tab(conf, X[tr], y[tr], X[te], [0])
        aug = UN.fit_tab(conf, X[tr], y[tr], np.vstack([X[te], Xx]), [0])
        ok_orig &= np.array_equal(a, ref)
        ok_extra &= np.abs(b - aug[len(te):]).max() <= 1e-12
    check(ok_orig, "tuning tabular wrapper: original rows bitwise equal to tuning_units.fit_tab, all twelve learners")
    check(ok_extra, "tuning tabular wrapper: extra rows equal one augmented call (<= 1e-12)")
    one = FT.tuning_fit_tab_multi(FT.tab_configs()[0], X[:5], np.ones(5, int), [X[:3], Xx], [0], Q.SEED)
    check(np.array_equal(one[0], UN.fit_tab(FT.tab_configs()[0], X[:5], np.ones(5, int), X[:3], [0])) and (one[1][:, 1] == 1).all(),
          "tuning tabular wrapper: the single-grade rule is kept")
    Xn, yn = tab_data(rng, nan=True)
    Xxn = rng.normal(size=(6, 3))
    Xxn[0, 1] = np.nan
    Xc, _ = tab_data(rng)
    ok = True
    facts = {}
    for conf in FT.tab_configs():
        a, b = FT.biomech_fit_tab_multi(conf, Xn[tr], yn[tr], [Xn[te], Xxn], [0], Q.SEED, facts)
        ok &= np.array_equal(a, FF.fit_tab(conf, Xn[tr], yn[tr], Xn[te], Q.SEED, [0]))
        ok &= np.abs(b - FF.fit_tab(conf, Xn[tr], yn[tr], np.vstack([Xn[te], Xxn]), Q.SEED, [0])[len(te):]).max() <= 1e-12
        f2 = {}
        a2, _ = FT.biomech_fit_tab_multi(conf, Xc[tr], yn[tr], [Xc[te], Xxn], [0], Q.SEED, f2)
        ok &= np.array_equal(a2, FF.fit_tab(conf, Xc[tr], yn[tr], Xc[te], Q.SEED, [0])) and f2["imputer_added_by_extra_rows"] == 1
    check(ok, "descriptor wrapper: equal to biomech_fit.fit_tab with missing values, and an imputer switched on only by "
              "the extra rows leaves the original rows unchanged")
    same = True
    for conf in FT.tab_configs():
        for fn, XX, XE in ((FT.tuning_fit_tab_multi, X, Xx), (FT.biomech_fit_tab_multi, Xn, Xxn)):
            with ModelSpy() as spy:
                fn(conf, XX[tr], y[tr] if fn is FT.tuning_fit_tab_multi else yn[tr], [XX[te], XE], [0], Q.SEED)
            same &= spy.once()
    check(same, "both tabular wrappers fit one model and predict the original and the extra rows with that same model")
    bad = 0
    for fn in (lambda: FT.tuning_fit_tab_multi(FT.tab_configs()[0], X[:6], np.array([0, 1, 2, 3, 0, 1]), [X], [0], 1),
               lambda: FT.biomech_fit_tab_multi(FT.tab_configs()[0], X[:6], np.array([0, 1, 2, -1, 0, 1]), [X], [0], 1),
               lambda: FT.tuning_stack("LR_C1", X[:, :1], np.array([3] * 150), {1: np.arange(5)}, {1: X[:5]}, np.arange(5, 9),
                                       {1: X[5:9]}, X[:0, :1], {1: X[:0]}, [0], 1)):
        try:
            fn()
        except SC.FullPopError:
            bad += 1
    check(bad == 3, "a grade-3 or masked row in any training set stops every tabular wrapper")


def windows(rng, n, L=64):
    return [rng.normal(size=(int(rng.integers(1, 4)), 69, L)) for _ in range(n)]


def multirocket_case(tmp):
    import sequence_common as CM
    tmp.mkdir(parents=True, exist_ok=True)
    F.toy_network(tmp, "M08")
    CM._TERMS["accepted"] = True
    rng = np.random.default_rng(3)
    cohort = np.repeat(np.arange(4), [14, 16, 18, 12])
    y = np.array([i % 3 for i in range(cohort.size)])
    return rng, cohort, y, windows(rng, cohort.size), rng.normal(0.5, 0.2, (cohort.size, 1))


def test_sequence_fold(tmp):
    import sequence_pipeline as PL
    import sequence_multirocket as MR
    rng, cohort, y, win, S = multirocket_case(tmp)
    PL.set_downstream({0: "LR_C1", 1: Q.CONFIGS[2][0], 2: Q.CONFIGS[4][0], 3: "LR_C001"})
    xw, xS = windows(rng, 5), rng.normal(0.4, 0.2, (5, 1))
    fits = []
    real = MR.MultiRocketTransform.fit
    MR.MultiRocketTransform.fit = lambda self, w, s: (fits.append(len(w)), real(self, w, s))[1]
    ok_o = ok_x = True
    try:
        for outer in range(4):
            ym = y.copy()
            ym[cohort == outer] = -1
            f = PL.multirocket_outer_fold(outer, cohort, win, ym, S, 20261201, 64)
            n0 = len(fits)
            r = FT.sequence_m08_fold(outer, cohort, win, ym, S, 20261201, 64, f["alpha_star"], PL.LOCKED_DOWNSTREAM[outer],
                                     xw, xS, [0])
            ok_o &= len(fits) - n0 == 4 and np.array_equal(r["native_raw"], f["native_raw"]) and np.array_equal(r["fused"], f["fused"])
            cohort2 = np.concatenate([cohort, np.full(5, outer)])
            y2 = np.concatenate([ym, np.full(5, -1)])
            g = PL.multirocket_outer_fold(outer, cohort2, win + xw, y2, np.vstack([S, xS]), 20261201, 64)
            k = int((cohort == outer).sum())
            ok_x &= np.abs(r["x_native_raw"] - g["native_raw"][k:]).max() <= 1e-12 and np.abs(r["x_fused"] - g["fused"][k:]).max() <= 1e-12
    finally:
        MR.MultiRocketTransform.fit = real
    check(ok_o, "sequence MultiROCKET fold: four transform fits, raw scores and fusion bitwise equal to the sequence pipeline")
    check(ok_x, "sequence MultiROCKET fold: extra walks equal one augmented call (<= 1e-12)")


def test_tuning_unit_and_stack(tmp):
    import sequence_multirocket as MR
    import tuning_m08 as TM
    import tuning_select as SL
    import tuning_units as UN
    rng, cohort, y, win, S = multirocket_case(tmp)
    cfg = {"L": 64, "seed": 20261201, "alphas": [1000.0, 10.0, 1.0, 0.1], "sub_fraction": 0.25, "sub_seed": 20261231}
    tr, ev = np.flatnonzero(cohort != 1), np.flatnonzero(cohort == 1)
    xw = windows(rng, 4)
    seed = FT.run_seed_d(20261201, "R3", (1,))
    ref, _ = TM.m08_unit(cfg, [win[i] for i in tr], y[tr], [win[i] for i in ev], seed)
    calls = {"fit": [], "rows": [], "ridge": []}
    real = (MR.MultiRocketTransform.fit, MR.MultiRocketTransform.walk_rows, MR.ridge_fit_scores)
    MR.MultiRocketTransform.fit = lambda self, w, s: (calls["fit"].append(id(self)), real[0](self, w, s))[1]
    MR.MultiRocketTransform.walk_rows = lambda self, w, *a, **k: (calls["rows"].append(id(self)), real[1](self, w, *a, **k))[1]
    MR.ridge_fit_scores = lambda Xtr, ytr, wtr, ev_list, alphas: (calls["ridge"].append(len(ev_list)),
                                                                   real[2](Xtr, ytr, wtr, ev_list, alphas))[1]
    try:
        got = FT.tuning_m08_unit(cfg, [win[i] for i in tr], y[tr], [win[i] for i in ev], xw, seed, [10.0, 1.0])
    finally:
        MR.MultiRocketTransform.fit, MR.MultiRocketTransform.walk_rows, MR.ridge_fit_scores = real
    check(len(calls["fit"]) == 1 and calls["rows"] == calls["fit"] * 3 and calls["ridge"] == [2],
          "tuning MultiROCKET unit: one transform fit; its training, evaluation and extra walks go through that same "
          "transform; one ridge call scores the evaluation and the extra rows")
    aug, _ = TM.m08_unit(cfg, [win[i] for i in tr], y[tr], [win[i] for i in ev] + xw, seed)
    check(all(np.array_equal(got[a][0], ref["logits"][cfg["alphas"].index(a)]) for a in (10.0, 1.0))
          and all(np.abs(got[a][1] - aug["logits"][cfg["alphas"].index(a)][ev.size:]).max() <= 1e-12 for a in (10.0, 1.0)),
          "tuning MultiROCKET unit: needed alphas bitwise equal to tuning_m08.m08_unit; extra walks within 1e-12")
    conf = FT.conf_by_name()
    warned = [0]
    ns = types.SimpleNamespace(S=S, _fit=lambda name, Xs, ys, Xt: UN.fit_tab(conf[name], Xs, ys, Xt, warned))
    o = 2
    ym = y.copy()
    ym[cohort == o] = -1
    vs = [0, 1, 3]
    Fsrc, rows = np.zeros((cohort.size, 3)), {v: np.flatnonzero(cohort == v) for v in vs}
    Fv = {v: rng.normal(size=(rows[v].size, 3)) for v in vs}
    for v in vs:
        Fsrc[rows[v]] = Fv[v]
    tgt = np.flatnonzero(cohort == o)
    Ft = {v: rng.normal(size=(tgt.size, 3)) for v in vs}
    Fx = {v: rng.normal(size=(3, 3)) for v in vs}
    xS = rng.normal(size=(3, 1))
    ok = same = True
    for name in ("LR_C1", Q.CONFIGS[2][0], "HGB_L3_it100"):
        want = SL.Sel._stack(ns, ym, [rows[v] for v in vs], Fsrc, tgt, [Ft[v] for v in vs], [name])[name]
        with ModelSpy() as spy:
            a, b = FT.tuning_stack(name, S, ym, rows, Fv, tgt, Ft, xS, Fx, [0], Q.SEED)
        same &= spy.once()
        ns2 = types.SimpleNamespace(S=np.vstack([S, xS]), _fit=ns._fit)
        aug = SL.Sel._stack(ns2, np.concatenate([ym, [-1] * 3]), [rows[v] for v in vs], np.vstack([Fsrc, np.zeros((3, 3))]),
                            np.concatenate([tgt, cohort.size + np.arange(3)]), [np.vstack([Ft[v], Fx[v]]) for v in vs], [name])[name]
        ok &= np.array_equal(a, want) and np.abs(b - aug[tgt.size:]).max() <= 1e-12
    check(ok, "tuning stacker: bitwise equal to tuning_select.Sel._stack; extra walks within 1e-12 of one augmented call")
    check(same, "tuning stacker: one fit; the target and the extra rows are predicted by that same model")
    try:
        FT.tuning_m08_unit(cfg, [win[i] for i in tr[:3]], np.array([0, 1, 1]), [win[0]], [], seed, [1.0])
        check(False, "a MultiROCKET unit without all three grades stops")
    except SC.FullPopError:
        check(True, "a MultiROCKET unit without all three grades stops")


# ================================================================================================ parity, scope
def test_parity():
    rng = np.random.default_rng(4)
    old = rng.dirichlet(np.ones(3), 40)
    folds = {0: np.arange(20), 1: np.arange(20, 40)}
    ok, per = RF.parity(old.copy(), old, SC.PARITY_TOL, folds)
    near = old.copy()
    near[3] += 0.9e-9
    ok2, per2 = RF.parity(near, old, SC.PARITY_TOL, folds)
    far = old.copy()
    far[25] += 2e-9
    ok3, per3 = RF.parity(far, old, SC.PARITY_TOL, folds)
    tie = old.copy()
    tie[5] = [0.4, 0.4, 0.2]
    flip = tie.copy()
    flip[5] = [0.4 - 1e-12, 0.4, 0.2]
    ok4, per4 = RF.parity(flip, tie, SC.PARITY_TOL, folds)
    nan = old.copy()
    nan[0, 0] = np.nan
    ok5, _ = RF.parity(nan, old, SC.PARITY_TOL, folds)
    check(ok and per[0]["bitwise"] and ok2 and not per2[0]["bitwise"] and not ok3 and per3[0]["pass"] and not per3[1]["pass"]
          and not ok4 and not per4[0]["hard_equal"] and not ok5 and SC.PARITY_TOL == 1e-9,
          "parity: 1e-9 on every entry, exact decisions with ties to the lowest grade, non-finite values fail")
    rep, k3, kx = {"arms": {}}, {}, {}
    ST._finish(rep, k3, kx, "KS.REF", far, rng.random((4, 3)), folds, old)
    ST._finish(rep, k3, kx, "S.REF", old.copy(), rng.random((4, 3)), folds, old)
    check(list(k3) == ["S.REF"] and not rep["arms"]["KS.REF"]["parity_pass"],
          "an arm that fails parity keeps no output; the others continue")
    bad_x = rng.random((4, 3))
    bad_x[1, 2] = np.nan
    kept = ST._finish(rep, k3, kx, "PS.REF", old.copy(), bad_x, folds, old)
    nf = ST.not_produced({"b1": {"arms": rep["arms"], "absent": {}, "matching": {}}}, [])
    check(not kept and "PS.REF" not in k3 and nf["arms"]["PS.REF"] == "EXTRA_OUTPUT_NONFINITE"
          and ST.summarize({"rows": {}, "n_boot": 1, "fix_equals_three_quarters_off": {}, "grade3_recall": ""},
                           {"b1": {"arms": rep["arms"], "absent": {}}})["parity"]["PS.REF"].endswith("EXTRA_OUTPUT_NONFINITE"),
          "an arm with non-finite extra-walk outputs keeps no output and is named with its own reason")
    kept = ST._finish(rep, k3, kx, "biomech.B", old.copy(), rng.random((4, 3)), {0: folds[0]}, old)
    check(not kept and "biomech.B" not in k3 and "biomech.B" not in kx
          and rep["arms"]["biomech.B"] == {"parity_pass": False, "reason": "MISSING_FOLD_COVERAGE"},
          "missing fold coverage withholds both output arrays and records the reason")
    arms = {a: {"parity_pass": True} for a in SC.PARTS["b1"]} | {"KS.REF": rep["arms"]["KS.REF"]}
    reports = {"b1": {"arms": arms, "absent": {"PS.REF": "NOT_IN_YOUR_TUNING_RUN"}, "matching": {
        "biomech S.REF = S.REF": True, "biomech S = S.TUNED": False, "biomech S+KS.REF = KS.REF": True}}}
    why = ST.not_produced(reports, ["b2"])
    check(why["arms"]["KS.REF"] == "PARITY_FAIL_NOT_PRODUCED" and why["arms"]["PS.REF"] == "NOT_IN_YOUR_TUNING_RUN"
          and why["rows"]["biomech.S+B"] == "COMPARATOR_NOT_MATCHED" and why["arms"]["sequence.M08+S"] == "NOT_RUN_GIVEN_UP"
          and "S.REF" not in why["arms"] and "biomech.S+B" not in why["arms"], "every arm or row that is not produced is named with its reason")


def test_private_summary(tmp):
    import extension_context as E

    path = tmp / "private_summary.json"
    original_umask = os.umask(0o200)
    try:
        E.save_summary(path, {"fabricated": True}, mode=0o600)
        try:
            E.save_summary(path, {"fabricated": False}, mode=0o600)
        except E.Refused:
            exclusive = True
        else:
            exclusive = False
        active_umask = os.umask(0o200)
    finally:
        os.umask(original_umask)
    check(exclusive and path.stat().st_mode & 0o777 == 0o400 and active_umask == 0o200
          and json.loads(path.read_text(encoding="utf-8")) == {"fabricated": True},
          "summary creation respects a stricter caller umask and refuses to replace an existing file")


def test_a0_check():
    rng = np.random.default_rng(8)
    cohort = np.repeat(np.arange(4), 6)
    label = np.tile([0, 1, 2, 3, 1, 0], 4)
    rows3, extra = np.flatnonzero(label < 3), np.flatnonzero(label == 3)
    full = rng.dirichlet(np.ones(3), cohort.size)
    full[extra[2]] = [0.4, 0.4, 0.2]                       # a tie: the decision is the lowest grade
    d = types.SimpleNamespace(t={"label": label, "cohort": cohort}, rows3=rows3, extra=extra)

    def inp(p):
        return types.SimpleNamespace(a0=lambda: [(np.stack([rng.random((6, 3)), p[cohort == c]]), 1) for c in range(4)])
    keep3, keepx = {"S.REF": full[rows3]}, {"S.REF": full[extra]}
    near, far, flip = full.copy(), full.copy(), full.copy()
    near[extra[0]] += 0.5e-9
    far[extra[1]] += 2e-9
    flip[extra[2]] = [0.4 - 1e-12, 0.4, 0.2]              # within 1e-9, but another decision
    check(ST.a0_check(inp(full), d, keep3, keepx) and ST.a0_check(inp(near), d, keep3, keepx)
          and not ST.a0_check(inp(far), d, keep3, keepx) and not ST.a0_check(inp(flip), d, keep3, keepx)
          and not ST.a0_check(inp(full), d, {}, {}),
          "S.REF on all walks must equal the benchmark A0 replay: 1e-9 and identical decisions, grade-3 walks included")


def test_scope():
    rows = SC.ROWS
    primary = {r: (a, c) for r, (a, c, role) in rows.items() if role == "PRIMARY"}
    check(len(SC.ARMS) == 13 and set(SC.PARTS["b1"]) | set(SC.PARTS["b2"]) == set(SC.ARMS)
          and len(SC.PARTS["b1"]) == 7 and len(SC.PARTS["b2"]) == 6, "thirteen arms: seven tabular (B1), six MultiROCKET (B2)")
    check(primary == {"KS.REF": ("KS.REF", "S.REF"), "PS.REF": ("PS.REF", "S.REF"), "biomech.S+KS": ("biomech.S+KS", "S.TUNED"),
                      "biomech.S+B": ("biomech.S+B", "S.TUNED"), "sequence.M08+S": ("sequence.M08+S", "S.REF"),
                      "tuning.M08.F.REF": ("tuning.M08.F.REF", "S.REF"), "tuning.M08.F.TUNED": ("tuning.M08.F.TUNED", "S.TUNED")},
          "seven primary OFF differences, each against its matched speed comparator")
    check(SC.N_PRIMARY == 7 and abs(SC.PRIMARY_LEVEL - 100 * (1 - 0.05 / 7)) < 1e-12 and SC.PRIMARY_METRIC == "OFF"
          and sum(r[2] == "DESCRIPTIVE" for r in rows.values()) == 5 and all(a in SC.ARMS and (c is None or c in SC.ARMS)
                                                                             for a, c, _ in rows.values()),
          "Bonferroni level over seven; five descriptive differences; every row names existing arms")
    grid = [float(a) for a in np.logspace(3, -3, 10)] + [1.0, 1e6, 10 ** 4.5]
    check(SC.rounded_matches(215.4435, grid) == [grid[1]] and SC.rounded_matches(1.0, grid) == [1.0]
          and SC.rounded_matches(31622.7766, grid) == [10 ** 4.5] and SC.rounded_matches(215.44, grid) == []
          and RF.resolve_key(0.4642, {"alphas": grid}) == grid[5], "a recorded ridge strength names exactly one fitted value")
    refused = 0
    for key, g in ((0.5, grid), (0.1234, [0.12341, 0.12344]), (0.1234, [0.1234, 0.12341])):
        try:
            RF.resolve_key(key, {"alphas": g})
        except SC.FullPopError:
            refused += 1
    check(refused == 3, "an unknown or ambiguous ridge strength stops (exact and rounded values count together)")


def test_tuning_plan():
    alphas = [1000.0, 10.0, 1.0, 0.1]
    man = {"units": {"M08": {"s1_L64": {"L": 64, "seed": 20261201, "alphas": alphas}, "s2_L64": {"L": 64, "seed": 20261202, "alphas": alphas}}},
           "candidates": {"M08": {"REF": {"unit": "s1_L64"}, "X64": {"unit": "s1_L64"}, "SUB": {"unit": "s1_L64", "arr": "sub"},
                                  "SEED2": {"unit": "s2_L64"}}}, "gen_key": {"M08": 1.0},
           "seeds": {"M08": {"final": [0], "confirm": [0]}}, "base_seeds": [20261201, 20261202, 20261203]}

    def rec(o, tuned=("X64", 10.0), pick="X64"):
        return {"status": "COMPLETE", "ref": {"cand": "REF", "key": 0.1}, "tuned": {"cand": tuned[0], "key": tuned[1]},
                "generator_policy": "NESTED_LEVEL3", "f_gen": {"picks": {str(v): [pick, 1000.0] for v in range(4) if v != o}}}
    base = {o: {"s_ref": "LR_C1", "s_tuned": "LR_C10"} for o in range(4)}
    plan = RF.tuning_plan(man, {o: rec(o) for o in range(4)}, base)
    check(plan[0]["E.REF"] == ("s1_L64", 0.1) and plan[2]["F.REF"] == ("LR_C1", {0: ("s1_L64", 1.0), 1: ("s1_L64", 1.0), 3: ("s1_L64", 1.0)})
          and plan[3]["F.TUNED"][0] == "LR_C10", "the tuning plan is read from the records: reference key, generator key, picks, stackers")
    refused = 0
    good = {o: rec(o) for o in range(4)}
    for m, bad in ((man, {o: rec(o, pick="SUB") for o in range(4)}), (man, {o: rec(o, tuned=("SEED2", 1.0)) for o in range(4)}),
                   (man, {o: dict(rec(o), status="PENDING_REF") for o in range(4)}),
                   (dict(man, seeds={"M08": {"final": [0, 1], "confirm": [0]}}), good),
                   (dict(man, base_seeds=[20261202, 20261201]), good)):
        try:
            RF.tuning_plan(m, bad, base)
        except SC.FullPopError:
            refused += 1
    check(refused == 5, "records outside the covered transform seed, base seed or output, or incomplete records, stop")


def test_scoring():
    rng = np.random.default_rng(5)
    cohort = np.repeat(np.arange(4), 30)
    subject = cohort * 100 + np.tile(np.repeat(np.arange(6), 5), 4)
    label = rng.integers(0, 3, 120)
    label[(cohort == 0) & (subject % 3 == 0)] = 3
    label[(cohort == 2) & (np.arange(120) % 7 == 0)] = 3
    ev = FS.T4Eval(label, cohort, subject, 400, K.SEED_BOOT)
    p3 = rng.dirichlet(np.ones(3), 120)
    a = p3.argmax(1)
    b = rng.integers(0, 3, 120)
    st = FS.score(ev, {"A": a, "B": b, "A2": a.copy()}, cohort)
    check(all(FS.fix_identity(st).values()) and (st["A"]["S3"][0][[0, 2]] == 0).all() and np.isnan(st["A"]["S3"][0][[1, 3]]).all(),
          "three-grade predictors: FIX equals 0.75 x OFF in every cohort; grade-3 recall is a structural zero")
    import benchmark_metrics as M
    import benchmark_score as BS
    t = {"cohort": cohort, "label": label, "subject": subject, "medication": np.array(["NA"] * 120, dtype=object)}
    bev = BS.Evaluator(t, ["3DGait", "BMCLab", "PD-GaM", "T-SDU-PD"], 400, K.SEED_BOOT)
    confs = {n: bev.conf_people(n, a[cohort == c]) for c, n in enumerate(bev.names)}
    pt, dr = bev.stats(confs, "official_f1_012")
    check(np.array_equal(pt, st["A"]["OFF"][0]) and np.array_equal(dr, st["A"]["OFF"][1], equal_nan=True),
          "OFF and its participant draws equal the benchmark evaluator on the same decisions")
    res = FS.results({k: st[k] for k in ("A", "B")} | {"S.REF": st["B"], "KS.REF": st["A"], "S.TUNED": st["B"]},
                     {"arms": {}, "rows": {}})
    off = res["rows"]["KS.REF"]["contrast"]["OFF"]
    lo, hi = SC.bonferroni_bounds()
    want = FS.pct(st["A"]["OFF"][1].mean(axis=1) - st["B"]["OFF"][1].mean(axis=1), lo, hi)
    check(off["ci_primary"] == want and off["verdict"] == FS.verdict(want) and "ci_primary" not in res["rows"]["biomech.B"].get("contrast", {}).get("OFF", {})
          and res["rows"]["PS.REF"]["status"] == "ARM_NOT_AVAILABLE", "primary intervals at the Bonferroni level over shared draws")
    same = FS.delta(st["A"], st["A2"])["OFF"]
    check(same["point"] == 0 and same["ci95"] == [0.0, 0.0], "an arm compared with itself differs by exactly zero on every draw")
    check(FS.verdict([-0.2, -0.01]) == "DECREMENT_DETECTED" and FS.verdict([0.01, 0.2]) == "INCREMENT_DETECTED"
          and FS.verdict([-0.1, 0.1]) == "NO_DETECTED_DIFFERENCE" and FS.verdict(None) == "NOT_ESTIMABLE", "verdict rule")
    check(np.isclose(FS.agg("S3", np.array([0.0, np.nan, 0.0, np.nan])), 0.0) and np.isnan(FS.agg("OFF", np.array([0.5, np.nan, 0.2, 0.1]))),
          "sensitivities average over cohorts with the grade; other metrics need every cohort")
    check(M.official_f1_012 is FS.T4FN["OFF"] and K.N_BOOT == 50000 and K.SEED_BOOT == 20261205,
          "the 50,000 benchmark draws and the benchmark metric functions are used")


# ================================================================================================ static rules
def test_static():
    texts = {f: (CODE / f).read_text(encoding="utf-8") for f in FULLPOP}
    names = {c[0] for c in FT.tab_configs()}                                  # all twelve learner names

    def scanned(t):
        """Syntax tree without TAB_EXTRA, the public learner grid that test_copies checks against the other grids."""
        tree = ast.parse(t)
        tree.body = [st for st in tree.body if not (isinstance(st, ast.Assign) and any(
            isinstance(x, ast.Name) and x.id == "TAB_EXTRA" for x in st.targets))]
        return tree
    trees = {f: scanned(t) for f, t in texts.items()}
    consts, imports, idents = [], set(), set()
    for f, tree in trees.items():
        for x in ast.walk(tree):
            if isinstance(x, ast.Constant) and isinstance(x.value, str):
                consts.append((f, x.value))
            if isinstance(x, ast.Import):
                imports |= {a.name.split(".")[0] for a in x.names}
            if isinstance(x, ast.ImportFrom):
                imports.add((x.module or "").split(".")[0])
            if isinstance(x, ast.Name):
                idents.add(x.id)
    check(not any(v in names for _, v in consts), "no learner choice is a constant of the extension (choices are read from your records)")
    check(not any(re.fullmatch(r"[0-9a-f]{40,64}", v) for _, v in consts) and not any(re.search(r"(/(home|mnt|media|tmp|Users)/|https?://)", v) for _, v in consts),
          "no digest, absolute path or address is a constant of the extension")
    counts = [x.lineno for tree in trees.values() for x in ast.walk(tree) if isinstance(x, (ast.List, ast.Tuple, ast.Set, ast.Dict))
              and sum(isinstance(e, ast.Constant) and type(e.value) is int and e.value >= 3
                      for e in (x.values if isinstance(x, ast.Dict) else x.elts)) >= 2]
    floats = [x.value for tree in trees.values() for x in ast.walk(tree) if isinstance(x, ast.Constant) and type(x.value) is float
              and x.value not in (0.0, 0.05, 0.5, 0.75, 1.0, 2.0, 2.5, 97.5, 100.0, 1e-9, 1e-12)]
    check(len(names) == 12 and not any("LOCKED" in i for i in idents) and not counts and not floats,
          "no per-fold choice, ridge strength, list of counts or other data value is written into the extension")
    check(not ({"torch", "numba", "sktime"} & imports) and "sequence_pipeline" not in imports and "tuning_units" not in imports
          and "tuning_select" not in imports and "tuning_m08" not in imports, "the extension imports no torch, numba or module that imports torch")
    import sequence_multirocket as MR
    rocket = {n for st in ast.parse((CODE / "sequence_multirocket.py").read_text(encoding="utf-8")).body
              for n in ([st.name] if isinstance(st, (ast.FunctionDef, ast.ClassDef)) else [])}
    check(rocket == {"ScoreShapeError", "MultiRocketTransform", "ridge_fit_scores", "pseudo_proba"} and "build_network" in
          (CODE / "sequence_multirocket.py").read_text(encoding="utf-8") and not hasattr(MR, "MultiRocket"),
          "the MultiROCKET transform is still not distributed; the adapter needs your file")
    banned = re.compile(r"disclos|suppress|release.?check|small.?cell", re.I)
    check(not any(banned.search(t) for t in texts.values()), "no restricted release-check engine is part of the extension")
    doc = (REPO / "docs" / "full_population_protocol.md").read_text(encoding="utf-8")
    check(all(w in doc for w in ("not privacy", "grade 3", "1e-9", "Bonferroni", "B3", "K alone", "two", "--network-module M08=FILE")),
          "the protocol states the privacy status, the scope and the coverage limits")


# ================================================================================================ end to end
DRIVER = r'''
import contextlib, importlib.abc, io, json, os, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("torch", "numba", "cupy", "jax", "tensorflow"):
            raise ImportError("blocked in this test: " + name)
        return None
sys.meta_path.insert(0, Block())
code, tests, cfg = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path[:0] = [code, tests]
import numpy as np
import p1_core as Q
import p1_smoke_tests as T1
Q.CONFIGS = T1.FAST
import extension_fixtures as F
import p0_core as P
import search_constants as K
import sequence_common as CM
P.N_BOOT, K.N_BOOT = 20, 200
F.redirect(F.cohorts(design={k: tuple(v) for k, v in cfg["people"].items()}, seconds=tuple(cfg["seconds"]), grades=cfg["grades"]), cfg["data"])
CM.ASSET_SHA256["SMPL_NEUTRAL.npz"] = CM.sha256_file(cfg["smpl"])
import fullpop_fit as FT
seen = []
guard = FT._guard_train
def spy(y):
    y = np.asarray(y)
    seen.append(int(y.max()) if y.size else -1)
    return guard(y)
FT._guard_train = spy
import run_full_population as R
import fullpop_steps as ST
import extension_context as EC
# This child reads fabricated fixtures only. Retain the actual mismatch diagnostics instead of
# crashing in the parent when a rejected descriptor arm has no fold record.
original_run_b1 = ST.run_b1
def diagnostic_b1(inp, d, *args, **kwargs):
    result = original_run_b1(inp, d, *args, **kwargs)
    if not result[0]["feature_parity_B"]:
        import biomech_features as BF
        import biomech_common as BC
        import sequence_kinematics as BK
        from pathlib import Path
        old, new = inp.biomech()["B_all"], d.B[d.rows3]
        def describe(left, right):
            nan_same = np.isnan(left) == np.isnan(right)
            valid = np.isfinite(left) & np.isfinite(right)
            different = valid & (left != right)
            return {"shape_equal": left.shape == right.shape,
                    "nan_mask_equal": bool(nan_same.all()),
                    "finite_difference_count": int(different.sum()),
                    "max_abs_difference": float(np.abs(left[valid] - right[valid]).max()) if valid.any() else None,
                    "different_descriptors": [name for j, name in enumerate(BF.NAMES)
                        if different[:, j].any() or not nan_same[:, j].all()]}
        print("FABRICATED_FEATURE_PARITY_DIAGNOSTIC", json.dumps(describe(old, new), sort_keys=True))
        # Compare with the original descriptor extraction path in the same child.
        original_path = np.full_like(old, np.nan)
        j0 = BK.load_smpl()["J0"]
        for row, _, pose, fps in BC.iter_raw_walks(Path(cfg["data"]), d.t["speed"][d.rows3]):
            original_path[row] = BF.walk_features(np.asarray(pose, dtype=np.float64), float(fps), j0, return_aux=True)[0]
        print("FABRICATED_ORIGINAL_PATH_VS_STORED", json.dumps(describe(old, original_path), sort_keys=True))
        print("FABRICATED_ORIGINAL_PATH_VS_FULLPOP", json.dumps(describe(new, original_path), sort_keys=True))
    return result
ST.run_b1 = diagnostic_b1
def check_summary_creation(*args, **kwargs):
    f = open(*args, **kwargs)
    if os.fstat(f.fileno()).st_mode & 0o077:
        f.close()
        raise AssertionError("summary must be private from creation")
    return f
EC.open = check_summary_creation
os.umask(0o022)
out = []
for argv in cfg["runs"]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        c = R.main(argv)
    mask = os.umask(0o022)
    if mask != 0o022:
        raise AssertionError("caller umask was not restored")
    out.append([c, buf.getvalue()])
json.dump({"runs": out, "torch": any(m.split(".")[0] == "torch" for m in sys.modules), "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "train_max": max(seen) if seen else None, "n_train": len(seen)}, open(cfg["report"], "w"))
'''


def child(tmp, data, runs, name):
    cfg = {"people": PEOPLE, "seconds": SECONDS, "grades": GRADES, "data": str(data), "smpl": str(tmp / "assets" / "body.npz"),
           "runs": runs, "report": str(tmp / f"{name}.json")}
    script = tmp / "driver.py"
    script.write_text(DRIVER, encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    done = subprocess.run([sys.executable, "-I", "-B", str(script), str(CODE), str(Path(__file__).resolve().parent), json.dumps(cfg)],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    if done.returncode:
        print(done.stdout[-3000:])
        return None
    return json.loads((tmp / f"{name}.json").read_text())


def run(fn, argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = fn(argv)
    return code, out.getvalue()


def tail(code, text):
    return "" if code == 0 else " [" + text.strip()[-200:] + "]"


INEXACT = [float(a) for i, a in enumerate(np.logspace(3, -3, 10)) if i in (1, 2, 4, 5)]   # none exact at four decimals


def inexact(man):
    """The reduced tuning manifest with MultiROCKET ridge strengths that a record prints rounded."""
    man["units"]["M08"]["s1_L64"]["alphas"] = list(INEXACT)
    for c in ("REF", "SUB"):
        man["candidates"]["M08"][c]["grid"] = [INEXACT[0], INEXACT[1], INEXACT[3]]
    man["candidates"]["M08"]["X64"]["grid"] = list(INEXACT)
    man["gen_key"]["M08"] = INEXACT[2]
    return man


def upstream(tmp, data, out, argv):
    """P0, P1, benchmark, sequence (comparators, MultiROCKET s1_L64), tuning (MultiROCKET only), descriptors."""
    import extension_tuning_tests as TT
    import run_benchmark as RB
    import run_biomech as RBM
    import run_p0 as R0
    import run_p1 as R1
    import run_sequence as RS
    import run_tuning as RT
    import sequence_campaign as D
    import sequence_common as CM
    import sequence_metrics as MET
    import tuning_manifest as M
    import tuning_reference as SEQ
    import tuning_score as SCO
    import biomech_common as BC
    paths = F.assets(tmp / "assets", checkpoint=False)
    transform = tmp / "transform.py"
    transform.write_text(F.TOY_TRANSFORM, encoding="utf-8")
    terms = ["--smpl", str(paths["SMPL_NEUTRAL.npz"]), "--accept-third-party-terms"]
    m08 = ["--network-module", f"M08={transform}", "--accept-third-party-terms"]
    ok = run(R0.main, argv)[0] == 0 and run(R1.main, argv)[0] == 0
    code, text = run(RB.main, argv)
    check(ok and code == 0, "upstream: P0, P1 and the benchmark complete" + tail(code, text))
    D.RunContext = functools.partial(D.RunContext, m08_settings=(("s1_L64", 20261201, 64),), draws=F.draws, draw_label="FABRICATED")
    steps = [("sequence comparators", RS.main, ["comparators", *argv]), ("sequence multirocket", RS.main, ["multirocket", *argv, *terms, *m08[:2]])]
    M.real_manifest = lambda k, s, d: inexact(TT.reduced_manifest(k, s, d))
    SCO.draw_counts = lambda env, ctx: F.draws(ctx.data)
    SEQ.SEEDS = (20261201,)
    steps += [(f"tuning {s}", RT.main, [s, *argv, *more]) for s, more in (
        ("prepare", ["--families", "M08"]), ("cpu_tab", []), ("m08", terms + m08[:2]), ("screen", terms), ("confirm", terms),
        ("final", terms), ("readout", m08), ("score", m08))]
    MET.draw_set = lambda: (F.draws(BC.load_data(data, need_grade=False, medication=False)), "FABRICATED")
    steps += [("descriptors features", RBM.main, ["features", *argv, *terms]), ("descriptors select", RBM.main, ["select", *argv])]
    for name, fn, a in steps:
        CM._NETWORKS.clear()
        code, text = run(fn, a)
        check(code == 0, f"upstream: {name} completes" + tail(code, text))
        if code:
            return None
    CM._NETWORKS.clear()
    return paths, transform


def reseal_tuning(out, group, arm, rng):
    """A consistent but different stored prediction: the sealed tuning group is written again with its hashes."""
    root = out / "restricted" / "tuning" / "sealed"
    with np.load(root / f"{group}.npz", allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    p = arrays[arm]
    rows = np.flatnonzero(p[:, 0] >= 0)[:3]
    p[rows] = p[rows][:, [1, 2, 0]] + 1e-6 * rng.random((rows.size, 3))
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    (root / f"{group}.npz").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    meta = json.loads((root / f"{group}.json").read_text())
    meta["npz_sha256"] = sha
    (root / f"{group}.json").write_text(json.dumps(meta, sort_keys=True, indent=1))
    man = json.loads((root / "seal_manifest.json").read_text())
    man["groups"][group] = sha
    (root / "seal_manifest.json").write_text(json.dumps(man, sort_keys=True, indent=1))


def rewrite_npz(path, change):
    """Changes the arrays of an .npz file in place; returns the new content hash."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    change(arrays)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    path.write_bytes(buf.getvalue())
    return hashlib.sha256(buf.getvalue()).hexdigest()


def edit_json(path, change):
    obj = json.loads(path.read_text())
    change(obj)
    path.write_text(json.dumps(obj, sort_keys=True, indent=1))


def flip_byte(path):
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))


def test_end_to_end(tmp):
    tmp.mkdir(parents=True, exist_ok=True)
    data, out = tmp / "data", tmp / "out"
    F.redirect(F.cohorts(design=PEOPLE, seconds=SECONDS, grades=GRADES), data)
    argv = ["--data-dir", str(data), "--out-dir", str(out)]
    real = (P.run_analysis, P.null_calibration, Q.run_analysis, Q.finish_with_null)
    P.run_analysis = lambda t: real[0](t, n_boot=20)
    P.null_calibration = lambda t, o: real[1](t, o, n_perm=2)
    Q.run_analysis = lambda t: real[2](t, n_boot=20, configs=Q.CONFIGS)
    Q.finish_with_null = lambda t, r, s: real[3](t, r, s, n_null=3, null_budget_s=60)
    P.N_BOOT, K.N_BOOT = 20, 200
    got = upstream(tmp, data, out, argv)
    if got is None:
        return
    paths, transform = got
    info = json.loads((out / "restricted" / "tuning" / "sealed" / "R3.M08.json").read_text())["info"]["R3"]
    keys = [r["ref"]["key"] for r in info.values()] + [r["tuned"]["key"] for r in info.values()] \
        + [k for r in info.values() for _, k in r["f_gen"]["picks"].values()]
    check(len(keys) == 20 and all(k not in INEXACT and len(SC.rounded_matches(k, INEXACT)) == 1 for k in keys),
          "every ridge strength in the tuning records is printed rounded, so every refit must resolve it")
    copies = {k: tmp / k for k in ("spare", "damaged", "nom08", "mism")}
    for c in copies.values():
        shutil.copytree(out, c)
    smpl = ["--smpl", str(paths["SMPL_NEUTRAL.npz"]), "--accept-third-party-terms"]
    m08 = ["--network-module", f"M08={transform}"]
    runs = [["score", *argv], ["b1", *argv], ["b2", *argv, *smpl], ["audit", *argv, *smpl, *m08], ["b1", *argv, *smpl],
            ["b1", *argv, *smpl], ["b2", *argv, *smpl, *m08]]
    rep = child(tmp, data, runs, "main")
    if rep is None:
        check(False, "the child process completes")
        return
    codes = [c for c, _ in rep["runs"]]
    texts = [t for _, t in rep["runs"]]
    check(codes[0] == 20 and "RUN_FIRST:b1" in texts[0], "score refuses to start before b1")
    check(codes[1] == 20 and ("TERMS_NOT_ACCEPTED" in texts[1] or "ASSET_PATH_MISSING" in texts[1]), "b1 needs the body-model file and the terms flag")
    check(codes[2] == 20 and "NETWORK_NOT_DISTRIBUTED:M08" in texts[2], "b2 stops without your MultiROCKET transform")
    check(codes[3] == 0 and texts[3].count("AUDIT matching PASS") == 5 and "b2 inputs PASS" in texts[3],
          "audit: every input verifies and every comparator is matched" + tail(codes[3], texts[3]))
    check(codes[4] == 0, "b1 completes" + tail(codes[4], texts[4]))
    check(codes[5] == 10, "b1 runs once")
    check(codes[6] == 0, "b2 completes" + tail(codes[6], texts[6]))
    if codes[4] or codes[6]:
        return
    later = {k: tmp / k for k in ("pre_inputs", "pre_data", "pre_a0")}
    for c in later.values():
        shutil.copytree(out, c)
    flip_byte(later["pre_inputs"] / "restricted" / "biomech" / "sealed" / "R3.npz")
    edit_json(later["pre_data"] / "restricted" / "full_population" / "b2.json",
              lambda r: r["data"].update(campaign=r["data"]["campaign"][::-1]))
    edit_json(later["pre_a0"] / "restricted" / "full_population" / "b1.json",
              lambda r: r.update({"S.REF_equals_benchmark_A0_on_all_walks": False}))
    arg = {k: ["--data-dir", str(data), "--out-dir", str(c)] for k, c in {**copies, **later}.items()}
    runs2 = [["score", *argv, "--give-up", "b2"], ["score", *argv], ["score", *argv], ["audit", *argv, *smpl, *m08],
             ["score", *arg["pre_inputs"]], ["score", *arg["pre_data"]], ["score", *arg["pre_a0"]]]
    rep2 = child(tmp, data, runs2, "score")
    if rep2 is None:
        check(False, "the score child process completes")
        return
    codes2 = [c for c, _ in rep2["runs"]]
    texts2 = [t for _, t in rep2["runs"]]
    check(codes2[0] == 20 and "STEP_WAS_RUN:b2" in texts2[0], "score refuses --give-up for a step that ran")
    check(codes2[1] == 0 and codes2[2] == 10, "score completes once" + tail(codes2[1], texts2[1]))
    check(codes2[3] == 0 and texts2[3].count("AUDIT matching PASS") == 5, "audit still runs after the score and writes nothing")
    check(codes2[4] == 20 and "INPUTS_CHANGED_SINCE_REFIT" in texts2[4], "score stops if a file read by the refits changed since")
    check(codes2[5] == 20 and "DATA_CHANGED_SINCE_REFIT" in texts2[5], "score stops if a refit was made on other data")
    check(codes2[6] == 20 and "COMPARATOR_NOT_MATCHED" in texts2[6], "score stops unless S.REF equals the benchmark A0 replay")
    check(all(r["torch"] is False and r["cuda"] == "" for r in (rep, rep2)), "no torch module was imported and no GPU was visible (CPU only)")
    check(rep["n_train"] > 40 and rep["train_max"] == 2, "every training set of every refit held grades 0-2 only")
    store = out / "restricted" / "full_population"
    if codes2[1]:
        return
    b1, b2 = (json.loads((store / f"{p}.json").read_text()) for p in ("b1", "b2"))
    b1_ok = (all(a in b1["arms_kept"] for a in SC.PARTS["b1"])
             and b1["feature_parity_B"] and b1["S.REF_equals_benchmark_A0_on_all_walks"])
    b2_ok = all(a in b2["arms_kept"] for a in SC.PARTS["b2"])
    check(b1_ok, "b1: every tabular arm reproduces its stored predictions; descriptors and the benchmark A0 replay agree")
    check(b2_ok, "b2: every MultiROCKET arm reproduces its stored predictions")
    if not (b1_ok and b2_ok):
        print("FABRICATED_B1_DIAGNOSTIC", json.dumps({"feature_parity_B": b1["feature_parity_B"],
              "A0": b1["S.REF_equals_benchmark_A0_on_all_walks"], "arms": b1["arms"]}, sort_keys=True), flush=True)
        print("FABRICATED_B2_DIAGNOSTIC", json.dumps(b2["arms"], sort_keys=True), flush=True)
        for t in (texts[4], texts[6]):
            for line in t.splitlines():
                if line.startswith(("FABRICATED_", "PARITY ")):
                    print(line, flush=True)
        return  # the suite already failed; do not mask the failure with a missing-fold KeyError
    check(all(set(a.get("folds", {})) == set(map(str, range(4)))
              and all(f.get("bitwise") for f in a["folds"].values())
              for p in (b1, b2) for a in p["arms"].values()),
          "every refit is bitwise equal to the stored predictions on fabricated data, rounded ridge keys included")
    check(all(p["inputs"] and all(not k.startswith("/") for k in p["inputs"]) for p in (b1, b2))
          and "restricted/biomech/sealed/R3.npz" in b1["inputs"] and "restricted/tuning/sealed/R3.M08.npz" in b2["inputs"]
          and "restricted/tuning/sealed/R3.M08.npz" not in b1["inputs"], "each refit records the upstream files that it read")
    res = json.loads((store / "score" / "result.json").read_text())
    summ = json.loads((out / "full_population.json").read_text())
    nx = int(sum(np.asarray([r["UPDRS_GAIT"] for c in F.cohorts(design=PEOPLE, seconds=SECONDS, grades=GRADES).values()
                             for w in c.values() for r in w.values()]) == 3))
    arrays = np.load(store / "b1.npz", allow_pickle=False)
    check(nx > 0 and arrays["S.REF|X"].shape == (nx, 3) and all(r["status"] == "PRODUCED" for r in res["rows"].values()),
          "every row is produced and the extra walks are the grade-3 walks")
    check(all(res["fix_equals_three_quarters_off"].values()) and all(res["levels"][a]["S3"]["point"] == 0 for a in res["levels"]),
          "every arm: FIX = 0.75 x OFF and grade-3 recall is zero")
    bench = json.loads((out / "restricted" / "benchmark" / "score" / "result.json").read_text())
    a0 = bench["arms"]["A0_P1_REPLAY"]["official_f1_012"]["M_equal_cohort"]
    lv = res["levels"]["S.REF"]["OFF"]
    check(abs(a0["point"] - lv["point"]) < 1e-12 and np.allclose(a0["ci95"], lv["ci95"], atol=1e-12, rtol=0),
          "S.REF on all walks reproduces the benchmark A0 OFF value and interval")
    text = json.dumps(summ)
    check(summ["n_primary"] == 7 and all("verdict" in v for v in summ["rows"].values() if v["role"] == "PRIMARY")
          and "per_cohort" not in text and "confusion" not in text and F.MARK not in text
          and all(len(str(v["OFF_difference"]).split(".")[-1]) <= 2 for v in summ["rows"].values() if "OFF_difference" in v),
          "the summary holds statuses, verdicts and two-decimal primary differences only")
    check(oct(store.stat().st_mode & 0o777) == "0o700" and all(p.stat().st_mode & 0o077 == 0 for p in store.rglob("*") if p.is_file())
          and (out / "full_population.json").stat().st_mode & 0o077 == 0,
          "the restricted outputs and the summary are readable by their owner only")

    # variants, each on its own copy of the upstream results
    reseal_tuning(copies["spare"], "R3.base", "KS.REF", np.random.default_rng(6))          # a stored prediction differs
    feats = copies["spare"] / "restricted" / "biomech"
    sha = rewrite_npz(feats / "features" / "B_all.npz", lambda a: a["B"].__setitem__((0, 0), 123.0))
    edit_json(feats / "features" / "manifest.json", lambda m: m.update(npz_sha256=sha))
    edit_json(feats / "sealed" / "seal_manifest.json", lambda m: m.update(feature_store_sha256=sha))
    seal = copies["nom08"] / "restricted" / "tuning" / "sealed"                             # a tuning run without M08
    edit_json(seal / "seal_manifest.json", lambda m: m["groups"].pop("R3.M08"))
    for ext in ("npz", "json"):
        (seal / f"R3.M08.{ext}").unlink()
    repl = copies["mism"] / "restricted" / "sequence" / "replay"                          # another speed comparator
    sha = rewrite_npz(repl / "s_comparator.npz", lambda a: a.__setitem__("S", a["S"][:, [1, 2, 0]]))
    edit_json(repl / "s_comparator.json", lambda m: m.update(npz_sha256=sha))
    runs3 = [["b1", *arg["spare"], *smpl], ["score", *arg["spare"], "--give-up", "b2"],
             ["audit", *arg["nom08"]], ["b1", *arg["nom08"], *smpl], ["score", *arg["nom08"], "--give-up", "b2"],
             ["audit", *arg["mism"], *smpl, *m08], ["audit", *arg["damaged"]]]
    flip_byte(copies["damaged"] / "restricted" / "biomech" / "sealed" / "R3.npz")
    rep3 = child(tmp, data, runs3, "variants")
    if rep3 is None:
        check(False, "the variant child process completes")
        return
    c3 = [c for c, _ in rep3["runs"]]
    t3 = [t for _, t in rep3["runs"]]
    if c3[:2] == [0, 0]:
        st = copies["spare"] / "restricted" / "full_population"
        b1x = json.loads((st / "b1.json").read_text())
        rows = {r: v["status"] for r, v in json.loads((st / "score" / "result.json").read_text())["rows"].items()}
        check(not b1x["arms"]["KS.REF"]["parity_pass"] and "KS.REF" not in b1x["arms_kept"] and "KS.REF|X" not in np.load(st / "b1.npz").files
              and rows["KS.REF"] == "PARITY_FAIL_NOT_PRODUCED" and rows["biomech.S+KS"] == "COMPARATOR_NOT_MATCHED"
              and rows["PS.REF"] == "PRODUCED" and rows["tuning.M08.F.REF"] == "NOT_RUN_GIVEN_UP",
              "a parity failure discards that arm's extra outputs unread; its rows are named; the others are produced")
        check(not b1x["feature_parity_B"] and rows["biomech.B"] == rows["biomech.S+B"] == rows["biomech.S+B.vs_S.REF"] == "FEATURE_PARITY_FAIL"
              and b1x["arms"]["biomech.S+KS"]["parity_pass"], "descriptors that differ from the stored ones stop only the descriptor arms")
    else:
        check(False, "the parity and feature variant completes" + tail(c3[1] or c3[0], t3[1] or t3[0]))
    ok = c3[2:5] == [0, 0, 0] and "AUDIT b1 inputs PASS" in t3[2] and "b2 inputs NOT_CHECKED" in t3[2]
    if ok:
        rows = json.loads((copies["nom08"] / "restricted" / "full_population" / "score" / "result.json").read_text())["rows"]
        ok = all(rows[r]["status"] == ("NOT_RUN_GIVEN_UP" if SC.ROWS[r][0] in SC.PARTS["b2"] else "PRODUCED") for r in rows)
    check(ok, "without the MultiROCKET records of the tuning run, b1 and score --give-up b2 complete" + tail(c3[4], t3[4]))
    check(c3[5] == 0 and "AUDIT matching FAIL rows_not_produced=sequence.M08,sequence.M08+S sequence comparator S = S.REF" in t3[5],
          "audit names the rows that a mismatched sequence comparator withholds")
    check(c3[6] == 20 and "INPUT_HASH" in t3[6], "a changed upstream file stops the audit")
    check(rep3["torch"] is False and rep3["cuda"] == "", "no torch module was imported in the variant runs")


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_copies()
        test_tabular()
        test_sequence_fold(tmp / "seq")
        test_tuning_unit_and_stack(tmp / "tun")
        test_parity()
        test_private_summary(tmp)
        test_a0_check()
        test_scope()
        test_tuning_plan()
        test_scoring()
        test_static()
        test_end_to_end(tmp / "e2e")
    if FAILS:
        print(f"EXTENSION_FULLPOP_FAILED {len(FAILS)}")
        return 1
    print("EXTENSION_FULLPOP_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
