#!/usr/bin/env python3
"""Synthetic tests of the table-completion scoring module and CLI (table_completion_v1).

No clinical file, network, checkpoint, body model or GPU is used. Every number here is fabricated and
is never evidence. End-to-end CLI tests execute in a child process where torch cannot be imported.
"""
from __future__ import annotations

import ast
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "scripts" / "care_pd"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error  # noqa: E402

import p1_core as Q  # noqa: E402
import p1_smoke_tests as T1  # noqa: E402

Q.CONFIGS = T1.FAST  # set before importing modules that copy CONFIGS
import benchmark_core as BC  # noqa: E402
import common as C  # noqa: E402
import extension_fixtures as F  # noqa: E402
import fullpop_score as FS  # noqa: E402
import gait_site_r1c as R1C  # noqa: E402
import sequence_metrics as SM  # noqa: E402
import table_completion_score as TS  # noqa: E402

FAILS = []
PEOPLE = {"3DGait": (8, 3), "BMCLab": (8, 4), "PD-GaM": (8, 3), "T-SDU-PD": (8, 3)}
GRADES = {"3DGait": 4, "PD-GaM": 4}
SECONDS = (1.6, 3.0)


def check(cond, name):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        FAILS.append(name)


def raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    return None


def test_cutpoints_and_validators():
    # q = P(1) + 2*P(2)
    p = np.array([
        [0.8, 0.2, 0.0],  # q = 0.2  (< 0.5 -> 0)
        [0.5, 0.5, 0.0],  # q = 0.5  (== 0.5 -> 1)
        [0.2, 0.6, 0.2],  # q = 1.0  (0.5 <= q < 1.5 -> 1)
        [0.0, 0.5, 0.5],  # q = 1.5  (== 1.5 -> 2)
        [0.0, 0.1, 0.9],  # q = 1.9  (> 1.5 -> 2)
    ])
    h, near = TS.cutpoint_hard(p, 0.5, 1.5)
    check(h.tolist() == [0, 1, 1, 2, 2], "cutpoint_hard boundary rule q < t1, t1 <= q < t2, q >= t2")
    check(near == 2, "cutpoint_hard counts walks within guard of finite thresholds")

    p_guard = np.array([
        [0.5 + 1e-6, 0.5 - 1e-6, 0.0],  # |q - 0.5| = 1e-6 <= 2e-6
        [0.5 - 3e-6, 0.5 + 3e-6, 0.0],  # |q - 0.5| = 3e-6 > 2e-6
    ])
    _, near_g = TS.cutpoint_hard(p_guard, 0.5, 1.5, guard=2e-6)
    check(near_g == 1, "cutpoint_hard respects exact guard=2e-6 boundary")

    h_lo_none, near_lo = TS.cutpoint_hard(p, None, 1.5)
    check(h_lo_none.tolist() == [1, 1, 1, 2, 2] and near_lo == 1, "cutpoint_hard treats t1=None as -inf")
    h_hi_none, near_hi = TS.cutpoint_hard(p, 0.5, None)
    check(h_hi_none.tolist() == [0, 1, 1, 1, 1] and near_hi == 1, "cutpoint_hard treats t2=None as +inf")
    h_both_none, near_both = TS.cutpoint_hard(p, None, None)
    check(h_both_none.tolist() == [1, 1, 1, 1, 1] and near_both == 0, "cutpoint_hard treats (None, None) as (-inf, +inf)")

    check(raises(TS.TableCompletionError, TS.cutpoint_hard, p, 1.5, 0.5) is not None, "cutpoint_hard rejects t1 > t2")
    check(raises(TS.TableCompletionError, TS.cutpoint_hard, p, True, 1.5) is not None, "cutpoint_hard rejects bool threshold")
    check(raises(TS.TableCompletionError, TS.cutpoint_hard, p, float("nan"), 1.5) is not None, "cutpoint_hard rejects NaN threshold")
    check(raises(TS.TableCompletionError, TS.cutpoint_hard, p, 0.5, float("inf")) is not None, "cutpoint_hard rejects inf threshold")
    check(raises(TS.TableCompletionError, TS.cutpoint_hard, np.ones((2, 4)) / 4, 0.5, 1.5) is not None, "cutpoint_hard rejects wrong width")

    good_r1c = {"D1": {"arms": {"S": {"per_site": {c: {"source_thresholds": [0.4, 1.4]} for c in TS.COHORTS}}}}}
    got = TS.extract_r1c_thresholds(good_r1c)
    check(got == [(0.4, 1.4)] * 4, "extract_r1c_thresholds reads valid per-cohort cutpoints")
    bad_r1c = copy.deepcopy(good_r1c)
    del bad_r1c["D1"]["arms"]["S"]["per_site"]["BMCLab"]
    check(raises(TS.TableCompletionError, TS.extract_r1c_thresholds, bad_r1c) is not None, "extract_r1c_thresholds rejects missing cohort")
    bad_order = copy.deepcopy(good_r1c)
    bad_order["D1"]["arms"]["S"]["per_site"]["3DGait"]["source_thresholds"] = [1.5, 0.5]
    check(raises(TS.TableCompletionError, TS.extract_r1c_thresholds, bad_order) is not None, "extract_r1c_thresholds rejects reversed thresholds")
    bad_len = copy.deepcopy(good_r1c)
    bad_len["D1"]["arms"]["S"]["per_site"]["3DGait"]["source_thresholds"] = [0.5]
    check(raises(TS.TableCompletionError, TS.extract_r1c_thresholds, bad_len) is not None, "extract_r1c_thresholds rejects wrong length")
    check(raises(TS.TableCompletionError, TS.extract_r1c_thresholds, {}) is not None, "extract_r1c_thresholds rejects missing schema")

    check(TS.check_proba(np.empty((0, 3)), 0, 3, "empty").shape == (0, 3), "check_proba accepts empty (0, 3)")
    check(raises(TS.TableCompletionError, TS.check_proba, np.array([[True, False, False]]), 1, 3, "b") is not None, "check_proba rejects bool")
    check(raises(TS.TableCompletionError, TS.check_proba, np.array([[0.5, 0.5, 0.5]]), 1, 3, "s") is not None, "check_proba rejects unnormalized rows")
    check(raises(TS.TableCompletionError, TS.check_proba, np.array([[-0.01, 0.51, 0.5]]), 1, 3, "n") is not None, "check_proba rejects negative probs")
    check(raises(TS.TableCompletionError, TS.check_proba, np.array([[np.nan, 0.5, 0.5]]), 1, 3, "nan") is not None, "check_proba rejects NaN")


def test_formatting_and_blocks():
    check(TS.format_fixed(0.5174, 3) == "0.517", "format_fixed 3 dp")
    check(TS.format_fixed(0.5174, 2) == "0.52", "format_fixed 2 dp")
    check(TS.format_fixed(0.125, 2) == "0.12" and TS.format_fixed(0.375, 2) == "0.38", "format_fixed uses round-half-to-even")
    check(TS.format_fixed(0.05, 2, signed=True) == "+0.05", "format_fixed signed positive")
    check(TS.format_fixed(-0.05, 2, signed=True) == "-0.05", "format_fixed signed negative")
    check(TS.format_fixed(-0.0001, 3, signed=True) == "0.000", "format_fixed strips sign from formatted zero (3 dp)")
    check(TS.format_fixed(0.001, 2, signed=True) == "0.00", "format_fixed strips sign from formatted zero (2 dp)")
    check(TS.format_fixed(-0.0, 3, signed=False) == "0.000", "format_fixed strips minus from unsigned -0.0")
    check(TS.format_fixed(None, 3) is None and TS.format_fixed(float("nan"), 3) is None, "format_fixed returns None for None/NaN")

    blk = {"point": 0.1, "ci95": [-0.05, 0.25], "per_cohort": {"3DGait": 0.2, "BMCLab": None}, "n_undefined_draws": 1}
    neg = TS.negate_block(blk)
    check(neg["point"] == -0.1 and neg["ci95"] == [-0.25, 0.05] and neg["per_cohort"] == {"3DGait": -0.2, "BMCLab": None},
          "negate_block flips point, reverses CI bounds, and preserves None")

    a = TS.as_block({"M": {"point": 0.5, "ci95": [0.4, 0.6]}, "per_cohort": {"3DGait": {"point": 0.5}}})
    check(a == {"point": 0.5, "ci95": [0.4, 0.6], "per_cohort": {"3DGait": 0.5}}, "as_block reads nested M and per_cohort dicts")
    b = TS.as_block({"M_equal_cohort": 0.5})
    check(b == {"point": 0.5, "ci95": None, "per_cohort": None}, "as_block reads scalar M_equal_cohort")
    check(raises(TS.TableCompletionError, TS.as_block, {"M": True}) is not None, "as_block rejects bool scalar")

    c_ok = TS.compare_block(a, {"point": 0.5 + 1e-7, "ci95": [0.4, 0.6], "per_cohort": {"3DGait": 0.5}}, 5e-7)
    check(c_ok["ok"] and c_ok["n_numbers"] == 4, "compare_block passes within tolerance")
    c_bad = TS.compare_block(a, {"point": 0.5 + 1e-5, "ci95": [0.4, 0.6], "per_cohort": None}, 5e-7)
    check(not c_bad["ok"], "compare_block fails outside tolerance")
    c_none = TS.compare_block({"point": None, "ci95": None}, {"point": 0.5, "ci95": None, "per_cohort": None}, 1.0)
    check(not c_none["ok"] and c_none["max_abs_dev"] is None, "compare_block fails on one-sided None")
    c_skip = TS.compare_block(a, {"point": 0.5, "ci95": [0.4, 0.6], "per_cohort": {"3DGait": 0.9}}, 1e-6, per_cohort=False)
    check(c_skip["ok"], "compare_block skips per_cohort when disabled")
    check(raises(TS.TableCompletionError, TS.compare_block, a, {"point": 0.5, "ci95": [0.4], "per_cohort": None}, 1.0) is not None,
          "compare_block rejects malformed ci95")


def test_math_views_and_draw_separation():
    rng = np.random.default_rng(20261217)
    label, cohort, subject = [], [], []
    hard4, hard3 = [], []
    for c in range(4):
        n_subj, w = 10, 3
        k_true = 4 if c in (0, 2) else 3
        yc = np.array([(s + i) % k_true for s in range(n_subj) for i in range(w)], dtype=int)
        sc = np.array([c * 100 + s for s in range(n_subj) for i in range(w)], dtype=int)
        p4 = rng.integers(0, 4, size=yc.size)
        p3 = rng.integers(0, 3, size=yc.size)
        label.append(yc)
        cohort.append(np.full(yc.size, c, dtype=int))
        subject.append(sc)
        hard4.append(p4)
        hard3.append(p3)
    label = np.concatenate(label)
    cohort = np.concatenate(cohort)
    subject = np.concatenate(subject)

    ev4 = FS.T4Eval(label, cohort, subject, n_boot=30, seed=20261205)
    st_t4 = TS.t4_stats_view(ev4, hard4, view="T4")
    st_t3 = TS.t4_stats_view(ev4, hard4, view="T3")
    st_p3 = TS.t4_stats_view(ev4, hard3, view="T4")

    ok = True
    for c in range(4):
        m = cohort == c
        y, p = label[m], hard4[c]
        present = [g for g in (0, 1, 2) if g in y]
        ok &= abs(st_t4["OFF"][0][c] - f1_score(y, p, labels=present, average="macro", zero_division=0)) < 1e-12
        ok &= abs(st_t4["UNI"][0][c] - f1_score(y, p, average="macro", zero_division=0)) < 1e-12
        ok &= abs(st_t4["FIX"][0][c] - f1_score(y, p, labels=[0, 1, 2, 3], average="macro", zero_division=0)) < 1e-12
        ok &= abs(st_t4["BA"][0][c] - np.mean([(p[y == g] == g).mean() for g in np.unique(y)])) < 1e-12
        ok &= abs(st_t4["QWK"][0][c] - cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2, 3])) < 1e-12
        ok &= abs(st_t4["MAE"][0][c] - mean_absolute_error(y, p)) < 1e-12
        k012 = y < 3
        ok &= abs(st_t3["LEG"][0][c] - f1_score(y[k012], p[k012], labels=[0, 1, 2], average="macro", zero_division=0)) < 1e-12
        ok &= abs(st_t3["QWK"][0][c] - cohen_kappa_score(y[k012], p[k012], weights="quadratic", labels=[0, 1, 2, 3])) < 1e-12
        ok &= abs(st_t3["MAE"][0][c] - mean_absolute_error(y[k012], p[k012])) < 1e-12
        ok &= abs(st_t3["OFF"][0][c] - st_t4["OFF"][0][c]) < 1e-12
    check(ok, "T4 and T3 views match scikit-learn across all 4 fabricated cohorts")

    lvl_p3 = TS.t4_level(st_p3, draw_family="benchmark_50000")
    check(np.allclose(st_p3["FIX"][0], 0.75 * st_p3["OFF"][0], atol=1e-12), "FIX equals 0.75 * OFF for 3-grade predictor on T4")
    check(lvl_p3["S3"]["per_cohort"]["BMCLab"] is None and lvl_p3["S3"]["per_cohort"]["T-SDU-PD"] is None,
          "S3 is None in cohorts lacking grade 3")
    check(lvl_p3["S3"]["point"] == 0.0 and lvl_p3["S3"]["draw_family"] == "benchmark_50000",
          "S3 averages eligible cohorts and keeps draw_family tag")

    # Degenerate constant prediction gives NaN QWK and propagates across equal-cohort mean.
    const_y = np.zeros_like(label)
    const_h = [np.zeros_like(h) for h in hard3]
    ev_deg = FS.T4Eval(const_y, cohort, subject, n_boot=5, seed=1)
    st_deg = TS.t4_stats_view(ev_deg, const_h, view="T4")
    lvl_deg = TS.t4_level(st_deg)
    check(lvl_deg["QWK"]["point"] is None, "degenerate QWK is None (NaN propagated)")

    # Verify draw_set production fingerprint matches pinned constant.
    _, fp = SM.draw_set()
    check(fp == SM.FINGERPRINT, "production sequence_metrics.draw_set() SHA-256 fingerprint is intact")

    # Verify distinct draw families produce distinct CIs and never share tags.
    rows3 = np.flatnonzero(label < 3)
    t = {"label": label, "cohort": cohort, "subject": subject, "speed": rng.uniform(0.3, 1.5, label.size)}
    a0_folds = [{"proba": rng.dirichlet([1, 1, 1], size=(2, int((cohort == c).sum()))), "selected": 1} for c in range(4)]
    a1_folds = [{"proba": rng.dirichlet([1, 1, 1, 1], size=(2, int((cohort == c).sum()))), "selected": 0} for c in range(4)]
    import p0_core as P
    sizes = [int(np.unique(subject[rows3][cohort[rows3] == c]).size) for c in range(4)]
    counts_seq = P.draw_counts(sizes, 90, 20261211)
    res, _, _ = TS.score_all(
        t, rows3, a0_folds, a1_folds, [(0.6, 1.4)] * 4,
        counts_seq=counts_seq, seq_fp="synthetic",
        n_boot_p1=40, n_boot_r1c=20, n_boot_bench=70, seed_bench=20261205,
    )
    check(res["level"]["p1_speed_t3"]["LEG"]["draw_family"] == "p1_2000", "p1_speed_t3 tagged p1_2000")
    check(res["level"]["sequence_speed_t3"]["LEG"]["draw_family"] == "sequence_50000", "sequence_speed_t3 tagged sequence_50000")
    check(res["level"]["a0_speed_t4"]["LEG"]["draw_family"] == "benchmark_50000", "a0_speed_t4 tagged benchmark_50000")
    check(res["level"]["source_cutpoints_t3"]["LEG"]["draw_family"] == "r1c_500", "source_cutpoints_t3 LEG tagged r1c_500")
    check(res["level"]["source_cutpoints_t3"]["BA"]["draw_family"] == "r1c_500", "source_cutpoints_t3 BA tagged r1c_500")
    check(res["level"]["source_cutpoints_t3"]["MAE"]["draw_family"] == "r1c_500", "source_cutpoints_t3 MAE tagged r1c_500")
    check(all(res["level"]["source_cutpoints_t3"][m]["draw_family"] == "sequence_50000" for m in ("QWK", "S0", "S1", "S2")),
          "source_cutpoints_t3 QWK/S0-S2 tagged sequence_50000")
    check(res["delta"]["source_cutpoints_t3"]["LEG"]["draw_family"] == "r1c_500", "source_cutpoints_t3 LEG delta tagged r1c_500")
    check(all(res["delta"]["source_cutpoints_t3"][m]["draw_family"] == "sequence_50000" for m in ("BA", "QWK", "MAE", "S0", "S1", "S2")),
          "source_cutpoints_t3 BA/QWK/MAE/S0-S2 delta tagged sequence_50000")
    check(set(res["delta"]["fixed_lr_t4"]["OFF"]["ci_levels"]) == set(TS.LEVELS), "delta blocks contain all 6 simultaneous CI levels")
    cis = (
        tuple(res["level"]["p1_speed_t3"]["LEG"]["ci95"]),
        tuple(res["level"]["sequence_speed_t3"]["LEG"]["ci95"]),
        tuple(res["level"]["a0_speed_t4"]["LEG"]["ci95"]),
    )
    check(len(set(cis)) == 3, "three draw families yield distinct CIs for identical S predictions")


def test_source_only_and_no_grade3_in_t3():
    objs = F.cohorts(seed=20261701, design=PEOPLE, grades=GRADES, seconds=SECONDS)
    t = Q.build_table(objs)
    X = t["speed"][:, None].astype(float)
    y = t["label"].copy()
    coh = t["cohort"].copy()
    sub = t["subject"].copy()
    g3 = np.flatnonzero(y == 3)
    check(g3.size > 0, "fabricated fixture includes grade-3 walks")

    # Mutate held-out labels AND grade-3 features; A0 & LR_C1 predictions on T3 walks must stay bitwise identical.
    rng = np.random.default_rng(77)
    X_mut = X.copy()
    X_mut[g3] += 99.0
    ok_a0 = True
    for ci in range(4):
        y_mut = y.copy()
        y_mut[coh == ci] = rng.integers(0, 4, int((coh == ci).sum()))
        f0 = BC.run_fold("A0_P1_REPLAY", X, BC.firewall_labels(y, coh, ci), coh, sub, ci)
        f1 = BC._fold_core("A0_P1_REPLAY", X_mut, y_mut, coh, sub, ci)
        t3_mask = np.isin(y[coh == ci], (0, 1, 2))
        ok_a0 &= (f0["selected"] == f1["selected"])
        ok_a0 &= bool(np.array_equal(f0["proba"][:, t3_mask, :], f1["proba"][:, t3_mask, :]))
    check(ok_a0, "A0 and LR_C1 predictions on T3 walks are bitwise invariant to held-out label and grade-3 feature mutation")

    # Mutate held-out labels and grade-3 features; R1C source_cutpoints must stay identical.
    t_mut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()}
    t_mut["speed"][g3] += 99.0
    feats0 = Q.arm_features(t)
    folds0 = Q.outer_run(feats0["S"], t["label"], coh, sub, "walk", Q.CONFIGS, [0])
    ok_cut = True
    for ci in range(4):
        t_c = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t_mut.items()}
        t_c["label"][coh == ci] = rng.integers(0, 4, int((coh == ci).sum()))
        feats1 = Q.arm_features(t_c)
        c0 = R1C.source_cutpoints(t, feats0["S"], folds0, ci, Q.CONFIGS)
        c1 = R1C.source_cutpoints(t_c, feats1["S"], folds0, ci, Q.CONFIGS)
        ok_cut &= (c0 == c1)
    check(ok_cut, "R1C source_cutpoints are bitwise invariant to held-out label and grade-3 feature mutation")


def test_static_rules_and_guide():
    forbidden_mods = {"torch", "numba", "cupy", "jax", "tensorflow", "matplotlib", "seaborn", "plotly",
                      "subprocess", "urllib", "requests", "http", "socket", "httpx", "aiohttp"}
    for name in ("table_completion_score.py", "run_table_completion.py"):
        src = (CODE / name).read_text(encoding="utf-8")
        tree = ast.parse(src)
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        check(not (mods & forbidden_mods), f"{name} imports no torch/GPU/plotting/network/subprocess library")
    guide_path = REPO / "docs" / "reproduction_guide.md"
    check(guide_path.is_file(), "docs/reproduction_guide.md exists")
    guide = guide_path.read_text(encoding="utf-8")
    check(all(tok in guide for tok in (
        "No data, weights or numerical study outcomes",
        "real-data portable equivalence remains unverified",
        "generic upstream installation does **not**",
        "run_table_completion.py",
        "table_completion.json",
        "Uason-Chen/CTR-GCN",
        "KAIST-VICLab/SkateFormer",
        "ChangWeiTan/MultiRocket",
        "SMPL_PARENTS",
        "p1_2000",
        "r1c_500",
        "sequence_50000",
        "benchmark_50000",
    )), "reproduction_guide.md states required contracts, external URLs, draw families and limits")
    banned_guide = re.compile(r"Vision4Neuro|PRC[-_]FINAL|FIN_BENCH|FIN_ORD|FIN_MOO|FIN_BIO|P04P|P04D|RC04|AR03|CIFA|PCE|matplotlib|savefig", re.I)
    check(not banned_guide.search(guide), "reproduction_guide.md contains no private markers or plotting calls")


def test_cli_usage():
    script = CODE / "run_table_completion.py"
    for args, expected in ((["--help"], 0), ([], 2), (["--data-dir", "/nonexistent"], 2)):
        done = subprocess.run([sys.executable, "-I", "-B", str(script), *args], capture_output=True, text=True)
        check(done.returncode == expected, f"run_table_completion.py CLI contract {args!r} -> {expected}")


E2E_DRIVER = r'''
import contextlib, hashlib, importlib.abc, io, json, os, re, shutil, stat, sys, tempfile
from pathlib import Path

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("torch", "numba", "cupy", "jax", "tensorflow", "matplotlib"):
            raise ImportError("blocked:" + name)
        return None

sys.meta_path.insert(0, Block())
code, tests, repo_str, cfg = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
sys.path[:0] = [code, tests]
repo = Path(repo_str)

import numpy as np
import p0_core as P
import p1_core as Q
import p1_smoke_tests as T1
Q.CONFIGS = T1.FAST
import benchmark_core as BC
BC.CONFIGS = T1.FAST
import extension_fixtures as F
import gait_site_r1c as R1C
import search_constants as K
import sequence_metrics as SM
import sequence_store as SS_STORE
import extension_context as EC
import release_context as X
import run_p0, run_p1, run_followup, run_benchmark, run_table_completion as RTC
import table_completion_score as TS

P.N_BOOT = 25
Q.N_BOOT = 25
P.N_NULL = 2
Q.N_NULL = 2
R1C.N_BOOT = 15
K.N_BOOT = 60

orig_open = open
def checked_open(file, mode="r", *args, **kwargs):
    f = orig_open(file, mode, *args, **kwargs)
    if "x" in mode and str(file).endswith("table_completion.json"):
        if os.fstat(f.fileno()).st_mode & 0o077:
            f.close()
            raise AssertionError("SUMMARY_NOT_PRIVATE_ON_CREATE")
    return f
EC.open = checked_open
os.umask(0o022)

def quiet(fn, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(argv)
    return rc, buf.getvalue()

results = {}
def rec(name, cond):
    results[name] = bool(cond)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    data = root / "data"
    out = root / "out"
    out.mkdir()
    objs = F.cohorts(seed=20261702, design={k: tuple(v) for k, v in cfg["people"].items()},
                     grades=cfg["grades"], seconds=tuple(cfg["seconds"]))
    F.redirect(objs, data)
    t = Q.build_table(objs)
    rows3 = np.flatnonzero(np.isin(t["label"], (0, 1, 2)))
    sizes3 = [int(np.unique(t["subject"][rows3][t["cohort"][rows3] == c]).size) for c in range(4)]
    SM.draw_set = lambda: (P.draw_counts(sizes3, 80, 20261211), "synthetic_seq_fp")

    # Patch p0/p1 default n_boot args captured at definition time and skip long descriptive nulls.
    P.run_analysis.__defaults__ = (25,)
    P.null_calibration = lambda t, obs, *args, **kw: {"n_permutations_done": 0}
    Q.run_analysis.__defaults__ = (Q.CONFIGS, 25, 0, Q.NULL_BUDGET_S)
    Q.finish_with_null = lambda t, res, state, *args, **kw: res

    rc0, _ = quiet(run_p0.main, ["--data-dir", str(data), "--out-dir", str(out)])
    rc1, _ = quiet(run_p1.main, ["--data-dir", str(data), "--out-dir", str(out)])
    rcr, _ = quiet(run_followup.main, ["r1c", "--data-dir", str(data), "--out-dir", str(out)])
    rcb, _ = quiet(run_benchmark.main, ["--data-dir", str(data), "--out-dir", str(out)])
    rec("upstream_p0_p1_r1c_bench_ok", (rc0, rc1, rcr, rcb) == (0, 0, 0, 0))

    # Keep a pristine snapshot of upstream outputs before running table_completion.
    snap = root / "snap"
    shutil.copytree(out, snap)

    # 1. Primary run (no torch loaded).
    rct, txtt = quiet(RTC.main, ["--data-dir", str(data), "--out-dir", str(out)])
    rec("e2e_primary_exit0", rct == 0 and "TABLE_COMPLETION_COMPLETE" in txtt)
    rec("torch_never_imported", "torch" not in sys.modules)

    summ_p = out / "table_completion.json"
    rest_p = out / "restricted" / "table_completion" / "score" / "result.json"
    scored_p = out / "restricted" / "table_completion" / "score" / "scored.json"
    rec("outputs_exist", summ_p.is_file() and rest_p.is_file() and scored_p.is_file())
    rec("summary_mode_0600", (stat.S_IMODE(summ_p.stat().st_mode) & 0o077) == 0)
    rec("restricted_dir_0700", stat.S_IMODE((out / "restricted" / "table_completion").stat().st_mode) == 0o700)
    rec("restricted_file_0600", stat.S_IMODE(rest_p.stat().st_mode) == 0o600)

    summ = json.loads(summ_p.read_text(encoding="utf-8"))
    rest = json.loads(rest_p.read_text(encoding="utf-8"))
    rec("schema_and_version", summ["schema"] == "table_completion_v1" and summ["version"] == "1.0.0" and summ["status"] == "SCORED")
    rec("parity_and_fix_ok", summ["parity_ok"] is True and summ["fix_equals_three_quarters_off"] is True)
    rec("restricted_sha_matches", summ["restricted_result_sha256"] == hashlib.sha256(rest_p.read_bytes()).hexdigest())
    rec("summary_withholds_forbidden_rows",
        "a0_speed_t4" not in summ["level"] and "a0_speed_t3_bench" not in summ["level"]
        and "fixed_lr_t4" not in summ["delta"] and "source_cutpoints_t4" not in summ["delta"]
        and "tuning_deltas_t3" not in summ and summ["tuning_deltas_included"] is False)
    rec("summary_withholds_per_cohort_and_sens",
        all("per_cohort" not in m and k not in ("S0", "S1", "S2", "S3")
            for kind in ("level", "delta") for row in summ[kind].values() for k, m in row.items()))
    rec("summary_t4_2dp_vs_3dp",
        summ["level"]["fixed_lr_t4"]["OFF"]["decimals"] == 2
        and summ["level"]["fixed_lr_t4"]["UNI"]["decimals"] == 2
        and summ["level"]["fixed_lr_t4"]["FIX"]["decimals"] == 2
        and summ["level"]["fixed_lr_t4"]["LEG"]["decimals"] == 3
        and summ["level"]["source_cutpoints_t4"]["OFF"]["decimals"] == 2
        and summ["level"]["a1_speed_t4"]["FIX"]["decimals"] == 3
        and "BA" not in summ["level"]["fixed_lr_t4"])
    rec("restricted_has_full_rows",
        {"a0_speed_t4", "a0_speed_t3_bench", "fixed_lr_t4", "source_cutpoints_t4", "a1_speed_t4"} <= set(rest["level"])
        and {"fixed_lr_t4", "source_cutpoints_t4"} <= set(rest["delta"])
        and set(rest["delta"]["fixed_lr_t4"]["OFF"]["ci_levels"]) == set(TS.LEVELS)
        and "S0" in rest["level"]["a1_speed_t4"])
    rec("t4_draw_family_not_mixed",
        rest["level"]["source_cutpoints_t4"]["LEG"]["draw_family"] == "benchmark_50000"
        and rest["level"]["source_cutpoints_t3"]["LEG"]["draw_family"] == "r1c_500"
        and rest["level"]["source_cutpoints_t3"]["QWK"]["draw_family"] == "sequence_50000"
        and rest["level"]["fixed_lr_t3_p1"]["LEG"]["draw_family"] == "p1_2000")

    # 2. Refusal on second run (RESULT_EXISTS and ALREADY_SCORED).
    rc_dup, txt_dup = quiet(RTC.main, ["--data-dir", str(data), "--out-dir", str(out)])
    rec("refuse_result_exists", rc_dup == 10 and "RESULT_EXISTS" in txt_dup)
    summ_p.unlink()
    rc_sc, txt_sc = quiet(RTC.main, ["--data-dir", str(data), "--out-dir", str(out)])
    rec("refuse_already_scored", rc_sc == 10 and "ALREADY_SCORED" in txt_sc)

    # 3. Failure conditions (fail closed, exit 20, no outputs written, no store created).
    def fresh(tag):
        d = root / ("case_" + tag)
        shutil.copytree(snap, d)
        return d

    def expect_stop(tag, d, needle, extra=()):
        rc, txt = quiet(RTC.main, ["--data-dir", str(data), "--out-dir", str(d), *extra])
        no_out = not (d / "table_completion.json").exists() and not (d / "restricted" / "table_completion").exists()
        no_float = re.search(r"(?<![A-Za-z0-9_])[+-]?\d+\.\d+", txt) is None
        rec("stop_" + tag, rc == 20 and needle in txt and no_out and no_float)

    for fname in ("p0.json", "p1_strong_models.json", "r1c.json", "benchmark_fit.json", "benchmark.json"):
        dc = fresh("miss_" + fname)
        (dc / fname).unlink()
        expect_stop("miss_" + fname, dc, "RELEASE_UPSTREAM_MISSING")

    dc = fresh("r1c_lineage")
    r1c_obj = json.loads((dc / "r1c.json").read_text(encoding="utf-8"))
    r1c_obj["release_provenance"]["upstream_sha256"]["p1"] = "0" * 64
    (dc / "r1c.json").write_text(json.dumps(r1c_obj), encoding="utf-8")
    expect_stop("r1c_lineage", dc, "R1C_UPSTREAM_LINEAGE")

    dc = fresh("r1c_order")
    r1c_obj = json.loads((dc / "r1c.json").read_text(encoding="utf-8"))
    r1c_obj["D1"]["arms"]["S"]["per_site"]["3DGait"]["source_thresholds"] = [1.8, 0.2]
    (dc / "r1c.json").write_text(json.dumps(r1c_obj), encoding="utf-8")
    expect_stop("r1c_order", dc, "CUTPOINT_ORDER")

    dc = fresh("r1c_parity")
    r1c_obj = json.loads((dc / "r1c.json").read_text(encoding="utf-8"))
    r1c_obj["D1"]["arms"]["S"]["per_site"]["3DGait"]["source_thresholds"] = [1.9999, 1.9999]
    (dc / "r1c.json").write_text(json.dumps(r1c_obj), encoding="utf-8")
    expect_stop("r1c_parity", dc, "PARITY_FAIL")

    dc = fresh("bench_npz_hash")
    npz_p = dc / "restricted" / "benchmark" / "sealed" / "A0_P1_REPLAY__0.npz"
    npz_p.write_bytes(npz_p.read_bytes() + b"x")
    expect_stop("bench_npz_hash", dc, "INPUT_HASH")

    dc = fresh("bench_seal_mismatch")
    bh = json.loads((dc / "benchmark.json").read_text(encoding="utf-8"))
    bh["seal_manifest_sha256"] = "0" * 64
    (dc / "benchmark.json").write_text(json.dumps(bh), encoding="utf-8")
    expect_stop("bench_seal_mismatch", dc, "BENCHMARK_SEAL_MISMATCH")

    rc_in1, txt_in1 = quiet(RTC.main, ["--data-dir", str(repo / "tests"), "--out-dir", str(fresh("in1"))])
    rc_in2, txt_in2 = quiet(RTC.main, ["--data-dir", str(data), "--out-dir", str(repo / "tmp_out_forbid")])
    rec("stop_paths_inside_repo", rc_in1 == 20 and rc_in2 == 20 and "RELEASE_PATH_MUST_BE_OUTSIDE_CODE_REPOSITORY" in txt_in1)

    # 4. --check-sequence-comparators and --include-tuning-deltas.
    import fullpop_data as FD
    import fullpop_inputs as FI
    fd = FD.load(data)
    p1_obj = json.loads((snap / "p1_strong_models.json").read_text(encoding="utf-8"))
    # Build matching S and S_LR arrays directly from benchmark sealed A0 folds.
    n3 = int(fd.rows3.size)
    s_full = np.zeros((t["label"].size, 3))
    lr_full = np.zeros((t["label"].size, 3))
    for ci in range(4):
        with np.load(snap / "restricted" / "benchmark" / "sealed" / f"A0_P1_REPLAY__{ci}.npz", allow_pickle=False) as z:
            sel = int(z["selected"].ravel()[0])
            m = np.flatnonzero(t["cohort"] == ci)
            s_full[m] = z["proba"][sel]
            lr_full[m] = z["proba"][0]
    s3_prob, lr3_prob = s_full[fd.rows3], lr_full[fd.rows3]

    dc = fresh("seq_and_tuning")
    seq_store = SS_STORE.Store(dc / "restricted" / "sequence")
    seq_store.save("replay", "s_comparator", {"S": s3_prob, "S_LR": lr3_prob},
                   {"data_digest": fd.digests["campaign"], "p1_digest": FI.p1_digest(p1_obj)})
    seq_store.write_json("replay/replay_receipt.json", {"status": "PARITY_PASS", "p1_digest": FI.p1_digest(p1_obj)})

    tun_store = SS_STORE.Store(dc / "restricted" / "tuning")
    tun_store.write_json("manifest.json", {"units": {"S": ["LR_C1"]}, "candidates": {}, "gen_key": {}})
    man_sha = hashlib.sha256((dc / "restricted" / "tuning" / "manifest.json").read_bytes()).hexdigest()
    ks_prob = lr3_prob.copy()
    m_base = tun_store.save("sealed", "R3.base", {"S.REF": s3_prob, "KS.REF": ks_prob},
                            {"data_digest": fd.digests["campaign"], "info": {}})
    m_m05 = tun_store.save("sealed", "R3.M05a", {"E.REF": lr3_prob, "F.REF": s3_prob},
                           {"data_digest": fd.digests["campaign"], "info": {}})
    inc = s3_prob.copy()
    inc[0] = -1.0  # sentinel for NaN row
    m_m02 = tun_store.save("sealed", "R3.M02", {"E.REF": inc},
                           {"data_digest": fd.digests["campaign"], "info": {}})
    tun_store.write_json("sealed/seal_manifest.json", {
        "data_digest": fd.digests["campaign"],
        "manifest_sha256": man_sha,
        "groups": {"R3.base": m_base["npz_sha256"], "R3.M05a": m_m05["npz_sha256"], "R3.M02": m_m02["npz_sha256"]},
    })

    # Snapshot with matching seq + tuning before running.
    snap_st = root / "snap_st"
    shutil.copytree(dc, snap_st)

    rc_st, txt_st = quiet(RTC.main, ["--data-dir", str(data), "--out-dir", str(dc),
                                     "--check-sequence-comparators", "--include-tuning-deltas"])
    rec("e2e_seq_and_tuning_ok", rc_st == 0 and "TABLE_COMPLETION_COMPLETE" in txt_st)
    r_st = json.loads((dc / "restricted" / "table_completion" / "score" / "result.json").read_text(encoding="utf-8"))
    s_st = json.loads((dc / "table_completion.json").read_text(encoding="utf-8"))
    rec("tuning_deltas_computed",
        "KS.REF_minus_S.REF" in r_st["tuning_deltas_t3"]
        and "S0" in r_st["tuning_deltas_t3"]["KS.REF_minus_S.REF"]
        and "S2" in r_st["tuning_deltas_t3"]["KS.REF_minus_S.REF"]
        and "99.0000" in r_st["tuning_deltas_t3"]["KS.REF_minus_S.REF"]["S0"]["ci_levels"]
        and "M05a.E.REF_minus_S.REF" in r_st["tuning_deltas_t3"]
        and "M05a.F.REF_minus_S.REF" in r_st["tuning_deltas_t3"]
        and r_st["tuning_deltas_t3"]["M02.E.REF_minus_S.REF"] == {"status": "INCOMPLETE_MISSING_ROWS"})
    rec("tuning_withheld_from_summary", s_st["tuning_deltas_included"] is True and "tuning_deltas_t3" not in s_st)
    rec("tuning_parity_skipped_note", r_st["provenance"]["tuning_score_parity"] == "SKIPPED_NO_TUNING_RESULT")

    # With matching tuning.json + score/result.json -> CHECKED.
    dc2 = root / "case_tun_checked"
    shutil.copytree(snap_st, dc2)
    ks_block = {}
    for short, tkey in TS.TUNING_PARITY_KEY.items():
        b = r_st["tuning_deltas_t3"]["KS.REF_minus_S.REF"][short]
        ks_block[tkey] = {
            "M": {"point": round(b["point"], 5), "ci95": [round(x, 5) for x in b["ci95"]]},
            "per_cohort": {c: {"point": round(v, 5)} for c, v in b["per_cohort"].items()},
        }
    ts2 = SS_STORE.Store(dc2 / "restricted" / "tuning")
    ts2.write_json("score/result.json", {"tuning_scores_R3_base.json": {"body": {"contrasts": {"KS.REF_minus_S.REF": ks_block}}}})
    tres_sha = hashlib.sha256((dc2 / "restricted" / "tuning" / "score" / "result.json").read_bytes()).hexdigest()
    (dc2 / "tuning.json").write_text(json.dumps({"status": "SCORED", "restricted_result_sha256": tres_sha}), encoding="utf-8")
    rc_t2, _ = quiet(RTC.main, ["--data-dir", str(data), "--out-dir", str(dc2), "--include-tuning-deltas"])
    r_t2 = json.loads((dc2 / "restricted" / "table_completion" / "score" / "result.json").read_text(encoding="utf-8"))
    rec("tuning_parity_checked_ok", rc_t2 == 0 and r_t2["provenance"]["tuning_score_parity"] == "CHECKED")

    # 1-walk sequence comparator mismatch fails closed.
    dc3 = root / "case_seq_bad"
    shutil.copytree(snap_st, dc3)
    bad_s = s3_prob.copy()
    bad_s[0] = np.roll(bad_s[0], 1)
    if bad_s[0].argmax() == s3_prob[0].argmax():
        bad_s[0] = [1.0, 0.0, 0.0] if s3_prob[0].argmax() != 0 else [0.0, 1.0, 0.0]
    ss3 = SS_STORE.Store(dc3 / "restricted" / "sequence")
    ss3.save("replay", "s_comparator", {"S": bad_s, "S_LR": lr3_prob},
             {"data_digest": fd.digests["campaign"], "p1_digest": FI.p1_digest(p1_obj)})
    expect_stop("seq_lineage_mismatch", dc3, "sequence_comparator_lineage", extra=("--check-sequence-comparators",))

    # 1-walk tuning S.REF mismatch fails closed.
    dc4 = root / "case_tun_bad"
    shutil.copytree(snap_st, dc4)
    ts4 = SS_STORE.Store(dc4 / "restricted" / "tuning")
    mb4 = ts4.save("sealed", "R3.base", {"S.REF": bad_s, "KS.REF": ks_prob},
                   {"data_digest": fd.digests["campaign"], "info": {}})
    sm4 = json.loads((dc4 / "restricted" / "tuning" / "sealed" / "seal_manifest.json").read_text(encoding="utf-8"))
    sm4["groups"]["R3.base"] = mb4["npz_sha256"]
    ts4.write_json("sealed/seal_manifest.json", sm4)
    expect_stop("tuning_sref_mismatch", dc4, "tuning_sref_lineage", extra=("--include-tuning-deltas",))

print("E2E_JSON:" + json.dumps(results, sort_keys=True))
'''


def test_end_to_end():
    cfg = {"people": PEOPLE, "grades": GRADES, "seconds": list(SECONDS)}
    done = subprocess.run(
        [sys.executable, "-I", "-B", "-c", E2E_DRIVER, str(CODE), str(Path(__file__).resolve().parent), str(REPO), json.dumps(cfg)],
        capture_output=True, text=True,
    )
    if done.returncode != 0:
        print(done.stdout)
        print(done.stderr)
        check(False, f"end-to-end child exited cleanly (rc={done.returncode})")
        return
    line = next((ln for ln in reversed(done.stdout.splitlines()) if ln.startswith("E2E_JSON:")), None)
    if line is None:
        print(done.stdout)
        print(done.stderr)
        check(False, "end-to-end child returned JSON summary")
        return
    res = json.loads(line.split("E2E_JSON:", 1)[1])
    for name, ok in res.items():
        check(ok, "e2e:" + name)


def main():
    test_cutpoints_and_validators()
    test_formatting_and_blocks()
    test_math_views_and_draw_separation()
    test_source_only_and_no_grade3_in_t3()
    test_static_rules_and_guide()
    test_cli_usage()
    test_end_to_end()
    if FAILS:
        print(f"EXTENSION_TABLE_COMPLETION_FAILED {len(FAILS)}")
        return 1
    print("EXTENSION_TABLE_COMPLETION_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
