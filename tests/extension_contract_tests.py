#!/usr/bin/env python3
"""Contract tests of the extension modules: syntax-tree hashes, network-free code, licence files and exact small kernels.

No clinical file, network, checkpoint or body model is used. Every number here is fabricated and is never evidence.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import itertools
import os
import re
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "scripts" / "care_pd"
sys.path.insert(0, str(CODE))
import numpy as np  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error  # noqa: E402

import benchmark_metrics as BM  # noqa: E402
import multiobjective_core as MC  # noqa: E402
import multiobjective_metrics as MM  # noqa: E402
import multiobjective_models as MO  # noqa: E402
import multiobjective_recipes as MR  # noqa: E402
import search1_models as S1  # noqa: E402
import search1_recipes as R1  # noqa: E402
import search2_metrics as M2  # noqa: E402
import search2_models as S2  # noqa: E402

FAILS = []
APACHE_SHA256 = "045ee95b545fb51f5c6e28e1a50644fe618f6278f3c8720852c6fe96f53b472f"
NETWORK = {"urllib", "http", "requests", "httpx", "aiohttp", "socket", "ftplib", "huggingface_hub", "gdown", "wget", "subprocess"}


def check(cond, name):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        FAILS.append(name)


def rows():
    with (REPO / "docs" / "extension_contract.tsv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def normalized(node):
    """Hash of the syntax tree without docstrings, comments and layout."""
    node = ast.parse(ast.unparse(node)).body[0]
    for x in ast.walk(node):
        if isinstance(x, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and x.body:
            first = x.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                x.body = x.body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(node).encode()).hexdigest()


def names_of(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for x in node.targets for t in ast.walk(x) if isinstance(t, ast.Name)]
    return [node.target.id] if isinstance(node, ast.AnnAssign) else []


def test_hashes():
    table = rows()
    modules = sorted({r["path"] for r in table})
    found = [(m, n, normalized(st)) for m in modules for st in ast.parse((REPO / m).read_text(encoding="utf-8")).body for n in names_of(st)]
    want = [(r["path"], r["symbol"], r["normalized_ast_sha256"]) for r in table]
    check(len(want) > 900 and sorted(found) == sorted(want), f"all {len(want)} symbols of {len(modules)} extension modules match the contract table")
    check({r["relation"] for r in table} == {"IDENTICAL", "RENAMED", "STRING_ONLY", "MODIFIED", "ADDED", "NEW"} and all(r["note"] for r in table),
          "every symbol states its relation to the original and a note")
    return modules


def test_source_rules(modules):
    bad_import, bad_path, bad_pickle = [], [], []
    for m in modules:
        text = (REPO / m).read_text(encoding="utf-8")
        for x in ast.walk(ast.parse(text)):
            mods = [a.name for a in x.names] if isinstance(x, ast.Import) else [x.module or ""] if isinstance(x, ast.ImportFrom) else []
            bad_import += [(m, n) for n in mods if n.split(".")[0] in NETWORK]
            if isinstance(x, ast.Constant) and isinstance(x.value, str) and re.match(r"(/(home|mnt|media|data|tmp|Users)/|[A-Z]:\\|https?://)", x.value):
                bad_path.append((m, x.value[:40]))
            if isinstance(x, ast.Call):
                kw = {k.arg: k.value for k in x.keywords}
                for flag, unsafe in (("allow_pickle", True), ("weights_only", False)):
                    if flag in kw and getattr(kw[flag], "value", None) is unsafe:
                        bad_pickle.append((m, flag))
    check(not bad_import, "no extension module imports a network or process library " + str(bad_import or ""))
    check(not bad_path, "no extension module holds an absolute path or an address " + str(bad_path or ""))
    check(not bad_pickle, "no extension module turns off a safe loading mode " + str(bad_pickle or ""))


def test_notices():
    lic = REPO / "LICENSES" / "Apache-2.0.txt"
    check(hashlib.sha256(lic.read_bytes()).hexdigest() == APACHE_SHA256, "the Apache-2.0 licence copy is unchanged")
    notice = (REPO / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    check(all(w in notice for w in ("MotionBERT", "Apache-2.0", "CTR-GCN", "CC BY-NC", "SkateFormer", "MultiRocket", "GNU GPL", "SMPL")),
          "the notices name every third-party method and licence")
    head = (CODE / "sequence_motionbert.py").read_text(encoding="utf-8")[:1500]
    check("Apache" in head and "MotionBERT" in head and "chang" in head.lower(), "the MotionBERT-derived module states its origin, licence and changes")
    import sequence_pipeline as PL
    defined = {n for p in CODE.glob("sequence_*.py") for st in ast.parse(p.read_text(encoding="utf-8")).body for n in names_of(st)}
    check(not any(re.search(r"ctr.?gc|skate", n, re.I) for n in defined) and {"M02", "M04"} <= set(PL.FAMILIES),
          "no CTR-GCN or SkateFormer network is defined; both stay as adapter families")
    import sequence_common as CM
    rocket = {n for st in ast.parse((CODE / "sequence_multirocket.py").read_text(encoding="utf-8")).body for n in names_of(st)}
    words = "|".join(p.read_text(encoding="utf-8") for p in [*CODE.glob("*.py"), REPO / "requirements.txt"])
    check(rocket == {"ScoreShapeError", "MultiRocketTransform", "ridge_fit_scores", "pseudo_proba", "ALPHA_GRID", "ALPHA_FUSION"}
          and not re.search(r"(?m)^\s*(import|from) numba|^numba", words) and CM.ADAPTER_FAMILIES == ("M02", "M04", "M08"),
          "no MultiROCKET transform is included; the family needs a user module")


def test_metrics(rng):
    ok = {k: True for k in ("official", "official_all", "union", "fixed", "ba", "qwk", "mae", "filtered", "legacy")}
    close = lambda a, b: abs(float(a) - float(b)) < 1e-12  # noqa: E731
    for _ in range(300):
        n = int(rng.integers(12, 60))
        y, p = rng.integers(0, 4, n), rng.integers(0, 4, n)
        if rng.random() < 0.4:
            y[y == 3] = 2
        if np.unique(y).size < 2:
            continue
        c = np.zeros((4, 4))
        np.add.at(c, (y, p), 1.0)
        present = [g for g in (0, 1, 2) if g in y]
        f = lambda yy, pp, lab: f1_score(yy, pp, labels=lab, average="macro", zero_division=0)  # noqa: E731
        keep = y < 3
        ok["official"] &= close(BM.official_f1_012(c), f(y, p, present))
        ok["official_all"] &= close(BM.official_f1_all(c), f1_score(y, p, average="macro", zero_division=0))
        ok["fixed"] &= close(MM.fixed_f1_0123(c), f(y, p, [0, 1, 2, 3])) and close(M2.fixed_f1_0123(c), f(y, p, [0, 1, 2, 3]))
        ok["ba"] &= close(BM.balanced_accuracy(c), balanced_accuracy_score(y, p) if set(p) <= set(y) else np.mean([(p[y == g] == g).mean() for g in np.unique(y)]))
        ok["qwk"] &= close(BM.qwk(c), cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2, 3]))
        ok["mae"] &= close(BM.ordinal_mae(c), mean_absolute_error(y, p))
        ok["filtered"] &= close(BM.filtered_f1_012(c), f(y[keep], p[keep], present))
        ok["legacy"] &= close(BM.legacy_p1_macro_f1(c), f(y[keep], p[keep], [0, 1, 2]))
    for k, name in (("official", "official F1: true-present grades 0-2 on all labelled rows"), ("official_all", "union F1: grades present in the truth or the prediction"),
                    ("fixed", "fixed F1: grades 0-3, both modules"), ("ba", "balanced accuracy"), ("qwk", "quadratic weighted kappa"),
                    ("mae", "ordinal mean absolute error"), ("filtered", "filtered F1: true grade-3 rows removed"), ("legacy", "legacy F1: fixed grades 0-2 on filtered rows")):
        check(ok[k], f"{name} equals scikit-learn on 300 fabricated confusions")
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    p = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    c = np.zeros((4, 4))
    np.add.at(c, (y, p), 1.0)
    vals = [float(x) for x in (BM.official_f1_012(c), BM.filtered_f1_012(c), BM.official_f1_all(c))]
    check(vals[1] == 1.0 and vals[0] < 1.0 and vals[2] < vals[0], "the F1 contracts differ when grade 3 is present, so they are never interchangeable")
    check(np.isnan(MM.equal_mean([0.2, np.nan])) and MM.eligible_mean([0.2, np.nan]) == 0.2,
          "an undefined cohort makes the equal-cohort mean undefined; only grade sensitivities average defined cohorts")


def test_weights_and_cutpoints(rng):
    site, y = np.repeat([0, 1, 2], [40, 12, 8]), rng.integers(0, 4, 60)
    w = S1.site_class_weights(y, site)
    check(np.allclose([w[y == g].sum() for g in range(4)], w.sum() / 4), "site-and-class weights give every grade the same total weight")
    check(np.allclose([S1.site_balanced_rows(site)[site == s].sum() for s in range(3)], 1 / 3), "calibration weights give every site the same total weight")
    t = S1.cut_search(*(a := cut_case(rng)), "prim")
    s, y, site, w = a
    check(t[0] > t[1] > t[2] > -np.inf and np.all(np.diff(S1.cut_predict(t, np.linspace(0, 2, 50))) <= 0), "cutpoints are ordered and a faster walk never gets a worse grade")

    def objective(cut):
        c = np.zeros((3, 4, 4))
        np.add.at(c, (site, y, S1.cut_predict(cut, s)), w)
        return float(BM.official_f1_all(c).mean())
    grid = S1.cut_grid(s)
    best = max(objective((grid[c], grid[b], grid[a])) for a, b, c in itertools.combinations(range(grid.size), 3)
               if (S1.cut_predict((grid[c], grid[b], grid[a]), s)[y == 3] == 3).any())
    check(abs(objective(t) - best) < 1e-12, "the cutpoint search reaches the brute-force optimum")
    two = S1.cut_search(s[y < 3], y[y < 3], site[y < 3], w[y < 3], "prim")
    check(two[2] == -np.inf and 3 not in S1.cut_predict(two, s), "without grade 3 in training no walk can be graded 3")
    res, info = MO.cut_engine(s, y, site, w, "T3", ["eq:utility"])
    check(info["cuts"] == 2 and all(r is None or r[2] == -np.inf for r in res.values()), "the three-grade task has two cutpoints")
    P = rng.dirichlet(np.ones(4), 200)
    med = S1.decide(P, "median")
    risk = np.array([[(P[i] * np.abs(np.arange(4) - g)).sum() for g in range(4)] for i in range(200)])
    check(np.allclose(risk[np.arange(200), med], risk.min(axis=1)), "the median decision minimizes the expected absolute grade error")


def cut_case(rng):
    n = 60
    y, site = np.tile([0, 1, 2, 3], n // 4), np.repeat([0, 1, 2], n // 3)
    return np.round(1.4 - 0.25 * y + rng.normal(0, 0.18, n), 2), y, site, np.ones(n)


def test_ordinal_models(rng):
    s, y, site, w = cut_case(rng)
    z = ((s - s.mean()) / s.std())[:, None]
    probe = np.linspace(-3, 3, 41)[:, None]
    ok, mono = True, True
    warned = [0]
    models = [S1.POM(1.0).fit(z, y, w), S2.CLMOrdinalLogit(0.1).fit(z, y, w), S2.FrankHallOrdinal("LR_C1").fit(z, y, w)]
    frank_hall = S1.FrankHall(1.0)
    frank_hall.fit(z, y, w, warned)
    models.append(frank_hall)
    for m in models:
        P = m.predict_proba(probe)
        ok &= bool(np.all(MM.valid_simplex(P)))
        mono &= bool(np.all(np.diff(P @ np.arange(P.shape[1])) <= 1e-9))
    check(ok, "both ordinal implementations return valid probabilities")
    check(mono, "both ordinal implementations give slower walks a higher expected grade")
    P = models[0].predict_proba(z)
    same = S2._apply_temperature(P, 1.0)
    check(np.allclose(same, P, atol=1e-9) and np.allclose(S2._apply_temperature(P, 2.0).sum(axis=1), 1), "temperature one changes nothing and calibrated rows sum to one")
    subject = np.arange(y.size) // 2
    folds = S1.crossfit_folds(subject, site, 7)
    check(all(np.unique(folds[subject == p]).size == 1 for p in np.unique(subject)), "calibration folds never split a participant")


def test_registries():
    check(len(R1.RECIPES) == 36 and len(MR.RECIPE_IDS["T3"]) == 37 and len(MR.RECIPE_IDS["T4"]) == 38,
          "the registries keep 36, 37 and 38 recipes")
    want = {f"O{i}" for i in range(1, 7)}
    check(all({s["objective"] for k, s in MR.SELECTORS[t].items() if k.startswith("FULL_")} >= want for t in ("T3", "T4")),
          "the multi-objective search keeps its six objectives for both tasks")
    agg = {c: np.array([0.5, 0.6, 0.6, 0.4]) for c in MR.O6_PARETO["T3"]}
    check(MC.pareto_front("T3", agg, [0, 1, 2, 3]) == [1, 2], "dominated recipes leave the Pareto front and equal recipes stay")


def main():
    rng = np.random.default_rng(20261205)
    modules = test_hashes()
    test_source_rules(modules)
    test_notices()
    test_metrics(rng)
    test_weights_and_cutpoints(rng)
    test_ordinal_models(rng)
    test_registries()
    if FAILS:
        print(f"EXTENSION_CONTRACT_FAILED {len(FAILS)}")
        return 1
    print("EXTENSION_CONTRACT_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
