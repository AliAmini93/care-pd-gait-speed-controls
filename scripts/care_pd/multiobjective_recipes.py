"""Multi-objective ordinal search: recipe menus for two tasks (T3: 37 recipes, T4: 38), selectors and guardrails.

T3 trains and predicts grades 0..2 and is evaluated on rows of grades 0..2. T4 trains and predicts grades 0..3 on all
labelled rows. Families: six P1 configurations; search I raw-speed cutpoints; objective-specific ordered cutpoints;
proportional-odds models with expected-loss decisions and nominal controls; nested calibration; robust rules
(worst site, minimax regret, consensus, bagging, site balance). For each objective O1..O6 there is a full selector, an
objective-only control restricted to the six P1 configurations, and one ablation per family. O1F (fixed-label F1) is a
T4 diagnostic. The search I pipeline is replayed as a separate comparator and never enters a selector pool here.
"""
from __future__ import annotations

import search1_recipes as FOR
import p1_core as P1

P1_NAMES = [c[0] for c in P1.CONFIGS]
CFG = {c[0]: c for c in P1.CONFIGS}
POM_LAMBDA = FOR.POM_LAMBDA


def _gen(kind, **kw):
    return dict(kind=kind, **kw)


GENERATORS = {
    **{f"P1:{n}:walk": _gen("p1", config=n, weights="walk") for n in P1_NAMES},
    "P1:RF_leaf25:site": _gen("p1", config="RF_leaf25", weights="site"),
    "POM:walk:1e-3": _gen("pom", weights="walk", lam=POM_LAMBDA),
    "POM:none:1e-3": _gen("pom", weights="none", lam=POM_LAMBDA),
    "POM:site:1e-3": _gen("pom", weights="site", lam=POM_LAMBDA),
    "CUTFO:prim": _gen("cutfo", objective="prim"),
    "CUTFO:ba": _gen("cutfo", objective="ba"),
    "CUTFO:pool": _gen("cutfo", objective="pool"),
    **{f"CUTM:{o}": _gen("cutm", objective=o) for o in
       ("eq:fixed_f1", "eq:qwk", "eq:neg_mae", "worst", "eq:utility", "con:qwk", "con:primary_f1",
        "min:primary_f1", "min:utility", "regret:utility")},
    "CUTMBAG:eq:utility": _gen("cutmbag", objective="eq:utility"),
    "CUTMCONS:eq:utility": _gen("cutmcons", objective="eq:utility"),
}


def _r(rid, name, family, gen, cal, dec, routes, cx, hyp, dup=None):
    return {"id": rid, "name": name, "family": family, "generator": gen, "calibrator": cal, "decision": dec,
            "objective_routes": routes, "complexity": cx, "hypothesis": hyp, "duplicate_of": dup}


def _p1(prefix, task):
    rows = []
    for i, n in enumerate(P1_NAMES):
        dup = (f"benchmark A0 candidate {n} (3-class)" if task == "T3"
               else f"benchmark A1 candidate {n}; search I R0{i + 1}")
        rows.append(_r(f"{prefix}{i + 1:02d}", f"F0_{n}", "F0P1", f"P1:{n}:walk", None, "argmax", ["anchor", "CTRL"],
                       1, "frozen P1 configuration with P1 'walk' class balance; argmax (anchor and objective-only "
                          "control pool)", dup))
    return rows


H_CC = ("Search I raw-speed cutpoint family ({obj}): ordered cutpoints maximizing a source objective on the search I "
        "160-point grid (exact search1_models.cut_search{note})")
H_EQ = ("ordered raw-speed cutpoints chosen to maximize the equal-source-site {what}; a single physical scale avoids "
        "cross-model calibration offsets and the rule is directly tuned to the clinical criterion")
H_CON = ("maximize equal-site {what} subject to every present grade keeping equal-site training recall >= 1/(number of "
         "present grades) (no grade below chance-level sensitivity on source data): a constrained clinical rule")


def _cut_block(prefix, start, task):
    """New threshold (F1) and robust threshold (F4) recipes on the multi-objective engine."""
    rows, i = [], start
    f1 = []
    if task == "T4":
        f1.append(("F1_CUT_EQ_FIXEDF1", "CUTM:eq:fixed_f1", ["O1F"],
                   H_EQ.format(what="fixed-label macro-F1 over grades 0..3 (absent grade scores 0)")))
    f1 += [("F1_CUT_EQ_QWK", "CUTM:eq:qwk", ["O2"], H_EQ.format(what="quadratic weighted kappa")),
           ("F1_CUT_EQ_MAE", "CUTM:eq:neg_mae", ["O3"], H_EQ.format(what="ordinal MAE (minimized)")),
           ("F1_CUT_EQ_WORST", "CUTM:worst", ["O5"],
            "cutpoints maximizing the minimum over grades of the equal-eligible-site training recall (maximin class "
            "sensitivity); protects the hardest grade instead of the average"),
           ("F1_CUT_EQ_UTIL", "CUTM:eq:utility", ["O6"],
            "cutpoints maximizing the predeclared bounded O6 utility on equal-site source means: one rule balancing F1, "
            "BA, QWK, MAE and worst-class sensitivity"),
           ("F1_CUT_CON_QWK", "CUTM:con:qwk", ["O2", "O5"], H_CON.format(what="QWK")),
           ("F1_CUT_CON_F1", "CUTM:con:primary_f1", ["O1", "O5"],
            H_CON.format(what="primary macro-F1 (T3 legacy fixed 0-2; T4 union)"))]
    for name, gen, routes, hyp in f1:
        rows.append(_r(f"{prefix}{i:02d}", name, "F1", gen, None, "argmax", routes, 2, hyp))
        i += 1
    f4 = [("F4_CUT_MIN_F1", "CUTM:min:primary_f1", ["O1"],
           "maximin (worst-source-site) primary F1 cutpoints: a rule that must work at every source site should "
           "transfer better to an unseen site than the site-average optimum"),
          ("F4_CUT_MIN_UTIL", "CUTM:min:utility", ["O6"],
           "maximin per-site O6 utility (worst-site clinical utility)"),
          ("F4_CUT_REGRET_UTIL", "CUTM:regret:utility", ["O6"],
           "minimax regret of per-site utility (distance to each site's own optimum): robust to sites that are "
           "intrinsically harder, unlike the maximin rule"),
          ("F4_CUT_CONSENSUS_UTIL", "CUTMCONS:eq:utility", ["O6"],
           "cross-site consensus: median over source sites of each site's own utility-optimal cutpoints (domain "
           "shrinkage of the boundaries toward their cross-site centre)"),
          ("F4_CUT_BAG_UTIL", "CUTMBAG:eq:utility", ["O6"],
           "participant-cluster bagged utility cutpoints (median over 20 within-site people bootstrap replicates): "
           "stabilizes sparse boundaries such as 2/3")]
    for name, gen, routes, hyp in f4:
        rows.append(_r(f"{prefix}{i:02d}", name, "F4", gen, None, "argmax", routes, 3, hyp))
        i += 1
    return rows, i


def _model_block(prefix, start):
    rows, i = [], start
    spec = [
        ("F2_POM_W_MED", "F2", "POM:walk:1e-3", None, "median", ["O3"], 2,
         "class-balanced proportional-odds model with the ordered median decision (Bayes rule for absolute error)",
         "search I R10 (four-grade)"),
        ("F2_POM_W_MEAN", "F2", "POM:walk:1e-3", None, "mean", ["O2"], 2,
         "same posterior with the expected-squared-loss decision (rounded posterior mean): targets QWK-type "
         "quadratic disagreement", None),
        ("F2_POM_U_MED", "F2", "POM:none:1e-3", None, "median", ["O3"], 2,
         "unweighted proportional-odds posteriors follow source prevalence; median decision minimizes expected "
         "absolute error under them", "search I R12 (four-grade)"),
        ("F2_POM_U_MEAN", "F2", "POM:none:1e-3", None, "mean", ["O2"], 2,
         "unweighted proportional-odds model with the expected-squared-loss decision", None),
        ("F2_POM_U_PRIOR", "F2", "POM:none:1e-3", None, "prior", ["O4", "O5"], 2,
         "unweighted proportional-odds posterior divided by the training prevalence (prior-shift decision): "
         "balanced-accuracy oriented cost-sensitive rule without reweighting the likelihood", None),
        ("F2_LRC1_MED", "F2", "P1:LR_C1:walk", None, "median", ["O3"], 2,
         "matched nominal control: frozen linear P1 configuration with the ordered median decision",
         "search I R24 (four-grade)"),
        ("F2_LRC1_MEAN", "F2", "P1:LR_C1:walk", None, "mean", ["O2"], 2,
         "matched nominal control for the POM mean decision", None),
        ("F2_RF25_MED", "F2", "P1:RF_leaf25:walk", None, "median", ["O3"], 2,
         "matched nominal tree control: RF_leaf25 generator with the ordered median decision",
         "search I R23 (four-grade)"),
        ("F2_RF25_MEAN", "F2", "P1:RF_leaf25:walk", None, "mean", ["O2"], 2,
         "RF_leaf25 generator with the expected-squared-loss decision", None),
        ("F3_RF25_BIAS_ARG", "F3", "P1:RF_leaf25:walk", "bias", "argmax", ["O1", "O4"], 3,
         "class-bias recalibration on honest participant-grouped cross-fitted source predictions (site-balanced NLL) "
         "corrects class-balance inflation of rare-grade posteriors", "search I R25 (four-grade)"),
        ("F3_RF25_BIAS_MEAN", "F3", "P1:RF_leaf25:walk", "bias", "mean", ["O2", "O3"], 3,
         "calibrated posterior + expected-squared-loss decision (compare F2_RF25_MEAN uncalibrated)", None),
        ("F3_RF25_TEMP_MEAN", "F3", "P1:RF_leaf25:walk", "temp", "mean", ["O2", "O3"], 3,
         "temperature calibration leaves the argmax unchanged (checked) but changes the expected grade; tests "
         "confidence correction without class shifts", None),
        ("F3_POMW_BIAS_MEAN", "F3", "POM:walk:1e-3", "bias", "mean", ["O2", "O6"], 3,
         "calibrated ordinal posterior + expected-squared-loss decision (compare F2_POM_W_MEAN uncalibrated)", None),
        ("F3_POMW_TEMP_MEAN", "F3", "POM:walk:1e-3", "temp", "mean", ["O2", "O6"], 3,
         "temperature-calibrated ordinal posterior + expected-squared-loss decision", None),
        ("F4_RF25_SITE_ARG", "F4", "P1:RF_leaf25:site", None, "argmax", ["O1", "O4"], 3,
         "domain-balanced training of the RF_leaf25 generator (each source site equal total weight, then class "
         "balance)", "search I R34 (four-grade)"),
        ("F4_POM_S_MED", "F4", "POM:site:1e-3", None, "median", ["O3", "O6"], 3,
         "domain-balanced proportional-odds model, median decision", "search I R14 (four-grade)"),
        ("F4_POM_S_MEAN", "F4", "POM:site:1e-3", None, "mean", ["O2", "O6"], 3,
         "domain-balanced proportional-odds model, expected-squared-loss decision", None),
    ]
    for name, fam, gen, cal, dec, routes, cx, hyp, dup in spec:
        rows.append(_r(f"{prefix}{i:02d}", name, fam, gen, cal, dec, routes, cx, hyp, dup))
        i += 1
    return rows


def _registry(task):
    prefix = "M3" if task == "T3" else "M4"
    rows = _p1(prefix, task)
    note = "; T3 training sets hold grades 0-2 only, so the search uses two cutpoints" if task == "T3" else ""
    for j, (obj, nm) in enumerate((("prim", "union macro-F1 equal-site"), ("ba", "balanced accuracy equal-site"),
                                   ("pool", "pooled union macro-F1"))):
        dup = f"search I R{18 + j}" if task == "T4" else f"two-cutpoint adaptation of search I R{18 + j}"
        rows.append(_r(f"{prefix}{7 + j:02d}", f"F0_S1_CUT_{obj.upper()}", "F0S1", f"CUTFO:{obj}", None, "argmax",
                       {"prim": ["O1"], "ba": ["O4"], "pool": ["O1"]}[obj], 2, H_CC.format(obj=nm, note=note), dup))
    cut_rows, nxt = _cut_block(prefix, 10, task)
    rows += cut_rows
    rows += _model_block(prefix, nxt)
    return rows


RECIPES = {"T3": _registry("T3"), "T4": _registry("T4")}
RECIPE_IDS = {t: [r["id"] for r in RECIPES[t]] for t in RECIPES}
BY_ID = {r["id"]: r for t in RECIPES for r in RECIPES[t]}
FAMILIES = {
    "F0P1": "six frozen P1 configurations (anchor pool; objective-only control pool)",
    "F0S1": "Search I raw-speed cutpoint family (T4 exact duplicates of R18-R20; T3 two-cutpoint adaptations)",
    "F1": "new direct ordered raw-speed thresholds with objective-specific equal-site and constrained objectives",
    "F2": "proportional-odds ordinal models and expected-loss decisions with matched nominal controls",
    "F3": "nested out-of-fold calibration (temperature / class bias) + decisions",
    "F4": "robust source-domain rules: worst-site, minimax regret, consensus, bagging, site-balanced weighting",
}
ABLATION_FAMILIES = ("F0S1", "F1", "F2", "F3", "F4")
OBJECTIVES = {"T3": ("O1", "O2", "O3", "O4", "O5", "O6"), "T4": ("O1", "O1F", "O2", "O3", "O4", "O5", "O6")}
PRIMARY_OBJECTIVES = ("O1", "O2", "O3", "O4", "O5", "O6")


def _ids(task, fams):
    return [r["id"] for r in RECIPES[task] if r["family"] in fams]


def selectors(task):
    out = {"ANCHOR": {"pool": _ids(task, ("F0P1",)), "objective": "ANCHOR", "capability_filter": False,
                      "role": ("frozen P1/A0 replay: six configurations, legacy macro-F1 inner selection (benchmark_core "
                               "A0_P1_REPLAY)") if task == "T3" else
                              "frozen benchmark A1 replay: six configurations, official F1_0-2 inner selection "
                              "(benchmark_core A1_G3IN_OFFICIAL)"}}
    for o in OBJECTIVES[task]:
        out[f"FULL_{o}"] = {"pool": list(RECIPE_IDS[task]), "objective": o, "capability_filter": True,
                            "role": f"locked source-only {o} selector over the full {task} pool"}
        out[f"CTRL_{o}"] = {"pool": _ids(task, ("F0P1",)), "objective": o, "capability_filter": True,
                            "role": f"objective-only control: identical {o} selector restricted to the six P1 "
                                    f"configurations"}
    for fam in ABLATION_FAMILIES:
        for o in PRIMARY_OBJECTIVES:
            out[f"ABL_{fam}_{o}"] = {"pool": _ids(task, ("F0P1", fam)), "objective": o, "capability_filter": True,
                                     "role": f"ablation: six P1 configurations plus family {fam}, objective {o}"}
    return out


SELECTORS = {t: selectors(t) for t in ("T3", "T4")}
O6_GUARDS = {"T3": {"legacy_f1_012_rows012": 0.05, "balanced_accuracy": 0.05, "qwk": 0.05, "ordinal_mae": 0.05,
                    "recall_each_grade": 0.05},
             "T4": {"union_macro_f1": 0.05, "fixed_f1_0123": 0.03, "official_f1_012": 0.03,
                    "balanced_accuracy": 0.05, "qwk": 0.05, "ordinal_mae": 0.05, "recall_each_grade": 0.05}}
O6_PARETO = {"T3": ("legacy_f1_012_rows012", "qwk", "neg_ordinal_mae", "balanced_accuracy", "worst_class_sensitivity"),
             "T4": ("union_macro_f1", "fixed_f1_0123", "qwk", "neg_ordinal_mae", "balanced_accuracy",
                    "worst_class_sensitivity")}
