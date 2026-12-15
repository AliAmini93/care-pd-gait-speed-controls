"""Ordinal search I: registry of 36 end-to-end recipes and nine source-only selectors.

A recipe is a generator (with a training-weight scheme), an optional calibrator fitted on participant-grouped
cross-fitted training predictions, and a decision rule. Every recipe has four output grades and is refit on each
training set. Registry order is the tie order (an exact inner tie within 1e-12 keeps the earlier recipe). R01..R06
are the six P1 configurations in P1 order. A1_ANCHOR and F1_CONTROL select only among these six. The reason given with a
recipe is the hypothesis for including it, not a finding.
Ordinal searches I and II were designed independently and are kept as separate code.
"""
from __future__ import annotations

import p1_core as P1

CFG = {c[0]: c for c in P1.CONFIGS}
EXTRA_CFG = {
    "RF_leaf50": ("RF_leaf50", "RF", dict(P1.RF_BASE, min_samples_leaf=50)),
    "RF_leaf100": ("RF_leaf100", "RF", dict(P1.RF_BASE, min_samples_leaf=100)),
}
POM_LAMBDA = 1e-3
POM_LAMBDA_STRONG = 0.3


def _gen(kind, **kw):
    return dict(kind=kind, **kw)


GENERATORS = {
    **{f"P1:{n}:walk": _gen("p1", config=n, weights="walk") for n in CFG},
    **{f"P1:{n}:walk": _gen("p1", config=n, weights="walk") for n in EXTRA_CFG},
    "P1:RF_leaf25:site": _gen("p1", config="RF_leaf25", weights="site"),
    "POM:walk:1e-3": _gen("pom", weights="walk", lam=POM_LAMBDA),
    "POM:none:1e-3": _gen("pom", weights="none", lam=POM_LAMBDA),
    "POM:site:1e-3": _gen("pom", weights="site", lam=POM_LAMBDA),
    "POM:walk:0.3": _gen("pom", weights="walk", lam=POM_LAMBDA_STRONG),
    "FH:walk": _gen("fh", weights="walk"),
    "CUT:prim": _gen("cut", objective="prim", bagged=False),
    "CUT:ba": _gen("cut", objective="ba", bagged=False),
    "CUT:pool": _gen("cut", objective="pool", bagged=False),
    "CUTBAG:prim": _gen("cut", objective="prim", bagged=True),
    "CUTBAG:ba": _gen("cut", objective="ba", bagged=True),
}


def _r(rid, name, family, gen, cal, dec, components, hypothesis):
    return {"id": rid, "name": name, "family": family, "generator": gen, "calibrator": cal, "decision": dec,
            "components": components, "hypothesis": hypothesis}


H_P1 = ("P1 configuration trained on all four grades with P1 'walk' class balance; argmax. Member of the benchmark "
        "arm A1 pool and matched baseline of the other families")
RECIPES = [
    _r("R01", "F1_LR_C1", "F1", "P1:LR_C1:walk", None, "argmax", ["P1 config"], H_P1 + " (also the nominal control "
       "for the ordinal family)"),
    _r("R02", "F1_LR_C001", "F1", "P1:LR_C001:walk", None, "argmax", ["P1 config"], H_P1),
    _r("R03", "F1_RF_leaf25", "F1", "P1:RF_leaf25:walk", None, "argmax", ["P1 config"], H_P1),
    _r("R04", "F1_RF_leaf5", "F1", "P1:RF_leaf5:walk", None, "argmax", ["P1 config"], H_P1),
    _r("R05", "F1_HGB_L7_it200", "F1", "P1:HGB_L7_it200:walk", None, "argmax", ["P1 config"], H_P1),
    _r("R06", "F1_HGB_L15_it100", "F1", "P1:HGB_L15_it100:walk", None, "argmax", ["P1 config"], H_P1),
    _r("R07", "F1X_RF_leaf50", "F1X", "P1:RF_leaf50:walk", None, "argmax", ["leaf regularization"],
       "a larger minimum leaf smooths the sparse grade-3 region, one "
       "modest step beyond the leaf size 25 of P1"),
    _r("R08", "F1X_RF_leaf100", "F1X", "P1:RF_leaf100:walk", None, "argmax", ["leaf regularization"],
       "stronger smoothing of the same kind (one further step; no grid)"),
    _r("R09", "F2_POM_W_ARG", "F2", "POM:walk:1e-3", None, "argmax", ["ordinal POM", "class balance"],
       "a single monotone speed effect with ordered cutpoints transfers better across sites than nominal or tree "
       "partitions; class balance as in P1"),
    _r("R10", "F2_POM_W_MED", "F2", "POM:walk:1e-3", None, "median", ["ordinal POM", "class balance",
                                                                     "ordered decision"],
       "as R09 with the ordered (median) decision, which never skips a grade and is the Bayes rule for ordinal MAE"),
    _r("R11", "F2_POM_U_ARG", "F2", "POM:none:1e-3", None, "argmax", ["ordinal POM"],
       "unweighted likelihood: posteriors follow source prevalence, so rare grade 3 is predicted only at the most "
       "extreme speeds (conservative grade 3)"),
    _r("R12", "F2_POM_U_MED", "F2", "POM:none:1e-3", None, "median", ["ordinal POM", "ordered decision"],
       "unweighted POM with the ordered decision"),
    _r("R13", "F2_POM_S_ARG", "F2", "POM:site:1e-3", None, "argmax", ["ordinal POM", "site balance",
                                                                    "class balance"],
       "domain-balanced likelihood: each source site has equal total weight, so the cutpoints are not dominated by "
       "the largest cohort"),
    _r("R14", "F2_POM_S_MED", "F2", "POM:site:1e-3", None, "median", ["ordinal POM", "site balance", "class balance",
                                                                    "ordered decision"],
       "domain-balanced POM with the ordered decision"),
    _r("R15", "F2_POM_W_L03_MED", "F2", "POM:walk:0.3", None, "median", ["ordinal POM", "class balance",
                                                                       "slope shrinkage", "ordered decision"],
       "stronger L2 shrinkage of the common speed slope (lambda 0.3 vs 1e-3) widens the predictive distribution; "
       "tests whether a less confident speed effect transfers better"),
    _r("R16", "F2_FH_W_ARG", "F2", "FH:walk", None, "argmax", ["cumulative binary", "class balance"],
       "Frank-Hall cumulative binary models relax the common-slope (proportional odds) assumption, e.g. a steeper "
       "2/3 boundary; monotone projection keeps probabilities coherent"),
    _r("R17", "F2_FH_W_MED", "F2", "FH:walk", None, "median", ["cumulative binary", "class balance",
                                                             "ordered decision"],
       "Frank-Hall with the ordered decision"),
    _r("R18", "F3_CUT_PRIM", "F3", "CUT:prim", None, "argmax", ["raw-speed cutpoints", "site-balanced objective"],
       "three ordered cutpoints on raw speed chosen to maximize the source equal-site union macro-F1 (the primary "
       "objective itself); a common physical scale avoids cross-model calibration offsets"),
    _r("R19", "F3_CUT_BA", "F3", "CUT:ba", None, "argmax", ["raw-speed cutpoints", "site-balanced BA objective"],
       "cutpoints maximizing source equal-site balanced accuracy (decomposable, smoother surface than macro-F1); "
       "rewards grade-3 recall as much as any grade"),
    _r("R20", "F3_CUT_POOL", "F3", "CUT:pool", None, "argmax", ["raw-speed cutpoints", "pooled objective"],
       "single-component counterpart of R18 without site balance (pooled source union macro-F1)"),
    _r("R21", "F3_CUTBAG_PRIM", "F3", "CUTBAG:prim", None, "argmax", ["raw-speed cutpoints", "site-balanced "
                                                                       "objective", "bagging shrinkage"],
       "median cutpoints over 20 participant-cluster bootstrap replicates stabilize the sparse 2/3 boundary "
       "(conservative shrinkage of R18 toward its resampling centre)"),
    _r("R22", "F3_CUTBAG_BA", "F3", "CUTBAG:ba", None, "argmax", ["raw-speed cutpoints", "site-balanced BA objective",
                                                                  "bagging shrinkage"],
       "bagged counterpart of R19"),
    _r("R23", "F4_RF25_MED", "F4", "P1:RF_leaf25:walk", None, "median", ["P1 config", "ordered decision"],
       "decision-rule-only control: the ordered decision on uncalibrated RF_leaf25 posteriors"),
    _r("R24", "F4_LRC1_MED", "F4", "P1:LR_C1:walk", None, "median", ["P1 config", "ordered decision"],
       "decision-rule-only control on the nominal linear model"),
    _r("R25", "F4_RF25_BIAS_ARG", "F4", "P1:RF_leaf25:walk", "bias", "argmax", ["P1 config", "bias calibration"],
       "balanced training inflates rare-grade posteriors; class-bias recalibration on honest cross-fitted source "
       "predictions (site-balanced NLL) restores source-consistent posteriors and fewer false grade-3 calls"),
    _r("R26", "F4_LRC1_BIAS_ARG", "F4", "P1:LR_C1:walk", "bias", "argmax", ["P1 config", "bias calibration"],
       "bias calibration of the nominal linear model"),
    _r("R27", "F4_POMW_BIAS_ARG", "F4", "POM:walk:1e-3", "bias", "argmax", ["ordinal POM", "class balance",
                                                                          "bias calibration"],
       "bias calibration of the class-balanced POM"),
    _r("R28", "F4_RF25_BIAS_MED", "F4", "P1:RF_leaf25:walk", "bias", "median", ["P1 config", "bias calibration",
                                                                              "ordered decision"],
       "calibrated posterior + ordered decision (the registered calibration x decision combination)"),
    _r("R29", "F4_LRC1_BIAS_MED", "F4", "P1:LR_C1:walk", "bias", "median", ["P1 config", "bias calibration",
                                                                          "ordered decision"],
       "as R28 on the nominal linear model"),
    _r("R30", "F4_POMW_BIAS_MED", "F4", "POM:walk:1e-3", "bias", "median", ["ordinal POM", "class balance",
                                                                          "bias calibration", "ordered decision"],
       "as R28 on the class-balanced POM"),
    _r("R31", "F4_RF25_TEMP_MED", "F4", "P1:RF_leaf25:walk", "temp", "median", ["P1 config",
                                                                              "temperature calibration",
                                                                              "ordered decision"],
       "temperature alone preserves argmax but changes the ordered (median) decision; tests confidence correction "
       "without class-specific shifts"),
    _r("R32", "F4_LRC1_TEMP_MED", "F4", "P1:LR_C1:walk", "temp", "median", ["P1 config", "temperature calibration",
                                                                          "ordered decision"],
       "as R31 on the nominal linear model"),
    _r("R33", "F4_POMW_TEMP_MED", "F4", "POM:walk:1e-3", "temp", "median", ["ordinal POM", "class balance",
                                                                          "temperature calibration",
                                                                          "ordered decision"],
       "as R31 on the class-balanced POM"),
    _r("R34", "F5_RF25_SITE_ARG", "F5", "P1:RF_leaf25:site", None, "argmax", ["P1 config", "site balance",
                                                                            "class balance"],
       "domain-balanced training of the RF_leaf25 generator (each source site equal total weight); single "
       "component for the F5 combinations"),
    _r("R35", "F5_RF25_SITE_BIAS_MED", "F5", "P1:RF_leaf25:site", "bias", "median",
       ["P1 config", "site balance", "class balance", "bias calibration", "ordered decision"],
       "combination: domain-balanced RF + bias calibration + ordered decision (components R34, R28)"),
    _r("R36", "F5_POMS_BIAS_MED", "F5", "POM:site:1e-3", "bias", "median",
       ["ordinal POM", "site balance", "class balance", "bias calibration", "ordered decision"],
       "combination: ordinal + domain balance + calibration + ordered decision (components R14, R30)"),
]
RECIPE_IDS = [r["id"] for r in RECIPES]
BY_ID = {r["id"]: r for r in RECIPES}
FAMILIES = {
    "F1": "unchanged six P1 configurations (A1 pool) with four-grade argmax",
    "F1X": "modest RF leaf regularization",
    "F2": "ordinal cumulative-link (POM) and cumulative-binary (Frank-Hall) models",
    "F3": "direct ordered cutpoints on raw speed",
    "F4": "ordered decision and cross-fitted calibration of nominal/ordinal posteriors",
    "F5": "domain-balanced training and registered combinations",
}


def _ids(*fams):
    return [r["id"] for r in RECIPES if r["family"] in fams]


SELECTORS = {
    "A1_ANCHOR": {"pool": _ids("F1"), "objective": "official_f1_012", "capability_filter": False,
                  "role": "benchmark arm A1 (exact replay; selection by official F1_0-2)"},
    "F1_CONTROL": {"pool": _ids("F1"), "objective": "union_macro_f1", "capability_filter": True,
                   "role": "essential control: identical six candidates retuned to the primary objective"},
    "PRIMARY": {"pool": list(RECIPE_IDS), "objective": "union_macro_f1", "capability_filter": True,
                "role": "primary end-to-end selector over all 36 registered recipes"},
    "PRIMARY_NO_FILTER": {"pool": list(RECIPE_IDS), "objective": "union_macro_f1", "capability_filter": False,
                          "role": "sensitivity: primary without the grade-3 capability rule"},
    "ABL_F1X": {"pool": _ids("F1", "F1X"), "objective": "union_macro_f1", "capability_filter": True,
                "role": "ablation: P1 configurations plus modest leaf regularization"},
    "ABL_ORD": {"pool": _ids("F2"), "objective": "union_macro_f1", "capability_filter": True,
                "role": "ablation: ordinal family only"},
    "ABL_CUT": {"pool": _ids("F3"), "objective": "union_macro_f1", "capability_filter": True,
                "role": "ablation: raw-speed cutpoint family only"},
    "ABL_CAL": {"pool": _ids("F4"), "objective": "union_macro_f1", "capability_filter": True,
                "role": "ablation: ordered decision and calibration family only"},
    "ABL_F5": {"pool": _ids("F5"), "objective": "union_macro_f1", "capability_filter": True,
               "role": "ablation: domain balance and combinations only"},
}
ARMS = tuple(SELECTORS)
FAMILY_CONTRASTS = (("D1_PRIMARY_minus_A1", "PRIMARY", "A1_ANCHOR"),
                    ("D2_PRIMARY_minus_F1_CONTROL", "PRIMARY", "F1_CONTROL"),
                    ("D3_F1_CONTROL_minus_A1", "F1_CONTROL", "A1_ANCHOR"))
