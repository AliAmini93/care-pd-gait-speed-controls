"""Arms, reported rows and fixed settings of the full-population extension (B1 and B2).

Three-grade predictors of earlier analyses are fitted again, per held-out cohort, exactly as the caller's own records of
those analyses say. Each refit must first reproduce the caller's stored predictions on the walks with grades 0-2. Only
then does the same fitted predictor also score the walks with grade 3, which never enter any training, scaling,
imputation, transform fit, selection or calibration step. The models cannot output grade 3: this is not four-grade
training, and recall of grade 3 is zero by construction.

An arm is a fitted predictor (one refit per held-out cohort). A row is a reported quantity: the levels of an arm, or a
difference between an arm and its matched speed comparator on the same participant draws.
"""
from __future__ import annotations

import math


class FullPopError(RuntimeError):
    """A refused input or a failed check. Messages are fixed codes and never carry a data value."""

# arm -> recipe. fit: which frozen fitting function is mirrored; features: design matrix; record: where the earlier
# analysis recorded the per-cohort choice; reference: the caller's stored predictions that the refit must reproduce.
ARMS = {
    "S.REF": {"family": "B1-comparator", "fit": "tuning_tab", "features": "S", "record": ("tuning", "s_ref"),
              "reference": ("tuning", "R3.base", "S.REF")},
    "S.TUNED": {"family": "B1-comparator", "fit": "tuning_tab", "features": "S", "record": ("tuning", "s_tuned"),
                "reference": ("tuning", "R3.base", "S.TUNED")},
    "KS.REF": {"family": "B1", "fit": "tuning_tab", "features": "KS", "record": ("tuning", "ks_config"),
               "reference": ("tuning", "R3.base", "KS.REF")},
    "PS.REF": {"family": "B1", "fit": "tuning_tab", "features": "PS", "record": ("tuning", "ps_config"),
               "reference": ("tuning", "R3.base", "PS.REF")},
    "biomech.B": {"family": "B1", "fit": "biomech_tab", "features": "B", "record": ("biomech", "B"),
                  "reference": ("biomech", "R3", "B")},
    "biomech.S+B": {"family": "B1", "fit": "biomech_tab", "features": "SB", "record": ("biomech", "S+B"),
                    "reference": ("biomech", "R3", "S+B")},
    "biomech.S+KS": {"family": "B1", "fit": "biomech_tab", "features": "SKS", "record": ("biomech", "S+KS"),
                     "reference": ("biomech", "R3", "S+KS")},
    "sequence.M08": {"family": "B2", "fit": "sequence_m08", "features": "M08", "record": ("sequence", "alpha_star"),
                     "reference": ("sequence", "m08", "native_raw"), "raw": True},
    "sequence.M08+S": {"family": "B2", "fit": "sequence_m08", "features": "S + M08",
                       "record": ("sequence", "alpha_star"), "reference": ("sequence", "m08", "fused")},
    "tuning.M08.E.REF": {"family": "B2", "fit": "tuning_m08", "features": "M08", "record": ("tuning", "ref"),
                         "reference": ("tuning", "R3.M08", "E.REF")},
    "tuning.M08.F.REF": {"family": "B2", "fit": "tuning_m08", "features": "S + M08",
                         "record": ("tuning", "gen_key+s_ref"), "reference": ("tuning", "R3.M08", "F.REF")},
    "tuning.M08.E.TUNED": {"family": "B2", "fit": "tuning_m08", "features": "M08", "record": ("tuning", "tuned"),
                           "reference": ("tuning", "R3.M08", "E.TUNED")},
    "tuning.M08.F.TUNED": {"family": "B2", "fit": "tuning_m08", "features": "S + M08",
                           "record": ("tuning", "f_gen.picks+s_tuned"), "reference": ("tuning", "R3.M08", "F.TUNED")},
}
PARTS = {"b1": tuple(a for a, v in ARMS.items() if v["family"] != "B2"),
         "b2": tuple(a for a, v in ARMS.items() if v["family"] == "B2")}

# reported row -> (arm, matched comparator or None, role of its OFF difference)
ROWS = {
    "KS.REF": ("KS.REF", "S.REF", "PRIMARY"),
    "PS.REF": ("PS.REF", "S.REF", "PRIMARY"),
    "biomech.S+KS": ("biomech.S+KS", "S.TUNED", "PRIMARY"),
    "biomech.S+B": ("biomech.S+B", "S.TUNED", "PRIMARY"),
    "sequence.M08+S": ("sequence.M08+S", "S.REF", "PRIMARY"),
    "tuning.M08.F.REF": ("tuning.M08.F.REF", "S.REF", "PRIMARY"),
    "tuning.M08.F.TUNED": ("tuning.M08.F.TUNED", "S.TUNED", "PRIMARY"),
    "biomech.B": ("biomech.B", "S.TUNED", "DESCRIPTIVE"),
    "biomech.S+B.vs_S.REF": ("biomech.S+B", "S.REF", "DESCRIPTIVE"),
    "sequence.M08": ("sequence.M08", "S.REF", "DESCRIPTIVE"),
    "tuning.M08.E.REF": ("tuning.M08.E.REF", "S.REF", "DESCRIPTIVE"),
    "tuning.M08.E.TUNED": ("tuning.M08.E.TUNED", "S.TUNED", "DESCRIPTIVE"),
    "S.TUNED": ("S.TUNED", None, "LEVEL_ONLY"),
    "S.REF": ("S.REF", None, "LEVEL_ONLY"),
}

# rows of the original gap list that this extension cannot produce, and why (no row is padded or inferred)
NOT_COVERED = {
    "P1 arms K, P, KS, PS and D": "P1 stores aggregates only, so there are no walk-level predictions to check a refit against",
    "K alone, P alone": "neither the tuning nor the descriptor analysis has such an arm",
    "sequence MultiROCKET settings s1_L35, s2_L64, s3_L64": "outside B2: one setting and one transform seed",
    "speed plus noise control": "outside B1 and B2",
    "M02, M04, M05a, M05aF (CTR-GCN, SkateFormer, MotionBERT)": "need a GPU; this extension is CPU-only",
}

PRIMARY_METRIC = "OFF"
N_PRIMARY = sum(1 for r in ROWS.values() if r[2] == "PRIMARY")      # 7, fixed even when a row cannot be produced
PRIMARY_LEVEL = 100.0 * (1.0 - 0.05 / N_PRIMARY)                    # Bonferroni over the seven primary differences
PARITY_TOL = 1e-9                                                    # absolute, on every stored entry; decisions exact
TRANSFORM_SEED = 20261201                                            # the one registered MultiROCKET transform seed
SEQUENCE_SETTING = ("s1_L64", TRANSFORM_SEED, 64)                    # = sequence_units.M08_SETTINGS[0]
RECORD_DECIMALS = 4                                                  # tuning records print a ridge strength this way


def bonferroni_bounds():
    lo = (100.0 - PRIMARY_LEVEL) / 2.0
    return lo, 100.0 - lo


def rounded_matches(key, grid, decimals=RECORD_DECIMALS):
    """Distinct grid values that a recorded key names: the value itself, or a value that prints as the key when it is
    rounded to `decimals`. Returns the list, so the caller can refuse zero or several matches."""
    key = float(key)
    hits = []
    for a in (float(x) for x in grid):
        if math.isfinite(a) and (a == key or round(a, decimals) == key) and a not in hits:
            hits.append(a)
    return hits
