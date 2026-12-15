"""Search manifest of the tuning analysis: unit configurations, candidates, staging rules, seeds and designs.

real_manifest() builds the complete finite search from constants. The candidate lists were fixed before any model of
this analysis was trained. Keys named pilot_units and expansions are part of the original manifest; pilot_units only
marks which units were trained first. Unit configurations named base, attn_drop and drop_path are passed to the
network constructor of the family.
"""
from __future__ import annotations

import tuning_train as T
import tuning_units as UN

THRESHOLD = 0.01
ALPHA_EXT = [1e6, 1e5, 10 ** 4.5, 1e4, 10 ** 3.5]
E30 = list(range(3, 31, 3))
COS = {"kind": "warmup_cosine_iter", "warmup": 3, "lr_start": 1e-7, "lr_min": 1e-5}
LIGHT = {"attn_drop": 0.1, "drop_path": 0.1}
LS = {"kind": "ls", "eps": 0.1}

PROTOCOL = {
    "objective": "equal-cohort source/inner macro-F1 J: R3 mean over inner cohorts; R2 per-cohort macro-F1 on the "
                 "pooled inner rows then the equal-cohort mean; R1 macro-F1 on the cohort's pooled inner rows",
    "threshold": "practical improvement threshold 0.01 inner macro-F1; a one-seed screen gain of 0.01 is only a "
                 "promotion signal and must be confirmed with two seeds on all design inner blocks",
    "staged_rule": "screen: every planned candidate, final seeds, first-rung inner blocks; gain = best-key J minus "
                   "the reference best-key J on the same blocks; promoted = candidate with the largest gain if "
                   ">= threshold (at most one per outer block); confirm: promoted candidate and reference on all "
                   "design inner blocks with the confirmation seeds; confirmed iff the two-seed ensemble gain >= "
                   "threshold AND each seed's own gain > 0; TUNED = confirmed candidate at its best key of the "
                   "final seeds, else the reference; expansion: one predeclared further step of a confirmed "
                   "candidate, accepted by the same screen + confirm rule against its parent",
    "argmax_rule": "cheap families: plain argmax of J over (candidate, key) on all design inner blocks; ties keep "
                   "the reference candidate and the earlier key",
    "isolation": "every decision for an outer block is computed with that block's grades masked and only from "
                 "models that excluded the block; decisions are never shared between outer blocks",
    "fusion": "F.REF fixed reference generator at gen_key + matched speed configuration; F.LR LR_C1 stacker; F.ALT "
              "fixed prospectively named alternative generator; F.MIX late mixture, weight in {0,.25,.5,.75,1} on "
              "inner blocks with a nested speed pipeline; F.GEN nested generator choice (level-3 models only); "
              "F.STK nested stacker choice (full level-3 designs); F.TUNED matched to the tuned speed comparator",
    "budget_labels": "final arms use one seed and the first stream of each network family (M05aF two seeds): a "
                     "reduced-budget diagnostic, not a replica of the 3-seed x 4-stream sequence ensembles; the R3 "
                     "reference arms at the same reduced budget are the matched-budget LOCO control",
    "tiers": "'all' candidates are screened in every regime; 'r3' candidates only in the leave-one-cohort-out "
             "regime (the regime of the sequence analysis); R1/R2 first-rung blocks are the two cyclic neighbours of "
             "the outer fold unless the candidate is listed in full_l2",
    "level3": "'full' = every block triple; 'cover' = the deterministic 4-triple pair-covering design",
    "multiplicity": "primary diagnostic family D1 = fused minus matched speed (macro-F1, equal-cohort mean) for 3 "
                    "regimes x 4 families x reference/tuned = 24 slots, Bonferroni simultaneous intervals; every "
                    "other interval is an unadjusted descriptive 95% interval; the 8-slot family of the sequence analysis is separate",
    "saturation_rule": "per family and regime group, from source-validation decisions only (tuning_readout.py): a "
                       "decision is open if the search still improved at its last executed step (confirmed "
                       "expansion, or a confirmed candidate without an executed expansion) or the tuned key is at "
                       "the end of its epoch grid / an extreme alpha (prefix candidates excepted); "
                       "REMAINING_HEADROOM if >= 50% of decisions are open, "
                       "EVIDENCE_OF_PRACTICAL_SATURATION_WITHIN_SEARCH if <= 25%, else INCONCLUSIVE; INCONCLUSIVE "
                       "also when < 75% of decisions are complete; family = headroom if any group has headroom, "
                       "else inconclusive if any group is, else saturation (within the bounded search only)",
    "not_run": "window-length sensitivity for M02/M04 and full fine-tuning M05a, stream sensitivity (first stream "
               "only), augmentation, sampling schemes other than walk-balanced weights vs none, and the site probe "
               "are outside this bounded search and reported as not run",
}


def _sgd(lr, wd):
    return {"kind": "sgd", "lr": [lr], "momentum": 0.9, "nesterov": True, "wd": wd}


def _adamw(lr, wd):
    return {"kind": "adamw", "lr": list(lr) if isinstance(lr, (list, tuple)) else [lr], "wd": wd}


def tab_units():
    import p1_core as Q
    p1 = [c[0] for c in Q.CONFIGS]
    tab_all = [c[0] for c in UN.tab_configs()]
    out = {"S": {n: {"kind": "tab", "config": n} for n in tab_all}}
    for tf in ("SN", "PS", "KS"):
        out[tf] = {n: {"kind": "tab", "config": n} for n in p1}
    return out, tab_all


def real_units():
    d, f = T.derive, T.derive_fbp
    from sequence_multirocket import ALPHA_GRID
    grid = [float(a) for a in ALPHA_GRID]
    alphas = ALPHA_EXT + grid + [1.0]
    m08 = lambda L, seed, **kw: dict({"kind": "m08", "L": L, "seed": seed, "alphas": alphas}, **kw)
    units = {
        "M02": {
            "REF": T.REF["M02"],
            "REG": d("M02", "REG", opt=_sgd(0.05, 2e-3), loss=LS),
            "REG2": d("M02", "REG2", opt=_sgd(0.02, 5e-3), loss=LS),
            "LONG": d("M02", "LONG", e_max=120, snapshots=list(range(12, 121, 12)),
                      sched={"kind": "warmup_step", "warmup": 5, "milestones": [64, 102], "gamma": 0.1}),
            "ADAMW": d("M02", "ADAMW", opt=_adamw(1e-3, 0.05), sched=COS),
            "NOCW": d("M02", "NOCW", cw="none"),
            "W32": d("M02", "W32", model={"base": 32}),
        },
        "M04": {
            "REF": T.REF["M04"],
            "FIT": d("M04", "FIT", batch=16, opt=_adamw(5e-4, 0.05), model=LIGHT),
            "FITL": d("M04", "FITL", batch=16, opt=_adamw(5e-4, 0.05), model=LIGHT, e_max=120,
                      snapshots=list(range(12, 121, 12))),
            "LIGHT": d("M04", "LIGHT", model=LIGHT),
            "LONG": d("M04", "LONG", e_max=180, snapshots=list(range(18, 181, 18))),
            "NOCW": d("M04", "NOCW", cw="none"),
        },
        "M05a": {
            "REF": T.REF["M05a"],
            "EARLY": d("M05a", "EARLY", e_max=5, snapshots=[1, 2, 3, 4, 5]),
            "LOWLR": d("M05a", "LOWLR", e_max=30, snapshots=E30, opt=_adamw([2e-5, 2e-4], 0.01)),
            "LOWLR2": d("M05a", "LOWLR2", e_max=30, snapshots=E30, opt=_adamw([5e-6, 5e-5], 0.01)),
            "PART": d("M05a", "PART", e_max=30, snapshots=E30, freeze="depth3"),
            "HEADLR": d("M05a", "HEADLR", e_max=30, snapshots=E30, opt=_adamw([1e-5, 1e-3], 0.01)),
        },
        "M05aF": {
            "D": T.FBP_REF,
            "LR4": f("LR4", opt=_adamw(1e-4, 0.01)),
            "REG": f("REG", opt=_adamw(1e-3, 0.1), dropout=0.8),
            "LIN": f("LIN", hidden=0, opt=_adamw(1e-3, 0.1)),
            "L128": f("L128", window=128),
        },
        "M08": {"s1_L64": m08(64, 20261201, sub_fraction=0.25, sub_seed=20261231), "s1_L35": m08(35, 20261201),
                "s1_L96": m08(96, 20261201), "s2_L64": m08(64, 20261202)},
    }
    tabs, tab_all = tab_units()
    units.update(tabs)
    return units, grid, tab_all


def _cands(units, fam, ref="REF"):
    return {("REF" if n == ref else n): {"unit": n, "grid": list(c["snapshots"])} for n, c in units[fam].items()}


def real_manifest(k, split_digest, data_digest, m05a_inner="cycle"):
    units, grid, tab_all = real_units()
    xg = ALPHA_EXT + grid
    cands = {fam: _cands(units, fam) for fam in ("M02", "M04", "M05a")}
    cands["M05aF"] = _cands(units, "M05aF", ref="D")
    cands["M08"] = {"REF": {"unit": "s1_L64", "grid": grid}, "X64": {"unit": "s1_L64", "grid": xg},
                    "X35": {"unit": "s1_L35", "grid": xg}, "X96": {"unit": "s1_L96", "grid": xg},
                    "SUB": {"unit": "s1_L64", "grid": xg, "arr": "sub"}, "SEED2": {"unit": "s2_L64", "grid": grid}}
    for tf in UN.TABULAR:
        cands[tf] = {n: {"unit": n, "grid": [0]} for n in units[tf]}
    cover = {"R1": "cover", "R2": "cover", "R3": "full"}
    full = {"R1": "full", "R2": "full", "R3": "full"}
    return {
        "units": units, "candidates": cands,
        "tiers": {"M02": {"all": ["REG"], "r3": ["LONG", "ADAMW", "NOCW", "W32"]},
                  "M04": {"all": ["FIT"], "r3": ["LIGHT", "LONG", "NOCW"]},
                  "M05a": {"all": ["EARLY", "LOWLR"], "r3": ["PART", "HEADLR"]}},
        "full_l2": {"M02": ["REG"], "M04": ["FIT"], "M05a": ["EARLY"]},
        "expansions": {"M02": {"REG": "REG2"}, "M04": {"FIT": "FITL"}, "M05a": {"LOWLR": "LOWLR2"}},
        "tuned_candidates": {"M05aF": ["REF", "LR4", "REG", "LIN", "L128"], "M08": ["REF", "X64", "X35", "X96"]},
        "sensitivity_candidates": {"M08": ["SUB", "SEED2"]},
        "gen_candidates": {"M02": ["REF", "REG"], "M04": ["REF", "FIT"], "M05a": ["EARLY"],
                           "M05aF": ["REF", "LR4", "REG", "LIN"], "M08": ["X64"]},
        "alt_generator": {"M02": ["REG", 60], "M04": ["FIT", 60], "M05a": ["EARLY", 5]},
        "gen_key": {"M02": 60, "M04": 60, "M05a": 60, "M05aF": 60, "M08": 1.0},
        "selection": {"M02": "staged", "M04": "staged", "M05a": "staged", "M05aF": "argmax", "M08": "argmax"},
        "inner_design": {"M02": "full", "M04": "full", "M05a": m05a_inner, "M05aF": "full", "M08": "full"},
        "screen_design": {"M02": "cycle", "M04": "cycle", "M05a": "cycle"},
        "l3": {"M02": cover, "M04": cover, "M05a": cover, "M05aF": full, "M08": full, "S": full},
        "l3_units": {"M02": ["REF", "REG"], "M04": ["REF", "FIT"], "M05a": ["EARLY"],
                     "M05aF": ["D", "LR4", "REG", "LIN"], "M08": ["s1_L64"], "S": tab_all},
        "r3_new_ref_l2": ["M02", "M04"],
        "seeds": {"M02": {"final": [0], "confirm": [0, 1]}, "M04": {"final": [0], "confirm": [0, 1]},
                  "M05a": {"final": [0], "confirm": [0, 1]}, "M05aF": {"final": [0, 1], "confirm": [0, 1]},
                  "M08": {"final": [0], "confirm": [0]}},
        "regimes": ["R3", "R2", "R1c2", "R1c1", "R1c3", "R1c0"],
        "pilot_units": [
            {"family": "M02", "cid": "REF", "regime": "R3", "E": [0, 1]},
            {"family": "M04", "cid": "REF", "regime": "R3", "E": [0, 1]},
            {"family": "M04", "cid": "FIT", "regime": "R3", "E": [0, 1]},
            {"family": "M05a", "cid": "EARLY", "regime": "R3", "E": [0, 1]},
            {"family": "M05a", "cid": "REF", "regime": "R1c1", "E": [0, 1]},
            {"family": "M05a", "cid": "LOWLR", "regime": "R1c1", "E": [0, 1]},
            {"family": "M05aF", "cid": "D", "regime": "R3", "E": [0, 1]},
            {"family": "M05aF", "cid": "LR4", "regime": "R3", "E": [0, 1]},
        ],
        "skipped": [],
        "k": int(k), "split_digest": split_digest, "data_digest": data_digest,
    }


def finish(man, threshold=THRESHOLD):
    man = dict(man)
    man.update(schema="tuning_manifest_v1", threshold=float(threshold),
               lambdas=[0.0, 0.25, 0.5, 0.75, 1.0], stackers_nested=["matched speed configuration", "LR_C1", "LR_C001"],
               base_seeds=list(T.BASE_SEEDS), protocol=PROTOCOL)
    man["unit_cfg_sha256"] = {fam: {cid: UN.cfg_sha(cfg) for cid, cfg in u.items()} for fam, u in man["units"].items()}
    return man
