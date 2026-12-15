"""Steps of the full-population extension: input checks, the B1 and B2 refits with parity, and the one-time score.

Restricted outputs go to <out-dir>/restricted/full_population/ (owner-only files, never replaced):
  b1.json, b1.npz   parity per arm and fold; the grade 0-2 and extra-walk outputs of the arms that passed
  b2.json, b2.npz   the same for the MultiROCKET arms
  score/scored.json one-time marker, written before any grade 3 decision is scored
  score/result.json levels of every arm, every reported row, the checks
The summary <out-dir>/full_population.json holds statuses, verdicts and the primary OFF differences only.
"""
from __future__ import annotations

import numpy as np

import fullpop_fit as FT
import fullpop_refit as RF
import fullpop_scope as SC
from fullpop_scope import FullPopError

STORE = "full_population"
MATCHING = {
    # check: (step, rows that need it). Every check withholds the rows that need it when it fails; the descriptor
    # checks guard the descriptor rows even where the row's comparator is another arm (stricter than needed).
    "biomech S.REF = S.REF": ("b1", ("biomech.S+B.vs_S.REF",)),
    "biomech S = S.TUNED": ("b1", ("biomech.B", "biomech.S+B", "biomech.S+KS")),
    "biomech S+KS.REF = KS.REF": ("b1", ("biomech.S+KS",)),
    "sequence comparator S = S.REF": ("b2", ("sequence.M08", "sequence.M08+S")),
    "sequence fusion learners = S.REF choices": ("b2", ("sequence.M08+S",)),
}
B1_TUNING = {"S.REF": "s_ref", "S.TUNED": "s_tuned", "KS.REF": "ks_config", "PS.REF": "ps_config"}
B1_BIOMECH = {"biomech.B": "B", "biomech.S+B": "S+B", "biomech.S+KS": "S+KS"}
B2_TUNING = {"tuning.M08.E.REF": "E.REF", "tuning.M08.F.REF": "F.REF", "tuning.M08.E.TUNED": "E.TUNED",
             "tuning.M08.F.TUNED": "F.TUNED"}


def _shape(a, n):
    return isinstance(a, np.ndarray) and a.shape == (n, 3)


# ================================================================================================ input checks
def prepare_b1(inp, d):
    """Recorded choices and stored predictions of the B1 arms. Raises FullPopError when an input is incomplete;
    returns (plan, matching checks)."""
    import biomech_features as BF
    n = d.rows3.size
    conf = FT.conf_by_name()
    arrays, _ = inp.tuning_group("R3.base")
    base = inp.tuning_base_records()                       # b1 never needs the MultiROCKET records of the tuning run
    plan = {"configs": {}, "stored": {}, "absent": {}}
    for arm, field in B1_TUNING.items():
        have = arm in arrays and all(field in base[o] for o in range(4))
        if not have and arm in ("S.REF", "S.TUNED"):
            raise FullPopError("TUNING_SPEED_ARMS_MISSING")
        if not have:
            plan["absent"][arm] = "NOT_IN_YOUR_TUNING_RUN"
            continue
        plan["configs"][arm] = [base[o][field] for o in range(4)]
        plan["stored"][arm] = arrays[arm]
    bio = inp.biomech()
    for arm, key in B1_BIOMECH.items():
        plan["configs"][arm] = inp.biomech_choices(key)
        plan["stored"][arm] = bio["R3"].get(key)
    for arm, cfgs in plan["configs"].items():
        if any(c not in conf for c in cfgs):
            raise FullPopError("UNKNOWN_LEARNER:" + arm)
        if not _shape(plan["stored"][arm], n):
            raise FullPopError("STORED_PREDICTIONS_SHAPE:" + arm)
    names = list(bio["features"]["names"])
    if names != list(BF.NAMES) or not set(bio["features"]["b_final"]) <= set(names) \
            or bio["B_all"].shape != (n, len(names)):
        raise FullPopError("BIOMECH_FEATURE_STORE")
    plan["b_cols"] = [names.index(x) for x in bio["features"]["b_final"]]
    for ci, (proba, sel) in enumerate(inp.a0()):
        nco = int((d.t["cohort"] == ci).sum())
        if proba.ndim != 3 or proba.shape[1:] != (nco, 3) or not 0 <= sel < proba.shape[0]:
            raise FullPopError("BENCHMARK_A0_SHAPE")

    def same(key, arm):
        a, b = bio["R3"].get(key), plan["stored"].get(arm)
        try:
            choices = inp.biomech_choices(key) == plan["configs"].get(arm)
        except FullPopError:
            choices = False
        return bool(_shape(a, n) and _shape(b, n) and np.array_equal(a, b) and choices)
    matching = {"biomech S.REF = S.REF": same("S.REF", "S.REF"), "biomech S = S.TUNED": same("S", "S.TUNED"),
                "biomech S+KS.REF = KS.REF": same("S+KS.REF", "KS.REF")}
    return plan, matching


def prepare_b2(inp, d):
    """Recorded settings and stored predictions of the B2 arms (needs --network-module M08=FILE for the identity of
    the stored MultiROCKET folds). Raises FullPopError when an input is incomplete; returns (plan, matching)."""
    n, c3 = d.rows3.size, d.cohort3
    conf = FT.conf_by_name()
    base, m08 = inp.tuning_base_records(), inp.tuning_m08_records()
    stackers = FT.downstream_from_p1(inp.p1)
    if any(stackers[o] not in conf for o in range(4)):
        raise FullPopError("UNKNOWN_LEARNER:fusion")
    plan = {"stored": {}, "alpha_star": {}, "stackers": stackers}
    native, fused = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    for o in range(4):
        arrays, meta = inp.m08_fold(o)
        rows = np.flatnonzero(c3 == o)
        a = meta.get("alpha_star")
        if not (_shape(arrays.get("native_raw"), rows.size) and _shape(arrays.get("fused"), rows.size)) \
                or not isinstance(a, float) or not np.isfinite(a):
            raise FullPopError("SEQUENCE_M08_RECORD")
        native[rows], fused[rows] = arrays["native_raw"], arrays["fused"]
        plan["alpha_star"][o] = a
    plan["stored"]["sequence.M08"], plan["stored"]["sequence.M08+S"] = native, fused
    man = inp.tuning_manifest()
    if "M08" not in man["units"] or "M08" not in man["candidates"] or "M08" not in man["gen_key"]:
        raise FullPopError("TUNING_WITHOUT_M08")
    plan["tuning"] = RF.tuning_plan(man, m08, base)
    plan["manifest"] = man
    arrays, _ = inp.tuning_group("R3.M08")
    for arm, name in B2_TUNING.items():
        if not _shape(arrays.get(name), n):
            raise FullPopError("STORED_PREDICTIONS_SHAPE:" + arm)
        plan["stored"][arm] = arrays[name]
    plan["windows"] = sorted({SC.SEQUENCE_SETTING[2]} | {int(man["units"]["M08"][u]["L"]) for p in plan["tuning"].values()
                                                          for u in _units_of(p)})
    comp, _ = inp.comparator()
    s_ref = inp.tuning_group("R3.base")[0].get("S.REF")
    matching = {"sequence comparator S = S.REF": bool(_shape(comp.get("S"), n) and _shape(s_ref, n)
                                                       and np.array_equal(comp["S"], s_ref)),
                "sequence fusion learners = S.REF choices": [stackers[o] for o in range(4)]
                == [base[o].get("s_ref") for o in range(4)]}
    return plan, matching


def _units_of(p):
    return [p["E.REF"][0], p["E.TUNED"][0]] + [u for arm in ("F.REF", "F.TUNED") for u, _ in p[arm][1].values()]


# ================================================================================================ refits
def _finish(rep, keep3, keepx, arm, p3, px, folds, old, facts=None):
    """Keeps the outputs of an arm only if its refit reproduces the stored predictions and its extra-walk outputs are
    finite; otherwise the arm records why it is not produced."""
    if not folds or not np.array_equal(np.sort(np.concatenate(list(folds.values()))), np.arange(len(p3))):
        rep["arms"][arm] = {"parity_pass": False, "reason": "MISSING_FOLD_COVERAGE"}
        return False
    ok, per = RF.parity(p3, old, SC.PARITY_TOL, folds)
    rep["arms"][arm] = {"parity_pass": bool(ok), "folds": {str(o): v for o, v in per.items()}, "facts": facts or {}}
    if not ok:
        rep["arms"][arm]["reason"] = "PARITY_FAIL_NOT_PRODUCED"
        return False
    if not np.isfinite(px).all():
        rep["arms"][arm]["reason"] = "EXTRA_OUTPUT_NONFINITE"
        return False
    keep3[arm], keepx[arm] = p3, px
    return True


def run_b1(inp, d, log=print):
    import p1_core as Q
    plan, matching = prepare_b1(inp, d)
    bio = inp.biomech()
    S = d.t["speed"][:, None].astype(float)
    tab = Q.arm_features(d.t)
    Bf = d.B[:, plan["b_cols"]]
    feats = {"S": S, "KS": tab["KS"], "PS": tab["PS"], "B": Bf, "SB": np.column_stack([S, Bf]),
             "SKS": np.column_stack([d.t["kin"], S])}
    b_parity = bool(np.array_equal(d.B[d.rows3], bio["B_all"], equal_nan=True))
    rep = {"arms": {}, "absent": dict(plan["absent"]), "matching": matching, "feature_parity_B": b_parity}
    keep3, keepx, warned = {}, {}, [0]
    for arm in SC.PARTS["b1"]:
        if arm in plan["absent"]:
            continue
        fs = SC.ARMS[arm]["features"]
        if fs in ("B", "SB") and not b_parity:
            rep["arms"][arm] = {"parity_pass": False, "reason": "FEATURE_PARITY_FAIL"}
            log(f"PARITY {arm} FAIL feature parity")
            continue
        X = feats[fs]
        if SC.ARMS[arm]["fit"] == "tuning_tab":
            p3, px, folds = RF.tab_arm(FT.tuning_fit_tab_multi, X[d.rows3], X[d.extra], d, plan["configs"][arm], warned)
            facts = None
        else:
            facts = {}
            p3, px, folds = RF.tab_arm(FT.biomech_fit_tab_multi, X[d.rows3], X[d.extra], d, plan["configs"][arm],
                                       warned, facts)
        ok = _finish(rep, keep3, keepx, arm, p3, px, folds, plan["stored"][arm], facts)
        reason = rep["arms"][arm].get("reason")
        log(f"PARITY {arm} {'PASS' if ok else 'FAIL'}" + (f"; NOT_PRODUCED: {reason}" if reason else ""))
    rep["S.REF_equals_benchmark_A0_on_all_walks"] = a0_check(inp, d, keep3, keepx)
    rep["convergence_warnings"] = int(warned[0])
    log(f"PARITY S.REF = benchmark A0 on all labelled walks: {'PASS' if rep['S.REF_equals_benchmark_A0_on_all_walks'] else 'FAIL'}")
    return rep, keep3, keepx


def a0_check(inp, d, keep3, keepx):
    """S.REF on every labelled walk equals the A0 replay of your benchmark: the extra walks were predicted by the
    same speed models in an independent earlier computation."""
    if "S.REF" not in keep3:
        return False
    full = np.full((d.t["label"].size, 3), np.nan)
    full[d.rows3], full[d.extra] = keep3["S.REF"], keepx["S.REF"]
    lab4 = np.isin(d.t["label"], (0, 1, 2, 3))
    ok = True
    for o, (proba, sel) in enumerate(inp.a0()):
        co = d.t["cohort"] == o
        a0, mine = proba[sel][lab4[co]], full[co & lab4]
        ok &= bool(a0.shape == mine.shape and np.isfinite(mine).all() and np.array_equal(a0.argmax(1), mine.argmax(1))
                   and np.abs(a0 - mine).max() <= SC.PARITY_TOL)
    return bool(ok)


def run_b2(inp, d, plan, matching, log=print):
    rep = {"arms": {}, "absent": {}, "matching": matching}
    keep3, keepx, warned = {}, {}, [0]
    out, outx, folds = RF.sequence_m08_arm(d, plan["alpha_star"], plan["stackers"], warned, progress=log)
    for arm, k in (("sequence.M08", "native_raw"), ("sequence.M08+S", "fused")):
        ok = _finish(rep, keep3, keepx, arm, out[k], outx[k], folds, plan["stored"][arm])
        reason = rep["arms"][arm].get("reason")
        log(f"PARITY {arm} {'PASS' if ok else 'FAIL'}" + (f"; NOT_PRODUCED: {reason}" if reason else ""))
    arms, armx, folds = RF.tuning_m08_arms(d, plan["manifest"], plan["tuning"], warned, progress=log)
    for arm, k in B2_TUNING.items():
        ok = _finish(rep, keep3, keepx, arm, arms[k], armx[k], folds, plan["stored"][arm])
        reason = rep["arms"][arm].get("reason")
        log(f"PARITY {arm} {'PASS' if ok else 'FAIL'}" + (f"; NOT_PRODUCED: {reason}" if reason else ""))
    rep["convergence_warnings"] = int(warned[0])
    return rep, keep3, keepx


# ================================================================================================ score
def not_produced(reports, give_up):
    """{"arms": {arm: reason}, "rows": {row: reason}} from the step reports. The Bonferroni level stays at seven
    primary differences in every case."""
    arms, rows = {}, {}
    for part in ("b1", "b2"):
        rep = reports.get(part)
        for arm in SC.PARTS[part]:
            if rep is None:
                arms[arm] = "NOT_RUN_GIVEN_UP" if part in give_up else "NOT_RUN"
            elif arm in rep["absent"]:
                arms[arm] = rep["absent"][arm]
            elif rep["arms"].get(arm, {}).get("reason") or not rep["arms"].get(arm, {}).get("parity_pass"):
                arms[arm] = rep["arms"].get(arm, {}).get("reason") or "PARITY_FAIL_NOT_PRODUCED"
        for check, (step, names) in MATCHING.items():
            if step == part and rep is not None and not rep["matching"].get(check):
                for r in names:
                    rows[r] = "COMPARATOR_NOT_MATCHED"
    return {"arms": arms, "rows": rows}


def score(d, kept3, keptx, reports, give_up, n_boot, seed):
    import fullpop_score as FS
    n = d.t["label"].size
    hard = {a: FS.hard_full(n, d.rows3, d.extra, kept3[a], keptx[a]) for a in kept3}
    ev = FS.T4Eval(d.t["label"], d.t["cohort"], d.t["subject"], n_boot, seed)
    stats = FS.score(ev, hard, d.t["cohort"])
    res = FS.results(stats, not_produced(reports, give_up))
    res.update(fix_equals_three_quarters_off=FS.fix_identity(stats), n_boot=int(n_boot), seed=int(seed),
               primary_level=SC.PRIMARY_LEVEL, n_primary=SC.N_PRIMARY,
               grade3_recall="STRUCTURAL_ZERO: three-grade predictors cannot output grade 3")
    return res


def summarize(res, reports):
    """Statuses, parity flags and the verdicts with their primary OFF differences (two decimals). Every other value
    stays in the restricted result."""
    import extension_context as E
    rows = {}
    for row, r in res["rows"].items():
        item = {"role": r["role"], "status": r["status"]}
        if r["status"] == "PRODUCED" and r["role"] == "PRIMARY":
            off = r["contrast"][SC.PRIMARY_METRIC]
            item.update(verdict=off["verdict"], OFF_difference=E.rnd(off["point"], 2),
                        OFF_difference_ci_bonferroni=[E.rnd(x, 2) for x in off["ci_primary"]] if off["ci_primary"] else None)
        rows[row] = item
    def flag(rep, a):
        arm = rep["arms"].get(a, {})
        if a in rep["absent"]:
            return rep["absent"][a]
        if arm.get("parity_pass"):
            return "PASS" + ("; " + arm["reason"] if arm.get("reason") else "")
        return arm.get("reason") or "PARITY_FAIL_NOT_PRODUCED"
    parity = {a: flag(rep, a) for part, rep in reports.items() for a in SC.PARTS[part]}
    return {"status": "SCORED", "rows": rows, "parity": parity, "n_primary": SC.N_PRIMARY,
            "primary_level_percent": round(SC.PRIMARY_LEVEL, 4), "n_boot": res["n_boot"],
            "fix_equals_three_quarters_off": all(res["fix_equals_three_quarters_off"].values()),
            "grade3_recall": res["grade3_recall"]}
