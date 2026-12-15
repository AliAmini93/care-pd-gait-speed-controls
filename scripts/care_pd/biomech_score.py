"""One-time scoring of the sealed biomechanical analysis.

Primary family (leave one cohort out, macro-F1, equal-cohort mean): S+B minus S, and S+B minus S.REF, with
simultaneous two-contrast intervals. Everything else is descriptive. Per-grade sensitivities are kept only for cohorts
in which at least five people hold every grade. The documents hold per-cohort values and stay in the restricted store.
"""
from __future__ import annotations

import numpy as np

import biomech_common as FC

PRIMARY = (("S+B", "S"), ("S+B", "S.REF"))
Q_PRIMARY = (1.25, 98.75)
MARGIN = 0.03
BASE_METRICS = ("macro_f1", "balanced_accuracy", "ordinal_mae", "qwk")
SENS = ("sensitivity_grade0", "sensitivity_grade1", "sensitivity_grade2")
R3_SECONDARY = (("B", "S"), ("B", "S.REF"), ("S", "S.REF"), ("S+KS", "S"), ("S+KS", "S.REF"), ("S+B", "S+KS"),
                ("S+B", "B"), ("S+KS.REF", "S.REF"))
R12_CONTRASTS = (("S+B", "S"), ("S+B", "S.REF"), ("B", "S"), ("S", "S.REF"), ("S+KS", "S"), ("S+B", "S+KS"))
MAIN_ARMS = ("S.REF", "S", "B", "S+B", "S+KS", "S+KS.REF")
R8_ALIAS = {"A_walk": "A_unit_grain", "B_cell_reweighted": "B_cell_reweighted",
            "C_cell_mean_proba": "C_cell_mean_prob", "C_cell_vote": "C_cell_vote",
            "D_person_cell_balanced": "D_pc_balanced"}


def hard(P):
    return np.argmax(np.asarray(P, dtype=float), axis=1)


def pct(d, q):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    return [float(x) for x in np.percentile(d, list(q))] if d.size else None


def sens_cohorts(y, cohort, subject):
    """Cohorts in which every grade has >= SMALL_CELL people (decides where per-grade sensitivities are shown)."""
    ok = []
    for c in range(4):
        m = cohort == c
        if all(np.unique(subject[m & (y == g)]).size >= FC.SMALL_CELL for g in range(3)):
            ok.append(c)
    return ok


def _slim(block, metrics, ok_sens):
    """Keep `metrics`; per-grade sensitivities only for publishable cohorts with their own mean."""
    out = {}
    for m in metrics:
        if m not in block:
            continue
        b = block[m]
        if m in SENS:
            coh = {FC.COHORTS[c]: b["per_cohort"][FC.COHORTS[c]] for c in ok_sens}
            out[m] = {"per_cohort": coh, "withheld_cohorts_lt5_people": [FC.COHORTS[c] for c in range(4)
                                                                         if c not in ok_sens]}
        else:
            out[m] = b
    return out


def _sens_mean(st, ok_sens, nb):
    """Mean over publishable cohorts of each per-grade sensitivity (point and 95%)."""
    out = {}
    for m in SENS:
        pt, dr = st[m]
        p = pt[ok_sens]
        d = dr[:, ok_sens].mean(axis=1)
        out[m] = {"point": float(p.mean()) if np.isfinite(p).all() else None, "ci95": pct(d, (2.5, 97.5)),
                  "cohorts": [FC.COHORTS[c] for c in ok_sens]}
    return out


def primary_family(st, nb):
    """Bonferroni-2 simultaneous intervals for the two registered R3 contrasts and the registered decision class."""
    out, pts, lows, highs = {}, [], [], []
    for a, b in PRIMARY:
        pa, da = st[a]["macro_f1"]
        pb, db = st[b]["macro_f1"]
        diff = da.mean(axis=1) - db.mean(axis=1)
        point = float(pa.mean() - pb.mean())
        sim = pct(diff, Q_PRIMARY)
        c95 = pct(diff, (2.5, 97.5))
        cls = ("DECREMENT_DETECTED" if sim[1] < 0 else "INCREMENT_DETECTED" if sim[0] > 0 else "NOT_SEPARATED")
        out[f"{a}_minus_{b}"] = {"point": point, "ci_simultaneous_bonferroni2": sim, "ci95_unadjusted": c95,
                                 "class": cls, "n_valid_draws": int(np.isfinite(diff).sum()),
                                 "per_cohort_point": {FC.COHORTS[c]: float(pa[c] - pb[c]) for c in range(4)},
                                 "margin_0p03_inside_simultaneous_interval": bool(sim[0] <= MARGIN <= sim[1]),
                                 "simultaneous_upper_below_margin": bool(sim[1] < MARGIN)}
        pts.append(point)
        lows.append(sim[0])
        highs.append(sim[1])
    if any(h < 0 for h in highs):
        decision = "DECREMENT_DETECTED"
    elif all(lo > 0 for lo in lows):
        decision = "COMPLEMENTARY_GAIN_AT_MARGIN" if min(pts) >= MARGIN else "POSITIVE_BELOW_MARGIN"
    else:
        decision = "NOT_SEPARATED"
    return {"contrasts": out, "decision": decision, "margin": MARGIN, "interval_quantiles": list(Q_PRIMARY),
            "rule": "COMPLEMENTARY_GAIN_AT_MARGIN iff both simultaneous lower bounds > 0 and both points >= 0.03; "
                    "POSITIVE_BELOW_MARGIN iff both lower bounds > 0 but a point < 0.03; DECREMENT_DETECTED iff an "
                    "upper bound < 0; otherwise NOT_SEPARATED (never read as equivalence)"}


def fold_summary(P, y, cohort, block):
    """Descriptive fold-level sensitivity for R1/R2: per cohort and outer fold, macro-F1 over the grades present in
    that fold's truth (folds with < 2 grades present excluded), averaged over folds; then the equal-cohort mean."""
    pred = hard(P)
    per, excluded = {}, {}
    for c in range(4):
        vals, ex = [], 0
        for b in np.unique(block[cohort == c]):
            m = (cohort == c) & (block == b)
            present = np.unique(y[m])
            if present.size < 2:
                ex += 1
                continue
            conf = np.zeros((3, 3))
            np.add.at(conf, (y[m], pred[m]), 1)
            tp = np.diag(conf)
            den = conf.sum(0) + conf.sum(1)
            f1 = np.divide(2 * tp, den, out=np.zeros(3), where=den > 0)
            vals.append(float(f1[present].mean()))
        per[FC.COHORTS[c]] = float(np.mean(vals)) if vals else None
        excluded[FC.COHORTS[c]] = ex
    m = [v for v in per.values() if v is not None]
    return {"per_cohort": per, "M": float(np.mean(m)) if len(m) == 4 else None, "folds_excluded_lt2_grades": excluded}


def score(groups, y, data, counts, receipt, block_of_group):
    """All biomechanical score documents (dict name -> obj). `block_of_group[g]` = outer block id per row for R1/R2."""
    import sequence_scoring as SC
    cohort, subject = data.cohort, data.subject
    ev = SC.Evaluator(y, cohort, subject, counts)
    nb = ev.n_boot
    ok_sens = sens_cohorts(y, cohort, subject)
    metrics = BASE_METRICS + SENS
    common = {"seal": receipt, "n_draws": int(nb), "interval": "95% percentile, within-cohort participant-cluster "
              "bootstrap (sequence 50k draw set), conditional on the fitted models and the frozen split; M = equal-cohort "
              "mean", "sensitivity_cohorts": [FC.COHORTS[c] for c in ok_sens]}
    docs, overview = {}, {"headline_M": {}}
    absent = None
    for g in ("R1", "R2", "R3"):
        arms = groups[g]
        st = {a: ev.stats(hard(P)) for a, P in arms.items()}
        if absent is None:
            absent = ev.absent_true_grade_draws()
        pw = {a: ev.stats(hard(arms[a]), person=True) for a in MAIN_ARMS if a in arms}
        body = {"regime": g, "arms": {a: dict(_slim(SC.arm_block(s, nb), metrics, ok_sens),
                                              sensitivity_mean_publishable=_sens_mean(s, ok_sens, nb))
                                      for a, s in st.items() if "@" not in a}}
        pairs = (PRIMARY + R3_SECONDARY) if g == "R3" else R12_CONTRASTS
        con = {}
        for a, b in pairs:
            if a in st and b in st:
                blk = SC.contrast_block(st[a], st[b], nb, metrics=metrics)
                con[f"{a}_minus_{b}"] = _slim(blk, metrics, ok_sens)
        if g == "R3":
            abl = {}
            for a in sorted(st):
                if a.startswith("S+B-"):
                    blk = SC.contrast_block(st["S+B"], st[a], nb, metrics=("macro_f1", "balanced_accuracy"))
                    abl[f"family_{a[-1]}_contribution_S+B_minus_{a}"] = blk
            body["family_ablation_contrasts"] = abl
            body["primary_family"] = primary_family(st, nb)
            seeds = {}
            for a in ("S", "B", "S+B"):
                tags = sorted(k for k in st if k.startswith(a + "@"))
                seeds[a] = {t.split("@")[1]: float(st[t]["macro_f1"][0].mean()) for t in tags}
            sd = {}
            for t in sorted(k.split("@")[1] for k in st if k.startswith("S+B@")):
                if f"S@{t}" in st:
                    pa, da = st[f"S+B@{t}"]["macro_f1"]
                    pb, db = st[f"S@{t}"]["macro_f1"]
                    sd[t] = {"point": float(pa.mean() - pb.mean()),
                             "ci95": pct(da.mean(axis=1) - db.mean(axis=1), (2.5, 97.5))}
            body["seed_sensitivity"] = {"M_macro_f1_by_alt_seed": seeds, "S+B_minus_S_by_alt_seed": sd,
                                        "note": "selection fixed at the main seed; only the outer refit seed varies"}
        else:
            body["fold_level_sensitivity_macro_f1"] = {a: fold_summary(arms[a], y, cohort, block_of_group[g])
                                                       for a in MAIN_ARMS if a in arms}
        body["contrasts"] = con
        body["pw_macro_f1"] = {a: SC.arm_block({"macro_f1": s["macro_f1"]}, nb)["macro_f1"] for a, s in pw.items()}
        body["pw_contrasts_macro_f1"] = {f"{a}_minus_{b}": SC.contrast_block(
            {"macro_f1": pw[a]["macro_f1"]}, {"macro_f1": pw[b]["macro_f1"]}, nb, metrics=("macro_f1",))["macro_f1"]
            for a, b in (PRIMARY + (("B", "S"),)) if a in pw and b in pw}
        docs[f"biomech_{g}.json"] = {"common": common, "body": body}
        overview["headline_M"][g] = {a: {m: SC._agg(*s[m], range(4))[0] for m in BASE_METRICS}
                                     for a, s in st.items() if "@" not in a}
    if data.medication is not None:
        bm = np.flatnonzero(cohort == 1)
        med = list(data.medication)
        occ_docs = {}
        for g in ("R1", "R2", "R3"):
            probas = {"S": groups[g]["S"][bm]}
            for a in ("S.REF", "B", "S+B", "S+KS"):
                probas[a.replace("+", "p").replace(".", "_")] = groups[g][a][bm]
            occ = SC.bmclab_occasion(y[bm], subject[bm], med, probas)
            occ_docs[g] = {"draw_set": occ["draw_set"], "interval": occ["interval"],
                           "estimand_alias": {v: k for k, v in R8_ALIAS.items()},
                           "estimands_macro_f1": {a: {R8_ALIAS[k]: v["macro_f1"] for k, v in e.items()}
                                                  for a, e in occ["estimands"].items()},
                           "contrasts_vs_S_macro_f1": {a: {R8_ALIAS[k]: v["macro_f1"] for k, v in e.items()}
                                                       for a, e in occ["contrasts_vs_S"].items()}}
        docs["biomech_BMCLAB_OCCASION.json"] = {"common": common, "body": {
            "structure": {"n_people": int(np.unique(subject[bm]).size), "n_walks": int(bm.size),
                          "note": "medication-state cell counts withheld (complementary small-cell rule)"},
            "arm_key_alias": {"SpB": "S+B", "SpKS": "S+KS", "S_REF": "S.REF"}, "by_regime": SC.jsafe(occ_docs)}}
    r3 = docs["biomech_R3.json"]["body"]["primary_family"]
    overview.update({"primary_family_R3": r3, "absent_true_grade_draws": absent,
                     "label_use": "grades released to the scorer once the seal manifest and every sealed group were "
                                  "re-read and verified from disk"})
    docs["biomech_OVERVIEW.json"] = {"common": common, "body": overview}
    return {k: SC.jsafe(v) for k, v in docs.items()}
