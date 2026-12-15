"""Speed comparators of the sequence analyses, and extra metrics of the P1 arms.

replay() refits the P1 arms with the unchanged P1 code and stops when they differ from the caller's own P1 output.
p1_historical_additions() adds weighted kappa and per-grade sensitivity on the original 2,000-draw set of P1; these
draws are never mixed with the 50,000 draws of the sequence analysis.
"""
from __future__ import annotations


import numpy as np

import common as C
import sequence_scoring as SC

HIST_CONTRASTS = (("PS", "S"), ("KS", "S"), ("P", "S"), ("K", "S"), ("S_alt", "S"), ("PS_alt", "S_alt"), ("D", "S"))
R8_ALIAS = {"A_walk": "A_unit_grain", "B_cell_reweighted": "B_cell_reweighted",
            "C_cell_mean_proba": "C_cell_mean_prob", "C_cell_vote": "C_cell_vote",
            "D_person_cell_balanced": "D_pc_balanced"}


TOL = 1.01e-6


class ParityBlocked(RuntimeError):
    pass


def p1_historical_additions(t, folds, scorer):
    """QWK and per-grade sensitivity for the P1 strong arms and S_P0_model, plus the paired contrasts, on the
    ORIGINAL P1 2,000-draw set (Scorer.counts, seed 20261030): HISTORICAL_DRAW_ADDITIONS."""
    import p1_core as Q
    elig = np.isin(t["label"], (0, 1, 2))
    y, coh, subj = t["label"][elig], t["cohort"][elig], t["subject"][elig]
    ev = SC.Evaluator(y, coh, subj, scorer.counts, name="P1_historical_2000")

    def hard(arm, policy="all", idx=None):
        return np.concatenate([(Q.proba_for(folds[arm], c, policy=policy) if idx is None else
                                Q.proba_for(folds[arm], c, config_index=idx)).argmax(axis=1) for c in range(4)])
    st = {arm: ev.stats(hard(arm)) for arm in Q.ARMS}
    st["S_P0_model"] = ev.stats(hard("S", idx=0))
    keep = ("qwk",) + SC.SENS
    arms = {a: {m: v for m, v in SC.arm_block(s, ev.n_boot).items() if m in keep} for a, s in st.items()}
    con = {f"{a}_minus_{b}": {m: v for m, v in SC.contrast_block(st[a], st[b], ev.n_boot).items()
                              if m in ("balanced_accuracy", "ordinal_mae") + keep}
           for a, b in HIST_CONTRASTS}
    return {"label": "HISTORICAL_DRAW_ADDITIONS", "draw_set": "p0_core.draw_counts([40, 23, 30, 14], 2000, 20261030)",
            "never_mixed_with_extension_draws": True, "arms_qwk_and_sensitivity": arms,
            "paired_contrasts": con, "absent_true_grade_draws": ev.absent_true_grade_draws()}


def replay(t, med_bmclab, p1):
    """Recompute every P1 arm, check it against the caller's own P1 output, and return the comparator probabilities.

    Checked: the selected learner of S, PS and KS per held-out cohort, and macro-F1 per cohort and on average."""
    import p1_core as Q
    feats, warned = Q.arm_features(t), [0]
    folds = {a: Q.outer_run(feats[a], t["label"], t["cohort"], t["subject"], "walk", Q.CONFIGS, warned) for a in Q.ARMS}
    scorer = Q.Scorer(t, Q.N_BOOT)
    for arm in ("S", "PS", "KS"):
        ref = p1["arms_inductive_strong"][arm]["macro_f1"]
        conf = scorer.conf([Q.proba_for(folds[arm], c, policy="all").argmax(axis=1) for c in range(4)])
        point = scorer.stats(conf, "macro_f1")[0]
        want = [ref["per_cohort"][s]["point"] for s in C.COHORTS]
        names = [Q.CONFIGS[folds[arm][c]["selected"]["all"]][0] for c in range(4)]
        if names != [p1["selected_configs"][arm][s]["all"] for s in C.COHORTS]:
            raise ParityBlocked(f"BLOCKED_PARITY: {arm} selected learners differ from the P1 output")
        if not (np.abs(point - np.asarray(want)) <= TOL).all() or abs(float(point.mean()) - ref["M"]["point"]) > TOL:
            raise ParityBlocked(f"BLOCKED_PARITY: {arm} macro-F1 differs from the P1 output")
    comp, selected = s_comparator(t, folds)
    receipt = {"status": "PARITY_PASS", "p1_historical_additions": p1_historical_additions(t, folds, scorer),
               "r8a_historical_additions": occasion_additions(t, med_bmclab, folds)}
    return receipt, comp, selected


def occasion_additions(t, med_bmclab, folds):
    """Weighted kappa and sensitivities of the BMCLab medication-occasion analysis, on its original 1,000 draws."""
    import p1_core as Q
    import r8_a_occasion_grain as RA
    te = np.isin(t["label"], (0, 1, 2)) & (t["cohort"] == 1)
    probas = {arm: Q.proba_for(folds[arm], 1, policy="all") for arm in RA.ARMS}
    add = SC.bmclab_occasion(t["label"][te], t["subject"][te], list(med_bmclab), probas)
    keep = ("qwk",) + SC.SENS
    return {"label": "HISTORICAL_DRAW_ADDITIONS", "draw_set": add["draw_set"],
            "estimand_alias": {v: k for k, v in R8_ALIAS.items()},
            "estimands": {a: {R8_ALIAS[k]: {m: v[m] for m in keep} for k, v in e.items()}
                          for a, e in add["estimands"].items()},
            "contrasts": {c: {R8_ALIAS[k]: {m: v[m] for m in keep} for k, v in e.items()}
                          for c, e in add["contrasts_vs_S"].items() if c in ("PS_minus_S", "KS_minus_S")}}


def s_comparator(t, folds):
    """Speed arm S (policy 'all') and its logistic-regression version S^LR (LR_C1, as in P0): target probabilities over the
    eligible rows in build_table order (fold c's test rows are the eligible rows of cohort c, in table order)."""
    import p1_core as Q
    S = np.vstack([Q.proba_for(folds["S"], c, policy="all") for c in range(4)])
    S_LR = np.vstack([Q.proba_for(folds["S"], c, config_index=0) for c in range(4)])
    sel = [Q.CONFIGS[folds["S"][c]["selected"]["all"]][0] for c in range(4)]
    return {"S": S, "S_LR": S_LR}, sel
