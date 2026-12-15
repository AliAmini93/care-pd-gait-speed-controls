"""Ordinal search I: one-time outer scoring of sealed predictions (pure functions).

Order: (1) the A1 anchor must reproduce the caller's own benchmark result (thirteen metrics, intervals and every
confusion it contains) or no new value is computed; (2) all metrics for nine selectors per held-out cohort and as
equal-cohort mean, with paired participant-cluster draws; Brier score and ranked probability score are reported only
here, in search II and in the multi-objective search, where probabilities are part of the method; (3) the family
D1-D3, Bonferroni over 3, and secondary 95% contrasts; (4) the decision rule; (5) a target-label oracle.
The oracle fits ordered cutpoints to the held-out cohort's own labels. It is an in-sample capacity diagnostic, not an
arm, and no selector can read it. The result object holds per-cohort values and belongs in the restricted store.
"""
from __future__ import annotations

import numpy as np

import benchmark_metrics as M
import search1_core as CORE
import search1_models as FM
import search1_recipes as R

K = 4
PARITY_TOL = 1e-9
MARGIN = 0.03
NONINF_012 = -0.03
FAMILY_LEVEL = 1 - 0.05 / len(R.FAMILY_CONTRASTS)

CONF_METRICS = {
    "union_macro_f1": M.official_f1_all,
    "fixed_label_macro_f1_0123": CORE.fixed_label_f1_0123,
    "official_f1_012": M.official_f1_012,
    "legacy_filtered_f1_012_rows012": M.legacy_p1_macro_f1,
    "f1_0123_true_present": M.f1_0123_true_present,
    "balanced_accuracy": M.balanced_accuracy,
    "qwk": M.qwk,
    "ordinal_mae": M.ordinal_mae,
    "predicted3_share_rows012": M.predicted3_share_true012,
}
PROB_METRICS = ("brier", "rps")
FB_PARITY_KEYS = ("official_f1_012", "official_f1_all_labels", "f1_0123_true_present", "filtered_f1_012",
                  "filtered_remap_f1_012", "legacy_p1_macro_f1_rows012", "balanced_accuracy",
                  "balanced_accuracy_rows012", "qwk", "qwk_rows012", "ordinal_mae", "ordinal_mae_rows012",
                  "predicted3_share_rows012")


def brier_rows(P, y):
    Y = np.zeros_like(P)
    Y[np.arange(y.size), y] = 1.0
    return ((P - Y) ** 2).sum(axis=1)


def rps_rows(P, y):
    F = np.cumsum(P, axis=1)[:, :K - 1]
    Fy = (np.arange(K - 1)[None, :] >= y[:, None]).astype(float)
    return ((F - Fy) ** 2).sum(axis=1) / (K - 1)


class Evaluator:

    def __init__(self, t, names, n_boot, seed):
        self.names = list(names)
        self.rows, self.y, self.people, self.counts, self.med = {}, {}, {}, {}, {}
        for ci, name in enumerate(self.names):
            te = np.flatnonzero(t["cohort"] == ci)
            lab = np.isin(t["label"][te], (0, 1, 2, 3))
            self.rows[name] = lab
            self.y[name] = t["label"][te][lab].astype(int)
            subj = t["subject"][te][lab]
            self.people[name] = (np.unique(subj), subj)
            self.counts[name] = M.cluster_counts(len(self.people[name][0]), n_boot, seed + ci)
            self.med[name] = t["medication"][te][lab]

    def conf_people(self, name, pred_rows, weighting="row"):
        pred = np.asarray(pred_rows)[self.rows[name]]
        groups, subj = self.people[name]
        w = None
        if weighting == "people":
            w = M.people_weights(subj)
        elif weighting == "occasion":
            w = M.occasion_weights(subj, self.med[name])
        return M.confusion_by_group(self.y[name], pred, subj, groups, weight=w)

    def prob_people(self, name, P_rows, kind):
        P = np.asarray(P_rows)[self.rows[name]]
        loss = brier_rows(P, self.y[name]) if kind == "brier" else rps_rows(P, self.y[name])
        groups, subj = self.people[name]
        idx = np.searchsorted(groups, subj)
        return np.bincount(idx, weights=loss, minlength=groups.size), np.bincount(idx, minlength=groups.size)

    def stats_conf(self, confs, metric):
        fn = CONF_METRICS[metric] if metric in CONF_METRICS else M.METRICS[metric]
        point = np.array([float(fn(confs[n].sum(axis=0))) for n in self.names])
        draws = np.column_stack([fn(M.draws_conf(self.counts[n], confs[n])) for n in self.names])
        return point, draws

    def stats_prob(self, sums):
        point = np.array([sums[n][0].sum() / sums[n][1].sum() for n in self.names])
        draws = np.column_stack([(self.counts[n] @ sums[n][0]) / (self.counts[n] @ sums[n][1]) for n in self.names])
        return point, draws

    def block(self, point, draws, levels=(0.95,)):
        return {"per_cohort": {n: M.summary(point[c], draws[:, c], levels) for c, n in enumerate(self.names)},
                "M_equal_cohort": M.summary(point.mean(), draws.mean(axis=1), levels)}


def anchor_parity(ev, a1_hard, fb_results, fb_fit_selected, a1_selected, names):
    fb = fb_results["arms"]["A1_G3IN_OFFICIAL"]
    out = {"selected_ok": {}, "metric_points_ok": {}, "confusions_ok": {}, "ci95_ok": {}, "ok": True}
    for n in names:
        out["selected_ok"][n] = a1_selected[n] == fb_fit_selected[n]
    confs = {n: ev.conf_people(n, a1_hard[n]) for n in names}
    for key in FB_PARITY_KEYS:
        point, draws = ev.stats_conf(confs, key)
        ok = all(abs(point[c] - fb[key]["per_cohort"][n]["point"]) <= PARITY_TOL for c, n in enumerate(names))
        ok &= abs(point.mean() - fb[key]["M_equal_cohort"]["point"]) <= PARITY_TOL
        out["metric_points_ok"][key] = bool(ok)
        if key == "official_f1_012":
            blk = ev.block(point, draws)
            ok_ci = all(np.allclose(blk["per_cohort"][n]["ci95"], fb[key]["per_cohort"][n]["ci95"], rtol=0,
                                    atol=PARITY_TOL) for n in names)
            ok_ci &= bool(np.allclose(blk["M_equal_cohort"]["ci95"], fb[key]["M_equal_cohort"]["ci95"], rtol=0,
                                      atol=PARITY_TOL))
            out["ci95_ok"][key] = bool(ok_ci)
    pw = {n: ev.conf_people(n, a1_hard[n], "people") for n in names}
    point, draws = ev.stats_conf(pw, "official_f1_012")
    ref = fb["people_weighted_official_f1_012"]
    blk = ev.block(point, draws)
    out["metric_points_ok"]["people_weighted_official_f1_012"] = bool(
        all(abs(point[c] - ref["per_cohort"][n]["point"]) <= PARITY_TOL for c, n in enumerate(names))
        and abs(point.mean() - ref["M_equal_cohort"]["point"]) <= PARITY_TOL)
    out["ci95_ok"]["people_weighted_official_f1_012"] = bool(np.allclose(
        blk["M_equal_cohort"]["ci95"], ref["M_equal_cohort"]["ci95"], rtol=0, atol=PARITY_TOL))
    if isinstance(fb.get("bmclab_occasion_weighted_official_f1_012"), dict):
        bm = names.index("BMCLab")
        occ = {n: (ev.conf_people(n, a1_hard[n], "occasion") if n == "BMCLab" else confs[n]) for n in names}
        p, d = ev.stats_conf(occ, "official_f1_012")
        s_ = M.summary(p[bm], d[:, bm])
        ref = fb["bmclab_occasion_weighted_official_f1_012"]
        out["metric_points_ok"]["bmclab_occasion_weighted_official_f1_012"] = bool(
            abs(s_["point"] - ref["point"]) <= PARITY_TOL
            and np.allclose(s_["ci95"], ref["ci95"], rtol=0, atol=PARITY_TOL))
    gd = fb_results["grade_detail"]["A1_G3IN_OFFICIAL"]
    for n in names:
        pub = gd[n]["confusion_true_by_predicted_0to3"]
        if isinstance(pub, list):
            out["confusions_ok"][n] = confs[n].sum(axis=0).astype(int).tolist() == pub
    out["ok"] = bool(all(out["selected_ok"].values()) and all(out["metric_points_ok"].values())
                     and all(out["confusions_ok"].values()) and all(out["ci95_ok"].values()))
    return out


def small_groups(t, names, small_cell):
    """(cohort, grade, walks) for every grade held by 1..small_cell-1 people (restricted; never released)."""
    out = []
    for ci, n in enumerate(names):
        m = t["cohort"] == ci
        for g in range(K):
            sel = m & (t["label"] == g)
            people = np.unique(t["subject"][sel]).size
            if 0 < people < small_cell:
                out.append([n, g, int(sel.sum())])
    return out


def verdict(family, secondary):
    d1 = family["D1_PRIMARY_minus_A1"]["M_equal_cohort"]
    d2 = family["D2_PRIMARY_minus_F1_CONTROL"]["M_equal_cohort"]
    key = f"ci{int(round(FAMILY_LEVEL * 1000)) / 10:g}".replace(".", "_")
    lo1, lo2 = d1[key][0], d2[key][0]
    ni = secondary["PRIMARY_minus_A1"]["official_f1_012"]["M_equal_cohort"]["ci95"][0] >= NONINF_012
    if d1["point"] >= MARGIN and lo1 > 0:
        v = "ROBUST_GAIN" if ni else "GAIN_WITH_0_2_TRADEOFF"
    elif d1["point"] > 0:
        v = "DIRECTIONAL_NOT_ROBUST"
    else:
        v = "NO_GAIN"
    if v in ("ROBUST_GAIN", "GAIN_WITH_0_2_TRADEOFF"):
        attribution = ("NEW_TECHNIQUE_ADDS_BEYOND_OBJECTIVE_RETUNING" if lo2 > 0 else
                       "NOT_SEPARATED_FROM_OBJECTIVE_RETUNING")
    else:
        attribution = "NOT_APPLICABLE"
    return {"verdict": v, "attribution": attribution, "margin": MARGIN, "noninferiority_margin_012": NONINF_012,
            "d1_point_ge_margin": bool(d1["point"] >= MARGIN), "d1_family_lower_gt_0": bool(lo1 > 0),
            "d2_family_lower_gt_0": bool(lo2 > 0), "official_012_noninferior": bool(ni),
            "family_interval_key": key}


def score(t, sealed, fb_results, fb_fit_selected, names, n_boot, seed, small_cell=5):
    """`sealed`: per outer fold {'selection': {arm: rid}, 'P': (n_recipes, n_T, 4), 'H': (n_recipes, n_T)} and
    'ids' (recipe order). Returns the FULL (restricted) result dict."""
    ids = sealed["ids"]
    pos = {rid: i for i, rid in enumerate(ids)}
    ev = Evaluator(t, names, n_boot, seed)
    hard, prob, chosen = {}, {}, {}
    for arm in R.ARMS:
        hard[arm], prob[arm], chosen[arm] = {}, {}, {}
        for ci, n in enumerate(names):
            rid = sealed["folds"][ci]["selection"][arm]
            chosen[arm][n] = rid
            hard[arm][n] = sealed["folds"][ci]["H"][pos[rid]]
            prob[arm][n] = sealed["folds"][ci]["P"][pos[rid]]
    par = anchor_parity(ev, hard["A1_ANCHOR"], fb_results, fb_fit_selected,
                        {n: R.BY_ID[chosen["A1_ANCHOR"][n]]["generator"].split(":")[1] for n in names}, names)
    if not par["ok"]:
        return {"status": "PARITY_FAIL", "anchor_parity": par}
    res = {"status": "SCORED", "anchor_parity": par, "selected_recipe": chosen, "arms": {}, "contrasts": {}}
    confs, psums = {}, {}
    for arm in R.ARMS:
        confs[arm] = {"row": {n: ev.conf_people(n, hard[arm][n]) for n in names},
                      "people": {n: ev.conf_people(n, hard[arm][n], "people") for n in names}}
        psums[arm] = {k: {n: ev.prob_people(n, prob[arm][n], k) for n in names} for k in PROB_METRICS}
        a = {m: ev.block(*ev.stats_conf(confs[arm]["row"], m)) for m in CONF_METRICS}
        for k in PROB_METRICS:
            a[k] = ev.block(*ev.stats_prob(psums[arm][k]))
        a["people_weighted_union_macro_f1"] = ev.block(*ev.stats_conf(confs[arm]["people"], "union_macro_f1"))
        bm = names.index("BMCLab")
        if np.all(np.isin(ev.med["BMCLab"], ("ON", "OFF"))):
            occ = {n: (ev.conf_people(n, hard[arm][n], "occasion") if n == "BMCLab" else confs[arm]["row"][n])
                   for n in names}
            p, d = ev.stats_conf(occ, "union_macro_f1")
            a["bmclab_occasion_weighted_union_macro_f1"] = M.summary(p[bm], d[:, bm])
        else:
            a["bmclab_occasion_weighted_union_macro_f1"] = "NOT_VALID_MEDICATION_TAG_INCOMPLETE"
        a["confusion_by_cohort_restricted"] = {n: confs[arm]["row"][n].sum(axis=0).astype(int).tolist()
                                               for n in names}
        res["arms"][arm] = a

    def stats(arm, metric, kind="row"):
        if metric in PROB_METRICS:
            return ev.stats_prob(psums[arm][metric])
        return ev.stats_conf(confs[arm][kind], metric)

    def contrast(a, b, metric, levels=(0.95,), kind="row"):
        pa, da = stats(a, metric, kind)
        pb, db = stats(b, metric, kind)
        return ev.block(pa - pb, da - db, levels)

    fam = {"members": [c[0] for c in R.FAMILY_CONTRASTS], "metric": "union_macro_f1",
           "multiplicity": "Bonferroni over 3 paired contrasts (two-sided)", "family_interval_level": FAMILY_LEVEL}
    for name, a, b in R.FAMILY_CONTRASTS:
        fam[name] = contrast(a, b, "union_macro_f1", (0.95, FAMILY_LEVEL))
    res["contrasts"]["family"] = fam
    sec = {"PRIMARY_minus_A1": {m: contrast("PRIMARY", "A1_ANCHOR", m) for m in
                                ("official_f1_012", "fixed_label_macro_f1_0123", "legacy_filtered_f1_012_rows012",
                                 "balanced_accuracy", "qwk", "ordinal_mae", "predicted3_share_rows012", "brier",
                                 "rps")}}
    sec["PRIMARY_minus_A1"]["people_weighted_union_macro_f1"] = contrast("PRIMARY", "A1_ANCHOR", "union_macro_f1",
                                                                         kind="people")
    sec["F1_CONTROL_minus_A1"] = {m: contrast("F1_CONTROL", "A1_ANCHOR", m) for m in
                                  ("official_f1_012", "fixed_label_macro_f1_0123")}
    for arm in ("ABL_F1X", "ABL_ORD", "ABL_CUT", "ABL_CAL", "ABL_F5", "PRIMARY_NO_FILTER"):
        ref = "PRIMARY" if arm == "PRIMARY_NO_FILTER" else "F1_CONTROL"
        sec[f"{arm}_minus_{ref}"] = {"union_macro_f1": contrast(arm, ref, "union_macro_f1"),
                                     "official_f1_012": contrast(arm, ref, "official_f1_012")}
    res["contrasts"]["secondary_95"] = sec
    res["decision"] = verdict(fam, sec)
    orc, orc_conf = [], {}
    for ci, n in enumerate(names):
        te = np.flatnonzero(t["cohort"] == ci)
        lab = np.isin(t["label"][te], (0, 1, 2, 3))
        sp, y = t["speed"][te][lab].astype(float), t["label"][te][lab].astype(int)
        tt = FM.cut_search(sp, y, np.zeros(y.size, dtype=int), np.ones(y.size), "prim")
        c = CORE.conf_of(y, FM.cut_predict(tt, sp))
        orc_conf[n] = c.astype(int).tolist()
        orc.append(float(M.official_f1_all(c)))
    res["oracle_confusion_restricted"] = orc_conf
    res["small_groups_restricted"] = small_groups(t, names, small_cell)
    res["oracle_diagnostic_not_deployable"] = {"per_cohort": dict(zip(names, orc)), "M_equal_cohort": float(np.mean(orc)),
                                               "definition": "in-sample ordered three-cutpoint rule on raw speed fitted "
                                                             "to the held-out cohort's own labels (union macro-F1)"}
    per = {}
    for rid in ids:
        pts = []
        for ci, n in enumerate(names):
            y = ev.y[n]
            h = sealed["folds"][ci]["H"][pos[rid]][ev.rows[n]]
            pts.append(float(M.official_f1_all(CORE.conf_of(y, h))) if np.all(h >= 0) else float("nan"))
        per[rid] = {"per_cohort": dict(zip(names, pts)), "M_equal_cohort": float(np.mean(pts))}
    res["exploratory_per_recipe_union_macro_f1_restricted"] = per
    return res
