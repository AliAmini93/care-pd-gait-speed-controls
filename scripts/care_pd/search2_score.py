"""Ordinal search II: one-time outer scoring of sealed predictions (pure functions).

The A1 anchor must first reproduce the caller's own benchmark result. Then: confusion metrics, Brier score, ranked
probability score and negative log-likelihood per arm with paired participant-cluster draws; the three-member family
C1-C3 (Bonferroni); secondary and ablation contrasts; an exploratory table of all 36 recipes; and a target-label
oracle that is labelled non-deployable and is never available to a selector. Picking the best row of the exploratory
table after scoring would likewise not give a deployable result; no code does this. The result object belongs in the
restricted store.
"""
from __future__ import annotations

import numpy as np

import search_constants as FC
import search2_core as CORE
import search2_metrics as FM
import search2_models as MOD

PARITY_TOL = 1e-9
FAMILY = (
    "C1_PRIMARY_VS_A1_F1_ALL",
    "C2_PRIMARY_VS_COBJ_F1_ALL",
    "C3_PRIMARY_VS_A1_F1_012",
)
FAMILY_LEVEL = 1.0 - 0.05 / len(FAMILY)
P1_RECIPE_TO_NAME = {
    "R01_P1_LR_C1": "LR_C1",
    "R02_P1_LR_C001": "LR_C001",
    "R03_P1_RF_leaf25": "RF_leaf25",
    "R04_P1_RF_leaf5": "RF_leaf5",
    "R05_P1_HGB_L7_it200": "HGB_L7_it200",
    "R06_P1_HGB_L15_it100": "HGB_L15_it100",
}


def arm_pred(fold, arm_name):
    idx = fold["selected"][arm_name]
    return fold["pred"][idx]


def arm_proba(fold, arm_name):
    idx = fold["selected"][arm_name]
    return fold["proba"][idx]


def check_a1_anchor_parity(t, sealed, fb_results, fb_fit, names):
    out = {"per_cohort": {}, "ok": True, "max_abs_diff": 0.0}
    fb_a1 = fb_results["arms"]["A1_G3IN_OFFICIAL"]
    fb_sel = fb_fit["selected_candidate"]["A1_G3IN_OFFICIAL"]
    fb_inner = fb_fit["inner_source_only_mean_objective"]["A1_G3IN_OFFICIAL"]

    for ci, name in enumerate(names):
        te = t["cohort"] == ci
        y = t["label"][te]
        lab = np.isin(y, (0, 1, 2, 3))
        pred = arm_pred(sealed[ci], "A1_ANCHOR")
        conf = np.zeros((4, 4), dtype=float)
        np.add.at(conf, (y[lab].astype(int), pred[lab].astype(int)), 1.0)

        sel_id = MOD.RECIPES[sealed[ci]["selected"]["A1_ANCHOR"]].recipe_id
        sel_p1 = P1_RECIPE_TO_NAME[sel_id]
        sel_ok = sel_p1 == fb_sel[name]

        inner_means = sealed[ci]["inner_f1_012"].mean(axis=1)
        inner_diff = max(
            abs(float(inner_means[r]) - float(fb_inner[name][P1_RECIPE_TO_NAME[MOD.RECIPES[r].recipe_id]]))
            for r in range(6)
        )

        f1_012 = float(FM.official_f1_012(conf))
        f1_all = float(FM.official_f1_all(conf))
        ba = float(FM.balanced_accuracy(conf))
        qk = float(FM.qwk(conf))
        mae = float(FM.ordinal_mae(conf))

        diffs = [
            abs(f1_012 - float(fb_a1["official_f1_012"]["per_cohort"][name]["point"])),
            abs(f1_all - float(fb_a1["official_f1_all_labels"]["per_cohort"][name]["point"])),
            abs(ba - float(fb_a1["balanced_accuracy"]["per_cohort"][name]["point"])),
            abs(qk - float(fb_a1["qwk"]["per_cohort"][name]["point"])),
            abs(mae - float(fb_a1["ordinal_mae"]["per_cohort"][name]["point"])),
            inner_diff,
        ]
        m_diff = max(diffs)
        out["max_abs_diff"] = max(out["max_abs_diff"], m_diff)
        row_ok = bool(sel_ok and m_diff <= 1e-6)
        out["per_cohort"][name] = {
            "selected_ok": sel_ok,
            "selected": sel_p1,
            "max_abs_diff": m_diff,
            "ok": row_ok,
        }
        out["ok"] &= row_ok
    return out


class Evaluator:
    """Per-cohort labelled rows, participant cluster counts, and shared paired bootstrap draws."""

    def __init__(self, t, names, n_boot, seed):
        self.names = list(names)
        self.n_boot = int(n_boot)
        self.rows, self.people, self.counts, self.y = {}, {}, {}, {}
        for ci, name in enumerate(self.names):
            te = np.flatnonzero(t["cohort"] == ci)
            lab = np.isin(t["label"][te], (0, 1, 2, 3))
            self.rows[name] = lab
            self.y[name] = t["label"][te][lab].astype(int)
            subj = t["subject"][te][lab]
            self.people[name] = (np.unique(subj), subj)
            self.counts[name] = FM.cluster_counts(len(self.people[name][0]), self.n_boot, seed + ci)
        self.med = {name: t["medication"][t["cohort"] == ci][self.rows[name]] for ci, name in enumerate(self.names)}

    def conf_people(self, name, pred_all_rows, weighting="row"):
        pred = np.asarray(pred_all_rows)[self.rows[name]]
        groups, subj = self.people[name]
        w = None
        if weighting == "people":
            w = FM.people_weights(subj)
        elif weighting == "occasion":
            w = FM.occasion_weights(subj, self.med[name])
        return FM.confusion_by_group(self.y[name], pred, subj, groups, weight=w)

    def prob_losses_people(self, name, proba_all_rows):
        proba = np.asarray(proba_all_rows)[self.rows[name]]
        groups, subj = self.people[name]
        return FM.prob_loss_by_group(self.y[name], proba, subj, groups)

    def stats_conf(self, confs, metric):
        fn = FM.CONF_METRICS[metric]
        point = np.array([float(fn(confs[n].sum(axis=0))) for n in self.names])
        draws = np.column_stack([fn(FM.draws_conf(self.counts[n], confs[n])) for n in self.names])
        return point, draws

    def stats_prob(self, losses):
        """Return dict metric_name -> (point_4, draws_Bx4)."""
        pts = {}
        drws = {}
        for c, n in enumerate(self.names):
            tot = losses[n].sum(axis=0)
            pts[n] = tot[:3] / tot[3]
            drws[n] = FM.draws_prob_loss(self.counts[n], losses[n])
        out = {}
        for idx, mname in enumerate(("multiclass_brier", "ordinal_rps", "multiclass_nll")):
            pt = np.array([float(pts[n][idx]) for n in self.names])
            dr = np.column_stack([drws[n][:, idx] for n in self.names])
            out[mname] = (pt, dr)
        return out

    def block(self, point, draws, levels=(0.95,)):
        return {
            "per_cohort": {n: FM.summary(point[c], draws[:, c], levels) for c, n in enumerate(self.names)},
            "M_equal_cohort": FM.summary(point.mean(), draws.mean(axis=1), levels),
        }


def _oracle_speed_f1_all_cohort(speed_vals, y_vals):
    """Non-deployable target-label oracle: best ordered raw-speed cutpoints on held-out cohort."""
    s = np.asarray(speed_vals, dtype=float)
    y = np.asarray(y_vals, dtype=int)
    present = np.unique(y)
    qs = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 49)))
    if qs.size == 0:
        qs = np.array([float(np.median(s))])

    def eval_cuts(cuts):
        pred_idx = np.sum(s[:, None] < np.asarray(cuts)[None, :], axis=1)
        pred_g = present[np.clip(pred_idx, 0, present.size - 1)]
        conf = np.zeros((4, 4), dtype=float)
        np.add.at(conf, (y, pred_g), 1.0)
        return float(FM.official_f1_all(conf)), pred_g

    m = present.size
    if m <= 1:
        return 1.0, y.copy()
    if m == 2:
        best_f1, best_p = -1.0, None
        for c0 in qs:
            f1, pr = eval_cuts([c0])
            if f1 > best_f1:
                best_f1, best_p = f1, pr
        return best_f1, best_p

    init_q = np.linspace(0.75, 0.25, m - 1)
    cuts = np.quantile(s, init_q)
    best_f1, best_p = eval_cuts(cuts)
    for _ in range(4):
        for j in range(m - 1):
            hi = cuts[j - 1] if j > 0 else float(np.max(s)) + 1.0
            lo = cuts[j + 1] if j < m - 2 else float(np.min(s)) - 1.0
            cand = qs[(qs >= lo) & (qs <= hi)]
            for v in cand:
                trial = cuts.copy()
                trial[j] = float(v)
                f1, pr = eval_cuts(trial)
                if f1 > best_f1 + 1e-12:
                    best_f1, best_p, cuts = f1, pr, trial
    return best_f1, best_p


def score(t, sealed, fb_results, fb_fit, names, n_boot, seed):
    par = check_a1_anchor_parity(t, sealed, fb_results, fb_fit, names)
    if not par["ok"]:
        return {"status": "PARITY_FAIL", "parity": par}

    ev = Evaluator(t, names, n_boot, seed)
    res = {
        "status": "SCORED",
        "parity": par,
        "arms": {},
        "contrasts": {},
        "per_recipe": {},
        "selected_recipes": {},
        "grade3_preservation": {},
        "oracle_diagnostic": {},
    }

    arm_confs = {}
    arm_losses = {}
    for arm in CORE.ARMS:
        hard = {n: arm_pred(sealed[c], arm) for c, n in enumerate(names)}
        prob = {n: arm_proba(sealed[c], arm) for c, n in enumerate(names)}
        res["selected_recipes"][arm] = {n: MOD.RECIPES[sealed[c]["selected"][arm]].recipe_id for c, n in enumerate(names)}
        arm_confs[arm] = {
            "row": {n: ev.conf_people(n, hard[n]) for n in names},
            "people": {n: ev.conf_people(n, hard[n], "people") for n in names},
        }
        arm_losses[arm] = {n: ev.prob_losses_people(n, prob[n]) for n in names}

        a = {m: ev.block(*ev.stats_conf(arm_confs[arm]["row"], m)) for m in FM.CONF_METRICS}
        a["people_weighted_official_f1_all_labels"] = ev.block(*ev.stats_conf(arm_confs[arm]["people"], "official_f1_all_labels"))
        a["people_weighted_official_f1_012"] = ev.block(*ev.stats_conf(arm_confs[arm]["people"], "official_f1_012"))

        bm = names.index("BMCLab")
        med = ev.med["BMCLab"]
        if np.all(np.isin(med, ("ON", "OFF"))):
            occ = {n: (ev.conf_people(n, hard[n], "occasion") if n == "BMCLab" else arm_confs[arm]["row"][n]) for n in names}
            for mk in ("official_f1_all_labels", "official_f1_012"):
                p, d = ev.stats_conf(occ, mk)
                a[f"bmclab_occasion_weighted_{mk}"] = FM.summary(p[bm], d[:, bm])
        else:
            a["bmclab_occasion_weighted_official_f1_all_labels"] = "NOT_VALID_MEDICATION_TAG_INCOMPLETE"
            a["bmclab_occasion_weighted_official_f1_012"] = "NOT_VALID_MEDICATION_TAG_INCOMPLETE"

        prob_stats = ev.stats_prob(arm_losses[arm])
        for mname, (pt, dr) in prob_stats.items():
            a[mname] = ev.block(pt, dr)

        res["arms"][arm] = a

        g3_cohorts = [n for n in names if np.any(ev.y[n] == 3)]
        n_pred3_g3 = sum(
            int(arm_confs[arm]["row"][n].sum(axis=0)[3, 3] > 0) for n in g3_cohorts
        )
        n_any_pred3_g3 = sum(
            int(arm_confs[arm]["row"][n].sum(axis=0)[:, 3].sum() > 0) for n in g3_cohorts
        )
        res["grade3_preservation"][arm] = {
            "n_g3_cohorts": len(g3_cohorts),
            "n_g3_cohorts_with_any_pred3": n_any_pred3_g3,
            "n_g3_cohorts_with_true_pos_g3": n_pred3_g3,
            "grade3_preserved_on_g3_cohorts": bool(n_pred3_g3 == len(g3_cohorts)),
        }

    def contrast_conf(arm_a, arm_b, metric, kind="row", levels=(0.95,)):
        pa, da = ev.stats_conf(arm_confs[arm_a][kind], metric)
        pb, db = ev.stats_conf(arm_confs[arm_b][kind], metric)
        return ev.block(pa - pb, da - db, levels)

    def contrast_prob(arm_a, arm_b, metric, levels=(0.95,)):
        pa, da = ev.stats_prob(arm_losses[arm_a])[metric]
        pb, db = ev.stats_prob(arm_losses[arm_b])[metric]
        return ev.block(pa - pb, da - db, levels)

    res["contrasts"]["family"] = {
        "members": list(FAMILY),
        "multiplicity": "Bonferroni over 3 paired contrasts (two-sided)",
        "family_interval_level": FAMILY_LEVEL,
        "C1_PRIMARY_VS_A1_F1_ALL": contrast_conf("PRIMARY_FULL_SELECTOR", "A1_ANCHOR", "official_f1_all_labels", levels=(0.95, FAMILY_LEVEL)),
        "C2_PRIMARY_VS_COBJ_F1_ALL": contrast_conf("PRIMARY_FULL_SELECTOR", "C_OBJ_CONTROL", "official_f1_all_labels", levels=(0.95, FAMILY_LEVEL)),
        "C3_PRIMARY_VS_A1_F1_012": contrast_conf("PRIMARY_FULL_SELECTOR", "A1_ANCHOR", "official_f1_012", levels=(0.95, FAMILY_LEVEL)),
    }

    sec = {}
    for m in ("fixed_f1_0123", "qwk", "ordinal_mae", "balanced_accuracy", "filtered_f1_012", "pred3_share_rows012"):
        sec[f"PRIMARY_VS_A1__{m}"] = contrast_conf("PRIMARY_FULL_SELECTOR", "A1_ANCHOR", m)
    sec["PRIMARY_VS_A1__people_weighted_official_f1_all_labels"] = contrast_conf(
        "PRIMARY_FULL_SELECTOR", "A1_ANCHOR", "official_f1_all_labels", kind="people"
    )
    for pm in ("multiclass_brier", "ordinal_rps", "multiclass_nll"):
        sec[f"PRIMARY_VS_A1__{pm}"] = contrast_prob("PRIMARY_FULL_SELECTOR", "A1_ANCHOR", pm)
    for m in ("official_f1_all_labels", "official_f1_012", "qwk"):
        sec[f"COBJ_VS_A1__{m}"] = contrast_conf("C_OBJ_CONTROL", "A1_ANCHOR", m)
    for abl in ("ABL_WEIGHTING_ONLY", "ABL_ORDINAL_ONLY", "ABL_DECISION_CAL_ONLY", "ABL_COMBINED_ORD_CAL"):
        sec[f"{abl}_VS_A1__official_f1_all_labels"] = contrast_conf(abl, "A1_ANCHOR", "official_f1_all_labels")
        sec[f"{abl}_VS_COBJ__official_f1_all_labels"] = contrast_conf(abl, "C_OBJ_CONTROL", "official_f1_all_labels")
        sec[f"{abl}_VS_A1__official_f1_012"] = contrast_conf(abl, "A1_ANCHOR", "official_f1_012")
    res["contrasts"]["secondary_and_ablations"] = sec

    for r_idx, recipe in enumerate(MOD.RECIPES):
        cf_r = {n: ev.conf_people(n, sealed[c]["pred"][r_idx]) for c, n in enumerate(names)}
        pr_r = {n: ev.prob_losses_people(n, sealed[c]["proba"][r_idx]) for c, n in enumerate(names)}
        p_stats = ev.stats_prob(pr_r)
        entry = {
            "block": recipe.block,
            "n_folds_eligible": int(sum(bool(sealed[c]["eligible"][r_idx]) for c in range(len(names)))),
            "inner_mean_f1_all": float(np.mean([sealed[c]["inner_f1_all"][r_idx].mean() for c in range(len(names))])),
            "inner_mean_f1_012": float(np.mean([sealed[c]["inner_f1_012"][r_idx].mean() for c in range(len(names))])),
        }
        for mk in ("official_f1_all_labels", "fixed_f1_0123", "official_f1_012", "qwk", "ordinal_mae", "balanced_accuracy", "pred3_share_all"):
            fn = FM.CONF_METRICS[mk]
            vals = [float(fn(cf_r[n].sum(axis=0))) for n in names]
            entry[mk] = {"per_cohort": {n: vals[c] for c, n in enumerate(names)}, "M_equal_cohort": float(np.mean(vals))}
        for pm in ("multiclass_brier", "ordinal_rps", "multiclass_nll"):
            vals = p_stats[pm][0]
            entry[pm] = {"per_cohort": {n: float(vals[c]) for c, n in enumerate(names)}, "M_equal_cohort": float(np.mean(vals))}
        res["per_recipe"][recipe.recipe_id] = entry

    oracle_confs = {}
    for ci, n in enumerate(names):
        te = t["cohort"] == ci
        s_t = t["speed"][te][ev.rows[n]]
        _, pred_orc = _oracle_speed_f1_all_cohort(s_t, ev.y[n])
        full_pred = np.zeros(int(te.sum()), dtype=int)
        full_pred[ev.rows[n]] = pred_orc
        oracle_confs[n] = ev.conf_people(n, full_pred)
    res["oracle_diagnostic"] = {
        "label": "NON_DEPLOYABLE_TARGET_ORACLE_RAW_SPEED_CUTPOINTS",
        "official_f1_all_labels": ev.block(*ev.stats_conf(oracle_confs, "official_f1_all_labels")),
        "official_f1_012": ev.block(*ev.stats_conf(oracle_confs, "official_f1_012")),
        "fixed_f1_0123": ev.block(*ev.stats_conf(oracle_confs, "fixed_f1_0123")),
    }

    fam = res["contrasts"]["family"]
    c1 = fam["C1_PRIMARY_VS_A1_F1_ALL"]["M_equal_cohort"]
    c2 = fam["C2_PRIMARY_VS_COBJ_F1_ALL"]["M_equal_cohort"]
    c3 = fam["C3_PRIMARY_VS_A1_F1_012"]["M_equal_cohort"]
    fam_key = [k for k in c1 if k.startswith("ci") and k != "ci95"][0]
    g3_ok = res["grade3_preservation"]["PRIMARY_FULL_SELECTOR"]["grade3_preserved_on_g3_cohorts"]

    improved = bool(
        c1["point"] >= FC.PRACTICAL_MARGIN_F1_ALL
        and c1[fam_key][0] > 0.0
        and c2["point"] > 0.0
        and c3["point"] >= -0.015
        and c3[fam_key][0] >= -0.040
        and g3_ok
    )
    res["verdict"] = {
        "decision": "IMPROVED_PRACTICAL_GAIN" if improved else "NO_SUBSTANTIVE_GAIN",
        "practical_margin_f1_all": FC.PRACTICAL_MARGIN_F1_ALL,
        "c1_point_ge_margin": bool(c1["point"] >= FC.PRACTICAL_MARGIN_F1_ALL),
        "c1_family_ci_gt_0": bool(c1[fam_key][0] > 0.0),
        "c2_point_gt_0": bool(c2["point"] > 0.0),
        "c3_noninferior_012": bool(c3["point"] >= -0.015 and c3[fam_key][0] >= -0.040),
        "g3_preserved": g3_ok,
    }
    return res
