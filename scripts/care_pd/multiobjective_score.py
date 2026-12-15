"""Multi-objective search: one-time outer scoring of both tasks (pure functions).

Order: (1) parity before any new value: the T3 anchor must reproduce the caller's benchmark A0 and P1 results, the T4
anchor the benchmark A1 result, and the replayed search I selectors the caller's search I result (a failure of the
last one only blocks the comparisons with search I); (2) all metrics per arm with paired participant-cluster draws;
(3) three multiplicity families: 24 primary contrasts (two tasks, six objectives, anchor and objective-only control),
the one-sided guard bounds together with the T4 contrasts against search I, and the O6 components, each with its own
Bonferroni level; (4) the decision rules of decide_objective(). Improvement is positive for every contrast here: the
sign of ordinal MAE, where lower is better, is flipped by multiobjective_metrics.sign().
Exploratory per-recipe values and small-group facts stay in the restricted result.
"""
from __future__ import annotations

import numpy as np

import benchmark_metrics as M
import multiobjective_metrics as FMM
import multiobjective_recipes as R
import search1_recipes as FOR

K = 4
PARITY_TOL = 1e-9
ROUNDED6_TOL = 5e-7 + 1e-12
ALPHA = 0.05
MARGIN = {"legacy_f1_012_rows012": 0.03, "union_macro_f1": 0.03, "fixed_f1_0123": 0.03, "balanced_accuracy": 0.03,
          "worst_class_sensitivity": 0.03, "qwk": 0.05, "ordinal_mae": 0.03, "utility_o6": 0.03,
          "official_f1_012": 0.03}
NONINF = {"T3": {"legacy_f1_012_rows012": 0.05, "balanced_accuracy": 0.05, "qwk": 0.05, "ordinal_mae": 0.05,
                 "recall_g0": 0.05, "recall_g1": 0.05, "recall_g2": 0.05},
          "T4": {"union_macro_f1": 0.05, "fixed_f1_0123": 0.03, "official_f1_012": 0.03, "balanced_accuracy": 0.05,
                 "qwk": 0.05, "ordinal_mae": 0.05, "recall_g0": 0.05, "recall_g1": 0.05, "recall_g2": 0.05,
                 "recall_g3": 0.05}}
O6_COMPONENTS = {"T3": ("legacy_f1_012_rows012", "qwk", "ordinal_mae", "balanced_accuracy", "worst_class_sensitivity"),
                 "T4": ("union_macro_f1", "fixed_f1_0123", "qwk", "ordinal_mae", "balanced_accuracy",
                        "worst_class_sensitivity")}
N_PRIMARY = 2 * 6 * 2
N_GUARD_CC = 6 * len(NONINF["T3"]) + 6 * len(NONINF["T4"]) + 6
N_O6_COMPONENTS = len(O6_COMPONENTS["T3"]) + len(O6_COMPONENTS["T4"])
FB_KEYS = ("official_f1_012", "official_f1_all_labels", "f1_0123_true_present", "filtered_f1_012",
           "filtered_remap_f1_012", "legacy_p1_macro_f1_rows012", "balanced_accuracy", "balanced_accuracy_rows012",
           "qwk", "qwk_rows012", "ordinal_mae", "ordinal_mae_rows012", "predicted3_share_rows012")
FO_CONF = {"union_macro_f1": M.official_f1_all, "fixed_label_macro_f1_0123": FMM.fixed_f1_0123,
           "official_f1_012": M.official_f1_012}
SEARCH1_FAMILY = FOR.FAMILY_CONTRASTS


def level_key(level):
    return f"ci{int(round(level * 1000)) / 10:g}".replace(".", "_")


class Evaluator:

    def __init__(self, t, names, n_boot, seed):
        self.names = list(names)
        self.n_boot = n_boot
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

    def loss_people(self, name, P_rows, task):
        """Per-person sums of Brier / RPS / NLL over the task rows (T3: true 0..2) and per-person row counts."""
        P = np.asarray(P_rows)[self.rows[name]]
        y = self.y[name]
        keep = y <= 2 if task == "T3" else np.ones(y.size, dtype=bool)
        groups, subj = self.people[name]
        idx = np.searchsorted(groups, subj[keep])
        out = {}
        for k, fn in (("brier", FMM.brier_rows), ("rps", FMM.rps_rows), ("nll", FMM.nll_rows)):
            out[k] = np.bincount(idx, weights=fn(P[keep], y[keep]), minlength=groups.size)
        out["n"] = np.bincount(idx, minlength=groups.size).astype(float)
        return out


class Cells:
    """Point values and bootstrap draws of every per-cohort metric of a task for one (cohort, cell key)."""

    def __init__(self, ev, task):
        self.ev, self.task, self.cache = ev, task, {}
        self.fns = FMM.cell_metric_fns(task)
        self.prim = FMM.PRIMARY_F1[task]

    def get(self, name, key, hard_rows, P_rows=None):
        ck = (name, key)
        if ck in self.cache:
            return self.cache[ck]
        ev = self.ev
        cp = ev.conf_people(name, hard_rows)
        pc = cp.sum(axis=0)
        D = M.draws_conf(ev.counts[name], cp)
        point = {m: float(fn(pc)) for m, fn in self.fns.items()}
        draws = {m: np.asarray(fn(D), dtype=float) for m, fn in self.fns.items()}
        pw = ev.conf_people(name, hard_rows, "people")
        prim = self.fns[self.prim]
        point["people_weighted_primary_f1"] = float(prim(pw.sum(axis=0)))
        draws["people_weighted_primary_f1"] = np.asarray(prim(M.draws_conf(ev.counts[name], pw)), dtype=float)
        if name == "BMCLab":
            oc = ev.conf_people(name, hard_rows, "occasion")
            point["occasion_weighted_primary_f1"] = float(prim(oc.sum(axis=0)))
            draws["occasion_weighted_primary_f1"] = np.asarray(prim(M.draws_conf(ev.counts[name], oc)), dtype=float)
        if P_rows is not None:
            ls = ev.loss_people(name, P_rows, self.task)
            cnt = ev.counts[name].astype(float)
            den_d = cnt @ ls["n"]
            for k in ("brier", "rps", "nll"):
                point[k] = float(ls[k].sum() / ls["n"].sum())
                draws[k] = (cnt @ ls[k]) / den_d
        if self.task == "T4":
            c3 = pc.sum(axis=-1)[3] > 0
            point["grade3_tp"] = float(pc[3, 3]) if c3 else float("nan")
            point["false_grade3_share_g3free"] = float(pc[:, 3].sum() / pc.sum()) if not c3 else float("nan")
        conf_int = np.rint(pc).astype(int).tolist()
        out = {"point": point, "draws": draws, "confusion": conf_int}
        self.cache[ck] = out
        return out


def arm_block(task, names, cells, required):
    """Equal-cohort (and eligible-cohort) points and draws of an arm from its four selected cells."""
    keys = [k for k in cells[0]["draws"] if all(k in c["draws"] for c in cells)]
    per_p = {m: np.array([c["point"][m] for c in cells]) for m in keys}
    per_d = {m: np.column_stack([c["draws"][m] for c in cells]) for m in keys}
    lin = {m: v for m, v in per_p.items() if m not in ("people_weighted_primary_f1",)}
    pts = FMM.cross_cohort(task, {m: per_p[m] for m in keys if m in FMM.cell_metric_fns(task) or
                                  m in ("brier", "rps", "nll")}, required)
    drs = FMM.cross_cohort(task, {m: per_d[m] for m in keys if m in FMM.cell_metric_fns(task) or
                                  m in ("brier", "rps", "nll")}, required)
    pts["people_weighted_primary_f1"] = float(np.mean(per_p["people_weighted_primary_f1"]))
    drs["people_weighted_primary_f1"] = per_d["people_weighted_primary_f1"].mean(axis=1)
    del lin
    return pts, drs, per_p, per_d


def summ(point, draws, levels=(0.95,)):
    return M.summary(float(point) if np.isfinite(point) else float("nan"), draws, levels)


def contrast(pa, da, pb, db, metric, levels=(0.95,)):
    s = FMM.sign(metric)
    return summ(s * (pa - pb), s * (da - db), levels)


def one_sided_lower(point, draws, alpha):
    d = np.asarray(draws, dtype=float)
    lo = M.pct(d, 100.0 * alpha)
    return {"point": float(point) if np.isfinite(point) else None, "lower": lo,
            "n_undefined_draws": int((~np.isfinite(d)).sum())}


def t3_anchor_parity(ev, cells, a0_hard, fb_res, fb_fit_a0_sel, p1, a0_cfg, names):
    fb = fb_res["arms"]["A0_P1_REPLAY"]
    out = {"selected_ok_benchmark": {}, "selected_ok_p1": {}, "metric_points_ok": {}, "ci95_ok": {},
           "confusions_ok_benchmark": {}, "p1_points_ok": {}, "p1_confusions_ok": {}}
    confs = {n: ev.conf_people(n, a0_hard[n]) for n in names}
    for n in names:
        out["selected_ok_benchmark"][n] = a0_cfg[n] == fb_fit_a0_sel[n]
        out["selected_ok_p1"][n] = a0_cfg[n] == p1["selected_configs"]["S"][n]["all"]
    for key in FB_KEYS:
        if key not in fb:
            continue
        fn = M.METRICS[key]
        point = np.array([float(fn(confs[n].sum(axis=0))) for n in names])
        ok = all(abs(point[c] - fb[key]["per_cohort"][n]["point"]) <= PARITY_TOL for c, n in enumerate(names))
        ok &= abs(point.mean() - fb[key]["M_equal_cohort"]["point"]) <= PARITY_TOL
        out["metric_points_ok"][key] = bool(ok)
        if key in ("official_f1_012", "legacy_p1_macro_f1_rows012"):
            draws = np.column_stack([fn(M.draws_conf(ev.counts[n], confs[n])) for n in names])
            ok_ci = all(np.allclose(M.summary(point[c], draws[:, c])["ci95"], fb[key]["per_cohort"][n]["ci95"],
                                    rtol=0, atol=PARITY_TOL) for c, n in enumerate(names))
            ok_ci &= bool(np.allclose(M.summary(point.mean(), draws.mean(axis=1))["ci95"],
                                      fb[key]["M_equal_cohort"]["ci95"], rtol=0, atol=PARITY_TOL))
            out["ci95_ok"][key] = bool(ok_ci)
    for key, base in (("people_weighted_official_f1_012", "official_f1_012"),
                      ("people_weighted_filtered_f1_012", "filtered_f1_012")):
        if key not in fb:
            continue
        fn = M.METRICS[base]
        pw = {n: ev.conf_people(n, a0_hard[n], "people") for n in names}
        point = np.array([float(fn(pw[n].sum(axis=0))) for n in names])
        out["metric_points_ok"][key] = bool(
            all(abs(point[c] - fb[key]["per_cohort"][n]["point"]) <= PARITY_TOL for c, n in enumerate(names))
            and abs(point.mean() - fb[key]["M_equal_cohort"]["point"]) <= PARITY_TOL)
    if isinstance(fb.get("bmclab_occasion_weighted_official_f1_012"), dict):
        bm = "BMCLab"
        oc = ev.conf_people(bm, a0_hard[bm], "occasion")
        p = float(M.official_f1_012(oc.sum(axis=0)))
        d = M.official_f1_012(M.draws_conf(ev.counts[bm], oc))
        s_ = M.summary(p, d)
        ref = fb["bmclab_occasion_weighted_official_f1_012"]
        out["metric_points_ok"]["bmclab_occasion_weighted_official_f1_012"] = bool(
            abs(s_["point"] - ref["point"]) <= PARITY_TOL and np.allclose(s_["ci95"], ref["ci95"], rtol=0,
                                                                        atol=PARITY_TOL))
    gd = fb_res["grade_detail"]["A0_P1_REPLAY"]
    for n in names:
        pub = gd[n]["confusion_true_by_predicted_0to3"]
        if isinstance(pub, list):
            out["confusions_ok_benchmark"][n] = confs[n].sum(axis=0).astype(int).tolist() == pub
    s_strong = p1["confusions_by_cohort"]["S_strong"]
    per_cfg = p1["per_config_macro_f1_exploratory"]["S"]
    for n in names:
        c = confs[n].sum(axis=0)
        out["p1_confusions_ok"][n] = c[:3, :3].astype(int).tolist() == s_strong[n] and bool(np.all(c[:, 3] == 0))
        out["p1_points_ok"][n] = abs(float(M.legacy_p1_macro_f1(c)) - per_cfg[a0_cfg[n]]["per_cohort"][n]) \
            <= ROUNDED6_TOL
    m_leg = float(np.mean([M.legacy_p1_macro_f1(confs[n].sum(axis=0)) for n in names]))
    out["p1_M_ok"] = abs(m_leg - p1["arms_inductive_strong"]["S"]["macro_f1"]["M"]["point"]) <= ROUNDED6_TOL
    out["ok"] = bool(all(out["selected_ok_benchmark"].values()) and all(out["selected_ok_p1"].values())
                     and all(out["metric_points_ok"].values()) and all(out["ci95_ok"].values())
                     and all(out["confusions_ok_benchmark"].values())
                     and all(out["p1_confusions_ok"].values()) and all(out["p1_points_ok"].values())
                     and out["p1_M_ok"] and len(out["metric_points_ok"]) >= len(FB_KEYS))
    return out


def t4_anchor_parity(ev, a1_hard, fb_res, fb_fit_a1_sel, a1_cfg, names):
    fb = fb_res["arms"]["A1_G3IN_OFFICIAL"]
    out = {"selected_ok": {}, "metric_points_ok": {}, "confusions_ok": {}, "ci95_ok": {}}
    for n in names:
        out["selected_ok"][n] = a1_cfg[n] == fb_fit_a1_sel[n]
    confs = {n: ev.conf_people(n, a1_hard[n]) for n in names}
    for key in FB_KEYS:
        fn = M.METRICS[key]
        point = np.array([float(fn(confs[n].sum(axis=0))) for n in names])
        ok = all(abs(point[c] - fb[key]["per_cohort"][n]["point"]) <= PARITY_TOL for c, n in enumerate(names))
        ok &= abs(point.mean() - fb[key]["M_equal_cohort"]["point"]) <= PARITY_TOL
        out["metric_points_ok"][key] = bool(ok)
        if key == "official_f1_012":
            draws = np.column_stack([fn(M.draws_conf(ev.counts[n], confs[n])) for n in names])
            ok_ci = all(np.allclose(M.summary(point[c], draws[:, c])["ci95"], fb[key]["per_cohort"][n]["ci95"],
                                    rtol=0, atol=PARITY_TOL) for c, n in enumerate(names))
            ok_ci &= bool(np.allclose(M.summary(point.mean(), draws.mean(axis=1))["ci95"],
                                      fb[key]["M_equal_cohort"]["ci95"], rtol=0, atol=PARITY_TOL))
            out["ci95_ok"][key] = bool(ok_ci)
    pw = {n: ev.conf_people(n, a1_hard[n], "people") for n in names}
    point = np.array([float(M.official_f1_012(pw[n].sum(axis=0))) for n in names])
    draws = np.column_stack([M.official_f1_012(M.draws_conf(ev.counts[n], pw[n])) for n in names])
    ref = fb["people_weighted_official_f1_012"]
    out["metric_points_ok"]["people_weighted_official_f1_012"] = bool(
        all(abs(point[c] - ref["per_cohort"][n]["point"]) <= PARITY_TOL for c, n in enumerate(names))
        and abs(point.mean() - ref["M_equal_cohort"]["point"]) <= PARITY_TOL)
    out["ci95_ok"]["people_weighted_official_f1_012"] = bool(np.allclose(
        M.summary(point.mean(), draws.mean(axis=1))["ci95"], ref["M_equal_cohort"]["ci95"], rtol=0, atol=PARITY_TOL))
    if isinstance(fb.get("bmclab_occasion_weighted_official_f1_012"), dict):
        bm = "BMCLab"
        oc = ev.conf_people(bm, a1_hard[bm], "occasion")
        s_ = M.summary(float(M.official_f1_012(oc.sum(axis=0))), M.official_f1_012(M.draws_conf(ev.counts[bm], oc)))
        r2 = fb["bmclab_occasion_weighted_official_f1_012"]
        out["metric_points_ok"]["bmclab_occasion_weighted_official_f1_012"] = bool(
            abs(s_["point"] - r2["point"]) <= PARITY_TOL and np.allclose(s_["ci95"], r2["ci95"], rtol=0,
                                                                       atol=PARITY_TOL))
    gd = fb_res["grade_detail"]["A1_G3IN_OFFICIAL"]
    for n in names:
        pub = gd[n]["confusion_true_by_predicted_0to3"]
        if isinstance(pub, list):
            out["confusions_ok"][n] = confs[n].sum(axis=0).astype(int).tolist() == pub
    out["ok"] = bool(all(out["selected_ok"].values()) and all(out["metric_points_ok"].values())
                     and all(out["confusions_ok"].values()) and all(out["ci95_ok"].values()))
    return out


def search1_parity(ev, s1_hard, s1_sel, s1, names):
    """Replayed search I arms against the caller's own search I result: selections, three F1 conventions (points and
    95% intervals, per cohort and equal-cohort mean) and the three family contrasts, each within PARITY_TOL."""
    out = {"selected_ok": {}, "values_ok": {}, "family_ok": {}}
    for n in names:
        out["selected_ok"][n] = s1_sel[n] == {arm: by[n] for arm, by in s1["selected_recipe"].items()}

    def same(got, ref):
        return bool(abs(got["point"] - ref["point"]) <= PARITY_TOL and all(
            np.allclose(got[k], ref[k], rtol=0, atol=PARITY_TOL) for k in got if k.startswith("ci")))
    stats = {}
    for arm in s1_hard:
        confs = {n: ev.conf_people(n, s1_hard[arm][n]) for n in names}
        for m, fn in FO_CONF.items():
            ref = s1["arms"][arm][m]
            point = np.array([float(fn(confs[n].sum(axis=0))) for n in names])
            draws = np.column_stack([fn(M.draws_conf(ev.counts[n], confs[n])) for n in names])
            stats[(arm, m)] = (point, draws)
            ok = all(same(M.summary(point[c], draws[:, c]), ref["per_cohort"][n]) for c, n in enumerate(names))
            out["values_ok"][f"{arm}:{m}"] = bool(ok and same(M.summary(point.mean(), draws.mean(axis=1)),
                                                              ref["M_equal_cohort"]))
    fam = s1["contrasts"]["family"]
    for name, a, b in SEARCH1_FAMILY:
        pa, da = stats[(a, "union_macro_f1")]
        pb, db = stats[(b, "union_macro_f1")]
        got = M.summary((pa - pb).mean(), (da - db).mean(axis=1), (0.95, fam["family_interval_level"]))
        out["family_ok"][name] = same(got, fam[name]["M_equal_cohort"])
    out["ok"] = bool(all(out["selected_ok"].values()) and all(out["values_ok"].values())
                     and all(out["family_ok"].values()))
    return out


def decide_objective(task, o, prim, guards, o6comp, cc, g3_tp_ok):
    metric = FMM.OBJECTIVE_METRIC[task][o]
    a, c = prim["vs_anchor"], prim["vs_control"]
    pt = a["point"]
    gain_point = pt is not None and pt >= MARGIN[metric] - 1e-12
    robust = a.get("family") is not None and a["family"][0] > 0
    guard_ok = all(g["lower"] is not None and g["lower"] >= -NONINF[task][m] - 1e-12 for m, g in guards.items())
    guard_ok = bool(guard_ok and g3_tp_ok)
    ctrl_ok = bool(c["point"] is not None and c["point"] > 0 and c.get("family") is not None and c["family"][0] > 0)
    joint = None
    if o == "O6":
        joint = bool(guard_ok and any(
            v["point"] is not None and v["point"] >= MARGIN[m] - 1e-12 and v.get("family") is not None
            and v["family"][0] > 0 for m, v in o6comp.items()))
    if pt is None:
        verdict = "BLOCKED"
    elif gain_point and robust:
        if o == "O6":
            verdict = "ROBUST_WITHIN_REVIEWED_COHORTS" if joint else "METRIC_TRADEOFF"
        else:
            verdict = "ROBUST_WITHIN_REVIEWED_COHORTS" if guard_ok else "METRIC_TRADEOFF"
    elif pt > 0:
        verdict = "DIRECTIONAL_NOT_ROBUST"
    else:
        verdict = "NO_SUBSTANTIVE_GAIN"
    attribution = "NOT_APPLICABLE"
    if verdict in ("ROBUST_WITHIN_REVIEWED_COHORTS", "METRIC_TRADEOFF"):
        attribution = ("NEW_METHOD_BEYOND_OBJECTIVE_RETUNING" if ctrl_ok else
                       "NOT_SEPARATED_FROM_OBJECTIVE_RETUNING")
    out = {"verdict": verdict, "attribution": attribution, "intended_metric": metric,
           "margin": MARGIN[metric], "point_meets_margin": bool(gain_point), "family_lower_gt_0": bool(robust),
           "guards_established": guard_ok, "control_comparison_supported": ctrl_ok, "o6_joint_clinical_gain": joint}
    if cc is not None:
        cp = cc["point"]
        if cp is None or cc.get("family") is None:
            out["vs_search1"] = "BLOCKED"
        elif cp >= MARGIN[metric] - 1e-12 and cc["family"][0] > 0:
            out["vs_search1"] = "INCREMENT_OVER_SEARCH1_ROBUST"
        elif cp > 0:
            out["vs_search1"] = "DIRECTIONAL_OVER_SEARCH1_NOT_ROBUST"
        else:
            out["vs_search1"] = "NO_INCREMENT_OVER_SEARCH1"
    return out


def required_grades(ev, names, task):
    out = []
    for g in FMM.GRADES[task]:
        if any((ev.y[n] == g).any() for n in names):
            out.append(g)
    return out


def score(t, sealed, pub, names, n_boot, seed, small_cell=5):
    ev = Evaluator(t, names, n_boot, seed)
    res = {"status": "SCORED", "parity": {}, "tasks": {}, "families": {}}
    blocks, cellmaps, sel_maps = {}, {}, {}
    for task in ("T3", "T4"):
        S = sealed[task]
        pos = {rid: i for i, rid in enumerate(S["ids"])}
        anc_rid = {n: S["folds"][ci]["selection"]["ANCHOR"] for ci, n in enumerate(names)}
        anc_hard = {n: S["folds"][ci]["H"][pos[anc_rid[n]]] for ci, n in enumerate(names)}
        anc_cfg = {n: R.BY_ID[anc_rid[n]]["generator"].split(":")[1] for n in names}
        if task == "T3":
            par = t3_anchor_parity(ev, None, anc_hard, pub["benchmark"],
                                   pub["benchmark"]["fit"]["selected_candidate"]["A0_P1_REPLAY"], pub["p1"], anc_cfg,
                                   names)
        else:
            par = t4_anchor_parity(ev, anc_hard, pub["benchmark"],
                                   pub["benchmark"]["fit"]["selected_candidate"]["A1_G3IN_OFFICIAL"], anc_cfg, names)
        res["parity"][task] = par
    C = sealed["S1"]
    cpos = {rid: i for i, rid in enumerate(C["ids"])}
    cc_hard = {arm: {n: C["folds"][ci]["H"][cpos[C["folds"][ci]["selection"][arm]]] for ci, n in enumerate(names)}
               for arm in pub["search1"]["arms"]}
    cc_sel = {n: C["folds"][ci]["selection"] for ci, n in enumerate(names)}
    res["parity"]["S1"] = search1_parity(ev, cc_hard, cc_sel, pub["search1"], names)
    for task in ("T3", "T4"):
        if not res["parity"][task]["ok"]:
            res["tasks"][task] = {"status": "PARITY_FAIL_NO_NEW_NUMBER"}
            continue
        S = sealed[task]
        pos = {rid: i for i, rid in enumerate(S["ids"])}
        req = required_grades(ev, names, task)
        cells = Cells(ev, task)
        arms = list(S["folds"][0]["selection"])
        sel = {arm: {n: S["folds"][ci]["selection"][arm] for ci, n in enumerate(names)} for arm in arms}
        if task == "T4" and res["parity"]["S1"]["ok"]:
            sel["S1"] = {n: "S1:" + cc_sel[n]["PRIMARY"] for n in names}
        arm_pts, arm_drs, arm_pc = {}, {}, {}
        for arm, by in sel.items():
            cl = []
            for ci, n in enumerate(names):
                rid = by[n]
                if rid.startswith("S1:"):
                    j = cpos[rid[3:]]
                    cl.append(cells.get(n, rid, C["folds"][ci]["H"][j], C["folds"][ci]["P"][j]))
                else:
                    cl.append(cells.get(n, rid, S["folds"][ci]["H"][pos[rid]], S["folds"][ci]["P"][pos[rid]]))
            pts, drs, per_p, _ = arm_block(task, names, cl, req)
            arm_pts[arm], arm_drs[arm], arm_pc[arm] = pts, drs, per_p
        blocks[task] = (arm_pts, arm_drs)
        cellmaps[task] = cells
        sel_maps[task] = sel
        tres = {"status": "SCORED", "required_grades": req, "selected_recipe": sel, "arms": {}}
        for arm in sel:
            a = {}
            for m in arm_pts[arm]:
                a[m] = {"M": summ(arm_pts[arm][m], arm_drs[arm][m]),
                        "per_cohort_restricted": {n: (None if not np.isfinite(arm_pc[arm][m][ci]) else
                                                      float(arm_pc[arm][m][ci])) for ci, n in enumerate(names)}
                        if m in arm_pc[arm] else None}
            a["confusion_by_cohort_restricted"] = {n: cells.get(n, sel[arm][n], None)["confusion"] for n in names}
            cb = cells.get("BMCLab", sel[arm]["BMCLab"], None) if "BMCLab" in names else None
            if cb is not None and "occasion_weighted_primary_f1" in cb["point"]:
                a["bmclab_occasion_weighted_primary_f1"] = summ(cb["point"]["occasion_weighted_primary_f1"],
                                                                cb["draws"]["occasion_weighted_primary_f1"])
            if task == "T4":
                a["grade3_tp_by_cohort_restricted"] = {n: cells.get(n, sel[arm][n], None)["point"]["grade3_tp"]
                                                       for n in names}
            tres["arms"][arm] = a
        res["tasks"][task] = tres
    lv_p = 1 - ALPHA / N_PRIMARY
    lv_o6 = 1 - ALPHA / N_O6_COMPONENTS
    a_g = ALPHA / N_GUARD_CC
    lv_cc = 1 - a_g
    fam_p, fam_g, fam_o6, sec = {}, {}, {}, {}
    for task in ("T3", "T4"):
        if task not in blocks:
            continue
        pts, drs = blocks[task]
        for o in R.PRIMARY_OBJECTIVES:
            m = FMM.OBJECTIVE_METRIC[task][o]
            full, ctrl = f"FULL_{o}", f"CTRL_{o}"
            for ref, lab in (("ANCHOR", "vs_anchor"), (ctrl, "vs_control")):
                s_ = contrast(pts[full][m], drs[full][m], pts[ref][m], drs[ref][m], m, (0.95, lv_p))
                s_["family"] = s_.pop(level_key(lv_p))
                fam_p[f"{task}:{o}:{lab}"] = s_
            for gm in NONINF[task]:
                sgn = FMM.sign(gm)
                d = sgn * (drs[full][gm] - drs["ANCHOR"][gm])
                p = sgn * (pts[full][gm] - pts["ANCHOR"][gm])
                fam_g[f"{task}:{o}:guard:{gm}"] = one_sided_lower(p, d, a_g)
            if task == "T4" and "S1" in pts:
                s_ = contrast(pts[full][m], drs[full][m], pts["S1"][m], drs["S1"][m], m, (0.95, lv_cc))
                s_["family"] = s_.pop(level_key(lv_cc))
                fam_g[f"T4:{o}:vs_search1"] = s_
        for comp in O6_COMPONENTS[task]:
            s_ = contrast(pts["FULL_O6"][comp], drs["FULL_O6"][comp], pts["ANCHOR"][comp], drs["ANCHOR"][comp], comp,
                          (0.95, lv_o6))
            s_["family"] = s_.pop(level_key(lv_o6))
            fam_o6[f"{task}:{comp}"] = s_
        sm = {}
        for o in FMM.OBJECTIVE_METRIC[task]:
            m = FMM.OBJECTIVE_METRIC[task][o]
            sm[f"CTRL_{o}_vs_ANCHOR:{m}"] = contrast(pts[f"CTRL_{o}"][m], drs[f"CTRL_{o}"][m], pts["ANCHOR"][m],
                                                     drs["ANCHOR"][m], m)
            for fam in R.ABLATION_FAMILIES:
                arm = f"ABL_{fam}_{o}"
                if arm in pts:
                    sm[f"{arm}_vs_CTRL_{o}:{m}"] = contrast(pts[arm][m], drs[arm][m], pts[f"CTRL_{o}"][m],
                                                            drs[f"CTRL_{o}"][m], m)
            for mm in pts[f"FULL_{o}"]:
                if mm in pts["ANCHOR"]:
                    sm[f"FULL_{o}_vs_ANCHOR:{mm}"] = contrast(pts[f"FULL_{o}"][mm], drs[f"FULL_{o}"][mm],
                                                              pts["ANCHOR"][mm], drs["ANCHOR"][mm], mm)
            if task == "T4" and "S1" in pts:
                for mm in ("union_macro_f1", "fixed_f1_0123", "official_f1_012", "qwk", "ordinal_mae",
                           "balanced_accuracy", "worst_class_sensitivity", "utility_o6", "recall_g3", "grade3_f1"):
                    sm[f"FULL_{o}_vs_SEARCH1:{mm}"] = contrast(pts[f"FULL_{o}"][mm], drs[f"FULL_{o}"][mm], pts["S1"][mm],
                                                          drs["S1"][mm], mm)
        sec[task] = sm
    res["families"] = {
        "primary": {"members": fam_p, "n": N_PRIMARY, "level": lv_p,
                    "multiplicity": "Bonferroni over 24 two-sided paired contrasts (improvement scale)"},
        "guard_and_search1": {"members": fam_g, "n": N_GUARD_CC, "one_sided_alpha_each": a_g,
                         "search1_two_sided_level": lv_cc,
                         "multiplicity": "Bonferroni over every guard bound and T4 search I contrast"},
        "o6_components": {"members": fam_o6, "n": N_O6_COMPONENTS, "level": lv_o6,
                          "multiplicity": "Bonferroni over 11 two-sided O6 component contrasts"}}
    res["secondary_95"] = sec
    dec = {}
    for task in ("T3", "T4"):
        if task not in blocks:
            dec[task] = {o: {"verdict": "BLOCKED", "reason": "TASK_ANCHOR_PARITY_FAILED"} for o in R.PRIMARY_OBJECTIVES}
            continue
        dec[task] = {}
        for o in R.PRIMARY_OBJECTIVES:
            prim = {"vs_anchor": fam_p[f"{task}:{o}:vs_anchor"], "vs_control": fam_p[f"{task}:{o}:vs_control"]}
            guards = {gm: fam_g[f"{task}:{o}:guard:{gm}"] for gm in NONINF[task]}
            o6c = {comp: fam_o6[f"{task}:{comp}"] for comp in O6_COMPONENTS[task]} if o == "O6" else {}
            g3ok = True
            if task == "T4":
                tp = res["tasks"]["T4"]["arms"][f"FULL_{o}"]["grade3_tp_by_cohort_restricted"]
                g3ok = all(v >= 1 for v in tp.values() if v is not None and np.isfinite(v))
            ccs = fam_g.get(f"T4:{o}:vs_search1") if task == "T4" else None
            if task == "T4" and ccs is None:
                ccs = {"point": None}
            dec[task][o] = decide_objective(task, o, prim, guards, o6c, ccs, g3ok)
    res["decisions"] = dec
    per = {}
    for task in ("T3", "T4"):
        if task not in blocks:
            continue
        S = sealed[task]
        pos = {rid: i for i, rid in enumerate(S["ids"])}
        fns = FMM.cell_metric_fns(task)
        prim = FMM.PRIMARY_F1[task]
        for rid in S["ids"]:
            vals = []
            for ci, n in enumerate(names):
                h = S["folds"][ci]["H"][pos[rid]][ev.rows[n]]
                if np.any(h < 0):
                    vals.append(float("nan"))
                    continue
                c = np.zeros((K, K))
                np.add.at(c, (ev.y[n], h), 1)
                vals.append(float(fns[prim](c)))
            per[f"{task}:{rid}"] = {"per_cohort": dict(zip(names, vals)), "M": float(np.mean(vals))}
    res["exploratory_per_recipe_primary_f1_restricted"] = per
    res["small_groups_restricted"] = small_groups(t, names, small_cell)
    return res


def small_groups(t, names, small_cell):
    """(cohort, grade, walks, people) for every grade held by 1..small_cell-1 people (restricted; never released)."""
    out = []
    for ci, n in enumerate(names):
        m = t["cohort"] == ci
        for g in range(K):
            sel = m & (t["label"] == g)
            people = np.unique(t["subject"][sel]).size
            if 0 < people < small_cell:
                out.append([n, g, int(sel.sum()), int(people)])
    return out
