"""One-time outer scoring of the sealed A0 and A1 predictions (pure functions).

Order: (1) the sealed A0 replay must reproduce the caller's own P1 aggregate (selected candidate, legacy macro-F1,
balanced accuracy and 3x3 confusion per cohort) or nothing else is computed; (2) every metric for both arms per
held-out cohort and as equal-cohort mean, with participant-cluster bootstrap draws shared by the arms (paired);
(3) the two-member contrast family A1 - A0 (official F1 on all rows; filtered F1 on rows of grades 0..2),
Bonferroni-adjusted. grade_detail() withholds confusions and per-class F1 for a cohort in which some grade is held by
fewer than SMALL people. The result object still holds per-cohort values and belongs in the restricted local store.
"""
from __future__ import annotations

import numpy as np

import benchmark_metrics as M

SMALL = 5
PARITY_TOL = 5.0e-7 + 1e-12
FAMILY = ("C1_official_f1_012_all_rows", "C2_filtered_f1_012_rows012")
FAMILY_LEVEL = 1 - 0.05 / len(FAMILY)


def selected_hard(fold, renorm012=False):
    p = fold["proba"][fold["selected"]]
    if renorm012:
        p = p[:, :3]
    return p.argmax(axis=1)


def parity(t, sealed, p1, names, configs):
    """A0 replay vs frozen P1 S (policy 'all'): selected candidate, legacy macro-F1 and balanced accuracy on the
    eligible 0..2 rows per cohort, the M value, and the exact 3x3 confusion per cohort."""
    out = {"per_cohort": {}, "ok": True}
    frozen = p1["arms_inductive_strong"]["S"]
    vals = []
    for ci, name in enumerate(names):
        te = t["cohort"] == ci
        y = t["label"][te]
        pred = selected_hard(sealed["A0_P1_REPLAY"][ci])
        keep = np.isin(y, (0, 1, 2))
        conf = np.zeros((3, 3), dtype=np.int64)
        np.add.at(conf, (y[keep], pred[keep]), 1)
        f1 = float(M.legacy_p1_macro_f1(conf))
        ba = float(M.balanced_accuracy(np.pad(conf, ((0, 1), (0, 1)))))
        sel = configs[sealed["A0_P1_REPLAY"][ci]["selected"]][0]
        row = {"selected_ok": sel == p1["selected_configs"]["S"][name]["all"],
               "legacy_macro_f1_ok": abs(f1 - frozen["macro_f1"]["per_cohort"][name]["point"]) <= PARITY_TOL,
               "balanced_accuracy_ok": abs(ba - frozen["balanced_accuracy"]["per_cohort"][name]["point"]) <= PARITY_TOL,
               "confusion_ok": conf.tolist() == p1["confusions_by_cohort"]["S_strong"][name],
               "selected": sel}
        out["per_cohort"][name] = row
        out["ok"] &= all(v for k, v in row.items() if k.endswith("_ok"))
        vals.append(f1)
    m = float(np.mean(vals))
    out["M_legacy_macro_f1"] = round(m, 6)
    out["M_ok"] = abs(m - frozen["macro_f1"]["M"]["point"]) <= PARITY_TOL
    out["ok"] &= out["M_ok"]
    return out


class Evaluator:
    """Per cohort: labelled rows (grades 0..3), people with >= 1 labelled row, bootstrap counts shared by all arms."""

    def __init__(self, t, names, n_boot, seed):
        self.names = list(names)
        self.n_boot = n_boot
        self.rows, self.people, self.counts, self.y = {}, {}, {}, {}
        for ci, name in enumerate(self.names):
            te = np.flatnonzero(t["cohort"] == ci)
            lab = np.isin(t["label"][te], (0, 1, 2, 3))
            self.rows[name] = lab
            self.y[name] = t["label"][te][lab].astype(int)
            subj = t["subject"][te][lab]
            self.people[name] = (np.unique(subj), subj)
            self.counts[name] = M.cluster_counts(len(self.people[name][0]), n_boot, seed + ci)
        self.med = {name: t["medication"][t["cohort"] == ci][self.rows[name]] for ci, name in enumerate(self.names)}

    def conf_people(self, name, pred_all_rows, weighting="row"):
        pred = np.asarray(pred_all_rows)[self.rows[name]]
        groups, subj = self.people[name]
        w = None
        if weighting == "people":
            w = M.people_weights(subj)
        elif weighting == "occasion":
            w = M.occasion_weights(subj, self.med[name])
        return M.confusion_by_group(self.y[name], pred, subj, groups, weight=w)

    def stats(self, confs, metric):
        fn = M.METRICS[metric]
        point = np.array([float(fn(confs[n].sum(axis=0))) for n in self.names])
        draws = np.column_stack([fn(M.draws_conf(self.counts[n], confs[n])) for n in self.names])
        return point, draws

    def block(self, point, draws, levels=(0.95,)):
        return {"per_cohort": {n: M.summary(point[c], draws[:, c], levels) for c, n in enumerate(self.names)},
                "M_equal_cohort": M.summary(point.mean(), draws.mean(axis=1), levels)}


def grade_detail(ev, conf_by_cohort, grade_people):
    """Per-grade recall (grades with >= 5 people) and, only where no true-grade row is suppressed, per-class F1 and the
    pooled confusion. Returns a JSON-safe dict."""
    out = {}
    for name in ev.names:
        c = conf_by_cohort[name].sum(axis=0)
        gp = grade_people[name]
        ok = {g: gp[g] >= SMALL for g in range(4) if gp[g] > 0}
        rec = {}
        for g, allowed in ok.items():
            row = c[g].sum()
            rec[f"grade{g}"] = (float(c[g, g] / row) if row > 0 else None) if allowed else "suppressed_lt5_people"
        entry = {"recall_by_true_grade": rec}
        if all(ok.values()):
            entry["per_class_f1"] = {f"grade{g}": float(v) for g, v in enumerate(M.per_class_f1(c)) if g in ok
                                     or c[:, g].sum() > 0}
            entry["confusion_true_by_predicted_0to3"] = c.astype(int).tolist()
        else:
            entry["per_class_f1"] = "withheld_complementary_small_cell"
            entry["confusion_true_by_predicted_0to3"] = "withheld_complementary_small_cell"
        out[name] = entry
    return out


def score(t, sealed, p1, names, configs, n_boot, seed):
    par = parity(t, sealed, p1, names, configs)
    if not par["ok"]:
        return {"status": "PARITY_FAIL", "parity": par}
    ev = Evaluator(t, names, n_boot, seed)
    res = {"status": "SCORED", "parity": par, "arms": {}, "contrasts": {}, "exploratory": {}}
    confs = {}
    for arm in sealed:
        hard = {n: selected_hard(sealed[arm][c]) for c, n in enumerate(names)}
        renorm = {n: selected_hard(sealed[arm][c], renorm012=True) for c, n in enumerate(names)}
        confs[arm] = {
            "row": {n: ev.conf_people(n, hard[n]) for n in names},
            "people": {n: ev.conf_people(n, hard[n], "people") for n in names},
            "renorm012": {n: ev.conf_people(n, renorm[n]) for n in names},
        }
        a = {m: ev.block(*ev.stats(confs[arm]["row"], m)) for m in M.METRICS}
        a["renormalized_argmax012_f1_012_rows012"] = ev.block(*ev.stats(
            {n: M.restrict_true012(confs[arm]["renorm012"][n]) for n in names}, "official_f1_012"))
        a["people_weighted_official_f1_012"] = ev.block(*ev.stats(confs[arm]["people"], "official_f1_012"))
        a["people_weighted_filtered_f1_012"] = ev.block(*ev.stats(confs[arm]["people"], "filtered_f1_012"))
        bm = names.index("BMCLab")
        med = ev.med["BMCLab"]
        if np.all(np.isin(med, ("ON", "OFF"))):
            occ = {n: (ev.conf_people(n, hard[n], "occasion") if n == "BMCLab" else confs[arm]["row"][n]) for n in names}
            p, d = ev.stats(occ, "official_f1_012")
            a["bmclab_occasion_weighted_official_f1_012"] = M.summary(p[bm], d[:, bm])
        else:
            a["bmclab_occasion_weighted_official_f1_012"] = "NOT_VALID_MEDICATION_TAG_INCOMPLETE"
        per_cfg = {}
        for i, cfg in enumerate(configs):
            cf = {n: ev.conf_people(n, sealed[arm][c]["proba"][i].argmax(axis=1)) for c, n in enumerate(names)}
            pt = np.array([float(M.official_f1_012(cf[n].sum(axis=0))) for n in names])
            per_cfg[cfg[0]] = {"per_cohort": {n: round(float(v), 6) for n, v in zip(names, pt)},
                               "M_equal_cohort": round(float(pt.mean()), 6)}
        res["exploratory"][f"{arm}_per_candidate_official_f1_012_not_used_for_selection"] = per_cfg
        res["arms"][arm] = a

    def contrast(metric, kind="row", levels=(0.95, FAMILY_LEVEL)):
        pa, da = ev.stats(confs["A1_G3IN_OFFICIAL"][kind], metric)
        pb, db = ev.stats(confs["A0_P1_REPLAY"][kind], metric)
        return ev.block(pa - pb, da - db, levels)

    res["contrasts"]["family"] = {
        "members": list(FAMILY), "multiplicity": "Bonferroni over 2 paired contrasts (two-sided)",
        "family_interval_level": FAMILY_LEVEL,
        "C1_official_f1_012_all_rows": contrast("official_f1_012"),
        "C2_filtered_f1_012_rows012": contrast("filtered_f1_012")}
    res["contrasts"]["exploratory_not_in_family"] = {
        m: contrast(m, levels=(0.95,)) for m in ("official_f1_all_labels", "balanced_accuracy", "qwk", "ordinal_mae",
                                                  "legacy_p1_macro_f1_rows012")}
    res["contrasts"]["exploratory_not_in_family"]["people_weighted_official_f1_012"] = \
        contrast("official_f1_012", "people", (0.95,))
    grade_people = {}
    for n in names:
        groups, subj = ev.people[n]
        grade_people[n] = [int(np.unique(subj[ev.y[n] == g]).size) for g in range(4)]
    res["grade_detail"] = {arm: grade_detail(ev, confs[arm]["row"], grade_people) for arm in sealed}
    return res
