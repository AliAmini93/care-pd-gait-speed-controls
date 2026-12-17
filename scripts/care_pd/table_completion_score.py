"""Scoring of completed manuscript table metrics from already-sealed predictions (pure functions, no I/O).

This module fits no model, selects no hyperparameter, and touches no held-out label during training or
thresholding. It takes already-sealed predictions and already-recorded source cutpoints from the local
benchmark, R1C, and (optionally) tuning outputs, verifies replay parity against the earlier aggregates,
and computes the additional metrics and paired differences using the exact historical draw families:

  p1_2000          2,000 participant draws, seed 20261030, grades 0-2 (p1_core.Scorer)
  r1c_500            500 participant draws, seed 20261030, grades 0-2 (p1_core.Scorer)
  sequence_50000  50,000 participant draws, seed 20261211, grades 0-2 (sequence_metrics.draw_set)
  benchmark_50000 50,000 participant draws, seed 20261205 + cohort index, grades 0-3 (fullpop_score.T4Eval)

The four draw families are never mixed. Every metric block records its own draw_family label.
Cross-cohort means give every cohort equal weight; on the four-grade benchmark evaluator, per-grade
sensitivities (S0-S3) average only the cohorts where the grade is present.
"""
from __future__ import annotations

import math
import re

import numpy as np

import benchmark_metrics as BM
import benchmark_score as BS
import extension_context as EC
import fullpop_score as FS
import gait_site_r1c as R1C
import multiobjective_metrics as MM
import p1_core as Q
import sequence_metrics as SM
import sequence_scoring as SS

SCHEMA = "table_completion_v1"
VERSION = "1.0.0"
COHORTS = ("3DGait", "BMCLab", "PD-GaM", "T-SDU-PD")

T3_KEY = {
    "LEG": "macro_f1",
    "BA": "balanced_accuracy",
    "QWK": "qwk",
    "MAE": "ordinal_mae",
    "S0": "sensitivity_grade0",
    "S1": "sensitivity_grade1",
    "S2": "sensitivity_grade2",
}
T3_METRICS = ("LEG", "BA", "QWK", "MAE", "S0", "S1", "S2")
T4_METRICS = ("OFF", "UNI", "FIX", "LEG", "BA", "QWK", "MAE", "S0", "S1", "S2", "S3")
SENS = ("S0", "S1", "S2", "S3")
BENCH_PARITY_KEY = {
    "OFF": "official_f1_012",
    "UNI": "official_f1_all_labels",
    "LEG": "legacy_p1_macro_f1_rows012",
    "BA": "balanced_accuracy",
    "QWK": "qwk",
    "MAE": "ordinal_mae",
}
TUNING_PARITY_KEY = {
    "LEG": "macro_f1",
    "BA": "balanced_accuracy",
    "QWK": "qwk",
    "MAE": "ordinal_mae",
    "S1": "sensitivity_grade1",
}
R1C_RECORDED_LEVEL = ("LEG", "BA", "MAE")
R1C_RECORDED_DELTA = ("LEG",)
CUTPOINT_GUARD = 2e-6

N_BOOT_P1 = 2000
N_BOOT_R1C = 500
SEED_P1 = 20261030
N_BOOT_SEQ = 50000
SEED_SEQ = 20261211
N_BOOT_BENCH = 50000
SEED_BENCH = 20261205

TOL = {
    "p0": 5.01e-7,
    "p1": 5.01e-7,
    "r1c": 1.1e-6,
    "benchmark": 1e-9,
    "tuning": 5.01e-6,
}

LEVELS = {
    "97.5000": 97.5,
    "99.0000": 99.0,
    "98.3333": 100.0 * (1.0 - 0.05 / 3.0),
    "99.1667": 100.0 * (1.0 - 0.05 / 6.0),
    "99.3750": 99.375,
    "99.7917": 100.0 * (1.0 - 0.05 / 24.0),
}

TUNING_FAMILIES = ("M02", "M04", "M05a", "M05aF", "M08")
TUNING_BASE_ARMS = ("S.REF", "KS.REF", "PS.REF", "S.TUNED", "SN.REF", "PRIOR")
TUNING_FAMILY_REF_ARMS = ("E.REF", "F.REF")

POST_HOC_FAMILIES = {
    "PH_T4_SPEED_VS_A0": {
        "question": "whether fixed logistic regression or source cutpoints (trained 0-2) differ from A0 on all labelled walks",
        "multiplicity": "Bonferroni over 6 contrasts (two-sided)",
        "level_key": "99.1667",
        "divisor": 6,
        "members": [
            ["fixed_lr_t4", "a0_speed_t4", "OFF"],
            ["fixed_lr_t4", "a0_speed_t4", "UNI"],
            ["fixed_lr_t4", "a0_speed_t4", "FIX"],
            ["source_cutpoints_t4", "a0_speed_t4", "OFF"],
            ["source_cutpoints_t4", "a0_speed_t4", "UNI"],
            ["source_cutpoints_t4", "a0_speed_t4", "FIX"],
        ],
    },
    "PH_T3_SENS_COST": {
        "question": "grade-wise sensitivity contrasts for adding kinematic summaries or biomechanical descriptors to speed",
        "multiplicity": "Bonferroni over 5 contrasts (two-sided; divisor fixed at 5)",
        "level_key": "99.0000",
        "divisor": 5,
        "note": "grade-1 sensitivity of KS minus S already carried a 95% interval in tuning and is excluded; "
                "the three four-cohort S+B minus S sensitivity contrasts (S0, S1, S2) belong to the same 5-member "
                "divisor and are omitted from the summary when a cohort has fewer than 5 people in a grade",
        "members": [
            ["tuning.KS.REF", "tuning.S.REF", "S0"],
            ["tuning.KS.REF", "tuning.S.REF", "S2"],
        ],
    },
}

SUMMARY_SPECS = {
    "level": {
        "p1_speed_t3": {"LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
        "fixed_lr_t3_p1": {"LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
        "sequence_speed_t3": {"LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
        "fixed_lr_t3_seq": {"LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
        "source_cutpoints_t3": {"LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
        "fixed_lr_t4": {"OFF": 2, "UNI": 2, "FIX": 2, "LEG": 3},
        "source_cutpoints_t4": {"OFF": 2, "UNI": 2, "FIX": 2, "LEG": 3},
        "a1_speed_t4": {"OFF": 3, "UNI": 3, "FIX": 3, "LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
    },
    "delta": {
        "fixed_lr_t3_p1": {"LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
        "fixed_lr_t3_seq": {"LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
        "source_cutpoints_t3": {"LEG": 3, "BA": 3, "QWK": 3, "MAE": 3},
    },
}


class TableCompletionError(RuntimeError):
    """Fixed, non-identifying error code for refused inputs or failed checks."""


def qwk_rows012_k4(conf):
    """Four-class QWK restricted to rows with true grade 0-2 (matches multi-objective T3 view)."""
    return BM.qwk(BM.restrict_true012(conf))


def _ba_rows012(conf):
    return BM.balanced_accuracy(BM.restrict_true012(conf))


def _mae_rows012(conf):
    return BM.ordinal_mae(BM.restrict_true012(conf))


T3_VIEW_FN = {
    "LEG": BM.legacy_p1_macro_f1,
    "BA": _ba_rows012,
    "QWK": qwk_rows012_k4,
    "MAE": _mae_rows012,
    "OFF": BM.official_f1_012,
}


def check_proba(p, n, k, label):
    """Verify a (n, k) probability array is finite, non-negative within 1e-12, and row-normalised within 1e-6."""
    raw = np.asarray(p)
    if raw.dtype.kind == "b":
        raise TableCompletionError(f"PROBA_SHAPE_OR_NONFINITE:{label}")
    arr = np.asarray(raw, dtype=float)
    if arr.shape != (n, k) or not np.isfinite(arr).all():
        raise TableCompletionError(f"PROBA_SHAPE_OR_NONFINITE:{label}")
    if n > 0 and (arr.min() < -1e-12 or np.abs(arr.sum(axis=1) - 1.0).max() > 1e-6):
        raise TableCompletionError(f"PROBA_DOMAIN:{label}")
    return arr


def _one_threshold(val, default):
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TableCompletionError("CUTPOINT_TYPE")
    out = float(val)
    if not math.isfinite(out):
        raise TableCompletionError("CUTPOINT_NONFINITE")
    return out


def extract_r1c_thresholds(r1c, cohorts=COHORTS):
    """Read and validate the per-cohort [t1, t2] recorded source thresholds for arm S from an R1C aggregate."""
    try:
        per_site = r1c["D1"]["arms"]["S"]["per_site"]
    except (KeyError, TypeError):
        raise TableCompletionError("R1C_SCHEMA_MISSING_PER_SITE") from None
    out = []
    for name in cohorts:
        if not isinstance(per_site, dict) or name not in per_site:
            raise TableCompletionError(f"R1C_MISSING_COHORT:{name}")
        raw = per_site[name].get("source_thresholds") if isinstance(per_site[name], dict) else None
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            raise TableCompletionError(f"R1C_BAD_THRESHOLDS:{name}")
        lo = _one_threshold(raw[0], -np.inf)
        hi = _one_threshold(raw[1], np.inf)
        if lo > hi:
            raise TableCompletionError(f"CUTPOINT_ORDER:{name}")
        out.append((None if raw[0] is None else float(raw[0]), None if raw[1] is None else float(raw[1])))
    return out


def cutpoint_hard(proba3, t1, t2, guard=CUTPOINT_GUARD):
    """R1C rule: q = P(1) + 2*P(2); grade 0 if q < t1, 1 if t1 <= q < t2, else 2.

    None in a recorded 6-decimal R1C file denotes -inf (t1) or +inf (t2).
    Returns (hard_predictions_int, n_walks_within_guard_of_finite_threshold).
    """
    p = np.asarray(proba3, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise TableCompletionError("CUTPOINT_INPUT")
    lo = _one_threshold(t1, -np.inf)
    hi = _one_threshold(t2, np.inf)
    if lo > hi:
        raise TableCompletionError("CUTPOINT_ORDER")
    q = R1C.ordinal_q(p)
    if not np.isfinite(q).all():
        raise TableCompletionError("CUTPOINT_NONFINITE_Q")
    near = int(sum((np.abs(q - thr) <= guard).sum() for thr in (lo, hi) if np.isfinite(thr)))
    return R1C.threshold_pred(q, lo, hi).astype(int), near


def block(point, draws, pc=None, levels=False, draw_family=None, cohorts=COHORTS):
    """Point estimate, 95% percentile CI, undefined-draw count, optional simultaneous CIs and per-cohort points."""
    d = np.asarray(draws, dtype=float)
    pt = float(point) if np.isfinite(point) else None
    out = {
        "point": pt,
        "ci95": FS.pct(d, 2.5, 97.5),
        "n_undefined_draws": int((~np.isfinite(d)).sum()),
    }
    if draw_family is not None:
        out["draw_family"] = draw_family
    if levels:
        out["ci_levels"] = {k: FS.pct(d, (100.0 - v) / 2.0, 100.0 - (100.0 - v) / 2.0) for k, v in LEVELS.items()}
    if pc is not None:
        out["per_cohort"] = {c: (float(v) if np.isfinite(v) else None) for c, v in zip(cohorts, pc)}
    return out


def t3_level(st, draw_family=None, cohorts=COHORTS):
    """Equal-cohort means over T3 (grades 0-2); NaN propagates across cohorts."""
    out = {}
    for short, key in T3_KEY.items():
        p, d = st[key]
        out[short] = block(p.mean(), d.mean(axis=1), p, levels=False, draw_family=draw_family, cohorts=cohorts)
    return out


def t3_delta(sa, sb, draw_family=None, cohorts=COHORTS):
    """Paired raw difference a - b over T3 (for MAE, a negative difference favours a)."""
    out = {}
    for short, key in T3_KEY.items():
        (pa, da), (pb, db) = sa[key], sb[key]
        out[short] = block(
            pa.mean() - pb.mean(),
            da.mean(axis=1) - db.mean(axis=1),
            pa - pb,
            levels=True,
            draw_family=draw_family,
            cohorts=cohorts,
        )
    return out


def t4_stats_view(ev4, hard_by_cohort, view="T4"):
    """{metric: (per-cohort points (4,), draws (n_boot, 4))}. view='T4' uses fullpop_score.T4Eval.stats directly."""
    if view == "T4":
        return ev4.stats(hard_by_cohort)
    if view != "T3":
        raise TableCompletionError(f"UNKNOWN_VIEW:{view}")
    confs = ev4.confs(hard_by_cohort)
    out = {m: (np.empty(4), np.empty((ev4.n_boot, 4))) for m in list(T3_VIEW_FN) + list(SENS)}
    for c in range(4):
        tot = confs[c].sum(axis=0)
        dr = BM.draws_conf(ev4.counts[c], confs[c])
        for m, fn in T3_VIEW_FN.items():
            out[m][0][c], out[m][1][:, c] = float(fn(tot)), fn(dr)
        rp, rd = MM.recall(tot), MM.recall(dr)
        for g in range(4):
            out[f"S{g}"][0][c], out[f"S{g}"][1][:, c] = rp[g], rd[:, g]
    return out


def t4_level(st, draw_family=None, cohorts=COHORTS):
    """Equal-cohort means over T4; per-grade sensitivities average only cohorts containing the grade."""
    return {
        m: block(FS.agg(m, p), FS.agg(m, d), p, levels=False, draw_family=draw_family, cohorts=cohorts)
        for m, (p, d) in st.items()
    }


def t4_delta(sa, sb, draw_family=None, cohorts=COHORTS):
    """Paired raw difference a - b over T4 (for MAE, a negative difference favours a)."""
    return {
        m: block(
            FS.agg(m, sa[m][0]) - FS.agg(m, sb[m][0]),
            FS.agg(m, sa[m][1]) - FS.agg(m, sb[m][1]),
            sa[m][0] - sb[m][0],
            levels=True,
            draw_family=draw_family,
            cohorts=cohorts,
        )
        for m in sa
        if m in sb
    }


def negate_block(blk):
    """Negate a metric block (for comparing a - b against a stored b - a contrast)."""
    pt = None if blk["point"] is None else -float(blk["point"])
    ci = None if blk["ci95"] is None else [-float(blk["ci95"][1]), -float(blk["ci95"][0])]
    out = {"point": pt, "ci95": ci, "n_undefined_draws": blk.get("n_undefined_draws", 0)}
    if "per_cohort" in blk and blk["per_cohort"] is not None:
        out["per_cohort"] = {k: (None if v is None else -float(v)) for k, v in blk["per_cohort"].items()}
    return out


def as_block(node):
    """Uniform view {'point', 'ci95', 'per_cohort'} of an upstream P0/P1/R1C/benchmark/tuning metric node."""
    if not isinstance(node, dict):
        raise TableCompletionError("HIST_LAYOUT")
    m = node.get("M", node.get("M_equal_cohort")) if "point" not in node else node
    if m is None:
        raise TableCompletionError("HIST_LAYOUT")
    if isinstance(m, (int, float)) and not isinstance(m, bool):
        pt, ci = m, None
    elif isinstance(m, dict):
        pt, ci = m.get("point"), m.get("ci95")
    else:
        raise TableCompletionError("HIST_LAYOUT")
    pc = node.get("per_cohort") or node.get("per_cohort_restricted")
    if isinstance(pc, dict):
        pc = {c: (v.get("point") if isinstance(v, dict) else v) for c, v in pc.items()}
    return {"point": pt, "ci95": ci, "per_cohort": pc}


def compare_block(new, old, tol, per_cohort=True):
    """Largest absolute deviation over every part the upstream record holds; None on one side only fails."""
    dev, n = 0.0, 0

    def one(a, b):
        nonlocal dev, n
        if a is None and b is None:
            return
        n += 1
        dev = max(dev, np.inf if a is None or b is None else abs(float(a) - float(b)))

    one(new["point"], old["point"])
    if old["ci95"] is not None:
        if not isinstance(old["ci95"], (list, tuple)) or len(old["ci95"]) != 2:
            raise TableCompletionError("HIST_LAYOUT")
        for a, b in zip(new["ci95"] or [None, None], old["ci95"]):
            one(a, b)
    if per_cohort and old["per_cohort"] and "per_cohort" in new:
        for c, v in old["per_cohort"].items():
            one(new["per_cohort"].get(c), v)
    return {"ok": bool(n > 0 and dev <= tol), "max_abs_dev": float(dev) if np.isfinite(dev) else None, "n_numbers": n}


def format_fixed(x, dp, signed=False):
    """Format a float with fixed decimal places (round-half-to-even), stripping the sign from formatted zero."""
    if x is None or not math.isfinite(float(x)):
        return None
    s = f"{float(x):+.{dp}f}" if signed else f"{float(x):.{dp}f}"
    return re.sub(r"^[+-](0\.0+)$", r"\1", s)


def _scatter_t3(hard_by_cohort, cohort, n_table, rows3):
    full = np.full(n_table, -1, dtype=int)
    for c in range(4):
        full[np.flatnonzero(cohort == c)] = hard_by_cohort[c]
    out = full[rows3]
    if (out < 0).any():
        raise TableCompletionError("T3_SCATTER_INCOMPLETE")
    return out


def _per_cohort_t3(h3, c3):
    arr = np.asarray(h3, dtype=int)
    return [arr[c3 == c] for c in range(4)]


def score_all(
    t,
    rows3,
    a0_folds,
    a1_folds,
    thresholds,
    *,
    counts_seq=None,
    seq_fp=None,
    n_boot_p1=N_BOOT_P1,
    n_boot_r1c=N_BOOT_R1C,
    n_boot_bench=N_BOOT_BENCH,
    seed_bench=SEED_BENCH,
    tuning_arms=None,
    cohorts=COHORTS,
):
    """Score fixed predictions across the four strictly separated historical draw families.

    Returns (result_dict, hard_t3, hard_t4) where hard_t3/hard_t4 are in-memory integer arrays for parity checks.
    """
    label = np.asarray(t["label"], dtype=int)
    cohort = np.asarray(t["cohort"], dtype=int)
    subject = np.asarray(t["subject"])
    rows3 = np.asarray(rows3, dtype=int)
    if len(a0_folds) != 4 or len(a1_folds) != 4 or len(thresholds) != 4:
        raise TableCompletionError("COHORT_COUNT")
    if not np.array_equal(rows3, np.flatnonzero(np.isin(label, (0, 1, 2)))):
        raise TableCompletionError("T3_ROWS_MISMATCH")

    n_coh = [int((cohort == c).sum()) for c in range(4)]
    p0_sel, p0_lr, p1_sel = [], [], []
    for c in range(4):
        pr0 = np.asarray(a0_folds[c]["proba"], dtype=float)
        sel0 = int(a0_folds[c]["selected"])
        if pr0.ndim != 3 or pr0.shape[0] < 1 or not (0 <= sel0 < pr0.shape[0]):
            raise TableCompletionError(f"A0_FOLD_SHAPE:{c}")
        p0_sel.append(check_proba(pr0[sel0], n_coh[c], 3, f"A0_sel_{c}"))
        p0_lr.append(check_proba(pr0[0], n_coh[c], 3, f"A0_LR_C1_{c}"))

        pr1 = np.asarray(a1_folds[c]["proba"], dtype=float)
        sel1 = int(a1_folds[c]["selected"])
        if pr1.ndim != 3 or pr1.shape[0] < 1 or not (0 <= sel1 < pr1.shape[0]):
            raise TableCompletionError(f"A1_FOLD_SHAPE:{c}")
        p1_sel.append(check_proba(pr1[sel1], n_coh[c], 4, f"A1_sel_{c}"))

    cut_hard, near_by_cohort = [], {}
    for c in range(4):
        h_cut, near = cutpoint_hard(p0_sel[c], thresholds[c][0], thresholds[c][1])
        cut_hard.append(h_cut)
        near_by_cohort[cohorts[c]] = int(near)

    hard_t4 = {
        "a0_speed_t4": [p.argmax(axis=1).astype(int) for p in p0_sel],
        "fixed_lr_t4": [p.argmax(axis=1).astype(int) for p in p0_lr],
        "source_cutpoints_t4": cut_hard,
        "a1_speed_t4": [p.argmax(axis=1).astype(int) for p in p1_sel],
    }

    t3_trained_g3 = 0
    for key in ("a0_speed_t4", "fixed_lr_t4", "source_cutpoints_t4"):
        for c in range(4):
            lab_c = np.isin(label[cohort == c], (0, 1, 2, 3))
            t3_trained_g3 += int((hard_t4[key][c][lab_c] == 3).sum())
    if t3_trained_g3 != 0:
        raise TableCompletionError("T3_TRAINED_GRADE3_OUTPUT")

    n_table = label.size
    a0_3 = _scatter_t3(hard_t4["a0_speed_t4"], cohort, n_table, rows3)
    lr_3 = _scatter_t3(hard_t4["fixed_lr_t4"], cohort, n_table, rows3)
    cut_3 = _scatter_t3(hard_t4["source_cutpoints_t4"], cohort, n_table, rows3)
    hard_t3 = {"a0": a0_3, "fixed_lr": lr_3, "source_cutpoints": cut_3}

    y3, c3, s3 = label[rows3], cohort[rows3], subject[rows3]
    level, delta = {}, {}

    # 1. Legacy P1 (2,000 draws) and R1C (500 draws) draw families via p1_core.Scorer (seed 20261030).
    legacy_stats = {}
    for nb, fam_name, arms in (
        (n_boot_p1, "p1_2000", {"S": a0_3, "LR": lr_3}),
        (n_boot_r1c, "r1c_500", {"S": a0_3, "CUT": cut_3}),
    ):
        sc = Q.Scorer(t, nb)
        ev = SS.Evaluator(y3, c3, s3, sc.counts, name=fam_name)
        st = {a: ev.stats(h) for a, h in arms.items()}
        for a, h in arms.items():
            frozen = sc.stats(sc.conf(_per_cohort_t3(h, c3)))
            if not (np.array_equal(frozen[0], st[a]["macro_f1"][0]) and np.array_equal(frozen[1], st[a]["macro_f1"][1])):
                raise TableCompletionError("P1_SCORER_PATH")
        legacy_stats[fam_name] = st

    s2k = legacy_stats["p1_2000"]
    s500 = legacy_stats["r1c_500"]
    level["p1_speed_t3"] = t3_level(s2k["S"], draw_family="p1_2000", cohorts=cohorts)
    level["fixed_lr_t3_p1"] = t3_level(s2k["LR"], draw_family="p1_2000", cohorts=cohorts)
    delta["fixed_lr_t3_p1"] = t3_delta(s2k["LR"], s2k["S"], draw_family="p1_2000", cohorts=cohorts)

    # 2. Sequence 50,000-draw family (seed 20261211, SHA-256 fingerprint verified when using the production draw set).
    if counts_seq is None:
        counts_seq, seq_fp = SM.draw_set()
    ev_seq = SS.Evaluator(y3, c3, s3, counts_seq, name="sequence_50000")
    st_seq_s = ev_seq.stats(a0_3)
    st_seq_lr = ev_seq.stats(lr_3)
    st_seq_cut = ev_seq.stats(cut_3)

    level["sequence_speed_t3"] = t3_level(st_seq_s, draw_family="sequence_50000", cohorts=cohorts)
    level["fixed_lr_t3_seq"] = t3_level(st_seq_lr, draw_family="sequence_50000", cohorts=cohorts)
    delta["fixed_lr_t3_seq"] = t3_delta(st_seq_lr, st_seq_s, draw_family="sequence_50000", cohorts=cohorts)

    rec500_lvl = t3_level(s500["CUT"], draw_family="r1c_500", cohorts=cohorts)
    rec500_dlt = t3_delta(s500["CUT"], s500["S"], draw_family="r1c_500", cohorts=cohorts)
    s500_s_lvl = t3_level(s500["S"], draw_family="r1c_500", cohorts=cohorts)
    seq_cut_lvl = t3_level(st_seq_cut, draw_family="sequence_50000", cohorts=cohorts)
    seq_cut_dlt = t3_delta(st_seq_cut, st_seq_s, draw_family="sequence_50000", cohorts=cohorts)

    level["source_cutpoints_t3"] = {
        m: (rec500_lvl if m in R1C_RECORDED_LEVEL else seq_cut_lvl)[m] for m in T3_METRICS
    }
    delta["source_cutpoints_t3"] = {
        m: (rec500_dlt if m in R1C_RECORDED_DELTA else seq_cut_dlt)[m] for m in T3_METRICS
    }

    # Optional tuning R3 reference-arm deltas (adds S0 and S2 contrasts omitted by tuning_score.CON_METRICS).
    tuning_deltas = None
    if tuning_arms is not None:
        tuning_deltas = {}
        if "S.REF" not in tuning_arms or tuning_arms["S.REF"] is None:
            raise TableCompletionError("TUNING_MISSING_S_REF")
        st_t_sref = ev_seq.stats(np.asarray(tuning_arms["S.REF"], dtype=int))
        for arm_name, h_arm in sorted(tuning_arms.items()):
            if arm_name == "S.REF":
                continue
            if h_arm is None:
                tuning_deltas[f"{arm_name}_minus_S.REF"] = {"status": "INCOMPLETE_MISSING_ROWS"}
                continue
            st_arm = ev_seq.stats(np.asarray(h_arm, dtype=int))
            tuning_deltas[f"{arm_name}_minus_S.REF"] = t3_delta(
                st_arm, st_t_sref, draw_family="sequence_50000", cohorts=cohorts
            )

    # 3. Benchmark 50,000-draw family (seed 20261205 + cohort index, all labelled walks grades 0-3).
    ev4 = FS.T4Eval(label, cohort, subject, n_boot_bench, seed_bench)
    st4 = {k: t4_stats_view(ev4, hard_t4[k], view="T4") for k in hard_t4}
    st4["a0_speed_t3_bench"] = t4_stats_view(ev4, hard_t4["a0_speed_t4"], view="T3")
    for k, st in st4.items():
        level[k] = t4_level(st, draw_family="benchmark_50000", cohorts=cohorts)
    delta["fixed_lr_t4"] = t4_delta(st4["fixed_lr_t4"], st4["a0_speed_t4"], draw_family="benchmark_50000", cohorts=cohorts)
    delta["source_cutpoints_t4"] = t4_delta(
        st4["source_cutpoints_t4"], st4["a0_speed_t4"], draw_family="benchmark_50000", cohorts=cohorts
    )

    fix_id = FS.fix_identity({k: st4[k] for k in ("a0_speed_t4", "fixed_lr_t4", "source_cutpoints_t4")})
    lab4 = np.isin(label, (0, 1, 2, 3))
    draw_families = {
        "p1_2000": {
            "n_boot": int(n_boot_p1),
            "seed": int(Q.SEED),
            "generator": "p1_core.Scorer",
            "population": "T3_grades_0_to_2",
        },
        "r1c_500": {
            "n_boot": int(n_boot_r1c),
            "seed": int(Q.SEED),
            "generator": "p1_core.Scorer",
            "population": "T3_grades_0_to_2",
        },
        "sequence_50000": {
            "n_boot": int(ev_seq.n_boot),
            "seed": int(SM.SEED),
            "generator": "sequence_metrics.draw_set",
            "population": "T3_grades_0_to_2",
            "fingerprint_sha256": seq_fp,
        },
        "benchmark_50000": {
            "n_boot": int(n_boot_bench),
            "seed_base": int(seed_bench),
            "generator": "benchmark_metrics.cluster_counts(seed_base + cohort_index)",
            "population": "T4_grades_0_to_3",
        },
    }
    res = {
        "schema": SCHEMA,
        "version": VERSION,
        "classification": "RESTRICTED LOCAL - NOT CLEARED FOR PUBLICATION",
        "draw_families": draw_families,
        "post_hoc_families": POST_HOC_FAMILIES,
        "counts": {
            "T3_walks": int(rows3.size),
            "T3_people": int(np.unique(subject[rows3]).size),
            "T4_walks": int(lab4.sum()),
            "T4_people": int(np.unique(subject[lab4]).size),
        },
        "facts": {
            "r1c_recorded_thresholds": {cohorts[c]: list(thresholds[c]) for c in range(4)},
            "near_threshold_guard": CUTPOINT_GUARD,
            "near_threshold_walks_total": int(sum(near_by_cohort.values())),
            "near_threshold_walks_by_cohort": near_by_cohort,
            "t3_trained_grade3_outputs": int(t3_trained_g3),
        },
        "fix_equals_three_quarters_off": fix_id,
        "level": level,
        "delta": delta,
        "source_cutpoints_t3_by_draw_family": {
            "r1c_500": {"level": rec500_lvl, "delta_vs_p1_speed": rec500_dlt, "p1_speed_level": s500_s_lvl},
            "sequence_50000": {"level": seq_cut_lvl, "delta_vs_sequence_speed": seq_cut_dlt},
        },
    }
    if tuning_deltas is not None:
        res["tuning_deltas_t3"] = tuning_deltas
    return res, hard_t3, hard_t4


def check_parity(
    t,
    rows3,
    a0_folds,
    hard_t3,
    res,
    p0,
    p1,
    r1c,
    bench_result,
    configs,
    *,
    tuning_result=None,
    tuning_sref=None,
    seq_comp=None,
    cohorts=COHORTS,
):
    """Verify exact replay parity against upstream P0, P1, R1C, benchmark and optional tuning/sequence outputs."""
    checks = {}
    label = np.asarray(t["label"], dtype=int)
    cohort = np.asarray(t["cohort"], dtype=int)
    y3, c3 = label[rows3], cohort[rows3]

    # 1. A0 replay vs P1 via benchmark_score.parity.
    a0_par = BS.parity(t, {"A0_P1_REPLAY": a0_folds}, p1, list(cohorts), configs)
    checks["benchmark_a0_vs_p1"] = {"ok": bool(a0_par["ok"]), "detail": a0_par}

    # 2. P0 fixed LR vs p0.json and p1_strong_models.json (plus exact 3x3 confusion matrix).
    checks["p0_fixed_lr_vs_p0"] = compare_block(res["level"]["fixed_lr_t3_p1"]["LEG"], as_block(p0["arms"]["S"]), TOL["p0"])
    checks["p0_fixed_lr_vs_p1"] = compare_block(
        res["level"]["fixed_lr_t3_p1"]["LEG"], as_block(p1["arms_P0_model_fixed"]["S"]), TOL["p1"]
    )
    lr_conf_ok = {}
    for ci, name in enumerate(cohorts):
        m = c3 == ci
        conf = np.zeros((3, 3), dtype=np.int64)
        np.add.at(conf, (y3[m], hard_t3["fixed_lr"][m]), 1)
        lr_conf_ok[name] = conf.tolist() == p1["confusions_by_cohort"]["S_P0_model"][name]
    checks["p0_fixed_lr_confusion_vs_p1"] = {"ok": all(lr_conf_ok.values()), "per_cohort": lr_conf_ok}

    # 3. P1 S level (LEG, BA, MAE) and S - LR guard (negated).
    for short in ("LEG", "BA", "MAE"):
        checks[f"p1_speed_{short}_vs_p1"] = compare_block(
            res["level"]["p1_speed_t3"][short],
            as_block(p1["arms_inductive_strong"]["S"][T3_KEY[short]]),
            TOL["p1"],
        )
    checks["p1_guard_S_minus_LR_vs_p1"] = compare_block(
        negate_block(res["delta"]["fixed_lr_t3_p1"]["LEG"]),
        as_block(p1["guards"]["S_strong_minus_S_P0_model"]),
        TOL["p1"],
    )

    # 4. R1C 500-draw parity (source_threshold, argmax, source_threshold_minus_argmax).
    r1c_s = r1c["D1"]["arms"]["S"]
    r500 = res["source_cutpoints_t3_by_draw_family"]["r1c_500"]
    for short in R1C_RECORDED_LEVEL:
        checks[f"r1c_cut_{short}_vs_r1c"] = compare_block(
            r500["level"][short], as_block(r1c_s["source_threshold"][T3_KEY[short]]), TOL["r1c"]
        )
        checks[f"r1c_argmax_{short}_vs_r1c"] = compare_block(
            r500["p1_speed_level"][short], as_block(r1c_s["argmax"][T3_KEY[short]]), TOL["r1c"]
        )
    checks["r1c_cut_minus_argmax_LEG_vs_r1c"] = compare_block(
        r500["delta_vs_p1_speed"]["LEG"], as_block(r1c_s["source_threshold_minus_argmax"]), TOL["r1c"]
    )

    # 5. Benchmark A0 and A1 parity (50,000 draws, tol 1e-9).
    for row_key, arm_name in (("a0_speed_t4", "A0_P1_REPLAY"), ("a1_speed_t4", "A1_G3IN_OFFICIAL")):
        for short, bkey in BENCH_PARITY_KEY.items():
            checks[f"bench_{row_key}_{short}"] = compare_block(
                res["level"][row_key][short],
                as_block(bench_result["arms"][arm_name][bkey]),
                TOL["benchmark"],
            )

    # 6. Structural invariants: no grade 3 predicted by 0-2 trained models, FIX == 0.75 * OFF.
    checks["t3_trained_no_grade3_output"] = {"ok": res["facts"]["t3_trained_grade3_outputs"] == 0}
    checks["fix_equals_three_quarters_off"] = {
        "ok": all(res["fix_equals_three_quarters_off"].values()),
        "arms": dict(res["fix_equals_three_quarters_off"]),
    }

    # 7. Optional sequence comparator lineage check.
    if seq_comp is not None:
        n3 = int(rows3.size)
        if not isinstance(seq_comp, dict) or "S" not in seq_comp or "S_LR" not in seq_comp:
            raise TableCompletionError("SEQ_COMPARATOR_SCHEMA")
        s_arr = np.asarray(seq_comp["S"])
        lr_arr = np.asarray(seq_comp["S_LR"])
        if s_arr.shape != (n3, 3) or lr_arr.shape != (n3, 3):
            raise TableCompletionError("SEQ_COMPARATOR_SHAPE")
        s_diff = int((s_arr.argmax(axis=1) != hard_t3["a0"]).sum())
        lr_diff = int((lr_arr.argmax(axis=1) != hard_t3["fixed_lr"]).sum())
        checks["sequence_comparator_lineage"] = {
            "ok": s_diff == 0 and lr_diff == 0,
            "S_disagree_walks": s_diff,
            "S_LR_disagree_walks": lr_diff,
        }

    # 8. Optional tuning S.REF lineage and KS.REF - S.REF contrast parity.
    if tuning_sref is not None:
        ts_arr = np.asarray(tuning_sref, dtype=int)
        if ts_arr.shape != hard_t3["a0"].shape:
            raise TableCompletionError("TUNING_SREF_SHAPE")
        t_diff = int((ts_arr != hard_t3["a0"]).sum())
        checks["tuning_sref_lineage"] = {"ok": t_diff == 0, "disagree_walks": t_diff}
    if tuning_result is not None and "tuning_deltas_t3" in res:
        ks_new = res["tuning_deltas_t3"].get("KS.REF_minus_S.REF")
        base_doc = tuning_result.get("tuning_scores_R3_base.json", {}).get("body", {}).get("contrasts", {})
        if isinstance(ks_new, dict) and "LEG" in ks_new:
            if not isinstance(base_doc, dict) or "KS.REF_minus_S.REF" not in base_doc:
                checks["tuning_ks_delta_present"] = {"ok": False}
            else:
                for short, tkey in TUNING_PARITY_KEY.items():
                    checks[f"tuning_ks_delta_{short}"] = compare_block(
                        ks_new[short], as_block(base_doc["KS.REF_minus_S.REF"][tkey]), TOL["tuning"]
                    )

    return {"ok": all(v["ok"] for v in checks.values()), "checks": checks}


def _round_entry(blk, dp, signed=False):
    ci = blk["ci95"]
    return {
        "point": EC.rnd(blk["point"], dp),
        "ci95": None if ci is None else [EC.rnd(ci[0], dp), EC.rnd(ci[1], dp)],
        "point_formatted": format_fixed(blk["point"], dp, signed=signed),
        "ci95_formatted": None if ci is None else [format_fixed(ci[0], dp, signed=signed), format_fixed(ci[1], dp, signed=signed)],
        "decimals": int(dp),
        "draw_family": blk["draw_family"],
    }


def summarize(res, parity_report, provenance, restricted_sha):
    """Equal-cohort summary only (written mode 0600). Not a disclosure review.

    Per-cohort values, grade-specific sensitivities (S0-S3), all T4 metrics of A0, T4 BA/QWK/MAE of
    three-grade-trained models, T4 contrasts vs A0, and tuning sensitivity contrasts stay in the
    restricted result file.
    """
    levels = {
        row: {m: _round_entry(res["level"][row][m], dp, signed=False) for m, dp in spec.items()}
        for row, spec in SUMMARY_SPECS["level"].items()
    }
    deltas = {
        row: {m: _round_entry(res["delta"][row][m], dp, signed=True) for m, dp in spec.items()}
        for row, spec in SUMMARY_SPECS["delta"].items()
    }
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "status": "SCORED",
        "scope": "EXPLORATORY_NONCLINICAL_LOCAL_RERUN",
        "privacy_note": "Equal-cohort summary only; written owner-only (mode 0600). This file is not a disclosure "
                        "review. Per-cohort values, sensitivities (S0-S3), A0 four-grade metrics, four-grade "
                        "BA/QWK/MAE of three-grade models, four-grade deltas, and tuning sensitivity contrasts stay "
                        "in restricted/table_completion/score/result.json. Review before sharing.",
        "draw_families": res["draw_families"],
        "parity_ok": bool(parity_report["ok"]),
        "parity_checks": {k: bool(v["ok"]) for k, v in parity_report["checks"].items()},
        "near_threshold_walks_total": res["facts"]["near_threshold_walks_total"],
        "fix_equals_three_quarters_off": all(res["fix_equals_three_quarters_off"].values()),
        "tuning_deltas_included": "tuning_deltas_t3" in res,
        "tuning_delta_rows": sorted(res["tuning_deltas_t3"]) if "tuning_deltas_t3" in res else [],
        "withheld_from_summary": [
            "per_cohort_values",
            "S0_S1_S2_S3_sensitivities",
            "a0_speed_t4",
            "a0_speed_t3_bench",
            "fixed_lr_t4_BA_QWK_MAE_and_delta",
            "source_cutpoints_t4_BA_QWK_MAE_and_delta",
            "tuning_deltas_t3",
        ],
        "level": levels,
        "delta": deltas,
        "restricted_result_sha256": restricted_sha,
        "provenance": provenance,
    }
