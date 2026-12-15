"""Refits of the full-population extension. Every arm is fitted again per leave-one-cohort-out fold from the choices
recorded by your earlier analysis, compared with that analysis's stored predictions on the grade 0-2 walks (parity),
and only then are its extra-walk outputs (same fitted objects) kept. If parity fails, the arm stops and its extra
outputs are discarded unread; the other arms continue.
"""
from __future__ import annotations

import time

import numpy as np

import fullpop_fit as FT
import fullpop_scope as SC
from fullpop_data import r3_rows
from fullpop_scope import FullPopError


# ================================================================================================ parity
def parity(new, old, tol, rows_by_fold):
    """Per fold: exact equality of the hard decisions (argmax, ties to the lowest grade) and max |difference| <= tol
    on every stored entry (probabilities; raw ridge scores for MultiROCKET alone). Bitwise equality is recorded."""
    out, ok = {}, True
    for o, ev in rows_by_fold.items():
        a, b = new[ev], old[ev]
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            out[o] = {"pass": False, "reason": "SHAPE_OR_NONFINITE"}
            ok = False
            continue
        hard = bool(np.array_equal(a.argmax(axis=1), b.argmax(axis=1)))
        dmax = float(np.abs(a - b).max()) if a.size else 0.0
        f = {"pass": hard and dmax <= tol, "hard_equal": hard, "max_abs_diff": dmax,
             "bitwise": bool(np.array_equal(a, b)), "n_rows": int(ev.size)}
        out[o] = f
        ok &= f["pass"]
    return ok, out


# ================================================================================================ arms
def tab_arm(fitfn, X3, Xx, d, configs, warned, facts=None):
    """Tabular arm: per outer fold o one fit on the other cohorts' T3 rows, predictions on cohort o's T3 rows (the
    original call shape) and, in a separate call, on cohort o's extra walks. configs: recorded learner per fold."""
    import p1_core as Q
    c3, y3, cx = d.cohort3, d.y3, d.cohortx
    conf = FT.conf_by_name()
    p3, px, folds = np.full((c3.size, 3), np.nan), np.full((cx.size, 3), np.nan), {}
    for o in range(4):
        tr, ev = r3_rows(c3, o)
        ex = np.flatnonzero(cx == o)
        kw = {"facts": facts} if facts is not None else {}
        a, b = fitfn(conf[configs[o]], X3[tr], y3[tr], [X3[ev], Xx[ex]], warned, Q.SEED, **kw)
        p3[ev], px[ex] = a, b
        folds[o] = ev
    return p3, px, folds


def sequence_m08_arm(d, alpha_star, stackers, warned, progress=None):
    """MultiROCKET setting s1_L64 of the sequence analysis: alone (raw scores) and fused with speed."""
    name, seed, L = SC.SEQUENCE_SETTING
    c3, y3, cx = d.cohort3, d.y3, d.cohortx
    win3 = [d.win[L][r] for r in d.rows3]
    winx = [d.win[L][r] for r in d.extra]
    S3 = d.t["speed"][d.rows3][:, None]
    Sx = d.t["speed"][d.extra][:, None]
    out = {k: np.full((c3.size, 3), np.nan) for k in ("native_raw", "fused")}
    outx = {k: np.full((cx.size, 3), np.nan) for k in ("native_raw", "fused")}
    folds = {}
    for o in range(4):
        t0 = time.time()
        y = y3.copy()
        y[c3 == o] = -1
        ex = np.flatnonzero(cx == o)
        r = FT.sequence_m08_fold(o, c3, win3, y, S3, seed, L, alpha_star[o], stackers[o], [winx[i] for i in ex],
                                 Sx[ex], warned)
        ev = np.flatnonzero(c3 == o)
        for k in ("native_raw", "fused"):
            out[k][ev] = r[k]
            outx[k][ex] = r["x_" + k]
        folds[o] = ev
        if progress:
            progress(f"sequence {name} fold {o} {time.time() - t0:.0f}s")
    return out, outx, folds


def resolve_key(key, unit_cfg):
    """The ridge strength that a tuning record names. Records print keys rounded to four decimals; the unit fitted
    the exact values of its alpha list. Exactly one value must match."""
    hit = SC.rounded_matches(key, unit_cfg["alphas"])
    if len(hit) != 1:
        raise FullPopError("TUNING_KEY_NOT_RESOLVED")
    return hit[0]


def tuning_plan(man, rec_m08, rec_base):
    """Checked choices of the four tuning MultiROCKET arms per fold, all read from your records:
    {o: {"E.REF": (unit, alpha), "E.TUNED": (unit, alpha), "F.REF": (stacker, {v: (unit, alpha)}),
    "F.TUNED": (stacker, {v: (unit, alpha)})}}. Only the transform seed of the sequence analysis and the full
    transform output are covered; a record outside that stops."""
    units, cands = man["units"]["M08"], man["candidates"]["M08"]
    gk = man["gen_key"]["M08"]
    seeds = (man.get("seeds") or {}).get("M08") or {}
    if seeds.get("final") != [0] or not man.get("base_seeds") or int(man["base_seeds"][0]) != SC.TRANSFORM_SEED:
        raise FullPopError("TUNING_M08_SEED_OR_ARRAY_NOT_COVERED")     # the refit uses base seed index 0 only
    plan = {}
    for o in range(4):
        r, b = rec_m08[o], rec_base[o]
        if r.get("status") != "COMPLETE" or (r.get("ref") or {}).get("cand") != "REF" \
                or r.get("generator_policy") != "NESTED_LEVEL3" or not r.get("tuned") or not r.get("f_gen"):
            raise FullPopError("TUNING_M08_RECORD")
        picks = r["f_gen"].get("picks", {})
        vs = [v for v in range(4) if v != o]
        if sorted(picks) != sorted(str(v) for v in vs):
            raise FullPopError("TUNING_M08_PICKS")
        for cand in [r["tuned"]["cand"], *[p[0] for p in picks.values()], "REF"]:
            if cand not in cands or cands[cand]["unit"] not in units:
                raise FullPopError("TUNING_M08_CANDIDATE")
            if int(units[cands[cand]["unit"]]["seed"]) != SC.TRANSFORM_SEED or cands[cand].get("arr"):
                raise FullPopError("TUNING_M08_SEED_OR_ARRAY_NOT_COVERED")

        def at(cand, key):
            u = cands[cand]["unit"]
            return u, resolve_key(key, units[u])
        plan[o] = {"E.REF": at("REF", r["ref"]["key"]), "E.TUNED": at(r["tuned"]["cand"], r["tuned"]["key"]),
                   "F.REF": (b["s_ref"], {v: at("REF", gk) for v in vs}),
                   "F.TUNED": (b["s_tuned"], {v: at(picks[str(v)][0], picks[str(v)][1]) for v in vs})}
    return plan


def tuning_m08_arms(d, man, plan, warned, progress=None):
    """E.REF, F.REF, E.TUNED and F.TUNED of the tuning analysis (leave-one-cohort-out regime). One unit per
    (configuration, excluded cohorts): excluded {o} for the stand-alone arms, {o, v} for the generators of the
    fused arms. A unit is fitted on every T3 row outside its excluded cohorts, with the unit's own run seed."""
    c3, y3, cx = d.cohort3, d.y3, d.cohortx
    units = man["units"]["M08"]
    S3 = d.t["speed"][d.rows3][:, None]
    Sx = d.t["speed"][d.extra][:, None]
    need = {}
    for o, p in plan.items():
        for arm in ("E.REF", "E.TUNED"):
            u, a = p[arm]
            need.setdefault((u, (o,)), set()).add(a)
        for arm in ("F.REF", "F.TUNED"):
            for v, (u, a) in p[arm][1].items():
                need.setdefault((u, tuple(sorted((o, v)))), set()).add(a)
    store = {}
    for (u, E), alphas in sorted(need.items(), key=lambda z: (z[0][0], z[0][1])):
        t0 = time.time()
        cfg = units[u]
        L = int(cfg["L"])
        tr = np.flatnonzero(~np.isin(c3, E))
        ev = np.flatnonzero(np.isin(c3, E))
        ex = np.flatnonzero(np.isin(cx, E))
        res = FT.tuning_m08_unit(cfg, [d.win[L][d.rows3[i]] for i in tr], y3[tr], [d.win[L][d.rows3[i]] for i in ev],
                                 [d.win[L][d.extra[i]] for i in ex], FT.run_seed_d(SC.TRANSFORM_SEED, "R3", E, 0),
                                 sorted(alphas))
        store[u, E] = (ev, ex, res)
        if progress:
            progress(f"tuning unit {u} excluded={list(E)} {time.time() - t0:.0f}s")

    def part(u, E, a, block):
        ev, ex, res = store[u, E]
        lg, lx = res[float(a)]
        return lg[c3[ev] == block], lx[cx[ex] == block]

    import p1_core as Q
    arms = {k: np.full((c3.size, 3), np.nan) for k in ("E.REF", "E.TUNED", "F.REF", "F.TUNED")}
    armx = {k: np.full((cx.size, 3), np.nan) for k in arms}
    folds = {}
    for o, p in plan.items():
        ev = np.flatnonzero(c3 == o)
        exo = np.flatnonzero(cx == o)
        folds[o] = ev
        for arm in ("E.REF", "E.TUNED"):
            u, a = p[arm]
            lg, lx = part(u, (o,), a, o)
            arms[arm][ev], armx[arm][exo] = FT.pseudo_proba(lg), FT.pseudo_proba(lx)
        y = y3.copy()
        y[c3 == o] = -1
        for arm in ("F.REF", "F.TUNED"):
            stacker, gens = p[arm]
            src, Fs, Ft, Fx = {}, {}, {}, {}
            for v, (u, a) in gens.items():
                E = tuple(sorted((o, v)))
                fv, _ = part(u, E, a, v)
                fo, fx = part(u, E, a, o)
                src[v], Fs[v], Ft[v], Fx[v] = np.flatnonzero(c3 == v), fv, fo, fx
            arms[arm][ev], armx[arm][exo] = FT.tuning_stack(stacker, S3, y, src, Fs, ev, Ft, Sx[exo], Fx, warned,
                                                            Q.SEED)
    return arms, armx, folds
