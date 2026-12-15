"""Arm assembly, seal and one-time scoring of the tuning analysis.

Arms per regime group and family: E.REF and E.TUNED (native pose model, reference recipe or source-selected candidate);
F.REF, F.LR, F.ALT (fusion with a fixed generator and a matched speed, logistic or alternative setting); F.MIX (late
mixture with a source-selected weight); F.GEN and F.STK (nested generator or stacker choice); F.TUNED (fusion matched to
the tuned speed comparator); S.ROWS (speed fitted on the stacker's rows); E.FIX* (training-size curve). Base arms: S.REF,
S.TUNED, S.FIX*, the controls SN, PS and KS, and PRIOR.

Primary family D1: fused minus matched speed, macro-F1, three regimes by four families by reference and tuned = 24
slots with Bonferroni intervals. Everything else is descriptive. The documents hold per-cohort values and stay in the
restricted store.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

import tuning_campaign as CP
import tuning_common as DC
import tuning_select as SL
import tuning_splits as SP
import tuning_units as UN
import sequence_common as CM

RGS = ("R1", "R2", "R3")
FAMS = ("M02", "M04", "M05a", "M05aF", "M08")
D1_FAMS = ("M05a", "M02", "M04", "M08")
D1_SLOTS = 24
D1_Q = (100 * 0.025 / D1_SLOTS, 100 * (1 - 0.025 / D1_SLOTS))
MAIN = ("E.REF", "E.TUNED", "E.FIX1", "F.REF", "F.LR", "F.ALT", "F.MIX", "F.STK", "F.GEN", "F.TUNED", "S.ROWS",
        "S.ROWS.TUNED")
CON_METRICS = ("macro_f1", "balanced_accuracy", "ordinal_mae", "qwk", "sensitivity_grade1")
HEAD_METRICS = ("macro_f1", "balanced_accuracy", "ordinal_mae", "qwk")
BASE_CONTRASTS = (("S.TUNED", "S.REF"), ("SN.REF", "S.REF"), ("PS.REF", "S.REF"), ("KS.REF", "S.REF"),
                  ("PRIOR", "S.REF"))
ERRORS = (DC.TuningError, RuntimeError, KeyError, ValueError, IndexError)


def rg_regimes(ctx, rg):
    return [r for r in CP.REGIME_ORDER if SP.regime_group(r) == rg and r in ctx.man["regimes"]]


def s_choice(sel, rname, o, memo):
    if (rname, o) not in memo:
        (s_ref, j_ref), _ = sel.tab_choice("S", SL.P1_NAMES, rname, o)
        (s_t, j_t), _ = sel.tab_choice("S", list(sel.man["units"]["S"]), rname, o)
        memo[(rname, o)] = (s_ref, j_ref, s_t, j_t)
    return memo[(rname, o)]


def _why(e):
    return f"{type(e).__name__}:{str(e).split(':')[0][:40]}"


def block_base(sel, rname, o, memo):
    """Speed comparator, controls and baseline of one outer block: ({arm: (n_o, 3)}, record)."""
    arms, rec = {}, {"blocked": {}}
    s_ref, j_ref, s_t, j_t = s_choice(sel, rname, o, memo)
    arms["S.REF"] = sel.native_probs_tab("S", s_ref, rname, o)
    arms["S.TUNED"] = sel.native_probs_tab("S", s_t, rname, o)
    rec.update(s_ref=s_ref, s_ref_inner=round(j_ref, 4), s_tuned=s_t, s_tuned_inner=round(j_t, 4))
    try:
        for j, v in enumerate(sel.folds_full(rname, o)[:2]):
            arms[f"S.FIX2.{j}"] = sel.pair_at("S", s_ref, rname, o, v, [(0, 0)], "tgt", [0])[0]
        for j, t in enumerate([t for t in sel.triples("S", rname) if o in t][:2]):
            arms[f"S.FIX3.{j}"] = sel.tri_at("S", s_ref, rname, t, o, [(0, 0)], [0])[0]
    except ERRORS as e:
        rec["blocked"]["S.FIX"] = _why(e)
    for tf in ("SN", "PS", "KS"):
        if tf in sel.man["units"]:
            try:
                (c, _), _ = sel.tab_choice(tf, SL.P1_NAMES, rname, o)
                arms[f"{tf}.REF"] = sel.native_probs_tab(tf, c, rname, o)
                rec[f"{tf.lower()}_config"] = c
            except ERRORS as e:
                rec["blocked"][f"{tf}.REF"] = _why(e)
    p, prior = sel.prior_baseline(rname, o)
    arms["PRIOR"] = p
    rec["training_grade_share"] = [round(float(x), 4) for x in prior]
    return arms, rec


def block_family(sel, fam, rname, o, memo):
    """Every arm of one family for one outer block: ({arm: (n_o, 3)}, record). Reads grades with o masked only."""
    man = sel.man
    arms, rec = {}, {"blocked": {}}
    fin, gk = sel.members(fam, "final"), man["gen_key"][fam]
    d = sel.decide(fam, rname, o)
    s_ref, _, s_t, _ = s_choice(sel, rname, o, memo)
    fd, ff = sel.folds_design(fam, rname, o), sel.folds_full(rname, o)
    reduced, l3 = len(fd) < len(ff), sel.l3_mode(fam, rname)
    rec.update(status=d["status"], n_inner_blocks=len(fd), promoted=d.get("promoted"),
               screen=CP._round(d.get("screen", {})), expansion=CP._round(d.get("expansion")),
               generator_policy="NESTED_LEVEL3" if l3 else "FIXED_REFERENCE_RECIPE")
    for k in ("ref", "tuned", "confirm"):
        if d.get(k):
            rec[k] = CP._round({a: b for a, b in d[k].items() if a != "curve"})

    def arm(name, fn):
        try:
            out = fn()
            if isinstance(out, tuple):
                rec[name.replace(".", "_").lower()] = CP._round(out[1])
                out = out[0]
            arms[name] = out
        except ERRORS as e:
            rec["blocked"][name] = _why(e)

    if d["ref"]:
        arm("E.REF", lambda: sel.native_probs(fam, "REF", d["ref"]["key"], rname, o))
    if d["status"] == "COMPLETE":
        arm("E.TUNED", lambda: sel.native_probs(fam, d["tuned"]["cand"], d["tuned"]["key"], rname, o))
    else:
        rec["blocked"]["E.TUNED"] = d["status"]
    arm("E.FIX1", lambda: sel.native_probs(fam, "REF", gk, rname, o))
    for j, v in enumerate(fd[:2]):
        arm(f"E.FIX2.{j}", lambda v=v: sel.pair_at(fam, "REF", rname, o, v, fin, "tgt", [gk])[0])
    if l3 and man["candidates"][fam]["REF"]["unit"] in man.get("l3_units", {}).get(fam, []):
        for j, t in enumerate([t for t in sel.triples(fam, rname) if o in t][:2]):
            arm(f"E.FIX3.{j}", lambda t=t: sel.tri_at(fam, "REF", rname, t, o, fin, [gk])[0])
    fixed = {v: ("REF", gk) for v in fd}

    def f_ref():
        res = sel.fuse_outer(fam, rname, o, fixed, fin, list(dict.fromkeys([s_ref, "LR_C1", s_t])))
        arms["F.LR"] = res["LR_C1"]
        if not l3:
            arms["F.TUNED"] = res[s_t]
        return res[s_ref]
    arm("F.REF", f_ref)
    if reduced:
        arm("S.ROWS", lambda: sel.speed_rows(rname, o, fd, s_ref))
        arm("S.ROWS.TUNED", lambda: sel.speed_rows(rname, o, fd, s_t))
    alt = man.get("alt_generator", {}).get(fam)
    if alt:
        arm("F.ALT", lambda: sel.fuse_outer(fam, rname, o, {v: (alt[0], alt[1]) for v in ff}, fin, [s_ref])[s_ref])
    arm("F.MIX", lambda: sel.mixture(fam, rname, o, "REF", gk, fin, s_ref, SL.P1_NAMES))
    if l3:
        gens = man["gen_candidates"][fam]

        def f_gen():
            picks = {v: sel.nested_pick(fam, gens, rname, o, v, fin)[0] for v in ff}
            res = sel.fuse_outer(fam, rname, o, picks, fin, list(dict.fromkeys([s_ref, s_t])))
            arms["F.TUNED"] = res[s_t]
            return res[s_ref], {"picks": {str(v): [p[0], p[1]] for v, p in picks.items()}}
        arm("F.GEN", f_gen)
        if l3 == "full" and not reduced and man["candidates"][fam]["REF"]["unit"] in man.get("l3_units", {}).get(fam, []):
            stk = [s_ref] + [s for s in ("LR_C1", "LR_C001") if s != s_ref]
            arm("F.STK", lambda: sel.stacker_nested(fam, rname, o, "REF", gk, fin, stk))
    for name in man.get("sensitivity_candidates", {}).get(fam, []):
        arm(f"E.c.{name}", lambda name=name: sel.native_probs(
            fam, name, sel.best(fam, name, rname, o, fd, fin)[0], rname, o))
    return arms, rec


def assemble_all(sel, log=True):
    """{group: ({arm: (n, 3) with NaN rows where no output exists}, {regime: {block: record}})}."""
    memo, groups, n = {}, {}, sel.data.n
    for rg in RGS:
        names = rg_regimes(sel.ctx, rg)
        if not names:
            continue
        t0 = time.time()
        parts = ["base"] + [f for f in FAMS if f in sel.man["units"]]
        for part in parts:
            arms, info = {}, {}
            for rname in names:
                reg, info[rname] = sel.reg(rname), {}
                for o in reg.blocks:
                    a, rec = block_base(sel, rname, o, memo) if part == "base" else block_family(
                        sel, part, rname, o, memo)
                    rows = reg.block_rows(o)
                    for name, p in a.items():
                        if name not in arms:
                            arms[name] = np.full((n, 3), np.nan)
                        arms[name][rows] = p
                    info[rname][str(o)] = rec
            groups[f"{rg}.{part}"] = (arms, info)
        if log:
            DC.log(f"STAGE assemble {rg} seconds={round(time.time() - t0)}")
    return groups


def coverage(groups, cohort):
    """Per group and arm: cohorts with a complete output; blocked reasons by count."""
    out = {}
    for g, (arms, info) in groups.items():
        cov = {}
        for a, p in arms.items():
            miss = np.isnan(p).any(axis=1)
            cov[a] = [DC.COHORTS[c] for c in range(4) if not miss[cohort == c].any()]
        blocked = {}
        for rname, by in info.items():
            for rec in by.values():
                for a, why in rec.get("blocked", {}).items():
                    blocked.setdefault(a, {}).setdefault(why, 0)
                    blocked[a][why] += 1
        out[g] = {"n_arms": len(arms), "complete_all_cohorts": sorted(a for a, c in cov.items() if len(c) == 4),
                  "partial": {a: c for a, c in sorted(cov.items()) if len(c) < 4}, "blocked_cells": blocked}
    return out


def bmclab_medication(data, bm):
    med = list(data.medication)
    if len(med) != bm.size or (bm.size > 1 and not np.all(np.diff(bm) > 0)):
        raise DC.TuningError("MEDICATION_ROWS")
    return med


def draw_counts(env, ctx):
    if env.draws is not None:
        return env.draws(ctx.data)
    import sequence_metrics as MET
    return MET.draw_set()[0]


def unit_inventory_digest(ctx):
    h, n = hashlib.sha256(), 0
    for p in sorted((ctx.store.root / "units").glob("*.json")):
        if p.name.endswith(".failed.json"):
            continue
        h.update(f"{p.name}:{CM.sha256_file(p)}\n".encode("utf-8"))
        n += 1
    return h.hexdigest(), n


def seal(ctx, groups):
    names = {}
    for g, (arms, info) in sorted(groups.items()):
        meta = ctx.store.save("sealed", g, {a: np.nan_to_num(p, nan=-1.0) for a, p in arms.items()},
                              {"group": g, "info": info, "manifest_sha256": ctx.man["_sha256"],
                               "split_digest": ctx.split_digest, "data_digest": ctx.data.digest,
                               "arms": sorted(arms)})
        names[g] = meta["npz_sha256"]
    inv, n_units = unit_inventory_digest(ctx)
    code = dict(ctx.code)
    for f in ("tuning_select.py", "tuning_score.py", "tuning_units.py", "tuning_campaign.py", "tuning_splits.py"):
        code[f] = CM.sha256_file(UN.HERE / f)
    manifest = {"utc": DC.utc(), "groups": names, "manifest_sha256": ctx.man["_sha256"],
                "split_digest": ctx.split_digest, "data_digest": ctx.data.digest,
                "unit_inventory_sha256": inv, "n_units": n_units, "code_sha256": code}
    ctx.store.write_json("sealed/seal_manifest.json", manifest)
    ctx.store.ledger("SEALED", "tuning", f"groups={len(names)} units={n_units}")
    return verify_seal(ctx)


def verify_seal(ctx):
    """Re-read the seal manifest and every sealed group from disk; (receipt, groups)."""
    manifest = ctx.store.read_json("sealed/seal_manifest.json")
    if manifest["split_digest"] != ctx.split_digest or manifest["data_digest"] != ctx.data.digest \
            or manifest["manifest_sha256"] != ctx.man["_sha256"]:
        raise DC.TuningError("SEAL_IDENTITY")
    groups = {}
    for g, sha in sorted(manifest["groups"].items()):
        arrays, meta = ctx.store.load("sealed", g)
        if arrays is None or meta["npz_sha256"] != sha:
            raise DC.TuningError(f"SEAL_VERIFY:{g}")
        groups[g] = ({a: np.where(p < 0, np.nan, p) for a, p in arrays.items()}, meta["info"])
    msha = CM.sha256_file(ctx.store.root / "sealed" / "seal_manifest.json")
    receipt = {"sealed": True, "verified_against_disk": True, "seal_manifest_sha256": msha, "n_groups": len(groups),
               "search_manifest_sha256": manifest["manifest_sha256"], "sealed_utc": manifest["utc"],
               "unit_inventory_sha256": manifest["unit_inventory_sha256"],
               "n_units": manifest["n_units"]}
    return receipt, groups


def d1_block(st_a, st_b):
    """Fused minus matched speed, macro-F1, equal-cohort mean: Bonferroni-24 simultaneous interval + class."""
    import sequence_scoring as SC
    pa, da = st_a["macro_f1"]
    pb, db = st_b["macro_f1"]
    ma, dma, _ = SC._agg(pa, da, range(4))
    mb, dmb, _ = SC._agg(pb, db, range(4))
    d = (dma - dmb)[np.isfinite(dma - dmb)]
    if ma is None or mb is None or d.size == 0:
        return {"class": "NOT_ESTIMABLE_INCOMPLETE_ARM"}
    lo, hi = (float(x) for x in np.percentile(d, D1_Q))
    cls = "FUSION_ABOVE_SPEED" if lo > 0 else "FUSION_BELOW_SPEED" if hi < 0 else "NOT_SEPARATED"
    return {"point": round(ma - mb, 6), "ci_bonferroni24": [round(lo, 6), round(hi, 6)],
            "ci95": [round(float(x), 6) for x in np.percentile(d, (2.5, 97.5))], "class": cls,
            "n_valid": int(d.size)}


def _slim(blk, metrics):
    """Compact arm / contrast block: listed metrics, rounded numbers."""
    return CP._round({m: blk[m] for m in metrics if m in blk}, 5)


def score(ctx, groups, y, counts, receipt):
    import sequence_scoring as SC
    data, man = ctx.data, ctx.man
    ev = SC.Evaluator(y, data.cohort, data.subject, counts)
    nb = ev.n_boot
    cache = {}

    def st(g, a, pw=False):
        """Statistics of an arm; cohorts without a complete output are set to NaN; None if no cohort is complete."""
        key = (g, a, pw)
        if key not in cache:
            arms = groups.get(g, ({}, {}))[0]
            if a not in arms:
                cache[key] = None
            else:
                p = arms[a]
                miss = np.isnan(p).any(axis=1)
                done = [not miss[data.cohort == c].any() for c in range(4)]
                if not any(done):
                    cache[key] = None
                else:
                    s = ev.stats(np.where(miss, 0, np.nan_to_num(p).argmax(axis=1)), person=pw)
                    for c in range(4):
                        if not done[c]:
                            for m in s:
                                s[m][0][c] = np.nan
                                s[m][1][:, c] = np.nan
                    cache[key] = s
        return cache[key]

    def con(ga, a, gb, b, pw=False, metrics=CON_METRICS):
        sa, sb = st(ga, a, pw), st(gb, b, pw)
        return None if sa is None or sb is None else _slim(SC.contrast_block(sa, sb, nb, metrics=metrics), metrics)

    def m_of(g, a, metric="macro_f1"):
        s = st(g, a)
        return None if s is None else SC._agg(s[metric][0], s[metric][1], range(4))[0]

    common = dict(ctx.env.common(), part="scores", seal=receipt, n_draws=int(nb), manifest_sha256=man["_sha256"],
                  interval="95% percentile, within-cohort group cluster bootstrap (sequence draw set), conditional on "
                           "the fitted models and the frozen split; M = equal-cohort mean",
                  d1="fused minus matched speed, macro-F1, 24 slots, Bonferroni simultaneous interval")
    docs, d1, headline = {}, {}, {}
    for rg in RGS:
        gb = f"{rg}.base"
        if gb not in groups:
            continue
        b_arms = {a: _slim(SC.arm_block(st(gb, a), nb), SC.ALL_METRICS) for a in groups[gb][0] if st(gb, a) is not None}
        b_con = {f"{a}_minus_{b}": con(gb, a, gb, b) for a, b in BASE_CONTRASTS}
        for lv in ("S.FIX2", "S.FIX3"):
            for j in (0, 1):
                b_con[f"{lv}.{j}_minus_S.REF"] = con(gb, f"{lv}.{j}", gb, "S.REF", metrics=("macro_f1",))
        docs[f"tuning_scores_{rg}_base.json"] = {"common": common, "body": {
            "regime": rg, "arms": b_arms, "contrasts": {k: v for k, v in b_con.items() if v},
            "pw_eval_macro_f1": {a: _slim(SC.arm_block(st(gb, a, True), nb), ("macro_f1",)) for a in ("S.REF", "S.TUNED")
                                 if st(gb, a, True) is not None}}}
        docs[f"tuning_selection_{rg}_base.json"] = {"common": dict(common, part="selection"), "body": {
            "regime": rg, "selection": groups[gb][1]}}
        headline[rg] = {"base": {a: {m: blk[m]["M"]["point"] for m in HEAD_METRICS} for a, blk in b_arms.items()}}
        for fam in FAMS:
            g = f"{rg}.{fam}"
            if g not in groups:
                continue
            arms, info = groups[g]
            reduced = "S.ROWS" in arms
            l3 = bool(man["l3"].get(fam, {}).get(rg))
            where = lambda b: g if b.startswith("S.ROWS") else gb if b.startswith("S.") else g
            s_ref_m = "S.ROWS" if reduced else "S.REF"
            s_tun_m = "S.ROWS.TUNED" if (reduced and not l3) else "S.TUNED"
            pairs = [("E.REF", "S.REF"), ("E.TUNED", "S.TUNED"), ("E.TUNED", "E.REF"), ("F.REF", s_ref_m),
                     ("F.LR", s_ref_m), ("F.ALT", "S.REF"), ("F.MIX", "S.REF"), ("F.STK", "S.REF"),
                     ("F.GEN", "S.REF"), ("F.TUNED", s_tun_m), ("F.TUNED", "F.REF"), ("F.REF", "E.REF"),
                     ("F.TUNED", "E.TUNED"), ("F.ALT", "F.REF"), ("F.GEN", "F.REF")]
            if reduced:
                pairs += [("F.REF", "S.REF"), ("S.ROWS", "S.REF"), ("F.TUNED", "S.TUNED")]
            pairs += [(a, "E.REF") for a in sorted(arms) if a.startswith("E.c.")]
            blocks = {a: _slim(SC.arm_block(st(g, a), nb), SC.ALL_METRICS) for a in sorted(arms)
                      if not a.startswith(("E.FIX2", "E.FIX3")) and st(g, a) is not None}
            cons = {}
            for a, b in dict.fromkeys(pairs):
                c = con(g, a, where(b), b)
                if c:
                    cons[f"{a}_minus_{b}"] = c
            size = {}
            for lvl, names_ in (("L1", ["E.FIX1"]), ("L2", ["E.FIX2.0", "E.FIX2.1"]), ("L3", ["E.FIX3.0", "E.FIX3.1"])):
                vs = [SC.arm_block(st(g, a), nb) for a in names_ if st(g, a) is not None]
                vs = [v for v in vs if v["macro_f1"]["M"]["point"] is not None]
                if vs:
                    size[lvl] = {"n_versions": len(vs), **{m: {
                        "M_mean": round(float(np.mean([v[m]["M"]["point"] for v in vs])), 5),
                        "M_range": [round(float(f([v[m]["M"]["point"] for v in vs])), 5) for f in (min, max)],
                        "by_cohort_mean": {c: round(float(np.mean([v[m]["per_cohort"][c]["point"] for v in vs])), 5)
                                           for c in DC.COHORTS}} for m in ("macro_f1", "balanced_accuracy")}}
            pw = {}
            for a, b in (("E.REF", "S.REF"), ("E.TUNED", "S.TUNED"), ("F.REF", s_ref_m), ("F.TUNED", s_tun_m)):
                c = con(g, a, where(b), b, True, ("macro_f1",))
                if c:
                    pw[f"{a}_minus_{b}"] = c["macro_f1"]
            docs[f"tuning_scores_{rg}_{fam}_arms.json"] = {"common": common, "body": {
                "regime": rg, "family": fam, "arms": blocks, "training_size_curve": size,
                "matched_speed_comparator": {"F.REF": s_ref_m, "F.TUNED": s_tun_m},
                "incomplete_arms": sorted(a for a in arms if st(g, a) is None)}}
            docs[f"tuning_scores_{rg}_{fam}_contrasts.json"] = {"common": common, "body": {
                "regime": rg, "family": fam, "contrasts": cons, "pw_eval_macro_f1": pw}}
            docs[f"tuning_selection_{rg}_{fam}.json"] = {"common": dict(common, part="selection"), "body": {
                "regime": rg, "family": fam, "selection": info}}
            headline[rg][fam] = {a: {m: blk[m]["M"]["point"] for m in HEAD_METRICS}
                                 for a, blk in blocks.items() if a in MAIN}
            if fam in D1_FAMS:
                for setting, a, b in (("REF", "F.REF", s_ref_m), ("TUNED", "F.TUNED", s_tun_m)):
                    sa, sb = st(g, a), st(where(b), b)
                    slot = d1_block(sa, sb) if sa is not None and sb is not None else {
                        "class": "NOT_ESTIMABLE_INCOMPLETE_ARM"}
                    d1[f"{rg}|{fam}|{setting}"] = dict(slot, fused=a, speed=b)
    cross = {}
    pairs_r = (("R1", "R3"), ("R2", "R3"), ("R1", "R2"))
    for part, arm_names in [("base", ("S.REF", "S.TUNED", "PRIOR"))] + [
            (f, ("E.REF", "E.TUNED", "E.FIX1", "F.REF", "F.TUNED")) for f in FAMS]:
        for a in arm_names:
            for ra, rb in pairs_r:
                c = con(f"{ra}.{part}", a, f"{rb}.{part}", a, metrics=("macro_f1", "balanced_accuracy", "ordinal_mae"))
                if c:
                    cross.setdefault(part, {}).setdefault(a, {})[f"{ra}_minus_{rb}"] = c
        fix = "S.FIX" if part == "base" else "E.FIX"
        full = "S.REF" if part == "base" else "E.FIX1"
        for ra in ("R1", "R2"):
            for lv in ("2.0", "2.1", "3.0", "3.1"):
                c = con(f"{ra}.{part}", f"{fix}{lv}", f"R3.{part}", full, metrics=("macro_f1",))
                if c:
                    cross.setdefault(part, {}).setdefault("size_adjusted", {})[f"{ra}_L{lv}_minus_R3_L1"] = c
    for part, by in cross.items():
        docs[f"tuning_scores_cross_regime_{part}.json"] = {"common": common, "body": {
            "part": part, "note": "the same eligible rows scored under different training regimes; paired by "
                                  "group draws", "contrasts": by}}
    docs["tuning_scores_overview.json"] = {"common": common, "body": {
        "d1_primary_family": d1, "d1_slots": D1_SLOTS, "headline_M": CP._round(headline, 5),
        "coverage": coverage(groups, data.cohort),
        "label_use": "grades released to the scorer once the seal manifest and every sealed group were re-read "
                     "and verified from disk"}}
    if data.medication is not None:
        bm = np.flatnonzero(data.cohort == 1)
        med = bmclab_medication(data, bm)
        for rg in RGS:
            gb = f"{rg}.base"
            if gb not in groups or np.isnan(groups[gb][0]["S.REF"][bm]).any():
                continue
            probas = {"S": groups[gb][0]["S.REF"][bm]}
            for fam in FAMS:
                g = f"{rg}.{fam}"
                for a in ("E.REF", "E.TUNED", "F.REF", "F.TUNED"):
                    if g in groups and a in groups[g][0] and not np.isnan(groups[g][0][a][bm]).any():
                        probas[f"{fam}_{a.replace('.', '_')}"] = groups[g][0][a][bm]
            occ = SC.bmclab_occasion(y[bm], data.subject[bm], med, probas)
            import sequence_comparators as RP
            occ = {"structure": occ["structure"], "draw_set": occ["draw_set"], "interval": occ["interval"],
                   "estimand_alias": {v: k for k, v in RP.R8_ALIAS.items()},
                   "estimands_macro_f1": {a: {RP.R8_ALIAS[k]: v["macro_f1"] for k, v in e.items()}
                                          for a, e in occ["estimands"].items()},
                   "contrasts_vs_S_macro_f1": {a: {RP.R8_ALIAS[k]: v["macro_f1"] for k, v in e.items()}
                                               for a, e in occ["contrasts_vs_S"].items()}}
            docs[f"tuning_scores_{rg}_bmclab_cells.json"] = {"common": common, "body": SC.jsafe(occ)}
    return docs


def finalize(env):
    """Assemble, seal, verify from disk, mark, release the grades and score. One time per store. A seal that an
    interrupted call left behind is never reused: the stored units may have changed since then."""
    man = CP.load_manifest(env)
    ctx = CP.build_ctx(env, man, medication=True)
    marker = env.store_root / "score" / "scored.json"
    if marker.exists():
        raise SystemExit("TUNING_REFUSED: already scored")
    receipt, groups = seal(ctx, assemble_all(SL.Sel(ctx)))
    with open(marker, "x", encoding="utf-8") as fh:
        fh.write('{"seal_manifest_sha256": "' + receipt["seal_manifest_sha256"] + '"}\n')
    y = ctx.data.vault.scoring_labels(receipt)
    ctx.store.ledger("LABELS_RELEASED", "tuning", receipt["seal_manifest_sha256"][:16])
    return score(ctx, groups, y, draw_counts(env, ctx), receipt)
