"""Optimisation-saturation readout: a fixed rule over source-validation decisions only. No outer score is read.

A decision is open if the search still improved at its last executed step, or if the chosen key lies at the end of an
epoch or alpha grid (prefix candidates excepted). Per regime group: REMAINING_HEADROOM if at least 50% of the decisions
are open, EVIDENCE_OF_PRACTICAL_SATURATION_WITHIN_SEARCH if at most 25% are, otherwise INCONCLUSIVE; also INCONCLUSIVE
if fewer than 75% are complete. Saturation always means within this bounded search, never global optimality.
"""
from __future__ import annotations

SAT, HEAD, INC = ("EVIDENCE_OF_PRACTICAL_SATURATION_WITHIN_SEARCH", "REMAINING_HEADROOM", "INCONCLUSIVE")
PREFIX = {"M05a": {"EARLY"}}
RULE = {"min_complete_share": 0.75, "headroom_open_share": 0.50, "saturation_open_share": 0.25}


def _group(rname):
    return "R1" if rname.startswith("R1") else rname


def _at_edge(man, fam, cand, key):
    if cand in PREFIX.get(fam, set()):
        return False
    grid = list(man["candidates"][fam][cand]["grid"])
    if key not in grid:
        return False
    i = grid.index(key)
    if man["units"][fam][man["candidates"][fam][cand]["unit"]].get("kind") == "m08":
        return i in (0, len(grid) - 1)
    return i == len(grid) - 1


def classify_decision(man, fam, d):
    if d.get("status") != "COMPLETE" or not d.get("tuned"):
        return None
    t, thr = d["tuned"], float(man["threshold"])
    if man["selection"][fam] == "staged":
        improved = t["source"] in ("CONFIRMED", "CONFIRMED_EXPANSION")
        exp = d.get("expansion")
        last_step_open = t["source"] == "CONFIRMED_EXPANSION" or (
            t["source"] == "CONFIRMED" and (exp is None or exp.get("status") != "RUN"))
    else:
        improved = float(t.get("gain_over_ref") or 0.0) >= thr
        last_step_open = False
    edge = _at_edge(man, fam, t["cand"], t["key"])
    seed_disagreement = bool(d.get("confirm") and d["confirm"].get("status") == "RUN"
                             and not d["confirm"].get("confirmed") and d["confirm"].get("gain", 0) >= thr)
    return {"improved": bool(improved), "open": bool(last_step_open or edge), "tuned_key_at_edge": bool(edge),
            "last_step_still_improving": bool(last_step_open), "seed_disagreement": seed_disagreement,
            "gain": float(t.get("gain_over_ref") or 0.0)}


def saturation(man, fam, dec):
    """dec = {regime_name: {block: decision record}} -> per group and family classification."""
    groups = {}
    for rname, by in dec.items():
        g = groups.setdefault(_group(rname), {"planned": 0, "rows": []})
        for d in by.values():
            g["planned"] += 1
            c = classify_decision(man, fam, d)
            if c is not None:
                g["rows"].append(c)
    out = {}
    for g, v in sorted(groups.items()):
        rows, n = v["rows"], v["planned"]
        if n == 0:
            continue
        k = len(rows)
        share_open = (sum(r["open"] for r in rows) / k) if k else None
        if k < RULE["min_complete_share"] * n:
            cls = INC
        elif share_open >= RULE["headroom_open_share"]:
            cls = HEAD
        elif share_open <= RULE["saturation_open_share"]:
            cls = SAT
        else:
            cls = INC
        out[g] = {"class": cls, "n_planned": n, "n_complete": k,
                  "n_improved": sum(r["improved"] for r in rows), "n_open": sum(r["open"] for r in rows),
                  "n_key_at_edge": sum(r["tuned_key_at_edge"] for r in rows),
                  "n_last_step_still_improving": sum(r["last_step_still_improving"] for r in rows),
                  "n_confirm_seed_disagreement": sum(r["seed_disagreement"] for r in rows),
                  "mean_inner_gain": round(sum(r["gain"] for r in rows) / k, 4) if k else None,
                  "share_open": None if share_open is None else round(share_open, 4)}
    classes = [v["class"] for v in out.values()]
    fam_cls = HEAD if HEAD in classes else INC if (INC in classes or not classes) else SAT
    return {"family_class": fam_cls, "groups": out, "rule": RULE}
