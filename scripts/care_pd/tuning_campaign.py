"""Stage enumeration and execution of the tuning analysis.

  cpu_tab   speed comparator and tabular controls (CPU)
  m08       MultiROCKET units, all regimes and nesting levels (CPU)
  fbp       frozen-backbone MotionBERT heads, all regimes and nesting levels
  ref       reference-recipe networks: inner, outer and triple-excluded models
  screen    candidates on their first inner blocks
  confirm   promoted candidates and their base on all inner blocks with two seeds
  expand    the one further step named in advance for a confirmed candidate
  final     outer models of confirmed candidates

Run confirm, expand, confirm again and final until a stage has nothing left. Enumeration and execution never read an
outer grade.
"""
from __future__ import annotations

import json

import numpy as np

import tuning_common as DC
import tuning_select as SL
import tuning_splits as SP
import tuning_train as T
import tuning_units as UN

REGIME_ORDER = ("R3", "R2", "R1c2", "R1c1", "R1c3", "R1c0")
ALL_UNIT_STAGES = ("cpu_tab", "m08", "fbp", "ref", "screen", "confirm", "expand", "final")


class Env:
    """Store, data loader and device of one run. fabricated=True is used by the tests only."""

    def __init__(self, store, loader, device="cpu", fabricated=False, draws=None):
        self.store, self.store_root, self.device = store, store.root, device
        self.manifest_path = store.root / "manifest.json"
        self.fabricated, self._loader, self.draws = bool(fabricated), loader, draws
        (store.root / "splits").mkdir(mode=0o700, exist_ok=True)

    def data(self, **kw):
        return self._loader(**kw)

    def common(self):
        return {"schema": "tuning_result_v1", "fabricated": self.fabricated}


def freeze_splits(env):
    """Construct the folds once, in isolation, and store them. A second call verifies the stored folds."""
    from sequence_store import _atomic_write_bytes, npz_bytes, read_object
    npz, js = SP.split_paths(env.store_root)
    if npz.is_file() and js.is_file():
        return read_object(js, "splits/manifest.json", ("k", "digest", "data_digest"))
    data = env.data(h36m=False, kinematics=False)
    DC.check_participant_keys(data)
    y = data.vault.for_splitter()
    k, fold, notes, complete = SP.choose_k(data.cohort, data.subject, y)
    del y
    SP.validate_regimes(SP.build_regimes(data.cohort, fold, k), data.cohort, data.subject)
    rec = {"k": int(k), "seed": SP.SPLIT_SEED, "digest": SP.fold_digest(fold, data.digest, k),
           "data_digest": data.digest, "algorithm": SP.ALGORITHM, "k_candidates": notes,
           "all_outer_training_sets_have_three_grades": bool(complete)}
    _atomic_write_bytes(npz, npz_bytes({"fold": np.ascontiguousarray(fold, dtype=np.int64)}))
    _atomic_write_bytes(js, json.dumps(rec, sort_keys=True, indent=1).encode("utf-8"))
    return rec


def register_manifest(env, man):
    """Write the search manifest once. A different manifest for the same store is refused."""
    from sequence_store import read_object
    text = json.dumps(man, sort_keys=True, indent=1, allow_nan=False) + "\n"
    if env.manifest_path.is_file():
        if env.manifest_path.read_bytes() != text.encode("utf-8"):
            read_object(env.manifest_path, "manifest.json")
            raise SystemExit("TUNING_REFUSED: this store belongs to another search manifest")
    else:
        env.manifest_path.write_text(text, encoding="utf-8")
    return DC.sha256_text(text)


def load_manifest(env):
    p = env.manifest_path
    if not p.is_file():
        raise SystemExit("TUNING_REFUSED: search-and-promotion manifest not registered")
    from sequence_store import read_object
    man = read_object(p, "manifest.json")
    man["_sha256"] = DC.sha256_text(p.read_text(encoding="utf-8"))
    for fam, units in man["units"].items():
        for cid, cfg in units.items():
            if man["unit_cfg_sha256"][fam][cid] != UN.cfg_sha(cfg):
                raise SystemExit(f"TUNING_REFUSED: manifest config hash {fam}.{cid}")
    for fam in UN.NEURAL:
        if fam in man["units"] and not env.fabricated and not T.is_ref(man["units"][fam]["REF"]):
            raise SystemExit(f"TUNING_REFUSED: {fam} REF is not the frozen reference recipe")
    for fam, cands in man["candidates"].items():
        for name, c in cands.items():
            if c["unit"] not in man["units"][fam]:
                raise SystemExit(f"TUNING_REFUSED: candidate {fam}.{name} has no unit config")
    for fam, names in man.get("gen_candidates", {}).items():
        full = man["inner_design"].get(fam, "full") == "full"
        for n in list(names) + [a[0] for a in [man.get("alt_generator", {}).get(fam)] if a]:
            ok = (n == "REF" and full) or n in man.get("full_l2", {}).get(fam, []) or man["selection"].get(fam) == "argmax"
            if not ok:
                raise SystemExit(f"TUNING_REFUSED: generator candidate {fam}.{n} lacks full level-2 coverage")
    return man


def build_ctx(env, man=None, kin=False, h36m=False, table=False, medication=False, device=None):
    man = man or load_manifest(env)
    data = env.data(h36m=h36m, kinematics=kin, keep_table=table, medication=medication)
    fold, k, digest = SP.load_frozen(env.store_root, data)
    if not env.fabricated and (man["split_digest"] != digest or man["data_digest"] != data.digest):
        raise SystemExit("TUNING_REFUSED: manifest split/data identity")
    return UN.Ctx(env, man, data, fold, k, digest, device)


def regimes_of(ctx):
    return [ctx.regimes[r] for r in REGIME_ORDER if r in ctx.man["regimes"]]


def _l1(fam, cid, reg, seeds):
    return [UN.USpec(fam, cid, reg.name, (o,), b) for b in seeds for o in reg.blocks]


def _l2(fam, cid, reg, seeds, folds_fn):
    pairs = []
    for o in reg.blocks:
        for v in folds_fn(reg.name, o):
            p = tuple(sorted((o, v)))
            if p not in pairs:
                pairs.append(p)
    return [UN.USpec(fam, cid, reg.name, p, b) for b in seeds for p in pairs]


def _l3(sel, fam, cid, reg, seeds):
    return [UN.USpec(fam, cid, reg.name, E, b) for b in seeds for E in sel.triples(fam, reg.name)]


def _wanted(bank, man, u):
    """False for a level-2 reference unit of the leave-one-cohort-out regime that the frozen sequence campaign serves
    by design (the manifest lists the families and seeds for which new symmetric units are trained instead)."""
    if u.family in UN.NEURAL and u.cid == "REF" and u.regime == "R3" and len(u.E) == 2:
        new = u.family in man.get("r3_new_ref_l2", []) and u.b in man["seeds"][u.family]["final"]
        if not new and bank.reference_serves(u.family, u.cid, u.regime, u.E, u.b, u.t):
            return False
    return True


def stage_units(ctx, sel, stage, fam_only=None):
    man, out = ctx.man, []
    regs = regimes_of(ctx)
    fams = [f for f in UN.NEURAL if f in man["units"] and fam_only in (None, f)]
    l3u = man.get("l3_units", {})
    if stage == "cpu_tab":
        for reg in regs:
            for tf in UN.TABULAR:
                for cid in man["units"].get(tf, {}):
                    out += _l2(tf, cid, reg, [0], sel.folds_full) + _l1(tf, cid, reg, [0])
                    if cid in l3u.get(tf, []):
                        out += _l3(sel, tf, cid, reg, [0])
    elif stage in ("m08", "fbp"):
        fam = "M08" if stage == "m08" else "M05aF"
        if fam in man["units"]:
            seeds = man["seeds"][fam]["confirm"]
            for reg in regs:
                for cid in man["units"][fam]:
                    out += _l2(fam, cid, reg, seeds, sel.folds_full) + _l1(fam, cid, reg, seeds)
                    if cid in l3u.get(fam, []):
                        out += _l3(sel, fam, cid, reg, seeds)
    elif stage == "ref":
        for reg in regs:
            for fam in fams:
                seeds = man["seeds"][fam]["final"]
                out += _l2(fam, "REF", reg, seeds, lambda r, o, f=fam: sel.folds_design(f, r, o))
                out += _l1(fam, "REF", reg, seeds)
                if "REF" in l3u.get(fam, []):
                    out += _l3(sel, fam, "REF", reg, seeds)
    elif stage == "screen":
        for reg in regs:
            for fam in fams:
                seeds = man["seeds"][fam]["final"]
                for name in sel.planned(fam, reg.name):
                    cid = man["candidates"][fam][name]["unit"]
                    out += _l2(fam, cid, reg, seeds, lambda r, o, f=fam, n=name: sel.folds_units(f, r, o, n))
                    if cid in l3u.get(fam, []):
                        out += _l3(sel, fam, cid, reg, seeds)
    elif stage in ("confirm", "final", "expand"):
        for reg in regs:
            for fam in fams:
                for o in reg.blocks:
                    d = sel.decide(fam, reg.name, o)
                    if stage == "confirm" and d["status"] == "PENDING_CONFIRM":
                        for name in d["needs_confirm"]:
                            cid = man["candidates"][fam][name]["unit"]
                            out += [UN.USpec(fam, cid, reg.name, tuple(sorted((o, v))), b)
                                    for v in d["folds_design"] for b in man["seeds"][fam]["confirm"]]
                    elif stage == "expand" and d["status"] == "PENDING_EXPAND":
                        child = d["expansion"]["cand"]
                        cid = man["candidates"][fam][child]["unit"]
                        out += [UN.USpec(fam, cid, reg.name, tuple(sorted((o, v))), b)
                                for v in sel.folds_units(fam, reg.name, o, child) for b in man["seeds"][fam]["final"]]
                    elif stage == "final" and d["status"] == "COMPLETE" and d["tuned"]["cand"] != "REF":
                        cid = man["candidates"][fam][d["tuned"]["cand"]]["unit"]
                        out += [UN.USpec(fam, cid, reg.name, (o,), b) for b in man["seeds"][fam]["final"]]
    else:
        raise SystemExit(f"TUNING_REFUSED: unknown stage {stage}")
    seen, uniq = set(), []
    for u in out:
        if u.uid not in seen and _wanted(sel.bank, man, u):
            seen.add(u.uid)
            uniq.append(u)
    return uniq


def run_stage(env, stage, family=None):
    """Run every missing unit of one stage. A failed unit is recorded and retried once by a later call; the stage goes
    on. A missing file or an unusable user module is not a failed unit: it stops the stage. Returns (units of the stage,
    units completed by this call, units still missing)."""
    from sequence_common import PreflightError
    man = load_manifest(env)
    gpu = stage in ("fbp", "ref", "screen", "confirm", "expand", "final")
    if family is not None and (not gpu or family not in UN.NEURAL):
        raise SystemExit("TUNING_REFUSED: --family applies to the network stages only")
    device = None
    if gpu:
        import torch
        device = torch.device(env.device)
    fams = [family] if family else [f for f in UN.NEURAL if f in man["units"]]
    ctx = build_ctx(env, man, kin=stage != "cpu_tab", h36m=gpu and (stage == "fbp" or "M05a" in fams),
                    table=stage == "cpu_tab", device=device)
    units = stage_units(ctx, SL.Sel(ctx), stage, family)
    bank, done = UN.Bank(ctx), 0
    for u in units:
        if bank.have(u) or UN.fail_attempts(ctx, u) >= UN.MAX_ATTEMPTS:
            continue
        fp, attempts = UN.fail_path(ctx, u), UN.fail_attempts(ctx, u)
        try:
            UN.execute(ctx, u)
            done += 1
            if fp.is_file():
                fp.unlink()
        except PreflightError:
            raise
        except (RuntimeError, ValueError, FloatingPointError) as e:
            fp.write_text(json.dumps({"attempts": attempts + 1, "code_sha256": ctx.code[u.family],
                                      "error": f"{type(e).__name__}: {str(e)[:200]}"}))
            DC.log(f"UNIT_FAILED {u.uid} {type(e).__name__}: {str(e)[:160]}")
    bank.refresh()
    return len(units), done, sum(not bank.have(u) for u in units)


def _round(x, k=4):
    if isinstance(x, dict):
        return {str(a): _round(b, k) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, k) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), k)
    if isinstance(x, np.integer):
        return int(x)
    return x


def decisions(ctx, sel, fam):
    out = {}
    for reg in regimes_of(ctx):
        out[reg.name] = {str(o): _round(sel.decide(fam, reg.name, o)) for o in reg.blocks}
    return out


def decision_summary(dec):
    """Counts over outer blocks: status, tuned candidate, reference key at a grid boundary, gains."""
    out = {}
    for rname, by in dec.items():
        st, tuned, gains, edge = {}, {}, [], 0
        for d in by.values():
            st[d["status"]] = st.get(d["status"], 0) + 1
            if d.get("tuned"):
                tuned[d["tuned"]["cand"]] = tuned.get(d["tuned"]["cand"], 0) + 1
                gains.append(d["tuned"].get("gain_over_ref", 0.0))
            if d.get("ref"):
                edge += d["ref"]["key_index"] in (0, d["ref"]["n_keys"] - 1)
        out[rname] = {"n_blocks": len(by), "status": st, "tuned_candidate": tuned,
                      "reference_key_at_grid_edge": int(edge),
                      "mean_inner_gain_of_tuned": round(float(np.mean(gains)), 4) if gains else None}
    return out
