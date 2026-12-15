"""Source-only nested selection, outer fits and seal of the biomechanical analysis (masked grades only).

Every arm uses one candidate grid: the six P1 candidates followed by six extensions. The REF arms use the six P1
candidates only. Missing descriptors are replaced by the training median. For outer block o each candidate is scored
on every inner block by a model trained without both blocks; the first maximum wins, and the outer model is the fit of
the selected candidate without o.
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np

import biomech_common as FC

TIE_EPS = 1e-12
GRID_EXTRA = (
    ("LR_C10", "LR", {"C": 10.0}), ("LR_C01", "LR", {"C": 0.1}),
    ("RF_leaf50", "RF", {"min_samples_leaf": 50}), ("RF_leaf10", "RF", {"min_samples_leaf": 10}),
    ("HGB_L3_it100", "HGB", {"max_leaf_nodes": 3, "max_iter": 100, "min_samples_leaf": 50, "l2_regularization": 10.0}),
    ("HGB_L7_it50", "HGB", {"max_leaf_nodes": 7, "max_iter": 50, "min_samples_leaf": 50, "l2_regularization": 10.0}),
)
REGIME_GROUPS = ("R1", "R2", "R3")
FAMILY_LETTERS = ("G", "R", "C", "T")


def grid():
    import p1_core as Q
    base = {"LR": Q.LR_BASE, "RF": Q.RF_BASE, "HGB": Q.HGB_BASE}
    return list(Q.CONFIGS) + [(n, f, dict(base[f], **p)) for n, f, p in GRID_EXTRA]


def seeds():
    import p1_core as Q
    return int(Q.SEED), (int(Q.SEED) + 1, int(Q.SEED) + 2)


def p1_names():
    import p1_core as Q
    return [c[0] for c in Q.CONFIGS]


def regime_group(name):
    return "R1" if name.startswith("R1") else name


def arm_specs(b_names):
    """arm -> (feature-set key, candidate names, regime groups). Feature sets: S, KS (kin + S, P1 column order),
    SB (S + B_final), B (B_final), SB-<F> (S + B_final without family F; R3 only)."""
    g = [c[0] for c in grid()]
    p1 = p1_names()
    arms = {
        "S.REF": ("S", p1, REGIME_GROUPS),
        "S": ("S", g, REGIME_GROUPS),
        "B": ("B", g, REGIME_GROUPS),
        "S+B": ("SB", g, REGIME_GROUPS),
        "S+KS": ("SKS", g, REGIME_GROUPS),
        "S+KS.REF": ("SKS", p1, REGIME_GROUPS),
    }
    for f in FAMILY_LETTERS:
        if any(n.startswith(f) for n in b_names):
            arms[f"S+B-{f}"] = (f"SB-{f}", g, ("R3",))
    return arms


def feature_sets(speed, kin, B, b_names):
    """Design matrices (float64; NaN allowed only in B columns)."""
    S = np.asarray(speed, dtype=float)[:, None]
    out = {"S": S, "SKS": np.column_stack([kin, S]), "B": np.asarray(B, dtype=float),
           "SB": np.column_stack([S, B])}
    for f in FAMILY_LETTERS:
        keep = [j for j, n in enumerate(b_names) if not n.startswith(f)]
        if len(keep) < len(b_names):
            out[f"SB-{f}"] = np.column_stack([S, B[:, keep]])
    return out


def fit_tab(config, Xtr, ytr, Xev, seed, warned):
    """p1_core.fit_predict_proba after a train-only median imputer (only when a NaN is present)."""
    import p1_core as Q
    ytr = np.asarray(ytr)
    if (ytr < 0).any():
        raise FC.BiomechError("PROTOCOL_VIOLATION: masked grade in a training set")
    present = np.unique(ytr)
    if present.size == 1:
        p = np.zeros((Xev.shape[0], 3))
        p[:, int(present[0])] = 1.0
        return p
    if np.isnan(Xtr).any() or np.isnan(Xev).any():
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(Xtr)
        Xtr, Xev = imp.transform(Xtr), imp.transform(Xev)
    w = Q.train_weights(ytr, np.zeros(ytr.size), "walk")
    return Q.fit_predict_proba(config, Xtr, ytr, w, Xev, warned, seed=seed)


_W = {}


def _worker_init():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def _fit_unit(spec):
    """Executed in a forked worker: spec = (fs, regime, E, config_name, seed)."""
    fs, regime, E, cname, seed = spec
    reg = _W["regimes"][regime]
    cfg = _W["configs"][cname]
    X = _W["X"][fs]
    tr, ev = reg.train_rows(E), reg.eval_rows(E)
    y = _W["vault"].masked(ev)
    warned = [0]
    t0 = time.time()
    p = fit_tab(cfg, X[tr], y[tr], X[ev], seed, warned)
    return spec, p, warned[0], time.time() - t0


def run_units(specs, X, regimes, vault, n_workers, progress=None):
    """{spec: (eval-row probabilities (n_ev, 3), convergence warnings, seconds)}; fork pool when n_workers > 1."""
    _W.update(X=X, regimes=regimes, vault=vault, configs={c[0]: c for c in grid()})
    out = {}
    specs = list(specs)
    if n_workers <= 1:
        for i, s in enumerate(specs):
            k, p, w, dt = _fit_unit(s)
            out[k] = (p, w, dt)
            if progress and (i + 1) % progress == 0:
                FC.log(f"STAGE units {i + 1}/{len(specs)}")
        return out
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers, initializer=_worker_init) as pool:
        for i, (k, p, w, dt) in enumerate(pool.imap_unordered(_fit_unit, specs, chunksize=2)):
            out[k] = (p, w, dt)
            if progress and (i + 1) % progress == 0:
                FC.log(f"STAGE units {i + 1}/{len(specs)}")
    return out


def macro_f1(y, pred):
    import p1_core as Q
    return float(Q.walk_macro_f1(np.asarray(y, int), np.asarray(pred, int)))


def objective(group, y, rows, hard, cohort):
    """tuning Sel.J: rows/hard are per inner block (aligned)."""
    for r, h in zip(rows, hard):
        if (y[r] < 0).any() or len(h) != r.size:
            raise FC.BiomechError("PROTOCOL_VIOLATION: masked grade or shape in a selection objective")
    if group == "R3":
        return float(np.mean([macro_f1(y[r], h) for r, h in zip(rows, hard)]))
    allr, allh = np.concatenate(rows), np.concatenate(hard)
    if group == "R2":
        return float(np.mean([macro_f1(y[allr[cohort[allr] == c]], allh[cohort[allr] == c]) for c in range(4)]))
    return macro_f1(y[allr], allh)


def first_best(scored):
    best = None
    for item, s in scored:
        if best is None or s > best[1] + TIE_EPS:
            best = (item, s)
    return best


def level2_specs(fs_keys, regimes, names, seed, groups=REGIME_GROUPS):
    out = []
    for fs in fs_keys:
        for rname, reg in regimes.items():
            if regime_group(rname) not in groups:
                continue
            for E in itertools.combinations(reg.blocks, 2):
                for c in names:
                    out.append((fs, rname, tuple(int(b) for b in E), c, int(seed)))
    return out


def inner_curve(units, fs, rname, reg, o, names, seed, vault, cohort):
    """J per candidate for outer block o (grades of o masked)."""
    y = vault.masked(reg.eval_rows((o,)))
    inner = [v for v in reg.blocks if v != o]
    rows = [reg.block_rows(v) for v in inner]
    curve = []
    for c in names:
        hard = []
        for v in inner:
            E = tuple(sorted((int(o), int(v))))
            p = units[(fs, rname, E, c, int(seed))][0]
            ev = reg.eval_rows(E)
            hard.append(p[np.isin(ev, reg.block_rows(v))].argmax(axis=1))
        curve.append(objective(regime_group(rname), y, rows, hard, cohort))
    return curve


def select(units, arms, regimes, vault, cohort, seed):
    """{arm: {regime: {o: {"config", "inner", "curve"}}}} (pure function of level-2 units and masked grades)."""
    out = {}
    for arm, (fs, names, groups) in arms.items():
        out[arm] = {}
        for rname, reg in regimes.items():
            if regime_group(rname) not in groups:
                continue
            out[arm][rname] = {}
            for o in reg.blocks:
                cv = inner_curve(units, fs, rname, reg, o, names, seed, vault, cohort)
                (c, j) = first_best(list(zip(names, cv)))
                out[arm][rname][int(o)] = {"config": c, "inner": j, "curve": dict(zip(names, cv))}
    return out


def level1_specs(selection, arms, seed):
    out = set()
    for arm, (fs, _, _) in arms.items():
        for rname, per in selection[arm].items():
            for o, rec in per.items():
                out.add((fs, rname, (int(o),), rec["config"], int(seed)))
    return sorted(out)


def assemble(selection, arms, regimes, units, n_rows, seed, seed_tag=""):
    """{group: {arm: (n_rows, 3)}} outer probabilities (-1 where a regime group does not cover an arm)."""
    groups = {}
    for arm, (fs, _, grp) in arms.items():
        for g in grp:
            A = np.full((n_rows, 3), -1.0)
            for rname, per in selection[arm].items():
                if regime_group(rname) != g:
                    continue
                reg = regimes[rname]
                for o, rec in per.items():
                    p = units[(fs, rname, (int(o),), rec["config"], int(seed))][0]
                    A[reg.eval_rows((int(o),))] = p
            if (A < 0).any():
                raise FC.BiomechError(f"ASSEMBLY_COVERAGE:{arm}:{g}")
            groups.setdefault(g, {})[arm + seed_tag] = A
    return groups


def seal(store, groups, selection_doc, identity):
    """Write sealed outer outputs + selection record + manifest; re-read and verify everything from disk."""
    shas = {}
    for g, arms in sorted(groups.items()):
        shas[g] = store.save_npz(f"sealed/{g}.npz", {a: np.asarray(p, dtype=np.float64) for a, p in arms.items()})
    sel_sha = store.write_json("sealed/selection.json", selection_doc)
    manifest = dict(identity, groups=shas, selection_sha256=sel_sha, utc=FC.utc())
    store.write_json("sealed/seal_manifest.json", manifest)
    return verify_seal(store)


SEAL_FIELDS = ("groups", "selection_sha256", "utc", "data_digest", "split_digest")


def verify_seal(store, expect_manifest_sha=None):
    msha = store.sha("sealed/seal_manifest.json")
    if expect_manifest_sha is not None and msha != expect_manifest_sha:
        raise FC.BiomechError("SEAL_MANIFEST_MISMATCH")
    man = store.read_json("sealed/seal_manifest.json", SEAL_FIELDS)
    groups = {}
    for g, sha in sorted(man["groups"].items()):
        groups[g] = store.load_npz(f"sealed/{g}.npz", sha=sha)
    if store.sha("sealed/selection.json") != man["selection_sha256"]:
        raise FC.BiomechError("SEAL_SELECTION_HASH")
    receipt = {"sealed": True, "verified_against_disk": True, "seal_manifest_sha256": msha,
               "n_groups": len(groups), "sealed_utc": man["utc"],
               "n_units": man.get("n_units"), "unit_inventory_sha256": man.get("unit_inventory_sha256")}
    return receipt, groups, man


def unit_inventory_digest(units):
    h = __import__("hashlib").sha256()
    for k in sorted(units):
        p = units[k][0]
        h.update(json.dumps([k[0], k[1], list(k[2]), k[3], k[4]]).encode("ascii"))
        h.update(np.ascontiguousarray(p, dtype="<f8").tobytes())
    return h.hexdigest()


def save_units(store, name, units):
    """Persist a batch of units (restricted store) for resumability: arrays + identity list."""
    keys = sorted(units)
    arrays = {f"u{i}": np.asarray(units[k][0], dtype=np.float64) for i, k in enumerate(keys)}
    sha = store.save_npz(f"units/{name}.npz", arrays)
    meta = {"keys": [[k[0], k[1], list(k[2]), k[3], k[4]] for k in keys],
            "warn": [int(units[k][1]) for k in keys], "sec": [float(units[k][2]) for k in keys], "npz_sha256": sha}
    store.write_json(f"units/{name}.json", meta)
    return sha


def load_units(store, name):
    if not (store.exists(f"units/{name}.json") and store.exists(f"units/{name}.npz")):
        return None
    meta = store.read_json(f"units/{name}.json", ("npz_sha256", "keys", "warn", "sec"))
    arr = store.load_npz(f"units/{name}.npz", sha=meta["npz_sha256"])
    out = {}
    for i, k in enumerate(meta["keys"]):
        out[(k[0], k[1], tuple(int(x) for x in k[2]), k[3], int(k[4]))] = (arr[f"u{i}"], meta["warn"][i],
                                                                           meta["sec"][i])
    return out
