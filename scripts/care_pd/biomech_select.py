"""Feature store, label-free exclusion rule, nested selection and scoring stages of the biomechanical analysis.

Exclusion rule, fixed before any grade was read: a descriptor is dropped if it is missing for more than 30% of the
walks of any cohort, or if it has no variation.
"""
from __future__ import annotations

import time

import numpy as np

import biomech_common as FC

EXCLUDE_MISSING_SHARE = 0.30
REDUNDANT_RHO = 0.90


_POSES = []
_J0 = []


def _feat_worker(i):
    import biomech_features as F
    row, ci, pose, fps = _POSES[i]
    vec, aux = F.walk_features(pose, fps, _J0[0], return_aux=True)
    return i, row, vec, aux


def _pool_map(fn, n, workers, progress=500):
    out = []
    if workers <= 1:
        for i in range(n):
            out.append(fn(i))
            if (i + 1) % progress == 0:
                FC.log(f"STAGE features {i + 1}/{n}")
        return out
    import multiprocessing as mp
    import biomech_fit as FF
    with mp.get_context("fork").Pool(workers, initializer=FF._worker_init) as pool:
        for k, r in enumerate(pool.imap_unordered(fn, range(n), chunksize=8)):
            out.append(r)
            if (k + 1) % progress == 0:
                FC.log(f"STAGE features {k + 1}/{n}")
    return out


def spearman(a, b):
    from scipy.stats import spearmanr
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.nanstd(a[m]) == 0 or np.nanstd(b[m]) == 0:
        return None
    return float(spearmanr(a[m], b[m]).correlation)


def site_decodability(X, cohort, subject):
    """P1 protocol (p1_core.site_identifiability) with a train-only median imputer: GroupKFold(5) by participant,
    StandardScaler, LR(C=1, balanced); balanced accuracy of predicting the cohort (grades unused)."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    rec, warned = [], 0
    for tr, va in GroupKFold(n_splits=5).split(X, cohort, subject):
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[tr])
        sc = StandardScaler().fit(imp.transform(X[tr]))
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, class_weight="balanced")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(sc.transform(imp.transform(X[tr])), cohort[tr])
        warned += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        pred = model.predict(sc.transform(imp.transform(X[va])))
        rec.append(np.mean([(pred[cohort[va] == c] == c).mean() for c in np.unique(cohort[va])]))
    return float(np.mean(rec)), int(warned)


def feature_qc(names, B, d, f0, f0_valid, frames, P_stats=None):
    """Label-free QC aggregates and the predeclared exclusion (missing share > 0.30 in any cohort, or no variation)."""
    import biomech_features as F
    out = {"n_rows": d.n, "candidate_names": list(names), "family_of": {n: F.FAMILY_OF[n] for n in names}}
    miss = {}
    for j, n in enumerate(names):
        miss[n] = {FC.COHORTS[c]: FC.rnd(np.isnan(B[d.cohort == c, j]).mean(), 4) for c in range(4)}
    excluded = {}
    for j, n in enumerate(names):
        col = B[:, j]
        if max(miss[n].values()) > EXCLUDE_MISSING_SHARE:
            excluded[n] = "missing_share_gt_0.30_in_a_cohort"
        elif not np.isfinite(col).any() or np.nanstd(col) <= 1e-12:
            excluded[n] = "no_variation"
    final = [n for n in names if n not in excluded]
    dist = {}
    for j, n in enumerate(names):
        dist[n] = {}
        for c in range(4):
            x = B[d.cohort == c, j]
            x = x[np.isfinite(x)]
            dist[n][FC.COHORTS[c]] = None if x.size == 0 else [FC.rnd(v, 4) for v in np.percentile(x, [25, 50, 75])]
    red = {}
    kin_names = None
    try:
        import p1_core as Q
        kin_names = list(Q.KIN_NAMES)
    except Exception:
        kin_names = [f"kin{i}" for i in range(d.kin.shape[1])]
    for j, n in enumerate(names):
        col = B[:, j]
        within = [spearman(col[d.cohort == c], d.speed[d.cohort == c]) for c in range(4)]
        kin_r = [spearman(col, d.kin[:, i]) for i in range(d.kin.shape[1])]
        kin_abs = [abs(r) if r is not None else -1.0 for r in kin_r]
        ik = int(np.argmax(kin_abs))
        e = {"rho_speed_pooled": FC.rnd(spearman(col, d.speed), 3),
             "rho_speed_within_cohort_mean": FC.rnd(np.mean([w for w in within if w is not None]), 3)
             if any(w is not None for w in within) else None,
             "max_abs_rho_kin": FC.rnd(kin_abs[ik], 3), "max_abs_rho_kin_name": kin_names[ik]}
        if P_stats is not None:
            pr = [spearman(col, P_stats[:, i]) for i in range(P_stats.shape[1])]
            e["max_abs_rho_pose_stats"] = FC.rnd(max(abs(r) for r in pr if r is not None), 3)
        red[n] = e
    pairs = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            r = spearman(B[:, a], B[:, b])
            if r is not None and abs(r) >= REDUNDANT_RHO:
                pairs.append([names[a], names[b], FC.rnd(r, 3)])
    fin = [names.index(n) for n in final]
    S = d.speed[:, None]
    site = {}
    for key, X in (("S", S), ("B_final", B[:, fin]), ("S+B_final", np.column_stack([S, B[:, fin]])),
                   ("S+KS", np.column_stack([d.kin, S]))):
        site[key] = dict(zip(("balanced_accuracy", "n_convergence_warnings"), site_decodability(X, d.cohort,
                                                                                                 d.subject)))
    fam_site = {}
    for fam in ("G", "R", "C", "T"):
        idx = [names.index(n) for n in final if F.FAMILY_OF[n] == fam]
        if idx:
            fam_site[fam] = FC.rnd(site_decodability(B[:, idx], d.cohort, d.subject)[0], 4)
    out.update({
        "missing_share_by_cohort": miss, "exclusion_rule": "excluded iff missing share > 0.30 in any cohort or no "
        "variation (label-free; fixed before grade access)", "excluded": excluded, "b_final": final,
        "n_b_final": len(final), "quartiles_by_cohort": dist,
        "f0": {"valid_share_by_cohort": {FC.COHORTS[c]: FC.rnd(f0_valid[d.cohort == c].mean(), 4) for c in range(4)},
               "median_hz_by_cohort": {FC.COHORTS[c]: FC.rnd(np.nanmedian(np.where(f0_valid, f0, np.nan)[d.cohort == c]), 3)
                                       if f0_valid[d.cohort == c].any() else None for c in range(4)}},
        "frames_30hz_quartiles_by_cohort": {FC.COHORTS[c]: [int(v) for v in np.percentile(frames[d.cohort == c],
                                                                                          [25, 50, 75])]
                                            for c in range(4)},
        "redundancy": {"per_feature": red, "pairs_abs_rho_ge_0.90": pairs},
        "site_decodability": {"protocol": "p1_core.site_identifiability + train-only median imputer; chance 0.25",
                              "arms": site, "b_final_by_family": fam_site}})
    return out, final


def run_selection(d, B, b_names, regimes, store, workers, unit_identity, log_every=200):
    """All units (resumable per batch), selection, level-1 fits and assembled outer outputs."""
    import biomech_fit as FF
    seed, alt = FF.seeds()
    X = FF.feature_sets(d.speed, d.kin, B, b_names)
    arms = FF.arm_specs(b_names)
    names = [c[0] for c in FF.grid()]
    units, timings = {}, {}
    batches = [(fs, FF.level2_specs([fs], regimes, names, seed)) for fs in ("S", "SKS", "B", "SB")]
    batches += [(fs, FF.level2_specs([fs], regimes, names, seed, groups=("R3",)))
                for fs in sorted(k for k in X if k.startswith("SB-"))]
    for fs, specs in batches:
        name = f"L2_{fs}"
        cached = FF.load_units(store, name)
        meta_ok = store.exists(f"units/{name}.identity.json") and \
            store.read_json(f"units/{name}.identity.json") == FC.jclean(unit_identity)
        if cached is not None and meta_ok and set(cached) == set(specs):
            units.update(cached)
            FC.log(f"STAGE select batch {name} reused={len(cached)}")
            continue
        t0 = time.time()
        got = FF.run_units(specs, X, regimes, d.vault, workers, progress=log_every)
        timings[name] = time.time() - t0
        FF.save_units(store, name, got)
        store.write_json(f"units/{name}.identity.json", unit_identity)
        units.update(got)
        FC.log(f"STAGE select batch {name} units={len(got)} seconds={timings[name]:.0f}")
    selection = FF.select(units, arms, regimes, d.vault, d.cohort, seed)
    l1 = FF.level1_specs(selection, arms, seed)
    alt_arms = {a: (arms[a][0], arms[a][1], ("R3",)) for a in ("S", "B", "S+B")}
    for s in alt:
        l1 += FF.level1_specs({a: {"R3": selection[a]["R3"]} for a in alt_arms}, alt_arms, s)
    l1 = sorted(set(l1))
    t0 = time.time()
    got = FF.run_units(l1, X, regimes, d.vault, workers, progress=log_every)
    timings["L1"] = time.time() - t0
    units.update(got)
    groups = FF.assemble(selection, arms, regimes, units, d.n, seed)
    for i, s in enumerate(alt, start=1):
        ag = FF.assemble({a: {"R3": selection[a]["R3"]} for a in alt_arms}, alt_arms, regimes, units, d.n, s,
                         seed_tag=f"@s{i}")
        groups["R3"].update(ag["R3"])
    warn = {}
    for k, v in units.items():
        warn[k[0]] = warn.get(k[0], 0) + int(v[1])
    return {"units": units, "selection": selection, "groups": groups, "arms": arms, "timings": timings,
            "warnings_by_feature_set": warn, "n_level2": sum(len(s) for _, s in batches), "n_level1": len(l1)}


def selection_aggregate(sel, arms):
    out, freq = {}, {}
    for arm, per in sel.items():
        out[arm] = {}
        freq[arm] = {}
        for rname, blocks in per.items():
            out[arm][rname] = {str(o): {"config": r["config"], "inner_objective": FC.rnd(r["inner"], 4),
                                        "curve": {c: FC.rnd(v, 4) for c, v in r["curve"].items()}}
                               for o, r in blocks.items()}
            g = "R1" if rname.startswith("R1") else rname
            for r in blocks.values():
                freq[arm].setdefault(g, {}).setdefault(r["config"], 0)
                freq[arm][g][r["config"]] += 1
    return out, freq


FEATURE_FIELDS = ("npz_sha256", "data_digest", "names", "b_final", "excluded")


def run_features(data_dir, store, workers=1):
    """Descriptors of every eligible walk and the label-free exclusion rule. Returns the names kept and excluded."""
    import biomech_features as F
    import sequence_kinematics as K
    if store.exists("features/manifest.json"):
        raise FC.BiomechError("FEATURES_EXIST")
    d = FC.load_data(data_dir, need_grade=False, medication=False)
    _J0[:] = [K.load_smpl()["J0"]]
    _POSES[:] = [(row, ci, np.asarray(pose, dtype=np.float64), float(fps))
                 for row, ci, pose, fps in FC.iter_raw_walks(data_dir, d.speed)]
    return finish_features(d, store, workers)


def finish_features(d, store, workers=1):
    import biomech_features as F
    n = len(_POSES)
    if n != d.n or any(int(d.cohort[p[0]]) != p[1] for p in _POSES):
        raise FC.BiomechError("COHORT_ALIGNMENT")
    B, f0 = np.full((n, len(F.NAMES)), np.nan), np.full(n, np.nan)
    f0v, frames, seen = np.zeros(n, dtype=bool), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=int)
    for _, row, vec, aux in _pool_map(_feat_worker, n, workers):
        B[row], f0[row], f0v[row], frames[row] = vec, aux["f0"], aux["f0_valid"], aux["K"]
        seen[row] += 1
    _POSES.clear()
    if not (seen == 1).all():
        raise FC.BiomechError("FEATURE_COVERAGE")
    qc, final = feature_qc(list(F.NAMES), B, d, f0, f0v, frames, P_stats=d.pstat)
    sha = store.save_npz("features/B_all.npz", {"B": B})
    store.write_json("features/qc.json", qc)
    store.write_json("features/manifest.json", {"npz_sha256": sha, "data_digest": d.digest, "names": list(F.NAMES),
                                                "b_final": final, "excluded": qc["excluded"]})
    return final, qc["excluded"]


def run_select(d, store, workers=1):
    """Nested source-only selection of every arm, outer fits, seal and verification from disk."""
    import biomech_fit as FF
    man = store.read_json("features/manifest.json", FEATURE_FIELDS)
    if man["data_digest"] != d.digest or store.exists("sealed/seal_manifest.json"):
        raise FC.BiomechError("FEATURE_STORE_IDENTITY_OR_SEAL_EXISTS")
    b_names = list(man["b_final"])
    B = store.load_npz("features/B_all.npz", sha=man["npz_sha256"])["B"][:, [man["names"].index(n) for n in b_names]]
    _, k, dig, regimes, _ = FC.recompute_splits(d)
    uid = {"data_digest": d.digest, "split_digest": dig, "feature_store_sha256": man["npz_sha256"], "b_final": b_names}
    r = run_selection(d, B, b_names, regimes, store, workers, uid)
    agg, freq = selection_aggregate(r["selection"], r["arms"])
    store.write_json("selection/selection.json", {"selection": agg, "config_frequency": freq, "k": k,
                                                  "warnings": r["warnings_by_feature_set"]})
    seldoc = {a: {rn: {str(o): v for o, v in per.items()} for rn, per in x.items()} for a, x in r["selection"].items()}
    receipt, _, _ = FF.seal(store, r["groups"], seldoc, dict(uid, n_units=len(r["units"]),
                                                             unit_inventory_sha256=FF.unit_inventory_digest(r["units"])))
    return receipt


def run_score(d, store, counts):
    """One-time scoring: verify the seal from disk, write the marker, release the grades, score."""
    import biomech_fit as FF
    import biomech_score as FS
    receipt, groups, man = FF.verify_seal(store)
    fold, _, dig, _, _ = FC.recompute_splits(d)
    if dig != man["split_digest"] or d.digest != man["data_digest"]:
        raise FC.BiomechError("SEAL_IDENTITY")
    store.sub("score")
    with open(store.root / "score" / "scored.json", "x", encoding="utf-8") as fh:
        fh.write('{"seal_manifest_sha256": "' + receipt["seal_manifest_sha256"] + '"}\n')
    y = d.vault.release(receipt)
    return FS.score(groups, y, d, counts, receipt, {"R1": fold, "R2": fold, "R3": d.cohort})
