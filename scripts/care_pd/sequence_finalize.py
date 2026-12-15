"""Assembly, seal and one-time scoring of the sequence families.

Order: assemble every arm from masked labels, write all predictions to the restricted store with their SHA-256, read
them back from disk and verify them, write a one-time marker, and only then release the held-out grades to the scorer.
The primary family has eight slots (two-sided 99.375% intervals). Slots of methods that were never trained stay in the
divisor and are reported as NOT_RUN. The result holds per-cohort values and stays in the restricted store.
"""
from __future__ import annotations

import time

import numpy as np

import sequence_common as CM
import sequence_units as U

SCORING_CODE = ("sequence_finalize.py", "sequence_scoring.py", "sequence_comparators.py", "sequence_metrics.py")
PRIMARY_SLOTS = ("M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08")
SLOT_FAMILY = {"M02": "M02", "M04": "M04", "M05": "M05a", "M08": "M08"}


def log(msg):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def family_status(ctx, family):
    import sequence_campaign as D
    blk = D.family_block(ctx.store, family)
    if blk:
        return blk["code"]
    units = [u for u in U.enumerate_units(ctx.plan, (family,)) if u.kind != "sentinel"]
    return "COMPLETE" if all(D.unit_state(ctx.store, u) == "done" for u in units) else "INCOMPLETE"


def assemble_neural(ctx, data, family):
    import sequence_pipeline as PL
    plan, store, n = ctx.plan, ctx.store, data.n
    arrs = {k: np.full((n, 3), np.nan) for k in ("native", "central", "xfit", "fused", "fused_LR", "ftarget")}
    seeds = {b: np.full((n, 3), np.nan) for b in range(len(plan.seeds))}
    info = {"e_star": {}, "inner_mean_macro_f1_by_snapshot": {}, "mechanism_B": {}}
    for outer in range(4):
        sel = U.native_selection(store, plan, data, ctx.launch, family, outer)
        rec = store.read_json(f"selection/{family}_o{outer}.json")
        if sel is None or rec is None or rec.get("e_star") != sel["e_star"]:
            raise U.CampaignError(f"SELECTION_NOT_REPRODUCED:{family}:{outer}")
        refits, by_seed = [], {}
        for u in U.refit_units_of(plan, family, outer):
            a, meta = store.load("units", u.uid, U.unit_expect(u, plan, data, ctx.launch))
            if a is None or meta.get("e_star") != sel["e_star"]:
                raise U.CampaignError(f"REFIT_MISSING_OR_WRONG_ESTAR:{u.uid}")
            refits.append({"target": a["target"], "central": a["central"]})
            by_seed.setdefault(u.seed_index, []).append(a["target"])
        y = data.vault.masked_for_outer(outer)
        f = PL.assemble_neural_fold(family, outer, data.cohort, y, data.S_feat(), sel["gens"], refits,
                                    sel["e_star"], sel["inner_mean_macro_f1_by_snapshot"], plan)
        t = f["target_rows"]
        for k in ("native", "central", "xfit", "fused", "fused_LR"):
            arrs[k][t] = f[k]
        ft = np.mean([PL.fusion_features(f["gen_target"][s]) for s in range(3)], axis=0)
        arrs["ftarget"][t] = ft
        for b, lst in by_seed.items():
            seeds[b][t] = PL.ensemble(lst)
        src = np.flatnonzero(data.cohort != outer)
        oof = np.vstack([PL.fusion_features(f["oof"][v]) for v in sorted(f["oof"])])
        info["e_star"][str(outer)] = int(sel["e_star"])
        info["inner_mean_macro_f1_by_snapshot"][str(outer)] = sel["inner_mean_macro_f1_by_snapshot"]
        info["mechanism_B"][str(outer)] = {"mean_target_feature_by_grade_column": ft.mean(axis=0).tolist(),
                                           "mean_oof_feature_by_grade_column": oof.mean(axis=0).tolist(),
                                           "n_source_rows": int(src.size)}
    for k, a in list(arrs.items()) + [(f"native_seed{b}", s) for b, s in seeds.items()]:
        if not np.isfinite(a).all():
            raise U.CampaignError(f"ASSEMBLY_INCOMPLETE:{family}:{k}")
    arrs.update({f"native_seed{b}": s for b, s in seeds.items()})
    return arrs, info


def assemble_m08(ctx, data, setting):
    import sequence_pipeline as PL
    n = data.n
    arrs = {k: np.full((n, 3), np.nan) for k in ("native_raw", "native_pseudo", "xfit", "fused", "fused_LR",
                                                  "ftarget")}
    info = {"alpha_star": {}, "inner_mean_macro_f1_by_alpha": {}, "mechanism_B": {}}
    for outer in range(4):
        a, meta = ctx.store.load("m08", f"{setting[0]}_o{outer}", U.m08_expect(setting, outer, data, ctx.launch))
        if a is None or not {"alpha_star", "inner_mean_macro_f1_by_alpha"} <= set(meta):
            raise U.CampaignError(f"M08_MISSING:{setting[0]}:{outer}")
        t = np.flatnonzero(data.cohort == outer)
        for k in ("native_raw", "native_pseudo", "xfit", "fused", "fused_LR"):
            arrs[k][t] = a[k]
        ft = np.mean([a[f"gen_target_s{s}"] for s in range(3)], axis=0)
        arrs["ftarget"][t] = ft
        oof = np.vstack([a[k] for k in sorted(a) if k.startswith("oof_v")])
        info["alpha_star"][str(outer)] = meta["alpha_star"]
        info["inner_mean_macro_f1_by_alpha"][str(outer)] = meta["inner_mean_macro_f1_by_alpha"]
        info["mechanism_B"][str(outer)] = {"mean_target_feature_by_grade_column": ft.mean(axis=0).tolist(),
                                           "mean_oof_feature_by_grade_column": oof.mean(axis=0).tolist()}
    if not all(np.isfinite(v).all() for v in arrs.values()):
        raise U.CampaignError(f"ASSEMBLY_INCOMPLETE:M08:{setting[0]}")
    return arrs, info


def noise3(data):
    """Speed plus three noise columns (representation_core.noise_columns over all table rows), learner as selected for
    speed."""
    import p1_core as Q
    import sequence_pipeline as PL
    import representation_core as RC
    noise = RC.noise_columns(data.n_table_rows)[data.table_index]
    X = np.column_stack([data.S_feat(), noise])
    out = np.full((data.n, 3), np.nan)
    conf = {c[0]: c for c in Q.CONFIGS}
    for outer in range(4):
        y = data.vault.masked_for_outer(outer)
        src, tgt = np.flatnonzero(data.cohort != outer), np.flatnonzero(data.cohort == outer)
        if (y[src] < 0).any():
            raise U.CampaignError("PROTOCOL_VIOLATION: NOISE3")
        warned = [0]
        out[tgt] = Q.fit_predict_proba(conf[PL.LOCKED_DOWNSTREAM[outer]], X[src], y[src], PL.walk_weights(y[src]),
                                       X[tgt], warned)
    return out


def seal(ctx, data, sealed_arrays, assembly_info, statuses):
    store = ctx.store
    entries = {}
    for name, arrays in sealed_arrays.items():
        meta = store.save("sealed", name, arrays, {"data_digest": data.digest, "group": name})
        entries[name] = meta["npz_sha256"]
    manifest = {"schema": "sequence_seal_v1", "sealed_utc": U._utc(), "data_digest": data.digest,
                "train_code_sha256": ctx.launch["train_code_sha256"],
                "scoring_code_sha256": U.code_hash(SCORING_CODE),
                "groups_npz_sha256": entries, "family_status": statuses, "assembly": assembly_info,
                "label_digest_prefix": data.vault.label_digest()[:12]}
    store.write_json("sealed/seal_manifest.json", manifest)
    m2 = store.read_json("sealed/seal_manifest.json")
    loaded = {}
    for name, sha in m2["groups_npz_sha256"].items():
        a, meta = store.load("sealed", name, {"data_digest": data.digest})
        if a is None or meta["npz_sha256"] != sha:
            raise U.CampaignError(f"SEAL_VERIFY:{name}")
        loaded[name] = a
    receipt = {"sealed": True, "verified_against_disk": True, "manifest_sha256": CM.sha256_file(
        store.root / "sealed" / "seal_manifest.json"), "n_groups": len(loaded)}
    store.ledger("SEALED", "predictions", f"groups={len(loaded)}")
    return receipt, loaded, m2


def finalize(ctx):
    import sequence_scoring as SC
    store = ctx.store
    t0 = time.time()
    marker = store.root / "score" / "scored.json"
    if marker.exists():
        raise U.CampaignError("ALREADY_SCORED")
    rep = store.read_json("replay/replay_receipt.json")
    data = ctx.data(h36m=False, kinematics=False, keep_table=True, medication=True)
    statuses, sealed, ainfo = {}, {}, {}
    for fam in U.GPU_FAMILIES:
        st = family_status(ctx, fam)
        if st == "COMPLETE":
            try:
                arrs, info = assemble_neural(ctx, data, fam)
                sealed[fam], ainfo[fam] = arrs, info
            except U.CampaignError as e:
                st = "INCOMPLETE"
                ainfo[fam] = {"assembly_error": str(e)[:200]}
        statuses[fam] = st
    settings = ctx.m08_settings
    for s in settings:
        key = f"M08_{s[0]}"
        failed = ctx.store.read_json(f"m08/{s[0]}.failed.json")
        if failed:
            statuses[key] = failed["code"]
            continue
        try:
            arrs, info = assemble_m08(ctx, data, s)
            sealed[key], ainfo[key] = arrs, info
            statuses[key] = "COMPLETE"
        except U.CampaignError as e:
            statuses[key] = "INCOMPLETE"
            ainfo[key] = {"assembly_error": str(e)[:200]}
    replay_ok = bool(rep and rep.get("status") == "PARITY_PASS")
    statuses["replay"] = rep["status"] if rep else "NOT_RUN"
    if replay_ok:
        comp, cmeta = store.load("replay", "s_comparator", {"data_digest": data.digest})
        if comp is None:
            replay_ok = False
            statuses["replay"] = "S_COMPARATOR_MISSING"
        else:
            sealed["comparators"] = {"S": comp["S"], "S_LR": comp["S_LR"], "S_NOISE3": noise3(data)}
    receipt, loaded, manifest = seal(ctx, data, sealed, ainfo, statuses)
    with open(marker, "x", encoding="utf-8") as fh:
        fh.write('{"seal_manifest_sha256": "' + receipt["manifest_sha256"] + '"}\n')
    y = data.vault.scoring_labels(receipt)
    log("LABELS_RELEASED_AFTER_SEAL")
    counts = ctx.draw_counts(data)
    ev = SC.Evaluator(y, data.cohort, data.subject, counts)
    nb = ev.n_boot
    hard = lambda p: np.asarray(p).argmax(axis=1)
    results = {}
    common = {"labels": [0, 1, 2], "draw_set": ctx.draw_label, "n_draws": nb,
              "interval_primary": "numpy.percentile(d, [0.3125, 99.6875]) two-sided 99.375% Bonferroni over 8",
              "interval_secondary": "numpy.percentile(d, [2.5, 97.5]) unadjusted 95%",
              "coverage": "participant resampling within the 4 fixed cohorts, conditional on fitted models and "
                          "realised predictions; not seed/refit/selection/new-cohort uncertainty; post hoc on known "
                          "cohorts, no confirmation claim"}
    st_cache = {}

    def stats(key, pred, pw=False):
        k = (key, pw)
        if k not in st_cache:
            st_cache[k] = ev.stats(pred, person=pw)
        return st_cache[k]

    primary = {"estimand": "Delta_i = M(S + E_i) - M(S), macro-F1, equal-cohort mean", "divisor": 8, "slots": {}}
    if replay_ok:
        C = loaded["comparators"]
        S_st = stats("S", hard(C["S"]))
        SLR_st = stats("S_LR", hard(C["S_LR"]))
        N3_st = stats("S_NOISE3", hard(C["S_NOISE3"]))
        results["controls"] = {
            "S": SC.arm_block(S_st, nb), "S_LR": SC.arm_block(SLR_st, nb), "S_NOISE3": SC.arm_block(N3_st, nb),
            "S_NOISE3_minus_S": SC.contrast_block(N3_st, S_st, nb),
            "absent_true_grade_draws_by_cohort": ev.absent_true_grade_draws()}
    for slot in PRIMARY_SLOTS:
        fam = SLOT_FAMILY.get(slot)
        if fam is None:
            primary["slots"][slot] = {"class": "NOT_RUN", "reason": "never trained in the original study"}
            continue
        key = fam if fam != "M08" else "M08_s1_L64"
        st = statuses.get(key)
        if st != "COMPLETE" or not replay_ok:
            primary["slots"][slot] = {"family": fam, "class": st if st != "COMPLETE" else "BLOCKED_PARITY"}
            continue
        g = loaded[key]
        fused_st = stats(key + "_fused", hard(g["fused"]))
        c = SC.contrast_block(fused_st, S_st, nb, primary_metric="macro_f1", metrics=("macro_f1",))["macro_f1"]
        primary["slots"][slot] = {"family": fam, "class": c["M"]["class"], "macro_f1": c}
    results["primary"] = primary
    for key, g in loaded.items():
        if key == "comparators":
            continue
        m08 = key.startswith("M08")
        nat_hard = hard(g["native_raw"]) if m08 else hard(g["native"])
        nat_prob = g["native_pseudo"] if m08 else g["native"]
        arms = {"fused": hard(g["fused"]), "fused_LR": hard(g["fused_LR"]), "native": nat_hard,
                "xfit": hard(g["xfit"])}
        if not m08:
            arms["central"] = hard(g["central"])
        sec = {"family": key, "arms": {}, "contrasts": {}}
        for a, pred in arms.items():
            sec["arms"][a] = SC.arm_block(stats(f"{key}_{a}", pred), nb)
        if replay_ok:
            sec["contrasts"]["fused_minus_S"] = SC.contrast_block(stats(f"{key}_fused", arms["fused"]), S_st, nb)
            sec["contrasts"]["native_minus_S"] = SC.contrast_block(stats(f"{key}_native", nat_hard), S_st, nb)
            sec["contrasts"]["xfit_minus_S"] = SC.contrast_block(stats(f"{key}_xfit", arms["xfit"]), S_st, nb)
            sec["contrasts"]["fused_LR_minus_S_LR"] = SC.contrast_block(stats(f"{key}_fused_LR", arms["fused_LR"]),
                                                                        SLR_st, nb)
            sec["contrasts"]["fused_minus_S_pw_eval"] = SC.contrast_block(
                stats(f"{key}_fused", arms["fused"], pw=True), stats("S", hard(C["S"]), pw=True), nb,
                metrics=("macro_f1",))
        if not m08:
            sec["contrasts"]["central_minus_native"] = SC.contrast_block(stats(f"{key}_central", arms["central"]),
                                                                         stats(f"{key}_native", nat_hard), nb)
            sec["seed_sensitivity_native"] = SC.per_seed_range(
                ev, [hard(g[k]) for k in sorted(g) if k.startswith("native_seed")])
        sec["label_free_diagnostics"] = {
            "spearman_native": SC.label_free_spearman(nat_prob, data.cohort, data.speed, data.duration),
            "spearman_fused": SC.label_free_spearman(g["fused"], data.cohort, data.speed, data.duration),
            "site_identifiability_fusion_features": SC.site_identifiability(g["ftarget"], data.cohort, data.subject),
            "mechanism_B": ainfo[key]["mechanism_B"]}
        sec["selection_source_only"] = {k: v for k, v in ainfo[key].items() if k != "mechanism_B"}
        results[f"secondary_{key}"] = sec
    m08_seed = {}
    for s in ("s1_L64", "s2_L64", "s3_L64"):
        k = f"M08_{s}"
        if k in loaded:
            m08_seed[s] = {a: float(np.mean(stats(f"{k}_{a}", hard(loaded[k][a] if a != "native" else
                                                                  loaded[k]["native_raw"]))["macro_f1"][0]))
                           for a in ("fused", "native")}
    results["m08_transform_seed_range"] = m08_seed
    if replay_ok and data.medication is not None:
        b = data.cohort == 1
        probas = {"S": C["S"][b]}
        for key, g in loaded.items():
            if key in ("comparators",) or (key.startswith("M08") and key != "M08_s1_L64"):
                continue
            probas[f"{key}_fused"] = g["fused"][b]
        occ = SC.bmclab_occasion(y[b], data.subject[b], [m for m in data.medication], probas)
        import sequence_comparators as RP
        occ["estimands"] = {a: {RP.R8_ALIAS[k]: v for k, v in e.items()} for a, e in occ["estimands"].items()}
        occ["contrasts_vs_S"] = {a: {RP.R8_ALIAS[k]: v for k, v in e.items()} for a, e in occ["contrasts_vs_S"].items()}
        occ["estimand_alias"] = {v: k for k, v in RP.R8_ALIAS.items()}
        results["bmclab_occasion_grain"] = occ
    if rep:
        results["replay"] = {k: v for k, v in rep.items() if k not in ("data_digest", "utc_start")}
    results["inventory"] = {"family_status": statuses, "seal_manifest_sha256": receipt["manifest_sha256"],
                            "scoring_code_sha256": manifest["scoring_code_sha256"],
                            "train_code_sha256": manifest["train_code_sha256"],
                            "seconds": round(time.time() - t0, 1)}
    store.ledger("FINALIZED", "results", f"parts={len(results)}")
    return SC.jsafe({"schema": "sequence_result_v1", "common": common, "body": results})
