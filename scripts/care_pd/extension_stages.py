"""Fit and score stages of the benchmark and the three ordinal searches.

Each analysis has fit_<name>(t, store, ...) and score_<name>(t, store, receipt, ...). A fit runs the nested source-only
kernels on labels behind the firewall, runs the label and feature mutation receipts, compares its anchor with the
benchmark result, and seals every held-out prediction. It seals nothing when a check fails. A score verifies the seal from
disk, sets the one-time marker, and calls the scoring kernel. Upstream results are the caller's own:

  P0 -> P1 -> benchmark -> search1 -> multiobjective
                        -> search2
"""
from __future__ import annotations

import re

import numpy as np

import common as C
import extension_context as E
import search_constants as K

ANALYSES = ("benchmark", "search1", "search2", "multiobjective")
BENCH_ARM = {"T3": "A0_P1_REPLAY", "T4": "A1_G3IN_OFFICIAL"}
_CTX = {}


def _columns(t):
    return {"X": t["speed"][:, None].astype(float), "label": t["label"], "cohort": t["cohort"], "subject": t["subject"]}


def _pool(fn, t, tasks, workers):
    _CTX.update(_columns(t))
    try:
        return dict(zip(tasks, E.run_tasks(fn, tasks, workers)))
    finally:
        _CTX.clear()


def _all_true(x):
    if isinstance(x, dict):
        return bool(x) and all(_all_true(v) for v in x.values())
    return x is True


def _finish(store, files, digest, checks, meta):
    return {"status": "SEALED", "data_digest": digest, "checks": checks,
            "seal_manifest_sha256": E.seal(store, files, digest, meta)}


def _blocked(digest, checks):
    return {"status": "BLOCKED_FIT_CHECK_FAILED_NOTHING_SEALED", "data_digest": digest, "checks": checks}


def _refuse_refit(store):
    """Called only when no fit receipt exists. Files of an interrupted fit are never overwritten."""
    if store.exists(E.SCORED):
        raise E.Refused("ALREADY_SCORED")
    if store.exists("sealed"):
        raise E.Refused("UNFINISHED_FIT_FOUND: nothing was scored; delete the folder " + str(store.root) + " and run again")


# ================================================================================================ benchmark
def fit_benchmark(t, store, workers=1):
    import benchmark_core as CORE
    _refuse_refit(store)
    c, digest = _columns(t), E.data_digest(t)
    spy = []
    folds, n_warn = CORE.run_all(c["X"], c["label"], c["cohort"], c["subject"], len(C.COHORTS), spy=spy)
    rng = np.random.default_rng([K.SEED_BOOT, 99])
    mutation = {n: CORE.mutation_check(c["X"], c["label"], c["cohort"], c["subject"], ci, rng,
                                       reference={a: folds[a][ci] for a in CORE.ARMS})
                for ci, n in enumerate(C.COHORTS)}
    checks = {"target_never_in_source": all(r[1] not in r[4] for r in spy if r[0] == "outer"),
              "label_mutation_independence": mutation}
    if not _all_true(checks):
        return _blocked(digest, checks)
    files = {}
    for arm in CORE.ARMS:
        for ci in range(len(C.COHORTS)):
            f, rel = folds[arm][ci], f"sealed/{arm}__{ci}.npz"
            files[rel] = store.save_npz(rel, {"proba": f["proba"], "selected": np.array([f["selected"]]),
                                              "inner": f["inner"]})
    return _finish(store, files, digest, checks, {"arms": list(CORE.ARMS), "n_convergence_warnings": n_warn})


def score_benchmark(t, store, receipt, p1, n_boot=None):
    import benchmark_core as CORE
    import benchmark_score as S
    man = E.open_seal(store, receipt["seal_manifest_sha256"], E.data_digest(t))
    sealed = {arm: [] for arm in CORE.ARMS}
    for arm in CORE.ARMS:
        for ci in range(len(C.COHORTS)):
            rel = f"sealed/{arm}__{ci}.npz"
            z = store.load_npz(rel, man["files"][rel])
            sealed[arm].append({"proba": z["proba"], "selected": int(z["selected"][0]), "inner": z["inner"]})
    E.begin_score(store, receipt["seal_manifest_sha256"])
    res = S.score(t, sealed, p1, list(C.COHORTS), CORE.CONFIGS, n_boot or K.N_BOOT, K.SEED_BOOT)
    res["fit"] = {
        "selected_candidate": {a: {n: CORE.CONFIGS[sealed[a][c]["selected"]][0] for c, n in enumerate(C.COHORTS)}
                               for a in CORE.ARMS},
        "inner_source_only_mean_objective": {
            a: {n: {cfg[0]: E.rnd(v) for cfg, v in zip(CORE.CONFIGS, sealed[a][c]["inner"].mean(axis=1))}
                for c, n in enumerate(C.COHORTS)} for a in CORE.ARMS}}
    return res


# ================================================================================================ search I
def _task_search1(task):
    import benchmark_core as FBC
    import search1_core as CORE
    kind, T = task
    X, lab, coh, sub = _CTX["X"], _CTX["label"], _CTX["cohort"], _CTX["subject"]
    spy = []
    if kind == "main":
        out = CORE.run_outer(X, CORE.firewall_labels(lab, coh, T), coh, sub, T, spy=spy)
    elif kind == "mutation":
        out = CORE.mutation_fold(X, lab, coh, sub, T, K.SEED_MUTATION)
    else:
        out = FBC.run_fold("A1_G3IN_OFFICIAL", X, CORE.firewall_labels(lab, coh, T, FBC.FIREWALL), coh, sub, T)
    return out, spy


def _spy_ok(spy):
    """No training set ever contains the held-out cohort, nor the inner validation cohort it is scored on."""
    return bool(spy) and all(r[1] not in r[3] and not (r[0] == "inner" and r[2] in r[3]) for r in spy)


def fit_search1(t, store, bench, workers=1):
    import search1_core as CORE
    import search1_recipes as R
    _refuse_refit(store)
    digest = E.data_digest(t)
    res = _pool(_task_search1, t, [(k, T) for T in range(len(C.COHORTS)) for k in ("main", "mutation", "anchor")], workers)
    p1 = [r["id"] for r in R.RECIPES if r["family"] == "F1"]
    cfgs = [R.BY_ID[rid]["generator"].split(":")[1] for rid in p1]
    sel_ref = bench["fit"]["selected_candidate"]["A1_G3IN_OFFICIAL"]
    inner_ref = bench["fit"]["inner_source_only_mean_objective"]["A1_G3IN_OFFICIAL"]
    checks = {"firewall_spy": {}, "label_mutation_independence": {}, "anchor_replay": {}, "every_selector_has_a_recipe": {}}
    for T, n in enumerate(C.COHORTS):
        m, spy = res[("main", T)]
        ref = res[("anchor", T)][0]
        a1 = m["selection"]["A1_ANCHOR"]["selected"]
        checks["firewall_spy"][n] = _spy_ok(spy)
        checks["label_mutation_independence"][n] = CORE.same_fold(m, res[("mutation", T)][0])
        checks["anchor_replay"][n] = {
            "inner_bitwise": bool(np.array_equal(m["inner"][:len(p1), :, 1], ref["inner"])),
            "heldout_bitwise": bool(np.array_equal(m["P_T"][:len(p1)], ref["proba"])),
            "selection": a1 == p1[int(ref["selected"])],
            "selection_equals_benchmark_result": a1 is not None and R.BY_ID[a1]["generator"].split(":")[1] == sel_ref[n],
            "inner_means_equal_benchmark_result":
                {c: E.rnd(v) for c, v in zip(cfgs, m["inner"][:len(p1), :, 1].mean(axis=1))} == inner_ref[n]}
        checks["every_selector_has_a_recipe"][n] = all(v["selected"] is not None for v in m["selection"].values())
    if not _all_true(checks):
        return _blocked(digest, checks)
    files = {}
    for T in range(len(C.COHORTS)):
        _seal_fold(store, files, f"sealed/fold_{T}", res[("main", T)][0],
                   ("P_T", "H_T", "inner", "inner_conf", "ok_inner", "cap_inner", "has3_inner", "ok_final", "cap_final"))
    return _finish(store, files, digest, checks, {"recipe_ids": list(R.RECIPE_IDS)})


def _seal_fold(store, files, stem, m, keys, selection=None):
    files[stem + ".npz"] = store.save_npz(stem + ".npz", {k: m[k] for k in keys})
    files[stem + ".json"] = store.save_json(stem + ".json", {
        "ids": m["ids"], "sources": m["sources"], "selection": selection or m["selection"], "reasons": m["reasons"],
        "meta": m["meta"]})


def _open_folds(store, man, stem, ids):
    folds = []
    for T in range(len(C.COHORTS)):
        rel = f"{stem}_{T}"
        z = store.load_npz(rel + ".npz", man["files"][rel + ".npz"])
        j = store.load_json(rel + ".json", man["files"][rel + ".json"])
        if j["ids"] != ids:
            raise C.SourceError("SEALED_RECIPE_ORDER")
        sel = {a: v["selected"] for a, v in j["selection"].items()}
        if any(v is None for v in sel.values()):
            raise C.SourceError("SEALED_SELECTION_WITHOUT_RECIPE")
        folds.append({"P": z["P_T"], "H": z["H_T"], "selection": sel})
    return {"ids": ids, "folds": folds}


def score_search1(t, store, receipt, bench, n_boot=None):
    import search1_score as S
    man = E.open_seal(store, receipt["seal_manifest_sha256"], E.data_digest(t))
    sealed = _open_folds(store, man, "sealed/fold", man["recipe_ids"])
    E.begin_score(store, receipt["seal_manifest_sha256"])
    return S.score(t, sealed, bench, bench["fit"]["selected_candidate"]["A1_G3IN_OFFICIAL"], list(C.COHORTS),
                   n_boot or K.N_BOOT, K.SEED_BOOT, K.SMALL_CELL)


# ================================================================================================ search II
def _task_search2(task):
    import search2_core as CORE
    kind, T = task
    X, lab, coh, sub = _CTX["X"], _CTX["label"], _CTX["cohort"], _CTX["subject"]
    spy = []
    y = CORE.firewall_labels(lab, coh, T)
    if kind == "main":
        out = CORE.run_fold(X, y, coh, sub, T, spy=spy)
    elif kind == "labelmut":
        rng = np.random.default_rng([K.SEED_BOOT, 101, T])
        y[coh == T] = rng.integers(0, 4, int((coh == T).sum()))
        out = CORE._fold_core(X, y, coh, sub, T)
    else:
        rows = np.flatnonzero(coh == T)
        Xp = X.copy()
        Xp[rows[:rows.size // 2]] += 3.5
        out = CORE.run_fold(Xp, y, coh, sub, T)
    return out, spy


SEARCH2_ARRAYS = ("proba", "pred", "inner_f1_all", "inner_f1_012", "inner_fixed_f1", "inner_qwk", "eligible", "src_pred3_counts")


def fit_search2(t, store, bench, workers=1):
    import search2_core as CORE
    import search2_models as MOD
    from search2_score import P1_RECIPE_TO_NAME
    _refuse_refit(store)
    digest = E.data_digest(t)
    res = _pool(_task_search2, t, [(k, T) for T in range(len(C.COHORTS)) for k in ("main", "labelmut", "featmut")], workers)
    checks = {"target_never_in_source": {}, "label_mutation_independence": {}, "feature_mutation_independence": {},
              "anchor_equals_benchmark_result": {}}
    sel_ref = bench["fit"]["selected_candidate"]["A1_G3IN_OFFICIAL"]
    inner_ref = bench["fit"]["inner_source_only_mean_objective"]["A1_G3IN_OFFICIAL"]
    p1 = [P1_RECIPE_TO_NAME[r.recipe_id] for r in MOD.RECIPES[:6]]
    for T, n in enumerate(C.COHORTS):
        (a, spy), b, f = res[("main", T)], res[("labelmut", T)][0], res[("featmut", T)][0]
        half = a["pred"].shape[1] // 2
        source_side = ("inner_f1_all", "inner_f1_012", "inner_fixed_f1", "inner_qwk", "eligible", "src_pred3_counts")
        checks["target_never_in_source"][n] = bool(spy) and all(r[1] not in r[4] for r in spy)
        checks["label_mutation_independence"][n] = bool(all(np.array_equal(a[k], b[k]) for k in SEARCH2_ARRAYS)
                                                        and a["selected"] == b["selected"])
        checks["feature_mutation_independence"][n] = bool(
            all(np.array_equal(a[k], f[k]) for k in source_side) and a["selected"] == f["selected"]
            and np.array_equal(a["proba"][:, half:], f["proba"][:, half:]) and np.array_equal(a["pred"][:, half:], f["pred"][:, half:]))
        means = a["inner_f1_012"].mean(axis=1)
        checks["anchor_equals_benchmark_result"][n] = bool(
            p1[a["selected"]["A1_ANCHOR"]] == sel_ref[n]
            and all(abs(float(means[r]) - inner_ref[n][p1[r]]) <= 1e-6 for r in range(6)))
    if not _all_true(checks):
        return _blocked(digest, checks)
    files = {}
    for T in range(len(C.COHORTS)):
        m, rel = res[("main", T)][0], f"sealed/fold_{T}.npz"
        files[rel] = store.save_npz(rel, {**{k: m[k] for k in SEARCH2_ARRAYS},
                                          "selected": np.array([m["selected"][a] for a in CORE.ARMS], dtype=np.int64)})
    files["sealed/fit_diagnostics.json"] = store.save_json("sealed/fit_diagnostics.json", {
        n: {r.recipe_id: res[("main", T)][0]["diag"][i] for i, r in enumerate(MOD.RECIPES)} for T, n in enumerate(C.COHORTS)})
    return _finish(store, files, digest, checks, {"arms": list(CORE.ARMS), "recipe_ids": [r.recipe_id for r in MOD.RECIPES]})


def score_search2(t, store, receipt, bench, n_boot=None):
    import search2_core as CORE
    import search2_score as S
    man = E.open_seal(store, receipt["seal_manifest_sha256"], E.data_digest(t))
    if man["arms"] != list(CORE.ARMS):
        raise C.SourceError("SEALED_ARM_ORDER")
    sealed = []
    for T in range(len(C.COHORTS)):
        z = store.load_npz(f"sealed/fold_{T}.npz", man["files"][f"sealed/fold_{T}.npz"])
        sealed.append({**{k: z[k] for k in SEARCH2_ARRAYS}, "selected": {a: int(z["selected"][i]) for i, a in enumerate(CORE.ARMS)}})
    E.begin_score(store, receipt["seal_manifest_sha256"])
    return S.score(t, sealed, bench, bench["fit"], list(C.COHORTS), n_boot or K.N_BOOT, K.SEED_BOOT)


# ================================================================================================ multi-objective
MO_KINDS = ("S1:main", "T4:main", "S1:labelmut", "T4:labelmut", "S1:featmut", "T4:featmut", "T3:main", "T3:labelmut",
            "T3:featmut", "A0:ref", "A1:ref")


def _task_multiobjective(task):
    import benchmark_core as FBC
    import multiobjective_core as CORE
    import search1_core as FOC
    kind, T = task
    X, lab, coh, sub = _CTX["X"], _CTX["label"], _CTX["cohort"], _CTX["subject"]
    fam, _, what = kind.partition(":")
    spy = []
    if fam in ("T3", "T4"):
        if what == "main":
            out = CORE.run_outer(fam, X, CORE.firewall_labels(lab, coh, T), coh, sub, T, spy=spy)
        elif what == "labelmut":
            out = CORE.label_mutation_fold(fam, X, lab, coh, sub, T, K.SEED_LABEL_MUT)
        else:
            out = CORE.run_outer(fam, CORE.feature_mutation_X(X, coh, T, K.SEED_FEATURE_MUT),
                                 CORE.firewall_labels(lab, coh, T), coh, sub, T)
    elif fam == "S1":
        if what == "main":
            out = FOC.run_outer(X, FOC.firewall_labels(lab, coh, T), coh, sub, T, spy=spy)
        elif what == "labelmut":
            out = FOC.mutation_fold(X, lab, coh, sub, T, K.SEED_LABEL_MUT)
        else:
            out = FOC.run_outer(CORE.feature_mutation_X(X, coh, T, K.SEED_FEATURE_MUT),
                                FOC.firewall_labels(lab, coh, T), coh, sub, T)
    else:
        out = FBC.run_fold(BENCH_ARM["T3" if fam == "A0" else "T4"], X, FBC.firewall_labels(lab, coh, T, FBC.FIREWALL), coh,
                           sub, T)
    return out, spy


def duplicate_pairs():
    """T4 recipes that are exact duplicates of a search I recipe, read from the registry annotations."""
    import multiobjective_recipes as R
    out = {}
    for r in R.RECIPES["T4"]:
        m = re.search(r"search I (R\d\d)", r["duplicate_of"] or "")
        if m:
            out[r["id"]] = m.group(1)
    return out


def _same_source_side(a, b):
    """Feature mutation of the search I replay: everything fitted on source rows must be bitwise identical."""
    return bool(np.array_equal(a["inner"], b["inner"], equal_nan=True) and np.array_equal(a["inner_conf"], b["inner_conf"])
                and np.array_equal(a["ok_inner"], b["ok_inner"]) and np.array_equal(a["cap_inner"], b["cap_inner"])
                and np.array_equal(a["cap_final"], b["cap_final"]) and a["has3_final"] == b["has3_final"]
                and {k: v["selected"] for k, v in a["selection"].items()} == {k: v["selected"] for k, v in b["selection"].items()}
                and a["meta"] == b["meta"])


def fit_multiobjective(t, store, bench, search1, workers=1):
    import benchmark_metrics as M
    import multiobjective_core as CORE
    import multiobjective_recipes as R
    import search1_core as FOC
    _refuse_refit(store)
    digest, names = E.data_digest(t), list(C.COHORTS)
    res = _pool(_task_multiobjective, t, [(k, T) for k in MO_KINDS for T in range(len(names))], workers)
    inner_fn, pairs = {"T3": M.legacy_p1_macro_f1, "T4": M.official_f1_012}, duplicate_pairs()
    checks = {"firewall_spy": {}, "label_mutation_independence": {}, "feature_mutation_independence": {}, "anchor_replay": {},
              "temperature_keeps_argmax": {}, "search1_replay_selections": {}, "duplicates_bitwise_equal_search1": {}}
    for T, n in enumerate(names):
        for task in ("T3", "T4"):
            key = f"{task}:{n}"
            m, spy = res[(f"{task}:main", T)]
            checks["firewall_spy"][key] = _spy_ok(spy)
            checks["label_mutation_independence"][key] = CORE.same_fold(m, res[(f"{task}:labelmut", T)][0])
            checks["feature_mutation_independence"][key] = CORE.same_fold(m, res[(f"{task}:featmut", T)][0], outputs=False)
            checks["temperature_keeps_argmax"][key] = m["temp_argmax_invariant_all"] is True
            ref = res[("A0:ref" if task == "T3" else "A1:ref", T)][0]
            p1 = m["ids"][:6]
            cfgs = [R.BY_ID[rid]["generator"].split(":")[1] for rid in p1]
            inner = np.asarray(inner_fn[task](m["inner_conf"][:6]), dtype=float)
            k = ref["proba"].shape[-1]
            checks["anchor_replay"][key] = {
                "inner_bitwise": bool(np.array_equal(inner, ref["inner"])),
                "heldout_bitwise": bool(np.array_equal(m["P_T"][:6, :, :k], ref["proba"]) and np.all(m["P_T"][:6, :, k:] == 0)),
                "fits_valid": bool(m["ok_inner"][:6].all() and m["ok_final"][:6].all()),
                "selection": m["anchor_engine"] == p1[int(ref["selected"])],
                "selection_equals_benchmark_result": R.BY_ID[m["anchor_engine"]]["generator"].split(":")[1]
                == bench["fit"]["selected_candidate"][BENCH_ARM[task]][n],
                "inner_means_equal_benchmark_result": {c: E.rnd(v) for c, v in zip(cfgs, inner.mean(axis=1))}
                == bench["fit"]["inner_source_only_mean_objective"][BENCH_ARM[task]][n]}
        c, spy = res[("S1:main", T)]
        checks["firewall_spy"]["S1:" + n] = _spy_ok(spy)
        checks["label_mutation_independence"]["S1:" + n] = FOC.same_fold(c, res[("S1:labelmut", T)][0])
        checks["feature_mutation_independence"]["S1:" + n] = _same_source_side(c, res[("S1:featmut", T)][0])
        checks["search1_replay_selections"][n] = {a: v["selected"] for a, v in c["selection"].items()} \
            == {a: by[n] for a, by in search1["selected_recipe"].items()}
        m4 = res[("T4:main", T)][0]
        p4, pc = {r: i for i, r in enumerate(m4["ids"])}, {r: i for i, r in enumerate(c["ids"])}
        checks["duplicates_bitwise_equal_search1"][n] = {
            f"{a}={b}": bool(all(np.array_equal(m4[k][p4[a]], c[k][pc[b]]) for k in ("P_T", "H_T", "inner_conf", "ok_inner"))
                             and bool(m4["ok_final"][p4[a]]) == bool(c["ok_final"][pc[b]])) for a, b in pairs.items()}
    if not _all_true(checks):
        return _blocked(digest, checks)
    files, keys = {}, ("P_T", "H_T", "inner_conf", "ok_inner", "cap_inner", "ok_final", "cap_final")
    for T in range(len(names)):
        for task in ("T3", "T4"):
            m = res[(f"{task}:main", T)][0]
            ref = res[("A0:ref" if task == "T3" else "A1:ref", T)][0]
            sel = {"ANCHOR": {"selected": m["ids"][int(ref["selected"])], "fallback": None}, **m["selection"]}
            _seal_fold(store, files, f"sealed/{task}_fold_{T}", m, keys, sel)
        _seal_fold(store, files, f"sealed/S1_fold_{T}", res[("S1:main", T)][0], keys + ("inner",))
    return _finish(store, files, digest, checks, {"recipe_ids": R.RECIPE_IDS, "search1_recipe_ids": res[("S1:main", 0)][0]["ids"]})


def score_multiobjective(t, store, receipt, bench, search1, p1, n_boot=None):
    import multiobjective_score as S
    man = E.open_seal(store, receipt["seal_manifest_sha256"], E.data_digest(t))
    sealed = {task: _open_folds(store, man, f"sealed/{task}_fold", man["recipe_ids"][task]) for task in ("T3", "T4")}
    sealed["S1"] = _open_folds(store, man, "sealed/S1_fold", man["search1_recipe_ids"])
    E.begin_score(store, receipt["seal_manifest_sha256"])
    return S.score(t, sealed, {"benchmark": bench, "search1": search1, "p1": p1}, list(C.COHORTS), n_boot or K.N_BOOT,
                   K.SEED_BOOT, K.SMALL_CELL)


# ================================================================================================ summaries
def parity_ok(name, res):
    if name == "benchmark":
        return {"benchmark_reproduces_p1": bool(res["parity"]["ok"])}
    if name == "search1":
        return {"anchor_reproduces_benchmark": bool(res["anchor_parity"]["ok"])}
    if name == "search2":
        return {"anchor_reproduces_benchmark": bool(res["parity"]["ok"])}
    return {{"T3": "t3_anchor_reproduces_benchmark_and_p1", "T4": "t4_anchor_reproduces_benchmark",
             "S1": "search1_replay_reproduces_search1"}[k]: bool(v["ok"]) for k, v in res["parity"].items()}


GRADE3_VALUES = ("recall_g3", "grade3_f1", "worst_class_sensitivity", "utility_o6", "pred3_share_all")
GRADE3_VERDICT_FIELDS = ("g3_preserved", "guards_established")


def _without_grade3(arms):
    """Arms without every value that states the sensitivity, F1 or predicted share of grade 3 alone, or that can be equal
    to it. Few participants hold grade 3, so these values stay in the restricted result."""
    return {a: {m: v for m, v in row.items() if m not in GRADE3_VALUES} for a, row in E.summary_arms(arms).items()}


def _hides_grade3(member):
    """Contrast names are '<task>:<objective>:<kind>[:<metric>]' or '<task>:<metric>'. Objectives O5 and O6 of the
    four-grade task are measured with values of GRADE3_VALUES."""
    parts = member.split(":")
    if parts[0] != "T4":
        return False
    direct = parts[-1] in GRADE3_VALUES
    return direct or (len(parts) == 3 and parts[1] in ("O5", "O6") and parts[2].startswith("vs_"))


def _decision(task, objective, d):
    if task == "T4" and objective in ("O5", "O6"):
        return {"intended_metric": d["intended_metric"], "verdict": "WITHHELD_GRADE3_VALUE"}
    hidden = GRADE3_VERDICT_FIELDS if task == "T4" else ()
    return {k: v for k, v in d.items() if isinstance(v, (str, bool, float, type(None))) and k not in hidden}


def summarize(name, res):
    """Equal-cohort values only. Per-cohort values, confusions, selections by cohort, per-recipe values, oracle
    values and values about grade 3 alone stay in the restricted result."""
    out = {"status": res["status"], "parity": parity_ok(name, res)}
    if res["status"] != "SCORED":
        return out
    if name == "multiobjective":
        out["tasks"] = {k: v["status"] if v["status"] != "SCORED" else
                        {**_without_grade3(v["arms"]), "withheld": list(GRADE3_VALUES)} if k == "T4" else E.summary_arms(v["arms"])
                        for k, v in res["tasks"].items()}
        out["families"] = {k: {"level": E.rnd(v.get("level", v.get("one_sided_alpha_each"))), "n": v["n"],
                               "multiplicity": v["multiplicity"],
                               "members": {m: "WITHHELD_GRADE3_VALUE" if _hides_grade3(m) else b
                                           for m, b in E.summary_contrasts(v["members"]).items()}}
                           for k, v in res["families"].items()}
        out["decisions"] = {k: {o: _decision(k, o, d) for o, d in v.items()} for k, v in res["decisions"].items()}
        return out
    out["arms"] = _without_grade3(res["arms"])
    out["contrasts"] = E.summary_contrasts(res["contrasts"])
    if name == "search1":
        out["decision"] = res["decision"]
    if name == "search2":
        out["verdict"] = {k: v for k, v in res["verdict"].items() if k not in GRADE3_VERDICT_FIELDS}
    return out
