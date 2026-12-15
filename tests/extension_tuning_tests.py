#!/usr/bin/env python3
"""Synthetic tests of the bounded tuning analysis: folds, search manifest, staged selection, seal and score (CPU only).

A reduced manifest runs through the production stages with a toy network. Every number here is fabricated and is
never evidence.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "care_pd"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import p1_core as Q  # noqa: E402
import p1_smoke_tests as T1  # noqa: E402

Q.CONFIGS = T1.FAST          # shrunk tree learners; set before the modules that copy the list are imported
import extension_fixtures as F  # noqa: E402
import run_tuning as RT  # noqa: E402
import sequence_campaign as D  # noqa: E402
import sequence_common as CM  # noqa: E402
import sequence_pipeline as PL  # noqa: E402
import sequence_store as ST  # noqa: E402
import sequence_units as U  # noqa: E402
import tuning_campaign as CP  # noqa: E402
import tuning_common as DC  # noqa: E402
import tuning_manifest as M  # noqa: E402
import tuning_readout as RD  # noqa: E402
import tuning_reference as SEQ  # noqa: E402
import tuning_score as SCO  # noqa: E402
import tuning_select as SL  # noqa: E402
import tuning_splits as SP  # noqa: E402
import tuning_train as T  # noqa: E402
import tuning_units as UN  # noqa: E402

torch.set_num_threads(1)
FAILS = []
ALPHAS = [1000.0, 10.0, 1.0, 0.1]
P1_NAMES = [c[0] for c in Q.CONFIGS]
TAB = P1_NAMES + ["LR_C10", "LR_C01"]


def check(cond, name):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        FAILS.append(name)


def refused(fn, text=""):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except (DC.TuningError, ST.CampaignError, CM.PreflightError, SystemExit, RuntimeError, ValueError) as e:
        return text in str(e)
    return False


def small(cfg):
    c = json.loads(json.dumps(cfg))
    c.update(e_max=2, snapshots=[1, 2], batch=8, model={"base": 8})
    if c["sched"]["kind"] == "warmup_step":
        c["sched"].update(warmup=1, milestones=[1, 2])
    if c["sched"]["kind"] == "warmup_cosine_iter":
        c["sched"].update(warmup=1)
    return c


def reduced_manifest(k, split_digest, data_digest):
    """Same structure and staging rules as the real manifest, with one toy network, MultiROCKET and eight stackers."""
    d = T.derive
    units = {"M02": {"REF": small(T.REF["M02"]), "G1": small(d("M02", "G1", opt=M._sgd(0.05, 2e-3), loss=M.LS)),
                     "B1": small(d("M02", "B1", opt=M._adamw(1e-3, 0.05), sched=M.COS))},
             "M08": {"s1_L64": {"kind": "m08", "L": 64, "seed": 20261201, "alphas": ALPHAS, "sub_fraction": 0.25, "sub_seed": 20261231}}}
    tab = {n: {"kind": "tab", "config": n} for n in TAB}
    units.update({tf: {n: dict(v) for n, v in tab.items() if tf == "S" or n in P1_NAMES} for tf in UN.TABULAR})
    cands = {"M02": M._cands(units, "M02"),
             "M08": {"REF": {"unit": "s1_L64", "grid": [1000.0, 10.0, 0.1]}, "X64": {"unit": "s1_L64", "grid": ALPHAS},
                     "SUB": {"unit": "s1_L64", "grid": [1000.0, 10.0, 0.1], "arr": "sub"}}}
    cands.update({tf: {n: {"unit": n, "grid": [0]} for n in units[tf]} for tf in UN.TABULAR})
    full, cover = {r: "full" for r in ("R1", "R2", "R3")}, {"R1": "cover", "R2": "cover", "R3": "full"}
    return {"units": units, "candidates": cands, "tiers": {"M02": {"all": ["G1"], "r3": ["B1"]}}, "full_l2": {"M02": ["G1"]},
            "expansions": {"M02": {}}, "tuned_candidates": {"M08": ["REF", "X64"]}, "sensitivity_candidates": {"M08": ["SUB"]},
            "gen_candidates": {"M02": ["G1"], "M08": ["X64"]}, "alt_generator": {"M02": ["G1", 2]},
            "gen_key": {"M02": 2, "M08": 1.0}, "selection": {"M02": "staged", "M08": "argmax"},
            "inner_design": {"M02": "cycle", "M08": "full"}, "screen_design": {"M02": "cycle"},
            "l3": {"M02": cover, "M08": full, "S": full}, "l3_units": {"M02": ["G1"], "M08": ["s1_L64"], "S": TAB},
            "r3_new_ref_l2": ["M02"], "seeds": {"M02": {"final": [0], "confirm": [0, 1]}, "M08": {"final": [0], "confirm": [0]}},
            "regimes": ["R3", "R1c0"], "pilot_units": [], "skipped": [], "k": int(k), "split_digest": split_digest,
            "data_digest": data_digest}


def test_manifest():
    units, grid, tab_all = M.real_units()
    man = M.real_manifest(5, "split", "data")
    check({f: len(units[f]) for f in ("M02", "M04", "M05a", "M05aF", "M08")} == {"M02": 7, "M04": 6, "M05a": 6, "M05aF": 5, "M08": 4},
          "the real search holds its fixed number of configurations per family")
    known = all(c["unit"] in units[f] for f, cs in man["candidates"].items() for c in cs.values() if f in units)
    check(known and len(tab_all) == 12, "every candidate names an existing unit and the tabular grid has twelve learners")
    check(all(units[f][r]["e_max"] == 60 for f, r in (("M02", "REF"), ("M04", "REF"), ("M05a", "REF"), ("M05aF", "D"))), "reference recipes keep 60 epochs")
    part = RT.restrict(man, ["M08"])
    check(set(part["units"]) & set(RT.FAMILIES) == {"M08"} and part["seeds"].get("M08") == man["seeds"]["M08"] and "S" in part["units"],
          "a run without the networks keeps MultiROCKET and the speed comparators unchanged")
    check(UN.run_seed_d(20261201, "R3", (0,), 0) != UN.run_seed_d(20261201, "R3", (1,), 0)
          and UN.run_seed_d(20261201, "R3", (0, 1), 0) == UN.run_seed_d(20261201, "R3", (0, 1), 0), "run seeds depend on the excluded blocks only")


def test_splits(data):
    y = data.vault.for_splitter()
    k, fold, _, complete = SP.choose_k(data.cohort, data.subject, y)
    check(k == 5 and complete, "five folds are used when they can be built")
    check(all(np.unique(fold[data.subject == s]).size == 1 for s in np.unique(data.subject)), "no participant is in two folds")
    check(all(set(np.unique(y[(data.cohort == c) & (fold != f)])) == {0, 1, 2} for c in range(4) for f in range(k)),
          "every within-cohort training set holds all three grades")
    again = SP.choose_k(data.cohort, data.subject, y)[1]
    check(np.array_equal(fold, again), "the folds are deterministic")
    pairs = set(itertools.combinations(range(5), 2))
    covered = {p for t in SP.cover_triples(range(5)) for p in itertools.combinations(sorted(t), 2)}
    check(covered == pairs, "the reduced triple design covers every pair of blocks")


def environment(root, data_for, full_reference=False):
    store = ST.Store(root)
    env = CP.Env(store, data_for, device="cpu", fabricated=True, draws=F.draws)
    with contextlib.redirect_stdout(io.StringIO()):
        rec = CP.freeze_splits(env)
        man = reduced_manifest(rec["k"], rec["digest"], rec["data_digest"])
        if full_reference:
            man["units"]["M02"]["REF"], man["gen_key"]["M02"] = T.REF["M02"], 60
        CP.register_manifest(env, M.finish(man))
    return env


def loader(objs):
    cache = {}

    def data_for(h36m=True, keep_table=False, medication=False, kinematics=True):
        key = (kinematics, keep_table, medication)
        if key not in cache:
            d = DC._from_campaign(F.campaign_data(h36m=False, kinematics=kinematics, keep_table=True, medication=medication, objs=objs), keep_table)
            cache[key] = d
        return cache[key]
    return data_for


def run_all(env):
    with contextlib.redirect_stdout(io.StringIO()):
        for step in ("cpu_tab", "m08", "fbp", "ref", "screen", "confirm", "expand", "confirm", "final"):
            _, _, missing = CP.run_stage(env, step)
            if missing:
                return False
    return True


def decisions(env):
    man = CP.load_manifest(env)
    ctx = CP.build_ctx(env, man)
    sel = SL.Sel(ctx)
    return man, {f: CP.decisions(ctx, sel, f) for f in ("M02", "M08")}


def test_run(tmp, objs):
    env = environment(tmp / "a", loader(objs))
    check(refused(lambda: CP.register_manifest(env, {"other": 1}), "another search manifest"), "one store accepts one search manifest")
    check(run_all(env), "every stage of the reduced search completes")
    stamp = {p: p.stat().st_mtime_ns for p in (tmp / "a" / "units").glob("*.npz")}
    run_all(env)
    check(stamp == {p: p.stat().st_mtime_ns for p in (tmp / "a" / "units").glob("*.npz")}, "repeated stages train nothing again")
    man, dec = decisions(env)
    check(all(RD.saturation(man, f, d)["family_class"] in ("REMAINING_HEADROOM", "INCONCLUSIVE", "EVIDENCE_OF_PRACTICAL_SATURATION_WITHIN_SEARCH")
              for f, d in dec.items()), "the saturation rule gives one of its three classes")

    # change the grades of cohort 0: nothing that belongs to its outer block at R3 may change
    changed = {n: {s: {w: dict(r) for w, r in ws.items()} for s, ws in c.items()} for n, c in objs.items()}
    for ws in changed["3DGait"].values():
        for r in ws.values():
            r["UPDRS_GAIT"] = (r["UPDRS_GAIT"] + 1) % 3
    other = environment(tmp / "b", loader(changed))
    run_all(other)
    names = [p.name for p in sorted((tmp / "b" / "units").glob("*.npz")) if "R3" in p.name]
    same = total = 0
    for n in names:
        meta = json.loads((tmp / "b" / "units" / n.replace(".npz", ".json")).read_text())
        if 0 not in meta["E"]:
            continue
        total += 1
        with np.load(tmp / "a" / "units" / n) as a, np.load(tmp / "b" / "units" / n) as b:
            same += all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)
    check(total > 20 and same == total, f"units that exclude a cohort do not change with its grades ({same} of {total})")
    a, b = dec, decisions(other)[1]
    pick = lambda d: json.dumps(CM.jclean({f: v["R3"][0] if "R3" in v and 0 in v["R3"] else v["R3"]["0"] for f, v in d.items()}), sort_keys=True, default=str)  # noqa: E731
    check(pick(a) == pick(b), "the source-only decisions for that cohort do not change either")

    # a score that stops between seal and marker must not leave a seal that is used for other units
    real_seal, module = SCO.seal, CM._NETWORKS["M08"][0]
    text = module.read_text(encoding="utf-8")

    def interrupted(ctx, groups):
        real_seal(ctx, groups)
        raise RuntimeError("fabricated interruption")

    SCO.seal = interrupted
    stopped = refused(lambda: SCO.finalize(env), "fabricated interruption")
    SCO.seal, store = real_seal, tmp / "a"
    sealed = lambda: json.loads((store / "sealed" / "seal_manifest.json").read_text())["unit_inventory_sha256"]  # noqa: E731
    old = sealed()
    module.write_text(text.replace("size=(2 * channels, 12)", "size=(2 * channels, 7)"), encoding="utf-8")
    CM.register_network("M08", module)
    for p in (store / "units").glob("M08*"):
        p.unlink()
    with contextlib.redirect_stdout(io.StringIO()):
        CP.run_stage(env, "m08")
        docs = SCO.finalize(env)
    ctx = CP.build_ctx(env, CP.load_manifest(env))
    check(stopped and old != sealed() == SCO.unit_inventory_digest(ctx)[0], "an interrupted score is sealed again from the units that are stored now")
    module.write_text(text, encoding="utf-8")
    CM.register_network("M08", module)
    over = docs["tuning_scores_overview.json"]["body"]
    check(over["d1_slots"] == 24, "the primary family keeps 24 slots in a reduced run")
    check(refused(lambda: SCO.finalize(env), "already scored"), "a second scoring is refused")
    ctx = CP.build_ctx(env, CP.load_manifest(env))
    check(refused(lambda: ctx.data.vault.scoring_labels({"sealed": True})), "the vault releases no grades without a verified seal")
    victim = next((tmp / "b" / "units").glob("*.npz"))
    victim.write_bytes(victim.read_bytes()[:-3] + b"xyz")
    meta = json.loads(victim.with_suffix(".json").read_text())
    spec = UN.USpec(meta["family"], meta["cid"], meta["regime"], tuple(meta["E"]), meta["seed_index"], meta["stream"])
    ctx = CP.build_ctx(other, CP.load_manifest(other))
    check(refused(lambda: UN.Bank(ctx).unit(spec), "HASH_MISMATCH"), "a stored unit whose bytes changed is never read")
    summary = RT.summarize(CM.jclean(docs), {"M02": "INCONCLUSIVE"}, "0" * 64, {})
    text = json.dumps(summary)
    check("3DGait" not in text.replace('"3DGait_canonical', "") or "per_cohort" not in text, "the summary holds no per-cohort metric")


def test_failures(tmp, objs):
    """A failed fit is recorded and counted; an unusable user module stops the step and is not counted."""
    good = {f: CM._NETWORKS[f][0].read_text(encoding="utf-8") for f in ("M02", "M08")}

    def use(family, old="", new=""):
        path = CM._NETWORKS[family][0]
        path.write_text(good[family].replace(old, new), encoding="utf-8")
        CM.register_network(family, path)

    env = environment(tmp / "d", loader(objs))
    notes = lambda: sorted((tmp / "d" / "units").glob("*.failed.json"))  # noqa: E731
    step = lambda name: CP.run_stage(env, name)  # noqa: E731
    for text, message in (("return np.ones((1, 2))", "OUTPUT_SHAPE"), ("raise ValueError('fabricated')", "NETWORK_MODULE_FAILED:M08:ValueError")):
        use("M08", "return np.tanh(self.project(X) - self.centre)", text)
        check(refused(lambda: step("m08"), message) and not notes(), "an unusable user transform stops the step and no unit is counted as failed")
    use("M08")
    use("M02", "torch.nn.Linear(base, 3)", "torch.nn.Linear(base, 4)")
    check(refused(lambda: step("ref"), "OUTPUT_SHAPE") and not notes(), "a user network with a wrong output shape stops the step and no unit is counted as failed")
    use("M02", "n, c, t, v = x.shape", "raise RuntimeError('fabricated')")
    with contextlib.redirect_stdout(io.StringIO()):
        n, done, missing = step("ref")
        step("ref")
        ctx = CP.build_ctx(env, CP.load_manifest(env))
        units = CP.stage_units(ctx, SL.Sel(ctx), "ref")
    check(n == missing == len(notes()) and done == 0 and all(UN.fail_attempts(ctx, u) == 2 for u in units), "every failed fit is recorded and counted twice")
    note = UN.fail_path(ctx, units[0])
    text = note.read_text(encoding="utf-8")
    for damage in (text[: len(text) // 2], "[2]", "{}"):
        note.write_text(damage, encoding="utf-8")
        check(UN.fail_attempts(ctx, units[0]) == 0, "an unreadable failure note counts as no attempt")
    note.write_text(text, encoding="utf-8")
    use("M02")
    with contextlib.redirect_stdout(io.StringIO()):
        n, done, missing = step("ref")
    check(done == n and missing == 0 and not notes(), "a corrected user network runs again although the old one failed twice")


def test_reference_store(tmp, objs):
    """Reference models of the leave-one-cohort-out regime are read from a sequence store trained with the full plan."""
    data_for = loader(objs)
    data = data_for(h36m=False)
    root = tmp / "sequence"
    ctx = D.RunContext(ST.Store(root), PL.Plan(), None)
    want = {(0, 0), (1, 0)}                                  # (outer, slot): both orientations of the pair (0, 1)
    units = [u for u in U.enumerate_units(PL.Plan(), ("M02",)) if u.kind == "inner" and (u.outer, u.slot) in want and u.seed_index == 0 and u.stream == 0]
    campaign = F.campaign_data(h36m=False, objs=objs)
    with contextlib.redirect_stdout(io.StringIO()):
        CM.set_determinism()
        for u in units:
            U.run_unit(ctx.store, u, ctx.plan, campaign, ctx.launch, torch.device("cpu"))
    check(len(units) == 2, "two reference units are trained with the full 60-epoch plan")
    SEQ.use_store(root, data.digest)
    reduced = environment(tmp / "c0", loader(objs))
    reduced.fabricated = False
    check(refused(lambda: CP.build_ctx(reduced, CP.load_manifest(reduced)), "not the frozen reference recipe"),
          "a manifest with a changed reference recipe is refused outside test mode")
    env = environment(tmp / "c", loader(objs), full_reference=True)
    env.fabricated = False
    bank = UN.Bank(CP.build_ctx(env, CP.load_manifest(env)))
    check(bank.reference_serves("M02", "REF", "R3", (0, 1), 0) and not bank.reference_serves("M02", "REF", "R3", (0, 2), 0)
          and not bank.reference_serves("M02", "G1", "R3", (0, 1), 0), "only stored reference pairs are served")
    keys, val, last, target = bank.pair("M02", "REF", "R3", 0, 1, 0)
    raw, _ = SEQ.unit("M02", 0, 0, 0, 0, "inner")
    check(list(keys) == list(PL.SNAPSHOTS) and list(last) == [60] and np.array_equal(val, raw["heldout"])
          and val.shape == (10, int((data.cohort == 1).sum()), 3) and target.shape[1] == int((data.cohort == 0).sum()),
          "a stored pair returns the inner block at ten snapshots and the outer block at the last epoch")
    check(refused(lambda: SEQ.unit("M02", 0, 1, 0, 0, "inner"), "REFERENCE_UNIT_MISSING"), "a missing reference unit is refused")
    SEQ.use_store(root, "another digest")
    check(refused(lambda: SEQ.unit("M02", 0, 0, 0, 0, "inner"), "REFERENCE_UNIT_IDENTITY"), "reference units of other data are refused")
    SEQ.use_store(root, data.digest)
    record = root / "units" / "M02_o0_s0_b0_t0.json"
    text = record.read_text(encoding="utf-8")
    record.write_text(text[: len(text) // 2], encoding="utf-8")
    check(refused(lambda: SEQ.unit("M02", 0, 0, 0, 0, "inner"), "STORE_RECORD_UNREADABLE"), "a damaged reference record is refused with a store error")
    record.write_text(text, encoding="utf-8")
    victim = root / "units" / "M02_o0_s0_b0_t0.npz"
    victim.write_bytes(victim.read_bytes()[:-1] + b"?")
    check(refused(lambda: SEQ.unit("M02", 0, 0, 0, 0, "inner"), "HASH_MISMATCH"), "a changed reference unit is refused")
    check(refused(lambda: RT.check_reference(root, ["M02"]), "REFERENCE_UNITS_MISSING"), "network steps refuse an incomplete sequence store")


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        F.assets(tmp / "assets", checkpoint=False)
        for family in ("M02", "M08"):
            F.toy_network(tmp / "assets", family)
        objs = F.cohorts()
        test_manifest()
        test_splits(loader(objs)(h36m=False, kinematics=False))
        test_run(tmp, objs)
        test_failures(tmp, objs)
        test_reference_store(tmp, objs)
    if FAILS:
        print(f"EXTENSION_TUNING_FAILED {len(FAILS)}")
        return 1
    print("EXTENSION_TUNING_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
