#!/usr/bin/env python3
"""Bounded tuning of the sequence models in three regimes: within cohort (R1), pooled (R2), leave one cohort out (R3).

    python -I scripts/care_pd/run_tuning.py STEP --data-dir /path/to/care_pd --out-dir /path/to/results [options]

  prepare   freeze the participant folds and the search manifest (choose --families here, once)
  cpu_tab   speed comparator and tabular controls            m08      MultiROCKET units (your transform module)
  fbp       frozen MotionBERT backbone with trained heads    ref      reference-recipe networks
  screen    candidates on their first inner blocks           confirm  promoted candidates, two seeds
  expand    one further step of a confirmed candidate        final    outer models of confirmed candidates
  readout   source-only selection record and saturation rule (restricted)
  score     one time: assemble, seal, verify from disk, release the held-out grades, score

Order: prepare, cpu_tab, m08, fbp, ref, screen, confirm, expand, confirm, final, readout, score. The reference units of
the leave-one-cohort-out regime come from your completed run_sequence.py training steps in the same --out-dir.
Families M02, M04 and M08 need your own file (--network-module FAMILY=FILE) in their steps, and again in readout and score.
Read docs/sequence_protocol.md first.

Exit codes: 0 complete, 2 usage, 10 step already completed, 20 an input, terms, parity or fit check failed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import extension_context as E  # noqa: E402
import release_context as X  # noqa: E402
import sequence_cli as L  # noqa: E402
import sequence_common as CM  # noqa: E402

UNIT_STEPS = ("cpu_tab", "m08", "fbp", "ref", "screen", "confirm", "expand", "final")
NETWORK_STEPS = ("ref", "screen", "confirm", "expand", "final")
STEPS = ("prepare",) + UNIT_STEPS + ("readout", "score")
FAMILIES = ("M05a", "M02", "M04", "M05aF", "M08")


def restrict(man, families):
    """Manifest without the pose families that this run leaves out. Nothing else changes."""
    gone = set(FAMILIES) - set(families)
    out = {k: ({f: v for f, v in x.items() if f not in gone} if isinstance(x, dict) else x) for k, x in man.items()}
    out["r3_new_ref_l2"] = [f for f in man["r3_new_ref_l2"] if f not in gone]
    out["pilot_units"] = [u for u in man["pilot_units"] if u["family"] not in gone]
    return out


def check_manifest(env):
    """The stored search manifest must be the one that this code builds for the same folds and families."""
    import tuning_campaign as CP
    import tuning_manifest as M
    import tuning_splits as SP
    from sequence_store import read_object
    folds = SP.split_paths(env.store_root)[1]
    if not folds.is_file():
        raise CM.PreflightError("RUN_PREPARE_FIRST")
    rec = read_object(folds, "splits/manifest.json", ("k", "digest", "data_digest"))
    if type(rec["k"]) is not int:
        raise CM.PreflightError("STORE_RECORD_UNREADABLE:splits/manifest.json")
    units = read_object(env.manifest_path, "manifest.json", ("units",))["units"]
    families = [f for f in FAMILIES if isinstance(units, dict) and f in units]
    CP.register_manifest(env, M.finish(restrict(M.real_manifest(rec["k"], rec["digest"], rec["data_digest"]), families)))


def check_reference(store_root, families):
    """Every leave-one-cohort-out reference unit that the tuning analysis reads must already be stored."""
    import tuning_reference as SEQ
    missing = [f for f in families for o in range(4) for s in range(3) for b in range(len(SEQ.SEEDS))
               if not (Path(store_root) / "units" / (SEQ.uid(f, o, s, b, 0) + ".json")).is_file()]
    if missing:
        raise CM.PreflightError("SEQUENCE_REFERENCE_UNITS_MISSING:" + ",".join(sorted(set(missing))))


def check_ready(ctx, sel, networks):
    """Before the one-time score: no step may be left to do, and every stored unit must verify from disk. A unit that
    failed twice is accepted; its arms are reported as not available."""
    import tuning_campaign as CP
    import tuning_reference as SEQ
    import tuning_units as UN
    todo = set()
    for step in UNIT_STEPS:
        for u in CP.stage_units(ctx, sel, step):
            if sel.bank.have(u):
                sel.bank.unit(u)
            elif not sel.bank.failed(u):
                todo.add(step)
    if todo:
        raise CM.PreflightError("RUN_THESE_STEPS_FIRST:" + ",".join(s for s in UNIT_STEPS if s in todo)
                                + " (if you ran them before, the data, the code or a --network-module file has changed since then)")
    for f in networks:
        for o in range(4):
            for s in range(3):
                for b in range(len(SEQ.SEEDS)):
                    SEQ.unit(f, o, s, b, 0, "inner")


def rounded(x):
    return {k: rounded(v) for k, v in x.items()} if isinstance(x, dict) else E.rnd(x, 3)


def summarize(docs, saturation, sha, paths):
    over = docs["tuning_scores_overview.json"]["body"]
    keep = ("class", "fused", "speed")
    d1 = {k: {**{x: v[x] for x in keep if x in v}, **{x: E.rnd(v[x], 3) if not isinstance(v[x], list) else
                                                      [E.rnd(y, 3) for y in v[x]]
                                                      for x in ("point", "ci_bonferroni24", "ci95") if x in v}}
          for k, v in over["d1_primary_family"].items()}
    return {"status": "SCORED", "scope": L.SCOPE, "d1_slots": over["d1_slots"], "d1_primary_family": d1,
            "equal_cohort_point_metrics": rounded(over["headline_M"]), "saturation_readout": saturation,
            "restricted_result_sha256": sha, "user_module_sha256": CM.module_hashes(), "provenance": X.provenance(paths)}


def execute(a):
    import sequence_pipeline as PL
    import tuning_campaign as CP
    import tuning_common as DC
    import tuning_manifest as M
    import tuning_readout as RD
    import tuning_reference as SEQ
    import tuning_score as SCO
    import tuning_select as SL
    from sequence_campaign import downstream_from_p1
    from sequence_store import Store
    L.locate(a)
    summary = a.out_dir / "tuning.json"
    L.refuse_if_exists(summary)
    _, p1 = X.prior_results(a.p0_result, a.p1_result)
    CM.check_versions()
    PL.set_downstream(downstream_from_p1(p1))
    root = a.out_dir / "restricted" / "tuning"
    if a.step != "prepare" and not (root / "manifest.json").is_file():
        raise CM.PreflightError("RUN_PREPARE_FIRST")
    env = CP.Env(Store(root), lambda **kw: DC.load_data(a.data_dir, **kw), a.device)
    if a.step == "prepare":
        rec = CP.freeze_splits(env)
        man = restrict(M.real_manifest(rec["k"], rec["digest"], rec["data_digest"]), a.families)
        CP.register_manifest(env, M.finish(man))
        print("TUNING_COMPLETE prepare")
        return
    check_manifest(env)
    man = CP.load_manifest(env)
    networks = [f for f in ("M02", "M04", "M05a") if f in man["units"]]
    if a.family and a.family not in networks:
        raise CM.PreflightError("FAMILY_NOT_IN_THIS_RUN:" + a.family)
    selected = [a.family] if a.family else networks
    adapters = [f for f in CM.ADAPTER_FAMILIES if f in man["units"]]
    need = {"cpu_tab": [], "m08": L.needs_of({"M08"} & set(adapters)), "fbp": L.needs_of(["M05aF"])}
    L.register(a, need.get(a.step, L.needs_of(selected) if a.step in NETWORK_STEPS else adapters))
    SEQ.use_store(a.out_dir / "restricted" / "sequence", man["data_digest"])
    if a.step in NETWORK_STEPS + ("readout", "score"):
        check_reference(SEQ.ROOT, selected if a.step in NETWORK_STEPS else networks)
    if a.step in UNIT_STEPS:
        n, done, missing = CP.run_stage(env, a.step, a.family)
        print(f"TUNING_STEP {a.step} units={n} completed_now={done} missing={missing}")
        if missing:
            raise CM.PreflightError("UNITS_MISSING_AFTER_STEP")
    else:
        ctx = CP.build_ctx(env, man)
        sel, saturation = SL.Sel(ctx), {}
        if a.step == "score":
            check_ready(ctx, sel, networks)
        for fam in [f for f in FAMILIES if f in man["units"]]:
            dec = CP.decisions(ctx, sel, fam)
            sat = RD.saturation(man, fam, dec)
            saturation[fam] = sat["family_class"]
            env.store.write_json(f"selection/decisions_{fam}.json", {
                "decisions": dec, "summary": CP.decision_summary(dec), "saturation": sat})
        if a.step == "score":
            docs = SCO.finalize(env)
            env.store.write_json("score/result.json", docs)
            E.save_summary(summary, summarize(CM.jclean(docs), saturation,
                                              CM.sha256_file(root / "score" / "result.json"),
                                              {"p0": a.p0_result, "p1": a.p1_result}))
    print(f"TUNING_COMPLETE {a.step}")


def main(argv=None):
    p = L.parser(__doc__, STEPS)
    L.network_options(p)
    p.add_argument("--families", nargs="+", choices=FAMILIES, help="prepare step only; default: all five")
    p.add_argument("--family", choices=("M02", "M04", "M05a"), help="restrict a network step to one family")
    a = p.parse_args(argv)
    if a.families and a.step != "prepare":
        p.error("--families belongs to the prepare step")
    if a.family and a.step not in NETWORK_STEPS:
        p.error("--family belongs to the network steps")
    a.families = a.families or list(FAMILIES)
    from sequence_pipeline import BlockedSafeLoad, FailedNonFinite
    from sequence_store import CampaignError
    from tuning_common import TuningError
    from tuning_reference import StoredUnitError
    return L.guarded("TUNING", (CampaignError, BlockedSafeLoad, FailedNonFinite, TuningError, StoredUnitError), execute, a)


if __name__ == "__main__":
    sys.exit(main())
