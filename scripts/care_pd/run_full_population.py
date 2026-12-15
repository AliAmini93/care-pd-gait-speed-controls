#!/usr/bin/env python3
"""Full-population extension (B1, B2): earlier three-grade predictors scored on every labelled walk, grade 3 included.

    python -I scripts/care_pd/run_full_population.py STEP --data-dir /path/to/care_pd --out-dir /path/to/results [options]

  audit   check every input record and the matched comparators; no fit, no score, nothing written (any time)
  b1      tabular arms: speed comparators S.REF and S.TUNED, S+K and S+P (P1 grid), the biomechanical descriptors
          B, S+B and S+K (twelve-learner grid); needs --smpl
  b2      MultiROCKET arms: the s1_L64 setting of the sequence analysis alone and fused, and the four MultiROCKET
          arms of the tuning analysis; needs --smpl and --network-module M08=FILE (your transform file)
  score   one time: hard decisions on all labelled walks, the 50,000 participant draws of the benchmark, the seven
          primary OFF differences at the Bonferroni level, the descriptive rows; --give-up b2 if you did not run b2.
          It stops if a file read by b1 or b2, your P1 output or the data changed since the refit

Each refit reproduces your own earlier result first: every arm must match the stored grade 0-2 predictions of the
analysis that recorded it (1e-9, decisions exact) before its grade-3 outputs, from the same fitted models, are kept.
Needs completed results of run_p0.py, run_p1.py, run_benchmark.py, run_tuning.py (score) and run_biomech.py (select),
and for b2 also run_sequence.py (comparators and multirocket), all in the same --out-dir.
CPU only. Read docs/full_population_protocol.md first. The outputs are restricted local files; they are not
privacy-reviewed and are not cleared for sharing.

Exit codes: 0 complete, 2 usage, 10 step already completed, 20 an input, terms, parity or fit check failed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""       # CPU only, also for a transform file that imports a GPU library
sys.path.insert(0, str(Path(__file__).resolve().parent))

import extension_context as E  # noqa: E402
import release_context as X  # noqa: E402
import sequence_cli as L  # noqa: E402

STEPS = ("audit", "b1", "b2", "score")


def store_root(out_dir):
    import fullpop_steps as FS
    return out_dir / "restricted" / FS.STORE


def load_step(store, part):
    rep = store.load_json(f"{part}.json")
    arrays = store.load_npz(f"{part}.npz", rep["predictions_sha256"])
    return rep, arrays


def save_step(store, part, rep, keep3, keepx):
    arrays = {}
    for arm in keep3:
        arrays[f"{arm}|T3"], arrays[f"{arm}|X"] = keep3[arm], keepx[arm]
    rep = dict(rep, predictions_sha256=store.save_npz(f"{part}.npz", arrays), arms_kept=sorted(keep3))
    store.save_json(f"{part}.json", rep)


def execute(a):
    import p1_core as Q
    import scipy
    import sklearn
    import numpy as np
    import fullpop_data as FD
    import fullpop_inputs as FI
    import fullpop_steps as FS
    import search_constants as K
    L.locate(a)
    summary = a.out_dir / "full_population.json"
    root = store_root(a.out_dir)
    if a.step != "audit":
        L.refuse_if_exists(summary)
    if a.step in ("b1", "b2"):
        L.refuse_if_exists(root / f"{a.step}.json")
    if a.step == "score":
        L.refuse_if_exists(root / E.SCORED)
        for part in ("b1", "b2"):
            if part not in a.give_up and not (root / f"{part}.json").is_file():
                raise FI.FullPopError("RUN_FIRST:" + part)
            if part in a.give_up and (root / f"{part}.json").exists():
                raise FI.FullPopError("STEP_WAS_RUN:" + part)
    _, p1 = X.prior_results(a.p0_result, a.p1_result)
    Q.check_versions(np.__version__, scipy.__version__, sklearn.__version__)
    need = {"audit": [], "b1": ["SMPL_NEUTRAL.npz"], "b2": L.needs_of(["M08"]), "score": []}[a.step]
    L.register(a, need)
    if a.step == "audit":
        return audit(a, p1)
    if a.step == "score":
        store = E.Store(root)
        reports, kept3, keptx = {}, {}, {}
        for part in ("b1", "b2"):
            if part in a.give_up:
                continue
            rep, arrays = load_step(store, part)
            reports[part] = rep
            for arm in rep["arms_kept"]:
                kept3[arm], keptx[arm] = arrays[f"{arm}|T3"], arrays[f"{arm}|X"]
        if not reports["b1"].get("S.REF_equals_benchmark_A0_on_all_walks"):
            raise FI.FullPopError("COMPARATOR_NOT_MATCHED: S.REF differs from the benchmark A0 replay")
        d = FD.load(a.data_dir)
        if any(rep.get("data") != d.digests for rep in reports.values()):
            raise FI.FullPopError("DATA_CHANGED_SINCE_REFIT")
        if any(rep.get("p1") != FI.p1_digest(p1) for rep in reports.values()):
            raise FI.FullPopError("P1_CHANGED_SINCE_REFIT")
        inp = FI.Inputs(a.out_dir, p1, d.digests["campaign"], d.digests["table"])
        if any(not isinstance(rep.get("inputs"), dict) or not rep["inputs"] or inp.changed(rep["inputs"])
               for rep in reports.values()):
            raise FI.FullPopError("INPUTS_CHANGED_SINCE_REFIT")
        E.begin_score(store, reports["b1"]["predictions_sha256"])
        res = FS.score(d, kept3, keptx, reports, a.give_up, K.N_BOOT, K.SEED_BOOT)
        sha = store.save_json(E.RESULT, res)
        paths = {"p0": a.p0_result, "p1": a.p1_result}
        E.save_summary(summary, {**FS.summarize(res, reports), "scope": L.SCOPE, "restricted_result_sha256": sha,
                                 "provenance": X.provenance(paths)})
        os.chmod(summary, 0o600)      # its values depend on the few grade-3 walks; not cleared for sharing
        print(f"FULL_POPULATION_COMPLETE score rows={len(res['rows'])}")
        return
    windows, plan, matching = (), None, None
    d = FD.load(a.data_dir)
    inp = FI.Inputs(a.out_dir, p1, d.digests["campaign"], d.digests["table"])
    if a.step == "b1":
        FS.prepare_b1(inp, d)                                   # every input check before the descriptors are built
        d = FD.load(a.data_dir, b_features=True, progress=lambda k: print(f"STAGE descriptors walks={k}", flush=True))
        rep, keep3, keepx = FS.run_b1(inp, d)
    else:
        plan, matching = FS.prepare_b2(inp, d)
        windows = plan["windows"]
        d = FD.load(a.data_dir, windows=windows, progress=lambda k: print(f"STAGE windows walks={k}", flush=True))
        rep, keep3, keepx = FS.run_b2(inp, d, plan, matching)
    rep.update(data=d.digests, p1=FI.p1_digest(p1), inputs=inp.fingerprint())
    save_step(E.Store(root), a.step, rep, keep3, keepx)
    print(f"FULL_POPULATION_COMPLETE {a.step} arms_parity_pass={len(keep3)}/{len(rep['arms']) + len(rep['absent'])}")


def audit(a, p1):
    """Every check of b1 and b2 that needs no fit. The B2 identity checks need --network-module M08=FILE."""
    import fullpop_data as FD
    import fullpop_inputs as FI
    import fullpop_steps as FS
    import sequence_common as CM
    d = FD.load(a.data_dir)
    inp = FI.Inputs(a.out_dir, p1, d.digests["campaign"], d.digests["table"])
    _, matching = FS.prepare_b1(inp, d)
    print("AUDIT b1 inputs PASS")
    if CM.network_sha256("M08") is not None:
        _, more = FS.prepare_b2(inp, d)
        matching.update(more)
        print("AUDIT b2 inputs PASS")
    else:
        print("AUDIT b2 inputs NOT_CHECKED: pass --network-module M08=FILE")
    for name, ok in matching.items():
        rows = ",".join(FS.MATCHING[name][1])
        print(f"AUDIT matching {'PASS' if ok else 'FAIL rows_not_produced=' + rows} {name}")
    print("FULL_POPULATION_COMPLETE audit")


def main(argv=None):
    p = L.parser(__doc__, STEPS)
    p.add_argument("--network-module", action="append", default=[], metavar="M08=FILE",
                   help="your MultiROCKET transform file (b2, and audit of the b2 inputs); it is executed, so use only a file you trust")
    p.add_argument("--give-up", nargs="+", default=[], choices=("b2",), metavar="STEP",
                   help="score step: a step that you did not run (refused if it ran); its rows are reported as not run")
    a = p.parse_args(argv)
    if a.give_up and a.step != "score":
        p.error("--give-up belongs to the score step")
    if any(not m.startswith("M08=") for m in a.network_module):
        p.error("only --network-module M08=FILE is used here")
    from fullpop_scope import FullPopError
    from sequence_multirocket import ScoreShapeError
    from sequence_store import CampaignError
    previous_umask = os.umask(0o077)
    try:
        return L.guarded("FULL_POPULATION", (FullPopError, ScoreShapeError, CampaignError), execute, a)
    finally:
        os.umask(previous_umask)


if __name__ == "__main__":
    sys.exit(main())
