#!/usr/bin/env python3
"""Biomechanical descriptors with and without walking speed (CPU, three regimes, matched candidate grid).

    python -I scripts/care_pd/run_biomech.py STEP --data-dir /path/to/care_pd --out-dir /path/to/results [options]

  features   25 candidate descriptors per walk and the label-free exclusion rule (needs --smpl)
  select     nested source-only selection of every arm, outer fits, seal
  score      one time: verify the seal from disk, release the held-out grades, score

Read docs/sequence_protocol.md first.

Exit codes: 0 complete, 2 usage, 10 step already completed, 20 an input, terms, parity or fit check failed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import extension_context as E  # noqa: E402
import release_context as X  # noqa: E402
import sequence_cli as L  # noqa: E402
import sequence_common as CM  # noqa: E402

STEPS = ("features", "select", "score")


def summarize(docs, man, sha):
    from biomech_features import NAMES
    r3 = docs["biomech_R3.json"]["body"]["primary_family"]
    primary = {k: {"class": v["class"], "point": E.rnd(v["point"], 3),
                   "ci_simultaneous_bonferroni2": [E.rnd(x, 3) for x in v["ci_simultaneous_bonferroni2"]]}
               for k, v in r3["contrasts"].items()}
    return {"status": "SCORED", "scope": L.SCOPE, "primary_family_R3": primary, "decision": r3["decision"],
            "equal_cohort_point_metrics": {g: {a: {m: E.rnd(x, 3) for m, x in row.items()} for a, row in arms.items()}
                                           for g, arms in docs["biomech_OVERVIEW.json"]["body"]["headline_M"].items()},
            "descriptors_retained": man["b_final"], "descriptors_excluded": sorted(set(NAMES) - set(man["b_final"])),
            "restricted_result_sha256": sha, "provenance": X.provenance({})}


def execute(a):
    import biomech_common as FC
    import biomech_select as D
    L.locate(a)
    summary = a.out_dir / "biomech.json"
    L.refuse_if_exists(summary)
    CM.check_versions(("numpy", "scipy", "sklearn"))
    root = a.out_dir / "restricted" / "biomech"
    done = {"features": "features/manifest.json", "select": "sealed/seal_manifest.json", "score": "score/scored.json"}
    L.refuse_if_exists(root / done[a.step])
    before = {"select": "features", "score": "select"}.get(a.step)
    if before and not (root / done[before]).is_file():
        raise CM.PreflightError("RUN_FIRST:" + before)
    L.register(a, ["SMPL_NEUTRAL.npz"] if a.step == "features" else [])
    store = FC.Store(root)
    if a.step == "features":
        kept, excluded = D.run_features(a.data_dir, store, a.workers)
        print(f"BIOMECH_DESCRIPTORS retained={len(kept)} excluded={','.join(sorted(excluded)) or 'none'}")
    elif a.step == "select":
        D.run_select(FC.load_data(a.data_dir, need_grade=True, medication=False), store, a.workers)
    else:
        import sequence_metrics as MET
        man = store.read_json("features/manifest.json", D.FEATURE_FIELDS)      # before the one-time marker
        seal = store.read_json("sealed/seal_manifest.json", ("feature_store_sha256", "b_final"))
        if (man["npz_sha256"], man["b_final"]) != (seal["feature_store_sha256"], seal["b_final"]):
            raise FC.BiomechError("SEAL_IDENTITY: the features changed after the selection")
        docs = D.run_score(FC.load_data(a.data_dir, need_grade=True, medication=True), store, MET.draw_set()[0])
        sha = store.write_json("score/result.json", docs)
        E.save_summary(summary, summarize(docs, man, sha))
    print(f"BIOMECH_COMPLETE {a.step}")


def main(argv=None):
    p = L.parser(__doc__, STEPS, p1=False)
    p.add_argument("--workers", type=int, default=1, help="worker processes; results do not depend on it")
    a = p.parse_args(argv)
    if a.workers < 1:
        p.error("--workers must be at least 1")
    from biomech_common import BiomechError
    return L.guarded("BIOMECH", (BiomechError,), execute, a)


if __name__ == "__main__":
    sys.exit(main())
