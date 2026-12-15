#!/usr/bin/env python3
"""Sequence models on pose, alone and fused with walking speed (leave one cohort out, three grades).

    python -I scripts/care_pd/run_sequence.py STEP --data-dir /path/to/care_pd --out-dir /path/to/results [options]

  comparators   refit the P1 arms, check the main ones (S, PS, KS) against your P1 output, store the speed comparators
  train         all units of one network family: --family M02 | M04 | M05a (one family per process)
  multirocket   the four MultiROCKET settings (CPU)
  score         one time: assemble, seal, verify from disk, release the held-out grades, score

Needs completed run_p0.py and run_p1.py results. M05a is MotionBERT (fine-tuned). Three components are not distributed
here: the networks CTR-GCN (M02) and SkateFormer (M04), and the MultiROCKET transform (M08). You must pass your own file
for each of them with --network-module.
The score step seals nothing unless every family is complete and verified. Name each family that you did not train:
--give-up M02 M04. It is then reported as INCOMPLETE, and the primary family keeps its eight slots. Pass
--network-module to the score step too for each of M02, M04 and M08 that you trained. If your P1 output changes, run
comparators again before the score.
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

STEPS = ("comparators", "train", "multirocket", "score")


def summarize(result, sha, paths):
    body = result["body"]
    families = {}
    for part, b in body.items():
        if part.startswith("secondary_"):
            families[b["family"]] = {"arms": L.equal_cohort_arms(b["arms"]),
                                     "contrasts": {k: v for k, v in E.summary_contrasts(
                                         {c: m["macro_f1"] for c, m in b["contrasts"].items()}).items()}}
    slots = {}
    for slot, b in body["primary"]["slots"].items():
        m = b.get("macro_f1", {}).get("M", {})
        slots[slot] = {"family": b.get("family"), "class": b["class"],
                       **{k: E.rnd(m[k], 3) if not isinstance(m[k], list) else [E.rnd(x, 3) for x in m[k]]
                          for k in m if k == "point" or k.startswith("ci")}}
    return {"status": "SCORED", "scope": L.SCOPE, "primary_divisor": body["primary"]["divisor"], "primary": slots,
            "controls": L.equal_cohort_arms({k: v for k, v in body["controls"].items()
                                             if k in ("S", "S_LR", "S_NOISE3")}),
            "families": families, "family_status": body["inventory"]["family_status"],
            "restricted_result_sha256": sha, "user_module_sha256": CM.module_hashes(), "provenance": X.provenance(paths)}


def execute(a):
    import sequence_campaign as D
    import sequence_pipeline as PL
    import sequence_units as U
    from sequence_store import Store
    L.locate(a)
    summary = a.out_dir / "sequence.json"
    L.refuse_if_exists(summary)
    _, p1 = X.prior_results(a.p0_result, a.p1_result)
    CM.check_versions()
    L.register(a, {"comparators": [], "score": [], "multirocket": L.needs_of(["M08"]),
                   "train": L.needs_of([a.family])}[a.step])
    PL.set_downstream(D.downstream_from_p1(p1))
    store = Store(a.out_dir / "restricted" / "sequence")
    ctx = D.RunContext(store, PL.Plan(), lambda **kw: U.load_campaign_data(raw_dir=a.data_dir, **kw))
    if a.step == "comparators":
        if D.stage_comparators(ctx, p1) != "PARITY_PASS":
            raise CM.PreflightError("COMPARATOR_PARITY")
    elif a.step == "train":
        D.stage_train(ctx, a.family, a.device)
    elif a.step == "multirocket":
        D.stage_m08(ctx)
    else:
        result = D.stage_score(ctx, p1, a.give_up)
        store.write_json("score/result.json", result)
        E.save_summary(summary, summarize(result, CM.sha256_file(store.root / "score" / "result.json"),
                                          {"p0": a.p0_result, "p1": a.p1_result}))
    print(f"SEQUENCE_COMPLETE {a.step}")


def main(argv=None):
    p = L.parser(__doc__, STEPS)
    L.network_options(p)
    p.add_argument("--family", choices=("M02", "M04", "M05a"), help="required for the train step")
    p.add_argument("--give-up", nargs="+", default=[], choices=("M02", "M04", "M05a", "M08"), metavar="FAMILY",
                   help="score step: families that you did not train or finish; they are reported as INCOMPLETE")
    a = p.parse_args(argv)
    if a.give_up and a.step != "score":
        p.error("--give-up belongs to the score step")
    if (a.step == "train") != (a.family is not None):
        p.error("--family is required for train and not allowed elsewhere")
    from sequence_pipeline import BlockedSafeLoad, FailedNonFinite
    from sequence_store import CampaignError
    return L.guarded("SEQUENCE", (CampaignError, BlockedSafeLoad, FailedNonFinite), execute, a)


if __name__ == "__main__":
    sys.exit(main())
