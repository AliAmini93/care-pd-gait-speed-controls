#!/usr/bin/env python3
"""Table-completion scoring from already-sealed local predictions (CPU only, schema table_completion_v1).

    python -I scripts/care_pd/run_table_completion.py --data-dir /path/to/care_pd --out-dir /path/to/results [options]

Fits no model, selects no hyperparameter, downloads nothing, and changes no earlier public output.
Requires completed local results of run_p0.py, run_p1.py, run_followup.py r1c, and run_benchmark.py
in --out-dir (or explicit paths). Computes the additional manuscript-table cells that are not emitted
directly by those earlier commands:

  - Fixed logistic regression (LR_C1) and R1C source-estimated cutpoints (trained on grades 0-2)
    evaluated on all labelled walks (grades 0-3): OFF, UNI, FIX, LEG, BA, QWK, MAE, S0-S3 and
    paired contrasts vs A0, using the 50,000 benchmark draws (seed 20261205 + cohort index).
  - Source-selected four-grade speed model (A1) direct FIX and per-grade sensitivities (S0-S3)
    on the same 50,000 benchmark draws, plus A0 restricted to rows with true grade 0-2.
  - Fixed logistic regression on grades 0-2 (all seven metrics and paired deltas vs S) under both
    the legacy P1 draw set (2,000 draws, seed 20261030) and the sequence draw set (50,000 draws,
    seed 20261211).
  - Source-estimated cutpoints on grades 0-2: LEG, BA, MAE (level) and LEG delta vs S on the
    original R1C draw set (500 draws, seed 20261030); QWK and S0-S2 (level) and BA, QWK, MAE,
    S0-S2 deltas vs S on the sequence draw set (50,000 draws, seed 20261211).
  - Optional --include-tuning-deltas: paired deltas (including S0 and S2) vs S.REF for completed
    leave-one-cohort-out (R3) reference arms in restricted/tuning/sealed/, using the sequence
    50,000-draw set.
  - Optional --check-sequence-comparators: verifies walk-level argmax identity against
    restricted/sequence/replay/s_comparator before writing any output.

The four historical draw families are never mixed. Before writing any output, the command verifies
exact replay parity against P0, P1, R1C, benchmark (and tuning/sequence when requested). If any
check fails, nothing is written and exit code 20 is returned. Outputs are restricted local files
outside this repository; neither the restricted result nor the summary is a disclosure review.

Exit codes: 0 complete, 2 usage, 10 already scored or result exists, 20 input, contract or parity failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))

STORE_NAME = "table_completion"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True,
                   help="the four pinned *_canonical.pkl files, outside this repository")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="local result folder outside this repository")
    p.add_argument("--p0-result", type=Path, help="default: <out-dir>/p0.json")
    p.add_argument("--p1-result", type=Path, help="default: <out-dir>/p1_strong_models.json")
    p.add_argument("--r1c-result", type=Path, help="default: <out-dir>/r1c.json")
    p.add_argument("--benchmark-fit", type=Path, help="default: <out-dir>/benchmark_fit.json")
    p.add_argument("--benchmark-result", type=Path, help="default: <out-dir>/benchmark.json")
    p.add_argument("--include-tuning-deltas", action="store_true",
                   help="also compute R3 reference-arm deltas vs S.REF (including S0 and S2) from restricted/tuning/")
    p.add_argument("--check-sequence-comparators", action="store_true",
                   help="also verify walk-level identity against restricted/sequence/replay/s_comparator")
    return p.parse_args(argv)


def _read_json_verified(path, label, sha=None):
    import common as C
    try:
        raw = Path(path).read_bytes()
    except OSError:
        raise C.SourceError(f"INPUT_MISSING:{label}") from None
    if sha is not None and hashlib.sha256(raw).hexdigest() != sha:
        raise C.SourceError(f"INPUT_HASH:{label}")
    try:
        def refuse_constant(_):
            raise ValueError("nonfinite")
        obj = json.loads(raw.decode("utf-8"), parse_constant=refuse_constant)
    except (ValueError, UnicodeError):
        raise C.SourceError(f"INPUT_UNREADABLE:{label}") from None
    if not isinstance(obj, dict):
        raise C.SourceError(f"INPUT_UNREADABLE:{label}")
    return obj


def _load_r1c(r1c_path, p0_path, p1_path):
    import common as C
    import release_context as X
    import table_completion_score as TS
    r1c = X.read_aggregate(r1c_path, "R1C_COMPLETE_EXPLORATORY")
    prov = r1c.get("release_provenance")
    up = prov.get("upstream_sha256") if isinstance(prov, dict) else None
    if not isinstance(prov, dict) or not isinstance(up, dict):
        raise C.SourceError("R1C_PROVENANCE_MISSING")
    if prov.get("hf_pinned_dataset_commit") != C.HF_COMMIT:
        raise C.SourceError("R1C_DATASET_COMMIT")
    if up.get("p0") != X.digest(p0_path) or up.get("p1") != X.digest(p1_path):
        raise C.SourceError("R1C_UPSTREAM_LINEAGE")
    thresholds = TS.extract_r1c_thresholds(r1c, C.COHORTS)
    return r1c, thresholds


def _load_benchmark_folds(out_dir, bench_fit_receipt, table_digest):
    import benchmark_core as BC
    import common as C
    import extension_context as E
    bench_root = Path(out_dir) / "restricted" / "benchmark"
    seal_sha = bench_fit_receipt.get("seal_manifest_sha256")
    if not isinstance(seal_sha, str) or not seal_sha:
        raise C.SourceError("BENCHMARK_FIT_SEAL_MISSING")
    man = _read_json_verified(bench_root / E.SEAL, "benchmark/sealed/seal_manifest.json", sha=seal_sha)
    if man.get("data_digest") != table_digest:
        raise C.SourceError("DATA_DIGEST_DIFFERS_FROM_SEAL")
    files = man.get("files")
    if not isinstance(files, dict):
        raise C.SourceError("BENCHMARK_SEAL_FILES_MISSING")
    # Use Store.load_npz only after the benchmark seal manifest is verified read-only (no folder creation on failure).
    import fullpop_inputs as FI
    sealed = {}
    for arm in BC.ARMS:
        folds = []
        for ci in range(len(C.COHORTS)):
            rel = f"sealed/{arm}__{ci}.npz"
            if rel not in files:
                raise C.SourceError("BENCHMARK_SEAL_FILE_MISSING")
            z = FI._npz(bench_root / rel, f"benchmark/{rel}", files[rel])
            if "proba" not in z or "selected" not in z or z["selected"].size != 1:
                raise C.SourceError("BENCHMARK_FOLD_SCHEMA")
            folds.append({"proba": z["proba"], "selected": int(z["selected"].ravel()[0])})
        sealed[arm] = folds
    return sealed, seal_sha


def _load_tuning_arms(inp, out_dir, n3):
    import numpy as np
    import release_context as X
    import table_completion_score as TS
    import fullpop_scope as SC
    seal_path = Path(out_dir) / "restricted" / "tuning" / "sealed" / "seal_manifest.json"
    seal = _read_json_verified(seal_path, "tuning/sealed/seal_manifest.json")
    groups = seal.get("groups")
    if not isinstance(groups, dict):
        raise SC.FullPopError("TUNING_SEAL_GROUPS_MISSING")

    base_arrays, _ = inp.tuning_group("R3.base")
    if "S.REF" not in base_arrays:
        raise TS.TableCompletionError("TUNING_MISSING_S_REF")
    sref_p = base_arrays["S.REF"]
    if np.asarray(sref_p).shape != (n3, 3) or np.isnan(sref_p).any():
        raise TS.TableCompletionError("TUNING_SREF_INCOMPLETE")
    sref_hard = TS.check_proba(sref_p, n3, 3, "tuning.S.REF").argmax(axis=1).astype(int)
    arms = {"S.REF": sref_hard}

    def add_arm(name, p):
        arr = np.asarray(p, dtype=float)
        if arr.shape != (n3, 3):
            raise TS.TableCompletionError(f"TUNING_ARM_SHAPE:{name}")
        if np.isnan(arr).any():
            arms[name] = None
            return
        arms[name] = TS.check_proba(arr, n3, 3, f"tuning.{name}").argmax(axis=1).astype(int)

    for name in TS.TUNING_BASE_ARMS:
        if name != "S.REF" and name in base_arrays:
            add_arm(name, base_arrays[name])

    for fam in TS.TUNING_FAMILIES:
        grp = f"R3.{fam}"
        if grp not in groups:
            continue
        fam_arrays, _ = inp.tuning_group(grp)
        reduced = "S.ROWS" in fam_arrays
        for arm_name in TS.TUNING_FAMILY_REF_ARMS:
            if arm_name not in fam_arrays:
                continue
            if arm_name == "F.REF" and reduced:
                continue
            add_arm(f"{fam}.{arm_name}", fam_arrays[arm_name])

    tuning_result = None
    tuning_summary_path = Path(out_dir) / "tuning.json"
    if tuning_summary_path.is_file():
        head = X.read_aggregate(tuning_summary_path, "SCORED")
        sha = head.get("restricted_result_sha256")
        if not isinstance(sha, str) or not sha:
            raise SC.FullPopError("TUNING_RESULT_SHA_MISSING")
        tuning_result = _read_json_verified(
            Path(out_dir) / "restricted" / "tuning" / "score" / "result.json",
            "tuning/score/result.json",
            sha=sha,
        )
    return arms, tuning_result, seal_path, (tuning_summary_path if tuning_summary_path.is_file() else None)


def execute(a):
    import numpy as np
    import scipy
    import sklearn

    import benchmark_core as BC
    import common as C
    import extension_context as E
    import fullpop_data as FD
    import fullpop_inputs as FI
    import gait_site_r1c as R1C
    import p1_core as Q
    import release_context as X
    import search_constants as K
    import table_completion_score as TS

    a.data_dir = X.outside_repo(a.data_dir)
    a.out_dir = X.outside_repo(a.out_dir)
    summary_path = a.out_dir / f"{STORE_NAME}.json"
    store_root = a.out_dir / "restricted" / STORE_NAME
    if summary_path.exists():
        raise E.Refused("RESULT_EXISTS")
    if (store_root / E.SCORED).exists():
        raise E.Refused("ALREADY_SCORED")

    p0_path = a.p0_result or (a.out_dir / "p0.json")
    p1_path = a.p1_result or (a.out_dir / "p1_strong_models.json")
    r1c_path = a.r1c_result or (a.out_dir / "r1c.json")
    bfit_path = a.benchmark_fit or (a.out_dir / "benchmark_fit.json")
    bres_path = a.benchmark_result or (a.out_dir / "benchmark.json")

    Q.check_versions(np.__version__, scipy.__version__, sklearn.__version__)
    p0, p1 = X.prior_results(p0_path, p1_path)
    r1c, thresholds = _load_r1c(r1c_path, p0_path, p1_path)
    bfit = X.read_aggregate(bfit_path, "SEALED")
    bhead = X.read_aggregate(bres_path, "SCORED")
    if bhead.get("seal_manifest_sha256") != bfit.get("seal_manifest_sha256"):
        raise C.SourceError("BENCHMARK_SEAL_MISMATCH")
    b_up = bhead.get("provenance", {}).get("upstream_sha256") if isinstance(bhead.get("provenance"), dict) else None
    if not isinstance(b_up, dict) or b_up.get("fit") != X.digest(bfit_path):
        raise C.SourceError("BENCHMARK_FIT_LINEAGE")
    b_sha = bhead.get("restricted_result_sha256")
    if not isinstance(b_sha, str) or not b_sha:
        raise C.SourceError("BENCHMARK_RESULT_SHA_MISSING")
    bench_result = _read_json_verified(
        a.out_dir / "restricted" / "benchmark" / E.RESULT,
        "benchmark/score/result.json",
        sha=b_sha,
    )

    d = FD.load(a.data_dir)
    sealed, seal_sha = _load_benchmark_folds(a.out_dir, bfit, d.digests["table"])

    inp = FI.Inputs(a.out_dir, p1, d.digests["campaign"], d.digests["table"])
    seq_comp = None
    if a.check_sequence_comparators:
        seq_comp, _ = inp.comparator()
        n3 = int(d.rows3.size)
        for key in ("S", "S_LR"):
            if key not in seq_comp:
                raise TS.TableCompletionError("SEQ_COMPARATOR_SCHEMA")
            TS.check_proba(seq_comp[key], n3, 3, f"sequence.{key}")

    tuning_arms = None
    tuning_result = None
    tuning_seal_path = None
    tuning_summary_path = None
    if a.include_tuning_deltas:
        tuning_arms, tuning_result, tuning_seal_path, tuning_summary_path = _load_tuning_arms(
            inp, a.out_dir, int(d.rows3.size)
        )

    res, hard_t3, _ = TS.score_all(
        d.t,
        d.rows3,
        sealed["A0_P1_REPLAY"],
        sealed["A1_G3IN_OFFICIAL"],
        thresholds,
        n_boot_p1=Q.N_BOOT,
        n_boot_r1c=R1C.N_BOOT,
        n_boot_bench=K.N_BOOT,
        seed_bench=K.SEED_BOOT,
        tuning_arms=tuning_arms,
        cohorts=C.COHORTS,
    )
    parity_report = TS.check_parity(
        d.t,
        d.rows3,
        sealed["A0_P1_REPLAY"],
        hard_t3,
        res,
        p0,
        p1,
        r1c,
        bench_result,
        BC.CONFIGS,
        tuning_result=tuning_result,
        tuning_sref=(tuning_arms["S.REF"] if tuning_arms is not None else None),
        seq_comp=seq_comp,
        cohorts=C.COHORTS,
    )
    if not parity_report["ok"]:
        failed = sorted(k for k, v in parity_report["checks"].items() if not v["ok"])
        raise TS.TableCompletionError("PARITY_FAIL:" + ",".join(failed))

    paths = {
        "p0": p0_path,
        "p1": p1_path,
        "r1c": r1c_path,
        "benchmark_fit": bfit_path,
        "benchmark": bres_path,
    }
    if tuning_seal_path is not None:
        paths["tuning_seal_manifest"] = tuning_seal_path
    if tuning_summary_path is not None:
        paths["tuning"] = tuning_summary_path
    provenance = X.provenance(paths)
    provenance["schema"] = TS.SCHEMA
    provenance["version"] = TS.VERSION
    provenance["benchmark_seal_manifest_sha256"] = seal_sha
    provenance["data_digests"] = dict(d.digests)
    provenance["tuning_score_parity"] = (
        "CHECKED" if (a.include_tuning_deltas and tuning_result is not None)
        else "SKIPPED_NO_TUNING_RESULT" if a.include_tuning_deltas
        else "NOT_REQUESTED"
    )
    provenance["sequence_comparator_check"] = "CHECKED" if a.check_sequence_comparators else "NOT_REQUESTED"

    res["parity"] = parity_report
    res["provenance"] = provenance

    store = E.Store(store_root)
    E.begin_score(store, seal_sha)
    restricted_sha = store.save_json(E.RESULT, res)
    summary = TS.summarize(res, parity_report, provenance, restricted_sha)
    E.save_summary(summary_path, summary, mode=0o600)


def main(argv=None):
    a = parse_args(argv)
    import common as C
    import extension_context as E
    from fullpop_scope import FullPopError
    from table_completion_score import TableCompletionError
    try:
        execute(a)
    except E.Refused as exc:
        print(f"TABLE_COMPLETION_REFUSED {exc}")
        return 10
    except (C.SourceError, FullPopError, TableCompletionError) as exc:
        print(f"TABLE_COMPLETION_STOP {exc}")
        return 20
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        # Never echo a data-derived value or identifier from an exception.
        print(f"TABLE_COMPLETION_STOP {type(exc).__name__}")
        return 20
    print("TABLE_COMPLETION_COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
