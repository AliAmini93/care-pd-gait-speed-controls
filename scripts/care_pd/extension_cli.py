"""Command-line orchestration shared by the extension entry points.

Order of refusal: usage, output paths, completed stage, upstream results, package versions, data. The pinned data
files are opened only after every upstream result was validated.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn

import common as C
import extension_context as E
import extension_stages as ST
import p1_core as Q
import release_context as X

UPSTREAM = {"benchmark": (), "search1": ("benchmark",), "search2": ("benchmark",), "multiobjective": ("benchmark", "search1")}
STAGES = ("all", "fit", "score")


def parser(commands, doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if len(commands) > 1:
        p.add_argument("command", choices=commands)
    p.add_argument("--data-dir", type=Path, required=True, help="the four pinned *_canonical.pkl files, outside this repository")
    p.add_argument("--out-dir", type=Path, required=True, help="local result folder outside this repository")
    p.add_argument("--p0-result", type=Path, help="default: <out-dir>/p0.json")
    p.add_argument("--p1-result", type=Path, help="default: <out-dir>/p1_strong_models.json")
    p.add_argument("--stage", choices=STAGES, default="all")
    if tuple(commands) != ("benchmark",):
        p.add_argument("--workers", type=int, default=1, help="worker processes for the fit stage; results do not depend on it")
    p.set_defaults(workers=1)
    return p


def store_of(out_dir, name):
    return E.Store(Path(out_dir) / "restricted" / name)


def upstream_result(out_dir, name):
    """The caller's own restricted result of an earlier analysis, tied to its summary by content hash."""
    head = X.read_aggregate(Path(out_dir) / (name + ".json"), "SCORED")
    return store_of(out_dir, name).load_json(E.RESULT, head.get("restricted_result_sha256") or "MISSING")


def versions():
    Q.check_versions(np.__version__, scipy.__version__, sklearn.__version__)


def table(data_dir):
    t = E.build_table(E.load_objects(data_dir))
    E.check_totals(t)
    return t


def execute(name, a, t, ups, p1):
    store = store_of(a.out_dir, name)
    if a.stage in ("all", "fit"):
        args = {"benchmark": (), "search1": (ups.get("benchmark"),), "search2": (ups.get("benchmark"),),
                "multiobjective": (ups.get("benchmark"), ups.get("search1"))}[name]
        receipt = getattr(ST, "fit_" + name)(t, store, *args, workers=a.workers)
        if receipt["status"] != "SEALED":
            E.save_summary(a.out_dir / (name + "_fit_blocked.json"), receipt)
            raise C.SourceError("EXTENSION_FIT_CHECK_FAILED")
        E.save_summary(a.out_dir / (name + "_fit.json"), receipt)
    if a.stage in ("all", "score"):
        receipt = X.read_aggregate(a.out_dir / (name + "_fit.json"), "SEALED")
        args = {"benchmark": (p1,), "search1": (ups.get("benchmark"),), "search2": (ups.get("benchmark"),),
                "multiobjective": (ups.get("benchmark"), ups.get("search1"), p1)}[name]
        res = getattr(ST, "score_" + name)(t, store, receipt, *args)
        sha = store.save_json(E.RESULT, res)
        paths = {"p0": a.p0_result, "p1": a.p1_result, "fit": a.out_dir / (name + "_fit.json")}
        paths.update({u: a.out_dir / (u + ".json") for u in UPSTREAM[name]})
        E.save_summary(a.out_dir / (name + ".json"), {
            **ST.summarize(name, res), "scope": "EXPLORATORY_NONCLINICAL_LOCAL_RERUN", "restricted_result_sha256": sha,
            "seal_manifest_sha256": receipt["seal_manifest_sha256"], "provenance": X.provenance(paths)})
        if res["status"] != "SCORED":
            raise C.SourceError("EXTENSION_PARITY_FAILED")


def run_tabular(commands, doc, argv=None):
    p = parser(commands, doc)
    a = p.parse_args(argv)
    if a.workers < 1:
        p.error("--workers must be at least 1")
    name = a.command if len(commands) > 1 else commands[0]
    try:
        a.data_dir, a.out_dir = X.outside_repo(a.data_dir), X.outside_repo(a.out_dir)
        a.p0_result = a.p0_result or a.out_dir / "p0.json"
        a.p1_result = a.p1_result or a.out_dir / "p1_strong_models.json"
        done = [a.out_dir / (name + s) for s in {"all": ("_fit.json", ".json"), "fit": ("_fit.json",), "score": (".json",)}[a.stage]]
        if any(f.exists() for f in done):
            print("EXTENSION_REFUSED RESULT_EXISTS")
            return 10
        _, p1 = X.prior_results(a.p0_result, a.p1_result)
        ups = {u: upstream_result(a.out_dir, u) for u in UPSTREAM[name]}
        if a.stage == "score":
            X.read_aggregate(a.out_dir / (name + "_fit.json"), "SEALED")
        versions()
        execute(name, a, table(a.data_dir), ups, p1)
    except E.Refused as e:
        print(f"EXTENSION_REFUSED {e}")
        return 10
    except C.SourceError as e:
        print(f"EXTENSION_STOP {e}")
        return 20
    print(f"EXTENSION_COMPLETE {name} {a.stage}")
    return 0


if __name__ == "__main__":
    sys.exit("extension_cli is a library; use run_benchmark.py or run_ordinal.py")
