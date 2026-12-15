"""Shared command-line parts of run_sequence.py, run_tuning.py and run_biomech.py.

Order of refusal: usage, output paths, completed step, upstream P0 and P1 results, package versions, third-party files
and terms, data. Third-party files are opened only after --accept-third-party-terms was given.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import common as C
import extension_context as E
import release_context as X
import sequence_common as CM

BASE_METRICS = ("macro_f1", "balanced_accuracy", "ordinal_mae", "qwk")
SCOPE = "EXPLORATORY_NONCLINICAL_LOCAL_RERUN"
EXIT_TEXT = "Exit codes: 0 complete, 2 usage, 10 step already completed, 20 an input, terms, parity or fit check failed."


def parser(doc, steps, p1=True):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=steps)
    p.add_argument("--data-dir", type=Path, required=True, help="the four pinned *_canonical.pkl files, outside this repository")
    p.add_argument("--out-dir", type=Path, required=True, help="local result folder outside this repository")
    if p1:
        p.add_argument("--p0-result", type=Path, help="default: <out-dir>/p0.json")
        p.add_argument("--p1-result", type=Path, help="default: <out-dir>/p1_strong_models.json")
    p.add_argument("--smpl", type=Path, help="your licensed SMPL_NEUTRAL.npz")
    p.add_argument("--accept-third-party-terms", action="store_true",
                   help="you confirm that you hold the rights to use every third-party file named on this command line")
    return p


def network_options(p):
    p.add_argument("--h36m-regressor", type=Path, help="your J_regressor_h36m_correct.npy (MotionBERT families)")
    p.add_argument("--motionbert-checkpoint", type=Path, help="your MB_release/latest_epoch.bin (MotionBERT families)")
    p.add_argument("--network-module", action="append", default=[], metavar="FAMILY=FILE",
                   help="Python file for M02, M04 (networks) or M08 (window transform); it is executed, so use only a file you trust")
    p.add_argument("--device", default="cuda", help="torch device of the network steps (default: cuda)")


def register(a, need):
    """Register the third-party files that this step needs. need: asset names and adapter families."""
    paths = {"SMPL_NEUTRAL.npz": a.smpl, "J_regressor_h36m_correct.npy": getattr(a, "h36m_regressor", None),
             "MB_release/latest_epoch.bin": getattr(a, "motionbert_checkpoint", None)}
    CM.use_assets(paths, a.accept_third_party_terms)
    modules = {}
    for item in getattr(a, "network_module", []):
        family, sep, path = item.partition("=")
        if not sep:
            raise CM.PreflightError("NETWORK_MODULE_OPTION: use FAMILY=FILE")
        modules[family] = path
    for family, path in modules.items():
        if not a.accept_third_party_terms:
            raise CM.PreflightError("THIRD_PARTY_TERMS_NOT_ACCEPTED:" + family)
        CM.register_network(family, path)
    for key in need:
        if key in CM.ADAPTER_FAMILIES:
            if CM.network_sha256(key) is None:
                raise CM.PreflightError("NETWORK_NOT_DISTRIBUTED:" + key + ": pass --network-module " + key + "=FILE")
        else:
            CM.asset_path(key)


def needs_of(families):
    """Third-party files of the given families."""
    out = ["SMPL_NEUTRAL.npz"]
    if {"M05a", "M05aF"} & set(families):
        out += ["J_regressor_h36m_correct.npy", "MB_release/latest_epoch.bin"]
    return out + [f for f in CM.ADAPTER_FAMILIES if f in families]


def locate(a):
    a.data_dir, a.out_dir = X.outside_repo(a.data_dir), X.outside_repo(a.out_dir)
    if hasattr(a, "p0_result"):
        a.p0_result = a.p0_result or a.out_dir / "p0.json"
        a.p1_result = a.p1_result or a.out_dir / "p1_strong_models.json"


def refuse_if_exists(path):
    if Path(path).exists():
        raise E.Refused("RESULT_EXISTS")


def equal_cohort_arms(arms):
    """{arm: {metric: equal-cohort point and interval}} of four overall metrics; per-cohort and per-grade parts stay
    in the restricted result."""
    return {a: {m: v for m, v in row.items() if m in BASE_METRICS} for a, row in E.summary_arms(arms).items()}


def guarded(tag, errors, fn, *args):
    """Run one step and translate refusals into the documented exit codes."""
    try:
        fn(*args)
    except E.Refused as e:
        print(f"{tag}_REFUSED {e}")
        return 10
    except SystemExit as e:
        text = str(e.code)
        print(f"{tag}_REFUSED {text}")
        return 10 if "already" in text else 20
    except (C.SourceError, CM.PreflightError, *errors) as e:
        print(f"{tag}_STOP {type(e).__name__} {e}")
        return 20
    return 0
