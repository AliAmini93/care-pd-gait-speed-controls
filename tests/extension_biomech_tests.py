#!/usr/bin/env python3
"""Synthetic tests of the biomechanical-descriptor analysis: descriptors, exclusion rule, nested selection, command.

Parametric gait with known amplitudes and frequencies, and a random body template. Every number here is fabricated
and is never evidence.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "care_pd"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import p1_core as Q  # noqa: E402
import p1_smoke_tests as T1  # noqa: E402

Q.CONFIGS = T1.FAST          # shrunk tree learners; set before the modules that copy the list are imported
import biomech_common as BC  # noqa: E402
import biomech_features as B  # noqa: E402
import biomech_fit as FF  # noqa: E402
import biomech_select as D  # noqa: E402
import extension_fixtures as F  # noqa: E402
import run_biomech as RB  # noqa: E402
import sequence_metrics as MET  # noqa: E402

FAILS = []
J0 = F.template()
WORKERS = min(4, os.cpu_count() or 1)


def check(cond, name):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        FAILS.append(name)


def refused(fn, text=""):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except (BC.BiomechError, FileExistsError) as e:
        return text in str(e)
    return False


def describe(**kw):
    v, aux = B.walk_features(F.walk(**kw), kw.get("fps", 30.0), J0, return_aux=True)
    return dict(zip(B.NAMES, v)), aux


def test_descriptors():
    a, aux = describe()
    check(len(a) == 25 and all(np.isfinite(v) for v in a.values()), "all 25 descriptors are defined on a clean eight-second walk")
    check(all(abs(describe(f=f)[1]["f0"] - f) < 0.02 for f in (0.7, 1.0, 1.3)), "the stride frequency is recovered")
    check(describe(hip=0.45)[0]["G01_step_amp"] > a["G01_step_amp"] * 1.15, "a larger hip swing gives a larger step amplitude")
    check(a["G02_step_amp_asym"] < 0.05 and a["G06_arm_swing_asym"] < 0.05, "a symmetric walk has almost no asymmetry")
    check(describe(arm_r=0.05)[0]["G06_arm_swing_asym"] > 0.3, "one still arm is seen as arm-swing asymmetry")
    turned = describe(yaw=1.2)[0]
    check(all(abs(a[k] - turned[k]) < 1e-6 for k in a), "descriptors do not depend on the walking direction")
    fast = describe(fps=150.0)[0]
    check(max(abs(a[k] - fast[k]) for k in ("G01_step_amp", "G05_arm_swing_amp", "G10_knee_flex_median")) < 0.02, "150 Hz and 30 Hz recordings agree")
    brief = describe(duration=2.0)[0]
    check(np.isnan(brief["C03_cov_half_drift"]) and np.isnan(brief["T06_step_amp_cv"]), "descriptors that need a long walk are missing on a short one")


def test_exclusion():
    d, X = F.biomech_data()
    n = X.shape[0]
    X[:, 3] = 1.0
    X[np.flatnonzero(d.cohort == 2)[: int(0.4 * (d.cohort == 2).sum()) + 1], 5] = np.nan
    f0 = np.ones(n)
    _, final = D.feature_qc(list(B.NAMES), X, d, f0, np.ones(n, dtype=bool), np.full(n, 200))
    check(B.NAMES[3] not in final and B.NAMES[5] not in final and len(final) == 23, "a constant and an often-missing descriptor are excluded")


def select(d, X, root):
    store = BC.Store(root)
    _, _, dig, regimes, _ = BC.recompute_splits(d)
    with contextlib.redirect_stdout(io.StringIO()):
        r = D.run_selection(d, X, list(B.NAMES), regimes, store, WORKERS, {"dev": True})
    return store, r, dig


def leave_one_out(result):
    """{arm: probabilities} of the leave-one-cohort-out regime."""
    g = result["groups"]["R3"]
    return g[0] if isinstance(g, tuple) else g


def test_selection(tmp):
    d, X = F.biomech_data(signal=1.5)
    store, r, dig = select(d, X, tmp / "a")
    check({"S.REF", "S", "B", "S+B", "S+KS", "S+KS.REF"} <= set(r["selection"]), "every main arm is selected")
    rows = d.cohort == 0
    y = d.vault.splitter_view()
    y[rows] = (y[rows] + 1) % 3
    d2 = BC.Data(d.cohort, d.subject, d.speed, d.duration, d.kin, d.digest, d.medication, BC.LabelVault(y), fabricated=True)
    _, r2, _ = select(d2, X, tmp / "b")
    g, g2 = leave_one_out(r), leave_one_out(r2)
    check(bool(g) and all(np.array_equal(np.asarray(g[a])[rows], np.asarray(g2[a])[rows]) for a in g),
          "changed grades of a held-out cohort leave its predictions identical")
    X3 = X.copy()
    X3[np.flatnonzero(rows)[:3]] += 50.0
    _, r3, _ = select(d, X3, tmp / "c")
    g3 = leave_one_out(r3)
    rest = np.flatnonzero(rows)[3:]
    check(all(np.array_equal(np.asarray(g[a])[rest], np.asarray(g3[a])[rest]) for a in g),
          "changed held-out descriptors do not move the imputation, scaling or selection of other walks")

    seldoc = {a: {rn: {str(o): v for o, v in p.items()} for rn, p in x.items()} for a, x in r["selection"].items()}
    with contextlib.redirect_stdout(io.StringIO()):
        FF.seal(store, r["groups"], seldoc, {"data_digest": d.digest, "split_digest": dig, "n_units": len(r["units"])})
    check(refused(lambda: d.vault.release({"sealed": True}), "WITHOUT_VERIFIED_SEAL"), "the vault releases no grades without a verified seal")
    victim = next(p for p in sorted((tmp / "a").rglob("*.npz")) if "seal" in p.as_posix())
    good = victim.read_bytes()
    victim.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    check(refused(lambda: FF.verify_seal(store)), "a changed sealed file stops scoring")
    victim.write_bytes(good)
    record = tmp / "a" / "sealed" / "seal_manifest.json"
    text = record.read_text(encoding="utf-8")
    for damage in (text[: len(text) // 2], "[1]"):
        record.write_text(damage, encoding="utf-8")
        check(refused(lambda: D.run_score(d, store, F.draws(d)), "STORE_RECORD_UNREADABLE"), "a damaged record stops scoring with a store error")
    record.write_text(text, encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        docs = D.run_score(d, store, F.draws(d))
    family = docs["biomech_R3.json"]["body"]["primary_family"]
    check(len(family["contrasts"]) == 2 and isinstance(family["decision"], str), "two primary contrasts are scored at leave-one-cohort-out")
    check(refused(lambda: D.run_score(d, store, F.draws(d))), "a second scoring is refused")


def test_command(tmp):
    """features, select and score through the real entry point on fabricated pickles."""
    paths = F.assets(tmp / "assets", checkpoint=False)
    people = {"3DGait": (9, 2), "BMCLab": (9, 2), "PD-GaM": (9, 3), "T-SDU-PD": (9, 3)}
    F.redirect(F.cohorts(design=people, seconds=(4.5, 7.0), grades={"3DGait": 4}), tmp / "data")
    MET.draw_set = lambda: (F.draws(BC.load_data(tmp / "data", need_grade=False, medication=False)), "FABRICATED")
    argv = ["--data-dir", str(tmp / "data"), "--out-dir", str(tmp / "out"), "--workers", str(WORKERS)]

    def run(step, *more):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = RB.main([step, *argv, *more])
        return code, out.getvalue()

    body = ["--smpl", str(paths["SMPL_NEUTRAL.npz"])]
    check(run("select")[0] == 20, "selection refuses to start before the features")
    code, text = run("features", *body)
    check(code == 20 and "TERMS_NOT_ACCEPTED" in text, "the body model is not opened without the terms flag")
    code, text = run("features", *body, "--accept-third-party-terms")
    check(code == 0, "the feature step completes " + (text.strip()[-120:] if code else ""))
    check(run("features", *body, "--accept-third-party-terms")[0] == 10, "features are computed once per folder")
    check(run("score")[0] == 20, "scoring refuses to start before a selection")
    code, text = run("select")
    check(code == 0, "the selection step completes and seals " + (text.strip()[-120:] if code else ""))
    store = tmp / "out" / "restricted" / "biomech"
    features = json.loads((store / "features" / "manifest.json").read_text())
    other = json.dumps({**features, "b_final": features["b_final"][1:]}).encode()
    for path, damages in ((store / "features" / "manifest.json", (b"{", b"{}", None, other)), (store / "sealed" / "seal_manifest.json", (b"{", b"{}")),
                          (store / "sealed" / "selection.json", (None,)), (store / "sealed" / "R3.npz", (None, b"x"))):
        good = path.read_bytes()
        for damage in damages:
            path.unlink() if damage is None else path.write_bytes(damage)
            code, text = run("score")
            check(code == 20 and not (store / "score" / "scored.json").exists(),
                  f"{path.parent.name}/{path.name}: a {'missing' if damage is None else 'damaged or changed'} file gives exit code 20 and the score stays available")
            path.write_bytes(good)
    (store / "features" / "manifest.json").write_text(json.dumps({**features, "excluded": {"edited": "entry"}}))
    code, text = run("score")
    check(code == 0, "the score step completes " + (text.strip()[-120:] if code else ""))
    check(run("score")[0] == 10, "scoring happens once per folder")
    if code == 0:
        text = (tmp / "out" / "biomech.json").read_text()
        res = json.loads(text)
        check("edited" not in text and len(res["descriptors_retained"]) + len(res["descriptors_excluded"]) == 25, "the list of excluded descriptors follows from the sealed list of kept ones")
        check(res["status"] == "SCORED" and F.MARK not in text and "per_cohort" not in text, "the summary holds no participant key and no per-cohort value")


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_descriptors()
        test_exclusion()
        test_selection(tmp)
        test_command(tmp)
    if FAILS:
        print(f"EXTENSION_BIOMECH_FAILED {len(FAILS)}")
        return 1
    print("EXTENSION_BIOMECH_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
