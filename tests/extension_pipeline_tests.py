#!/usr/bin/env python3
"""End-to-end synthetic test of the extension commands through their real entry points.

Small fabricated pickles are written to a temporary folder; the file pins and size gates are redirected to them for this
process only. P0, P1, benchmark, search I, search II, the multi-objective search, the sequence analysis and the tuning
analysis run in order, so every anchor check reads a real upstream result. Tree learners, training schedules and the
bootstrap are shrunk. Every number here is fabricated and is never evidence.
"""
from __future__ import annotations

import contextlib
import functools
import io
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

import p0_core as P  # noqa: E402
import p1_core as Q  # noqa: E402
import p1_smoke_tests as T1  # noqa: E402

Q.CONFIGS = T1.FAST          # shrunk tree learners; set before the modules that copy the list are imported
import extension_cli as L  # noqa: E402
import extension_context as E  # noqa: E402
import extension_fixtures as F  # noqa: E402
import extension_stages as ST  # noqa: E402
import run_benchmark as RB  # noqa: E402
import run_ordinal as RO  # noqa: E402
import run_p0 as R0  # noqa: E402
import run_p1 as R1  # noqa: E402
import search_constants as K  # noqa: E402

FAILS = []
WORKERS = str(min(4, os.cpu_count() or 1))
PEOPLE = {"3DGait": (12, 3), "BMCLab": (9, 4), "PD-GaM": (12, 4), "T-SDU-PD": (9, 4)}


def check(cond, name):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        FAILS.append(name)


def run(fn, *args):
    """(exit code, printed text) of one command; the last printed line is shown when the command did not finish."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = fn(*args)
    text = out.getvalue()
    if code not in (0, 10, 20):
        print("UNEXPECTED_EXIT", code, text[-200:])
    return code, text


def all_true(x):
    return all(all_true(v) for v in x.values()) if isinstance(x, dict) else x is True


def tail(code, text):
    return "" if code == 0 else " [" + text.strip()[-160:] + "]"


def test_tabular(argv, out):
    check(run(RB.main, argv)[0] == 20 and not (out / "restricted").exists(), "the benchmark refuses to start without P0 and P1")
    check(run(R0.main, argv)[0] == 0 and run(R1.main, argv)[0] == 0, "P0 and P1 complete on fabricated files")
    check(run(RO.main, ["search1", *argv])[0] == 20, "search I refuses to start without the benchmark")
    check(run(RB.main, argv + ["--stage", "score"])[0] == 20, "scoring refuses to start before a fit")
    code, text = run(RB.main, argv)
    check(code == 0 and json.loads((out / "benchmark.json").read_text())["parity"]["benchmark_reproduces_p1"],
          "the benchmark completes and its three-grade arm reproduces the real P1 speed arm" + tail(code, text))
    check(run(RB.main, argv)[0] == 10, "a completed benchmark is not repeated")
    for name in ("search1", "search2", "multiobjective"):
        fit, score = [name, *argv, "--stage", "fit", "--workers", WORKERS], [name, *argv, "--stage", "score"]
        leftover = out / "restricted" / name / "sealed"
        leftover.mkdir(parents=True)
        code, text = run(RO.main, fit)
        check(code == 10 and "UNFINISHED_FIT_FOUND" in text, f"{name}: files of an interrupted fit are never overwritten")
        leftover.rmdir()
        kept, pool = {}, ST._pool
        ST._pool = lambda *a, kept=kept, pool=pool: kept.setdefault("folds", pool(*a))
        code, text = run(RO.main, fit)
        ST._pool = pool
        check(code == 0, f"{name}: the fit stage seals its predictions" + tail(code, text))
        if code:
            blocked = out / f"{name}_fit_blocked.json"
            print(blocked.read_text()[-1500:] if blocked.is_file() else "")
            continue
        receipt = json.loads((out / f"{name}_fit.json").read_text())
        check(receipt["status"] == "SEALED" and all_true(receipt["checks"]), f"{name}: every firewall, mutation and anchor check is true")
        check(run(RO.main, fit)[0] == 10, f"{name}: a sealed fit is not repeated")
        if name == "search2":
            bench = L.upstream_result(out, "benchmark")
            ST._pool = lambda *a, kept=kept: kept["folds"]
            table = L.table(Path(argv[1]))
            same = ST.fit_search2(table, E.Store(out / "restricted" / "anchor_a"), bench)
            chosen = bench["fit"]["selected_candidate"]["A1_G3IN_OFFICIAL"]
            chosen["BMCLab"] = next(c[0] for c in Q.CONFIGS if c[0] != chosen["BMCLab"])
            other = E.Store(out / "restricted" / "anchor_b")
            res = ST.fit_search2(table, other, bench)
            ST._pool = pool
            check(same["status"] == "SEALED" and res["status"].startswith("BLOCKED") and not other.exists("sealed"),
                  "search2: nothing is sealed when the anchor differs from the benchmark result")
        store = out / "restricted" / name
        victim = sorted(store.glob("sealed/*.npz"))[0]
        good = victim.read_bytes()
        victim.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        code, text = run(RO.main, score)
        check(code == 20 and "STORE_HASH_MISMATCH" in text and not (store / E.SCORED).exists(),
              f"{name}: a changed sealed file stops scoring before any grade is used")
        victim.write_bytes(good)
        code, text = run(RO.main, score)
        check(code == 0 and all_true(json.loads((out / f"{name}.json").read_text())["parity"]),
              f"{name}: scoring completes and the anchors reproduce the upstream results" + tail(code, text))
        check(run(RO.main, score)[0] == 10 and (store / E.SCORED).is_file(), f"{name}: scoring happens once")
        check(oct(store.stat().st_mode & 0o777) == "0o700"
              and all(p.stat().st_mode & 0o077 == 0 for p in store.rglob("*") if p.is_file()), f"{name}: the restricted store is readable by its owner only")


def test_sequence(argv, out, tmp):
    import run_sequence as RS
    import sequence_campaign as D
    import sequence_common as CM
    import sequence_pipeline as PL
    paths = F.assets(tmp / "assets")
    toy = tmp / "toy.py"
    toy.write_text(F.TOY_NETWORK, encoding="utf-8")
    transform = tmp / "transform.py"
    transform.write_text(F.TOY_TRANSFORM, encoding="utf-8")
    PL.Plan = functools.partial(PL.Plan, seeds=(20261201,), snapshots=(1, 2), e_max=2, batch=8, locked=False)
    D.RunContext = functools.partial(D.RunContext, m08_settings=(("s1_L64", 20261201, 64),), draws=F.draws, draw_label="FABRICATED")
    terms = ["--smpl", str(paths["SMPL_NEUTRAL.npz"]), "--accept-third-party-terms"]
    nets = ["--h36m-regressor", str(paths["J_regressor_h36m_correct.npy"]), "--motionbert-checkpoint",
            str(paths["MB_release/latest_epoch.bin"]), "--device", "cpu"]
    check(run(RS.main, ["score", *argv])[0] == 20, "sequence: scoring refuses to start before the comparators")
    code, text = run(RS.main, ["comparators", *argv])
    check(code == 0, "sequence: the comparators reproduce the real P1 result" + tail(code, text))
    p1_file, receipt = out / "p1_strong_models.json", out / "restricted" / "sequence" / "replay" / "replay_receipt.json"
    good, kept = p1_file.read_text(encoding="utf-8"), receipt.read_text(encoding="utf-8")
    changed = json.loads(good)
    changed["arms_inductive_strong"]["S"]["macro_f1"]["M"]["point"] += 0.01
    p1_file.write_text(json.dumps(changed), encoding="utf-8")
    code, text = run(RS.main, ["comparators", *argv])
    check(code == 20 and "COMPARATOR_PARITY" in text, "sequence: comparators are checked again after the P1 output changed" + tail(code, text))
    p1_file.write_text(good, encoding="utf-8")
    code, text = run(RS.main, ["score", *argv])
    check(code == 20 and "COMPARATORS_NOT_READY" in text, "sequence: no score after a failed comparator check")
    code, text = run(RS.main, ["comparators", *argv])
    check(code == 0 and json.loads(receipt.read_text(encoding="utf-8"))["p1_digest"] == json.loads(kept)["p1_digest"], "sequence: the comparators pass again for the original P1 output" + tail(code, text))
    code, text = run(RS.main, ["train", "--family", "M02", *argv, *terms])
    check(code == 20 and "NETWORK_NOT_DISTRIBUTED" in text, "sequence: CTR-GCN stops without a user network")
    for family, more in (("M02", ["--network-module", f"M02={toy}", "--device", "cpu"]), ("M05a", nets)):
        code, text = run(RS.main, ["train", "--family", family, *argv, *terms, *more])
        check(code == 0, f"sequence: {family} trains through the command" + tail(code, text))
    code, text = run(RS.main, ["multirocket", *argv, *terms])
    check(code == 20 and "NETWORK_NOT_DISTRIBUTED:M08" in text, "sequence: MultiROCKET stops without a user transform")
    code, text = run(RS.main, ["multirocket", *argv, *terms, "--network-module", f"M08={transform}"])
    check(code == 0, "sequence: MultiROCKET runs through the command with a user transform" + tail(code, text))
    CM._NETWORKS.clear()
    code, text = run(RS.main, ["score", *argv, "--give-up", "M04"])
    spent = [p for p in ("sealed/seal_manifest.json", "score/scored.json") if (out / "restricted" / "sequence" / p).exists()]
    check(code == 20 and "NETWORK_MODULE_NEEDED" in text and not spent, "sequence: without the network file the one-time score is not used up")
    code, text = run(RS.main, ["score", *argv, "--give-up", "M04", "--network-module", f"M02={toy}", "--network-module", f"M08={transform}",
                               "--accept-third-party-terms"])
    check(code == 0, "sequence: scoring completes" + tail(code, text))
    if code == 0:
        res = json.loads((out / "sequence.json").read_text())
        check(res["primary_divisor"] == 8 and res["family_status"]["M04"] == "INCOMPLETE" and res["primary"]["M01"]["class"] == "NOT_RUN",
              "sequence: untrained methods are named and keep their slots")
        check(sorted(res["user_module_sha256"]) == ["M02", "M08"], "sequence: the summary names the user modules by hash")
        check({"S", "S_LR", "S_NOISE3"} == set(res["controls"]) and "fused" in res["families"]["M05a"]["arms"], "sequence: the summary holds the controls and the trained families")
    check(run(RS.main, ["score", *argv])[0] == 10, "sequence: scoring happens once")


def test_tuning(argv, out, tmp):
    import extension_tuning_tests as TT
    import run_tuning as RT
    import tuning_manifest as M
    import tuning_reference as SEQ
    import sequence_common as CM
    import tuning_score as SCO
    M.real_manifest = lambda k, s, d: TT.reduced_manifest(k, s, d)
    SCO.draw_counts = lambda env, ctx: F.draws(ctx.data)
    SEQ.SEEDS = (20261201,)
    terms = ["--smpl", str(tmp / "assets" / "body.npz"), "--accept-third-party-terms"]
    m08 = ["--network-module", f"M08={tmp / 'transform.py'}", "--accept-third-party-terms"]
    CM._NETWORKS.clear()
    check(run(RT.main, ["cpu_tab", *argv])[0] == 20, "tuning: no step runs before prepare")
    code, text = run(RT.main, ["prepare", "--families", "M08", *argv])
    check(code == 0, "tuning: folds and search manifest are frozen" + tail(code, text))
    check(run(RT.main, ["prepare", *argv])[0] != 0, "tuning: the families of a run cannot be changed afterwards")
    code, text = run(RT.main, ["m08", *argv, *terms])
    check(code == 20 and "NETWORK_NOT_DISTRIBUTED:M08" in text, "tuning: the MultiROCKET step stops without a user transform")
    for step, more in (("cpu_tab", []), ("score", None), ("m08", terms + m08), ("screen", terms), ("confirm", terms), ("final", terms), ("readout", m08)):
        CM._NETWORKS.clear()
        code, text = run(RT.main, [step, *argv, *(m08 if more is None else more)])
        if more is None:
            check(code == 20 and "RUN_THESE_STEPS_FIRST:m08" in text and not (out / "restricted" / "tuning" / "sealed" / "seal_manifest.json").exists(),
                  "tuning: the one-time score is not used up while steps are missing")
            continue
        check(code == 0, f"tuning: step {step} completes" + tail(code, text))
    check(run(RT.main, ["ref", "--family", "M02", *argv, *terms])[0] == 20, "tuning: a family outside the run is refused")
    CM._NETWORKS.clear()
    code, text = run(RT.main, ["score", *argv])
    check(code == 20 and "NETWORK_NOT_DISTRIBUTED:M08" in text, "tuning: the score asks for the user transform before anything is sealed")
    store = out / "restricted" / "tuning"
    unit = next(p for p in sorted((store / "units").glob("*.json")) if p.name.startswith("M08"))
    for name, path in (("search manifest", store / "manifest.json"), ("fold record", store / "splits" / "manifest.json"),
                       ("fold file", store / "splits" / "folds.npz"), ("unit record", unit)):
        good = path.read_bytes()
        for damage in (good[: len(good) // 2], b"[1, 2]", *([b"{}"] if path is not unit else [])):
            path.write_bytes(damage)
            code, text = run(RT.main, ["score", *argv, *m08])
            check(code == 20 and "STORE_RECORD_UNREADABLE" in text and not (store / "sealed" / "seal_manifest.json").exists(),
                  f"tuning: a damaged {name} gives exit code 20 and the score stays available" + tail(code, text))
        path.write_bytes(good)
    frozen = store / "manifest.json"
    original = json.loads(frozen.read_text(encoding="utf-8"))
    for field, value in (("tuned_candidates", {**original["tuned_candidates"], "M08": ["REF"]}), ("k", 4), ("k", None), ("units", 3)):
        frozen.write_text(json.dumps({**original, field: value}, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        code, text = run(RT.main, ["score", *argv, *m08])
        check(code == 20 and "another search manifest" in text, f"tuning: a search manifest with an edited {field} is refused")
    (store / "manifest.json").write_bytes(b"{")
    code, text = run(RT.main, ["prepare", "--families", "M08", *argv])
    check(code == 20 and "STORE_RECORD_UNREADABLE" in text, "tuning: prepare reports a damaged manifest as damaged")
    (store / "manifest.json").unlink()
    code, text = run(RT.main, ["prepare", "--families", "M08", *argv])
    check(code == 0, "tuning: prepare writes a deleted manifest again" + tail(code, text))
    code, text = run(RT.main, ["score", *argv, *m08])
    check(code == 0, "tuning: scoring completes" + tail(code, text))
    if code == 0:
        res = json.loads((out / "tuning.json").read_text())
        check(list(res["user_module_sha256"]) == ["M08"], "tuning: the summary names the user modules by hash")
        check(res["d1_slots"] == 24 and "M08" in res["saturation_readout"], "tuning: the summary keeps 24 slots and the saturation class")
    check(run(RT.main, ["score", *argv])[0] == 10, "tuning: scoring happens once")


def test_grade3(out):
    """Values about grade 3 alone are in the restricted result and not in the summaries."""
    full = json.loads((out / "restricted" / "multiobjective" / E.RESULT).read_text())
    mo, s2 = (json.loads((out / f"{n}.json").read_text()) for n in ("multiobjective", "search2"))
    hidden = {"recall_g3", "grade3_f1", "worst_class_sensitivity", "utility_o6", "pred3_share_all"}
    t4 = mo["tasks"]["T4"]
    check(hidden <= set(full["tasks"]["T4"]["arms"]["FULL_O1"]) and set(t4["withheld"]) == hidden
          and not any(hidden & set(row) for arm, row in t4.items() if arm != "withheld"), "grade-3 values of the four-grade task are withheld from every arm")
    check(not any(hidden & set(row) for row in s2["arms"].values()) and "pred3_share_all" not in json.dumps(s2["contrasts"]), "search2: the summary states no share of all walks predicted as grade 3")
    members = {k: v for f in mo["families"].values() for k, v in f["members"].items()}
    shown = {k for k, v in members.items() if v != "WITHHELD_GRADE3_VALUE"}
    check(not any(k.startswith("T4") and (k.endswith(tuple(hidden)) or k.split(":")[1] in ("O5", "O6") and "guard" not in k) for k in shown)
          and "T4:O1:vs_anchor" in shown and "T3:O5:vs_anchor" in shown and len(members) > len(shown) > 60, "the contrasts of these values are withheld and named")
    check(all(mo["decisions"]["T4"][o]["verdict"] == "WITHHELD_GRADE3_VALUE" for o in ("O5", "O6"))
          and all("guards_established" not in d for d in mo["decisions"]["T4"].values()) and "g3_preserved" not in s2["verdict"],
          "decisions do not state a grade-3 condition")


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        data, out = tmp / "data", tmp / "out"
        F.redirect(F.cohorts(design=PEOPLE, seconds=(1.4, 3.4), grades={"3DGait": 4, "PD-GaM": 4}), data)
        argv = ["--data-dir", str(data), "--out-dir", str(out)]
        real = (P.run_analysis, P.null_calibration, Q.run_analysis, Q.finish_with_null)
        P.run_analysis = lambda t: real[0](t, n_boot=20)
        P.null_calibration = lambda t, o: real[1](t, o, n_perm=2)
        Q.run_analysis = lambda t: real[2](t, n_boot=20, configs=Q.CONFIGS)
        Q.finish_with_null = lambda t, r, s: real[3](t, r, s, n_null=3, null_budget_s=60)
        P.N_BOOT, K.N_BOOT = 20, 200
        test_tabular(argv, out)
        test_sequence(argv, out, tmp)
        test_tuning(argv, out, tmp)
        text = "".join(p.read_text(encoding="utf-8") for p in sorted(out.glob("*.json")))
        check(F.MARK not in text, "no summary holds a participant or walk key")
        names = ("benchmark", "search1", "search2", "multiobjective", "sequence", "tuning")
        text = "".join((out / f"{n}.json").read_text() for n in names if (out / f"{n}.json").is_file())
        check("confusion" not in text and "per_cohort" not in text and "oracle" not in text.lower(),
              "no extension summary holds a confusion matrix, a per-cohort metric or an oracle value")
        test_grade3(out)
    if FAILS:
        print(f"EXTENSION_PIPELINE_FAILED {len(FAILS)}")
        return 1
    print("EXTENSION_PIPELINE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
