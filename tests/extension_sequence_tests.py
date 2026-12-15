#!/usr/bin/env python3
"""Synthetic tests of the sequence analysis: inputs, networks, refusals, training units, seal and score (CPU only).

Uses a random body template, a random checkpoint of a tiny backbone and a toy network. No third-party file is read.
Every number here is fabricated and is never evidence.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "care_pd"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
import extension_fixtures as F  # noqa: E402
import p1_core as Q  # noqa: E402
import sequence_campaign as D  # noqa: E402
import sequence_common as CM  # noqa: E402
import sequence_comparators as RP  # noqa: E402
import sequence_kinematics as K  # noqa: E402
import sequence_multirocket as MR  # noqa: E402
import sequence_pipeline as PL  # noqa: E402
import sequence_store as ST  # noqa: E402
import sequence_units as U  # noqa: E402
import tuning_train as T  # noqa: E402

torch.set_num_threads(1)
FAILS = []
PLAN = PL.Plan(seeds=(20261201,), snapshots=(1, 2), e_max=2, batch=8, locked=False)


def check(cond, name):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        FAILS.append(name)


def refused(fn, text=""):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except (CM.PreflightError, ST.CampaignError, C.SourceError, PL.BlockedSafeLoad, RP.ParityBlocked, SystemExit, RuntimeError) as e:
        return text in str(e)
    return False


def cli(script, *args):
    return subprocess.run([sys.executable, "-I", "-B", str(SCRIPTS / script), *args], capture_output=True, text=True)


def test_refusals(tmp):
    real = dict(CM.ASSET_SHA256)
    check(refused(lambda: CM.asset_path("SMPL_NEUTRAL.npz"), "TERMS_NOT_ACCEPTED"), "no third-party file is opened before the terms are accepted")
    CM.use_assets({"SMPL_NEUTRAL.npz": None}, True)
    check(refused(lambda: CM.asset_path("SMPL_NEUTRAL.npz"), "PATH_MISSING"), "a missing third-party file stops the command")
    wrong = tmp / "wrong.npz"
    wrong.write_bytes(b"not a body model")
    CM.use_assets({"SMPL_NEUTRAL.npz": wrong}, True)
    check(refused(lambda: CM.asset_path("SMPL_NEUTRAL.npz"), "SHA256_MISMATCH"), "a file that misses its pin is never parsed")
    CM.use_assets({"SMPL_NEUTRAL.npz": wrong}, "yes")
    check(refused(lambda: CM.asset_path("SMPL_NEUTRAL.npz"), "TERMS_NOT_ACCEPTED"), "only an explicit True accepts the terms")
    check(refused(lambda: CM.use_assets({"SMPL_NEUTRAL.npz": SCRIPTS / "common.py"}, True), "OUTSIDE"), "third-party files inside the repository are refused")
    for family in ("M02", "M04", "M08"):
        check(refused(lambda: CM.build_network(family), "NETWORK_NOT_DISTRIBUTED"), f"{family} stops because its code is not distributed")
    check(refused(lambda: CM.register_network("M05a", wrong), "NETWORK_FAMILY"), "no module can replace a distributed network")
    path = F.toy_network(tmp, "M02")
    check(CM.build_network("M02", base=4)(torch.zeros(2, 3, 64, 24), torch.ones(2, 64, dtype=torch.bool)).shape == (2, 3), "a user module is built through the adapter")
    path.write_text(F.TOY_NETWORK + "\n# changed\n")
    check(refused(lambda: CM.build_network("M02"), "MODULE_CHANGED"), "a user module that changed after registration is refused")
    path.write_text("x = 1\n")
    CM.register_network("M02", path)
    check(refused(lambda: CM.build_network("M02"), "WITHOUT_BUILD"), "a user module without build() is refused")
    x, mask = torch.zeros(2, 3, 64, 24), torch.ones(2, 64, dtype=torch.bool)
    for name, text, code in (("a syntax error", "x = 1\ndef build(:\n", "NETWORK_MODULE_FAILED:M02:SyntaxError at line 2"),
                             ("a missing import", "import no_such_package_here\n", "NETWORK_MODULE_FAILED:M02:ModuleNotFoundError at line 1"),
                             ("a build() without options", "def build():\n    pass\n", "NETWORK_MODULE_FAILED:M02:TypeError: "),
                             ("a build() that returns no network", "def build(**options):\n    return 3\n", "must return a torch.nn.Module"),
                             ("a wrong output shape", F.TOY_NETWORK.replace("torch.nn.Linear(base, 3)", "torch.nn.Linear(base, 4)"), "NETWORK_MODULE_OUTPUT_SHAPE")):
        path.write_text(text)
        CM.register_network("M02", path)
        check(refused(lambda: CM.build_network("M02", base=4)(x, mask), code), f"a user module with {name} stops with a message")
    check(set(real) == {"SMPL_NEUTRAL.npz", "J_regressor_h36m_correct.npy", "MB_release/latest_epoch.bin"}
          and all(len(v) == 64 for v in real.values()), "three third-party files are pinned")


def test_commands(tmp):
    base = ["--data-dir", str(tmp / "absent"), "--out-dir", str(tmp / "cli")]
    for script, step in (("run_sequence.py", "comparators"), ("run_tuning.py", "prepare"), ("run_biomech.py", "features")):
        check(cli(script, "--help").returncode == 0 and cli(script).returncode == 2, f"{script} prints help and refuses to guess paths")
        done = cli(script, step, *base)
        check(done.returncode == 20 and "Traceback" not in done.stderr, f"{script} stops cleanly without its inputs")
        done = cli(script, step, "--data-dir", str(tmp), "--out-dir", str(SCRIPTS))
        check(done.returncode == 20 and "OUTSIDE" in done.stdout, f"{script} refuses an output folder inside the repository")
    check(cli("run_sequence.py", "train", *base).returncode == 2, "training needs an explicit family")
    check(cli("run_sequence.py", "score", "--family", "M02", *base).returncode == 2, "--family is refused outside training")
    check(not (tmp / "cli").exists(), "a refused command creates nothing")


def test_kinematics():
    smpl, Jr = K.load_smpl(), K.load_h36m_regressor()
    sup = K.h36m_support(Jr)
    still = K.WalkKinematics(np.zeros((90, 72)), 30, smpl, Jr, sup)
    check(still.K == 90 and np.abs(still.P - (smpl["J0"] - smpl["J0"][0])).max() < 1e-6, "zero pose gives the root-centred template")
    rng = np.random.default_rng(1)
    pose = F.random_pose(rng, 200, 30)
    kin = K.WalkKinematics(pose, 30, smpl, Jr, sup)
    s, m = K.window_streams(kin.P, kin.root, 0)
    turned = pose.copy()
    R = K.Rotation if hasattr(K, "Rotation") else F.Rotation
    turned[:, :3] = (R.from_euler("y", 1.1) * R.from_rotvec(pose[:, :3])).as_rotvec()
    s2, _ = K.window_streams(K.WalkKinematics(turned, 30, smpl, Jr, sup).P, K.WalkKinematics(turned, 30, smpl, Jr, sup).root, 0)
    check(all(np.abs(s[k] - s2[k]).max() < 1e-5 for k in s), "window streams do not depend on the walking direction")
    child = [j for j in range(24) if F.PARENTS[j] >= 0]
    bone = s["J"][:, child] - s["J"][:, [F.PARENTS[j] for j in child]]
    check(np.abs(s["B"][:, child] - bone).max() < 1e-6, "the bone stream is child minus parent")
    short = K.WalkKinematics(pose[:40], 30, smpl, Jr, sup)
    s3, m3 = K.window_streams(short.P, short.root, 0)
    check(m3.sum() == 40 and all(np.abs(v[40:]).max() == 0 for v in s3.values()), "padded frames of a short walk are masked and zero")
    t150 = np.arange(1000) / 150
    smooth = np.zeros((1000, 72))
    smooth[:, 12] = 0.5 * np.sin(2 * np.pi * t150)
    k150 = K.WalkKinematics(smooth, 150, smpl, Jr, sup)
    k30 = K.WalkKinematics(smooth[::5], 30, smpl, Jr, sup)
    check(k150.K == k30.K and np.abs(k150.P - k30.P).max() < 0.02, "a slow motion gives the same joints from 150 Hz and from 30 Hz")
    starts = K.eval_starts(200)
    check(starts[0] == 0 and starts[-1] + 64 >= 200 and len(K.eval_starts(40)) == 1, "evaluation windows cover the whole walk")


def test_multirocket(tmp):
    rng = np.random.default_rng(3)
    walks = [rng.normal(size=(n, 69, 64)).cumsum(axis=2) for n in (2, 1, 3, 4, 2, 1)]
    tf = MR.MultiRocketTransform(5, 64).fit(walks[:4], 11)
    direct = np.stack([tf.transform(w).mean(axis=0) for w in walks])
    check(all(np.allclose(tf.walk_rows(walks, chunk=c), direct, atol=1e-12) for c in (1, 2, 512)), "the features of a walk are the mean over its windows, for any chunk size")
    other = MR.MultiRocketTransform(5, 64).fit([*walks[:4]], 11).walk_rows(walks)
    check(np.array_equal(other, tf.walk_rows(walks)) and not np.array_equal(MR.MultiRocketTransform(6, 64).fit(walks[:4], 11).walk_rows(walks), other)
          and not np.array_equal(MR.MultiRocketTransform(5, 64).fit(walks[:4], 12).walk_rows(walks), other), "both seeds reach the user's transform")
    y, w = np.array([0, 1, 2, 0, 1, 2]), np.array([1.0, 2.0, 1.0, 0.5, 1.0, 1.0])
    got = MR.ridge_fit_scores(direct, y, w, [direct[:2]], [1.0, 10.0])
    mean, std = direct.mean(axis=0), direct.std(axis=0)
    Z, t = (direct - mean) / std, 2.0 * (y[:, None] == np.arange(3)) - 1
    zc, tc = Z - np.average(Z, axis=0, weights=w), t - np.average(t, axis=0, weights=w)
    for a in (1.0, 10.0):
        coef = np.linalg.solve(zc.T @ (w[:, None] * zc) + a * np.eye(Z.shape[1]), zc.T @ (w[:, None] * tc))
        want = zc[:2] @ coef + np.average(t, axis=0, weights=w)
        check(np.allclose(got[a][0], want, atol=1e-8), f"ridge scores equal the closed form at strength {a:g}")
    p = MR.pseudo_proba(got[1.0][0])
    check(np.allclose(p.sum(axis=1), 1) and np.array_equal(p.argmax(axis=1), got[1.0][0].argmax(axis=1)), "class shares are the softmax of the scores")
    path = CM._NETWORKS["M08"][0]
    good = path.read_text()
    for name, old, new, text in (("wrong number of rows", "np.tanh(self.project(X) - self.centre)", "np.ones((1, 3))", "OUTPUT_SHAPE"),
                                 ("missing value", "np.tanh(self.project(X) - self.centre)", "np.full((len(X), 3), np.nan)", "OUTPUT_NONFINITE"),
                                 ("changing number of features", "np.tanh(self.project(X) - self.centre)", "np.ones((len(X), len(X)))", "OUTPUT_SHAPE"),
                                 ("text output", "np.tanh(self.project(X) - self.centre)", "'none'", "NETWORK_MODULE_FAILED:M08:ValueError"),
                                 ("write to its training data", "channels = train_windows[0].shape[1]", "train_windows[0][0, 0, 0] = 1", "NETWORK_MODULE_FAILED:M08:ValueError at line"),
                                 ("missing fit()", "def fit(", "def other(", "NETWORK_MODULE_FAILED:M08:AttributeError")):
        path.write_text(good.replace(old, new))
        check(refused(lambda: MR.MultiRocketTransform(5, 64), "MODULE_CHANGED"), "a transform file that changed after registration is refused")
        CM.register_network("M08", path)
        check(refused(lambda: MR.MultiRocketTransform(5, 64).fit(walks, 1).walk_rows(walks, chunk=3), text), f"a user transform with a {name} stops the command")
    path.write_text(good)
    CM.register_network("M08", path)


def test_network():
    torch.manual_seed(0)
    model = PL.build_model("M05a").eval()
    x, mask = torch.randn(2, 64, 17, 3), torch.ones(2, 64, dtype=torch.bool)
    mask[:, 40:] = False
    y = x.clone()
    y[:, 40:] = 1e3
    with torch.no_grad():
        a, b = model(x * mask[..., None, None], mask), model(y, mask)
    check(a.shape == (2, 3) and torch.allclose(a, b, atol=1e-5), "MotionBERT ignores padded frames")


def test_checkpoint(tmp, paths):
    key = "MB_release/latest_epoch.bin"
    state, digest, _ = PL.mb_release_state()
    check(len(state) > 0 and len(digest) == 64, "a checkpoint that matches its pin and every shape is loaded")

    class Evil:
        def __reduce__(self):
            return (os.mkdir, (str(tmp / "executed"),))

    for name, content in (("hostile pickle", {"model_pos": Evil()}), ("missing parameter", {"model_pos": dict(list(
            {"module." + k: v for k, v in state.items()}.items())[1:])})):
        bad = tmp / "bad.bin"
        torch.save(content, bad)
        CM.ASSET_SHA256[key] = CM.sha256_file(bad)
        CM.use_assets({key: bad}, True)
        PL._MB_CACHE.clear()
        check(refused(PL.mb_release_state, "BLOCKED_SAFE_LOAD") and not (tmp / "executed").exists(), f"a checkpoint with a {name} is refused")
    CM.ASSET_SHA256[key] = CM.sha256_file(paths[key])
    CM.use_assets({key: paths[key]}, True)
    PL._MB_CACHE.clear()


def test_reference_recipes(data):
    """The tuning trainer must reproduce the sequence trainer exactly for the reference recipe."""
    y = data.vault.masked_for_outer(0)
    train = np.flatnonzero(y >= 0)[:16]          # full batches: one leftover walk would break the batch norm of M05a
    kins, held = [data.kins[i] for i in train], [data.kins[i] for i in np.flatnonzero(data.cohort == 0)[:5]]
    plan = PL.Plan(snapshots=(1, 2), e_max=2, batch=8, locked=False)
    for family in ("M02", "M04", "M05a"):
        a, _ = PL.train_network(family, 0, kins, y[train], PL.walk_weights(y[train]), 77, 2,
                                {"held": (held, {1, 2}, False)}, torch.device("cpu"), plan)
        cfg = {**T.REF[family], "e_max": 2, "snapshots": [1, 2], "batch": 8}
        b, _ = T.train_cfg(cfg, 0, kins, y[train], 77, {"held": held}, torch.device("cpu"), info={})
        check(all(np.array_equal(a[e]["held"], b[e]["held"][0]) for e in (1, 2)),
              f"{family}: the tuning reference recipe equals the sequence trainer bit for bit")


def context(root, data, settings=(("s1_L64", 20261201, 64),)):
    ctx = D.RunContext(ST.Store(root), PLAN, None, m08_settings=settings, draws=F.draws, draw_label="FABRICATED")
    ctx.data = lambda **kw: data
    return ctx


def arrays_of(root):
    out = {}
    for p in sorted(Path(root).rglob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            out[p.relative_to(root).as_posix()] = {k: z[k] for k in z.files}
    return out


def test_campaign(tmp, data, objs):
    PL.set_downstream({0: "LR_C1", 1: "RF_leaf25", 2: "LR_C001", 3: "LR_C1"})
    root = tmp / "store"
    ctx = context(root, data)
    quiet = contextlib.redirect_stdout(io.StringIO())
    with quiet:
        for family in ("M02", "M05a"):
            D.stage_train(ctx, family, "cpu")
        D.stage_m08(ctx)
    first = arrays_of(root)
    check(len(first) > 10, "every unit of two networks and one MultiROCKET setting is stored")
    stamps = {p: p.stat().st_mtime_ns for p in root.rglob("*.npz")}
    with contextlib.redirect_stdout(io.StringIO()):
        D.stage_train(ctx, "M02", "cpu")
        D.stage_m08(ctx)
    check(stamps == {p: p.stat().st_mtime_ns for p in root.rglob("*.npz")}, "a repeated step reuses the verified units")

    PL.set_downstream({0: "LR_C1", 1: "LR_C1", 2: "LR_C001", 3: "LR_C1"})
    again = context(root, data)
    s = again.m08_settings[0]
    check(refused(lambda: again.store.load("m08", s[0] + "_o0", U.m08_expect(s, 0, data, again.launch)), "IDENTITY_MISMATCH")
          and ctx.store.load("m08", s[0] + "_o0", U.m08_expect(s, 0, data, ctx.launch))[0] is not None,
          "stored MultiROCKET folds are refused after the P1 selection changed")
    PL.set_downstream({0: "LR_C1", 1: "RF_leaf25", 2: "LR_C001", 3: "LR_C1"})

    # held-out grades cannot reach training: permute the grades of cohort 0 and train its outer fold again
    changed = {n: {s: {w: dict(r) for w, r in ws.items()} for s, ws in c.items()} for n, c in objs.items()}
    for ws in changed["3DGait"].values():
        for r in ws.values():
            r["UPDRS_GAIT"] = (r["UPDRS_GAIT"] + 1) % 3
    other = F.campaign_data(objs=changed, keep_table=True, medication=True)
    ctx2 = context(tmp / "store2", other)
    units = [u for u in U.enumerate_units(PLAN, ("M02",)) if u.outer == 0 and u.kind != "sentinel"]
    with contextlib.redirect_stdout(io.StringIO()):
        CM.set_determinism()
        for u in units:
            U.run_unit(ctx2.store, u, PLAN, other, ctx2.launch, torch.device("cpu"))
        U.run_m08_fold(ctx2.store, other, ctx2.launch, ctx2.m08_settings[0], 0, U.m08_windows(other, 64))
    second = arrays_of(tmp / "store2")
    check(len(second) >= len(units) and all(np.array_equal(first[f][k], a, equal_nan=True) for f, z in second.items() for k, a in z.items()),
          "changed held-out grades leave every stored array of that fold identical")

    p1 = {"fabricated": 1}
    check(refused(lambda: D.stage_score(ctx, p1), "COMPARATORS_NOT_READY"), "scoring refuses to start before the comparators")
    t = data.table
    feats = Q.arm_features(t)
    folds = {a: Q.outer_run(feats[a], t["label"], t["cohort"], t["subject"], "walk", Q.CONFIGS[:2], [0]) for a in Q.ARMS}
    comp, selected = RP.s_comparator(t, folds)
    real_replay, fits = RP.replay, []

    def fake_replay(*a):                # the refit itself is tested elsewhere
        fits.append(a[2])
        if a[2].get("blocked"):
            raise RP.ParityBlocked("BLOCKED_PARITY: fabricated")
        return {"status": "PARITY_PASS"}, comp, selected

    RP.replay = fake_replay

    def comparators(p1, target=ctx):
        with contextlib.redirect_stdout(io.StringIO()):
            return D.stage_comparators(target, p1)

    comparators(p1)
    check(comparators(p1) == "PARITY_PASS" and len(fits) == 1, "speed comparators of the same P1 output are reused")
    check(refused(lambda: data.vault.scoring_labels({"sealed": True})) and refused(lambda: data.vault.scoring_labels(None)),
          "the vault releases no grades without a verified seal")
    victim = next(p for p in sorted((root / "units").glob("*.npz")))
    good = victim.read_bytes()
    victim.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    unit = next(u for u in U.enumerate_units(PLAN, ("M02", "M05a")) if u.uid == victim.stem)
    check(refused(lambda: U.load_member(ctx.store, unit, PLAN, data, ctx.launch), "HASH_MISMATCH"), "a stored unit whose bytes changed is refused")
    unused = lambda: not (root / "sealed" / "seal_manifest.json").exists() and not (root / "score" / "scored.json").exists()  # noqa: E731
    none = ("M04",)                     # this test trains every family except SkateFormer
    check(refused(lambda: D.stage_score(ctx, p1, none), "NOT_READY_TO_SCORE:" + unit.family) and unused(), "a damaged unit stops the score before anything is sealed")
    check(not refused(lambda: D.check_ready(ctx, p1, (unit.family, *none))), "a damaged family can be given up by name")
    victim.write_bytes(good)
    note = victim.with_suffix(".json")
    text = note.read_text()
    note.unlink()
    check(refused(lambda: D.stage_score(ctx, p1, none), "NOT_FINISHED") and unused(), "an unfinished family stops the score before anything is sealed")
    note.write_text(text[: len(text) // 2])
    check(refused(lambda: D.stage_score(ctx, p1, none), "STORE_RECORD_UNREADABLE") and unused(), "a truncated record stops the score before anything is sealed")
    note.write_text(text)
    check(refused(lambda: D.stage_score(ctx, p1), "NOT_READY_TO_SCORE:M04") and unused(), "a family that was never trained must be named before the score")
    check(refused(lambda: D.stage_score(ctx, p1, ("M02", *none)), "CANNOT_GIVE_UP_A_COMPLETE_FAMILY") and unused(), "a complete family cannot be dropped from the score")
    choice = root / "selection" / "M02_o0.json"
    text = choice.read_text()
    choice.unlink()
    check(refused(lambda: D.stage_score(ctx, p1, none), "SELECTION_NOT_REPRODUCED") and unused(), "a missing selection record stops the score before anything is sealed")
    with contextlib.redirect_stdout(io.StringIO()):
        D.stage_train(ctx, "M02", "cpu")
    check(choice.read_text() == text, "a repeated training step writes the lost selection record again")
    speed = root / "replay" / "s_comparator.npz"
    speed.rename(speed.with_suffix(".away"))
    check(refused(lambda: D.stage_score(ctx, p1, none), "COMPARATORS_NOT_READY") and unused(), "missing speed comparators stop the score before anything is sealed")
    blob = speed.with_suffix(".away").read_bytes()
    for text, damage in (("missing", None), ("damaged", blob[: len(blob) // 2])):
        if damage:
            speed.write_bytes(damage)
        check(comparators(p1) == "PARITY_PASS" and ctx.store.load("replay", "s_comparator", {"data_digest": data.digest})[0] is not None,
              f"{text} speed comparators are written again by their own step")
    speed.with_suffix(".away").unlink()
    receipt = root / "replay" / "replay_receipt.json"
    receipt.write_text(receipt.read_text()[:20])
    check(refused(lambda: ctx.store.read_json("replay/replay_receipt.json"), "STORE_RECORD_UNREADABLE")
          and refused(lambda: D.stage_score(ctx, p1, none), "STORE_RECORD_UNREADABLE") and unused(), "a damaged comparator receipt stops the score before anything is sealed")
    check(comparators(p1) == "PARITY_PASS" and not refused(lambda: D.check_ready(ctx, p1, none)), "a damaged comparator receipt is written again by its own step")

    # the stored comparators belong to one P1 output
    new, n = {"fabricated": 2}, len(fits)
    check(refused(lambda: D.stage_score(ctx, new, none), "COMPARATORS_NOT_READY") and unused(), "a changed P1 output stops the score before anything is sealed")
    old_receipt = receipt.read_text()
    check(comparators(new) == "PARITY_PASS" and fits[n:] == [new] and not refused(lambda: D.check_ready(ctx, new, none)),
          "a changed P1 output makes the comparators step refit and check again")
    check(refused(lambda: D.check_ready(ctx, p1, none), "COMPARATORS_NOT_READY"), "the comparators of the new P1 output are refused for the old one")
    receipt.write_text(old_receipt)     # as if the step had been interrupted between its two files
    check(refused(lambda: D.check_ready(ctx, p1, none), "COMPARATORS_NOT_READY") and refused(lambda: D.check_ready(ctx, new, none), "COMPARATORS_NOT_READY"),
          "comparators and receipt of two P1 outputs are never combined")
    blocked = {"blocked": True}
    check(comparators(blocked) == "BLOCKED_PARITY" and refused(lambda: D.stage_score(ctx, blocked, none), "COMPARATORS_NOT_READY") and unused(),
          "comparators that differ from the P1 output stop the score")
    n = len(fits)
    check(comparators(p1) == "PARITY_PASS" and len(fits) == n + 1 and not refused(lambda: D.check_ready(ctx, p1, none)), "comparators are refitted after a failed check")
    digest, data.digest = data.digest, "other data"
    check(refused(lambda: comparators(p1), "IDENTITY_MISMATCH") and len(fits) == n + 1, "comparators of other data are never replaced")
    data.digest = digest
    RP.replay = real_replay
    saved = {p: p.read_text() for p in (root / "m08" / f"s1_L64_o{o}.json" for o in range(4))}
    for p, note in saved.items():
        p.write_text(json.dumps({**json.loads(note), "data_digest": "other"}))
    ctx.m08_settings = (*ctx.m08_settings, ("s1_L35", 20261201, 35))        # a second setting that was never run
    check(refused(lambda: D.stage_score(ctx, p1, ("M08", *none)), "IDENTITY_MISMATCH") and unused(),
          "a complete MultiROCKET setting is verified although the family is given up")
    for p, note in saved.items():
        p.write_text(note)
    ctx.m08_settings = ctx.m08_settings[:1]
    kept = dict(CM._NETWORKS)
    CM._NETWORKS.clear()
    for family in ("M02", "M08"):
        check(refused(lambda: D.stage_score(ctx, p1, (family, *none)), "NOT_READY_TO_SCORE:" + family + ":NETWORK_MODULE_NEEDED") and unused(),
              f"{family}: a trained family cannot be given up because its file was not passed")
        CM._NETWORKS[family] = kept[family]
    CM._NETWORKS.update(kept)
    launch = ctx.launch
    ctx.launch = {"train_code_sha256": {**launch["train_code_sha256"], "M02": "other"}}
    check(refused(lambda: D.stage_score(ctx, p1, ("M02", *none)), "IDENTITY_MISMATCH") and unused(), "a trained family cannot be given up because another network file was passed")
    ctx.launch = launch
    with contextlib.redirect_stdout(io.StringIO()):
        res = D.stage_score(ctx, p1, none)
    prim = res["body"]["primary"]
    status = res["body"]["inventory"]["family_status"]
    check(prim["divisor"] == 8 and len(prim["slots"]) == 8, "the primary family keeps its eight slots and its divisor when methods are missing")
    check(status["M04"] != status["M02"] and status["M02"] == status["M05a"], "an untrained family is reported as not complete")
    trained = [s for s in prim["slots"].values() if "macro_f1" in s]
    check(len(trained) == 3 and all(math.isfinite(s["macro_f1"]["M"]["point"]) for s in trained), "the three trained families are scored in the primary family")
    check(refused(lambda: D.stage_score(ctx, p1, none), "ALREADY_SCORED"), "a second scoring is refused")


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_commands(tmp)
        test_refusals(tmp)
        paths = F.assets(tmp / "assets")
        for family in ("M02", "M04", "M08"):
            F.toy_network(tmp / "assets", family)
        test_kinematics()
        test_multirocket(tmp)
        test_network()
        test_checkpoint(tmp, paths)
        objs = F.cohorts(design={"3DGait": (6, 2), "BMCLab": (5, 4), "PD-GaM": (5, 3), "T-SDU-PD": (5, 3)})
        data = F.campaign_data(objs=objs, keep_table=True, medication=True)
        test_reference_recipes(data)
        test_campaign(tmp, data, objs)
    if FAILS:
        print(f"EXTENSION_SEQUENCE_FAILED {len(FAILS)}")
        return 1
    print("EXTENSION_SEQUENCE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
