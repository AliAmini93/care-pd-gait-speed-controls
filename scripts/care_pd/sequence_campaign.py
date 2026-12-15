"""Portable driver of the sequence analysis: comparators, training units, MultiROCKET folds, scoring.

Every step reads and writes one restricted store. Completed units are reused only when their identity matches, so an
interrupted run continues where it stopped. Units are independent: several processes may run different families at the
same time, but two processes must not run the same family. Results do not depend on the order of the units.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

import common as C
import sequence_common as CM
import sequence_pipeline as PL
import sequence_units as U
from sequence_store import CampaignError


def log(msg):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


class RunContext:
    """What one run needs: store, plan, code identity, MultiROCKET settings, data loader and bootstrap draws."""

    def __init__(self, store, plan, loader, m08_settings=U.M08_SETTINGS, draws=None, draw_label=None):
        import sequence_metrics as MET
        self.store, self.plan, self.loader, self.m08_settings = store, plan, loader, tuple(m08_settings)
        code = U.train_code_hashes()
        # stored MultiROCKET folds contain their fusion, so their identity includes the stackers taken from P1
        code["M08"] = hashlib.sha256((code["M08"] + json.dumps(sorted(PL.LOCKED_DOWNSTREAM.items()))).encode()).hexdigest()
        self.launch = {"train_code_sha256": code}
        self._draws = draws or (lambda data: MET.draw_set()[0])
        self.draw_label = draw_label or ("p0_core.draw_counts(eligible participants per cohort, 50000 draws, "
                                         "seed 20261211)")
        self._cache = {}

    def data(self, **kw):
        key = tuple(sorted(kw.items()))
        if key not in self._cache:
            self._cache.clear()
            self._cache[key] = self.loader(**kw)
        return self._cache[key]

    def draw_counts(self, data):
        return self._draws(data)


def unit_state(store, unit):
    js = store.paths("units", unit.uid)[1]
    if js.is_file():
        return "done"
    f = store.root / "units" / f"{unit.uid}.failed.json"
    if f.is_file():
        return "failed"
    return "pending"


def family_block(store, family):
    return store.read_json(f"units/{family}.family_blocked.json")


def p1_digest(p1):
    """Identity of the caller's P1 output: the comparators are valid only together with the output they were checked
    against."""
    return hashlib.sha256(json.dumps(p1, sort_keys=True).encode()).hexdigest()


def comparators_of(ctx, data, p1):
    """True if stored comparators passed their check against this P1 output. Damage or other data raise."""
    arrays, meta = ctx.store.load("replay", "s_comparator", {"data_digest": data.digest})
    receipt = ctx.store.read_json("replay/replay_receipt.json") or {}
    return (arrays is not None and receipt.get("status") == "PARITY_PASS"
            and receipt.get("p1_digest") == meta.get("p1_digest") == p1_digest(p1))


def stage_comparators(ctx, p1):
    """P1 arms, refitted and checked against the caller's P1 output. Repeated only if the stored record is missing or
    damaged, did not pass, or belongs to another P1 output."""
    import sequence_comparators as RP
    data = ctx.data(h36m=False, kinematics=False, keep_table=True, medication=True)
    try:
        if comparators_of(ctx, data, p1):
            return "PARITY_PASS"
    except CampaignError as e:
        if not str(e).startswith(("STORE_HASH_MISMATCH", "STORE_RECORD_UNREADABLE")):
            raise
    rec = {"data_digest": data.digest, "p1_digest": p1_digest(p1), "utc_start": U._utc()}
    try:
        more, comp, selected = RP.replay(data.table, data.medication, p1)
        rec.update(more)
        ctx.store.save("replay", "s_comparator", comp, {"data_digest": data.digest, "p1_digest": rec["p1_digest"],
                                                        "selected_configs": selected})
    except RP.ParityBlocked as e:
        rec.update(status="BLOCKED_PARITY", reason=str(e)[:300])
    ctx.store.write_json("replay/replay_receipt.json", rec)
    log("COMPARATORS " + rec["status"])
    return rec["status"]


def stage_train(ctx, family, device, sentinel=True):
    """All inner units, then selection and refits of each outer fold, then one repeated unit as determinism check."""
    import torch
    if family not in U.GPU_FAMILIES:
        raise CampaignError("FAMILY:" + str(family))
    device = torch.device(device)
    CM.set_determinism()
    data = ctx.data(h36m=family == "M05a")
    units = [u for u in U.enumerate_units(ctx.plan, (family,)) if sentinel or u.kind != "sentinel"]
    for i, u in enumerate(units, 1):
        if U.load_member(ctx.store, u, ctx.plan, data, ctx.launch) is not None:
            continue
        meta = U.run_unit(ctx.store, u, ctx.plan, data, ctx.launch, device)
        if meta.get("sentinel_flag") == "NONDETERMINISTIC":
            log(f"WARNING {family}: a repeated unit differs by more than 1e-6")
        log(f"UNIT {i}/{len(units)} {u.uid}")
    for outer in range(4):              # writes a lost record again; a different record stops here
        U.selection_record(ctx.store, ctx.plan, data, ctx.launch, family, outer)
    return len(units)


def stage_m08(ctx):
    for setting in ctx.m08_settings:
        data = ctx.data(h36m=False)
        windows = None
        for outer in range(4):
            got, _ = ctx.store.load("m08", f"{setting[0]}_o{outer}", U.m08_expect(setting, outer, data, ctx.launch))
            if got is None:
                windows = U.m08_windows(data, setting[2]) if windows is None else windows
                U.run_m08_fold(ctx.store, data, ctx.launch, setting, outer, windows)
                log(f"M08 {setting[0]} outer {outer}")


UNVERIFIABLE = ("NETWORK_MODULE_NEEDED", "STORE_IDENTITY_MISMATCH")


def family_problem(ctx, data, family):
    """"" when the family is complete and its scoring input can be assembled from verified units, else the reason."""
    import sequence_finalize as FN
    problems, needed = [], "NETWORK_MODULE_NEEDED: pass the file that was used before"
    no_module = family in CM.ADAPTER_FAMILIES and CM.network_sha256(family) is None
    if family == "M08":
        done = []
        for s in ctx.m08_settings:      # settings are scored one by one, so each complete one is verified
            folds = [ctx.store.paths("m08", f"{s[0]}_o{o}")[1].is_file() for o in range(4)]
            done += folds
            try:
                if all(folds) and no_module:
                    problems.append(needed)
                elif all(folds):
                    FN.assemble_m08(ctx, data, s)
            except CampaignError as e:
                problems.append(str(e))
    else:
        done = [unit_state(ctx.store, u) == "done" for u in U.enumerate_units(ctx.plan, (family,)) if u.kind != "sentinel"]
        if all(done) and no_module:
            problems.append(needed)
        elif all(done):
            try:
                FN.assemble_neural(ctx, data, family)
            except CampaignError as e:
                problems.append(str(e))
    if not all(done):
        problems.append(f"NOT_FINISHED: {sum(done)} of {len(done)} units stored")
    problems.sort(key=lambda p: not p.startswith(UNVERIFIABLE))
    return problems[0] if problems else ""


def check_ready(ctx, p1, give_up=()):
    """Runs before anything is sealed, with held-out grades masked. Every family must be complete and verified, or be
    given up by name. A family whose units are all stored cannot be given up only because they belong to another
    network file or to other code, and a complete family cannot be given up: no finished result is dropped. The speed
    comparators must belong to the P1 output that this run reads, because the fusion uses its selected learners."""
    data = ctx.data(h36m=False, kinematics=False, keep_table=True, medication=True)
    if not comparators_of(ctx, data, p1):
        raise CampaignError("COMPARATORS_NOT_READY: missing, or checked against another P1 output; run the comparators step")
    for family in U.GPU_FAMILIES + ("M08",):
        problem = family_problem(ctx, data, family)
        if not problem and family in give_up:
            raise CampaignError("CANNOT_GIVE_UP_A_COMPLETE_FAMILY:" + family)
        if problem and (family not in give_up or problem.startswith(UNVERIFIABLE)):
            raise CampaignError(f"NOT_READY_TO_SCORE:{family}:{problem}")


def stage_score(ctx, p1, give_up=()):
    """One-time seal and score. Returns the restricted result. A family that was given up is reported as INCOMPLETE."""
    import sequence_finalize as FN
    if (ctx.store.root / "score" / "scored.json").exists():
        raise CampaignError("ALREADY_SCORED")
    check_ready(ctx, p1, give_up)
    return FN.finalize(ctx)


def downstream_from_p1(p1):
    """Fusion learner per held-out cohort: the candidate selected for speed in the caller's P1 output."""
    return {i: p1["selected_configs"]["S"][s]["all"] for i, s in enumerate(C.COHORTS)}


def draws_for(data, n_boot, seed):
    """Participant draws for data of any size (the fixed draw set needs the four pinned cohort sizes)."""
    import p0_core as P
    return P.draw_counts([np.unique(data.subject[data.cohort == c]).size for c in range(4)], n_boot, seed)
