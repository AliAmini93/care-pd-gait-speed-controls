"""Campaign data, label vault, run inventory and execution of one training unit.

build_campaign_data() joins kinematics to the P1 table by content: cohort, grade, participant mapping, speed and
duration of every record must equal the table row, otherwise it stops. LabelVault hands training code only copies in
which the held-out cohort is -1; the unmasked grades are released to the scorer only for a seal that was verified from
disk. A stored unit is reused only if its configuration, seeds, code hash and data digest all match.

Family identifiers: M02 CTR-GCN, M04 SkateFormer, M05a MotionBERT fine-tuned, M05aF MotionBERT frozen backbone,
M08 MultiROCKET.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sequence_common as CM
from sequence_store import CampaignError, _utc

GPU_FAMILIES = ("M05a", "M04", "M02")

COHORTS = ("3DGait", "BMCLab", "PD-GaM", "T-SDU-PD")
ELIGIBLE = {"3DGait": (80, 40), "BMCLab": (781, 23), "PD-GaM": (1666, 30), "T-SDU-PD": (381, 14)}
NATIVE_FPS = (30.0, 150.0, 25.0, 30.0)
M08_SETTINGS = (("s1_L64", 20261201, 64), ("s1_L35", 20261201, 35), ("s2_L64", 20261202, 64), ("s3_L64", 20261203, 64))
M08_STRIDE = {64: 32, 35: 17}
SHARED_TRAIN_CODE = ("sequence_common.py", "sequence_kinematics.py", "sequence_layers.py", "sequence_pipeline.py",
                     "sequence_units.py")
FAMILY_CODE = {"M05a": ("sequence_motionbert.py",), "M04": (), "M02": (), "M08": ("sequence_multirocket.py",)}


def code_hash(rels):
    h = hashlib.sha256()
    for rel in rels:
        p = HERE / rel
        h.update(rel.encode())
        h.update(CM.sha256_file(p).encode())
    return h.hexdigest()


def train_code_hashes():
    """Per-family training-code identity: shared arithmetic files + the family's model file."""
    return {fam: hashlib.sha256(f"{code_hash(SHARED_TRAIN_CODE + files)}|{CM.network_sha256(fam)}".encode()).hexdigest()
            for fam, files in FAMILY_CODE.items()}


class LabelVault:
    """Holds the eligible-row grades. Training code receives only `masked_for_outer` copies (target cohort = -1).
    `scoring_labels` releases the unmasked grades only against a verified seal receipt."""

    def __init__(self, labels, cohort):
        self.__y = np.asarray(labels, dtype=np.int64).copy()
        self.__c = np.asarray(cohort).copy()
        if self.__y.shape != self.__c.shape or not np.isin(self.__y, (0, 1, 2)).all():
            raise CampaignError("LABEL_VAULT_INPUT")

    def masked_for_outer(self, outer):
        y = self.__y.copy()
        y[self.__c == int(outer)] = -1
        return y

    def scoring_labels(self, seal_receipt):
        if not (isinstance(seal_receipt, dict) and seal_receipt.get("sealed") is True
                and seal_receipt.get("verified_against_disk") is True):
            raise CampaignError("PROTOCOL_VIOLATION: label release requested without a verified seal")
        return self.__y.copy()

    def label_digest(self):
        return hashlib.sha256(self.__y.astype("<i8").tobytes()).hexdigest()


@dataclass
class CampaignData:
    cohort: np.ndarray
    subject: np.ndarray
    speed: np.ndarray
    duration: np.ndarray
    table_index: np.ndarray
    n_table_rows: int
    kins: list
    vault: LabelVault
    digest: str
    table: dict | None = None
    medication: list | None = None
    fabricated: bool = False

    @property
    def n(self):
        return int(self.cohort.size)

    def S_feat(self):
        return self.speed[:, None]


def identity_digest(cohort, subject, speed, duration, t_native, table_index):
    h = hashlib.sha256()
    for a, dt in ((cohort, "<i8"), (subject, "<i8"), (speed, "<f8"), (duration, "<f8"), (t_native, "<i8"),
                  (table_index, "<i8")):
        h.update(np.ascontiguousarray(np.asarray(a), dtype=dt).tobytes())
    return h.hexdigest()


def load_campaign_data(h36m=True, keep_table=False, medication=False, raw_dir=None, kinematics=True):
    """Hash-verified canonical pickles -> p1_core.build_table (+ check_versions, check_stops) -> build_campaign_data."""
    import scipy
    import sklearn
    import common as C
    import p1_core as Q
    Q.check_versions(np.__version__, scipy.__version__, sklearn.__version__)
    if tuple(C.COHORTS) != COHORTS:
        raise CampaignError("COHORT_ORDER")
    objs = {c: C.load_cohort(c, raw_dir) for c in C.COHORTS}
    t = Q.build_table(objs)
    Q.check_stops(t)
    data = build_campaign_data(objs, t, h36m=h36m, keep_table=keep_table, medication=medication,
                               kinematics=kinematics)
    del objs
    return data


def build_campaign_data(objs, t, h36m=True, keep_table=False, medication=False, kinematics=True,
                        expected=ELIGIBLE, native_fps=NATIVE_FPS):
    """In the SAME iteration order and finite filter as p1_core.build_table, label-free kinematics of every eligible
    (grade 0-2) walk. Content join, not positional: each row's cohort, grade, subject key mapping and S/D values are
    recomputed from the record and must equal the table row exactly; any permuted/duplicated/missing/extra/mislabelled
    row, unlocked fps or count mismatch fails closed (CampaignError)."""
    import common as C
    import p0_core as P
    import sequence_kinematics as K
    import r8_core as R
    smpl = K.load_smpl() if kinematics else None
    Jr = K.load_h36m_regressor() if (h36m and kinematics) else None
    sup = K.h36m_support(Jr) if Jr is not None else None
    rows, kins, t_native, med = [], [], [], []
    row = 0
    for ci, name in enumerate(C.COHORTS):
        keymap = {}
        for key, rec in C.walks_of(objs[name]):
            pose, trans = C.read_arrays(rec)
            if not (np.isfinite(pose).all() and np.isfinite(trans).all()):
                continue
            if row >= t["label"].size:
                raise CampaignError("ROW_ALIGNMENT_EXTRA")
            lab = C.read_label(rec["UPDRS_GAIT"])
            lab = -1 if lab is None else lab
            fps = C.read_fps(rec["fps"])
            s, d = P.speed_and_duration(trans, fps)
            if int(t["cohort"][row]) != ci or int(t["label"][row]) != lab or t["speed"][row] != s \
                    or t["duration"][row] != d:
                raise CampaignError("ROW_ALIGNMENT_CONTENT")
            if key in keymap and keymap[key] != int(t["subject"][row]):
                raise CampaignError("ROW_ALIGNMENT_SUBJECT")
            keymap.setdefault(key, int(t["subject"][row]))
            if lab in (0, 1, 2):
                if abs(fps - native_fps[ci]) > 1e-9:
                    raise CampaignError("FPS_NOT_LOCKED")
                if kinematics:
                    kins.append(K.WalkKinematics(pose, fps, smpl, Jr, sup))
                rows.append(row)
                t_native.append(pose.shape[0])
                if medication and name == "BMCLab":
                    med.append(R.normalized_medication(rec.get("medication")))
            row += 1
        if len(set(keymap.values())) != len(keymap):
            raise CampaignError("ROW_ALIGNMENT_SUBJECT_KEYS")
    if row != t["label"].size:
        raise CampaignError("ROW_ALIGNMENT_MISSING")
    rows = np.asarray(rows)
    elig = np.flatnonzero(np.isin(t["label"], (0, 1, 2)))
    if not np.array_equal(rows, elig):
        raise CampaignError("ELIGIBLE_ROWS_MISMATCH")
    cohort, subject = t["cohort"][rows], t["subject"][rows]
    for ci, name in enumerate(COHORTS):
        m = cohort == ci
        if (int(m.sum()), len(np.unique(subject[m]))) != tuple(expected[name]):
            raise CampaignError(f"ELIGIBLE_COUNTS:{name}")
    if medication and len(med) != expected["BMCLab"][0]:
        raise CampaignError("MEDICATION_ROWS")
    dig = identity_digest(cohort, subject, t["speed"][rows], t["duration"][rows], np.asarray(t_native), rows)
    return CampaignData(cohort=cohort, subject=subject, speed=t["speed"][rows].astype(float),
                        duration=t["duration"][rows].astype(float), table_index=rows,
                        n_table_rows=int(t["label"].size), kins=kins,
                        vault=LabelVault(t["label"][rows], cohort), digest=dig,
                        table=t if keep_table else None, medication=med if medication else None)


@dataclass(frozen=True)
class Unit:
    family: str
    kind: str
    outer: int
    slot: int
    seed_index: int
    stream: int

    @property
    def uid(self):
        if self.kind == "sentinel":
            return f"{self.family}_sentinel_o{self.outer}_s{self.slot}_b{self.seed_index}_t{self.stream}"
        return f"{self.family}_o{self.outer}_s{self.slot}_b{self.seed_index}_t{self.stream}"

    def base_seed(self, plan):
        return int(plan.seeds[self.seed_index])

    def run_seed(self, plan):
        import sequence_pipeline as PL
        return PL.run_seed(self.base_seed(plan), self.outer, self.slot, self.stream)


def n_streams(family, plan):
    import sequence_pipeline as PL
    return len(plan.streams or PL.FAMILIES[family]["streams"])


def enumerate_units(plan, families=GPU_FAMILIES):
    """Canonical order: family priority, outer fold, inner slots then refit, seed, stream; sentinels last."""
    out = []
    for fam in families:
        for outer in range(4):
            for slot in range(3):
                for b in range(len(plan.seeds)):
                    for s in range(n_streams(fam, plan)):
                        out.append(Unit(fam, "inner", outer, slot, b, s))
            for b in range(len(plan.seeds)):
                for s in range(n_streams(fam, plan)):
                    out.append(Unit(fam, "refit", outer, 3, b, s))
    for fam in families:
        out.append(Unit(fam, "sentinel", 0, 0, 0, 0))
    return out


def inner_units_of(plan, family, outer):
    return [Unit(family, "inner", outer, slot, b, s) for slot in range(3) for b in range(len(plan.seeds))
            for s in range(n_streams(family, plan))]


def refit_units_of(plan, family, outer):
    return [Unit(family, "refit", outer, 3, b, s) for b in range(len(plan.seeds)) for s in range(n_streams(family, plan))]


def unit_identity(unit, plan, data, launch):
    import sequence_pipeline as PL
    fam = unit.family
    return {"uid": unit.uid, "family": fam, "kind": unit.kind, "outer": unit.outer, "slot": unit.slot,
            "seed_index": unit.seed_index, "base_seed": unit.base_seed(plan), "stream": unit.stream,
            "stream_name": (plan.streams or PL.FAMILIES[fam]["streams"])[unit.stream],
            "run_seed": unit.run_seed(plan), "plan_locked_default": plan.is_locked_default(),
            "train_code_sha256": launch["train_code_sha256"][fam], "data_digest": data.digest}


def unit_expect(unit, plan, data, launch):
    ident = unit_identity(unit, plan, data, launch)
    return {k: ident[k] for k in ("uid", "family", "kind", "outer", "slot", "seed_index", "base_seed", "stream",
                                  "run_seed", "train_code_sha256", "data_digest",
                                  "plan_locked_default")}


def execute_inner(unit, data, plan, device, info, kind_override=None):
    import sequence_pipeline as PL
    tr, ho, tgt = PL.fold_rows(data.cohort, unit.outer, unit.slot)
    y = data.vault.masked_for_outer(unit.outer)
    ytr = y[tr]
    if (ytr < 0).any() or np.isin(tgt, tr).any() or np.isin(tgt, ho).any():
        raise CampaignError("PROTOCOL_VIOLATION: target row in an inner training/held-out set")
    m = PL.generator_member(unit.family, unit.outer, unit.slot, unit.base_seed(plan), unit.stream,
                            [data.kins[i] for i in tr], ytr, [data.kins[i] for i in ho],
                            [data.kins[i] for i in tgt], device, plan, info=info)
    lg = info.pop("eval_logits")
    snaps = list(plan.snapshots)
    arrays = {"heldout": np.stack([m["heldout"][e] for e in snaps]), "target_emax": m["target_emax"],
              "heldout_logits": np.stack([lg[e]["heldout"] for e in snaps]),
              "target_emax_logits": lg[plan.e_max]["target"]}
    _check_shapes(arrays, {"heldout": (len(snaps), ho.size, 3), "target_emax": (tgt.size, 3)})
    return arrays


def execute_refit(unit, data, plan, device, info, e_star):
    import sequence_pipeline as PL
    src, _, tgt = PL.fold_rows(data.cohort, unit.outer)
    y = data.vault.masked_for_outer(unit.outer)
    ysrc = y[src]
    if (ysrc < 0).any() or np.isin(tgt, src).any():
        raise CampaignError("PROTOCOL_VIOLATION: target row in a refit training set")
    r = PL.refit_member(unit.family, unit.outer, unit.base_seed(plan), unit.stream, [data.kins[i] for i in src], ysrc,
                        [data.kins[i] for i in tgt], int(e_star), device, plan, info=info)
    lg = info.pop("eval_logits")
    arrays = {"target": r["target"], "central": r["central"], "target_logits": lg[int(e_star)]["target"]}
    _check_shapes(arrays, {"target": (tgt.size, 3), "central": (tgt.size, 3)})
    return arrays


def _check_shapes(arrays, want):
    for k, shp in want.items():
        a = arrays[k]
        if a.shape != shp:
            raise CampaignError(f"FAILED_SCORE_SHAPE:{k}")
        if not np.isfinite(a).all():
            raise CampaignError(f"FAILED_NONFINITE:{k}")


def load_member(store, unit, plan, data, launch):
    arrays, meta = store.load("units", unit.uid, unit_expect(unit, plan, data, launch))
    return arrays


def native_selection(store, plan, data, launch, family, outer):
    """e* of (family, outer) from the completed inner members (source labels only). None if incomplete."""
    import sequence_pipeline as PL
    gens, y_ho = {}, {}
    y = data.vault.masked_for_outer(outer)
    snaps = list(plan.snapshots)
    for slot in range(3):
        members = []
        for b in range(len(plan.seeds)):
            for s in range(n_streams(family, plan)):
                a = load_member(store, Unit(family, "inner", outer, slot, b, s), plan, data, launch)
                if a is None:
                    return None
                members.append({"heldout": {e: a["heldout"][i] for i, e in enumerate(snaps)},
                                "target_emax": a["target_emax"]})
        gens[slot] = PL.ensemble_generator(members, snaps)
        _, ho, _ = PL.fold_rows(data.cohort, outer, slot)
        y_ho[slot] = y[ho]
        if (y_ho[slot] < 0).any():
            raise CampaignError("PROTOCOL_VIOLATION: target label in native selection")
    mean_scores, e_star = PL.select_native_snapshot(gens, y_ho, snaps)
    return {"family": family, "outer": outer, "e_star": int(e_star),
            "inner_mean_macro_f1_by_snapshot": {str(e): mean_scores[e] for e in snaps}, "gens": gens}


def selection_record(store, plan, data, launch, family, outer):
    """Persisted e* (recomputed and compared on every use; a mismatch is a hard error)."""
    sel = native_selection(store, plan, data, launch, family, outer)
    if sel is None:
        return None
    rec = {k: v for k, v in sel.items() if k != "gens"}
    rel = f"selection/{family}_o{outer}.json"
    old = store.read_json(rel)
    if old is None:
        store.write_json(rel, dict(rec, data_digest=data.digest, train_code_sha256=launch["train_code_sha256"][family]))
    elif old.get("e_star") != rec["e_star"] or old.get("data_digest") != data.digest:
        raise CampaignError("SELECTION_NOT_REPRODUCED")
    return rec


def run_unit(store, unit, plan, data, launch, device):
    """Execute one GPU unit and persist it. Returns the saved meta. Exceptions propagate (caller classifies)."""
    import torch
    info = {}
    ident = unit_identity(unit, plan, data, launch)
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    if unit.kind in ("inner", "sentinel"):
        arrays = execute_inner(unit, data, plan, device, info)
        extra = {}
        if unit.kind == "sentinel":
            ref_unit = Unit(unit.family, "inner", unit.outer, unit.slot, unit.seed_index, unit.stream)
            ref = load_member(store, ref_unit, plan, data, launch)
            if ref is None:
                raise CampaignError("SENTINEL_REFERENCE_MISSING")
            d = max(float(np.abs(arrays["target_emax_logits"] - ref["target_emax_logits"]).max()),
                    float(np.abs(arrays["heldout_logits"] - ref["heldout_logits"]).max()))
            extra = {"sentinel_reference": ref_unit.uid, "max_abs_logit_difference": d,
                     "sentinel_flag": "NONDETERMINISTIC" if d > 1e-6 else "DETERMINISTIC_WITHIN_1E-6",
                     "bitwise_equal": bool(np.array_equal(arrays["target_emax_logits"], ref["target_emax_logits"])
                                           and np.array_equal(arrays["heldout_logits"], ref["heldout_logits"]))}
    else:
        sel = selection_record(store, plan, data, launch, unit.family, unit.outer)
        if sel is None:
            raise CampaignError("REFIT_BEFORE_SELECTION")
        arrays = execute_refit(unit, data, plan, device, info, sel["e_star"])
        extra = {"e_star": sel["e_star"]}
    peak = torch.cuda.max_memory_reserved(device) / 2 ** 30 if device.type == "cuda" else None
    meta = dict(ident, **extra, info=_aggregate_info(info), wall_seconds=round(time.time() - t0, 2),
                peak_reserved_gib=peak, device=device.type)
    return store.save("units", unit.uid, arrays, meta)


def _aggregate_info(info):
    keep = ("init", "entry_verification", "epochs", "steps_per_epoch", "batch", "n_train", "seconds",
            "loss_first_epoch", "loss_last_epoch")
    return {k: info.get(k) for k in keep}


def m08_windows(data, L):
    import sequence_kinematics as K
    return [K.multirocket_windows(k.P, k.root, L, M08_STRIDE[L]) for k in data.kins]


def run_m08_fold(store, data, launch, setting, outer, windows):
    import sequence_pipeline as PL
    name, seed, L = setting
    y = data.vault.masked_for_outer(outer)
    t0 = time.time()
    f = PL.multirocket_outer_fold(outer, data.cohort, windows, y, data.S_feat(), seed, L)
    sources = [c for c in range(4) if c != outer]
    arrays = {"native_raw": f["native_raw"], "native_pseudo": f["native_pseudo"], "xfit": f["xfit"],
              "fused": f["fused"], "fused_LR": f["fused_LR"]}
    for slot, v in enumerate(sources):
        arrays[f"oof_v{v}"] = f["oof"][v]
        arrays[f"gen_target_s{slot}"] = f["gen_target"][slot]
    _check_shapes(arrays, {"native_raw": (int((data.cohort == outer).sum()), 3)})
    meta = {"setting": name, "transform_seed": seed, "L": L, "outer": outer, "alpha_star": f["alpha_star"],
            "inner_mean_macro_f1_by_alpha": {repr(a): v for a, v in f["inner_mean_scores"].items()},
            "n_ridge_fits": f["n_ridge_fits"], "n_transform_fits": f["n_transform_fits"],
            "train_code_sha256": launch["train_code_sha256"]["M08"], "data_digest": data.digest,
            "wall_seconds": round(time.time() - t0, 1)}
    return store.save("m08", f"{name}_o{outer}", arrays, meta)


def m08_expect(setting, outer, data, launch):
    return {"setting": setting[0], "transform_seed": setting[1], "L": setting[2], "outer": outer,
            "train_code_sha256": launch["train_code_sha256"]["M08"], "data_digest": data.digest}
