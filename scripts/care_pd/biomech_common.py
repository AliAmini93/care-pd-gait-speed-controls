"""Data access, label vault and restricted store of the biomechanical-descriptor analysis.

Rows are the eligible walks in the order of the sequence analysis. Selection code receives masked grades only; the
unmasked grades are released for a seal that was verified from disk. The folds are the deterministic folds of the
tuning analysis, computed again from the same seed.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time

import numpy as np

import release_context as X


COHORTS = ("3DGait", "BMCLab", "PD-GaM", "T-SDU-PD")
ELIGIBLE = {"3DGait": (80, 40), "BMCLab": (781, 23), "PD-GaM": (1666, 30), "T-SDU-PD": (381, 14)}
NATIVE_FPS = (30.0, 150.0, 25.0, 30.0)
SMALL_CELL = 5


class BiomechError(RuntimeError):
    pass


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    print(f"{utc()} {msg}", flush=True)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


class Store:

    def __init__(self, root):
        self.root = X.outside_repo(root)
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)

    def sub(self, name):
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        return d

    def write_bytes(self, rel, data):
        p = self.root / rel
        if os.path.dirname(rel):
            self.sub(os.path.dirname(rel))
        tmp = p.with_suffix(p.suffix + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        os.chmod(p, 0o600)
        return sha256_bytes(data)

    def save_npz(self, rel, arrays):
        buf = io.BytesIO()
        np.savez(buf, **{k: np.ascontiguousarray(v) for k, v in arrays.items()})
        return self.write_bytes(rel, buf.getvalue())

    def load_npz(self, rel, sha=None):
        if not self.exists(rel):
            raise BiomechError(f"STORE_FILE_MISSING:{rel}")
        data = (self.root / rel).read_bytes()
        if sha is not None and sha256_bytes(data) != sha:
            raise BiomechError(f"STORE_HASH:{rel}")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}

    def write_json(self, rel, obj):
        return self.write_bytes(rel, (json.dumps(jclean(obj), sort_keys=True, indent=1) + "\n").encode("utf-8"))

    def read_json(self, rel, need=()):
        try:
            obj = json.loads((self.root / rel).read_text(encoding="utf-8"))
        except (ValueError, FileNotFoundError):
            obj = None
        if not isinstance(obj, dict) or any(k not in obj for k in need):
            raise BiomechError(f"STORE_RECORD_UNREADABLE:{rel}")
        return obj

    def exists(self, rel):
        return (self.root / rel).exists()

    def sha(self, rel):
        if not self.exists(rel):
            raise BiomechError(f"STORE_FILE_MISSING:{rel}")
        return sha256_file(self.root / rel)


class LabelVault:
    """Holds the released grades of the eligible rows. Selection code only ever receives `masked(rows)` copies in
    which every row of the excluded (outer) blocks is -1; `release(receipt)` hands out the unmasked vector only
    after a seal verified from disk."""

    def __init__(self, y):
        self._y = np.asarray(y, dtype=np.int64).copy()
        self._y.setflags(write=False)
        if not np.isin(self._y, (0, 1, 2)).all():
            raise BiomechError("VAULT_GRADES")

    @property
    def n(self):
        return int(self._y.size)

    def masked(self, rows):
        y = self._y.copy()
        y[np.asarray(rows, dtype=np.int64)] = -1
        return y

    def splitter_view(self):
        """Unmasked grades for the isolated deterministic splitter only (stratification, as in tuning)."""
        return self._y.copy()

    def release(self, receipt):
        if not (receipt.get("sealed") is True and receipt.get("verified_against_disk") is True
                and isinstance(receipt.get("seal_manifest_sha256"), str)):
            raise BiomechError("VAULT_RELEASE_WITHOUT_VERIFIED_SEAL")
        return self._y.copy()


def jclean(o):
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    if isinstance(o, np.ndarray):
        return jclean(o.tolist())
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def rnd(x, k=6):
    if x is None:
        return None
    x = float(x)
    return round(x, k) if np.isfinite(x) else None


class Data:
    """Eligible rows in the sequence order (2,908 walks). Grades live only in the vault."""

    def __init__(self, cohort, subject, speed, duration, kin, digest, medication=None, vault=None,
                 fabricated=False, pstat=None):
        self.pstat = None if pstat is None else np.asarray(pstat, dtype=float)
        self.cohort = np.asarray(cohort, dtype=np.int64)
        self.subject = np.asarray(subject, dtype=np.int64)
        self.speed = np.asarray(speed, dtype=float)
        self.duration = np.asarray(duration, dtype=float)
        self.kin = None if kin is None else np.asarray(kin, dtype=float)
        self.digest = digest
        self.medication = medication
        self.vault = vault
        self.fabricated = fabricated

    @property
    def n(self):
        return int(self.cohort.size)


def load_data(data_dir, need_grade, medication=True):
    """Hash-verified canonical pickles through the frozen sequence content join; identity digest must equal sequence's."""
    import sequence_units as U
    cd = U.load_campaign_data(h36m=False, keep_table=True, medication=medication, raw_dir=data_dir, kinematics=False)
    t, ti = cd.table, cd.table_index
    vault = LabelVault(t["label"][ti]) if need_grade else None
    med = None
    if medication:
        med = list(cd.medication)
        if len(med) != int((cd.cohort == 1).sum()):
            raise BiomechError("MEDICATION_ROWS")
    d = Data(cd.cohort, cd.subject, cd.speed, cd.duration, t["kin"][ti], cd.digest, med, vault,
             pstat=t["pose"][ti])
    check_counts(d)
    del cd
    return d


def check_counts(d):
    for ci, name in enumerate(COHORTS):
        m = d.cohort == ci
        if (int(m.sum()), int(np.unique(d.subject[m]).size)) != ELIGIBLE[name] and not d.fabricated:
            raise BiomechError(f"ELIGIBLE_COUNTS:{name}")
    for s in np.unique(d.subject):
        if np.unique(d.cohort[d.subject == s]).size != 1:
            raise BiomechError("PARTICIPANT_KEY_IN_TWO_COHORTS")
    return True


def iter_raw_walks(data_dir, expected_speed):
    """(row, cohort_index, pose (T, 72), fps) for the 2,908 eligible rows in sequence order, from the hash-verified
    canonical pickles (RestrictedUnpickler). Content join: the P0 speed recomputed from each record's trans must equal
    the campaign speed of that row exactly (trans is then discarded; B never uses translation). The released grade is
    read only to apply the eligibility filter (grade in 0/1/2) and is never yielded."""
    import common as C
    import p0_core as P
    row = 0
    for ci, name in enumerate(C.COHORTS):
        obj = C.load_cohort(name, data_dir)
        for _, rec in C.walks_of(obj):
            pose, trans = C.read_arrays(rec)
            if not (np.isfinite(pose).all() and np.isfinite(trans).all()):
                continue
            lab = C.read_label(rec["UPDRS_GAIT"])
            if lab in (0, 1, 2):
                fps = C.read_fps(rec["fps"])
                s, _ = P.speed_and_duration(trans, fps)
                if row >= len(expected_speed) or s != expected_speed[row]:
                    raise BiomechError("RAW_ROW_ALIGNMENT")
                if abs(fps - NATIVE_FPS[ci]) > 1e-9:
                    raise BiomechError("FPS_NOT_LOCKED")
                yield row, ci, pose, fps
                row += 1
        del obj
    if row != len(expected_speed):
        raise BiomechError("RAW_ROW_COUNT")


def recompute_splits(d):
    """Deterministic tuning split from the pinned implementation (isolated splitter; walk grades stratify, participants
    group). The same seed gives the same folds as in the tuning analysis; its store is not read."""
    import tuning_splits as SP
    y = d.vault.splitter_view()
    k, fold, notes, ok = SP.choose_k(d.cohort, d.subject, y)
    del y
    dig = SP.fold_digest(fold, d.digest, k, SP.SPLIT_SEED)
    SP.validate_folds(d.cohort, d.subject, fold, k)
    regimes = SP.build_regimes(d.cohort, fold, k)
    SP.validate_regimes(regimes, d.cohort, d.subject)
    return fold, int(k), dig, regimes, {"k_candidates": notes, "all_grades_in_r1_outer_training": bool(ok)}
