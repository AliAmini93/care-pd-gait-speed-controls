"""Input, restricted-store and output contract of the extension commands.

Nothing here downloads data. The four pinned files are hash-verified and read through the fail-closed reader of
common.py. Every command keeps two kinds of output, both outside this repository:

  <out-dir>/restricted/<analysis>/   sealed predictions and the full result. Directories are 0700, files 0600.
                                     They hold row-level predictions and per-cohort values. Do not share them.
  <out-dir>/<analysis>.json          summary: equal-cohort values only, three decimals, plus status and checks.

The summary removes the obvious small-group channels. It is not a disclosure review, and a reader who also has
other aggregates of the same data may still learn more than intended. Review it before sharing.

Order of every analysis: fit all source-only models, seal every held-out prediction on disk, verify the seal from
disk, then score once. A second fit or score in the same store is refused.
"""
from __future__ import annotations

import hashlib
import io
import json
import os

import numpy as np

import common as C
import p0_core as P
import p1_core as Q
import release_context as X

OCCASIONS = ("ON", "OFF")


class Refused(Exception):
    """The requested stage was already completed in this store."""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def jclean(o):
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    if isinstance(o, np.ndarray):
        return jclean(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def rnd(x, k=6):
    if x is None:
        return None
    x = float(x)
    return round(x, k) if np.isfinite(x) else None


# ---- restricted store ------------------------------------------------------------------------------------------
class Store:
    """Local restricted files with content hashes. exclusive=True never replaces an existing file."""

    def __init__(self, root):
        self.root = X.outside_repo(root)
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)

    def path(self, rel):
        p = (self.root / rel).resolve()
        if self.root not in p.parents:
            raise C.SourceError("STORE_PATH_OUTSIDE_STORE")
        return p

    def exists(self, rel):
        return self.path(rel).exists()

    def write_bytes(self, rel, data, exclusive=True):
        p = self.path(rel)
        for d in reversed([q for q in p.parents if self.root in q.parents]):
            d.mkdir(exist_ok=True)
            os.chmod(d, 0o700)
        if exclusive and p.exists():
            raise Refused("STORE_FILE_EXISTS:" + str(rel))
        tmp = p.with_name(p.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        return sha256_bytes(data)

    def read_bytes(self, rel, sha=None):
        p = self.path(rel)
        if not p.is_file():
            raise C.SourceError("STORE_FILE_MISSING:" + str(rel))
        data = p.read_bytes()
        if sha is not None and sha256_bytes(data) != sha:
            raise C.SourceError("STORE_HASH_MISMATCH:" + str(rel))
        return data

    def save_npz(self, rel, arrays, exclusive=True):
        buf = io.BytesIO()
        np.savez(buf, **{k: np.ascontiguousarray(v) for k, v in arrays.items()})
        return self.write_bytes(rel, buf.getvalue(), exclusive)

    def load_npz(self, rel, sha=None):
        with np.load(io.BytesIO(self.read_bytes(rel, sha)), allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}

    def save_json(self, rel, obj, exclusive=True):
        text = json.dumps(jclean(obj), sort_keys=True, indent=1) + "\n"
        return self.write_bytes(rel, text.encode("utf-8"), exclusive)

    def load_json(self, rel, sha=None):
        return json.loads(self.read_bytes(rel, sha).decode("utf-8"))


SEAL = "sealed/seal_manifest.json"
SCORED = "score/scored.json"
RESULT = "score/result.json"


def seal(store, files, digest, meta):
    """Write the manifest of the sealed files. Returns its SHA-256, which the fit receipt carries."""
    return store.save_json(SEAL, {"data_digest": digest, "files": files, **meta})


def open_seal(store, seal_sha, digest):
    """The manifest, after the manifest and every sealed file are verified from disk against their hashes."""
    man = store.load_json(SEAL, seal_sha)
    if man["data_digest"] != digest:
        raise C.SourceError("DATA_DIGEST_DIFFERS_FROM_SEAL")
    for rel, sha in man["files"].items():
        store.read_bytes(rel, sha)
    return man


def begin_score(store, seal_sha):
    """One-time marker. Written after the seal is verified and before any held-out label is used for a metric."""
    if store.exists(SCORED):
        raise Refused("ALREADY_SCORED")
    store.save_json(SCORED, {"seal_manifest_sha256": seal_sha})


# ---- speed table -----------------------------------------------------------------------------------------------
def build_table(objs):
    """P0 table (speed, label 0..3 or -1 when absent, anonymous subject index) in P0 row order, plus the BMCLab
    medication tag, which is used only for the occasion-weighted sensitivity."""
    t = P.build_table(objs)
    med = []
    for name in C.COHORTS:
        for _, rec in C.walks_of(objs[name]):
            pose, trans = C.read_arrays(rec)
            if not (np.isfinite(pose).all() and np.isfinite(trans).all()):
                continue
            if name == "BMCLab":
                v = rec.get("medication")
                v = v.strip().upper() if isinstance(v, str) else ""
                med.append(v if v in OCCASIONS else "unknown")
            else:
                med.append("NA")
    t["medication"] = np.asarray(med, dtype=object)
    if t["medication"].size != t["label"].size:
        raise C.SourceError("MEDICATION_ROWS")
    for s in np.unique(t["subject"]):
        if np.unique(t["cohort"][t["subject"] == s]).size != 1:
            raise C.SourceError("PARTICIPANT_IN_TWO_COHORTS")
    return t


def check_totals(t, totals=None):
    totals = Q.EXPECTED_TOTALS if totals is None else totals
    P.check_stops(t)
    if (t["label"] < 0).any():
        raise C.SourceError("EXTENSION_UNLABELLED_ROWS")
    eligible = np.isin(t["label"], (0, 1, 2))
    if int((t["label"] >= 0).sum()) != totals["walks_all"] or int(eligible.sum()) != totals["walks_eligible"]:
        raise C.SourceError("EXTENSION_WALK_TOTALS")
    if np.unique(t["subject"][eligible]).size != totals["subjects_eligible"]:
        raise C.SourceError("EXTENSION_SUBJECT_TOTALS")


def load_objects(data_dir):
    data_dir = X.outside_repo(data_dir)
    return {name: C.load_cohort(name, data_dir) for name in C.COHORTS}


def data_digest(t):
    """SHA-256 of the ordered cohort, subject index, label and speed columns. Ties fit, seal and score together."""
    h = hashlib.sha256()
    for k in ("cohort", "subject", "label"):
        h.update(np.ascontiguousarray(t[k].astype(np.int64)).tobytes())
    h.update(np.ascontiguousarray(t["speed"].astype(np.float64)).tobytes())
    return h.hexdigest()


# ---- summary ---------------------------------------------------------------------------------------------------
EQUAL_COHORT = ("M_equal_cohort", "M")
KEEP_SCALARS = {"point", "lower"}


def _num(v):
    if isinstance(v, (list, tuple)):
        return [rnd(x, 3) for x in v]
    return rnd(v, 3)


def summary_interval(block):
    """point, one-sided lower bound and interval limits of one summary block, three decimals; nothing else."""
    return {k: _num(v) for k, v in block.items() if k in KEEP_SCALARS or k.startswith("ci") or k == "family"}


def equal_cohort(block):
    """The equal-cohort entry of a metric block, or None when the block has none (per-cohort parts are dropped)."""
    if isinstance(block, dict):
        for k in EQUAL_COHORT:
            if isinstance(block.get(k), dict) and "point" in block[k]:
                return summary_interval(block[k])
    return None


def summary_arms(arms):
    out = {}
    for arm, metrics in arms.items():
        row = {m: equal_cohort(b) for m, b in metrics.items()}
        out[arm] = {m: v for m, v in row.items() if v is not None}
    return out


def summary_contrasts(block):
    out = {}
    for name, b in block.items():
        if isinstance(b, dict):
            got = equal_cohort(b)
            if got is None and "point" in b:
                got = summary_interval(b)
            out[name] = summary_contrasts(b) if got is None else got
        elif isinstance(b, (str, bool, int, float)):
            out[name] = rnd(b) if isinstance(b, float) else b
        elif isinstance(b, (list, tuple)) and all(isinstance(x, str) for x in b):
            out[name] = list(b)
    return out


def save_summary(path, obj, *, mode=0o666):
    """Create the summary once with the requested mode, filtered by the caller's umask."""
    path = X.outside_repo(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jclean(obj), indent=1) + "\n"
    if len(text) > 262144:
        raise C.SourceError("SUMMARY_TOO_LARGE")
    try:
        with open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, mode)) as f:
            f.write(text)
    except FileExistsError:
        raise Refused("RESULT_EXISTS") from None
    return sha256_bytes(text.encode("utf-8"))


# ---- process pool ----------------------------------------------------------------------------------------------
def run_tasks(fn, tasks, workers):
    """Results in task order. Every task is seeded by its own content, so the worker count cannot change a result.
    The parent must not fit a model before the workers are forked."""
    if workers <= 1:
        return [fn(x) for x in tasks]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        return list(ex.map(fn, tasks))
