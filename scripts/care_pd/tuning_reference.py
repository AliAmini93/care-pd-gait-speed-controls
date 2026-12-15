"""Read-only, verified access to the caller's completed sequence store.

The leave-one-cohort-out reference recipe was trained once, by the sequence analysis. The tuning analysis reads those
units instead of training them again. Every array is checked against its recorded SHA-256, and every unit against its
seeds, data digest and training-code hash.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np

import release_context as X
import sequence_pipeline as PL

SNAPSHOTS = tuple(PL.SNAPSHOTS)
SEEDS = tuple(PL.SEEDS)
SOURCES = {o: [c for c in range(4) if c != o] for o in range(4)}
_CODE = {}
DATA_DIGEST = None


def use_store(root, data_digest):
    """Register the caller's completed sequence store and the digest of the data that it must belong to."""
    global ROOT, DATA_DIGEST
    ROOT, DATA_DIGEST = X.outside_repo(root), data_digest
    _CODE.clear()


class StoredUnitError(RuntimeError):
    pass


def code_hash(family):
    if family not in _CODE:
        import sequence_units as U
        _CODE.update(U.train_code_hashes())
    return _CODE[family]


def read(area, name):
    """(arrays, meta) of one stored record, SHA-256 verified; (None, None) if absent."""
    npz, js = ROOT / area / f"{name}.npz", ROOT / area / f"{name}.json"
    if not (npz.is_file() and js.is_file()):
        return None, None
    from sequence_store import read_object
    meta = read_object(js, f"reference {area}/{name}.json")
    data = npz.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta.get("npz_sha256"):
        raise StoredUnitError(f"REFERENCE_STORE_HASH_MISMATCH:{area}/{name}")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    for k, a in arrays.items():
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise StoredUnitError(f"REFERENCE_STORE_NONFINITE:{area}/{name}:{k}")
    return arrays, meta


def uid(family, outer, slot, b, t):
    return f"{family}_o{outer}_s{slot}_b{b}_t{t}"


def unit(family, outer, slot, b, t, kind):
    """Stored neural unit with identity verification. kind: 'inner' (slot 0..2) or 'refit' (slot 3)."""
    arrays, meta = read("units", uid(family, outer, slot, b, t))
    if arrays is None:
        raise StoredUnitError(f"REFERENCE_UNIT_MISSING:{uid(family, outer, slot, b, t)}")
    want = {"family": family, "kind": kind, "outer": outer, "slot": slot, "seed_index": b, "stream": t,
            "base_seed": SEEDS[b], "run_seed": PL.run_seed(SEEDS[b], outer, slot, t),
            "data_digest": DATA_DIGEST, "plan_locked_default": True,
            "train_code_sha256": code_hash(family)}
    for k, v in want.items():
        if meta.get(k) != v:
            raise StoredUnitError(f"REFERENCE_UNIT_IDENTITY:{uid(family, outer, slot, b, t)}:{k}")
    return arrays, meta
