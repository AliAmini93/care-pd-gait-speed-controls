"""Restricted local store of the sequence and tuning commands, outside this repository.

A record is <name>.npz plus <name>.json. The JSON is written last and holds the identity of the record and the SHA-256
of the arrays; both are checked on every read. Records hold row-level predictions: do not share them.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np

import release_context as X
import sequence_common as CM


class CampaignError(RuntimeError):
    pass


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_bytes(path, data, mode=0o600):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def npz_bytes(arrays):
    buf = io.BytesIO()
    np.savez(buf, **{k: np.ascontiguousarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def load_npz_bytes(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def read_object(path, name, need=()):
    """JSON object of one stored file. A file that is damaged, or lacks a field in need, stops the command."""
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or any(k not in obj for k in need):
        raise CampaignError("STORE_RECORD_UNREADABLE:" + name)
    return obj


class Store:
    """Restricted local store (0700 dirs, 0600 files). Each record = <name>.npz + <name>.json; the JSON (written
    last) carries identity metadata and the SHA-256 of the npz bytes. `load` re-verifies identity and content."""

    def __init__(self, root):
        self.root = X.outside_repo(root)
        for sub in ("", "units", "m08", "replay", "selection", "sealed", "score", "progress"):
            d = self.root / sub
            d.mkdir(parents=True, exist_ok=True)
            os.chmod(d, 0o700)

    def paths(self, area, name):
        return self.root / area / f"{name}.npz", self.root / area / f"{name}.json"

    def save(self, area, name, arrays, meta):
        npz, js = self.paths(area, name)
        data = npz_bytes(arrays)
        _atomic_write_bytes(npz, data)
        meta = dict(meta, npz_sha256=hashlib.sha256(data).hexdigest(), saved_utc=_utc())
        _atomic_write_bytes(js, json.dumps(CM.jclean(meta), sort_keys=True, indent=1).encode())
        return meta

    def exists(self, area, name):
        npz, js = self.paths(area, name)
        return npz.is_file() and js.is_file()

    def meta(self, area, name):
        _, js = self.paths(area, name)
        return read_object(js, f"{area}/{name}.json") if js.is_file() else None

    def load(self, area, name, expect=None):
        """Arrays if present and verified; None if absent; CampaignError (caller invalidates) on any mismatch."""
        npz, js = self.paths(area, name)
        if not (npz.is_file() and js.is_file()):
            return None, None
        meta = read_object(js, f"{area}/{name}.json")
        data = npz.read_bytes()
        if hashlib.sha256(data).hexdigest() != meta.get("npz_sha256"):
            raise CampaignError(f"STORE_HASH_MISMATCH:{area}/{name}")
        for k, v in (expect or {}).items():
            if meta.get(k) != v:
                raise CampaignError(f"STORE_IDENTITY_MISMATCH:{area}/{name}:{k}")
        arrays = load_npz_bytes(data)
        for k, a in arrays.items():
            if a.dtype.kind == "f" and not np.isfinite(a).all():
                raise CampaignError(f"STORE_NONFINITE:{area}/{name}:{k}")
        return arrays, meta

    def invalidate(self, area, name, reason):
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        for p in self.paths(area, name):
            if p.exists():
                p.rename(p.with_name(p.name + f".invalid_{stamp}"))
        self.ledger("INVALIDATED", f"{area}/{name}", reason)

    def ledger(self, event, what, detail=""):
        line = f"{_utc()}\t{event}\t{what}\t{str(detail)[:200]}\n"
        p = self.root / "progress" / "ledger.tsv"
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(line)

    def write_json(self, rel, obj):
        p = self.root / rel
        _atomic_write_bytes(p, json.dumps(CM.jclean(obj), sort_keys=True, indent=1).encode())

    def read_json(self, rel):
        p = self.root / rel
        return read_object(p, rel) if p.is_file() else None
