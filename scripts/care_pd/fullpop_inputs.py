"""Read-only access to your own earlier results under <out-dir>/restricted/. Every file is checked against the content
hash that its analysis recorded, and against the identity of the data, before it is used. Nothing is written there.

  sequence   replay/s_comparator (speed comparator of your P1 replay) and m08/<setting>_o<outer> (MultiROCKET folds)
  tuning     manifest.json, sealed/seal_manifest.json and the sealed groups R3.base and R3.M08
  biomech    features/manifest.json, features/B_all.npz, sealed/seal_manifest.json, sealed/R3.npz, sealed/selection.json
  benchmark  <out-dir>/benchmark_fit.json, then sealed/seal_manifest.json and sealed/A0_P1_REPLAY__<cohort>.npz

Every per-cohort choice (learner, ridge strength, generator pick) is read from these records. None is a constant of
this repository.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

import fullpop_scope as SC
from fullpop_scope import FullPopError


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def p1_digest(p1):
    """= sequence_campaign.p1_digest: identity of your P1 output."""
    return hashlib.sha256(json.dumps(p1, sort_keys=True).encode()).hexdigest()


def _bytes(path, label, seen=None):
    """File content; seen (a dict) records the SHA-256 of every file read, by path."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        raise FullPopError("INPUT_MISSING:" + label) from None
    if seen is not None:
        seen[str(Path(path))] = sha256_bytes(data)
    return data


def _json(path, label, need=(), sha=None, seen=None):
    data = _bytes(path, label, seen)
    if sha is not None and sha256_bytes(data) != sha:
        raise FullPopError("INPUT_HASH:" + label)
    try:
        obj = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeError):
        obj = None
    if not isinstance(obj, dict) or any(k not in obj for k in need):
        raise FullPopError("INPUT_UNREADABLE:" + label)
    return obj


def _npz(path, label, sha, seen=None):
    data = _bytes(path, label, seen)
    if sha256_bytes(data) != sha:
        raise FullPopError("INPUT_HASH:" + label)
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def _record(root, area, name, expect=None, seen=None):
    """sequence_store.Store.load without creating any folder: <area>/<name>.npz and .json; content hash, identity
    fields and finite floats are checked."""
    label = f"{area}/{name}"
    meta = _json(Path(root) / area / f"{name}.json", label + ".json", ("npz_sha256",), seen=seen)
    arrays = _npz(Path(root) / area / f"{name}.npz", label + ".npz", meta["npz_sha256"], seen)
    for k, v in (expect or {}).items():
        if meta.get(k) != v:
            raise FullPopError(f"INPUT_IDENTITY:{label}:{k}")
    for k, a in arrays.items():
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise FullPopError(f"INPUT_NONFINITE:{label}:{k}")
    return arrays, meta


class Inputs:
    """Verified upstream records of one --out-dir. campaign/table: the data identities computed from your data."""

    def __init__(self, out_dir, p1, campaign_digest, table_digest):
        self.out_dir = Path(out_dir)
        self.root = self.out_dir / "restricted"
        self.p1, self.campaign, self.table = p1, campaign_digest, table_digest
        self._cache = {}
        self.seen = {}

    def fingerprint(self):
        """{path relative to --out-dir: SHA-256} of every upstream file read so far."""
        return {str(Path(p).relative_to(self.out_dir)): h for p, h in sorted(self.seen.items())}

    def changed(self, fingerprint):
        """Files of an earlier fingerprint that are missing now or have other content."""
        bad = []
        for rel, h in fingerprint.items():
            try:
                now = sha256_bytes((self.out_dir / rel).read_bytes())
            except OSError:
                now = None
            if now != h:
                bad.append(rel)
        return bad

    def _once(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    # ---- sequence ------------------------------------------------------------------------------------------
    def comparator(self):
        def get():
            root = self.root / "sequence"
            arrays, meta = _record(root, "replay", "s_comparator", {"data_digest": self.campaign}, self.seen)
            receipt = _json(root / "replay" / "replay_receipt.json", "replay/replay_receipt.json", ("status",),
                            seen=self.seen)
            if receipt["status"] != "PARITY_PASS" or not (receipt.get("p1_digest") == meta.get("p1_digest")
                                                         == p1_digest(self.p1)):
                raise FullPopError("SEQUENCE_COMPARATOR_NOT_FROM_THIS_P1")
            return arrays, meta
        return self._once("comparator", get)

    def m08_code_identity(self):
        """= the M08 entry of sequence_campaign.RunContext.launch: training code, your M08 file and the fusion
        learners taken from your P1 output. Needs --network-module M08=FILE."""
        import sequence_common as CM
        import sequence_units as U
        import fullpop_fit as FT
        if CM.network_sha256("M08") is None:
            raise FullPopError("NETWORK_MODULE_NEEDED:M08")
        code = U.train_code_hashes()["M08"]
        down = FT.downstream_from_p1(self.p1)
        return hashlib.sha256((code + json.dumps(sorted(down.items()))).encode()).hexdigest()

    def m08_fold(self, outer):
        name, seed, L = SC.SEQUENCE_SETTING

        def get():
            expect = {"setting": name, "transform_seed": seed, "L": L, "outer": int(outer),
                      "train_code_sha256": self.m08_code_identity(), "data_digest": self.campaign}
            return _record(self.root / "sequence", "m08", f"{name}_o{int(outer)}", expect, self.seen)
        return self._once(("m08", int(outer)), get)

    # ---- tuning --------------------------------------------------------------------------------------------
    def tuning_manifest(self):
        def get():
            p = self.root / "tuning" / "manifest.json"
            man = _json(p, "tuning/manifest.json", ("units", "candidates", "gen_key"), seen=self.seen)
            man["_sha256"] = sha256_bytes(p.read_text(encoding="utf-8").encode("utf-8"))   # = tuning load_manifest
            return man
        return self._once("tuning_manifest", get)

    def tuning_group(self, group):
        def get():
            root = self.root / "tuning"
            seal = _json(root / "sealed" / "seal_manifest.json", "tuning/sealed/seal_manifest.json",
                         ("groups", "manifest_sha256", "data_digest"), seen=self.seen)
            if seal["data_digest"] != self.campaign:
                raise FullPopError("TUNING_DATA_IDENTITY")
            if seal["manifest_sha256"] != self.tuning_manifest()["_sha256"]:
                raise FullPopError("TUNING_MANIFEST_IDENTITY")
            if group not in seal["groups"]:
                raise FullPopError("TUNING_GROUP_MISSING:" + group)
            arrays, meta = _record(root, "sealed", group, {"data_digest": self.campaign}, self.seen)
            if meta["npz_sha256"] != seal["groups"][group]:
                raise FullPopError("TUNING_SEAL_HASH:" + group)
            return {a: np.where(p < 0, np.nan, p) for a, p in arrays.items()}, meta["info"]
        return self._once(("tuning", group), get)

    def _records(self, group):
        rec = self.tuning_group(group)[1].get("R3")
        if not isinstance(rec, dict) or sorted(rec) != ["0", "1", "2", "3"]:
            raise FullPopError("TUNING_RECORDS_INCOMPLETE:" + group)
        return {int(o): v for o, v in rec.items()}

    def tuning_base_records(self):
        """Per-cohort records of the R3 regime: speed and P1-arm choices (all that b1 needs)."""
        return self._records("R3.base")

    def tuning_m08_records(self):
        """Per-cohort MultiROCKET decisions of the R3 regime (b2 only)."""
        return self._records("R3.M08")

    # ---- biomech -------------------------------------------------------------------------------------------
    def biomech(self):
        def get():
            root = self.root / "biomech"
            fman = _json(root / "features" / "manifest.json", "biomech/features/manifest.json",
                         ("npz_sha256", "data_digest", "names", "b_final"), seen=self.seen)
            seal = _json(root / "sealed" / "seal_manifest.json", "biomech/sealed/seal_manifest.json",
                         ("groups", "selection_sha256", "data_digest", "feature_store_sha256", "b_final"), seen=self.seen)
            if not (fman["data_digest"] == seal["data_digest"] == self.campaign):
                raise FullPopError("BIOMECH_DATA_IDENTITY")
            if (fman["npz_sha256"], list(fman["b_final"])) != (seal["feature_store_sha256"], list(seal["b_final"])):
                raise FullPopError("BIOMECH_FEATURES_CHANGED_AFTER_SELECTION")
            if "R3" not in seal["groups"]:
                raise FullPopError("BIOMECH_GROUP_MISSING:R3")
            B = _npz(root / "features" / "B_all.npz", "biomech/features/B_all.npz", fman["npz_sha256"], self.seen)["B"]
            R3 = _npz(root / "sealed" / "R3.npz", "biomech/sealed/R3.npz", seal["groups"]["R3"], self.seen)
            sel = _json(root / "sealed" / "selection.json", "biomech/sealed/selection.json", sha=seal["selection_sha256"],
                        seen=self.seen)
            return {"features": fman, "B_all": B, "R3": R3, "selection": sel}
        return self._once("biomech", get)

    def biomech_choices(self, arm):
        sel = self.biomech()["selection"]
        try:
            per = sel[arm]["R3"]
            return [per[str(o)]["config"] for o in range(4)]
        except (KeyError, TypeError):
            raise FullPopError("BIOMECH_SELECTION_MISSING:" + arm) from None

    # ---- benchmark -----------------------------------------------------------------------------------------
    def a0(self):
        """A0 replay of the benchmark: per cohort (proba (n_configs, n_cohort_rows, 3), selected index)."""
        def get():
            import release_context as X
            receipt = X.read_aggregate(self.out_dir / "benchmark_fit.json", "SEALED")
            _bytes(self.out_dir / "benchmark_fit.json", "benchmark_fit.json", self.seen)
            root = self.root / "benchmark"
            man = _json(root / "sealed" / "seal_manifest.json", "benchmark/sealed/seal_manifest.json",
                        ("data_digest", "files"), sha=receipt.get("seal_manifest_sha256") or "MISSING", seen=self.seen)
            if man["data_digest"] != self.table:
                raise FullPopError("BENCHMARK_DATA_IDENTITY")
            out = []
            for ci in range(4):
                rel = f"sealed/A0_P1_REPLAY__{ci}.npz"
                if rel not in man["files"]:
                    raise FullPopError("BENCHMARK_FILE_MISSING")
                z = _npz(root / rel, "benchmark/" + rel, man["files"][rel], self.seen)
                out.append((z["proba"], int(np.ravel(z["selected"])[0])))
            return out
        return self._once("a0", get)
