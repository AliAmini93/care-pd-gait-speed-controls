"""Units of the tuning analysis: specification, identity, storage, execution and verified read access.

A unit is one fitted model: family, configuration, regime, excluded blocks E, seed index, stream. It trains on rows
whose block is not in E, with the grades of E masked, and stores its outputs for the rows of E at every epoch snapshot
or alpha. A stored unit is used only if its whole identity matches.

run_seed_d() hashes a fixed text prefix. The prefix is an opaque namespace: it has no other meaning, but it is part of
the seed definition, so changing it changes every network and MultiROCKET run.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import tuning_common as DC
import tuning_splits as SP
import tuning_train as T
import sequence_common as CM

HERE = Path(__file__).resolve().parent
NEURAL = ("M02", "M04", "M05a")
TABULAR = ("S", "SN", "PS", "KS")
KIND = {"M02": "train", "M04": "train", "M05a": "train", "M05aF": "fbp", "M08": "m08",
        "S": "tab", "SN": "tab", "PS": "tab", "KS": "tab"}


def run_seed_d(base_seed, regime, E, t=0):
    """Run seed of a unit: a function of (regime, exclusion set, stream, base seed) only, so every config of a
    family sees the same crop/shuffle/initialisation stream on the same training set (common random numbers)."""
    h = hashlib.sha256(f"p04d|{regime}|{SP.ekey(E)}|t{int(t)}|{int(base_seed)}".encode("ascii")).digest()
    return int.from_bytes(h[:4], "little")


@dataclass(frozen=True)
class USpec:
    family: str
    cid: str
    regime: str
    E: tuple
    b: int = 0
    t: int = 0

    @property
    def uid(self):
        return f"{self.family}.{self.cid}.{self.regime}.{SP.ekey(self.E)}.b{self.b}.t{self.t}"


def code_hashes():
    import sequence_units as U
    base = U.train_code_hashes()
    tr = CM.sha256_file(HERE / "tuning_train.py")
    m8 = CM.sha256_file(HERE / "tuning_m08.py")
    q = CM.sha256_file(HERE / "p1_core.py")
    out = {f: DC.sha256_text(f"train|{tr}|{base[f]}") for f in NEURAL}
    out["M05aF"] = DC.sha256_text(f"fbp|{tr}|{base['M05a']}")
    out["M08"] = DC.sha256_text(f"m08|{m8}|{base['M08']}")
    for f in TABULAR:
        out[f] = DC.sha256_text(f"tab|{q}")
    return out


def cfg_sha(cfg):
    return T.cfg_hash(cfg) if cfg.get("kind") in ("train", "fbp") else DC.obj_digest(
        {k: v for k, v in cfg.items() if k not in ("note", "tier")})


class Ctx:
    """Everything a unit needs: data, regimes, frozen split, manifest unit configs, store, code identity."""

    def __init__(self, env, man, data, fold, k, split_digest, device=None):
        self.env, self.store, self.man, self.data = env, env.store, man, data
        self.regimes = SP.build_regimes(data.cohort, fold, k)
        self.k, self.split_digest, self.device = int(k), split_digest, device
        self.code = code_hashes()
        self._fbp, self._win, self._tab = {}, {}, {}

    def cfg(self, family, cid):
        return self.man["units"][family][cid]

    def keys(self, family, cid):
        c = self.cfg(family, cid)
        if KIND[family] in ("train", "fbp"):
            return [int(e) for e in c["snapshots"]]
        if KIND[family] == "m08":
            return [float(a) for a in c["alphas"]]
        return [0]

    def identity(self, u):
        cfg = self.cfg(u.family, u.cid)
        base = T.BASE_SEEDS[u.b]
        return {"uid": u.uid, "family": u.family, "cid": u.cid, "cfg_sha256": cfg_sha(cfg), "regime": u.regime,
                "E": [int(x) for x in u.E], "seed_index": int(u.b), "stream": int(u.t), "base_seed": int(base),
                "run_seed": run_seed_d(base, u.regime, u.E, u.t), "train_code_sha256": self.code[u.family],
                "data_digest": self.data.digest, "split_digest": self.split_digest}

    def fbp(self, L):
        import torch
        if L not in self._fbp:
            feats, owner, rec = T.fbp_features(self.data.kins, self.device, int(L))
            self._fbp[L] = (torch.as_tensor(feats, device=self.device), owner, rec)
        return self._fbp[L]

    def windows(self, L):
        import sequence_kinematics as K
        if L not in self._win:
            self._win[L] = [K.multirocket_windows(k.P, k.root, int(L), int(L) // 2) for k in self.data.kins]
        return self._win[L]

    def tab_features(self, family):
        if family not in self._tab:
            d = self.data
            if family == "S":
                X = d.S_feat()
            elif family == "SN":
                import representation_core as RC
                X = np.column_stack([d.S_feat(), RC.noise_columns(d.n_table_rows)[d.table_index]])
            else:
                import p1_core as Q
                if d.table is None:
                    raise DC.TuningError("tabular control needs the feature table")
                X = Q.arm_features(d.table)[family][d.table_index]
            if not np.isfinite(X).all():
                raise DC.TuningError(f"NONFINITE tabular features {family}")
            self._tab[family] = np.asarray(X, dtype=np.float64)
        return self._tab[family]


def execute(ctx, u):
    """Fit one unit and store it. Returns the stored meta."""
    import sequence_pipeline as PL
    reg = ctx.regimes[u.regime]
    E = tuple(sorted(u.E))
    if any(b not in reg.blocks for b in E) or len(E) >= len(reg.blocks):
        raise DC.TuningError(f"UNIT_SPEC:{u.uid}")
    tr, ev = reg.train_rows(E), reg.eval_rows(E)
    y = ctx.data.vault.masked(ev)
    if (y[tr] < 0).any() or (y[ev] >= 0).any() or np.intersect1d(ctx.data.subject[tr], ctx.data.subject[ev]).size:
        raise DC.TuningError(f"PROTOCOL_VIOLATION: unit rows {u.uid}")
    ident, cfg, kind = ctx.identity(u), ctx.cfg(u.family, u.cid), KIND[u.family]
    keys, info, t0, peak = ctx.keys(u.family, u.cid), {}, time.time(), None
    if kind in ("train", "fbp"):
        import torch
        CM.set_determinism()
        if ctx.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if kind == "train":
            out, model = T.train_cfg(cfg, u.t, [ctx.data.kins[i] for i in tr], y[tr], ident["run_seed"],
                                     {"ev": [ctx.data.kins[i] for i in ev]}, ctx.device, info=info)
            del model
            probs = np.stack([out[e]["ev"][0] for e in keys])
            logits = np.stack([out[e]["ev"][1] for e in keys])
        else:
            feats, owner, rec = ctx.fbp(cfg["window"])
            out = T.fbp_train(cfg, feats, owner, tr, y[tr], ident["run_seed"], ev, ctx.device, info=info)
            probs = np.stack([out[e][0] for e in keys])
            logits = np.stack([out[e][1] for e in keys])
            info["backbone"] = rec
        if ctx.device.type == "cuda":
            peak = round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)
        arrays = {"probs": probs, "logits": logits, "loss_by_epoch": np.asarray(info.pop("loss_by_epoch"))}
        conf = info.pop("train_mode_confusion_by_epoch", None)
        if conf is not None:
            arrays["train_conf"] = np.asarray(conf, dtype=np.int64)
    elif kind == "m08":
        import tuning_m08 as M8
        win = ctx.windows(cfg["L"])
        res, info = M8.m08_unit(cfg, [win[i] for i in tr], y[tr], [win[i] for i in ev], ident["run_seed"])
        arrays = {"logits": res["logits"], "probs": M8.pseudo_proba_stack(res["logits"])}
        if "logits_sub" in res:
            arrays["logits_sub"] = res["logits_sub"]
            arrays["probs_sub"] = M8.pseudo_proba_stack(res["logits_sub"])
    else:
        import p1_core as Q
        X = ctx.tab_features(u.family)
        warned = [0]
        conf = {c[0]: c for c in tab_configs()}
        p = fit_tab(conf[cfg["config"]], X[tr], y[tr], X[ev], warned)
        arrays = {"probs": p[None], "logits": np.log(np.clip(p, 1e-12, None))[None]}
        info = {"n_convergence_warnings": int(warned[0]), "grades_present": [int(c) for c in np.unique(y[tr])]}
    for k_, a in arrays.items():
        if k_ in ("probs", "logits", "probs_sub", "logits_sub") and a.shape != (len(keys), ev.size, 3):
            raise DC.TuningError(f"UNIT_SHAPE:{u.uid}:{k_}")
    meta = dict(ident, keys=keys, n_train=int(tr.size), n_eval=int(ev.size),
                grade_rows_train=np.bincount(y[tr], minlength=3).tolist(),
                wall_seconds=round(time.time() - t0, 2), peak_reserved_gib=peak, info=CM.jclean(info),
                manifest_sha256=ctx.man.get("_sha256"))
    ctx.store.save("units", u.uid, arrays, meta)
    return meta


def fit_tab(config, Xtr, ytr, Xev, warned):
    """p1_core.fit_predict_proba with walk-balanced weights. Predefined single-grade rule (possible only in small
    nested training sets): probability 1 for the only grade present."""
    import p1_core as Q
    import sequence_pipeline as PL
    ytr = np.asarray(ytr)
    if (ytr < 0).any():
        raise DC.TuningError("PROTOCOL_VIOLATION: masked grade in a tabular training set")
    present = np.unique(ytr)
    if present.size == 1:
        p = np.zeros((Xev.shape[0], 3))
        p[:, int(present[0])] = 1.0
        return p
    return Q.fit_predict_proba(config, Xtr, ytr, PL.walk_weights(ytr), Xev, warned)


def fail_path(ctx, u):
    return ctx.store.root / "units" / f"{u.uid}.failed.json"


def fail_attempts(ctx, u):
    p = fail_path(ctx, u)
    if not p.is_file():
        return 0
    try:
        note = json.loads(p.read_text(encoding="utf-8"))
        return int(note["attempts"]) if note["code_sha256"] == ctx.code[u.family] else 0
    except (ValueError, OSError, KeyError, TypeError):
        return 0


MAX_ATTEMPTS = 2

TAB_EXTRA = (
    ("LR_C10", "LR", {"C": 10.0}), ("LR_C01", "LR", {"C": 0.1}),
    ("RF_leaf50", "RF", {"min_samples_leaf": 50}), ("RF_leaf10", "RF", {"min_samples_leaf": 10}),
    ("HGB_L3_it100", "HGB", {"max_leaf_nodes": 3, "max_iter": 100, "min_samples_leaf": 50, "l2_regularization": 10.0}),
    ("HGB_L7_it50", "HGB", {"max_leaf_nodes": 7, "max_iter": 50, "min_samples_leaf": 50, "l2_regularization": 10.0}),
)


def tab_configs():
    """The six frozen P1 configurations followed by the tuning extension (tuned comparator only)."""
    import p1_core as Q
    base = {"LR": Q.LR_BASE, "RF": Q.RF_BASE, "HGB": Q.HGB_BASE}
    return list(Q.CONFIGS) + [(n, f, dict(base[f], **p)) for n, f, p in TAB_EXTRA]


class Bank:
    """Verified read access to stored units (new tuning units; frozen sequence units for the reference LOCO recipe)."""

    def __init__(self, ctx, cache=4000):
        self.ctx, self._c, self._cap = ctx, {}, cache
        self._have = {}

    def have(self, u):
        if u.uid not in self._have:
            m = self.ctx.store.meta("units", u.uid)
            want = self.ctx.identity(u)
            self._have[u.uid] = bool(m) and all(m.get(k) == v for k, v in want.items())
        return self._have[u.uid]

    def unit(self, u):
        if u.uid not in self._c:
            arrays, meta = self.ctx.store.load("units", u.uid, expect=self.ctx.identity(u))
            if arrays is None:
                raise DC.TuningError(f"UNIT_MISSING:{u.uid}")
            if len(self._c) >= self._cap:
                self._c.pop(next(iter(self._c)))
            self._c[u.uid] = (arrays, meta)
        return self._c[u.uid]

    def _slice(self, u, block, arr):
        reg = self.ctx.regimes[u.regime]
        arrays, meta = self.unit(u)
        ev_block = reg.block[np.isin(reg.block, list(u.E))]
        a = arrays[arr][:, ev_block == block]
        return meta["keys"], a

    def refresh(self):
        self._have = {}

    def failed(self, u):
        """True if the unit is absent and its failure marker shows the attempt limit was reached."""
        return (not self.have(u)) and fail_attempts(self.ctx, u) >= MAX_ATTEMPTS

    def reference_serves(self, family, cid, regime, E, b, t=0):
        """R3 level-2 reference-recipe unit available (both orientations) in the frozen sequence campaign."""
        if not (family in NEURAL and cid == "REF" and regime == "R3" and len(E) == 2):
            return False
        if getattr(self.ctx.env, "fabricated", False):
            return False
        import tuning_reference as SEQ
        o, v = sorted(E)
        return all((SEQ.ROOT / "units" / f"{SEQ.uid(family, a, SEQ.SOURCES[a].index(c), b, t)}.json").is_file()
                   for a, c in ((o, v), (v, o)))

    def stored_ref(self, family, cid, regime, E, b, t):
        """True if this level-2 reference unit is served by the frozen sequence campaign instead of a new unit."""
        return (family in NEURAL and cid == "REF" and regime == "R3" and len(E) == 2
                and not self.have(USpec(family, cid, regime, tuple(sorted(E)), b, t)))

    def has_pair(self, family, cid, regime, o, v, b, t=0):
        E = tuple(sorted((o, v)))
        return self.have(USpec(family, cid, regime, E, b, t)) or self.reference_serves(family, cid, regime, E, b, t)

    def pair(self, family, cid, regime, o, v, b, t=0, arr="probs"):
        """Level-2 model for outer block o and inner block v: (keys_val, val (n_key, n_v, 3), keys_tgt, tgt
        (n_key', n_o, 3)). New units: both blocks at every key. Frozen sequence unit (o, slot of v): validation block at
        every snapshot, outer block at E_max only."""
        E = tuple(sorted((o, v)))
        u = USpec(family, cid, regime, E, b, t)
        if not self.stored_ref(family, cid, regime, E, b, t):
            kv, val = self._slice(u, v, arr)
            kt, tgt = self._slice(u, o, arr)
            return kv, val, kt, tgt
        if arr not in ("probs", "logits"):
            raise DC.TuningError("stored reference units hold probs/logits only")
        import tuning_reference as SEQ
        a, _ = SEQ.unit(family, o, SEQ.SOURCES[o].index(v), b, t, "inner")
        sfx = "" if arr == "probs" else "_logits"
        return list(SEQ.SNAPSHOTS), a["heldout" + sfx], [int(SEQ.SNAPSHOTS[-1])], a["target_emax" + sfx][None]

    def outer(self, family, cid, regime, o, b, t=0, arr="probs"):
        return self._slice(USpec(family, cid, regime, (o,), b, t), o, arr)

    def tri(self, family, cid, regime, E3, block, b, t=0, arr="probs"):
        return self._slice(USpec(family, cid, regime, tuple(sorted(E3)), b, t), block, arr)
