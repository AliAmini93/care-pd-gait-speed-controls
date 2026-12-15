"""Parameterised trainer of the tuning analysis.

The REF configurations reproduce sequence_pipeline.train_network bit for bit; this equality is tested. Candidates
change only the fields that differ in their configuration. One adaptation: for MotionBERT a final batch that would hold
a single walk is merged into the previous batch, because its head uses batch normalisation.

Frozen-backbone MotionBERT (family M05aF): the pretrained backbone is applied once in evaluation mode, its masked
temporal mean is cached, and only a head is trained. No function here receives held-out labels.
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import sequence_kinematics as K
import sequence_pipeline as PL

E60 = tuple(range(6, 61, 6))
BASE_SEEDS = (20261201, 20261202, 20261203)

REF = {
    "M02": {"family": "M02", "id": "REF", "kind": "train", "e_max": 60, "snapshots": list(E60), "batch": 64,
            "window": 64, "opt": {"kind": "sgd", "lr": [0.1], "momentum": 0.9, "nesterov": True, "wd": 4e-4},
            "sched": {"kind": "warmup_step", "warmup": 5, "milestones": [32, 51], "gamma": 0.1},
            "loss": {"kind": "ce"}, "clip": None, "model": {}, "cw": "walk", "freeze": "none"},
    "M04": {"family": "M04", "id": "REF", "kind": "train", "e_max": 60, "snapshots": list(E60), "batch": 64,
            "window": 64, "opt": {"kind": "adamw", "lr": [1e-3], "wd": 0.1},
            "sched": {"kind": "warmup_cosine_iter", "warmup": 3, "lr_start": 1e-7, "lr_min": 1e-5},
            "loss": {"kind": "ls", "eps": 0.1}, "clip": 1.0, "model": {}, "cw": "walk", "freeze": "none"},
    "M05a": {"family": "M05a", "id": "REF", "kind": "train", "e_max": 60, "snapshots": list(E60), "batch": 32,
             "window": 64, "opt": {"kind": "adamw", "lr": [1e-4, 1e-3], "wd": 0.01},
             "sched": {"kind": "exp_epoch", "gamma": 0.99},
             "loss": {"kind": "ce"}, "clip": None, "model": {}, "cw": "walk", "freeze": "none"},
}


def derive(family, cid, **changes):
    """A candidate = REF with the listed top-level fields replaced (nested dicts are replaced whole)."""
    c = json.loads(json.dumps(REF[family]))
    c["id"] = cid
    for k, v in changes.items():
        if k not in c and k not in ("note",):
            raise KeyError(k)
        c[k] = json.loads(json.dumps(v))
    return c


def cfg_hash(cfg):
    body = {k: v for k, v in cfg.items() if k not in ("note", "tier")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def is_ref(cfg):
    return cfg.get("kind") == "train" and cfg_hash(cfg) == cfg_hash(REF[cfg["family"]])


def batch_bounds(n, bs, merge_singleton):
    spe = math.ceil(n / bs)
    b = [(it * bs, min((it + 1) * bs, n)) for it in range(spe)]
    if merge_singleton and len(b) > 1 and b[-1][1] - b[-1][0] == 1:
        b[-2] = (b[-2][0], b[-1][1])
        b.pop()
    return b


def class_weights(cfg, y):
    if cfg.get("cw", "walk") == "walk":
        return PL.walk_weights(y)
    if cfg["cw"] == "none":
        return np.ones(len(y), dtype=float)
    raise ValueError(cfg["cw"])


def m05a_frozen_params(model, mode):
    """Parameters frozen by `mode`: 'none' -> []; 'depth<k>' -> embeddings and the first k of 5 dual-stream depths."""
    if mode in (None, "none"):
        return []
    if not mode.startswith("depth"):
        raise ValueError(mode)
    k = int(mode[5:])
    bb = model.backbone
    mods = [bb.joints_embed, *bb.blocks_st[:k], *bb.blocks_ts[:k], *bb.ts_attn[:k]]
    return [bb.temp_embed, bb.pos_embed] + [p for m in mods for p in m.parameters()]


class ScheduleD:

    def __init__(self, cfg, model, steps_per_epoch):
        o, self.s = cfg["opt"], cfg["sched"]
        self.family, self.spe, self.e_max = cfg["family"], int(steps_per_epoch), int(cfg["e_max"])
        self.base = [float(x) for x in o["lr"]]
        frozen = m05a_frozen_params(model, cfg.get("freeze")) if self.family == "M05a" else []
        for p in frozen:
            p.requires_grad_(False)
        if self.family == "M05a":
            if len(self.base) != 2:
                raise ValueError("M05a needs (backbone, head) learning rates")
            if frozen:
                fid = {id(p) for p in frozen}
                groups = [{"params": [p for p in model.backbone.parameters() if id(p) not in fid], "lr": self.base[0]},
                          {"params": list(model.head.parameters()), "lr": self.base[1]}]
            else:
                groups = model.param_groups(*self.base)
            if o["kind"] != "adamw":
                raise ValueError("M05a optimiser")
            self.opt = torch.optim.AdamW(groups, weight_decay=o["wd"])
        elif o["kind"] == "sgd":
            self.opt = torch.optim.SGD(model.parameters(), lr=self.base[0], momentum=o["momentum"],
                                       nesterov=o["nesterov"], weight_decay=o["wd"])
        elif o["kind"] == "adamw":
            self.opt = torch.optim.AdamW(model.parameters(), lr=self.base[0], weight_decay=o["wd"])
        else:
            raise ValueError(o["kind"])
        self.n_frozen = len(frozen)

    def lr(self, epoch, it):
        s, k = self.s, self.s["kind"]
        if k == "warmup_step":
            W = s["warmup"]
            f = (epoch + 1) / W if epoch < W else s["gamma"] ** int(sum(epoch >= m for m in s["milestones"]))
            return [b * f for b in self.base]
        if k == "warmup_cosine_iter":
            i = epoch * self.spe + it
            W, I = s["warmup"] * self.spe, self.e_max * self.spe
            st, lo = s["lr_start"], s["lr_min"]
            if i < W:
                return [st + (b - st) * i / W for b in self.base]
            return [lo + 0.5 * (b - lo) * (1 + math.cos(math.pi * (i - W) / max(1, I - W))) for b in self.base]
        if k == "exp_epoch":
            return [b * s["gamma"] ** epoch for b in self.base]
        raise ValueError(k)

    def set(self, epoch, it):
        lrs = self.lr(epoch, it)
        for g, lr in zip(self.opt.param_groups, lrs):
            g["lr"] = lr
        return lrs


def loss_fn(cfg, logits, y, w):
    family, lo = cfg["family"], cfg["loss"]
    if lo == REF[family]["loss"]:
        return PL.weighted_loss(family, logits, y, w)
    if lo["kind"] == "ce":
        per = F.cross_entropy(logits, y, reduction="none")
    elif lo["kind"] == "ls":
        logp = F.log_softmax(logits, dim=1)
        per = (1.0 - lo["eps"]) * (-logp.gather(1, y[:, None])[:, 0]) + lo["eps"] * (-logp.mean(dim=1))
    else:
        raise ValueError(lo["kind"])
    return (w * per).sum() / w.sum()


def verify_m05a_entry_cfg(cfg, model, opt):
    """Training-entry verification for any M05a config: every backbone tensor equals the verified MB_release
    checkpoint; the optimiser covers every trainable parameter exactly once in (backbone, head) groups with the
    config's learning rates and weight decay; frozen parameters are outside the optimiser."""
    state, _, _ = PL.mb_release_state()
    cur = model.backbone.state_dict()
    n_equal = sum(1 for k in state if k in cur and torch.equal(cur[k].detach().to("cpu"), state[k]))
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    coverage = len(ids) == len(set(ids)) and set(ids) == trainable
    lr_ok = len(opt.param_groups) == 2 and all(
        math.isclose(g["lr"], b, rel_tol=0, abs_tol=1e-15) for g, b in zip(opt.param_groups, cfg["opt"]["lr"]))
    wd_ok = all(g.get("weight_decay") == cfg["opt"]["wd"] for g in opt.param_groups)
    rec = {"backbone_keys_match": set(cur) == set(state), "backbone_tensors_equal_checkpoint": int(n_equal),
           "n_backbone_tensors": len(state), "optimizer_covers_trainable_params_once": bool(coverage),
           "lr_backbone_head_as_config": bool(lr_ok), "weight_decay_as_config": bool(wd_ok),
           "n_trainable_tensors": len(trainable), "freeze": cfg.get("freeze", "none")}
    if not (rec["backbone_keys_match"] and n_equal == len(state) and coverage and lr_ok and wd_ok):
        raise PL.BlockedSafeLoad("BLOCKED_SAFE_LOAD: tuning training-entry verification failed")
    return rec


def window_input_L(family, stream, kin, start, L):
    if L == K.W:
        return PL.window_input(family, stream, kin, start)
    if PL.FAMILIES[family]["kind"] == "h36m":
        return K.h36m_window(kin.X3, kin.root, start, L)
    s, m = K.window_streams(kin.P, kin.root, start, L)
    return np.ascontiguousarray(s[stream].transpose(2, 0, 1)), m


def evaluate_L(model, family, stream, kins, device, L):
    if L == K.W:
        lo = []
        p = PL.evaluate(model, family, stream, kins, device, False, logits_out=lo)
        return p, lo[0]
    chunk = int(PL.EVAL_CHUNK[family])
    model.eval()
    items, owner = [], []
    for i, kin in enumerate(kins):
        for s in K.eval_starts(kin.K, L, L // 2):
            items.append((kin, s))
            owner.append(i)
    owner = np.array(owner)
    sums = np.zeros((len(kins), 3))
    with torch.no_grad():
        for a in range(0, len(items), chunk):
            part = items[a:a + chunk]
            x, m = PL.to_batch([window_input_L(family, stream, kin, s, L) for kin, s in part], device)
            lg = model(x, m).double().cpu().numpy()
            if lg.ndim != 2 or lg.shape[1] != 3:
                raise PL.FailedNonFinite("FAILED_SCORE_SHAPE: logits not (n, 3)")
            if not np.isfinite(lg).all():
                raise PL.FailedNonFinite("FAILED_NONFINITE: logits")
            np.add.at(sums, owner[a:a + chunk], lg)
    mean = sums / np.bincount(owner, minlength=len(kins))[:, None]
    return softmax_rows(mean), mean


def softmax_rows(mean):
    z = mean - mean.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_cfg(cfg, stream_index, train_kins, y_train, seed, eval_sets, device, n_epochs=None, eval_epochs=None,
              info=None, probe=None, trace=None):
    """Train one network of `cfg` for n_epochs (default e_max) of its e_max schedule.
    eval_sets: {name: kins}, evaluated at every epoch in eval_epochs (default: the config's snapshots).
    Returns {epoch: {name: (probs, logits)}}. Only the given training rows enter the fit."""
    if cfg.get("kind") != "train":
        raise ValueError("train_cfg needs a 'train' config")
    family = cfg["family"]
    stream = PL.FAMILIES[family]["streams"][stream_index]
    bs, L, e_max = int(cfg["batch"]), int(cfg["window"]), int(cfg["e_max"])
    n_epochs = e_max if n_epochs is None else int(n_epochs)
    if not 1 <= n_epochs <= e_max:
        raise ValueError("n_epochs outside the schedule")
    eval_epochs = set(cfg["snapshots"]) if eval_epochs is None else {int(e) for e in eval_epochs}
    t0 = time.time()
    rng = np.random.default_rng(seed)
    model, init = PL.make_initialized_model(family, seed, PL.Plan(model_kwargs=dict(cfg.get("model") or {})), device)
    n = len(train_kins)
    if n < 2:
        raise ValueError("training set too small")
    bounds = batch_bounds(n, bs, merge_singleton=(family == "M05a"))
    spe = len(bounds)
    sch = ScheduleD(cfg, model, spe)
    entry = None
    if init.get("mode") == "pretrained":
        entry = verify_m05a_entry_cfg(cfg, model, sch.opt)
        if is_ref(cfg):
            entry["sequence_entry"] = PL.verify_m05a_entry(model, sch.opt, 1.0)
    w_train = class_weights(cfg, y_train)
    yt = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=device)
    wt = torch.as_tensor(np.asarray(w_train, dtype=np.float32), device=device)
    clip = cfg.get("clip")
    out, loss_hist, conf_hist = {}, [], []
    first = True
    for epoch in range(n_epochs):
        model.train()
        perm = rng.permutation(n)
        starts = [K.crop_start(train_kins[i].K, rng, L) for i in perm]
        ep_loss, ep_w = 0.0, 0.0
        conf = np.zeros(9, dtype=np.int64)
        for it, (a, b) in enumerate(bounds):
            idx = perm[a:b]
            x, m = PL.to_batch([window_input_L(family, stream, train_kins[i], s, L)
                                for i, s in zip(idx, starts[a:b])], device)
            lrs = sch.set(epoch, it)
            if trace is not None:
                trace.append((epoch, it, tuple(lrs)))
            logits = model(x, m)
            loss = loss_fn(cfg, logits, yt[idx], wt[idx])
            if not torch.isfinite(loss):
                raise PL.FailedNonFinite("FAILED_NONFINITE: loss")
            sch.opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            if first and probe is not None:
                probe(model, sch.opt)
            first = False
            sch.opt.step()
            ep_loss += float(loss.detach()) * len(idx)
            ep_w += len(idx)
            conf += np.bincount((yt[idx] * 3 + logits.detach().argmax(dim=1)).cpu().numpy(), minlength=9)
        loss_hist.append(ep_loss / max(ep_w, 1))
        conf_hist.append(conf.reshape(3, 3))
        ep = epoch + 1
        if ep in eval_epochs:
            out[ep] = {name: evaluate_L(model, family, stream, kins, device, L) for name, kins in eval_sets.items()}
    if info is not None:
        info.update(init=init, entry_verification=entry, epochs=int(n_epochs), steps_per_epoch=int(spe),
                    batch=int(bs), n_train=int(n), seconds=round(time.time() - t0, 3),
                    loss_by_epoch=[float(v) for v in loss_hist],
                    train_mode_confusion_by_epoch=np.stack(conf_hist) if conf_hist else np.zeros((0, 3, 3)),
                    n_frozen_tensors=int(sch.n_frozen), lr_last=[float(v) for v in sch.lr(n_epochs - 1, spe - 1)])
    return out, model


FBP_REF = {"family": "M05a", "id": "FBP", "kind": "fbp", "e_max": 60, "snapshots": list(E60), "batch": 64,
           "window": 64, "opt": {"kind": "adamw", "lr": [1e-3], "wd": 0.01},
           "sched": {"kind": "exp_epoch", "gamma": 0.99}, "loss": {"kind": "ce"}, "dropout": 0.5, "hidden": 2048,
           "cw": "walk"}


def derive_fbp(cid, **changes):
    c = json.loads(json.dumps(FBP_REF))
    c["id"] = cid
    for k, v in changes.items():
        if k not in c and k != "note":
            raise KeyError(k)
        c[k] = json.loads(json.dumps(v))
    return c


def fbp_backbone(device):
    """Verified MB_release backbone in eval mode (no trainable use)."""
    from sequence_motionbert import CFG, DSTformer
    with torch.random.fork_rng(devices=[]):
        bb = DSTformer(**CFG)
    state, digest, rec = PL.mb_release_state()
    res = bb.load_state_dict(state, strict=True)
    if res.missing_keys or res.unexpected_keys:
        raise PL.BlockedSafeLoad("BLOCKED_SAFE_LOAD: FBP backbone")
    n_equal = sum(1 for k, v in bb.state_dict().items() if torch.equal(v, state[k]))
    if n_equal != len(state):
        raise PL.BlockedSafeLoad("BLOCKED_SAFE_LOAD: FBP backbone tensors")
    for p in bb.parameters():
        p.requires_grad_(False)
    return bb.to(device).eval(), {"mode": "pretrained_frozen", "checkpoint_sha256": rec.get("checkpoint_sha256"),
                                  "state_digest_prefix": digest[:16], "n_backbone_tensors": len(state),
                                  "backbone_tensors_equal_checkpoint": int(n_equal)}


def fbp_features(kins, device, L=64, chunk=32):
    bb, rec = fbp_backbone(device)
    from sequence_layers import masked_mean
    items, owner = [], []
    for i, kin in enumerate(kins):
        for s in K.eval_starts(kin.K, L, L // 2):
            items.append((kin, s))
            owner.append(i)
    feats = np.zeros((len(items), 17 * 512), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(items), chunk):
            part = items[a:a + chunk]
            x, m = PL.to_batch([K.h36m_window(kin.X3, kin.root, s, L) for kin, s in part], device)
            rep = bb(x, m, return_rep=True)
            pooled = masked_mean(rep, m[:, :, None, None], dims=1)
            f = pooled.reshape(pooled.shape[0], -1).float().cpu().numpy()
            if not np.isfinite(f).all():
                raise PL.FailedNonFinite("FAILED_NONFINITE: FBP features")
            feats[a:a + len(part)] = f
    del bb
    return feats, np.asarray(owner, dtype=np.int64), rec


class PooledHead(torch.nn.Module):
    """ActionHead layout on a pooled (17 x 512) representation: dropout -> fc 2048 -> BN1d -> ReLU -> fc 3.
    hidden = 0: linear probe (dropout -> fc 3)."""

    def __init__(self, dim_in=17 * 512, hidden=2048, num_classes=3, dropout=0.5):
        super().__init__()
        self.hidden = int(hidden)
        self.dropout = torch.nn.Dropout(dropout)
        if self.hidden:
            self.fc1 = torch.nn.Linear(dim_in, self.hidden)
            self.bn = torch.nn.BatchNorm1d(self.hidden, momentum=0.1)
            self.relu = torch.nn.ReLU()
            self.fc2 = torch.nn.Linear(self.hidden, num_classes)
        else:
            self.fc2 = torch.nn.Linear(dim_in, num_classes)

    def forward(self, x):
        x = self.dropout(x)
        if self.hidden:
            x = self.relu(self.bn(self.fc1(x)))
        return self.fc2(x)


def fbp_train(cfg, feats, owner, train_rows, y_train, seed, eval_rows, device, info=None):
    if cfg.get("kind") != "fbp":
        raise ValueError("fbp_train needs an 'fbp' config")
    t0 = time.time()
    train_rows, eval_rows = np.asarray(train_rows), np.asarray(eval_rows)
    order = np.argsort(owner, kind="stable")
    first = np.searchsorted(owner[order], np.arange(owner.max() + 1), side="left")
    count = np.bincount(owner, minlength=owner.max() + 1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    head = PooledHead(feats.shape[1], hidden=int(cfg.get("hidden", 2048)), dropout=float(cfg["dropout"])).to(device)
    o = cfg["opt"]
    opt = torch.optim.AdamW(head.parameters(), lr=float(o["lr"][0]), weight_decay=float(o["wd"]))
    n, bs, e_max = train_rows.size, int(cfg["batch"]), int(cfg["e_max"])
    bounds = batch_bounds(n, bs, merge_singleton=True)
    w = torch.as_tensor(np.asarray(class_weights(cfg, y_train), dtype=np.float32), device=device)
    yt = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=device)
    ev_idx = np.concatenate([order[first[r]:first[r] + count[r]] for r in eval_rows])
    ev_owner = np.concatenate([np.full(count[r], i) for i, r in enumerate(eval_rows)])
    ev_idx_t = torch.as_tensor(ev_idx, device=device)
    ev_count = count[eval_rows].astype(np.float64)
    s, base = cfg["sched"], float(o["lr"][0])
    out, loss_hist = {}, []
    snaps = set(cfg["snapshots"])
    for epoch in range(e_max):
        head.train()
        perm = rng.permutation(n)
        pick = np.array([order[first[train_rows[i]] + int(rng.integers(count[train_rows[i]]))] for i in perm])
        lr = base * s["gamma"] ** epoch if s["kind"] == "exp_epoch" else base
        for g in opt.param_groups:
            g["lr"] = lr
        ep_loss, ep_w = 0.0, 0.0
        for a, b in bounds:
            idx = torch.as_tensor(perm[a:b], device=device)
            x = feats[torch.as_tensor(pick[a:b], device=device)]
            logits = head(x)
            per = F.cross_entropy(logits, yt[idx], reduction="none")
            loss = (w[idx] * per).sum() / w[idx].sum()
            if not torch.isfinite(loss):
                raise PL.FailedNonFinite("FAILED_NONFINITE: loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach()) * (b - a)
            ep_w += b - a
        loss_hist.append(ep_loss / max(ep_w, 1))
        if epoch + 1 in snaps:
            head.eval()
            with torch.no_grad():
                lg = head(feats[ev_idx_t]).double().cpu().numpy()
            sums = np.zeros((eval_rows.size, 3))
            np.add.at(sums, ev_owner, lg)
            mean = sums / ev_count[:, None]
            if not np.isfinite(mean).all():
                raise PL.FailedNonFinite("FAILED_NONFINITE: logits")
            out[epoch + 1] = (softmax_rows(mean), mean)
    if info is not None:
        info.update(init={"family": "M05a", "mode": "pretrained_frozen_pooled"}, epochs=e_max,
                    steps_per_epoch=len(bounds), batch=bs, n_train=int(n), seconds=round(time.time() - t0, 3),
                    loss_by_epoch=[float(v) for v in loss_hist])
    return out
