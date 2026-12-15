"""Training, source-only selection and fusion of the sequence families M02, M04, M05a and M08.

Run seeds, one random 64-frame crop per training walk and epoch, shuffled walks with the last partial batch kept,
class-weighted losses, per-family optimisers and schedules over 60 epochs, snapshots every 6 epochs, and the mean of the
window logits per walk. The native model uses the snapshot chosen by the inner leave-one-source-cohort-out loop (ties:
earliest). Out-of-fold fusion features come from the two-source generators at the last epoch (MultiROCKET: alpha 1.0);
the fusion learner is fitted once on source rows and averaged over the three generator versions.

No function here takes held-out labels: training, selection and fusion receive source rows and held-out features.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

import p1_core as Q

import sequence_kinematics as K

SEEDS = (20261201, 20261202, 20261203)
SNAPSHOTS = (6, 12, 18, 24, 30, 36, 42, 48, 54, 60)
E_MAX = 60
TIE_EPS = 1e-12
LOCKED_DOWNSTREAM = {}
LR_SENSITIVITY = "LR_C1"

FAMILIES = {
    "M02": {"streams": ("J", "B", "JM", "BM"), "batch": 64, "kind": "graph"},
    "M04": {"streams": ("J", "B", "JM", "BM"), "batch": 64, "kind": "graph"},
    "M05a": {"streams": ("H36M",), "batch": 32, "kind": "h36m"},
}
EVAL_CHUNK = {"M02": 64, "M04": 64, "M05a": 32}
M05A_INIT_MODES = ("pretrained", "random_test_only")
M05A_LR = (1e-4, 1e-3)
M05A_WEIGHT_DECAY = 0.01


class FailedNonFinite(RuntimeError):
    pass


class BlockedSafeLoad(RuntimeError):
    pass


@dataclass
class Plan:
    seeds: tuple = SEEDS
    snapshots: tuple = SNAPSHOTS
    e_max: int = E_MAX
    streams: tuple | None = None
    batch: int | None = None
    locked: bool = True
    model_kwargs: dict = field(default_factory=dict)
    m05a_init: str = "pretrained"

    def is_locked_default(self):
        return (self.seeds == SEEDS and self.snapshots == SNAPSHOTS and self.e_max == E_MAX and self.streams is None
                and self.batch is None and not self.model_kwargs and self.locked and self.m05a_init == "pretrained")


def run_seed(base, outer, slot, stream):
    return int(base) + 100000 * int(outer) + 1000 * int(slot) + 10 * int(stream)


def set_downstream(selected):
    """Learner of the fusion stage per held-out cohort: the candidate that the caller's own P1 run selected for speed."""
    names = {c[0] for c in Q.CONFIGS}
    if sorted(selected) != [0, 1, 2, 3] or not set(selected.values()) <= names:
        raise ValueError("DOWNSTREAM_CONFIG")
    LOCKED_DOWNSTREAM.clear()
    LOCKED_DOWNSTREAM.update(selected)


def build_model(family, **kw):
    if family in ("M02", "M04"):
        from sequence_common import build_network
        return build_network(family, **kw)
    if family == "M05a":
        from sequence_motionbert import MotionBERTAction
        return MotionBERTAction(**kw)
    raise ValueError(family)


_MB_CACHE = {}


def _state_digest(state):
    """SHA-256 over sorted keys, dtypes, shapes and raw bytes of a CPU state dict (content identity, local only)."""
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().to("cpu").contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def mb_release_state():
    if "state" not in _MB_CACHE:
        from sequence_motionbert import CFG, DSTformer, safe_load_mb_release
        with torch.random.fork_rng(devices=[]):
            probe = DSTformer(**CFG)
        try:
            rec = safe_load_mb_release(probe)
        except Exception as e:
            raise BlockedSafeLoad(f"BLOCKED_SAFE_LOAD: {type(e).__name__}") from None
        if not rec.get("pass"):
            raise BlockedSafeLoad("BLOCKED_SAFE_LOAD: strict compatibility check failed")
        state = {k: v.detach().clone().to("cpu") for k, v in probe.state_dict().items()}
        if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
            raise BlockedSafeLoad("BLOCKED_SAFE_LOAD: non-finite checkpoint tensor")
        _MB_CACHE.update(state=state, digest=_state_digest(state), receipt=rec)
        del probe
    state, digest = _MB_CACHE["state"], _MB_CACHE["digest"]
    if _state_digest(state) != digest:
        raise BlockedSafeLoad("BLOCKED_SAFE_LOAD: cached checkpoint tensors were modified")
    return state, digest, _MB_CACHE["receipt"]


def load_pretrained_backbone(model):
    """Copy the verified MB_release tensors into model.backbone with load_state_dict(strict=True)."""
    state, digest, rec = mb_release_state()
    try:
        res = model.backbone.load_state_dict(state, strict=True)
    except Exception as e:
        raise BlockedSafeLoad(f"BLOCKED_SAFE_LOAD: strict load failed ({type(e).__name__})") from None
    if res.missing_keys or res.unexpected_keys:
        raise BlockedSafeLoad("BLOCKED_SAFE_LOAD: missing or unexpected keys")
    return {"family": "M05a", "mode": "pretrained", "checkpoint_sha256": rec.get("checkpoint_sha256"),
            "state_digest_prefix": digest[:16], "n_backbone_tensors": len(state)}


def make_initialized_model(family, seed, plan, device):
    """Shared production factory: seeded construction, then (M05a) the verified pretrained backbone, then device."""
    torch.manual_seed(seed)
    model = build_model(family, **plan.model_kwargs)
    init = {"family": family, "mode": "random_init_by_design"}
    if family == "M05a":
        mode = plan.m05a_init
        if mode == "pretrained":
            init = load_pretrained_backbone(model)
        elif mode == "random_test_only":
            if plan.locked:
                raise BlockedSafeLoad("BLOCKED_SAFE_LOAD: random-init test mode refused for a locked plan")
            init = {"family": "M05a", "mode": "random_test_only"}
        else:
            raise BlockedSafeLoad(f"BLOCKED_SAFE_LOAD: unknown init mode {mode!r}")
    return model.to(device), init


def verify_m05a_entry(model, opt, batch_scale=1.0):
    """At the training entry (after optimizer creation, before the first step): every backbone tensor equals the
    verified checkpoint, the optimizer covers every parameter exactly once in (backbone, head) groups with the locked
    learning rates and weight decay. Raises BlockedSafeLoad; returns aggregate counts only."""
    state, _, _ = mb_release_state()
    cur = model.backbone.state_dict()
    keys_ok = set(cur) == set(state)
    n_equal = sum(1 for k in state if k in cur and torch.equal(cur[k].detach().to("cpu"), state[k]))
    params = list(model.parameters())
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    coverage = len(ids) == len(set(ids)) and set(ids) == {id(p) for p in params}
    groups_ok = (len(opt.param_groups) == 2
                 and {id(p) for p in opt.param_groups[0]["params"]} == {id(p) for p in model.backbone.parameters()}
                 and {id(p) for p in opt.param_groups[1]["params"]} == {id(p) for p in model.head.parameters()})
    lr_ok = groups_ok and all(math.isclose(g["lr"], b * batch_scale, rel_tol=0, abs_tol=1e-15)
                              for g, b in zip(opt.param_groups, M05A_LR))
    wd_ok = all(g.get("weight_decay") == M05A_WEIGHT_DECAY for g in opt.param_groups)
    rec = {"backbone_keys_match": keys_ok, "backbone_tensors_equal_checkpoint": int(n_equal),
           "n_backbone_tensors": len(state), "optimizer_covers_all_params_once": coverage,
           "param_groups_backbone_head": groups_ok, "lr_backbone_head_locked": lr_ok, "weight_decay_locked": wd_ok}
    if not (keys_ok and n_equal == len(state) and coverage and groups_ok and lr_ok and wd_ok):
        raise BlockedSafeLoad("BLOCKED_SAFE_LOAD: training-entry verification failed " +
                              ",".join(k for k, v in rec.items() if v is False))
    return rec


def window_input(family, stream, kin, start):
    if FAMILIES[family]["kind"] == "h36m":
        x, m = K.h36m_window(kin.X3, kin.root, start)
        return x, m
    s, m = K.window_streams(kin.P, kin.root, start)
    return np.ascontiguousarray(s[stream].transpose(2, 0, 1)), m


def to_batch(items, device):
    x = torch.from_numpy(np.stack([a for a, _ in items])).to(device)
    m = torch.from_numpy(np.stack([b for _, b in items])).to(device)
    return x, m


def forward(model, family, x, m):
    return model(x, m)


class Schedule:
    def __init__(self, family, model, steps_per_epoch, e_max, batch_scale=1.0):
        self.family, self.spe, self.e_max = family, steps_per_epoch, e_max
        if family == "M02":
            self.base = [0.1 * batch_scale]
            self.opt = torch.optim.SGD(model.parameters(), lr=self.base[0], momentum=0.9, nesterov=True,
                                       weight_decay=4e-4)
        elif family == "M04":
            self.base = [1e-3 * batch_scale]
            self.opt = torch.optim.AdamW(model.parameters(), lr=self.base[0], weight_decay=0.1)
        elif family == "M05a":
            self.base = [M05A_LR[0] * batch_scale, M05A_LR[1] * batch_scale]
            self.opt = torch.optim.AdamW(model.param_groups(*self.base), weight_decay=M05A_WEIGHT_DECAY)
        else:
            raise ValueError(family)

    def lr(self, epoch, it):
        """LR for 0-based epoch and 0-based iteration within the epoch (per group)."""
        if self.family == "M02":
            f = (epoch + 1) / 5 if epoch < 5 else 0.1 ** int((epoch >= 32) + (epoch >= 51))
            return [b * f for b in self.base]
        if self.family == "M04":
            i = epoch * self.spe + it
            W, I = 3 * self.spe, self.e_max * self.spe
            b = self.base[0]
            if i < W:
                return [1e-7 + (b - 1e-7) * i / W]
            return [1e-5 + 0.5 * (b - 1e-5) * (1 + math.cos(math.pi * (i - W) / max(1, I - W)))]
        return [b * 0.99 ** epoch for b in self.base]

    def set(self, epoch, it):
        lrs = self.lr(epoch, it)
        for g, lr in zip(self.opt.param_groups, lrs):
            g["lr"] = lr
        return lrs


def weighted_loss(family, logits, y, w):
    if family == "M04":
        logp = F.log_softmax(logits, dim=1)
        nll = -logp.gather(1, y[:, None])[:, 0]
        smooth = -logp.mean(dim=1)
        per = 0.9 * nll + 0.1 * smooth
    else:
        per = F.cross_entropy(logits, y, reduction="none")
    return (w * per).sum() / w.sum()


def evaluate(model, family, stream, kins, device, central=False, chunk=None, logits_out=None):
    """Walk probabilities (n, 3) float64: mean of the walk's window logits, then softmax. Windows are evaluated in
    walk order, `chunk` windows per forward pass (default: the locked EVAL_CHUNK of the family). If `logits_out` is
    a list, the (n, 3) float64 walk-mean logits are appended to it."""
    chunk = int(chunk or EVAL_CHUNK[family])
    model.eval()
    items, owner = [], []
    for i, kin in enumerate(kins):
        starts = [K.central_start(kin.K)] if central else K.eval_starts(kin.K)
        for s in starts:
            items.append((kin, s))
            owner.append(i)
    owner = np.array(owner)
    sums = np.zeros((len(kins), 3))
    with torch.no_grad():
        for a in range(0, len(items), chunk):
            part = items[a:a + chunk]
            x, m = to_batch([window_input(family, stream, kin, s) for kin, s in part], device)
            lg = forward(model, family, x, m).double().cpu().numpy()
            if lg.ndim != 2 or lg.shape[1] != 3:
                raise FailedNonFinite("FAILED_SCORE_SHAPE: logits not (n, 3)")
            if not np.isfinite(lg).all():
                raise FailedNonFinite("FAILED_NONFINITE: logits")
            np.add.at(sums, owner[a:a + chunk], lg)
    mean = sums / np.bincount(owner, minlength=len(kins))[:, None]
    if logits_out is not None:
        logits_out.append(mean.copy())
    z = mean - mean.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_network(family, stream_index, train_kins, y_train, w_train, seed, n_epochs, eval_plan, device,
                  plan=None, batch_scale=1.0, trace=None, info=None, probe=None):
    """Train one network for n_epochs of the E_max schedule. eval_plan: {name: (kins, set_of_epochs, central)}.
    Returns ({epoch: {name: probs}}, model). Only the run's own training rows enter (generator independence).
    `info` (dict) receives aggregate run facts (init receipt, timing, losses, walk-mean logits per evaluation);
    `probe(model, optimizer)` is a test hook called once immediately before the first optimizer step."""
    plan = plan or Plan()
    fam = FAMILIES[family]
    streams = plan.streams or fam["streams"]
    stream = streams[stream_index]
    bs = plan.batch or fam["batch"]
    t0 = time.time()
    rng = np.random.default_rng(seed)
    model, init = make_initialized_model(family, seed, plan, device)
    n = len(train_kins)
    spe = math.ceil(n / bs)
    sch = Schedule(family, model, spe, plan.e_max, batch_scale)
    entry = verify_m05a_entry(model, sch.opt, batch_scale) if init.get("mode") == "pretrained" else None
    yt = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=device)
    wt = torch.as_tensor(np.asarray(w_train, dtype=np.float32), device=device)
    out, eval_logits, loss_hist = {}, {}, []
    first = True
    for epoch in range(n_epochs):
        model.train()
        perm = rng.permutation(n)
        starts = [K.crop_start(train_kins[i].K, rng) for i in perm]
        ep_loss, ep_w = 0.0, 0.0
        for it in range(spe):
            idx = perm[it * bs:(it + 1) * bs]
            st = starts[it * bs:(it + 1) * bs]
            x, m = to_batch([window_input(family, stream, train_kins[i], s) for i, s in zip(idx, st)], device)
            lrs = sch.set(epoch, it)
            if trace is not None:
                trace.append((epoch, it, tuple(lrs)))
            logits = forward(model, family, x, m)
            loss = weighted_loss(family, logits, yt[idx], wt[idx])
            if not torch.isfinite(loss):
                raise FailedNonFinite("FAILED_NONFINITE: loss")
            sch.opt.zero_grad(set_to_none=True)
            loss.backward()
            if family == "M04":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if first and probe is not None:
                probe(model, sch.opt)
            first = False
            sch.opt.step()
            ep_loss += float(loss.detach()) * len(idx)
            ep_w += len(idx)
        loss_hist.append(ep_loss / max(ep_w, 1))
        ep = epoch + 1
        for name, (kins, epochs, central) in eval_plan.items():
            if ep in epochs:
                lo = []
                out.setdefault(ep, {})[name] = evaluate(model, family, stream, kins, device, central, logits_out=lo)
                eval_logits.setdefault(ep, {})[name] = lo[0]
    if info is not None:
        info.update(init=init, entry_verification=entry, epochs=int(n_epochs), steps_per_epoch=int(spe),
                    batch=int(bs), n_train=int(n), seconds=round(time.time() - t0, 3),
                    loss_first_epoch=loss_hist[0] if loss_hist else None,
                    loss_last_epoch=loss_hist[-1] if loss_hist else None, eval_logits=eval_logits)
    return out, model


def _select_ordered(mean_scores, ordered):
    """p1_core.select_config semantics: scan in order; a candidate replaces the incumbent only if it is better by
    more than TIE_EPS (so ties within 1e-12 keep the earlier candidate)."""
    best = None
    for c in ordered:
        if best is None or mean_scores[c] > mean_scores[best] + TIE_EPS:
            best = c
    return best


def select_snapshot(mean_scores, snapshots):
    """Snapshots in increasing epoch order: earliest wins ties."""
    return _select_ordered(mean_scores, list(snapshots))


def select_alpha(mean_scores, alphas):
    """Alphas in the order logspace(3, -3, 10) (largest first): ties go to the larger alpha."""
    return _select_ordered(mean_scores, list(alphas))


def ensemble(prob_list):
    return np.mean(np.stack(prob_list), axis=0)


def fusion_features(p):
    return np.log(np.clip(p, 1e-12, None))


def generator_member(family, outer, slot, base, stream_index, train_kins, y_train, heldout_kins, target_kins, device,
                     plan=None, trace=None, info=None):
    """One (seed, stream) network of the two-source generator E_-v: trained on its own two cohorts for E_max epochs;
    held-out source probabilities at every snapshot and target probabilities at E_max."""
    plan = plan or Plan()
    w = walk_weights(y_train)
    rs = run_seed(base, outer, slot, stream_index)
    ev = {"heldout": (heldout_kins, set(plan.snapshots), False), "target": (target_kins, {plan.e_max}, False)}
    snap, _ = train_network(family, stream_index, train_kins, y_train, w, rs, plan.e_max, ev, device, plan,
                            trace=trace, info=info)
    return {"heldout": {e: snap[e]["heldout"] for e in plan.snapshots}, "target_emax": snap[plan.e_max]["target"]}


def refit_member(family, outer, base, stream_index, src_kins, y_src, target_kins, e_star, device, plan=None,
                 info=None):
    """One (seed, stream) native three-source refit, trained e_star epochs of the E_max schedule; target
    probabilities (all windows and the single central window) at e_star."""
    plan = plan or Plan()
    w = walk_weights(y_src)
    rs = run_seed(base, outer, 3, stream_index)
    ev = {"target": (target_kins, {e_star}, False), "central": (target_kins, {e_star}, True)}
    snap, _ = train_network(family, stream_index, src_kins, y_src, w, rs, e_star, ev, device, plan, info=info)
    return {"target": snap[e_star]["target"], "central": snap[e_star]["central"]}


def train_generator(family, outer, slot, train_kins, y_train, heldout_kins, target_kins, device, plan=None,
                    trace=None, progress=None):
    """Two-source generator E_-v (all seeds and streams): a function of its own training rows' kinematics and
    labels and fixed constants only. Returns seed-and-stream ensembles: heldout probabilities at every snapshot
    (native selection), heldout and target probabilities at E_max (fixed generator regime)."""
    plan = plan or Plan()
    streams = plan.streams or FAMILIES[family]["streams"]
    members = []
    for b in plan.seeds:
        for si in range(len(streams)):
            members.append(generator_member(family, outer, slot, b, si, train_kins, y_train, heldout_kins,
                                            target_kins, device, plan, trace=trace))
            if progress:
                progress(family, outer, slot, b, si)
    return ensemble_generator(members, plan.snapshots)


def ensemble_generator(members, snapshots):
    """Members in (seed, stream) order -> seed-and-stream ensembles (the order fixes float summation)."""
    return {"heldout": {e: ensemble([m["heldout"][e] for m in members]) for e in snapshots},
            "target_emax": ensemble([m["target_emax"] for m in members])}


def select_native_snapshot(gens, y_heldout, snapshots):
    """gens[slot]['heldout'][e]; y_heldout[slot] = source labels of the slot's held-out cohort. Mean inner macro-F1
    over the 3 slots per snapshot, argmax with earliest-epoch ties."""
    inner = {s: {e: Q.walk_macro_f1(y_heldout[s], gens[s]["heldout"][e].argmax(1)) for e in snapshots}
             for s in range(3)}
    mean_scores = {e: float(np.mean([inner[s][e] for s in range(3)])) for e in snapshots}
    return mean_scores, select_snapshot(mean_scores, snapshots)


def assemble_neural_fold(family, outer, cohort_of_row, y_src_all, S_feat, gens, refits, e_star, mean_scores, plan=None):
    """Native, central, xfit and fused target predictions of one outer fold from the generators (per slot) and the
    refit members (in (seed, stream) order)."""
    plan = plan or Plan()
    sources = [c for c in range(4) if c != outer]
    tgt = np.flatnonzero(cohort_of_row == outer)
    oof = {v: gens[slot]["heldout"][plan.e_max] for slot, v in enumerate(sources)}
    gen_target = {slot: gens[slot]["target_emax"] for slot in range(3)}
    fused, fused_lr = fuse(outer, cohort_of_row, y_src_all, walk_weights, S_feat, oof, gen_target, neural=True)
    return {"target_rows": tgt, "native": ensemble([r["target"] for r in refits]),
            "central": ensemble([r["central"] for r in refits]),
            "xfit": ensemble([gen_target[s] for s in range(3)]), "fused": fused, "fused_LR": fused_lr,
            "e_star": e_star, "inner_mean_scores": mean_scores, "oof": oof, "gen_target": gen_target}


def fold_rows(cohort_of_row, outer, slot=None):
    """(train, heldout, target) row indices of an inner slot, or (sources, None, target) for the refit."""
    sources = [c for c in range(4) if c != outer]
    tgt = np.flatnonzero(cohort_of_row == outer)
    if slot is None:
        return np.flatnonzero(np.isin(cohort_of_row, sources)), None, tgt
    v = sources[slot]
    tr = np.flatnonzero(np.isin(cohort_of_row, [c for c in sources if c != v]))
    return tr, np.flatnonzero(cohort_of_row == v), tgt


def neural_outer_fold(family, outer, cohort_of_row, kins, y_src_all, S_feat, device, plan=None, progress=None):
    """One outer fold of a neural family. cohort_of_row: (n,) cohort index; y_src_all: labels with every target row
    set to -1 by the caller (never read); S_feat: (n, d) parity-gated S features.
    Returns target-row predictions (native, central, xfit, fused, fused_LR) plus source-only selection data."""
    plan = plan or Plan()
    streams = plan.streams or FAMILIES[family]["streams"]
    gens, y_ho = {}, {}
    tgt = None
    for slot in range(3):
        tr, ho, tgt = fold_rows(cohort_of_row, outer, slot)
        ytr = y_src_all[tr]
        if (ytr < 0).any():
            raise RuntimeError("target row in a training set")
        gens[slot] = train_generator(family, outer, slot, [kins[i] for i in tr], ytr, [kins[i] for i in ho],
                                     [kins[i] for i in tgt], device, plan, progress=progress)
        y_ho[slot] = y_src_all[ho]
    mean_scores, e_star = select_native_snapshot(gens, y_ho, plan.snapshots)
    src, _, tgt = fold_rows(cohort_of_row, outer)
    ysrc = y_src_all[src]
    tgt_kins = [kins[i] for i in tgt]
    refits = []
    for b in plan.seeds:
        for si in range(len(streams)):
            refits.append(refit_member(family, outer, b, si, [kins[i] for i in src], ysrc, tgt_kins, e_star, device,
                                       plan))
            if progress:
                progress(family, outer, 3, b, si)
    return assemble_neural_fold(family, outer, cohort_of_row, y_src_all, S_feat, gens, refits, e_star, mean_scores,
                                plan)


def fuse(outer, cohort_of_row, y_src_all, w_fn, S_feat, oof, gen_target, neural=True):
    """Config-locked S + E_i: stacker fitted once on all source OOF rows; target = mean over the 3 generator
    versions. Neural f = log(clip(p)); MultiROCKET f = raw decision scores (neural=False)."""
    sources = [c for c in range(4) if c != outer]
    src = np.flatnonzero(np.isin(cohort_of_row, sources))
    tgt = np.flatnonzero(cohort_of_row == outer)
    f_src = np.zeros((cohort_of_row.size, 3))
    for v in sources:
        rows = np.flatnonzero(cohort_of_row == v)
        f_src[rows] = fusion_features(oof[v]) if neural else oof[v]
    X_src = np.column_stack([S_feat[src], f_src[src]])
    y_src = y_src_all[src]
    w_src = w_fn(y_src, src)
    conf = {c[0]: c for c in Q.CONFIGS}
    X_t = np.vstack([np.column_stack([S_feat[tgt], fusion_features(gen_target[s]) if neural else gen_target[s]])
                     for s in range(3)])
    out = []
    for name in (LOCKED_DOWNSTREAM[outer], LR_SENSITIVITY):
        warned = [0]
        p = Q.fit_predict_proba(conf[name], X_src, y_src, w_src, X_t, warned)
        out.append(p.reshape(3, tgt.size, 3).mean(axis=0))
    return out[0], out[1]


def multirocket_generator(outer, slot, seed, L, train_windows, y_train, eval_windows):
    """Two-source M08 generator: transform fitted on its own training walks (walk-balanced biases), scaler and ridge
    on its own training walk rows. Returns raw decision scores per alpha (grid + alpha_fusion) for each evaluation
    set, plus the fitted transform (used by the tests)."""
    from sequence_multirocket import ALPHA_FUSION, ALPHA_GRID, MultiRocketTransform, ridge_fit_scores
    tf = MultiRocketTransform(seed, L).fit(train_windows, run_seed(seed, outer, slot, 0))
    Xtr = tf.walk_rows(train_windows)
    Xev = [tf.walk_rows(w) for w in eval_windows]
    res = ridge_fit_scores(Xtr, y_train, walk_weights(y_train), Xev, [*ALPHA_GRID, ALPHA_FUSION])
    return res, tf


def multirocket_outer_fold(outer, cohort_of_row, walk_windows, y_src_all, S_feat, seed, L, progress=None):
    """One outer fold of M08 at one setting (transform seed, L). walk_windows: per row (n_w, 69, L) arrays;
    y_src_all has every target row set to -1 by the caller (never read)."""
    from sequence_multirocket import ALPHA_FUSION, ALPHA_GRID, MultiRocketTransform, pseudo_proba, ridge_fit_scores
    w_fn = walk_weights
    sources = [c for c in range(4) if c != outer]
    tgt = np.flatnonzero(cohort_of_row == outer)
    scores, oof, gen_target = {}, {}, {}
    n_ridge = 0
    for slot, v in enumerate(sources):
        tr = np.flatnonzero(np.isin(cohort_of_row, [c for c in sources if c != v]))
        ho = np.flatnonzero(cohort_of_row == v)
        ytr = y_src_all[tr]
        if (ytr < 0).any():
            raise RuntimeError("target row in a training set")
        res, _ = multirocket_generator(outer, slot, seed, L, [walk_windows[i] for i in tr], ytr,
                                       [[walk_windows[i] for i in ho], [walk_windows[i] for i in tgt]])
        n_ridge += len(ALPHA_GRID) + 1
        yho = y_src_all[ho]
        scores[slot] = {float(a): Q.walk_macro_f1(yho, res[float(a)][0].argmax(1)) for a in ALPHA_GRID}
        oof[v] = res[ALPHA_FUSION][0]
        gen_target[slot] = res[ALPHA_FUSION][1]
        if progress:
            progress("M08", outer, slot, seed, L)
    mean_scores = {float(a): float(np.mean([scores[s][float(a)] for s in range(3)])) for a in ALPHA_GRID}
    a_star = select_alpha(mean_scores, [float(a) for a in ALPHA_GRID])
    src = np.flatnonzero(np.isin(cohort_of_row, sources))
    ysrc = y_src_all[src]
    tf = MultiRocketTransform(seed, L).fit([walk_windows[i] for i in src], run_seed(seed, outer, 3, 0))
    Xs, Xt = tf.walk_rows([walk_windows[i] for i in src]), tf.walk_rows([walk_windows[i] for i in tgt])
    raw = ridge_fit_scores(Xs, ysrc, w_fn(ysrc), [Xt], [a_star])[a_star][0]
    n_ridge += 1
    xfit = np.mean([pseudo_proba(gen_target[s]) for s in range(3)], axis=0)
    fused, fused_lr = fuse(outer, cohort_of_row, y_src_all, w_fn, S_feat, oof, gen_target, neural=False)
    return {"target_rows": tgt, "native_raw": raw, "native_hard": raw.argmax(1), "native_pseudo": pseudo_proba(raw),
            "xfit": xfit, "fused": fused, "fused_LR": fused_lr, "alpha_star": a_star,
            "inner_mean_scores": mean_scores, "n_ridge_fits": n_ridge, "n_transform_fits": 4,
            "oof": oof, "gen_target": gen_target}


def walk_weights(y, rows=None):
    """p1_core.train_weights(y, subject, 'walk') (= sklearn 'balanced'); the walk scheme never reads subjects."""
    return Q.train_weights(np.asarray(y), np.zeros(len(y)), "walk")
