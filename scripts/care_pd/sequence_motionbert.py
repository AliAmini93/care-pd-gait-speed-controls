"""MotionBERT: DSTformer backbone, action head and safe checkpoint loading.

Derived from MotionBERT (https://github.com/Walter0807/MotionBERT, commit 705d3a9), Copyright 2023 Active3DPose Authors,
licensed under the Apache License 2.0; see THIRD_PARTY_NOTICES.md and LICENSES/Apache-2.0.txt. Changes: rewritten as one
file, key-padding masks in temporal attention, masked temporal mean in the head, 64-frame windows, three classes.

The checkpoint is never distributed or downloaded. A user-supplied file is hash-checked first, loaded with
weights_only=True on the CPU, and must match every parameter name and shape.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from sequence_common import ASSET_SHA256, PreflightError, asset_path
from sequence_layers import DropPath, masked_attention, masked_mean

CFG = {"dim_in": 3, "dim_out": 3, "dim_feat": 512, "dim_rep": 512, "depth": 5, "num_heads": 8, "mlp_ratio": 2,
       "num_joints": 17, "maxlen": 243, "att_fuse": True}


def _trunc_normal_(t, std=0.02):
    with torch.no_grad():
        return nn.init.trunc_normal_(t, std=std, a=-2 * std, b=2 * std)


class MLP(nn.Module):
    def __init__(self, dim, hidden, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    """Spatial (over joints within a frame) or temporal (over frames per joint) multi-head self-attention."""

    def __init__(self, dim, num_heads, mode, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads, self.mode = num_heads, mode
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, seqlen, frame_mask=None):
        BF, J, C = x.shape
        H = self.num_heads
        qkv = self.qkv(x).reshape(BF, J, 3, H, C // H).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.mode == "spatial":
            out = masked_attention(q, k, v, None, None, self.scale, self.attn_drop)
            out = out.transpose(1, 2).reshape(BF, J, C)
        else:
            B = BF // seqlen
            d = C // H

            def tview(z):
                return z.reshape(B, seqlen, H, J, d).permute(0, 3, 2, 1, 4).reshape(B * J, H, seqlen, d)
            km = None
            if frame_mask is not None:
                km = frame_mask[:, None, :].expand(B, J, seqlen).reshape(B * J, seqlen)
            out = masked_attention(tview(q), tview(k), tview(v), km, None, self.scale, self.attn_drop)
            out = out.reshape(B, J, H, seqlen, d).permute(0, 3, 1, 2, 4).reshape(BF, J, C)
        return self.proj_drop(self.proj(out))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, st_mode, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.st_mode = st_mode
        self.norm1_s, self.norm1_t = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn_s = Attention(dim, num_heads, "spatial", attn_drop, drop)
        self.attn_t = Attention(dim, num_heads, "temporal", attn_drop, drop)
        self.drop_path = DropPath(drop_path)
        self.norm2_s, self.norm2_t = nn.LayerNorm(dim), nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp_s, self.mlp_t = MLP(dim, hidden, drop), MLP(dim, hidden, drop)

    def forward(self, x, seqlen, fm):
        def s(z):
            z = z + self.drop_path(self.attn_s(self.norm1_s(z), seqlen, fm))
            return z + self.drop_path(self.mlp_s(self.norm2_s(z)))

        def t(z):
            z = z + self.drop_path(self.attn_t(self.norm1_t(z), seqlen, fm))
            return z + self.drop_path(self.mlp_t(self.norm2_t(z)))
        return t(s(x)) if self.st_mode == "stage_st" else s(t(x))


class DSTformer(nn.Module):
    def __init__(self, dim_in=3, dim_out=3, dim_feat=512, dim_rep=512, depth=5, num_heads=8, mlp_ratio=2,
                 num_joints=17, maxlen=243, att_fuse=True, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0):
        super().__init__()
        self.dim_feat = dim_feat
        self.joints_embed = nn.Linear(dim_in, dim_feat)
        self.pos_drop = nn.Dropout(drop_rate)
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks_st = nn.ModuleList([Block(dim_feat, num_heads, mlp_ratio, "stage_st", drop_rate, attn_drop_rate,
                                              dpr[i]) for i in range(depth)])
        self.blocks_ts = nn.ModuleList([Block(dim_feat, num_heads, mlp_ratio, "stage_ts", drop_rate, attn_drop_rate,
                                              dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim_feat)
        self.pre_logits = nn.Sequential()
        self.pre_logits.add_module("fc", nn.Linear(dim_feat, dim_rep))
        self.pre_logits.add_module("act", nn.Tanh())
        self.head = nn.Linear(dim_rep, dim_out)
        self.temp_embed = nn.Parameter(torch.zeros(1, maxlen, 1, dim_feat))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
        _trunc_normal_(self.temp_embed)
        _trunc_normal_(self.pos_embed)
        self.apply(self._init)
        self.att_fuse = att_fuse
        self.ts_attn = nn.ModuleList([nn.Linear(dim_feat * 2, 2) for _ in range(depth)])
        for lin in self.ts_attn:
            nn.init.zeros_(lin.weight)
            nn.init.constant_(lin.bias, 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            _trunc_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, frame_mask=None, return_rep=True):
        """x (B, F, J, C_in); frame_mask (B, F) bool or None. Returns the (B, F, J, dim_rep) representation."""
        B, F, J, C = x.shape
        if frame_mask is not None:
            x = x * frame_mask[:, :, None, None].to(x.dtype)
        z = self.joints_embed(x.reshape(B * F, J, C)) + self.pos_embed
        z = z.reshape(B, F, J, -1) + self.temp_embed[:, :F]
        z = self.pos_drop(z.reshape(B * F, J, -1))
        fmk = frame_mask
        tok = None if fmk is None else fmk.reshape(B * F, 1, 1).to(z.dtype)
        for i, (bst, bts) in enumerate(zip(self.blocks_st, self.blocks_ts)):
            if tok is not None:
                z = z * tok
            xs, xt = bst(z, F, fmk), bts(z, F, fmk)
            a = self.ts_attn[i](torch.cat([xs, xt], dim=-1)).softmax(dim=-1)
            z = xs * a[..., 0:1] + xt * a[..., 1:2]
        z = self.pre_logits(self.norm(z)).reshape(B, F, J, -1)
        return z if return_rep else self.head(z)


class ActionHead(nn.Module):
    """dropout 0.5 -> masked mean over time -> concat 17 x 512 -> fc 2048 -> BN1d(momentum 0.1) -> ReLU -> fc 3."""

    def __init__(self, dim_rep=512, num_joints=17, hidden=2048, num_classes=3, dropout=0.5):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(dim_rep * num_joints, hidden)
        self.bn = nn.BatchNorm1d(hidden, momentum=0.1)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, rep, frame_mask):
        B, F, J, C = rep.shape
        rep = self.dropout(rep)
        if frame_mask is None:
            frame_mask = torch.ones(B, F, dtype=torch.bool, device=rep.device)
        feat = masked_mean(rep, frame_mask[:, :, None, None], dims=1)
        return self.fc2(self.relu(self.bn(self.fc1(feat.reshape(B, J * C)))))


class MotionBERTAction(nn.Module):
    def __init__(self, num_classes=3, dropout=0.5, **kw):
        super().__init__()
        cfg = {**CFG, **kw}
        self.backbone = DSTformer(**cfg)
        self.head = ActionHead(cfg["dim_rep"], cfg["num_joints"], 2048, num_classes, dropout)

    def forward(self, x, frame_mask=None):
        return self.head(self.backbone(x, frame_mask, return_rep=True), frame_mask)

    def param_groups(self, backbone_lr=1e-4, head_lr=1e-3):
        return [{"params": list(self.backbone.parameters()), "lr": backbone_lr},
                {"params": list(self.head.parameters()), "lr": head_lr}]


def safe_load_mb_release(model_backbone):
    """SHA-256 check, weights_only=True CPU load, 'model_pos', strip 'module.', strict load. Returns a receipt."""
    rec = {"weights_only": True, "map_location": "cpu", "allowlisting": "none", "strict": True}
    path = asset_path("MB_release/latest_epoch.bin")
    rec["checkpoint_sha256"] = ASSET_SHA256["MB_release/latest_epoch.bin"]
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "model_pos" not in ck:
        raise PreflightError("BLOCKED_SAFE_LOAD: no model_pos")
    rec["top_level_keys"] = sorted(str(k) for k in ck.keys())
    state = ck["model_pos"]
    stripped = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items()}
    rec["state_dict_keys_n"] = len(stripped)
    rec["module_prefix_stripped_n"] = sum(k.startswith("module.") for k in state)
    want_shapes = {k: tuple(v.shape) for k, v in model_backbone.state_dict().items()}
    got_shapes = {k: tuple(v.shape) for k, v in stripped.items()}
    rec["missing_n"] = len(set(want_shapes) - set(got_shapes))
    rec["unexpected_n"] = len(set(got_shapes) - set(want_shapes))
    rec["shape_mismatch_n"] = sum(want_shapes[k] != got_shapes[k] for k in set(want_shapes) & set(got_shapes))
    rec["dtypes"] = sorted({str(v.dtype) for v in stripped.values()})
    rec["nonfinite_tensors_n"] = int(sum((~torch.isfinite(v)).any().item() for v in stripped.values()
                                         if v.is_floating_point()))
    res = model_backbone.load_state_dict(stripped, strict=True)
    rec["load_state_dict_missing"] = len(res.missing_keys)
    rec["load_state_dict_unexpected"] = len(res.unexpected_keys)
    rec["n_params_loaded"] = int(sum(v.numel() for v in stripped.values()))
    ok = (rec["missing_n"] == 0 and rec["unexpected_n"] == 0 and rec["shape_mismatch_n"] == 0
          and rec["nonfinite_tensors_n"] == 0)
    rec["pass"] = bool(ok)
    del ck, state, stripped
    return rec
