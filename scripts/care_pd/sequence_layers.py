"""Masked building blocks of the MotionBERT model: stochastic depth, masked mean and masked attention.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DropPath(nn.Module):
    """Stochastic depth per sample (identity in eval)."""

    def __init__(self, p=0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.dim() - 1)
        r = x.new_empty(shape).bernoulli_(keep)
        return x * r / keep


def masked_mean(x, mask, dims):
    """Mean of x over `dims` using only positions where mask (broadcastable, bool) is True."""
    m = mask.to(x.dtype)
    num = (x * m).sum(dim=dims)
    den = m.expand_as(x).sum(dim=dims).clamp(min=1.0)
    return num / den


def masked_attention(q, k, v, key_mask=None, bias=None, scale=None, drop=None):
    """softmax(q k^T * scale + bias) v with -inf at masked keys; rows with no valid key output zeros.
    q, k, v: (B, H, N, d); key_mask: (B, N) bool or None; bias broadcastable to (B, H, N, N)."""
    s = scale if scale is not None else q.shape[-1] ** -0.5
    attn = (q * s) @ k.transpose(-2, -1)
    if bias is not None:
        attn = attn + bias
    if key_mask is not None:
        km = key_mask[:, None, None, :]
        attn = attn.masked_fill(~km, float("-inf"))
        any_valid = key_mask.any(dim=-1)[:, None, None, None]
        attn = torch.where(any_valid, attn, torch.zeros_like(attn))
        p = attn.softmax(dim=-1)
        p = torch.where(any_valid, p, torch.zeros_like(p))
    else:
        p = attn.softmax(dim=-1)
    if drop is not None:
        p = drop(p)
    return p @ v
