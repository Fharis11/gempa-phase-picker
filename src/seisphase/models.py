"""Arsitektur model picking fase (PyTorch).

PhaseNet1D      : U-Net 1D ala PhaseNet (Zhu & Beroza, 2019) — encoder-decoder + skip.
PhaseNetAttn    : U-Net 1D yang sama dengan blok Transformer di bottleneck, supaya
                  model bisa "melihat" konteks panjang (hubungan P dan S yang berjauhan).

Keduanya menerima panjang input berapa pun: input di-pad ke kelipatan stride^(level-1)
lalu output dipotong kembali. Output berupa LOGIT (B, 3, T) untuk kelas (P, S, Noise).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=7, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(cout),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(cout, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, cin, cout, stride, k, dropout):
        super().__init__()
        self.pool = nn.Sequential(
            nn.Conv1d(cin, cout, stride, stride=stride, bias=False),
            nn.BatchNorm1d(cout),
            nn.ReLU(inplace=True),
        )
        self.conv = ConvBlock(cout, cout, k, dropout)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, cin, cout, stride, k, dropout):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose1d(cin, cout, stride, stride=stride, bias=False),
            nn.BatchNorm1d(cout),
            nn.ReLU(inplace=True),
        )
        self.conv = ConvBlock(2 * cout, cout, k, dropout)

    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], dim=1))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block, ditulis manual agar mudah diekspor ke ONNX."""

    def __init__(self, dim, heads=4, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        assert dim % heads == 0, "dim harus habis dibagi heads"
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x: (B, T, D)
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                       # (B, H, T, d)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.heads)
        att = torch.softmax(att, dim=-1)
        h = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(h))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


def sinusoidal_pe(T: int, D: int, device, dtype):
    pos = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, D, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / D))
    pe = torch.zeros(T, D, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.to(dtype)


class AttnBottleneck(nn.Module):
    def __init__(self, dim, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, dropout=dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):  # (B, C, T)
        h = x.transpose(1, 2)
        h = h + sinusoidal_pe(h.shape[1], h.shape[2], h.device, h.dtype)
        for b in self.blocks:
            h = b(h)
        return x + self.norm(h).transpose(1, 2)


class PhaseNet1D(nn.Module):
    def __init__(self, in_ch=3, n_classes=3, filters=(8, 16, 32, 64, 128), kernel=7, stride=4,
                 dropout=0.1, bottleneck: nn.Module | None = None):
        super().__init__()
        self.stride = stride
        self.levels = len(filters)
        self.inc = ConvBlock(in_ch, filters[0], kernel, dropout)
        self.downs = nn.ModuleList(
            [Down(filters[i - 1], filters[i], stride, kernel, dropout) for i in range(1, self.levels)])
        self.bottleneck = bottleneck if bottleneck is not None else nn.Identity()
        self.ups = nn.ModuleList(
            [Up(filters[i], filters[i - 1], stride, kernel, dropout) for i in range(self.levels - 1, 0, -1)])
        self.out = nn.Conv1d(filters[0], n_classes, 1)

    def forward(self, x):
        L = x.shape[-1]
        m = self.stride ** (self.levels - 1)
        pad = (-L) % m
        if pad:
            x = F.pad(x, (0, pad))
        h = self.inc(x)
        skips = [h]
        for d in self.downs:
            h = d(h)
            skips.append(h)
        h = self.bottleneck(skips.pop())
        for u in self.ups:
            h = u(h, skips.pop())
        return self.out(h)[..., :L]


def build_model(cfg) -> nn.Module:
    if cfg.model == "phasenet":
        return PhaseNet1D(filters=tuple(cfg.filters), kernel=cfg.kernel, stride=cfg.stride,
                          dropout=cfg.dropout)
    if cfg.model == "phasenet_attn":
        bott = AttnBottleneck(cfg.filters[-1], layers=cfg.attn_layers, heads=cfg.attn_heads,
                              dropout=cfg.dropout)
        return PhaseNet1D(filters=tuple(cfg.filters), kernel=cfg.kernel, stride=cfg.stride,
                          dropout=cfg.dropout, bottleneck=bott)
    raise ValueError(f"model tidak dikenal: {cfg.model}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def phase_loss(logits, y, kind: str = "ce", class_weights=(1.0, 1.0, 1.0), gamma: float = 2.0):
    """Cross-entropy dengan target lunak (label Gaussian) per titik waktu."""
    logp = F.log_softmax(logits.float(), dim=1)
    w = torch.tensor(class_weights, device=logits.device, dtype=logp.dtype).view(1, -1, 1)
    if kind == "ce":
        return -(y * logp).sum(1).mean()
    if kind == "ce_weighted":
        return -(w * y * logp).sum(1).mean()
    if kind == "focal":
        p = logp.exp()
        return -(w * (1 - p) ** gamma * y * logp).sum(1).mean()
    raise ValueError(kind)
