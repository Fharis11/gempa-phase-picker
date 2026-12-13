"""Pembuatan satu contoh latih: potong jendela, augmentasi, normalisasi, dan label.

Semua fungsi di sini murni NumPy supaya bisa diuji tanpa GPU/PyTorch.
"""
from __future__ import annotations

import numpy as np

from .config import AugConfig


def is_finite(v) -> bool:
    return v is not None and np.isfinite(v)


def normalize(x: np.ndarray, mode: str = "std", eps: float = 1e-8) -> np.ndarray:
    """Demean per kanal, lalu bagi dengan std/puncak GLOBAL (semua kanal sekaligus).

    Skala global mempertahankan perbandingan amplitudo antar kanal (P kuat di Z,
    S kuat di horizontal), yang merupakan petunjuk berguna bagi model.
    """
    x = x - x.mean(axis=-1, keepdims=True)
    if mode == "std":
        s = x.std()
    elif mode == "peak":
        s = np.abs(x).max()
    else:
        raise ValueError(mode)
    return (x / (s + eps)).astype(np.float32)


def normalize_per_channel(x: np.ndarray, mode: str = "peak", eps: float = 1e-8) -> np.ndarray:
    """Normalisasi per kanal (dipakai untuk model pretrained SeisBench)."""
    x = x - x.mean(axis=-1, keepdims=True)
    if mode == "std":
        s = x.std(axis=-1, keepdims=True)
    else:
        s = np.abs(x).max(axis=-1, keepdims=True)
    return (x / (s + eps)).astype(np.float32)


def gaussian_label(window: int, idx, sigma: float) -> np.ndarray:
    y = np.zeros(window, dtype=np.float32)
    if not is_finite(idx) or idx < 0 or idx >= window:
        return y
    t = np.arange(window, dtype=np.float32)
    return np.exp(-0.5 * ((t - idx) / sigma) ** 2).astype(np.float32)


def make_labels(window: int, p_win, s_win, sigma: float) -> np.ndarray:
    """Label 3 kanal (P, S, Noise). Noise = 1 - P - S (dipotong ke [0, 1])."""
    yp = gaussian_label(window, p_win, sigma)
    ys = gaussian_label(window, s_win, sigma)
    yn = np.clip(1.0 - yp - ys, 0.0, 1.0)
    return np.stack([yp, ys, yn]).astype(np.float32)


def _window_with_pad(wave: np.ndarray, start: int, window: int, pad_std: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray:
    """Ambil wave[:, start:start+window]; bagian di luar trace diisi derau Gaussian."""
    C, L = wave.shape
    out = rng.standard_normal((C, window)).astype(np.float32) * pad_std[:, None]
    a, b = max(start, 0), min(start + window, L)
    if b > a:
        out[:, a - start:b - start] = wave[:, a:b]
    return out


def choose_start(L: int, window: int, p, rng: np.random.Generator, margin: int,
                 allow_pad: bool) -> int:
    """Pilih awal jendela. Tanpa padding: P jatuh di [margin, window-margin] bila mungkin."""
    if not is_finite(p):
        return int(rng.integers(0, max(L - window, 0) + 1))
    p = int(p)
    if allow_pad:
        pos = int(rng.integers(margin, window - margin))
        return p - pos
    lo = max(p - (window - margin), 0)
    hi = min(p - margin, L - window)
    if hi >= lo:
        return int(rng.integers(lo, hi + 1))
    return int(np.clip(p - margin, 0, max(L - window, 0)))


class NoisePool:
    """Sumber potongan derau nyata untuk augmentasi 'tambah derau'."""

    def __init__(self, waves, indices, window: int):
        self.waves = waves
        self.indices = np.asarray(indices)
        self.window = window

    def __call__(self, rng: np.random.Generator) -> np.ndarray:
        i = int(self.indices[rng.integers(len(self.indices))])
        w = np.asarray(self.waves[i], dtype=np.float32)
        st = int(rng.integers(0, w.shape[1] - self.window + 1))
        return normalize(w[:, st:st + self.window])


def _place_gap(x, p_win, s_win, rng, gap_len, guard=100):
    W = x.shape[1]
    for _ in range(10):
        g = int(rng.integers(gap_len[0], gap_len[1] + 1))
        a = int(rng.integers(0, max(W - g, 1)))
        b = a + g
        ok = True
        for ph in (p_win, s_win):
            if is_finite(ph) and (a - guard) <= ph <= (b + guard):
                ok = False
        if ok:
            x[:, a:b] = 0.0
            return x
    return x


def make_example(wave: np.ndarray, p, s, rng: np.random.Generator, window: int = 3001,
                 sigma: float = 20.0, train: bool = True, aug: AugConfig | None = None,
                 noise_pool: NoisePool | None = None, norm: str = "std"):
    """Buat (x, y, p_win, s_win) dari satu trace.

    wave : (3, L) ZNE.  p, s : indeks sampel kedatangan (NaN untuk noise / tidak ada).
    Mengembalikan x (3, W) float32, y (3, W) float32, serta posisi P/S di jendela (NaN
    jika di luar jendela).
    """
    aug = aug or AugConfig()
    wave = np.asarray(wave, dtype=np.float32)
    C, L = wave.shape
    if L < window:
        wave = np.pad(wave, ((0, 0), (0, window - L)))
        L = window
    allow_pad = train and is_finite(p) and rng.random() < aug.p_shift_pad
    start = choose_start(L, window, p, rng, aug.margin, allow_pad)

    if allow_pad:
        pre_end = max(int(p) - 20, 50)
        pad_std = wave[:, :pre_end].std(axis=1) + 1e-8
        x = _window_with_pad(wave, start, window, pad_std, rng)
    else:
        start = int(np.clip(start, 0, L - window))
        x = wave[:, start:start + window].copy()

    p_win = (p - start) if is_finite(p) else np.nan
    s_win = (s - start) if is_finite(s) else np.nan
    if is_finite(p_win) and not (0 <= p_win < window):
        p_win = np.nan
    if is_finite(s_win) and not (0 <= s_win < window):
        s_win = np.nan

    x = normalize(x, norm)
    if train:
        is_eq = is_finite(p)
        if is_eq and rng.random() < aug.p_add_noise:
            k = rng.uniform(*aug.noise_scale)
            n = noise_pool(rng) if noise_pool is not None else rng.standard_normal(x.shape).astype(np.float32)
            x = normalize(x + k * n, norm)
        if rng.random() < aug.p_gap:
            x = _place_gap(x, p_win, s_win, rng, aug.gap_len)
        if rng.random() < aug.p_channel_drop:
            n_drop = int(rng.integers(1, 3))
            ch = rng.choice(C, n_drop, replace=False)
            x[ch] = 0.0
        if rng.random() < aug.p_flip:
            x = -x
        x = normalize(x, norm)

    y = make_labels(window, p_win, s_win, sigma)
    return x.astype(np.float32), y, float(p_win), float(s_win)
