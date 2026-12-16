"""Inferensi pada sinyal kontinu (panjang bebas) dengan jendela geser.

`predict_fn` menerima array (B, 3, W) yang SUDAH dinormalisasi dan mengembalikan
probabilitas (B, 3, W) dengan urutan kanal (P, S, N). Dengan begitu modul ini bisa
dipakai untuk model PyTorch, ONNX, maupun model palsu saat pengujian.
"""
from __future__ import annotations

import numpy as np

from .examples import normalize
from .metrics import extract_picks


def window_starts(L: int, window: int, stride: int) -> np.ndarray:
    if L <= window:
        return np.array([0])
    starts = list(range(0, L - window + 1, stride))
    if starts[-1] != L - window:
        starts.append(L - window)
    return np.asarray(starts)


def taper_weights(window: int, frac: float = 0.1, floor: float = 1e-3) -> np.ndarray:
    """Bobot cosinus: tepi jendela (prediksi kurang andal) diberi bobot kecil."""
    w = np.ones(window)
    n = max(int(frac * window), 1)
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    w[:n] = ramp
    w[-n:] = ramp[::-1]
    return np.maximum(w, floor)


def sliding_predict(x: np.ndarray, predict_fn, window: int = 3001, stride: int = 1500,
                    batch_size: int = 64, norm: str = "std", merge: str = "taper") -> np.ndarray:
    """x (3, L) -> probabilitas (3, L) hasil penggabungan jendela yang tumpang tindih.

    merge: "taper" (rata-rata berbobot cosinus), "mean", atau "max".
    """
    x = np.asarray(x, dtype=np.float32)
    C, L = x.shape
    L_eff = max(L, window)
    if L < window:
        x = np.pad(x, ((0, 0), (0, window - L)))
    starts = window_starts(L_eff, window, stride)
    acc = np.zeros((3, L_eff), dtype=np.float64)
    wsum = np.zeros(L_eff, dtype=np.float64)
    wt = taper_weights(window) if merge == "taper" else np.ones(window)
    if merge == "max":
        acc[:] = 0.0
    for b0 in range(0, len(starts), batch_size):
        st = starts[b0:b0 + batch_size]
        batch = np.stack([normalize(x[:, s:s + window], norm) for s in st])
        prob = np.asarray(predict_fn(batch), dtype=np.float64)
        for k, s in enumerate(st):
            if merge == "max":
                acc[:, s:s + window] = np.maximum(acc[:, s:s + window], prob[k])
            else:
                acc[:, s:s + window] += prob[k] * wt
                wsum[s:s + window] += wt
    if merge != "max":
        acc /= np.maximum(wsum, 1e-12)
    acc[2] = np.clip(1.0 - acc[0] - acc[1], 0.0, 1.0)
    return acc[:, :L].astype(np.float32)


def online_predict_iter(x: np.ndarray, predict_fn, window: int = 3001, step: int = 200,
                        norm: str = "std"):
    """Simulasi real-time: data "datang" sedikit demi sedikit.

    Pada tiap langkah t, hanya data x[:, :t] yang tersedia; jendela terbaru x[:, t-window:t]
    diprediksi lalu digabung (rata-rata berbobot taper). Menghasilkan (t, prob (3, t)).
    Sampel paling baru hanya dilihat di tepi satu jendela, jadi probabilitasnya baru
    stabil beberapa detik kemudian: inilah "latensi" sistem.
    """
    x = np.asarray(x, dtype=np.float32)
    L = x.shape[1]
    acc = np.zeros((3, L))
    wsum = np.zeros(L)
    wt = taper_weights(window)
    for t in range(window, L + step, step):
        t = min(t, L)
        s = t - window
        prob = np.asarray(predict_fn(normalize(x[:, s:t], norm)[None]))[0]
        acc[:, s:t] += prob * wt
        wsum[s:t] += wt
        cur = acc[:, :t] / np.maximum(wsum[:t], 1e-12)
        cur[:, wsum[:t] == 0] = 0.0
        cur[2] = np.clip(1 - cur[0] - cur[1], 0, 1)
        yield t, cur.astype(np.float32)
        if t == L:
            break


def picks_from_prob(prob: np.ndarray, thr_p: float = 0.3, thr_s: float = 0.3,
                    sr: float = 100.0, min_dist_s: float = 1.0, t0: float = 0.0) -> list[dict]:
    """Ubah kurva probabilitas menjadi daftar pick {phase, sample, time_s, prob}."""
    out = []
    for ph, ch, thr in (("P", 0, thr_p), ("S", 1, thr_s)):
        idx, h = extract_picks(prob[ch], thr, int(min_dist_s * sr))
        for i, v in zip(idx, h):
            out.append({"phase": ph, "sample": int(i), "time_s": t0 + i / sr, "prob": float(v)})
    return sorted(out, key=lambda d: d["sample"])


def build_pseudo_continuous(waves, meta, noise_idx, eq_idx, n_segments: int, eq_every: int,
                            rng: np.random.Generator, crossfade: int = 200):
    """Rangkai trace noise STEAD menjadi sinyal panjang dan sisipkan gempa di posisi diketahui.

    Mengembalikan (signal (3, L), daftar label [(phase, sample), ...]).
    Setiap segmen dinormalisasi (std=1) lalu disambung dengan crossfade agar
    sambungan tidak menimbulkan lonjakan buatan.
    """
    segs, labels = [], []
    pos = 0
    eq_pool = list(eq_idx)
    noise_pool = list(noise_idx)
    for k in range(n_segments):
        use_eq = bool(eq_every > 0 and (k % eq_every == eq_every - 1) and len(eq_pool) > 0)
        if use_eq:
            i = eq_pool.pop(int(rng.integers(len(eq_pool))))
        else:
            i = noise_pool[int(rng.integers(len(noise_pool)))]
        w = np.asarray(waves[i], dtype=np.float32)
        w = w - w.mean(axis=1, keepdims=True)
        if use_eq:
            p0 = int(meta["p_arrival_sample"].iloc[i])
            noise_std = w[:, :max(p0 - 20, 50)].std() + 1e-8
        else:
            noise_std = w.std() + 1e-8
        w = w / noise_std  # level derau ~1 untuk semua segmen
        if use_eq:
            for ph, col in (("P", "p_arrival_sample"), ("S", "s_arrival_sample")):
                v = meta[col].iloc[i]
                if np.isfinite(v):
                    labels.append((ph, pos + int(v)))
        segs.append(w)
        pos += w.shape[1] - crossfade
    L = pos + crossfade
    out = np.zeros((3, L), dtype=np.float32)
    ramp = np.linspace(0, 1, crossfade, dtype=np.float32)
    pos = 0
    for k, w in enumerate(segs):
        w = w.copy()
        if k > 0:
            w[:, :crossfade] *= ramp
        if k < len(segs) - 1:
            w[:, -crossfade:] *= ramp[::-1]
        out[:, pos:pos + w.shape[1]] += w
        pos += w.shape[1] - crossfade
    return out, labels
