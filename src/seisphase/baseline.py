"""Baseline klasik: STA/LTA + penyempurnaan onset dengan AIC (Maeda, 1985).

P dicari di kanal Z. S dicari di energi horizontal sqrt(N^2 + E^2) setelah P.
Nilai "skor" = rasio STA/LTA maksimum, dipakai untuk sweep ambang seperti probabilitas.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(x: np.ndarray, fmin: float = 1.0, fmax: float = 20.0, sr: float = 100.0,
             order: int = 4) -> np.ndarray:
    sos = butter(order, [fmin, fmax], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def classic_sta_lta(x: np.ndarray, nsta: int, nlta: int, eps: float = 1e-12) -> np.ndarray:
    """Rasio STA/LTA klasik (jendela berakhir di sampel t). Nol sebelum LTA penuh."""
    x2 = np.asarray(x, dtype=np.float64) ** 2
    L = len(x2)
    c = np.concatenate([[0.0], np.cumsum(x2)])
    ratio = np.zeros(L)
    if L < nlta:
        return ratio
    t = np.arange(nlta - 1, L)
    sta = (c[t + 1] - c[t + 1 - nsta]) / nsta
    lta = (c[t + 1] - c[t + 1 - nlta]) / nlta
    ratio[t] = np.where(lta > eps, sta / np.maximum(lta, eps), 0.0)
    return ratio


def aic_pick(x: np.ndarray) -> int:
    """Indeks onset dengan AIC minimum: k*log(var(x[:k])) + (N-k-1)*log(var(x[k:]))."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if N < 10:
        return N // 2
    c1 = np.cumsum(x)
    c2 = np.cumsum(x ** 2)
    k = np.arange(2, N - 2)
    v1 = c2[k - 1] / k - (c1[k - 1] / k) ** 2
    n2 = N - k
    v2 = (c2[-1] - c2[k - 1]) / n2 - ((c1[-1] - c1[k - 1]) / n2) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        aic = np.where((v1 > 0) & (v2 > 0), k * np.log(v1) + (N - k - 1) * np.log(v2), np.inf)
    return int(k[np.argmin(aic)])


def _first_trigger(ratio: np.ndarray, thr: float, start: int = 0):
    idx = np.flatnonzero(ratio[start:] >= thr)
    return int(idx[0] + start) if idx.size else None


def stalta_pick(trace_zne: np.ndarray, sr: float = 100.0, sta_s: float = 0.5, lta_s: float = 5.0,
                thr_p: float = 3.0, thr_s: float = 3.0, aic_before_s: float = 2.0,
                aic_after_s: float = 0.5, s_min_after_p_s: float = 0.8, do_filter: bool = True):
    """Pick P dan S dari satu trace (3, L).

    Mengembalikan dict: p_idx, s_idx (atau NaN), p_score, s_score (rasio maksimum).
    """
    x = np.asarray(trace_zne, dtype=np.float32)
    if do_filter:
        x = bandpass(x, sr=sr)
    nsta, nlta = int(sta_s * sr), int(lta_s * sr)
    z = x[0]
    r_p = classic_sta_lta(z, nsta, nlta)
    out = {"p_idx": np.nan, "s_idx": np.nan, "p_score": float(r_p.max()), "s_score": 0.0}
    trig = _first_trigger(r_p, thr_p)
    if trig is None:
        return out
    a = max(trig - int(aic_before_s * sr), 0)
    b = min(trig + int(aic_after_s * sr), len(z))
    p_idx = a + aic_pick(z[a:b])
    out["p_idx"] = float(p_idx)

    h = np.sqrt(x[1] ** 2 + x[2] ** 2)
    r_s = classic_sta_lta(h, nsta, nlta)
    s_start = p_idx + int(s_min_after_p_s * sr)
    if s_start >= len(h) - 10:
        return out
    out["s_score"] = float(r_s[s_start:].max())
    trig_s = _first_trigger(r_s, thr_s, start=s_start)
    if trig_s is None:
        return out
    a = max(trig_s - int(aic_before_s * sr), s_start)
    b = min(trig_s + int(aic_after_s * sr), len(h))
    if b - a > 10:
        out["s_idx"] = float(a + aic_pick(x[1][a:b] + x[2][a:b]))
    return out
