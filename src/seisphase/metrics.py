"""Metrik picking fase.

Definisi (per jendela/trace, per fase):
    - Ada label & ada pick (skor >= ambang) & |pick - label| <= toleransi  -> TP
    - Ada label tetapi tidak ada pick yang cukup dekat                     -> FN
    - Ada pick tetapi tidak cocok dengan label (salah posisi / tidak ada)  -> FP
    - Tidak ada label & tidak ada pick                                       -> TN
Pick yang salah posisi dihitung sebagai FN *dan* FP (standar di literatur picking).
Residual = pick - label dalam detik, hanya untuk TP.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def peak_from_prob(prob: np.ndarray):
    """prob (N, W) -> (indeks argmax, nilai maksimum) per baris."""
    prob = np.asarray(prob)
    return prob.argmax(axis=-1).astype(float), prob.max(axis=-1).astype(float)


def residual_stats(res_s: np.ndarray) -> dict:
    res_s = np.asarray(res_s, dtype=float)
    if res_s.size == 0:
        return {"res_mean_s": np.nan, "res_std_s": np.nan, "res_mae_s": np.nan,
                "res_median_s": np.nan, "res_p95abs_s": np.nan}
    return {
        "res_mean_s": float(res_s.mean()),
        "res_std_s": float(res_s.std()),
        "res_mae_s": float(np.abs(res_s).mean()),
        "res_median_s": float(np.median(res_s)),
        "res_p95abs_s": float(np.percentile(np.abs(res_s), 95)),
    }


def evaluate_phase(true_idx, pred_idx, pred_score, thr: float, tol_samples: float,
                   sr: float = 100.0, return_residuals: bool = False) -> dict:
    true = np.asarray(true_idx, dtype=float)
    pred = np.asarray(pred_idx, dtype=float)
    score = np.asarray(pred_score, dtype=float)
    has_true = np.isfinite(true)
    has_pred = np.isfinite(pred) & (np.nan_to_num(score, nan=-np.inf) >= thr)
    diff = pred - true
    hit = has_true & has_pred & (np.abs(np.nan_to_num(diff, nan=np.inf)) <= tol_samples)
    tp = int(hit.sum())
    fn = int((has_true & ~hit).sum())
    fp = int((has_pred & ~hit).sum())
    tn = int((~has_true & ~has_pred).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    res = diff[hit] / sr
    out = {"thr": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "precision": prec, "recall": rec, "f1": f1, **residual_stats(res)}
    if return_residuals:
        out["residuals_s"] = res
    return out


def sweep_thresholds(true_idx, pred_idx, pred_score, thresholds, tol_samples: float,
                     sr: float = 100.0) -> pd.DataFrame:
    rows = [evaluate_phase(true_idx, pred_idx, pred_score, t, tol_samples, sr) for t in thresholds]
    return pd.DataFrame(rows)


def best_threshold(df_sweep: pd.DataFrame) -> float:
    return float(df_sweep.loc[df_sweep["f1"].idxmax(), "thr"])


def evaluate_both(df: pd.DataFrame, thr_p: float, thr_s: float, tol_samples: float,
                  sr: float = 100.0) -> dict:
    """df berisi kolom true_p, pred_p, score_p, true_s, pred_s, score_s."""
    mp = evaluate_phase(df["true_p"], df["pred_p"], df["score_p"], thr_p, tol_samples, sr)
    ms = evaluate_phase(df["true_s"], df["pred_s"], df["score_s"], thr_s, tol_samples, sr)
    return {**{f"P_{k}": v for k, v in mp.items()}, **{f"S_{k}": v for k, v in ms.items()}}


def binned_metrics(df: pd.DataFrame, by: str, bins, thr_p: float, thr_s: float,
                   tol_samples: float, sr: float = 100.0, labels=None) -> pd.DataFrame:
    """Metrik per kelompok (misal SNR, jarak, magnitudo). Hanya baris gempa."""
    d = df[np.isfinite(df["true_p"])].copy()
    d["bin"] = pd.cut(d[by], bins=bins, labels=labels, include_lowest=True)
    rows = []
    for b, g in d.groupby("bin", observed=True):
        m = evaluate_both(g, thr_p, thr_s, tol_samples, sr)
        rows.append({"bin": str(b), "n": len(g),
                     "P_recall": m["P_recall"], "P_f1": m["P_f1"], "P_res_mae_s": m["P_res_mae_s"],
                     "S_recall": m["S_recall"], "S_f1": m["S_f1"], "S_res_mae_s": m["S_res_mae_s"]})
    return pd.DataFrame(rows)


def multi_tolerance(df: pd.DataFrame, thr_p: float, thr_s: float, tols_s=(0.1, 0.2, 0.5, 1.0),
                    sr: float = 100.0) -> pd.DataFrame:
    rows = []
    for t in tols_s:
        m = evaluate_both(df, thr_p, thr_s, t * sr, sr)
        rows.append({"tol_s": t, "P_f1": m["P_f1"], "P_recall": m["P_recall"],
                     "S_f1": m["S_f1"], "S_recall": m["S_recall"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ banyak pick per sinyal panjang

def extract_picks(prob_1d: np.ndarray, thr: float, min_distance: int = 100):
    """Puncak lokal di atas ambang. Mengembalikan (indeks, nilai puncak)."""
    idx, props = find_peaks(np.asarray(prob_1d), height=thr, distance=max(int(min_distance), 1))
    return idx, props["peak_heights"]


def match_picks(pred_idx, true_idx, tol_samples: float):
    """Cocokkan pick prediksi ke label secara greedy (terdekat dulu), satu-ke-satu.

    Mengembalikan (tp, fp, fn, residual_sampel_untuk_tp).
    """
    pred = np.sort(np.asarray(pred_idx, dtype=float))
    true = np.sort(np.asarray(true_idx, dtype=float))
    if len(pred) == 0 or len(true) == 0:
        return 0, len(pred), len(true), np.array([])
    pairs = []
    for i, p in enumerate(pred):
        for j, t in enumerate(true):
            d = abs(p - t)
            if d <= tol_samples:
                pairs.append((d, i, j))
    pairs.sort()
    used_p, used_t, res = set(), set(), []
    for d, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        res.append(pred[i] - true[j])
    tp = len(res)
    return tp, len(pred) - tp, len(true) - tp, np.asarray(res)
