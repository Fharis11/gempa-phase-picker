"""Protokol evaluasi tingkat-trace (dipakai SEMUA metode supaya adil).

Setiap trace STEAD 60 detik diproses utuh: model memakai jendela geser (stream.py),
STA/LTA memakai seluruh trace. Hasil: satu pick P dan satu pick S per trace
(posisi probabilitas/rasio tertinggi) beserta skornya. Ambang dipilih di DEV,
lalu dipakai apa adanya di TEST.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **kw):
        return x

from .baseline import stalta_pick
from .metrics import best_threshold, evaluate_both, sweep_thresholds
from .stream import sliding_predict

THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)
META_COLS = ["trace_name", "source_magnitude", "source_distance_km", "source_depth_km", "snr_db",
             "is_noise", "receiver_code", "network_code", "source_id"]


def _row(i, meta, pred_p, score_p, pred_s, score_s):
    return {"idx": int(i), "true_p": float(meta["p_arrival_sample"].iloc[i]),
            "true_s": float(meta["s_arrival_sample"].iloc[i]),
            "pred_p": float(pred_p), "score_p": float(score_p),
            "pred_s": float(pred_s), "score_s": float(score_s)}


def model_trace_predictions(waves, meta, indices, predict_fn, window: int = 3001, stride: int = 500,
                            norm: str = "std", merge: str = "taper", batch_size: int = 64) -> pd.DataFrame:
    rows = []
    for i in tqdm(indices, desc="model"):
        x = np.asarray(waves[i], dtype=np.float32)
        prob = sliding_predict(x, predict_fn, window, stride, batch_size, norm, merge)
        rows.append(_row(i, meta, prob[0].argmax(), prob[0].max(), prob[1].argmax(), prob[1].max()))
    return attach_meta(pd.DataFrame(rows), meta)


def stalta_trace_predictions(waves, meta, indices, **params) -> pd.DataFrame:
    """STA/LTA dengan ambang sangat rendah: setiap trace diberi pick + skor (rasio maks).

    Skor kemudian di-sweep seperti probabilitas. Catatan: posisi pick STA/LTA bergantung
    pada ambang trigger, jadi ambang trigger (thr_p/thr_s) disetel terpisah di notebook 02.
    """
    rows = []
    for i in tqdm(indices, desc="sta/lta"):
        out = stalta_pick(np.asarray(waves[i], dtype=np.float32), **params)
        rows.append(_row(i, meta, out["p_idx"], out["p_score"], out["s_idx"], out["s_score"]))
    return attach_meta(pd.DataFrame(rows), meta)


def attach_meta(df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in META_COLS if c in meta.columns]
    m = meta.iloc[df["idx"].to_numpy()][cols].reset_index(drop=True)
    return pd.concat([df.reset_index(drop=True), m], axis=1)


def choose_thresholds(df_dev: pd.DataFrame, tol_samples: float, thresholds=THRESHOLDS) -> dict:
    sp = sweep_thresholds(df_dev["true_p"], df_dev["pred_p"], df_dev["score_p"], thresholds, tol_samples)
    ss = sweep_thresholds(df_dev["true_s"], df_dev["pred_s"], df_dev["score_s"], thresholds, tol_samples)
    return {"thr_p": best_threshold(sp), "thr_s": best_threshold(ss), "sweep_p": sp, "sweep_s": ss}


def summarize(df: pd.DataFrame, thr_p: float, thr_s: float, tol_samples: float, name: str) -> dict:
    m = evaluate_both(df, thr_p, thr_s, tol_samples)
    keep = ["precision", "recall", "f1", "res_mean_s", "res_std_s", "res_mae_s", "tp", "fp", "fn"]
    out = {"method": name, "thr_p": thr_p, "thr_s": thr_s, "n": len(df)}
    for ph in ("P", "S"):
        for k in keep:
            out[f"{ph}_{k}"] = m[f"{ph}_{k}"]
    return out


def sample_indices(meta: pd.DataFrame, split: str, n: int | None, seed: int = 0,
                   noise_frac: float | None = None) -> np.ndarray:
    """Ambil indeks satu split (opsional dibatasi n, proporsi noise dipertahankan)."""
    idx = np.flatnonzero(meta["split"].to_numpy() == split)
    if n is None or n >= len(idx):
        return idx
    rng = np.random.default_rng(seed)
    if noise_frac is None:
        return np.sort(rng.choice(idx, n, replace=False))
    noise = idx[meta["is_noise"].to_numpy()[idx]]
    eq = idx[~meta["is_noise"].to_numpy()[idx]]
    n_n = int(round(n * noise_frac))
    return np.sort(np.concatenate([rng.choice(eq, min(n - n_n, len(eq)), replace=False),
                                   rng.choice(noise, min(n_n, len(noise)), replace=False)]))
