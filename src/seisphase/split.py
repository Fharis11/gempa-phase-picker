"""Pembagian train/dev/test berdasarkan EVENT (source_id), bukan per trace.

Satu gempa direkam banyak stasiun. Jika rekaman gempa yang sama ada di train dan test,
model "mengenal" event itu dan skor test menjadi terlalu optimistis (kebocoran data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(df: pd.DataFrame, group_col: str = "source_id",
                fracs: tuple = (0.8, 0.1, 0.1), seed: int = 42) -> pd.Series:
    """Kembalikan Series 'train'/'dev'/'test' dengan index sama seperti df."""
    if abs(sum(fracs) - 1.0) > 1e-6:
        raise ValueError("fracs harus berjumlah 1")
    groups = np.asarray(sorted(df[group_col].astype(str).unique()), dtype=object)
    rng = np.random.default_rng(seed)
    groups = groups[rng.permutation(len(groups))]
    n = len(groups)
    n_tr = int(round(fracs[0] * n))
    n_dev = int(round(fracs[1] * n))
    assign = {}
    for g in groups[:n_tr]:
        assign[g] = "train"
    for g in groups[n_tr:n_tr + n_dev]:
        assign[g] = "dev"
    for g in groups[n_tr + n_dev:]:
        assign[g] = "test"
    return df[group_col].astype(str).map(assign).rename("split")


def check_leakage(df: pd.DataFrame, group_col: str = "source_id", split_col: str = "split") -> dict:
    """Hitung grup yang muncul di lebih dari satu split (harus 0)."""
    g = df.groupby(group_col)[split_col].nunique()
    leaked = g[g > 1]
    return {"n_groups": int(len(g)), "n_leaked_groups": int(len(leaked)),
            "leaked_examples": leaked.index[:5].tolist()}


def split_summary(df: pd.DataFrame, split_col: str = "split") -> pd.DataFrame:
    out = df.groupby(split_col).agg(
        n_trace=("trace_name", "size"),
        n_noise=("is_noise", "sum"),
        n_event=("source_id", "nunique"),
    )
    out["n_eq"] = out["n_trace"] - out["n_noise"]
    out["pct"] = (100 * out["n_trace"] / out["n_trace"].sum()).round(1)
    return out
