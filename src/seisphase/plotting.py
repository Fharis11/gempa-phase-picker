"""Plot standar proyek (matplotlib)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

C_P, C_S = "#1f77b4", "#d62728"


def plot_trace(x, sr: float = 100.0, prob=None, true_p=None, true_s=None, pred_p=None,
               pred_s=None, title: str = "", t0: float = 0.0, ax=None, figsize=(12, 6)):
    """Plot 3 kanal ZNE (+ kurva probabilitas P/S bila ada) dengan garis label dan prediksi."""
    x = np.asarray(x)
    n_rows = 4 if prob is not None else 3
    if ax is None:
        fig, axes = plt.subplots(n_rows, 1, figsize=figsize, sharex=True)
    else:
        axes = ax
        fig = axes[0].figure
    t = t0 + np.arange(x.shape[1]) / sr
    for i, name in enumerate("ZNE"):
        axes[i].plot(t, x[i], lw=0.6, color="k")
        axes[i].set_ylabel(name)
    if prob is not None:
        axes[3].plot(t, prob[0], color=C_P, label="P")
        axes[3].plot(t, prob[1], color=C_S, label="S")
        axes[3].set_ylim(-0.05, 1.05)
        axes[3].set_ylabel("prob")
        axes[3].legend(loc="upper right")
    for a in axes:
        for v, c, ls in ((true_p, C_P, "-"), (true_s, C_S, "-"), (pred_p, C_P, "--"), (pred_s, C_S, "--")):
            if v is not None and np.isfinite(v):
                a.axvline(t0 + v / sr, color=c, ls=ls, lw=1.2, alpha=0.8)
    axes[-1].set_xlabel("waktu (s)   garis penuh = label, putus-putus = prediksi")
    if title:
        axes[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_history(history: dict, keys=("train_loss", "dev_loss"), keys2=("dev_P_f1", "dev_S_f1")):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k in keys:
        if k in history:
            ax[0].plot(history[k], label=k)
    for k in keys2:
        if k in history:
            ax[1].plot(history[k], label=k)
    ax[0].set_title("loss")
    ax[1].set_title("F1 dev")
    for a in ax:
        a.legend()
        a.set_xlabel("epoch")
    fig.tight_layout()
    return fig


def plot_residuals(res_p, res_s, bins=np.linspace(-0.5, 0.5, 51), title: str = ""):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for a, r, name, c in ((ax[0], res_p, "P", C_P), (ax[1], res_s, "S", C_S)):
        r = np.asarray(r)
        a.hist(r, bins=bins, color=c, alpha=0.8)
        if r.size:
            a.set_title(f"{name}: mean={r.mean():.3f}s  std={r.std():.3f}s  n={r.size}")
        a.set_xlabel("residual (pick - label), detik")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
